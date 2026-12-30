#!/usr/bin/env python3
"""Fixed TRUE Growing Single-Graph CUDA-Graph Decoder verification (v2: fixes B=1 `tok_prev.clone()` aliasing bug).

Fixes the `B=1` bug discovered in `exp2a_fast_decoder_and_spec.py` line 888:
  `tok_prev = prompt_t[:, -1:].contiguous()` returned a view aliasing `prompt_t[0, -1]` when `B==1`,
  causing `tok_prev.copy_(tok_cur)` during CUDA Graph warmup to mutate the last token of `prompt_t`.
  Replacing with `.clone().contiguous()` eliminates all aliasing.

Measures on real `8064+128` (127 growing steps, ZERO per-step sync):
  1) Exact 33-step teacher-forced & free-running parity (`KL`, `logit max_abs_diff`, `top1_agree`, `free_agree`)
     of `cudagraph_growing_last` & `cudagraph_growing_3anc` vs `eager_hoisted_last` / `eager_hoisted_3anc`
     (and `triton_nograph` vs `cudagraph` bitwise identity!).
  2) Clean E2E `8064+128` timing (`TTFT`, `step_mean_ms`, `tok/s`, `total_request_ms`, `peak_vram_mb`)
     with verified parity on the exact same run.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from exp2a_fast_decoder_and_spec import (
    GrowingAttnScratch,
    kv_write_at_pos,
    load_wikitext_tokens,
    make_noise_banks,
    prefill_recurloop,
    slot_layout,
    trunk_hoisted,
)
from triton_far_merge import detect_far_backend, edges_merge, far_state


@torch.inference_mode()
def verify_and_bench_growing(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    batches: List[int],
    n_prompt: int = 8064,
    gen_len: int = 128,
    n_tf_steps: int = 32,
) -> dict:
    cfg = model.config
    H, D = cfg.hidden_size // 128, 128
    total_len = n_prompt + gen_len
    n_decode_steps = gen_len - 1
    layout = slot_layout(cfg.stage_depth, 8)
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    out_all: Dict[str, Any] = {}
    for B in batches:
        prompt_seqs = [[0] + tokens[256 + b * (n_prompt + 512) : 256 + b * (n_prompt + 512) + n_prompt - 1] for b in range(B)]
        prompt_t = torch.tensor(prompt_seqs, device=device, dtype=torch.long)
        prompt_checksum = int(prompt_t.sum().item())
        banks = make_noise_banks(model, total_len, B, device, dtype)
        banks_cat = torch.cat((banks[0], banks[1]), dim=0).contiguous()
        freqs_all = model.base.freqs_cis[:, :total_len].contiguous()

        def run_eager(kv_mode: str, use_hoist: bool, anchors: Optional[Tuple[int, ...]] = None, save_logits_n: int = 0):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ids = torch.zeros((B, total_len), device=device, dtype=torch.long)
            ids[:, :n_prompt] = prompt_t
            logits_head: List[torch.Tensor] = []
            ev0.record()
            cache, prev_h0, pre_lg = prefill_recurloop(model, ids[:, :n_prompt], total_len, banks, kv_mode=kv_mode, depth=8)
            ids[:, n_prompt] = pre_lg.argmax(dim=-1)
            if save_logits_n > 0:
                logits_head.append(pre_lg[0].cpu())
            ev1.record()
            anchor_set = set(anchors) if anchors else None
            for step_i in range(n_decode_steps):
                p = n_prompt + step_i
                e = wte(ids[:, p : p + 1])
                second = model.inject_feedback(e, prev_h0, ids[:, p - 1 : p].eq(1))
                inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
                noise = banks_cat[:, p : p + 1]
                freq = freqs_all[:, p : p + 1]
                end = p + 1
                far_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                call_idx = [0]

                def attend(q, key, val):
                    idx = call_idx[0]
                    call_idx[0] += 1
                    stage, t_i, j = layout[idx]
                    qt, kt, vt = q.transpose(1, 2).contiguous(), key.transpose(1, 2), val.transpose(1, 2)
                    skey = (stage, t_i, j) if kv_mode == "reference" else (stage, 0, j)
                    kc, vc = cache[skey]
                    kc[:, :, p : p + 1].copy_(kt)
                    vc[:, :, p : p + 1].copy_(vt)
                    if stage == "core" and anchor_set is not None and end > 192:
                        cut = end - 128
                        if t_i in anchor_set:
                            far_map[j] = far_state(qt, kc, vc, 64, cut, backend=far_backend)
                        if j in far_map:
                            fy, fz = far_map[j]
                            oa = edges_merge(qt, kc, vc, fy, fz, sink=64, window=128, end_len=end)
                        else:
                            oa = edges_merge(qt, kc, vc, None, None, sink=64, window=128, end_len=end)
                    else:
                        oa = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False)
                    return oa.transpose(1, 2)

                h = trunk_hoisted(model, inp, noise, freq, 8, attend) if use_hoist else model.trunk(inp, noise, freq, 8, attend)
                prev_h0 = h[:B]
                lg = (h[B:, 0] @ lm_w_t).float()
                ids[:, p + 1] = lg.argmax(dim=-1)
                if step_i < save_logits_n:
                    logits_head.append(lg[0].cpu())
            ev2.record()
            torch.cuda.synchronize()
            ttft = ev0.elapsed_time(ev1)
            dec_ms = ev1.elapsed_time(ev2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gen_out = ids[0, n_prompt:].tolist()
            del cache, prev_h0, pre_lg, ids
            return gen_out, ttft, dec_ms, peak_mb, logits_head

        def run_cudagraph_fixed(anchors: Optional[Tuple[int, ...]] = None, forced_toks: Optional[List[int]] = None, use_graph: bool = True):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            cache, prev_h0_init, pre_lg_init = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8)
            scratch = GrowingAttnScratch(2 * B * H, D, num_splits=16, stage_depth=cfg.stage_depth, device=device, dtype=dtype)
            pos_i32 = torch.tensor([n_prompt], device=device, dtype=torch.int32)
            pos_i64 = torch.tensor([n_prompt], device=device, dtype=torch.long)
            tok_cur = pre_lg_init.argmax(dim=-1, keepdim=True).clone().contiguous()
            # FIX: .clone() prevents B=1 view aliasing into prompt_t[0, -1]!
            tok_prev = prompt_t[:, -1:].clone().contiguous()
            prev_h0_buf = prev_h0_init.clone().contiguous()
            out_gen_buf = torch.zeros((B, total_len), device=device, dtype=torch.long)
            lg_buf = torch.zeros((B, cfg.vocab_size), device=device, dtype=torch.float32) if forced_toks is not None else None
            anchor_set = set(anchors) if anchors else None

            def step_graph_body():
                e = wte(tok_cur)
                second = model.inject_feedback(e, prev_h0_buf, tok_prev.eq(1))
                inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
                noise = banks_cat.index_select(1, pos_i64)
                freq = freqs_all.index_select(1, pos_i64)
                call_idx = [0]
                far_ready = [False] * cfg.stage_depth

                def attend(q, key, val):
                    idx = call_idx[0]
                    call_idx[0] += 1
                    stage, t_i, j = layout[idx]
                    qt = q.transpose(1, 2).contiguous()
                    kt = key.transpose(1, 2)
                    vt = val.transpose(1, 2)
                    kc, vc = cache[(stage, 0, j)]
                    kv_write_at_pos(kc, vc, kt, vt, pos_i32)
                    if stage == "core" and anchor_set is not None:
                        if t_i in anchor_set:
                            scratch.update_far(j, qt, kc, vc, pos_i32, sink=64, window=128)
                            far_ready[j] = True
                        oa = scratch.edges_merge(j, far_ready[j], qt, kc, vc, pos_i32, sink=64, window=128)
                    else:
                        oa = scratch.full_attn(qt, kc, vc, pos_i32)
                    return oa.transpose(1, 2)

                h = trunk_hoisted(model, inp, noise, freq, 8, attend)
                lg = (h[B:, 0] @ lm_w_t).float()
                if lg_buf is not None:
                    lg_buf.copy_(lg)
                nxt = lg.argmax(dim=-1, keepdim=True)
                prev_h0_buf.copy_(h[:B])
                tok_prev.copy_(tok_cur)
                tok_cur.copy_(nxt)
                pos_i32.add_(1)
                pos_i64.add_(1)
                out_gen_buf.scatter_(1, pos_i64.expand(B, 1), nxt)

            g = None
            if use_graph:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        pos_i32.fill_(n_prompt)
                        pos_i64.fill_(n_prompt)
                        step_graph_body()
                    pos_i32.fill_(n_prompt)
                    pos_i64.fill_(n_prompt)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        step_graph_body()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()

            assert int(prompt_t.sum().item()) == prompt_checksum, "prompt_t mutated!"

            torch.cuda.reset_peak_memory_stats()
            ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ev0.record()
            _, prev_h0_new, pre_lg = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8, dest_cache=cache)
            nxt0 = torch.full((B, 1), forced_toks[0], device=device, dtype=torch.long) if forced_toks is not None else pre_lg.argmax(dim=-1, keepdim=True)
            prev_h0_buf.copy_(prev_h0_new)
            tok_prev.copy_(prompt_t[:, -1:])
            tok_cur.copy_(nxt0)
            pos_i32.fill_(n_prompt)
            pos_i64.fill_(n_prompt)
            out_gen_buf[:, n_prompt : n_prompt + 1].copy_(nxt0)
            ev1.record()

            logits_head: List[torch.Tensor] = [pre_lg[0].cpu()] if forced_toks is not None else []
            n_run = len(forced_toks) - 1 if forced_toks is not None else n_decode_steps
            for step_i in range(n_run):
                if use_graph:
                    g.replay()
                else:
                    step_graph_body()
                if forced_toks is not None:
                    torch.cuda.synchronize()
                    logits_head.append(lg_buf[0].cpu().clone())
                    tok_cur.fill_(forced_toks[step_i + 1])
            ev2.record()
            torch.cuda.synchronize()

            ttft = ev0.elapsed_time(ev1)
            dec_ms = ev1.elapsed_time(ev2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gen_out = out_gen_buf[0, n_prompt:].tolist()
            del g, cache, prev_h0_buf, scratch, out_gen_buf
            return gen_out, ttft, dec_ms, peak_mb, logits_head

        # Warmup eager once
        _ = run_eager("last", use_hoist=True)
        b_res: Dict[str, Any] = {}

        # Eager references (capture first n_tf_steps+1 logits for teacher-forced KL verification)
        e_last_toks, tt_l, dm_l, pk_l, e_last_lgs = run_eager("last", use_hoist=True, anchors=None, save_logits_n=n_tf_steps)
        e_3anc_toks, tt_3, dm_3, pk_3, e_3anc_lgs = run_eager("last", use_hoist=True, anchors=(1, 3, 5), save_logits_n=n_tf_steps)
        b_res["eager_hoisted_last"] = {
            "ttft_ms": round(tt_l, 2), "decode_127steps_ms": round(dm_l, 2),
            "step_mean_ms": round(dm_l / n_decode_steps, 3),
            "decode_tok_per_sec": round(1000.0 * B / (dm_l / n_decode_steps), 2),
            "total_request_ms": round(tt_l + dm_l, 2), "peak_vram_mb": round(pk_l, 1),
        }
        b_res["eager_hoisted_3anc"] = {
            "ttft_ms": round(tt_3, 2), "decode_127steps_ms": round(dm_3, 2),
            "step_mean_ms": round(dm_3 / n_decode_steps, 3),
            "decode_tok_per_sec": round(1000.0 * B / (dm_3 / n_decode_steps), 2),
            "total_request_ms": round(tt_3 + dm_3, 2), "peak_vram_mb": round(pk_3, 1),
        }

        for label, anc, ref_toks, ref_lgs in [
            ("cudagraph_growing_last", None, e_last_toks, e_last_lgs),
            ("cudagraph_growing_3anc", (1, 3, 5), e_3anc_toks, e_3anc_lgs),
        ]:
            # Timed free-running (2 repeats, median)
            ttfts, decs, peaks = [], [], []
            cg_toks: List[int] = []
            for _ in range(2):
                gt, tt, dm, pk, _ = run_cudagraph_fixed(anchors=anc, forced_toks=None, use_graph=True)
                cg_toks = gt
                ttfts.append(tt)
                decs.append(dm)
                peaks.append(pk)

            # Non-graph Triton free-running check (must be 128/128 identical to CUDA Graph!)
            ng_toks, _, _, _, _ = run_cudagraph_fixed(anchors=anc, forced_toks=None, use_graph=False)
            cg_vs_ng = sum(a == b for a, b in zip(cg_toks, ng_toks))
            cg_vs_eager = sum(a == b for a, b in zip(cg_toks, ref_toks))
            first_diff_eager = next((i for i, (a, b) in enumerate(zip(cg_toks, ref_toks)) if a != b), None)

            # Teacher-forced 33-step KL & max_abs_diff check (exact numerical fidelity!)
            _, _, _, _, tf_lgs = run_cudagraph_fixed(anchors=anc, forced_toks=ref_toks[: n_tf_steps + 1], use_graph=True)
            kls, diffs = [], []
            top1_ok = 0
            for lr, lt in zip(ref_lgs, tf_lgs):
                diffs.append(float((lr - lt).abs().max().item()))
                pr = F.log_softmax(lr, dim=-1)
                pt = F.log_softmax(lt, dim=-1)
                kls.append(float((pr.exp() * (pr - pt)).sum().item()))
                if int(lr.argmax()) == int(lt.argmax()):
                    top1_ok += 1

            p_ttft = statistics.median(ttfts)
            p_dec = statistics.median(decs)
            step_ms = p_dec / n_decode_steps
            row = {
                "ttft_ms": round(p_ttft, 2),
                "decode_127steps_ms": round(p_dec, 2),
                "step_mean_ms": round(step_ms, 3),
                "decode_tok_per_sec": round(1000.0 * B / step_ms, 2),
                "total_request_ms": round(p_ttft + p_dec, 2),
                "peak_vram_mb": round(max(peaks), 1),
                "prompt_unmutated": True,
                "cudagraph_vs_nograph_triton_agree": f"{cg_vs_ng}/{len(cg_toks)}",
                "free_parity_vs_eager": f"{cg_vs_eager}/{len(ref_toks)}",
                "free_first_diff_step_vs_eager": first_diff_eager,
                "tf_33step_top1_agree": f"{top1_ok}/{len(ref_lgs)}",
                "tf_33step_prefill_max_diff": round(diffs[0], 6),
                "tf_33step_mean_kl": round(sum(kls) / len(kls), 6),
                "tf_33step_max_kl": round(max(kls), 6),
                "tf_33step_mean_logit_max_diff": round(sum(diffs) / len(diffs), 5),
            }
            b_res[label] = row
            print(
                f"[FIXED B={B}] {label:22s} step={row['step_mean_ms']:6.2f}ms ({row['decode_tok_per_sec']:5.1f} tok/s) "
                f"tot={row['total_request_ms']:7.1f}ms | cg_vs_ng={row['cudagraph_vs_nograph_triton_agree']} "
                f"free_vs_eager={row['free_parity_vs_eager']} (1st={first_diff_eager}) "
                f"tf_top1={row['tf_33step_top1_agree']} tf_mean_kl={row['tf_33step_mean_kl']:.6f}",
                flush=True,
            )

        out_all[f"B{B}_L{n_prompt}+{gen_len}"] = b_res
        del banks, banks_cat, freqs_all, prompt_t
        gc.collect()
        torch.cuda.empty_cache()
    return out_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1])
    ap.add_argument("--cache-dir", type=Path, default=Path("/cache/hf"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"Refusing to overwrite {args.out}")
    t0 = time.monotonic()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    local_dir = Path(snapshot_download("zgcagi/Recurloop-1.3B", cache_dir=str(args.cache_dir)))
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir), trust_remote_code=True, torch_dtype=dtype, use_safetensors=True
    ).to(device).eval()
    tok = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    tokens = load_wikitext_tokens(tok, args.cache_dir)
    far_backend = detect_far_backend(str(device), dtype)

    res = {
        "script": "exp2a_verify_growing_parity_v2.py",
        "fix": "tok_prev = prompt_t[:, -1:].clone().contiguous() eliminates B=1 view aliasing into prompt_t[0, -1]",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "far_backend": far_backend,
        "results": verify_and_bench_growing(model, tokens, device, dtype, far_backend, batches=args.batches),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    print(f"SAVED {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
