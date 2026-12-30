#!/usr/bin/env python3
"""Diagnostic & numerical verification of TRUE Growing Single-Graph CUDA-Graph Decoder (exp2a_fast_decoder_and_spec.py).

Measures step-by-step BF16 logit max_abs_diff, KL divergence, teacher-forced single-step parity,
and free-running greedy token parity between:
  - eager_hoisted_last  vs  cudagraph_growing_last  (and non-graph Triton growing_last)
  - eager_hoisted_3anc  vs  cudagraph_growing_3anc  (and non-graph Triton growing_3anc)
at B=1 and (optionally) B=4 on L=8064+32 (plus exact kernel unit-test against FP32 SDPA).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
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
def unit_test_kernels(device: torch.device, dtype: torch.dtype) -> dict:
    """Direct unit test of Triton growing attention kernels against exact FP32 SDPA."""
    res = {}
    for B in [1, 4]:
        PB, H, MAX_L, D = 2 * B, 16, 8192, 128
        n_prompt = 8064
        torch.manual_seed(42 + B)
        kc = torch.randn((PB, H, MAX_L, D), device=device, dtype=dtype) * 0.2
        vc = torch.randn((PB, H, MAX_L, D), device=device, dtype=dtype) * 0.2
        qt = torch.randn((PB, H, 1, D), device=device, dtype=dtype) * 0.2
        kt_new = torch.randn((PB, H, 1, D), device=device, dtype=dtype) * 0.2
        vt_new = torch.randn((PB, H, 1, D), device=device, dtype=dtype) * 0.2

        kc_ref = kc.clone()
        vc_ref = vc.clone()
        kc_ref[:, :, n_prompt : n_prompt + 1].copy_(kt_new)
        vc_ref[:, :, n_prompt : n_prompt + 1].copy_(vt_new)

        pos_i32 = torch.tensor([n_prompt], device=device, dtype=torch.int32)
        kv_write_at_pos(kc, vc, kt_new, vt_new, pos_i32)
        kv_write_err = float(max((kc - kc_ref).abs().max().item(), (vc - vc_ref).abs().max().item()))

        end = n_prompt + 1
        # Exact FP32 reference
        q32 = qt.float()
        k32 = kc_ref[:, :, :end].float()
        v32 = vc_ref[:, :, :end].float()
        scores = torch.matmul(q32, k32.transpose(-2, -1)) / math.sqrt(D)
        ref_fp32 = torch.matmul(torch.softmax(scores, dim=-1), v32)
        ref_sdpa_bf16 = F.scaled_dot_product_attention(qt, kc_ref[:, :, :end], vc_ref[:, :, :end], is_causal=False)

        scratch = GrowingAttnScratch(PB * H, D, num_splits=16, stage_depth=8, device=device, dtype=dtype)
        out_full = scratch.full_attn(qt, kc, vc, pos_i32)
        scratch.update_far(0, qt, kc, vc, pos_i32, sink=64, window=128)
        out_anc = scratch.edges_merge(0, True, qt, kc, vc, pos_i32, sink=64, window=128)

        # Also test no-far edges_merge against exact sink+window FP32
        out_edges_only = scratch.edges_merge(1, False, qt, kc, vc, pos_i32, sink=64, window=128)
        ke = torch.cat([kc_ref[:, :, :64], kc_ref[:, :, end - 128 : end]], dim=2).float()
        ve = torch.cat([vc_ref[:, :, :64], vc_ref[:, :, end - 128 : end]], dim=2).float()
        se = torch.matmul(q32, ke.transpose(-2, -1)) / math.sqrt(D)
        ref_edges_fp32 = torch.matmul(torch.softmax(se, dim=-1), ve)

        res[f"B{B}"] = {
            "kv_write_max_abs_err": kv_write_err,
            "full_attn_vs_fp32_max_abs": round(float((out_full.float() - ref_fp32).abs().max().item()), 6),
            "sdpa_bf16_vs_fp32_max_abs": round(float((ref_sdpa_bf16.float() - ref_fp32).abs().max().item()), 6),
            "full_attn_vs_sdpa_bf16_max_abs": round(float((out_full.float() - ref_sdpa_bf16.float()).abs().max().item()), 6),
            "far_plus_edges_vs_fp32_max_abs": round(float((out_anc.float() - ref_fp32).abs().max().item()), 6),
            "edges_only_vs_fp32_max_abs": round(float((out_edges_only.float() - ref_edges_fp32).abs().max().item()), 6),
        }
    return res


@torch.inference_mode()
def verify_model_rollout(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    B: int = 1,
    n_prompt: int = 8064,
    n_steps: int = 32,
) -> dict:
    cfg = model.config
    H, D = cfg.hidden_size // 128, 128
    total_len = n_prompt + n_steps + 1
    layout = slot_layout(cfg.stage_depth, 8)
    far_backend = detect_far_backend(str(device), dtype)
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    prompt_seqs = [[0] + tokens[256 + b * (n_prompt + 512) : 256 + b * (n_prompt + 512) + n_prompt - 1] for b in range(B)]
    prompt_t = torch.tensor(prompt_seqs, device=device, dtype=torch.long)
    banks = make_noise_banks(model, total_len, B, device, dtype)
    banks_cat = torch.cat((banks[0], banks[1]), dim=0).contiguous()
    freqs_all = model.base.freqs_cis[:, :total_len].contiguous()

    def run_eager_trace(anchors: Optional[Tuple[int, ...]], forced_toks: Optional[List[int]] = None):
        ids = torch.zeros((B, total_len), device=device, dtype=torch.long)
        ids[:, :n_prompt] = prompt_t
        cache, prev_h0, pre_lg = prefill_recurloop(model, ids[:, :n_prompt], total_len, banks, kv_mode="last", depth=8)
        top2_pre = torch.topk(pre_lg[0], 2)
        logits_seq = [pre_lg[0].cpu()]
        ids[:, n_prompt] = forced_toks[0] if forced_toks is not None else pre_lg.argmax(dim=-1)
        anchor_set = set(anchors) if anchors else None
        for step_i in range(n_steps):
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
                kc, vc = cache[(stage, 0, j)]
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

            h = trunk_hoisted(model, inp, noise, freq, 8, attend)
            prev_h0 = h[:B]
            lg = (h[B:, 0] @ lm_w_t).float()
            logits_seq.append(lg[0].cpu())
            ids[:, p + 1] = forced_toks[step_i + 1] if forced_toks is not None else lg.argmax(dim=-1)
        gen = ids[0, n_prompt : n_prompt + n_steps + 1].tolist()
        del cache
        return gen, logits_seq, (top2_pre.values.tolist(), top2_pre.indices.tolist())

    def run_cg_trace(anchors: Optional[Tuple[int, ...]], use_graph: bool, forced_toks: Optional[List[int]] = None):
        cache, prev_h0_init, pre_lg_init = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8)
        scratch = GrowingAttnScratch(2 * B * H, D, num_splits=16, stage_depth=cfg.stage_depth, device=device, dtype=dtype)
        pos_i32 = torch.tensor([n_prompt], device=device, dtype=torch.int32)
        pos_i64 = torch.tensor([n_prompt], device=device, dtype=torch.long)
        tok_cur = pre_lg_init.argmax(dim=-1, keepdim=True).contiguous()
        tok_prev = prompt_t[:, -1:].contiguous()
        prev_h0_buf = prev_h0_init.clone().contiguous()
        out_gen_buf = torch.zeros((B, total_len), device=device, dtype=torch.long)
        lg_buf = torch.zeros((B, cfg.vocab_size), device=device, dtype=torch.float32)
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

        _, prev_h0_new, pre_lg = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8, dest_cache=cache)
        top2_pre = torch.topk(pre_lg[0], 2)
        nxt0 = torch.full((B, 1), forced_toks[0], device=device, dtype=torch.long) if forced_toks is not None else pre_lg.argmax(dim=-1, keepdim=True)
        prev_h0_buf.copy_(prev_h0_new)
        tok_prev.copy_(prompt_t[:, -1:])
        tok_cur.copy_(nxt0)
        pos_i32.fill_(n_prompt)
        pos_i64.fill_(n_prompt)
        out_gen_buf[:, n_prompt : n_prompt + 1].copy_(nxt0)
        logits_seq = [pre_lg[0].cpu()]

        for step_i in range(n_steps):
            if use_graph:
                g.replay()
            else:
                step_graph_body()
            torch.cuda.synchronize()
            logits_seq.append(lg_buf[0].cpu().clone())
            if forced_toks is not None:
                tok_cur.fill_(forced_toks[step_i + 1])

        gen = out_gen_buf[0, n_prompt : n_prompt + n_steps + 1].tolist()
        del g, cache, scratch
        return gen, logits_seq, (top2_pre.values.tolist(), top2_pre.indices.tolist())

    def summarize_pair(name: str, g_ref, l_ref, g_tst, l_tst):
        kls, max_diffs, margins = [], [], []
        first_diff = None
        for i, (tr, tt, lr, lt) in enumerate(zip(g_ref, g_tst, l_ref, l_tst)):
            if tr != tt and first_diff is None:
                first_diff = i
            diff = float((lr - lt).abs().max().item())
            pr = F.log_softmax(lr, dim=-1)
            pt = F.log_softmax(lt, dim=-1)
            kl = float((pr.exp() * (pr - pt)).sum().item())
            top2 = torch.topk(lr, 2).values
            margins.append(round(float((top2[0] - top2[1]).item()), 4))
            kls.append(round(kl, 6))
            max_diffs.append(round(diff, 5))
        return {
            "mode": name,
            "exact_agree": f"{sum(a == b for a, b in zip(g_ref, g_tst))}/{len(g_ref)}",
            "first_diff_step": first_diff,
            "ref_first_10_toks": g_ref[:10],
            "tst_first_10_toks": g_tst[:10],
            "step0_prefill_max_diff": max_diffs[0],
            "step1_decode_max_diff": max_diffs[1],
            "step1_decode_kl": kls[1],
            "mean_kl_all_steps": round(sum(kls) / len(kls), 6),
            "max_kl_all_steps": round(max(kls), 6),
            "mean_logit_max_diff": round(sum(max_diffs) / len(max_diffs), 5),
            "first_5_margins": margins[:5],
            "first_5_max_diffs": max_diffs[:5],
            "first_5_kls": kls[:5],
        }

    out = {}
    for label, anc in [("last", None), ("3anc", (1, 3, 5))]:
        g_e, l_e, top2_e = run_eager_trace(anc)
        g_tr, l_tr, top2_tr = run_cg_trace(anc, use_graph=False)
        g_cg, l_cg, top2_cg = run_cg_trace(anc, use_graph=True)
        # Teacher-forced comparison (same input tokens every step -> pure numerical fidelity!)
        _, l_tf_cg, _ = run_cg_trace(anc, use_graph=True, forced_toks=g_e)
        _, l_tf_tr, _ = run_cg_trace(anc, use_graph=False, forced_toks=g_e)
        tf_kls_cg = []
        tf_diffs_cg = []
        tf_top1_agree_cg = 0
        for lr, lt in zip(l_e, l_tf_cg):
            tf_diffs_cg.append(float((lr - lt).abs().max().item()))
            pr = F.log_softmax(lr, dim=-1)
            pt = F.log_softmax(lt, dim=-1)
            tf_kls_cg.append(float((pr.exp() * (pr - pt)).sum().item()))
            if int(lr.argmax()) == int(lt.argmax()):
                tf_top1_agree_cg += 1
        out[label] = {
            "prefill_top2_eager": top2_e,
            "prefill_top2_cg": top2_cg,
            "free_eager_vs_triton_nograph": summarize_pair(f"{label}_nograph", g_e, l_e, g_tr, l_tr),
            "free_eager_vs_cudagraph": summarize_pair(f"{label}_cudagraph", g_e, l_e, g_cg, l_cg),
            "free_triton_nograph_vs_cudagraph": summarize_pair(f"{label}_nograph_vs_cg", g_tr, l_tr, g_cg, l_cg),
            "teacher_forced_eager_vs_cudagraph": {
                "steps": len(l_e),
                "top1_agree": f"{tf_top1_agree_cg}/{len(l_e)}",
                "mean_kl": round(sum(tf_kls_cg) / len(tf_kls_cg), 6),
                "max_kl": round(max(tf_kls_cg), 6),
                "mean_logit_max_abs_diff": round(sum(tf_diffs_cg) / len(tf_diffs_cg), 5),
                "max_logit_max_abs_diff": round(max(tf_diffs_cg), 5),
                "first_5_kls": [round(x, 6) for x in tf_kls_cg[:5]],
                "first_5_diffs": [round(x, 5) for x in tf_diffs_cg[:5]],
            },
        }
        print(f"[{label} B={B}] free_cg={out[label]['free_eager_vs_cudagraph']['exact_agree']} "
              f"first_diff={out[label]['free_eager_vs_cudagraph']['first_diff_step']} "
              f"nograph_vs_cg={out[label]['free_triton_nograph_vs_cudagraph']['exact_agree']} "
              f"tf_top1={out[label]['teacher_forced_eager_vs_cudagraph']['top1_agree']} "
              f"tf_mean_kl={out[label]['teacher_forced_eager_vs_cudagraph']['mean_kl']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/cache/hf")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)
    unit = unit_test_kernels(device, dtype)
    print("UNIT TEST:", json.dumps(unit, indent=2), flush=True)

    from huggingface_hub import snapshot_download
    local_dir = Path(snapshot_download("zgcagi/Recurloop-1.3B", cache_dir=str(args.cache_dir)))
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir), trust_remote_code=True, torch_dtype=dtype, use_safetensors=True
    ).to(device).eval()
    tok = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    tokens = load_wikitext_tokens(tok, Path(args.cache_dir))

    res = {
        "script": "exp2a_verify_growing_parity.py",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "kernel_unit_tests": unit,
        "rollout_B1_L8064+32": verify_model_rollout(model, tokens, device, dtype, B=1, n_prompt=8064, n_steps=32),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
