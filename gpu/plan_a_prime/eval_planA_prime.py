"""Plan A' (Follow-up to Codex #321 §4): Complete end-to-end request timing, 3-anchor ablations,
32-window non-overlapping quality, 16-prefix free generation, and A100 step kernel profile.

Addresses every open item in Codex #321 §4 on `zgcagi/Recurloop-1.3B` (BF16 weights, FP32 log-probs):
  1. Real end-to-end full request timing on L4 B=1 (and B=2) & A100 B=1/4:
     prefill -> 127 actual decode steps with real position advance, K/V write, feedback update & argmax,
     measuring TTFT, step p50/p95, total request ms, and FULL peak VRAM (including prefill!).
  2. 3-anchor hypothesis (Codex #321 §4): `(1,3,5)` vs `(0,3,5)` (SINK=64, W=128) alongside
     `reference`, `last`, `4anc (0,1,3,5)`, `2anc_14 (1,4)`, `last_short_T4`, and full `ref_T4_both` (T_pre=4, T_dec=4).
  3. 32 strictly non-overlapping windows at L=4096 and L=8192 (with explicit corpus bounds check),
     plus IDENTICAL source windows before/after replacement in `copy_replaced` for ALL arms (incl. 4anc & 3anc).
  4. Free generation on 16 non-overlapping prefixes x 2 seeds (L_pre=1024) + 8 long prefixes (L_pre=4096),
     recording per-prefix KL (by quarter) and 4-gram repetition.
  5. A100 B=1 & B=4 CUDA kernel breakdown profile (`torch.profiler`) + `prefill T=6, decode T=8` check.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from triton_far_merge import detect_far_backend, edges_merge, far_state


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kv_mode: str            # "reference" | "last"
    prefill_depth: int = 8
    depth: int = 8
    anchors: Optional[Tuple[int, ...]] = None
    sink: int = 64
    window: int = 128


ARMS: Dict[str, ArmSpec] = {
    "reference": ArmSpec("reference", "reference", prefill_depth=8, depth=8),
    "last": ArmSpec("last", "last", prefill_depth=8, depth=8),
    "last_merge_4anc": ArmSpec("last_merge_4anc", "last", prefill_depth=8, depth=8, anchors=(0, 1, 3, 5), sink=64, window=128),
    "last_merge_3anc_135": ArmSpec("last_merge_3anc_135", "last", prefill_depth=8, depth=8, anchors=(1, 3, 5), sink=64, window=128),
    "last_merge_3anc_035": ArmSpec("last_merge_3anc_035", "last", prefill_depth=8, depth=8, anchors=(0, 3, 5), sink=64, window=128),
    "last_merge_2anc_14": ArmSpec("last_merge_2anc_14", "last", prefill_depth=8, depth=8, anchors=(1, 4), sink=64, window=128),
    "last_short_T4": ArmSpec("last_short_T4", "last", prefill_depth=8, depth=4),
    "ref_T4_both": ArmSpec("ref_T4_both", "reference", prefill_depth=4, depth=4),
    "last_pre6_dec8": ArmSpec("last_pre6_dec8", "last", prefill_depth=6, depth=8),
    "last_pre6_dec8_4anc": ArmSpec("last_pre6_dec8_4anc", "last", prefill_depth=6, depth=8, anchors=(0, 1, 3, 5), sink=64, window=128),
    "last_pre6_dec8_3anc_135": ArmSpec("last_pre6_dec8_3anc_135", "last", prefill_depth=6, depth=8, anchors=(1, 3, 5), sink=64, window=128),
}


def slot_layout(stage_depth: int, core_depth: int) -> List[Tuple[str, int, int]]:
    layout = [("prelude", 0, j) for j in range(stage_depth)]
    layout += [("core", t, j) for t in range(core_depth) for j in range(stage_depth)]
    layout += [("coda", 0, j) for j in range(stage_depth)]
    return layout


def make_noise_banks(model, length: int, batch: int, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
    cfg = model.config
    dummy = torch.empty(1, cfg.max_position_embeddings, cfg.hidden_size, dtype=torch.float32, device="cpu")
    banks = []
    for k in range(cfg.passes):
        b_cpu = model.initial(dummy, 0, k)[:, :length]
        banks.append(b_cpu.to(device=device, dtype=dtype).expand(batch, -1, -1).contiguous())
    return banks


@torch.inference_mode()
def forward_parallel_ref(model, ids: torch.Tensor, banks: List[torch.Tensor], depth: Optional[int] = None) -> torch.Tensor:
    cfg = model.config
    use_depth = cfg.core_iterations if depth is None else depth
    e = model.get_input_embeddings()(ids)
    L = ids.size(1)
    boundary = F.pad(ids[:, :-1].eq(1), (1, 0), value=True)
    freq = model.base.freqs_cis[:, :L]
    h = None
    for k in range(cfg.passes):
        second = e if h is None else model.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
        h = model.trunk(torch.stack((e, second), -2), banks[k], freq, use_depth)
    return (h @ model.base.lm_head.weight.T).float()


def kv_bytes_for_cache(cache: dict) -> int:
    total = 0
    for k_t, v_t in cache.values():
        total += k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()
    return total


@torch.inference_mode()
def prefill_prompt(
    model,
    prompt_ids: torch.Tensor,
    max_total_len: int,
    banks: List[torch.Tensor],
    arm: ArmSpec,
) -> Tuple[dict, torch.Tensor, torch.Tensor]:
    cfg = model.config
    B, n = prompt_ids.shape
    ell = cfg.stage_depth
    depth = arm.prefill_depth
    layout = slot_layout(ell, depth)

    e = model.get_input_embeddings()(prompt_ids)
    freq = model.base.freqs_cis[:, :n]
    boundary = F.pad(prompt_ids[:, :-1].eq(1), (1, 0), value=True)
    H, D = cfg.hidden_size // 128, 128

    cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    prev_h0 = None
    h = None

    for k in range(cfg.passes):
        second = e if k == 0 else model.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
        call_idx = [0]

        def capture(q, key, val, _k=k):
            idx = call_idx[0]
            call_idx[0] += 1
            stage, t, j = layout[idx]
            qt, kt, vt = q.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2)

            if arm.kv_mode == "reference":
                skey = (stage, t, j)
                store = True
            else:
                skey = (stage, 0, j)
                store = (stage != "core") or (t == depth - 1)

            if store:
                if skey not in cache:
                    cache[skey] = (
                        kt.new_empty(cfg.passes * B, H, max_total_len, D),
                        vt.new_empty(cfg.passes * B, H, max_total_len, D),
                    )
                kc, vc = cache[skey]
                kc[_k * B : (_k + 1) * B, :, :n].copy_(kt)
                vc[_k * B : (_k + 1) * B, :, :n].copy_(vt)

            return F.scaled_dot_product_attention(qt, kt, vt, is_causal=True).transpose(1, 2)

        h = model.trunk(torch.stack((e, second), -2), banks[k][:, :n], freq, depth, capture)
        assert call_idx[0] == len(layout)
        if k == 0:
            prev_h0 = h[:, n - 1 : n].clone()

    last_logit = (h[:, n - 1] @ model.base.lm_head.weight.T).float()
    return cache, prev_h0, last_logit


@torch.inference_mode()
def decode_steps(
    model,
    ids: torch.Tensor,
    n_prompt: int,
    banks: List[torch.Tensor],
    cache: dict,
    prev_h0: torch.Tensor,
    arm: ArmSpec,
    far_backend: str,
    free_gen: bool = False,
    temperature: float = 0.0,
    gen_seed: int = 1234,
    time_steps: bool = False,
    return_logits: bool = True,
) -> dict:
    cfg = model.config
    B, L = ids.shape
    ell = cfg.stage_depth
    depth = arm.depth
    layout = slot_layout(ell, depth)
    anchor_set = set(arm.anchors) if arm.anchors is not None else None
    use_merge = anchor_set is not None
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    if free_gen:
        ids = ids.clone()
        rng = torch.Generator(device=ids.device)
        rng.manual_seed(gen_seed)

    logits_list = [] if return_logits else None
    step_ms: List[float] = []
    ev_s = torch.cuda.Event(enable_timing=True) if time_steps else None
    ev_e = torch.cuda.Event(enable_timing=True) if time_steps else None

    use_triton_edges = (
        ids.is_cuda
        and use_merge
        and model.base.lm_head.weight.dtype in (torch.float16, torch.bfloat16)
    )

    for p in range(n_prompt, L):
        if time_steps:
            ev_s.record()

        e = wte(ids[:, p : p + 1])
        boundary = ids[:, p - 1 : p].eq(1)
        second = model.inject_feedback(e, prev_h0, boundary)
        inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
        noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0)
        freq = model.base.freqs_cis[:, p : p + 1]

        end = p + 1
        far_state_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        call_idx = [0]

        def attend(q, key, val):
            idx = call_idx[0]
            call_idx[0] += 1
            stage, t, j = layout[idx]
            qt = q.transpose(1, 2).contiguous()
            kt = key.transpose(1, 2)
            vt = val.transpose(1, 2)

            skey = (stage, t, j) if arm.kv_mode == "reference" else (stage, 0, j)
            kc, vc = cache[skey]
            kc[:, :, p : p + 1].copy_(kt)
            vc[:, :, p : p + 1].copy_(vt)

            if stage == "core" and use_merge and end > arm.sink + arm.window:
                cut = end - arm.window
                if t in anchor_set:
                    far_state_map[j] = far_state(qt, kc, vc, arm.sink, cut, backend=far_backend)
                if use_triton_edges:
                    if j in far_state_map:
                        fy, fz = far_state_map[j]
                        out = edges_merge(qt, kc, vc, fy, fz, sink=arm.sink, window=arm.window, end_len=end)
                    else:
                        out = edges_merge(qt, kc, vc, None, None, sink=arm.sink, window=arm.window, end_len=end)
                else:
                    if arm.sink > 0:
                        k_e = torch.cat((kc[:, :, : arm.sink], kc[:, :, cut:end]), dim=2)
                        v_e = torch.cat((vc[:, :, : arm.sink], vc[:, :, cut:end]), dim=2)
                    else:
                        k_e, v_e = kc[:, :, cut:end], vc[:, :, cut:end]
                    s_e = torch.matmul(qt.float(), k_e.float().transpose(-2, -1)) * (1.0 / math.sqrt(qt.shape[-1]))
                    lse_e = torch.logsumexp(s_e, dim=-1, keepdim=True)
                    u_e = torch.matmul((s_e - lse_e).exp(), v_e.float())
                    if j in far_state_map:
                        fy, fz = far_state_map[j]
                        g = torch.sigmoid(fz.unsqueeze(-1) - lse_e)
                        out = (u_e + g * (fy - u_e)).to(qt.dtype)
                    else:
                        out = u_e.to(qt.dtype)
            else:
                out = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False)
            return out.transpose(1, 2)

        h = model.trunk(inp, noise, freq, depth, attend)
        assert call_idx[0] == len(layout)
        prev_h0 = h[:B]
        h1 = h[B:, 0]
        logit_fp32 = (h1 @ lm_w_t).float()

        if free_gen and p + 1 < L:
            if temperature <= 0.0:
                nxt = logit_fp32.argmax(dim=-1)
            else:
                probs = F.softmax(logit_fp32 / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
            ids[:, p + 1] = nxt

        if time_steps:
            ev_e.record()
            torch.cuda.synchronize()
            step_ms.append(ev_s.elapsed_time(ev_e))

        if return_logits:
            logits_list.append(logit_fp32)

    out = dict(ids=ids, step_ms=step_ms)
    if return_logits:
        out["logits"] = torch.stack(logits_list, dim=1)
    return out


def load_wikitext_val_and_test_tokens(tokenizer: Tokenizer, cache_dir: Path) -> List[int]:
    """Load concatenated WikiText-2 validation + test splits (~520K tokens) for 32 non-overlapping 8K windows."""
    from datasets import load_dataset
    all_toks: List[int] = []
    for split in ("test", "validation"):
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, cache_dir=str(cache_dir))
        text = "\n".join(x["text"] for x in ds if x["text"].strip())
        all_toks.extend(tokenizer.encode(text).ids)
    return all_toks


def build_non_overlapping_starts(corpus_len: int, window_len: int, n_docs: int, margin: int = 256) -> List[int]:
    """Construct `n_docs` strictly non-overlapping window start offsets with explicit corpus bounds check."""
    usable = corpus_len - margin - (window_len + 1)
    assert usable >= 0, f"Corpus too short ({corpus_len}) for window_len={window_len}"
    max_non_overlap = (corpus_len - margin) // (window_len + 1)
    assert n_docs <= max_non_overlap, (
        f"Cannot fit {n_docs} non-overlapping windows of length {window_len} in corpus_len={corpus_len} (max={max_non_overlap})"
    )
    stride = max(window_len + 1, usable // max(n_docs - 1, 1))
    starts = [margin + i * stride for i in range(n_docs)]
    # Verify strictly non-overlapping and strictly within bounds
    for i in range(n_docs):
        assert starts[i] + window_len + 1 <= corpus_len, f"Window {i} out of bounds: {starts[i]}+{window_len+1} > {corpus_len}"
        if i > 0:
            assert starts[i] >= starts[i - 1] + window_len + 1, f"Overlap between window {i-1} and {i}"
    return starts


def paired_ci95(diffs: List[float]) -> dict:
    n = len(diffs)
    mean_v = sum(diffs) / max(n, 1)
    if n <= 1:
        return dict(mean=round(mean_v, 6), se=0.0, ci95_lo=round(mean_v, 6), ci95_hi=round(mean_v, 6), n=n)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    # Exact two-sided t critical values for df=n-1 (common df table + normal approx)
    t_table = {3: 3.182, 7: 2.365, 15: 2.131, 31: 2.040}
    t_crit = t_table.get(n - 1, 1.96 if n >= 30 else 2.093)
    return dict(
        mean=round(mean_v, 6),
        se=round(se, 6),
        ci95_lo=round(mean_v - t_crit * se, 6),
        ci95_hi=round(mean_v + t_crit * se, 6),
        n=n,
    )


@torch.inference_mode()
def eval_32w_suite(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    total_len: int,
    decode_len: int,
    n_docs: int,
    kind: str,
    copy_src_pos: int = 256,
    copy_cue_len: int = 16,
    batch_eval: int = 4,
    explicit_starts: Optional[List[int]] = None,
) -> dict:
    """Evaluate `n_docs` strictly non-overlapping windows and save per-document arrays for full auditability."""
    starts = explicit_starts if explicit_starts is not None else build_non_overlapping_starts(len(tokens), total_len, n_docs)
    assert len(starts) == n_docs
    seqs = []
    for s in starts:
        seq = [0] + tokens[s : s + total_len]
        if kind == "copy":
            seq[-decode_len:] = seq[copy_src_pos : copy_src_pos + decode_len]
        elif kind == "copy_replaced":
            target_block = list(seq[copy_src_pos : copy_src_pos + decode_len])
            # Pick unrelated replacement far away from window [s, s + total_len]
            repl_start = (s + len(tokens) // 2) % (len(tokens) - decode_len - 10)
            seq[copy_src_pos : copy_src_pos + decode_len] = tokens[repl_start : repl_start + decode_len]
            seq[-decode_len:] = target_block
        seqs.append(seq)

    full = torch.tensor(seqs, device=device, dtype=torch.long)
    inp_ids = full[:, :-1]
    tgt_ids = full[:, 1:]
    n_prompt = total_len - decode_len
    score_offset = copy_cue_len if kind.startswith("copy") else 0
    score_start = n_prompt + score_offset
    scored_per_doc = total_len - score_start

    # Evaluate in chunks of `batch_eval` to control VRAM
    per_arm_nll: Dict[str, List[float]] = {a: [] for a in arm_names}
    per_arm_acc: Dict[str, List[float]] = {a: [] for a in arm_names}
    per_arm_agree_ref: Dict[str, List[float]] = {a: [] for a in arm_names}
    per_arm_kl_ref: Dict[str, List[float]] = {a: [] for a in arm_names}
    per_doc_ref_logits: List[torch.Tensor] = []  # store only needed per chunk, never full corpus

    for b0 in range(0, n_docs, batch_eval):
        b1 = min(n_docs, b0 + batch_eval)
        inp_c = inp_ids[b0:b1]
        tgt_c = tgt_ids[b0:b1, score_start:]
        B_c = inp_c.shape[0]
        banks = make_noise_banks(model, total_len, B_c, device, dtype)

        ref_logits_chunk = None
        for aname in arm_names:
            arm = ARMS[aname]
            cache, prev_h0, pre_logit = prefill_prompt(model, inp_c[:, :n_prompt], total_len, banks, arm)
            dec = decode_steps(model, inp_c, n_prompt, banks, cache, prev_h0, arm, far_backend)
            # Align logits: pre_logit predicts token at n_prompt, dec["logits"][:, i] predicts token at n_prompt+1+i
            # Wait: in eval_recurloop_gpu.py, dec["logits"] at index p predicts ids[:, p+1], i.e. tgt_ids[:, p]!
            # Let's verify exact alignment: inp_c[:, p] -> dec["logits"][:, p - n_prompt] predicts tgt_c[:, p - score_start]!
            # Specifically, `dec["logits"]` covers p = n_prompt .. total_len-1 (length decode_len), predicting tgt_ids[:, n_prompt:].
            lg = dec["logits"][:, score_offset:]  # [B_c, scored_per_doc, V]
            if aname == "reference":
                ref_logits_chunk = lg.clone()
            logp = F.log_softmax(lg, dim=-1)
            nll_tok = -logp.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)  # [B_c, scored_per_doc]
            acc_tok = (lg.argmax(dim=-1) == tgt_c).float()

            if ref_logits_chunk is not None:
                ref_logp = F.log_softmax(ref_logits_chunk, dim=-1)
                kl_tok = (ref_logp.exp() * (ref_logp - logp)).sum(dim=-1)
                ag_tok = (lg.argmax(dim=-1) == ref_logits_chunk.argmax(dim=-1)).float()
            else:
                kl_tok = torch.zeros_like(nll_tok)
                ag_tok = torch.ones_like(acc_tok)

            for i in range(B_c):
                per_arm_nll[aname].append(float(nll_tok[i].mean().item()))
                per_arm_acc[aname].append(float(acc_tok[i].mean().item()))
                per_arm_kl_ref[aname].append(float(kl_tok[i].mean().item()))
                per_arm_agree_ref[aname].append(float(ag_tok[i].mean().item()))
            del cache, prev_h0, pre_logit, dec, lg, logp
        del banks, ref_logits_chunk
        torch.cuda.empty_cache()

    ref_nll = per_arm_nll["reference"]
    ref_acc = per_arm_acc["reference"]
    last_nll = per_arm_nll.get("last")
    arms_out: Dict[str, Any] = {}
    for aname in arm_names:
        dnll_ref = [x - r for x, r in zip(per_arm_nll[aname], ref_nll)]
        dacc_ref_pp = [100.0 * (x - r) for x, r in zip(per_arm_acc[aname], ref_acc)]
        row: Dict[str, Any] = {
            "nll_mean": round(sum(per_arm_nll[aname]) / n_docs, 5),
            "acc_pct": round(100.0 * sum(per_arm_acc[aname]) / n_docs, 3),
            "hits": int(round(sum(per_arm_acc[aname]) * scored_per_doc)),
            "total_scored": n_docs * scored_per_doc,
            "dnll_vs_ref": paired_ci95(dnll_ref),
            "dacc_pp_vs_ref": paired_ci95(dacc_ref_pp),
            "kl_vs_ref_mean": round(sum(per_arm_kl_ref[aname]) / n_docs, 6),
            "agree_vs_ref_pct": round(100.0 * sum(per_arm_agree_ref[aname]) / n_docs, 3),
            "per_doc_nll": [round(x, 6) for x in per_arm_nll[aname]],
            "per_doc_acc": [round(x, 6) for x in per_arm_acc[aname]],
        }
        if last_nll is not None:
            dnll_last = [x - l for x, l in zip(per_arm_nll[aname], last_nll)]
            row["dnll_vs_last"] = paired_ci95(dnll_last)
        arms_out[aname] = row
        print(
            f"[{kind} L={total_len} n={n_docs}] {aname:24s} acc={row['acc_pct']:6.2f}% "
            f"dAcc={row['dacc_pp_vs_ref']['mean']:+6.2f}pp [{row['dacc_pp_vs_ref']['ci95_lo']:+.2f},{row['dacc_pp_vs_ref']['ci95_hi']:+.2f}] "
            f"dNLL={row['dnll_vs_ref']['mean']:+.5f} [{row['dnll_vs_ref']['ci95_lo']:+.5f},{row['dnll_vs_ref']['ci95_hi']:+.5f}]",
            flush=True,
        )

    return {
        "kind": kind,
        "total_len": total_len,
        "decode_len": decode_len,
        "n_docs": n_docs,
        "scored_per_doc": scored_per_doc,
        "starts": starts,
        "arms": arms_out,
    }


def fourgram_rep_rate(toks: List[int]) -> float:
    if len(toks) < 4:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 100.0 * (1.0 - len(set(grams)) / len(grams))


@torch.inference_mode()
def eval_freegen_detailed(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    prompt_len: int,
    gen_len: int,
    n_prompts: int,
    seeds: List[int],
    temperature: float = 0.8,
    batch_size: int = 8,
) -> dict:
    """Batched free generation with independent per-prefix RNGs, saving per-prefix KL (by quarter) and 4-gram rep."""
    total_len = prompt_len + gen_len
    starts = build_non_overlapping_starts(len(tokens), prompt_len, n_prompts)
    by_seed: Dict[str, Any] = {}

    for gseed in seeds:
        per_arm: Dict[str, Any] = {}
        for aname in arm_names:
            arm = ARMS[aname]
            per_prefix = []
            for p0 in range(0, n_prompts, batch_size):
                p1 = min(n_prompts, p0 + batch_size)
                B_c = p1 - p0
                ids = torch.zeros((B_c, total_len), device=device, dtype=torch.long)
                for bi, s in enumerate(starts[p0:p1]):
                    prompt = [0] + tokens[s : s + prompt_len - 1]
                    ids[bi, :prompt_len] = torch.tensor(prompt, device=device, dtype=torch.long)
                banks = make_noise_banks(model, total_len, B_c, device, dtype)

                cache, prev_h0, pre_logit = prefill_prompt(model, ids[:, :prompt_len], total_len, banks, arm)
                rngs = [torch.Generator(device=device).manual_seed(gseed + (p0 + bi) * 97) for bi in range(B_c)]
                for bi in range(B_c):
                    if temperature <= 0.0:
                        ids[bi, prompt_len] = pre_logit[bi].argmax()
                    else:
                        ids[bi, prompt_len] = torch.multinomial(
                            F.softmax(pre_logit[bi] / temperature, dim=-1), 1, generator=rngs[bi]
                        ).squeeze()

                # Batched autoregressive decode with per-prefix RNG sampling
                cfg = model.config
                ell = cfg.stage_depth
                depth = arm.depth
                layout = slot_layout(ell, depth)
                anchor_set = set(arm.anchors) if arm.anchors is not None else None
                use_merge = anchor_set is not None
                use_triton_edges = ids.is_cuda and use_merge and model.base.lm_head.weight.dtype in (torch.float16, torch.bfloat16)
                wte = model.get_input_embeddings()
                lm_w_t = model.base.lm_head.weight.T

                dec_logits_list = []
                for p in range(prompt_len, total_len):
                    e = wte(ids[:, p : p + 1])
                    boundary = ids[:, p - 1 : p].eq(1)
                    second = model.inject_feedback(e, prev_h0, boundary)
                    inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
                    noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0)
                    freq = model.base.freqs_cis[:, p : p + 1]
                    end = p + 1
                    far_state_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                    call_idx = [0]

                    def attend(q, key, val):
                        idx = call_idx[0]
                        call_idx[0] += 1
                        stage, t, j = layout[idx]
                        qt = q.transpose(1, 2).contiguous()
                        kt = key.transpose(1, 2)
                        vt = val.transpose(1, 2)
                        skey = (stage, t, j) if arm.kv_mode == "reference" else (stage, 0, j)
                        kc, vc = cache[skey]
                        kc[:, :, p : p + 1].copy_(kt)
                        vc[:, :, p : p + 1].copy_(vt)
                        if stage == "core" and use_merge and end > arm.sink + arm.window:
                            cut = end - arm.window
                            if t in anchor_set:
                                far_state_map[j] = far_state(qt, kc, vc, arm.sink, cut, backend=far_backend)
                            if use_triton_edges:
                                if j in far_state_map:
                                    fy, fz = far_state_map[j]
                                    out = edges_merge(qt, kc, vc, fy, fz, sink=arm.sink, window=arm.window, end_len=end)
                                else:
                                    out = edges_merge(qt, kc, vc, None, None, sink=arm.sink, window=arm.window, end_len=end)
                            else:
                                k_e = torch.cat((kc[:, :, : arm.sink], kc[:, :, cut:end]), dim=2) if arm.sink > 0 else kc[:, :, cut:end]
                                v_e = torch.cat((vc[:, :, : arm.sink], vc[:, :, cut:end]), dim=2) if arm.sink > 0 else vc[:, :, cut:end]
                                s_e = torch.matmul(qt.float(), k_e.float().transpose(-2, -1)) * (1.0 / math.sqrt(qt.shape[-1]))
                                lse_e = torch.logsumexp(s_e, dim=-1, keepdim=True)
                                u_e = torch.matmul((s_e - lse_e).exp(), v_e.float())
                                if j in far_state_map:
                                    fy, fz = far_state_map[j]
                                    out = (u_e + torch.sigmoid(fz.unsqueeze(-1) - lse_e) * (fy - u_e)).to(qt.dtype)
                                else:
                                    out = u_e.to(qt.dtype)
                        else:
                            out = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False)
                        return out.transpose(1, 2)

                    h = model.trunk(inp, noise, freq, depth, attend)
                    prev_h0 = h[:B_c]
                    logit_fp32 = (h[B_c:, 0] @ lm_w_t).float()
                    dec_logits_list.append(logit_fp32)
                    if p + 1 < total_len:
                        for bi in range(B_c):
                            if temperature <= 0.0:
                                ids[bi, p + 1] = logit_fp32[bi].argmax()
                            else:
                                ids[bi, p + 1] = torch.multinomial(
                                    F.softmax(logit_fp32[bi] / temperature, dim=-1), 1, generator=rngs[bi]
                                ).squeeze()

                dec_logits = torch.stack(dec_logits_list, dim=1)[:, :-1]  # [B_c, gen_len - 1, V]
                del cache, prev_h0, pre_logit
                torch.cuda.empty_cache()

                # Re-score generated trajectories with exact parallel reference
                ref_all = forward_parallel_ref(model, ids, banks)[:, prompt_len : total_len - 1]
                for bi in range(B_c):
                    lp_ref = F.log_softmax(ref_all[bi], dim=-1)
                    lp_arm = F.log_softmax(dec_logits[bi], dim=-1)
                    kl_vec = (lp_ref.exp() * (lp_ref - lp_arm)).sum(dim=-1)
                    q_sz = len(kl_vec) // 4
                    quarters = [round(float(kl_vec[q * q_sz : (q + 1) * q_sz].mean().item()), 5) for q in range(4)]
                    rep4 = round(fourgram_rep_rate(ids[bi, prompt_len:].tolist()), 2)
                    per_prefix.append({
                        "prefix_idx": p0 + bi,
                        "start": starts[p0 + bi],
                        "kl_mean": round(float(kl_vec.mean().item()), 5),
                        "kl_quarters": quarters,
                        "rep4_pct": rep4,
                    })
                del banks, ref_all, dec_logits, ids
                torch.cuda.empty_cache()

            kl_means = [x["kl_mean"] for x in per_prefix]
            reps = [x["rep4_pct"] for x in per_prefix]
            q_avg = [round(sum(x["kl_quarters"][q] for x in per_prefix) / len(per_prefix), 5) for q in range(4)]
            per_arm[aname] = {
                "kl_mean": round(sum(kl_means) / len(kl_means), 5),
                "kl_quarters_mean": q_avg,
                "rep4_mean_pct": round(sum(reps) / len(reps), 2),
                "rep4_median_pct": round(statistics.median(reps), 2),
                "rep4_max_pct": round(max(reps), 2),
                "per_prefix": per_prefix,
            }
            print(
                f"[freegen L={prompt_len}+{gen_len} T={temperature} s={gseed} n={n_prompts}] {aname:20s} "
                f"KL={per_arm[aname]['kl_mean']:.5f} Q={q_avg} 4g_rep={per_arm[aname]['rep4_mean_pct']:.2f}% (med {per_arm[aname]['rep4_median_pct']:.2f}%)",
                flush=True,
            )
        by_seed[f"seed_{gseed}"] = per_arm

    return {
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "n_prompts": n_prompts,
        "temperature": temperature,
        "starts": starts,
        "by_seed": by_seed,
    }


@torch.inference_mode()
def bench_full_request_e2e(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    configs: List[Tuple[int, int, int]],  # list of (B, prompt_len, gen_len)
    repeats: int = 3,
) -> dict:
    """TRUE end-to-end request benchmark (Codex #321 §4):
    Alternating full runs from start of prefill through 128 real decode steps with real position advance,
    K/V write, feedback update & greedy argmax. Records TTFT, step p50/p95, total request ms, and FULL peak VRAM!
    """
    out: Dict[str, Any] = {}
    for B, n_prompt, gen_len in configs:
        total_len = n_prompt + gen_len
        cfg_key = f"B{B}_L{n_prompt}+{gen_len}"
        # Build real WikiText-2 prompts for batch B
        starts = build_non_overlapping_starts(len(tokens), n_prompt, B)
        prompt_seqs = [[0] + tokens[s : s + n_prompt - 1] for s in starts]
        prompt_t = torch.tensor(prompt_seqs, device=device, dtype=torch.long)
        banks = make_noise_banks(model, total_len, B, device, dtype)

        # Determine which arms fit safely in VRAM (avoid OOM crashing the container)
        free_b, total_b = torch.cuda.mem_get_info()
        H, D = model.config.hidden_size // 128, 128
        elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        run_arms = []
        skipped: Dict[str, str] = {}
        for aname in arm_names:
            arm = ARMS[aname]
            slots = model.config.stage_depth * (2 + (arm.prefill_depth if arm.kv_mode == "reference" else 1))
            est_kv = 2 * model.config.passes * B * H * total_len * D * elem * slots
            if est_kv > int(free_b * 0.78):
                skipped[aname] = f"oom_guard_est_kv_{round(est_kv/(1024**2),1)}MB"
            else:
                run_arms.append(aname)

        # Warmup each arm once
        ref_check_logits = None
        logit_checks: Dict[str, float] = {}
        for aname in run_arms:
            arm = ARMS[aname]
            ids = torch.zeros((B, total_len), device=device, dtype=torch.long)
            ids[:, :n_prompt] = prompt_t
            cache, prev_h0, pre_logit = prefill_prompt(model, ids[:, :n_prompt], total_len, banks, arm)
            ids[:, n_prompt] = pre_logit.argmax(dim=-1)
            dec = decode_steps(model, ids, n_prompt, banks, cache, prev_h0, arm, far_backend, free_gen=True, temperature=0.0, return_logits=(aname == "reference"))
            if aname == "reference":
                ref_check_logits = dec["logits"][:, :4].clone()
            del cache, prev_h0, pre_logit, dec, ids
        torch.cuda.empty_cache()

        # Verify eager decode equivalence on 4 positions against uncached parallel forward (reference arm)
        if ref_check_logits is not None and B == 1:
            ids_chk = torch.zeros((1, n_prompt + 4), device=device, dtype=torch.long)
            ids_chk[:, :n_prompt] = prompt_t
            cache_c, prev_c, pre_c = prefill_prompt(model, ids_chk[:, :n_prompt], n_prompt + 4, banks, ARMS["reference"])
            ids_chk[:, n_prompt] = pre_c.argmax(dim=-1)
            dec_c = decode_steps(model, ids_chk, n_prompt, banks, cache_c, prev_c, ARMS["reference"], far_backend, free_gen=True, temperature=0.0, return_logits=True)
            par_c = forward_parallel_ref(model, dec_c["ids"], [b[:, :n_prompt + 4] for b in banks])[:, n_prompt:]
            lp_p = F.log_softmax(par_c, dim=-1)
            lp_d = F.log_softmax(dec_c["logits"], dim=-1)
            logit_checks["ref_e2e_vs_parallel_kl"] = round(float((lp_p.exp() * (lp_p - lp_d)).sum(-1).mean().item()), 6)
            logit_checks["ref_e2e_vs_parallel_agree"] = round(float((par_c.argmax(-1) == dec_c["logits"].argmax(-1)).float().mean().item()), 4)
            del cache_c, prev_c, pre_c, dec_c, par_c
            torch.cuda.empty_cache()

        # Alternating full-request measurement
        rec: Dict[str, Dict[str, Any]] = {
            a: {"ttft_ms": [], "total_ms": [], "step_p50_ms": [], "step_p95_ms": [], "peak_vram_mb": [], "kv_mb": 0.0}
            for a in run_arms
        }
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_prefill = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)

        for r in range(repeats):
            order = run_arms if r % 2 == 0 else list(reversed(run_arms))
            for aname in order:
                arm = ARMS[aname]
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                ids = torch.zeros((B, total_len), device=device, dtype=torch.long)
                ids[:, :n_prompt] = prompt_t

                ev_start.record()
                cache, prev_h0, pre_logit = prefill_prompt(model, ids[:, :n_prompt], total_len, banks, arm)
                ids[:, n_prompt] = pre_logit.argmax(dim=-1)
                ev_prefill.record()
                dec = decode_steps(
                    model, ids, n_prompt, banks, cache, prev_h0, arm, far_backend,
                    free_gen=True, temperature=0.0, time_steps=True, return_logits=False,
                )
                ev_end.record()
                torch.cuda.synchronize()

                ttft = ev_start.elapsed_time(ev_prefill)
                total = ev_start.elapsed_time(ev_end)
                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                kv_mb = kv_bytes_for_cache(cache) / (1024 * 1024)
                s_ms = sorted(dec["step_ms"])
                p50 = s_ms[len(s_ms) // 2]
                p95 = s_ms[min(len(s_ms) - 1, int(math.ceil(0.95 * len(s_ms))) - 1)]

                rec[aname]["ttft_ms"].append(round(ttft, 2))
                rec[aname]["total_ms"].append(round(total, 2))
                rec[aname]["step_p50_ms"].append(round(p50, 3))
                rec[aname]["step_p95_ms"].append(round(p95, 3))
                rec[aname]["peak_vram_mb"].append(round(peak_mb, 1))
                rec[aname]["kv_mb"] = round(kv_mb, 1)
                del cache, prev_h0, pre_logit, dec, ids

        base_arm = "reference" if "reference" in rec else "last"
        base_tot = statistics.median(rec[base_arm]["total_ms"])
        base_step = statistics.median(rec[base_arm]["step_p50_ms"])
        arms_summary: Dict[str, Any] = {}
        for aname in run_arms:
            d = rec[aname]
            ttft_m = round(statistics.median(d["ttft_ms"]), 2)
            tot_m = round(statistics.median(d["total_ms"]), 2)
            st50_m = round(statistics.median(d["step_p50_ms"]), 3)
            st95_m = round(statistics.median(d["step_p95_ms"]), 3)
            pk_m = round(max(d["peak_vram_mb"]), 1)
            arms_summary[aname] = {
                "ttft_p50_ms": ttft_m,
                "step_p50_ms": st50_m,
                "step_p95_ms": st95_m,
                "total_request_p50_ms": tot_m,
                "total_saved_vs_base_pct": round(100.0 * (base_tot - tot_m) / base_tot, 2),
                "step_saved_vs_base_pct": round(100.0 * (base_step - st50_m) / base_step, 2),
                "full_peak_vram_mb": pk_m,
                "kv_mb": d["kv_mb"],
                "raw": d,
            }
            print(
                f"[E2E {cfg_key}] {aname:24s} TTFT={ttft_m:7.1f}ms step50={st50_m:6.2f}ms "
                f"TOTAL={tot_m:8.1f}ms ({arms_summary[aname]['total_saved_vs_base_pct']:+5.2f}%) "
                f"peak={pk_m:7.1f}MB kv={d['kv_mb']:6.1f}MB",
                flush=True,
            )

        out[cfg_key] = {
            "B": B, "prompt_len": n_prompt, "gen_len": gen_len,
            "base_arm": base_arm, "repeats": repeats,
            "logit_checks": logit_checks, "skipped": skipped, "arms": arms_summary,
        }
        del banks, prompt_t
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def profile_step_a100(
    model,
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    batches: List[int] = [1, 4],
    total_len: int = 8192,
) -> dict:
    """Profile exact CUDA kernel breakdown of one decode step (Codex #321 §4 for A100 B=1 vs B=4)."""
    out: Dict[str, Any] = {}
    for B in batches:
        for aname in ("last", "last_merge_4anc", "last_merge_3anc_135"):
            arm = ARMS[aname]
            H, D = model.config.hidden_size // 128, 128
            ell = model.config.stage_depth
            # Pre-allocate compact cache directly (fast setup without 8K prefill overhead)
            cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
            for stage in ("prelude", "core", "coda"):
                for j in range(ell):
                    cache[(stage, 0, j)] = (
                        torch.randn(model.config.passes * B, H, total_len, D, device=device, dtype=dtype) * 0.1,
                        torch.randn(model.config.passes * B, H, total_len, D, device=device, dtype=dtype) * 0.1,
                    )
            banks = make_noise_banks(model, total_len, B, device, dtype)
            ids = torch.randint(10, 1000, (B, total_len), device=device, dtype=torch.long)
            prev_h0 = torch.randn(B, 1, model.config.hidden_size, device=device, dtype=dtype) * 0.1

            # Warmup 2 steps
            decode_steps(model, ids[:, :total_len - 1], total_len - 3, banks, cache, prev_h0, arm, far_backend, return_logits=False)
            torch.cuda.synchronize()

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                decode_steps(model, ids, total_len - 1, banks, cache, prev_h0, arm, far_backend, return_logits=False)
                torch.cuda.synchronize()

            buckets = {"gemm_linear": 0.0, "attention_sdpa": 0.0, "triton_merge": 0.0, "norms_elementwise": 0.0, "memcpy_copy": 0.0, "other": 0.0}
            total_us = 0.0
            for ev in prof.key_averages():
                us = float(getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)))
                if us <= 0:
                    continue
                total_us += us
                k = ev.key.lower()
                if "far_merge" in k or "edges_merge" in k or "triton" in k or "_far_state" in k:
                    buckets["triton_merge"] += us
                elif "flash" in k or "fmha" in k or "sdpa" in k or "efficient_attention" in k or "attention" in k:
                    buckets["attention_sdpa"] += us
                elif "gemm" in k or "cublas" in k or "cutlass" in k or "gemv" in k or "matmul" in k or "nvjet" in k:
                    buckets["gemm_linear"] += us
                elif "copy" in k or "memcpy" in k or "cat" in k or "slice" in k or "transpose" in k:
                    buckets["memcpy_copy"] += us
                elif "norm" in k or "elementwise" in k or "silu" in k or "mul" in k or "add" in k or "rotary" in k or "vectorized" in k or "reduce" in k:
                    buckets["norms_elementwise"] += us
                else:
                    buckets["other"] += us

            total_ms = total_us / 1000.0
            summary = {
                "total_cuda_kernel_ms": round(total_ms, 3),
                "buckets_ms": {k: round(v / 1000.0, 3) for k, v in buckets.items()},
                "buckets_pct": {k: round(100.0 * v / max(total_us, 1e-6), 2) for k, v in buckets.items()},
            }
            out[f"B{B}_{aname}"] = summary
            print(f"[PROFILE B={B} {aname:20s}] total_cuda={total_ms:.2f}ms | pct={summary['buckets_pct']}", flush=True)
            del cache, banks, ids, prev_h0
            torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def bench_cudagraph_steps(
    model,
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    batches: List[int],
    total_len: int = 8192,
    repeats: int = 25,
) -> Dict[str, Any]:
    """Capture 1-step decode in CUDA Graph and benchmark compact arms in strictly alternating order."""
    cfg = model.config
    ell = cfg.stage_depth
    H, D = cfg.hidden_size // 128, 128
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T
    p = total_len - 1
    end = total_len
    out: Dict[str, Any] = {}

    for batch in batches:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        keys_compact = [(st, 0, j) for st in ("prelude", "core", "coda") for j in range(ell)]
        cache_last = {
            k: (
                torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype) * 0.1,
                torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype) * 0.1,
            )
            for k in keys_compact
        }
        kv_mb = round(kv_bytes_for_cache(cache_last) / (1024 * 1024), 1)
        tok_p = torch.randint(10, 1000, (batch, 1), device=device, dtype=torch.long)
        tok_prev = torch.randint(10, 1000, (batch, 1), device=device, dtype=torch.long)
        prev_h0 = torch.randn((batch, 1, cfg.hidden_size), device=device, dtype=dtype) * 0.1
        banks = make_noise_banks(model, total_len, batch, device, dtype)
        noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0)
        freq = model.base.freqs_cis[:, p : p + 1]

        def build_step_fn(arm: ArmSpec):
            layout = slot_layout(ell, arm.depth)
            anchor_set = set(arm.anchors) if arm.anchors is not None else None
            use_merge = anchor_set is not None
            cut = end - arm.window

            def step():
                e = wte(tok_p)
                boundary = tok_prev.eq(1)
                second = model.inject_feedback(e, prev_h0, boundary)
                inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
                far_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                call_idx = [0]

                def attend(q, key, val):
                    idx = call_idx[0]
                    call_idx[0] += 1
                    stage, t, j = layout[idx]
                    qt = q.transpose(1, 2).contiguous()
                    kt = key.transpose(1, 2)
                    vt = val.transpose(1, 2)
                    kc, vc = cache_last[(stage, 0, j)]
                    kc[:, :, p : p + 1].copy_(kt)
                    vc[:, :, p : p + 1].copy_(vt)
                    if stage == "core" and use_merge and end > arm.sink + arm.window:
                        if t in anchor_set:
                            far_map[j] = far_state(qt, kc, vc, arm.sink, cut, backend=far_backend)
                        if j in far_map:
                            fy, fz = far_map[j]
                            out_a = edges_merge(qt, kc, vc, fy, fz, sink=arm.sink, window=arm.window, end_len=end)
                        else:
                            out_a = edges_merge(qt, kc, vc, None, None, sink=arm.sink, window=arm.window, end_len=end)
                    else:
                        out_a = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False)
                    return out_a.transpose(1, 2)

                h = model.trunk(inp, noise, freq, arm.depth, attend)
                return (h[batch:, 0] @ lm_w_t).float()

            return step

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs: Dict[str, torch.cuda.CUDAGraph] = {}
        samples: Dict[str, List[float]] = {a: [] for a in arm_names}
        with torch.cuda.stream(stream):
            for aname in arm_names:
                fn = build_step_fn(ARMS[aname])
                for _ in range(3):
                    fn()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    _ = fn()
                g.replay()
                graphs[aname] = g
                del fn
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for r in range(repeats):
                shift = r % len(arm_names)
                for aname in arm_names[shift:] + arm_names[:shift]:
                    s_ev.record()
                    graphs[aname].replay()
                    e_ev.record()
                    e_ev.synchronize()
                    samples[aname].append(s_ev.elapsed_time(e_ev))
        torch.cuda.current_stream().wait_stream(stream)

        base_p50 = statistics.median(samples[arm_names[0]])
        b_res: Dict[str, Any] = {}
        for aname in arm_names:
            ms_a = samples[aname]
            p50 = statistics.median(ms_a)
            p95 = sorted(ms_a)[math.ceil(0.95 * len(ms_a)) - 1]
            b_res[aname] = {
                "decode_p50_ms": round(p50, 3),
                "decode_p95_ms": round(p95, 3),
                "tok_per_s": round(1000.0 * batch / p50, 2),
                "saved_vs_last_pct": round(100.0 * (base_p50 - p50) / base_p50, 2),
                "kv_mb": kv_mb,
            }
            print(
                f"[CUDAGRAPH B={batch} L={total_len}] {aname:22s} p50={p50:6.2f}ms p95={p95:6.2f}ms "
                f"({b_res[aname]['saved_vs_last_pct']:+5.2f}% vs {arm_names[0]})",
                flush=True,
            )
        out[f"B{batch}_L{total_len}"] = b_res
        del graphs, cache_last, banks, tok_p, tok_prev, prev_h0
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="zgcagi/Recurloop-1.3B")
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--cache-dir", type=Path, default=Path("/cache/hf"))
    ap.add_argument(
        "--suite",
        choices=(
            "l4_e2e_b1",
            "l4_e2e_b2",
            "l4_cudagraph_3anc",
            "a100_profile_pre6",
            "a100_profile_e2e_b1",
            "a100_e2e_b4",
            "a100_pre6_qual",
            "qual_32w_4k",
            "qual_32w_8k_text",
            "qual_32w_8k_copy",
            "freegen_16p",
        ),
        required=True,
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.out.exists():
        ap.error(f"Refusing to overwrite existing file: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    from huggingface_hub import snapshot_download
    local_dir = Path(snapshot_download(args.model, cache_dir=str(args.cache_dir)))
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir), trust_remote_code=True, torch_dtype=dtype, use_safetensors=True,
    ).to(device).eval()
    tokenizer = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    tokens = load_wikitext_val_and_test_tokens(tokenizer, args.cache_dir)
    far_backend = detect_far_backend(str(device), dtype)
    print(f"Loaded {args.model} on {torch.cuda.get_device_name(0)} | corpus_tokens={len(tokens)} | far_backend={far_backend}", flush=True)

    result: Dict[str, Any] = {
        "script": "eval_planA_prime.py",
        "model": args.model,
        "suite": args.suite,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "far_backend": far_backend,
        "corpus_tokens": len(tokens),
    }

    if args.suite == "l4_e2e_b1":
        e2e_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "last_short_T4", "ref_T4_both",
            "last_pre6_dec8_3anc_135",
        ]
        result["e2e_requests_4k"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(1, 4096, 128)], repeats=2,
        )
        result["e2e_requests_8k"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(1, 8064, 128)], repeats=3,
        )

    elif args.suite == "l4_e2e_b2":
        e2e_arms = [
            "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "last_short_T4", "last_pre6_dec8_3anc_135",
        ]
        result["e2e_requests_8k_b2"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(2, 8064, 128)], repeats=3,
        )

    elif args.suite == "l4_cudagraph_3anc":
        cg_arms = ["last", "last_merge_4anc", "last_merge_3anc_135", "last_merge_3anc_035", "last_merge_2anc_14"]
        result["cudagraph_step_L8192"] = bench_cudagraph_steps(
            model, cg_arms, device, dtype, far_backend, batches=[1, 2], total_len=8192, repeats=25,
        )

    elif args.suite == "a100_profile_pre6":
        result["cuda_step_profile_L8192"] = profile_step_a100(model, device, dtype, far_backend, batches=[1, 4], total_len=8192)
        e2e_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_2anc_14", "ref_T4_both", "last_pre6_dec8", "last_pre6_dec8_4anc", "last_pre6_dec8_3anc_135",
        ]
        result["e2e_requests_a100"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(1, 8064, 128), (4, 8064, 128)], repeats=2,
        )
        pre6_arms = ["reference", "last", "last_pre6_dec8", "last_pre6_dec8_4anc", "last_pre6_dec8_3anc_135", "ref_T4_both"]
        result["pre6_text_L4096_16w"] = eval_32w_suite(
            model, tokens, pre6_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=16, kind="text", batch_eval=4,
        )
        result["pre6_copy_L4096_16w"] = eval_32w_suite(
            model, tokens, pre6_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=16, kind="copy", copy_src_pos=512, batch_eval=4,
        )

    elif args.suite == "a100_profile_e2e_b1":
        result["cuda_step_profile_L8192"] = profile_step_a100(model, device, dtype, far_backend, batches=[1, 4], total_len=8192)
        cg_arms = ["last", "last_merge_4anc", "last_merge_3anc_135", "last_merge_3anc_035", "last_merge_2anc_14"]
        result["cudagraph_step_L8192"] = bench_cudagraph_steps(
            model, cg_arms, device, dtype, far_backend, batches=[1, 4], total_len=8192, repeats=25,
        )
        e2e_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_2anc_14", "ref_T4_both", "last_pre6_dec8", "last_pre6_dec8_4anc", "last_pre6_dec8_3anc_135",
        ]
        result["e2e_requests_a100_b1"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(1, 8064, 128)], repeats=2,
        )

    elif args.suite == "a100_e2e_b4":
        e2e_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_2anc_14", "ref_T4_both", "last_pre6_dec8", "last_pre6_dec8_4anc", "last_pre6_dec8_3anc_135",
        ]
        result["e2e_requests_a100_b4"] = bench_full_request_e2e(
            model, tokens, e2e_arms, device, dtype, far_backend,
            configs=[(4, 8064, 128)], repeats=2,
        )

    elif args.suite == "a100_pre6_qual":
        pre6_arms = ["reference", "last", "last_pre6_dec8", "last_pre6_dec8_4anc", "last_pre6_dec8_3anc_135", "ref_T4_both"]
        result["pre6_text_L4096_16w"] = eval_32w_suite(
            model, tokens, pre6_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=16, kind="text", batch_eval=8,
        )
        result["pre6_copy_L4096_16w"] = eval_32w_suite(
            model, tokens, pre6_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=16, kind="copy", copy_src_pos=512, batch_eval=8,
        )

    elif args.suite == "qual_32w_4k":
        q_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "ref_T4_both",
        ]
        result["text_L4096_32w"] = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=32, kind="text", batch_eval=8,
        )
        copy_res = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=32, kind="copy", copy_src_pos=512, batch_eval=8,
        )
        result["copy_L4096_32w"] = copy_res
        result["copy_replaced_L4096_same16w"] = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=16, kind="copy_replaced", copy_src_pos=512, batch_eval=8,
            explicit_starts=copy_res["starts"][:16],
        )

    elif args.suite == "qual_32w_8k_text":
        q_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "ref_T4_both",
        ]
        result["text_L8192_32w"] = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=32, kind="text", batch_eval=4,
        )

    elif args.suite == "qual_32w_8k_copy":
        q_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "ref_T4_both",
        ]
        copy_res = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=32, kind="copy", copy_src_pos=1024, batch_eval=4,
        )
        result["copy_L8192_32w"] = copy_res
        result["copy_replaced_L8192_same16w"] = eval_32w_suite(
            model, tokens, q_arms, device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=16, kind="copy_replaced", copy_src_pos=1024, batch_eval=4,
            explicit_starts=copy_res["starts"][:16],
        )

    elif args.suite == "freegen_16p":
        fg_arms = [
            "reference", "last", "last_merge_4anc", "last_merge_3anc_135",
            "last_merge_3anc_035", "last_merge_2anc_14", "ref_T4_both",
        ]
        result["freegen_L1024_16p_2seeds"] = eval_freegen_detailed(
            model, tokens, fg_arms, device, dtype, far_backend,
            prompt_len=1024, gen_len=256, n_prompts=16, seeds=[1234, 5678], temperature=0.8, batch_size=8,
        )
        result["freegen_L4096_8p_s1234"] = eval_freegen_detailed(
            model, tokens, fg_arms, device, dtype, far_backend,
            prompt_len=4096, gen_len=256, n_prompts=8, seeds=[1234], temperature=0.8, batch_size=4,
        )

    result["elapsed_sec"] = round(time.monotonic() - t0, 2)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"SAVED {args.out} ({result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
