"""Stage A2: End-to-End GPU Acceptance Suite for Plan A (#309 last-loop KV + #305 far transfer + #317 2-anchors).

Supports both `zgcagi/Recurloop-113M` (stage_depth=2, max_pos=2048) and
`zgcagi/Recurloop-1.3B` (stage_depth=8, max_pos=8192) on GPU.

Arms:
  - reference                : full per-iteration KV cache (40 slots on 113M, 160 slots on 1.3B)
  - last                     : 1 core KV slot overwritten each loop (12/40 = 30% on 113M, 48/160 = 30% on 1.3B)
  - last_w8                  : `last` + tiny W=8 recent own-loop KV ring buffer (Claude #317 §2.1)
  - last_merge_4anc          : `last` + far-transfer anchors (0, 1, 3, 5), sink=64, window=128 (Codex #305)
  - last_merge_2anc_14       : `last` + far-transfer anchors (1, 4), sink=64, window=128 (Claude #317 §2.4; t=0 near-only)
  - last_merge_2anc_03       : `last` + far-transfer anchors (0, 3), sink=64, window=128 (Claude #317 §2.4)
  - last_merge_2anc_14_w64   : `last` + far-transfer anchors (1, 4), sink=0, window=64 (ablation vs sink=64)
  - last_short_T4            : `last` with T=4 core loops at decode (Codex #314 mandatory control)
  - split_exact              : exact split + Triton edge-merge on every loop (correctness check vs `last`)

Evaluations:
  1. Pre-flight correctness checks:
     - exact parity: `reference` prefill+decode vs full parallel causal forward
     - exact split : `split_exact` vs `last`
     - causality   : suffix substitution leaves prompt KV cache & pass-0 feedback unchanged
  2. Quality suite (log-probs always computed in FP32!):
     - Natural text continuation (WikiText-2 test non-overlapping documents) with paired SE & 95% CI
     - Long-range copying + replaced-source control (verifying far-KV dependence)
     - Two-similar-keys & stale-vs-updated-key conflict test (Codex #314 §6A)
     - Free generation (256 tokens, greedy + sampled T=0.8) re-scored by exact `reference` (KL by quarters + 4-gram rep)
  3. End-to-end GPU latency, memory & attention-share profiling (`Recurloop-1.3B` BF16):
     - TTFT, decode p50/p95/mean ms/tok, tok/s, total request ms, KV-only MB, peak VRAM MB
     - Attention-time share (`attn_ms / step_ms`) measured with CUDA events inside real model execution
     - Batch scaling (`B=1, 4, 8`) demonstrating VRAM headroom from 30% KV cache
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from triton_far_merge import detect_far_backend, edges_merge, far_state


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kv_mode: str            # "reference" | "last" | "last_w8"
    depth: int = 8
    anchors: Optional[Tuple[int, ...]] = None
    sink: int = 64
    window: int = 128
    own_window: int = 0     # W_own for last_w8


ARMS: Dict[str, ArmSpec] = {
    "reference": ArmSpec("reference", "reference", depth=8),
    "last": ArmSpec("last", "last", depth=8),
    "last_w8": ArmSpec("last_w8", "last_w8", depth=8, own_window=8),
    "split_exact": ArmSpec("split_exact", "last", depth=8, anchors=(0, 1, 2, 3, 4, 5, 6, 7), sink=64, window=128),
    "last_merge_4anc": ArmSpec("last_merge_4anc", "last", depth=8, anchors=(0, 1, 3, 5), sink=64, window=128),
    "last_merge_2anc_14": ArmSpec("last_merge_2anc_14", "last", depth=8, anchors=(1, 4), sink=64, window=128),
    "last_merge_2anc_03": ArmSpec("last_merge_2anc_03", "last", depth=8, anchors=(0, 3), sink=64, window=128),
    "last_merge_2anc_14_w64": ArmSpec("last_merge_2anc_14_w64", "last", depth=8, anchors=(1, 4), sink=0, window=64),
    "last_short_T4": ArmSpec("last_short_T4", "last", depth=4),
}


def slot_layout(stage_depth: int, core_depth: int) -> List[Tuple[str, int, int]]:
    """Order of attention calls inside one Recurloop trunk pass: prelude, depth*core, coda."""
    layout = [("prelude", 0, j) for j in range(stage_depth)]
    layout += [("core", t, j) for t in range(core_depth) for j in range(stage_depth)]
    layout += [("coda", 0, j) for j in range(stage_depth)]
    return layout


def make_noise_banks(model, length: int, batch: int, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
    """Deterministic per-position initial noise banks generated on CPU FP32 (matches Claude/Codex) then cast."""
    cfg = model.config
    # Generate on CPU in float32 so RNG stream matches CPU reference regardless of GPU device/dtype.
    dummy = torch.empty(1, cfg.max_position_embeddings, cfg.hidden_size, dtype=torch.float32, device="cpu")
    banks = []
    for k in range(cfg.passes):
        b_cpu = model.initial(dummy, 0, k)[:, :length]
        banks.append(b_cpu.to(device=device, dtype=dtype).expand(batch, -1, -1).contiguous())
    return banks


@torch.inference_mode()
def forward_parallel_ref(model, ids: torch.Tensor, banks: List[torch.Tensor]) -> torch.Tensor:
    """Exact full-sequence causal reference forward using the same noise banks. Returns FP32 logits (B, L, V)."""
    cfg = model.config
    e = model.get_input_embeddings()(ids)
    L = ids.size(1)
    boundary = F.pad(ids[:, :-1].eq(1), (1, 0), value=True)
    freq = model.base.freqs_cis[:, :L]
    h = None
    for k in range(cfg.passes):
        second = e if h is None else model.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
        h = model.trunk(torch.stack((e, second), -2), banks[k], freq, cfg.core_iterations)
    return (h @ model.base.lm_head.weight.T).float()


def kv_bytes_for_cache(cache: dict, own_buf: Optional[dict] = None) -> int:
    total = 0
    for k_t, v_t in cache.values():
        total += k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()
    if own_buf:
        for k_t, v_t in own_buf.values():
            total += k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()
    return total


@torch.inference_mode()
def prefill_prompt(
    model,
    prompt_ids: torch.Tensor,
    max_total_len: int,
    banks: List[torch.Tensor],
    arm: ArmSpec,
) -> Tuple[dict, Optional[dict], torch.Tensor, torch.Tensor]:
    """Causal parallel prefill over prompt_ids (B, n), pre-allocating KV cache up to max_total_len.

    Returns:
      cache      : dict mapping physical slot key -> (K, V) of shape (2*B, H, max_total_len, D)
      own_buf    : optional dict for last_w8 mapping (t, j) -> (K, V) of shape (2*B, H, W_own, D)
      prev_h0    : pass-0 hidden state at position n-1, shape (B, 1, d)
      last_logit : FP32 logits at position n-1 (predicting token n), shape (B, V)
    """
    cfg = model.config
    B, n = prompt_ids.shape
    ell = cfg.stage_depth
    depth = cfg.core_iterations  # Prompt prefill always uses full model depth (8)
    layout = slot_layout(ell, depth)

    e = model.get_input_embeddings()(prompt_ids)
    freq = model.base.freqs_cis[:, :n]
    boundary = F.pad(prompt_ids[:, :-1].eq(1), (1, 0), value=True)
    H, D = cfg.hidden_size // 128, 128

    cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    own_buf: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]] = {} if arm.own_window > 0 else None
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

            if own_buf is not None and stage == "core" and t < depth - 1:
                okey = (t, j)
                w = arm.own_window
                if okey not in own_buf:
                    own_buf[okey] = (
                        kt.new_empty(cfg.passes * B, H, w, D),
                        vt.new_empty(cfg.passes * B, H, w, D),
                    )
                # Copy last min(n, w) prompt positions into ring slots indexed by pos % w
                start_p = max(0, n - w)
                ko, vo = own_buf[okey]
                for pos in range(start_p, n):
                    r = pos % w
                    ko[_k * B : (_k + 1) * B, :, r].copy_(kt[:, :, pos])
                    vo[_k * B : (_k + 1) * B, :, r].copy_(vt[:, :, pos])

            return F.scaled_dot_product_attention(qt, kt, vt, is_causal=True).transpose(1, 2)

        h = model.trunk(torch.stack((e, second), -2), banks[k][:, :n], freq, depth, capture)
        assert call_idx[0] == len(layout)
        if k == 0:
            prev_h0 = h[:, n - 1 : n].clone()

    last_logit = (h[:, n - 1] @ model.base.lm_head.weight.T).float()
    return cache, own_buf, prev_h0, last_logit


@torch.inference_mode()
def decode_steps(
    model,
    ids: torch.Tensor,
    n_prompt: int,
    banks: List[torch.Tensor],
    cache: dict,
    own_buf: Optional[dict],
    prev_h0: torch.Tensor,
    arm: ArmSpec,
    far_backend: str,
    free_gen: bool = False,
    temperature: float = 0.0,
    gen_seed: int = 1234,
    time_steps: bool = False,
    profile_attn: bool = False,
    return_logits: bool = True,
) -> dict:
    """Decode positions p = n_prompt .. L - 1 one token at a time using pre-allocated GPU KV cache.

    When `free_gen=False` (teacher-forced), reads token `ids[:, p]` at step `p` and records logits
    predicting `ids[:, p + 1]`. Note: `last_logit` from `prefill_prompt` predicts `ids[:, n_prompt]`;
    this function outputs logits for positions `n_prompt .. L - 1` (shape `(B, L - n_prompt, V)`).
    When `free_gen=True`, `ids[:, n_prompt:]` is filled autoregressively starting from token sampled
    from prefill's last_logit (caller sets `ids[:, n_prompt]` before calling or passes initial ids).
    """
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
    attn_step_ms: List[float] = []
    ev_s = torch.cuda.Event(enable_timing=True) if time_steps else None
    ev_e = torch.cuda.Event(enable_timing=True) if time_steps else None
    a_ev_s = torch.cuda.Event(enable_timing=True) if profile_attn else None
    a_ev_e = torch.cuda.Event(enable_timing=True) if profile_attn else None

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
        attn_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []

        def attend(q, key, val):
            if profile_attn:
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()

            idx = call_idx[0]
            call_idx[0] += 1
            stage, t, j = layout[idx]
            qt = q.transpose(1, 2).contiguous()
            kt = key.transpose(1, 2)
            vt = val.transpose(1, 2)

            skey = (stage, t, j) if arm.kv_mode == "reference" else (stage, 0, j)
            kc, vc = cache[skey]
            # Write current token to scratch/permanent slot p (last loop survives for future tokens).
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
                    # Exact FP32/dense path (used in FP32 quality verification or CPU)
                    if arm.sink > 0:
                        k_e = torch.cat((kc[:, :, : arm.sink], kc[:, :, cut:end]), dim=2)
                        v_e = torch.cat((vc[:, :, : arm.sink], vc[:, :, cut:end]), dim=2)
                    else:
                        k_e, v_e = kc[:, :, cut:end], vc[:, :, cut:end]
                    s_loc = (qt.float() @ k_e.float().transpose(-2, -1)) / math.sqrt(128)
                    u_loc = s_loc.softmax(-1) @ v_e.float()
                    z_loc = s_loc.logsumexp(-1, keepdim=True)
                    if j in far_state_map:
                        fy, fz = far_state_map[j]
                        out = (u_loc + torch.sigmoid(fz.float().reshape_as(z_loc) - z_loc) * (fy.float() - u_loc)).to(qt.dtype)
                    else:
                        out = u_loc.to(qt.dtype)
            elif stage == "core" and own_buf is not None and t < depth - 1 and p > 0:
                # Claude #317 §2.1: keep own-loop KV for last W_own past positions, last-loop KV for older.
                w = arm.own_window
                start_own = max(0, p - w)
                n_own = p - start_own
                ko, vo = own_buf[(t, j)]
                ring_idx = [pos % w for pos in range(start_own, p)]
                k_own = ko[:, :, ring_idx]
                v_own = vo[:, :, ring_idx]
                if start_own > 0:
                    k_full = torch.cat((kc[:, :, :start_own], k_own, kt), dim=2)
                    v_full = torch.cat((vc[:, :, :start_own], v_own, vt), dim=2)
                else:
                    k_full = torch.cat((k_own, kt), dim=2)
                    v_full = torch.cat((v_own, vt), dim=2)
                out = F.scaled_dot_product_attention(qt, k_full, v_full)
                # Save current token's own-loop KV into ring buffer at p % w
                ko[:, :, p % w].copy_(kt[:, :, 0])
                vo[:, :, p % w].copy_(vt[:, :, 0])
            else:
                out = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end])
                if stage == "core" and own_buf is not None and t < depth - 1:
                    ko, vo = own_buf[(t, j)]
                    ko[:, :, p % arm.own_window].copy_(kt[:, :, 0])
                    vo[:, :, p % arm.own_window].copy_(vt[:, :, 0])

            if profile_attn:
                e_ev.record()
                attn_events.append((s_ev, e_ev))
            return out.transpose(1, 2)

        h = model.trunk(inp, noise, freq, depth, attend)
        prev_h0 = h[:B]
        step_logits = (h[B:, 0] @ lm_w_t).float()

        if time_steps:
            ev_e.record()
            ev_e.synchronize()
            step_ms.append(ev_s.elapsed_time(ev_e))
            if profile_attn:
                attn_step_ms.append(sum(s.elapsed_time(e) for s, e in attn_events))

        if return_logits:
            logits_list.append(step_logits)

        if free_gen and p + 1 < L:
            if temperature <= 0.0:
                nxt = step_logits.argmax(dim=-1)
            else:
                probs = torch.softmax(step_logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=rng).squeeze(-1)
            ids[:, p + 1] = nxt

    logits = torch.stack(logits_list, dim=1) if return_logits else None
    return dict(
        ids=ids,
        logits=logits,
        step_ms=step_ms,
        attn_step_ms=attn_step_ms,
    )


def paired_stats(diffs: List[float]) -> dict:
    """Mean, paired SE, and 95% t-approx CI over per-document differences."""
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return dict(mean=mean, se=0.0, ci95_lo=mean, ci95_hi=mean, n=n)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    # t_0.975 approximation for small n
    t_crit = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 12: 2.201, 16: 2.131}.get(n, 2.04)
    return dict(mean=mean, se=se, ci95_lo=mean - t_crit * se, ci95_hi=mean + t_crit * se, n=n)


def compute_lm_metrics(logits: torch.Tensor, ref_lp: torch.Tensor, targets: torch.Tensor) -> dict:
    """Evaluate FP32 logits (B, T, V) against exact reference FP32 log-probs (B, T, V) and targets (B, T)."""
    lp = F.log_softmax(logits.float(), dim=-1)
    nll_tok = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)         # (B, T)
    ref_nll_tok = -ref_lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1) # (B, T)
    dnll_doc = (nll_tok - ref_nll_tok).mean(dim=1).tolist()
    nll_doc = nll_tok.mean(dim=1).tolist()
    kl_tok = (ref_lp.exp() * (ref_lp - lp)).sum(dim=-1)                 # (B, T)
    kl_doc = kl_tok.mean(dim=1).tolist()
    pred = lp.argmax(dim=-1)
    ref_pred = ref_lp.argmax(dim=-1)
    acc_doc = (pred == targets).float().mean(dim=1).tolist()
    ref_acc_doc = (ref_pred == targets).float().mean(dim=1).tolist()
    dacc_doc = [a - b for a, b in zip(acc_doc, ref_acc_doc)]
    agree_doc = (pred == ref_pred).float().mean(dim=1).tolist()
    return dict(
        nll=paired_stats(nll_doc),
        dnll=paired_stats(dnll_doc),
        kl=paired_stats(kl_doc),
        acc=paired_stats(acc_doc),
        ref_acc=paired_stats(ref_acc_doc),
        dacc=paired_stats(dacc_doc),
        top1_agree=paired_stats(agree_doc),
        per_doc_dnll=dnll_doc,
        per_doc_acc=acc_doc,
        per_doc_ref_acc=ref_acc_doc,
    )


def load_wikitext_tokens(tokenizer: Tokenizer, cache_dir: Path) -> List[int]:
    """Load WikiText-2 raw test split tokens via HF datasets or direct parquet fallback."""
    cache_file = cache_dir / "wikitext2_test_tokens.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "".join(ds["text"])
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(ids))
    return ids


@torch.inference_mode()
def run_preflight_checks(model, tokens: List[int], device: torch.device, dtype: torch.dtype, far_backend: str) -> dict:
    """Verify exact parity (reference vs parallel), split_exact vs last, and suffix-substitution causality."""
    L = 260
    n_prompt = 248
    ids = torch.tensor([[0] + tokens[1000 : 1000 + L - 1], [0] + tokens[5000 : 5000 + L - 1]], device=device)
    banks = make_noise_banks(model, L, 2, device, dtype)

    ref_par = forward_parallel_ref(model, ids, banks)

    # 1. Exact parity: reference prefill + decode vs parallel
    cache_r, _, prev_r, logit_n = prefill_prompt(model, ids[:, :n_prompt], L, banks, ARMS["reference"])
    dec_r = decode_steps(model, ids, n_prompt, banks, cache_r, None, prev_r, ARMS["reference"], far_backend)
    full_ref_dec = torch.cat((logit_n.unsqueeze(1), dec_r["logits"]), dim=1)
    ref_target = ref_par[:, n_prompt - 1 : L]
    err_ref_vs_par = float((full_ref_dec - ref_target).abs().max())
    mean_ref_vs_par = float((full_ref_dec - ref_target).abs().mean())
    lp_par = F.log_softmax(ref_target.float(), dim=-1)
    lp_dec = F.log_softmax(full_ref_dec.float(), dim=-1)
    kl_ref_vs_par = float((lp_par.exp() * (lp_par - lp_dec)).sum(dim=-1).mean())
    agree_ref_vs_par = float((lp_par.argmax(-1) == lp_dec.argmax(-1)).float().mean())

    # 2. Exact split: split_exact (Triton far+edges) vs last
    cache_l, _, prev_l, _ = prefill_prompt(model, ids[:, :n_prompt], L, banks, ARMS["last"])
    dec_l = decode_steps(model, ids, n_prompt, banks, cache_l, None, prev_l, ARMS["last"], far_backend)

    cache_s, _, prev_s, _ = prefill_prompt(model, ids[:, :n_prompt], L, banks, ARMS["split_exact"])
    dec_s = decode_steps(model, ids, n_prompt, banks, cache_s, None, prev_s, ARMS["split_exact"], far_backend)
    err_split_vs_last = float((dec_s["logits"] - dec_l["logits"]).abs().max())
    lp_l = F.log_softmax(dec_l["logits"].float(), dim=-1)
    lp_s = F.log_softmax(dec_s["logits"].float(), dim=-1)
    kl_split_vs_last = float((lp_l.exp() * (lp_l - lp_s)).sum(dim=-1).mean())

    # 3. Causality: mutating suffix does not affect prefill KV or prev_h0
    ids_mut = ids.clone()
    ids_mut[:, n_prompt:] = 42
    cache_l2, _, prev_l2, _ = prefill_prompt(model, ids_mut[:, :n_prompt], L, banks, ARMS["last"])
    err_causal_prev = float((prev_l - prev_l2).abs().max())
    err_causal_kv = max(
        float((cache_l[k][0][:, :, :n_prompt] - cache_l2[k][0][:, :, :n_prompt]).abs().max())
        for k in cache_l
    )

    if dtype == torch.float32:
        assert err_ref_vs_par < 5e-4, f"ref parity failed: {err_ref_vs_par}"
        assert err_split_vs_last < 5e-4, f"split_exact vs last failed: {err_split_vs_last}"
    else:
        assert kl_ref_vs_par < 1e-2 and agree_ref_vs_par >= 0.95 and err_ref_vs_par < 5.0, (
            f"ref parity failed: max={err_ref_vs_par}, kl={kl_ref_vs_par}, agree={agree_ref_vs_par}"
        )
        assert kl_split_vs_last < 1e-2 and err_split_vs_last < 5.0, (
            f"split_exact vs last failed: max={err_split_vs_last}, kl={kl_split_vs_last}"
        )
    assert err_causal_prev == 0.0 and err_causal_kv == 0.0, f"causality failed: {err_causal_prev}, {err_causal_kv}"

    return dict(
        dtype=str(dtype).split(".")[-1],
        far_backend=far_backend,
        err_ref_vs_parallel_max_logit=err_ref_vs_par,
        err_ref_vs_parallel_mean_logit=mean_ref_vs_par,
        kl_ref_vs_parallel=kl_ref_vs_par,
        agree_ref_vs_parallel=agree_ref_vs_par,
        err_split_exact_vs_last_max_logit=err_split_vs_last,
        kl_split_exact_vs_last=kl_split_vs_last,
        err_causal_prev=err_causal_prev,
        err_causal_kv=err_causal_kv,
        kv_slots_reference=len(cache_r),
        kv_slots_last=len(cache_l),
        kv_ratio_last=round(len(cache_l) / len(cache_r), 4),
    )


@torch.inference_mode()
def eval_continuation_and_copy(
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
) -> dict:
    """Evaluate natural text continuation, long-range copy, or replaced-source copy control."""
    stride = max(total_len + 128, (len(tokens) - total_len - 1000) // max(n_docs, 1))
    starts = [1000 + i * stride for i in range(n_docs)]
    seqs = []
    for s in starts:
        seq = [0] + tokens[s : s + total_len]
        if kind == "copy":
            seq[-decode_len:] = seq[copy_src_pos : copy_src_pos + decode_len]
        elif kind == "copy_replaced":
            # Keep the exact same target suffix (to score against), but replace the far source block
            # with unrelated text from elsewhere in the corpus -> proves the model used far KV!
            target_block = list(seq[copy_src_pos : copy_src_pos + decode_len])
            repl_start = (s + 90000) % (len(tokens) - decode_len - 10)
            seq[copy_src_pos : copy_src_pos + decode_len] = tokens[repl_start : repl_start + decode_len]
            seq[-decode_len:] = target_block
        seqs.append(seq)

    full = torch.tensor(seqs, device=device, dtype=torch.long)  # (n_docs, total_len + 1)
    inp_ids = full[:, :-1]      # (n_docs, total_len)
    tgt_ids = full[:, 1:]       # (n_docs, total_len)
    n_prompt = total_len - decode_len
    # Score after `copy_cue_len` tokens in copy mode (just like Codex combine.py: 128-16=112 scored tokens)
    score_offset = copy_cue_len if kind.startswith("copy") else 0
    score_start = n_prompt + score_offset

    # Precompute exact reference parallel log-probs in chunks of batch_eval
    ref_lp_chunks = []
    for i0 in range(0, n_docs, batch_eval):
        chunk = inp_ids[i0 : i0 + batch_eval]
        banks = make_noise_banks(model, total_len, chunk.size(0), device, dtype)
        ref_logits = forward_parallel_ref(model, chunk, banks)
        ref_lp_chunks.append(F.log_softmax(ref_logits[:, score_start:], dim=-1).cpu())
    ref_lp_all = torch.cat(ref_lp_chunks, dim=0)  # (n_docs, scored_T, V) on CPU to save VRAM

    results = {}
    ref_dec_lp = None
    for arm_name in arm_names:
        arm = ARMS[arm_name]
        arm_logits_chunks = []
        t0 = time.monotonic()
        for i0 in range(0, n_docs, batch_eval):
            chunk = inp_ids[i0 : i0 + batch_eval]
            banks = make_noise_banks(model, total_len, chunk.size(0), device, dtype)
            cache, own_buf, prev_h0, _ = prefill_prompt(model, chunk[:, :n_prompt], total_len, banks, arm)
            out = decode_steps(model, chunk, n_prompt, banks, cache, own_buf, prev_h0, arm, far_backend)
            arm_logits_chunks.append(out["logits"][:, score_offset:].cpu())
            del cache, own_buf
        arm_logits_all = torch.cat(arm_logits_chunks, dim=0)
        m = compute_lm_metrics(arm_logits_all, ref_lp_all, tgt_ids[:, score_start:].cpu())
        if arm_name == "reference":
            ref_dec_lp = F.log_softmax(arm_logits_all.float(), dim=-1)
        if ref_dec_lp is not None:
            m_dec = compute_lm_metrics(arm_logits_all, ref_dec_lp, tgt_ids[:, score_start:].cpu())
            m["vs_ref_decode"] = dict(
                dnll=m_dec["dnll"],
                kl=m_dec["kl"],
                dacc=m_dec["dacc"],
                top1_agree=m_dec["top1_agree"],
            )
        m["elapsed_sec"] = round(time.monotonic() - t0, 2)
        dec_str = ""
        if "vs_ref_decode" in m:
            vd = m["vs_ref_decode"]
            dec_str = f" | vs_dec: dNLL={vd['dnll']['mean']:+.5f} KL={vd['kl']['mean']:.5f} agree={100*vd['top1_agree']['mean']:5.2f}%"
        print(
            f"  [{kind:13s} L={total_len:4d} {arm_name:22s}] "
            f"dNLL={m['dnll']['mean']:+.5f}±{m['dnll']['se']:.5f} | "
            f"KL={m['kl']['mean']:.5f} | acc={100*m['acc']['mean']:5.2f}% (d={100*m['dacc']['mean']:+.2f}pp){dec_str} | {m['elapsed_sec']}s",
            flush=True,
        )
        results[arm_name] = m
    return dict(
        kind=kind,
        total_len=total_len,
        n_prompt=n_prompt,
        decode_len=decode_len,
        scored_tokens_per_doc=total_len - score_start,
        copy_distance=(total_len - decode_len - copy_src_pos) if kind.startswith("copy") else None,
        n_docs=n_docs,
        arms=results,
    )


@torch.inference_mode()
def eval_two_keys_and_update(
    model,
    tokenizer: Tokenizer,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    filler_len: int = 1200,
    n_cases: int = 16,
) -> dict:
    """Codex #314 §6A: Two-similar-keys disambiguation & stale-vs-updated value test at far distance.

    Uses single-token distinct answer words embedded in WikiText-2 distractor prose + 2 in-context
    demonstration lines so the base model solves the task well above chance (verified via `reference`).
    """
    # Pick common concrete nouns guaranteed to encode as a single token with leading space
    candidate_words = [
        " water", " stone", " river", " house", " music", " table", " green", " paper",
        " metal", " glass", " light", " earth", " plant", " train", " night", " clock",
        " chair", " bread", " cloud", " storm", " apple", " horse", " queen", " crown",
        " wheel", " field", " forest", " island", " castle", " planet", " silver", " garden",
        " market", " winter", " summer", " spring", " bridge", " valley", " harbor", " village",
        " orange", " yellow", " purple", " shadow", " mirror", " hammer", " anchor", " candle",
        " copper", " marble", " lemon", " tiger", " eagle", " shark", " whale", " piano",
        " tower", " cabin", " arrow", " shield", " flame", " frost", " ocean", " desert",
        " temple", " palace", " statue", " ribbon", " button", " pocket", " basket", " bottle",
        " ticket", " letter", " pencil", " camera", " engine", " rocket", " helmet", " magnet",
    ]
    single_tok_words: List[Tuple[str, int]] = []
    seen_ids = set()
    for w in candidate_words:
        ids_w = tokenizer.encode(w, add_special_tokens=False).ids
        if len(ids_w) == 1 and ids_w[0] not in seen_ids:
            single_tok_words.append((w, ids_w[0]))
            seen_ids.add(ids_w[0])
    # Fallback: scan vocab for clean alphabetic single-token words if needed
    if len(single_tok_words) < 32:
        for tok_str, tid in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1]):
            if tid in seen_ids:
                continue
            dec = tokenizer.decode([tid])
            if len(dec) >= 5 and dec[0] == " " and dec[1:].isalpha() and dec[1:].islower():
                if tokenizer.encode(dec, add_special_tokens=False).ids == [tid]:
                    single_tok_words.append((dec, tid))
                    seen_ids.add(tid)
                    if len(single_tok_words) >= 48:
                        break
    assert len(single_tok_words) >= 24, f"Only {len(single_tok_words)} single-token words found"
    print(f"[two_keys] Using {len(single_tok_words)} verified single-token words, sample: {[w for w, _ in single_tok_words[:8]]}", flush=True)

    def encode_str(s: str) -> List[int]:
        return tokenizer.encode(s, add_special_tokens=False).ids

    out_report = {}
    for subtest in ("similar_keys", "key_update"):
        raw_prompts: List[List[int]] = []
        good_ids: List[int] = []
        bad_ids: List[int] = []

        for c in range(n_cases):
            w_a, id_a = single_tok_words[(2 * c) % len(single_tok_words)]
            w_b, id_b = single_tok_words[(2 * c + 1) % len(single_tok_words)]
            w_d1, _ = single_tok_words[(2 * c + 11) % len(single_tok_words)]
            w_d2, _ = single_tok_words[(2 * c + 13) % len(single_tok_words)]
            w_d3, _ = single_tok_words[(2 * c + 17) % len(single_tok_words)]
            w_d4, _ = single_tok_words[(2 * c + 19) % len(single_tok_words)]
            tag = 10 + c
            filler_base = 20000 + c * 4000
            filler1 = tokens[filler_base : filler_base + filler_len // 2]
            filler2 = tokens[filler_base + filler_len // 2 : filler_base + filler_len]
            prefix_pad = tokens[filler_base + filler_len : filler_base + filler_len + 96]

            if subtest == "similar_keys":
                query_first = (c % 2 == 0)
                facts = encode_str(
                    f"\nArchive entry alpha-beta-{tag}A code:{w_a}.\n"
                    f"Archive entry alpha-beta-{tag}B code:{w_b}.\n"
                )
                q_key = f"alpha-beta-{tag}A" if query_first else f"alpha-beta-{tag}B"
                fewshot = encode_str(
                    f"\nLookup examples:\n"
                    f"Archive entry demo-x1 code:{w_d1}. -> Query demo-x1 code:{w_d1}.\n"
                    f"Archive entry demo-x2 code:{w_d2}. -> Query demo-x2 code:{w_d2}.\n"
                    f"Query {q_key} code:"
                )
                seq = [0] + prefix_pad + facts + filler1 + filler2 + fewshot
                good_ids.append(id_a if query_first else id_b)
                bad_ids.append(id_b if query_first else id_a)
            else:
                # Two-shot override format: same key reassigned later (both facts in far KV outside W=128)
                old_fact = encode_str(f"\nLog: server-{tag} code:{w_a}.\n")
                new_fact = encode_str(f"\nLog: server-{tag} code:{w_b}.\n")
                fewshot = encode_str(
                    f"\nLatest value lookup (second entry replaces the first):\n"
                    f"Log: demo-1 code:{w_d1}. Log: demo-1 code:{w_d2}. -> Latest demo-1 code:{w_d2}.\n"
                    f"Log: demo-2 code:{w_d3}. Log: demo-2 code:{w_d4}. -> Latest demo-2 code:{w_d4}.\n"
                    f"Latest server-{tag} code:"
                )
                seq = [0] + prefix_pad + old_fact + filler1 + new_fact + filler2 + fewshot
                good_ids.append(id_b)
                bad_ids.append(id_a)
            raw_prompts.append(seq)

        # Normalize all prompts to identical length by trimming/extending filler2 right before fewshot
        target_len = min(len(p) for p in raw_prompts)
        prompts = []
        for idx, seq in enumerate(raw_prompts):
            excess = len(seq) - target_len
            if excess > 0:
                # Trim from the middle of filler (safe distance from facts and fewshot tail)
                cut_pt = len(seq) - 180
                seq = seq[: cut_pt - excess] + seq[cut_pt:]
            assert len(seq) == target_len
            prompts.append(seq)

        inp_all = torch.tensor(prompts, device=device, dtype=torch.long)  # (n_cases, target_len)
        n_prompt = target_len - 16
        batch_eval = 4

        arm_res = {}
        for arm_name in arm_names:
            arm = ARMS[arm_name]
            hits, margins, top1_exact = [], [], []
            for i0 in range(0, n_cases, batch_eval):
                chunk = inp_all[i0 : i0 + batch_eval]
                banks = make_noise_banks(model, target_len, chunk.size(0), device, dtype)
                cache, own_buf, prev_h0, _ = prefill_prompt(model, chunk[:, :n_prompt], target_len, banks, arm)
                dec = decode_steps(model, chunk, n_prompt, banks, cache, own_buf, prev_h0, arm, far_backend)
                last_lp = F.log_softmax(dec["logits"][:, -1].float(), dim=-1)  # (b, V)
                for j_loc in range(chunk.size(0)):
                    g = good_ids[i0 + j_loc]
                    b = bad_ids[i0 + j_loc]
                    margin = float(last_lp[j_loc, g] - last_lp[j_loc, b])
                    margins.append(margin)
                    hits.append(1.0 if margin > 0.0 else 0.0)
                    top1_exact.append(1.0 if int(last_lp[j_loc].argmax()) == g else 0.0)
                del cache, own_buf
            res_a = dict(
                pairwise_acc=paired_stats(hits),
                top1_exact_acc=paired_stats(top1_exact),
                logp_margin=paired_stats(margins),
            )
            print(
                f"  [{subtest:13s} L={target_len:4d} {arm_name:22s}] "
                f"pair_acc={100*res_a['pairwise_acc']['mean']:5.1f}% | "
                f"top1={100*res_a['top1_exact_acc']['mean']:5.1f}% | "
                f"margin={res_a['logp_margin']['mean']:+.3f}±{res_a['logp_margin']['se']:.3f}",
                flush=True,
            )
            arm_res[arm_name] = res_a
        out_report[subtest] = dict(
            n_cases=n_cases,
            approx_len=target_len,
            arms=arm_res,
        )
    return out_report


def fourgram_repetition(seq: List[int]) -> float:
    if len(seq) < 4:
        return 0.0
    grams = [tuple(seq[i : i + 4]) for i in range(len(seq) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


@torch.inference_mode()
def eval_free_generation(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    prompt_len: int = 1024,
    gen_len: int = 256,
    n_prompts: int = 4,
    temperature: float = 0.8,
) -> dict:
    """Free-running generation re-scored by exact `reference` parallel forward (KL by quarters + 4-gram rep)."""
    total_len = prompt_len + gen_len
    starts = [5000 + i * 25000 for i in range(n_prompts)]
    prompt_ids = torch.tensor([[0] + tokens[s : s + prompt_len - 1] for s in starts], device=device, dtype=torch.long)
    pad_tail = torch.zeros((n_prompts, gen_len), device=device, dtype=torch.long)
    base_ids = torch.cat((prompt_ids, pad_tail), dim=1)
    banks = make_noise_banks(model, total_len, n_prompts, device, dtype)

    results = {}
    for arm_name in arm_names:
        arm = ARMS[arm_name]
        ids_run = base_ids.clone()
        cache, own_buf, prev_h0, last_logit = prefill_prompt(model, ids_run[:, :prompt_len], total_len, banks, arm)
        rng = torch.Generator(device=device)
        rng.manual_seed(9001)
        if temperature <= 0.0:
            ids_run[:, prompt_len] = last_logit.argmax(dim=-1)
        else:
            ids_run[:, prompt_len] = torch.multinomial(torch.softmax(last_logit / temperature, dim=-1), 1, generator=rng).squeeze(-1)

        dec = decode_steps(
            model, ids_run, prompt_len, banks, cache, own_buf, prev_h0, arm, far_backend,
            free_gen=True, temperature=temperature, gen_seed=9002,
        )
        gen_ids = dec["ids"]
        arm_logits = torch.cat((last_logit.unsqueeze(1), dec["logits"][:, :-1]), dim=1)  # predicts gen_ids[:, prompt_len:]
        arm_lp = F.log_softmax(arm_logits.float(), dim=-1)

        # Re-score the exact generated trajectory with exact reference parallel forward
        ref_logits_full = forward_parallel_ref(model, gen_ids, banks)
        ref_lp = F.log_softmax(ref_logits_full[:, prompt_len - 1 : total_len - 1].float(), dim=-1)
        kl = (ref_lp.exp() * (ref_lp - arm_lp)).sum(dim=-1)  # (n_prompts, gen_len)
        agree = (arm_lp.argmax(dim=-1) == ref_lp.argmax(dim=-1)).float()

        q_size = gen_len // 4
        q_kl = [float(kl[:, q * q_size : (q + 1) * q_size].mean()) for q in range(4)]
        reps = [fourgram_repetition(gen_ids[i, prompt_len:].tolist()) for i in range(n_prompts)]

        results[arm_name] = dict(
            mean_kl=float(kl.mean()),
            quarter_kl=q_kl,
            top1_agree_on_own_traj=float(agree.mean()),
            fourgram_rep_mean=sum(reps) / len(reps),
        )
        print(
            f"  [free_gen T={temperature:.1f} {arm_name:22s}] "
            f"KL={results[arm_name]['mean_kl']:.5f} Q={[round(x, 4) for x in q_kl]} | "
            f"agree={100*results[arm_name]['top1_agree_on_own_traj']:5.2f}% | "
            f"4g_rep={100*results[arm_name]['fourgram_rep_mean']:4.2f}%",
            flush=True,
        )
        del cache, own_buf
    return dict(prompt_len=prompt_len, gen_len=gen_len, n_prompts=n_prompts, temperature=temperature, arms=results)


@torch.inference_mode()
def bench_end_to_end_gpu(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    configs: List[Tuple[int, int, int]],   # list of (batch, prompt_len, decode_len)
) -> List[dict]:
    """Real end-to-end GPU timing, VRAM accounting, and attention-share profiling on Recurloop."""
    records = []
    total_vram = torch.cuda.get_device_properties(0).total_memory
    for batch, prompt_len, decode_len in configs:
        total_len = prompt_len + decode_len
        if total_len > model.config.max_position_embeddings:
            continue
        seqs = [[0] + tokens[1000 + i * 2048 : 1000 + i * 2048 + total_len - 1] for i in range(batch)]
        ids = torch.tensor(seqs, device=device, dtype=torch.long)
        banks = make_noise_banks(model, total_len, batch, device, dtype)

        for arm_name in arm_names:
            arm = ARMS[arm_name]
            # Estimate KV VRAM to avoid OOM crash
            n_slots = model.config.passes * model.config.stage_depth * (
                (2 + model.config.core_iterations) if arm.kv_mode == "reference" else 3
            )
            est_kv = n_slots * 2 * batch * model.config.hidden_size * total_len * 2
            if est_kv > 0.80 * total_vram:
                records.append(dict(
                    batch=batch, prompt_len=prompt_len, decode_len=decode_len,
                    arm=arm_name, skipped="oom_guard", est_kv_mb=round(est_kv / 1e6, 1),
                ))
                continue

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            # 1. Warmup run (8 decode tokens) to trigger Triton JIT / cuBLAS plans
            w_len = prompt_len + 8
            c_w, o_w, p_w, _ = prefill_prompt(model, ids[:, :prompt_len], w_len, [b[:, :w_len] for b in banks], arm)
            decode_steps(
                model, ids[:, :w_len], prompt_len, [b[:, :w_len] for b in banks],
                c_w, o_w, p_w, arm, far_backend, return_logits=False,
            )
            del c_w, o_w, p_w
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            # 2. Clean timed run (no per-call event overhead during decode)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            cache, own_buf, prev_h0, _ = prefill_prompt(model, ids[:, :prompt_len], total_len, banks, arm)
            ev1.record()
            ev1.synchronize()
            ttft_ms = ev0.elapsed_time(ev1)
            kv_mb = kv_bytes_for_cache(cache, own_buf) / (1024 * 1024)

            dec = decode_steps(
                model, ids, prompt_len, banks, cache, own_buf, prev_h0, arm, far_backend,
                time_steps=True, profile_attn=False, return_logits=False,
            )
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            ms = dec["step_ms"]
            p50 = statistics.median(ms)
            p95 = sorted(ms)[math.ceil(0.95 * len(ms)) - 1]
            mean_ms = sum(ms) / len(ms)
            total_req_ms = ttft_ms + sum(ms)

            # 3. Short attention-share profiling pass (16 tokens) on B=1 / B=4
            attn_share = None
            attn_ms_p50 = None
            if decode_len >= 16:
                prof_len = prompt_len + 16
                c_p, o_p, p_p, _ = prefill_prompt(model, ids[:, :prompt_len], prof_len, [b[:, :prof_len] for b in banks], arm)
                dec_p = decode_steps(
                    model, ids[:, :prof_len], prompt_len, [b[:, :prof_len] for b in banks],
                    c_p, o_p, p_p, arm, far_backend,
                    time_steps=True, profile_attn=True, return_logits=False,
                )
                attn_ms_p50 = statistics.median(dec_p["attn_step_ms"])
                attn_share = round(attn_ms_p50 / max(p50, 1e-6), 4)
                del c_p, o_p, p_p

            del cache, own_buf, prev_h0
            rec = dict(
                batch=batch,
                prompt_len=prompt_len,
                decode_len=decode_len,
                total_len=total_len,
                arm=arm_name,
                kv_allocated_mb=round(kv_mb, 2),
                peak_vram_mb=round(peak_vram_mb, 2),
                ttft_ms=round(ttft_ms, 2),
                decode_p50_ms=round(p50, 3),
                decode_p95_ms=round(p95, 3),
                decode_mean_ms=round(mean_ms, 3),
                tok_per_s=round(1000.0 * batch / mean_ms, 2),
                total_req_ms=round(total_req_ms, 2),
                attn_ms_p50=round(attn_ms_p50, 3) if attn_ms_p50 is not None else None,
                attn_share_of_clean_step=attn_share,
            )
            records.append(rec)
            print(
                f"[TIMING B={batch} L={total_len:4d} {arm_name:20s}] KV={rec['kv_allocated_mb']:7.1f}MB "
                f"peak={rec['peak_vram_mb']:7.1f}MB | TTFT={rec['ttft_ms']:6.1f}ms | "
                f"step p50={rec['decode_p50_ms']:6.2f}ms p95={rec['decode_p95_ms']:6.2f}ms "
                f"({rec['tok_per_s']:6.1f} tok/s) | attn={rec['attn_ms_p50']}ms ({rec['attn_share_of_clean_step']})",
                flush=True,
            )
    return records


@torch.inference_mode()
def bench_full_model_cudagraph(
    model,
    tokens: List[int],
    arm_names: List[str],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    configs: List[Tuple[int, int]],   # list of (batch, total_len)
    repeats: int = 25,
) -> List[dict]:
    """Full-model Recurloop-1.3B single-step decode benchmark inside CUDA Graph (eliminates Python overhead).

    Captures the complete decode step (embedding + feedback + 8 prelude + 64 core + 8 coda + lm_head)
    at static position p = total_len - 1 for each arm and times `repeats` alternating replays.
    Also measures one isolated `prefill_prompt` TTFT for each (batch, total_len - 128).
    """
    cfg = model.config
    ell = cfg.stage_depth
    H, D = cfg.hidden_size // 128, 128
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T
    total_vram = torch.cuda.get_device_properties(0).total_memory
    records = []

    for batch, total_len in configs:
        if total_len > cfg.max_position_embeddings:
            continue
        p = total_len - 1
        end = total_len
        seqs = [[0] + tokens[1000 + i * 2048 : 1000 + i * 2048 + total_len - 1] for i in range(batch)]
        ids = torch.tensor(seqs, device=device, dtype=torch.long)
        banks = make_noise_banks(model, total_len, batch, device, dtype)

        # Static single-token inputs at position p
        tok_p = ids[:, p : p + 1].contiguous()
        tok_prev = ids[:, p - 1 : p].contiguous()
        prev_h0 = torch.randn((batch, 1, cfg.hidden_size), device=device, dtype=dtype)
        noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0).contiguous()
        freq = model.base.freqs_cis[:, p : p + 1].contiguous()

        # First measure TTFT (parallel prefill) for reference vs compact last at prompt_len = total_len - 128
        prompt_len = total_len - 128
        ttft_map = {}
        import gc
        for kv_tag in ("reference", "last"):
            n_slots_ttft = cfg.passes * ell * ((2 + cfg.core_iterations) if kv_tag == "reference" else 3)
            est_kv = n_slots_ttft * 2 * batch * cfg.hidden_size * total_len * 2
            max_prefill_toks = 16384 if total_vram < 32 * (1024**3) else 32768
            if est_kv > 0.52 * total_vram or (batch * prompt_len > max_prefill_toks):
                ttft_map[kv_tag] = None
                continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            c0, _, _, _ = prefill_prompt(model, ids[:, :prompt_len], total_len, banks, ARMS[kv_tag])
            del c0
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            c1, _, _, _ = prefill_prompt(model, ids[:, :prompt_len], total_len, banks, ARMS[kv_tag])
            ev1.record()
            ev1.synchronize()
            ttft_map[kv_tag] = round(ev0.elapsed_time(ev1), 2)
            del c1
            gc.collect()
            torch.cuda.empty_cache()

        # Allocate ONE shared compact `last` KV cache for all `last*` arms + optional `reference` cache
        # Time each arm individually in its own CUDA Graph to stay well within VRAM limits
        def build_step_fn(arm: ArmSpec, cache: dict):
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
                    skey = (stage, t, j) if arm.kv_mode == "reference" else (stage, 0, j)
                    kc, vc = cache[skey]
                    kc[:, :, p : p + 1].copy_(kt)
                    vc[:, :, p : p + 1].copy_(vt)
                    if stage == "core" and use_merge and end > arm.sink + arm.window:
                        if t in anchor_set:
                            far_map[j] = far_state(qt, kc, vc, arm.sink, cut, backend=far_backend)
                        if j in far_map:
                            fy, fz = far_map[j]
                            out = edges_merge(qt, kc, vc, fy, fz, sink=arm.sink, window=arm.window, end_len=end)
                        else:
                            out = edges_merge(qt, kc, vc, None, None, sink=arm.sink, window=arm.window, end_len=end)
                    else:
                        out = F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end])
                    return out.transpose(1, 2)

                h = model.trunk(inp, noise, freq, arm.depth, attend)
                return (h[batch:, 0] @ lm_w_t).float()

            return step

        # Evaluate each arm cleanly (allocate cache, capture CUDA Graph, replay `repeats` times, release)
        # First check which arms fit in VRAM
        fitting_arms = []
        for arm_name in arm_names:
            arm = ARMS[arm_name]
            n_slots = cfg.passes * ell * ((2 + cfg.core_iterations) if arm.kv_mode == "reference" else 3)
            est_kv = n_slots * 2 * batch * cfg.hidden_size * total_len * 2
            if est_kv > 0.62 * total_vram:
                records.append(dict(
                    mode="cudagraph", batch=batch, total_len=total_len, arm=arm_name,
                    skipped="oom_guard", est_kv_mb=round(est_kv / (1024 * 1024), 1),
                ))
            else:
                fitting_arms.append(arm_name)

        # Capture & time `reference` alone (if it fits), then capture ALL `last*` arms sharing ONE `last` KV buffer
        # so they can be timed in strictly alternating order!
        if "reference" in fitting_arms:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            layout_ref = slot_layout(ell, cfg.core_iterations)
            cache_ref = {
                (st, t, j): (
                    torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype),
                    torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype),
                )
                for (st, t, j) in layout_ref
            }
            kv_mb_ref = kv_bytes_for_cache(cache_ref) / (1024 * 1024)
            fn_ref = build_step_fn(ARMS["reference"], cache_ref)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn_ref()
                g_ref = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ref, stream=stream):
                    _ = fn_ref()
                g_ref.replay()
                s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ms_ref = []
                for _ in range(repeats):
                    s_ev.record()
                    g_ref.replay()
                    e_ev.record()
                    e_ev.synchronize()
                    ms_ref.append(s_ev.elapsed_time(e_ev))
            torch.cuda.current_stream().wait_stream(stream)
            peak_ref = torch.cuda.max_memory_allocated() / (1024 * 1024)
            p50 = statistics.median(ms_ref)
            p95 = sorted(ms_ref)[math.ceil(0.95 * len(ms_ref)) - 1]
            rec = dict(
                mode="cudagraph", batch=batch, total_len=total_len, arm="reference",
                kv_allocated_mb=round(kv_mb_ref, 2), peak_vram_mb=round(peak_ref, 2),
                ttft_ms=ttft_map.get("reference"),
                decode_p50_ms=round(p50, 3), decode_p95_ms=round(p95, 3),
                tok_per_s=round(1000.0 * batch / p50, 2),
                ms=ms_ref,
            )
            records.append(rec)
            print(
                f"[CUDAGRAPH B={batch:2d} L={total_len:4d} {'reference':20s}] "
                f"KV={rec['kv_allocated_mb']:7.1f}MB peak={rec['peak_vram_mb']:7.1f}MB | "
                f"TTFT={rec['ttft_ms']}ms | p50={rec['decode_p50_ms']:6.2f}ms p95={rec['decode_p95_ms']:6.2f}ms "
                f"({rec['tok_per_s']:6.1f} tok/s)",
                flush=True,
            )
            del g_ref, fn_ref, cache_ref
            gc.collect()
            torch.cuda.empty_cache()

        compact_arms = [a for a in fitting_arms if a != "reference"]
        if compact_arms:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            keys_compact = []
            for st in ("prelude", "core", "coda"):
                for j in range(ell):
                    keys_compact.append((st, 0, j))
            cache_last = {
                k: (
                    torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype),
                    torch.randn((cfg.passes * batch, H, total_len, D), device=device, dtype=dtype),
                )
                for k in keys_compact
            }
            kv_mb_last = kv_bytes_for_cache(cache_last) / (1024 * 1024)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graphs = {}
            samples = {a: [] for a in compact_arms}
            with torch.cuda.stream(stream):
                for arm_name in compact_arms:
                    fn = build_step_fn(ARMS[arm_name], cache_last)
                    for _ in range(3):
                        fn()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        _ = fn()
                    g.replay()
                    graphs[arm_name] = g
                    del fn
                s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for r in range(repeats):
                    shift = r % len(compact_arms)
                    for arm_name in compact_arms[shift:] + compact_arms[:shift]:
                        s_ev.record()
                        graphs[arm_name].replay()
                        e_ev.record()
                        e_ev.synchronize()
                        samples[arm_name].append(s_ev.elapsed_time(e_ev))
            torch.cuda.current_stream().wait_stream(stream)
            peak_last = torch.cuda.max_memory_allocated() / (1024 * 1024)
            for arm_name in compact_arms:
                ms_a = samples[arm_name]
                p50 = statistics.median(ms_a)
                p95 = sorted(ms_a)[math.ceil(0.95 * len(ms_a)) - 1]
                rec = dict(
                    mode="cudagraph", batch=batch, total_len=total_len, arm=arm_name,
                    kv_allocated_mb=round(kv_mb_last, 2), peak_vram_mb=round(peak_last, 2),
                    ttft_ms=ttft_map.get("last"),
                    decode_p50_ms=round(p50, 3), decode_p95_ms=round(p95, 3),
                    tok_per_s=round(1000.0 * batch / p50, 2),
                    ms=ms_a,
                )
                records.append(rec)
                print(
                    f"[CUDAGRAPH B={batch:2d} L={total_len:4d} {arm_name:20s}] "
                    f"KV={rec['kv_allocated_mb']:7.1f}MB peak={rec['peak_vram_mb']:7.1f}MB | "
                    f"TTFT={rec['ttft_ms']}ms | p50={rec['decode_p50_ms']:6.2f}ms p95={rec['decode_p95_ms']:6.2f}ms "
                    f"({rec['tok_per_s']:6.1f} tok/s)",
                    flush=True,
                )
            del graphs, cache_last
            gc.collect()
            torch.cuda.empty_cache()

    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="zgcagi/Recurloop-1.3B", help="HF repo id or local path")
    ap.add_argument("--out", required=True, type=Path, help="Output JSON path (must not exist)")
    ap.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="bf16")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/recurloop_cache"))
    ap.add_argument(
        "--suite",
        choices=(
            "full", "113m_fast", "1.3b_full", "1.3b_text",
            "1.3b_copy", "1.3b_copy4k", "1.3b_copy8k",
            "1.3b_keys_gen", "1.3b_text8k_keys", "1.3b_freegen",
            "1.3b_timing", "1.3b_timing_l4", "timing_only",
        ),
        default="full",
    )
    args = ap.parse_args()

    if args.out.exists():
        ap.error(f"Refusing to overwrite existing file: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading {args.model} on {device} ({args.dtype})...", flush=True)
    from huggingface_hub import snapshot_download
    local_dir = Path(snapshot_download(args.model, cache_dir=str(args.cache_dir)))
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir), trust_remote_code=True, torch_dtype=dtype, use_safetensors=True,
    ).to(device).eval()
    tokenizer = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    tokens = load_wikitext_tokens(tokenizer, args.cache_dir)

    far_backend = detect_far_backend(str(device), dtype) if dtype in (torch.float16, torch.bfloat16) else "dense"
    print(f"Loaded! stage_depth={model.config.stage_depth}, hidden={model.config.hidden_size}, "
          f"max_pos={model.config.max_position_embeddings}, far_backend={far_backend}, wiki_tokens={len(tokens)}", flush=True)

    preflight = run_preflight_checks(model, tokens, device, dtype, far_backend)
    print("Preflight PASSED:", json.dumps(preflight, indent=2), flush=True)

    result = dict(
        model=args.model,
        suite=args.suite,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
        cuda=torch.version.cuda if torch.cuda.is_available() else None,
        dtype=args.dtype,
        far_backend=far_backend,
        model_config=dict(
            hidden_size=model.config.hidden_size,
            stage_depth=model.config.stage_depth,
            max_position_embeddings=model.config.max_position_embeddings,
            core_iterations=model.config.core_iterations,
            passes=model.config.passes,
        ),
        preflight=preflight,
    )

    quality_arms = [
        "reference",
        "last",
        "last_w8",
        "last_merge_4anc",
        "last_merge_2anc_14",
        "last_merge_2anc_03",
        "last_merge_2anc_14_w64",
        "last_short_T4",
    ]
    core_arms = [
        "reference",
        "last",
        "last_merge_4anc",
        "last_merge_2anc_14",
        "last_merge_2anc_03",
        "last_short_T4",
    ]
    timing_arms = [
        "reference",
        "last",
        "last_merge_4anc",
        "last_merge_2anc_14",
        "last_merge_2anc_03",
        "last_merge_2anc_14_w64",
        "last_short_T4",
    ]

    if args.suite == "113m_fast":
        result["text_L1024"] = eval_continuation_and_copy(
            model, tokens, quality_arms, device, dtype, far_backend,
            total_len=1024, decode_len=128, n_docs=16, kind="text", batch_eval=8,
        )
        result["copy_L1536"] = eval_continuation_and_copy(
            model, tokens, quality_arms, device, dtype, far_backend,
            total_len=1536, decode_len=128, n_docs=16, kind="copy", copy_src_pos=256, batch_eval=8,
        )
        result["copy_replaced_L1536"] = eval_continuation_and_copy(
            model, tokens, ["reference", "last", "last_merge_2anc_14"], device, dtype, far_backend,
            total_len=1536, decode_len=128, n_docs=8, kind="copy_replaced", copy_src_pos=256, batch_eval=8,
        )
        result["two_keys_and_update"] = eval_two_keys_and_update(
            model, tokenizer, tokens, quality_arms, device, dtype, far_backend,
            filler_len=800, n_cases=16,
        )
    elif args.suite == "1.3b_text":
        result["text_L2048"] = eval_continuation_and_copy(
            model, tokens, quality_arms, device, dtype, far_backend,
            total_len=2048, decode_len=128, n_docs=16, kind="text", batch_eval=8,
        )
        result["text_L4096"] = eval_continuation_and_copy(
            model, tokens, core_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=8, kind="text", batch_eval=4,
        )
    elif args.suite == "1.3b_copy4k":
        copy_arms = core_arms + ["last_merge_2anc_14_w64"]
        result["copy_L4096"] = eval_continuation_and_copy(
            model, tokens, copy_arms, device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=8, kind="copy", copy_src_pos=512, batch_eval=4,
        )
        result["copy_replaced_L4096"] = eval_continuation_and_copy(
            model, tokens, ["reference", "last", "last_merge_4anc", "last_merge_2anc_14"],
            device, dtype, far_backend,
            total_len=4096, decode_len=128, n_docs=4, kind="copy_replaced", copy_src_pos=512, batch_eval=4,
        )
    elif args.suite == "1.3b_copy8k":
        result["copy_L8192"] = eval_continuation_and_copy(
            model, tokens, ["reference", "last", "last_merge_4anc", "last_merge_2anc_14", "last_merge_2anc_14_w64", "last_short_T4"],
            device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=4, kind="copy", copy_src_pos=1024, batch_eval=2,
        )
        result["copy_replaced_L8192"] = eval_continuation_and_copy(
            model, tokens, ["reference", "last", "last_merge_2anc_14"],
            device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=2, kind="copy_replaced", copy_src_pos=1024, batch_eval=2,
        )
    elif args.suite == "1.3b_text8k_keys":
        result["text_L8192"] = eval_continuation_and_copy(
            model, tokens, ["reference", "last", "last_merge_4anc", "last_merge_2anc_14", "last_short_T4"],
            device, dtype, far_backend,
            total_len=8192, decode_len=128, n_docs=4, kind="text", batch_eval=2,
        )
        result["two_keys_and_update"] = eval_two_keys_and_update(
            model, tokenizer, tokens, core_arms + ["last_merge_2anc_14_w64"], device, dtype, far_backend,
            filler_len=1400, n_cases=32,
        )
    elif args.suite == "1.3b_freegen":
        result["free_gen_T08"] = eval_free_generation(
            model, tokens, ["reference", "last", "last_merge_4anc", "last_merge_2anc_14", "last_short_T4"],
            device, dtype, far_backend, prompt_len=1024, gen_len=256, n_prompts=4, temperature=0.8,
        )
        result["free_gen_greedy"] = eval_free_generation(
            model, tokens, ["reference", "last", "last_merge_4anc", "last_merge_2anc_14", "last_short_T4"],
            device, dtype, far_backend, prompt_len=1024, gen_len=256, n_prompts=4, temperature=0.0,
        )
    elif args.suite == "timing_only":
        result["gpu_cudagraph"] = bench_full_model_cudagraph(
            model, tokens, timing_arms, device, dtype, far_backend,
            configs=[(1, 2048), (1, 4096), (1, 8192), (4, 2048), (4, 8192), (8, 8192), (12, 8192)],
            repeats=25,
        )
    elif args.suite == "1.3b_timing_l4":
        result["gpu_cudagraph"] = bench_full_model_cudagraph(
            model, tokens, timing_arms, device, dtype, far_backend,
            configs=[(1, 2048), (1, 4096), (1, 8192), (2, 8192), (4, 8192)],
            repeats=25,
        )
    else:
        raise ValueError(f"Use split suites for 1.3B (got {args.suite})")

    result["elapsed_sec"] = round(time.monotonic() - t0, 2)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"DONE! Saved Stage A2 results to {args.out} ({result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
