#!/usr/bin/env python3
"""Track 2a-Quality & Sparsity on zgcagi/Recurloop-1.3B (Response to Codex #327 §1 & #331 §4-5):

Supports 3 clean parts (runnable in parallel on L4 24GB):
  1) copy_relu2:
     - Diagnoses `copy 8K` failure windows #16 (start=308032) and #31 (start=596572) + controls (#0, #1):
       isolates `last_prefill_only` vs `last_decode_only` vs `last_both` vs `last_plus_iter0`
       vs `4anc` vs `3anc_135` vs `ref_T4_both` vs `reference` on BOTH `copy` and `copy_replaced`,
       recording per-position error offsets, first-failure position, and quarter-wise accuracy/KL.
     - Measures real FFN activation sparsity (`ReLU^2` noted by Codex #331 §4!) across prelude,
       core loops 0..7 (both physical layers), and coda on 128 real WikiText-2 decode tokens:
       exact % zeros, % near-zeros, cross-loop Jaccard overlap, union active fraction across 8 loops.
  2) gsm8k_ref:
     - Evaluates exact B=1 greedy 4-shot CoT on GSM8K test subset (n=48, max_new_tokens=220, early stop
       at `#### <num>\\n` or `\\nQuestion:`) for `reference (8/8)` and `ref_T4_both (4/4)` using hoisted trunk,
       recording accuracy, mean CoT length, and wall-clock ms/question.
  3) gsm8k_comp:
     - Evaluates the exact same n=48 GSM8K test questions for compressed arms:
       `last (8/8+last)`, `last_pre6_dec8 (6/8+last)`, `last_pre6_dec8_3anc_135 (6/8+last+3anc)`,
       and `last_T4_both (4/4+last)`, plus per-question agreement with `8/8`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from triton_far_merge import detect_far_backend, edges_merge, far_state


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kv_mode: str  # "reference" | "last" | "last_prefill_only" | "last_decode_only" | "last_plus_iter0"
    prefill_depth: int = 8
    depth: int = 8
    anchors: Optional[Tuple[int, ...]] = None
    sink: int = 64
    window: int = 128


ARMS: Dict[str, ArmSpec] = {
    "reference": ArmSpec("reference", "reference", 8, 8),
    "last": ArmSpec("last", "last", 8, 8),
    "last_prefill_only": ArmSpec("last_prefill_only", "last_prefill_only", 8, 8),
    "last_decode_only": ArmSpec("last_decode_only", "last_decode_only", 8, 8),
    "last_plus_iter0": ArmSpec("last_plus_iter0", "last_plus_iter0", 8, 8),
    "last_merge_4anc": ArmSpec("last_merge_4anc", "last", 8, 8, anchors=(0, 1, 3, 5), sink=64, window=128),
    "last_merge_3anc_135": ArmSpec("last_merge_3anc_135", "last", 8, 8, anchors=(1, 3, 5), sink=64, window=128),
    "ref_T4_both": ArmSpec("ref_T4_both", "reference", 4, 4),
    "last_T4_both": ArmSpec("last_T4_both", "last", 4, 4),
    "last_pre6_dec8": ArmSpec("last_pre6_dec8", "last", 6, 8),
    "last_pre6_dec8_3anc_135": ArmSpec("last_pre6_dec8_3anc_135", "last", 6, 8, anchors=(1, 3, 5), sink=64, window=128),
}


def slot_layout(stage_depth: int, core_depth: int) -> List[Tuple[str, int, int]]:
    layout = [("prelude", 0, j) for j in range(stage_depth)]
    layout += [("core", t, j) for t in range(core_depth) for j in range(stage_depth)]
    layout += [("coda", 0, j) for j in range(stage_depth)]
    return layout


def trunk_hoisted(model, z, init, freq, depth, attend):
    """Bit-exact loop-invariant hoist of dt, alpha, beta = dt * (p @ B.T) (Codex #331 invariant.py)."""
    t = model.base.transformer
    for block in t.prelude:
        z = block(z, freq, attend)
    p = t.ln_prelude(z)
    x = torch.stack((init, init), -2)
    a = t.adapter
    dt = F.softplus(a.dt_bias)
    alpha = torch.exp(-dt * torch.exp(a.A_log))
    beta = dt * (p @ a.B.T)
    for _ in range(depth):
        x = x * alpha + beta
        for block in t.core_block:
            x = block(x, freq, attend)
    x = t.C(x)
    for block in t.coda:
        x = block(x, freq, attend)
    return t.ln_f(x.sum(-2))


def make_noise_banks(model, length: int, batch: int, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
    cfg = model.config
    dummy = torch.empty(1, cfg.max_position_embeddings, cfg.hidden_size, dtype=torch.float32, device="cpu")
    banks = []
    for k in range(cfg.passes):
        b_cpu = model.initial(dummy, 0, k)[:, :length]
        banks.append(b_cpu.to(device=device, dtype=dtype).expand(batch, -1, -1).contiguous())
    return banks


def load_wikitext_val_and_test_tokens(tokenizer: Tokenizer, cache_dir: Path) -> List[int]:
    from datasets import load_dataset
    all_toks: List[int] = []
    for split in ("test", "validation"):
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, cache_dir=str(cache_dir))
        text = "\n".join(x["text"] for x in ds if x["text"].strip())
        all_toks.extend(tokenizer.encode(text).ids)
    return all_toks


@torch.inference_mode()
def prefill_general(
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

            if arm.kv_mode in ("reference", "last_decode_only"):
                skey = (stage, t, j)
                store_keys = [skey]
            elif arm.kv_mode == "last_prefill_only":
                # Prefill stores ONLY last core loop, broadcast into all 8 core slots so decode can diverge per-loop
                if stage != "core":
                    store_keys = [(stage, 0, j)]
                elif t == depth - 1:
                    store_keys = [("core", tt, j) for tt in range(arm.depth)]
                else:
                    store_keys = []
            elif arm.kv_mode == "last_plus_iter0":
                if stage != "core":
                    store_keys = [(stage, 0, j)]
                elif t == 0:
                    store_keys = [("core", 0, j)]
                elif t == depth - 1:
                    store_keys = [("core", 1, j)]
                else:
                    store_keys = []
            else:
                # "last"
                if stage != "core" or t == depth - 1:
                    store_keys = [(stage, 0, j)]
                else:
                    store_keys = []

            for skey in store_keys:
                if skey not in cache:
                    cache[skey] = (
                        kt.new_empty(cfg.passes * B, H, max_total_len, D),
                        vt.new_empty(cfg.passes * B, H, max_total_len, D),
                    )
                kc, vc = cache[skey]
                kc[_k * B : (_k + 1) * B, :, :n].copy_(kt)
                vc[_k * B : (_k + 1) * B, :, :n].copy_(vt)

            return F.scaled_dot_product_attention(qt, kt, vt, is_causal=True).transpose(1, 2)

        h = trunk_hoisted(model, torch.stack((e, second), -2), banks[k][:, :n], freq, depth, capture)
        assert call_idx[0] == len(layout)
        if k == 0:
            prev_h0 = h[:, n - 1 : n].clone()

    last_logit = (h[:, n - 1] @ model.base.lm_head.weight.T).float()
    return cache, prev_h0, last_logit


@torch.inference_mode()
def decode_general(
    model,
    ids: torch.Tensor,
    n_prompt: int,
    banks: List[torch.Tensor],
    cache: dict,
    prev_h0: torch.Tensor,
    arm: ArmSpec,
    far_backend: str,
    return_logits: bool = True,
) -> dict:
    cfg = model.config
    B, L = ids.shape
    ell = cfg.stage_depth
    depth = arm.depth
    layout = slot_layout(ell, depth)
    anchor_set = set(arm.anchors) if arm.anchors is not None else None
    use_merge = anchor_set is not None
    use_triton_edges = ids.is_cuda and use_merge and model.base.lm_head.weight.dtype in (torch.float16, torch.bfloat16)
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    logits_list = [] if return_logits else None

    for p in range(n_prompt, L):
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

            if arm.kv_mode in ("reference", "last_prefill_only"):
                skey = (stage, t, j) if stage == "core" else (stage, 0, j)
                kc, vc = cache[skey]
                kc[:, :, p : p + 1].copy_(kt)
                vc[:, :, p : p + 1].copy_(vt)
            elif arm.kv_mode == "last_decode_only":
                # Prompt slots [0..n_prompt-1] remain exact per-loop t; decode position p is overwritten
                # by every loop into ALL core slots (matching single shared decode KV slot)
                skey = (stage, t, j) if stage == "core" else (stage, 0, j)
                if stage == "core":
                    for tt in range(depth):
                        ktt, vtt = cache[("core", tt, j)]
                        ktt[:, :, p : p + 1].copy_(kt)
                        vtt[:, :, p : p + 1].copy_(vt)
                else:
                    kc0, vc0 = cache[skey]
                    kc0[:, :, p : p + 1].copy_(kt)
                    vc0[:, :, p : p + 1].copy_(vt)
                kc, vc = cache[skey]
            elif arm.kv_mode == "last_plus_iter0":
                skey = (stage, 0, j) if (stage != "core" or t == 0) else ("core", 1, j)
                kc, vc = cache[skey]
                kc[:, :, p : p + 1].copy_(kt)
                vc[:, :, p : p + 1].copy_(vt)
            else:
                skey = (stage, 0, j)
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
                    k_e = torch.cat((kc[:, :, : arm.sink], kc[:, :, cut:end]), dim=2)
                    v_e = torch.cat((vc[:, :, : arm.sink], vc[:, :, cut:end]), dim=2)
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

        h = trunk_hoisted(model, inp, noise, freq, depth, attend)
        assert call_idx[0] == len(layout)
        prev_h0 = h[:B]
        if return_logits:
            logits_list.append((h[B:, 0] @ lm_w_t).float())

    out = {}
    if return_logits:
        out["logits"] = torch.stack(logits_list, dim=1)
    return out


# =============================================================================
# Part 1A: Diagnose copy 8K failure windows #16 (308032) and #31 (596572)
# =============================================================================
@torch.inference_mode()
def diagnose_copy8k_windows(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
) -> dict:
    # Exact window starts from Plan A' 32-window 8K run: #0, #1 (controls), #16 (308032, 15/20 misses), #31 (596572)
    target_windows = [
        ("w00_ctrl", 256),
        ("w01_ctrl", 19492),
        ("w16_fail", 308032),
        ("w31_fail", 596572),
    ]
    total_len = 8192
    decode_len = 128
    copy_src_pos = 1024
    cue_len = 16
    n_prompt = total_len - decode_len
    scored = decode_len - cue_len

    diag_arms = [
        "reference",
        "last",
        "last_prefill_only",
        "last_decode_only",
        "last_plus_iter0",
        "last_merge_4anc",
        "last_merge_3anc_135",
        "ref_T4_both",
    ]

    results: Dict[str, Any] = {}
    for kind in ("copy", "copy_replaced"):
        kind_res: Dict[str, Any] = {}
        for wname, start in target_windows:
            seq = [0] + tokens[start : start + total_len]
            if kind == "copy":
                seq[-decode_len:] = seq[copy_src_pos : copy_src_pos + decode_len]
            else:
                target_block = list(seq[copy_src_pos : copy_src_pos + decode_len])
                repl_start = (start + len(tokens) // 2) % (len(tokens) - decode_len - 10)
                seq[copy_src_pos : copy_src_pos + decode_len] = tokens[repl_start : repl_start + decode_len]
                seq[-decode_len:] = target_block

            full = torch.tensor([seq], device=device, dtype=torch.long)
            inp = full[:, :-1]
            tgt = full[:, 1:][:, n_prompt + cue_len :]  # [1, 112]
            banks = make_noise_banks(model, total_len, 1, device, dtype)

            ref_logits = None
            w_res: Dict[str, Any] = {"start": start, "scored": scored, "arms": {}}
            for aname in diag_arms:
                arm = ARMS[aname]
                cache, prev_h0, _ = prefill_general(model, inp[:, :n_prompt], total_len, banks, arm)
                dec = decode_general(model, inp, n_prompt, banks, cache, prev_h0, arm, far_backend)
                lg = dec["logits"][:, cue_len:]  # [1, 112, V]
                if aname == "reference":
                    ref_logits = lg.clone()
                lp = F.log_softmax(lg, dim=-1)
                nll_v = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]  # [112]
                ok_v = (lg.argmax(dim=-1) == tgt)[0]  # [112]
                ref_lp = F.log_softmax(ref_logits, dim=-1)
                kl_v = (ref_lp.exp() * (ref_lp - lp)).sum(dim=-1)[0]

                err_pos = [i for i, ok in enumerate(ok_v.tolist()) if not ok]
                q_sz = scored // 4
                q_acc = [round(100.0 * float(ok_v[q * q_sz : (q + 1) * q_sz].float().mean().item()), 1) for q in range(4)]
                q_kl = [round(float(kl_v[q * q_sz : (q + 1) * q_sz].mean().item()), 5) for q in range(4)]
                w_res["arms"][aname] = {
                    "hits": int(ok_v.sum().item()),
                    "acc_pct": round(100.0 * float(ok_v.float().mean().item()), 2),
                    "nll": round(float(nll_v.mean().item()), 5),
                    "kl_vs_ref": round(float(kl_v.mean().item()), 5),
                    "first_err_pos": err_pos[0] if err_pos else -1,
                    "n_err": len(err_pos),
                    "err_positions_head": err_pos[:24],
                    "quarter_acc_pct": q_acc,
                    "quarter_kl": q_kl,
                }
                print(
                    f"[COPY8K-DIAG {kind} {wname}] {aname:20s} hits={int(ok_v.sum())}/{scored} "
                    f"nll={float(nll_v.mean()):.4f} kl={float(kl_v.mean()):.5f} Q_acc={q_acc}",
                    flush=True,
                )
                del cache, prev_h0, dec, lg, lp
                torch.cuda.empty_cache()
            del banks
            kind_res[wname] = w_res
        results[kind] = kind_res
    return results


# =============================================================================
# Part 1B: Measure ReLU^2 FFN activation sparsity across loops 0..7
# =============================================================================
@torch.inference_mode()
def measure_relu2_ffn_sparsity(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    n_prompt: int = 512,
    n_decode: int = 64,
) -> dict:
    """Hook the input to the down-projection nn.Linear in every MLP block to measure exact
    post-activation ReLU^2 sparsity across prelude, core loops 0..7 (both layers), and coda,
    plus cross-loop active-neuron Jaccard overlap and 8-loop union active fraction.
    """
    t = model.base.transformer
    # Inspect MLP architecture cleanly
    core0_mlp = t.core_block[0].mlp
    mlp_repr = repr(core0_mlp)
    # Find the LAST nn.Linear inside each block's mlp (the down-projection receiving post-activation h_ff)
    def get_down_proj(block) -> nn.Linear:
        lins = [m for m in block.mlp.modules() if isinstance(m, nn.Linear)]
        assert len(lins) >= 2, f"Unexpected MLP structure: {block.mlp}"
        return lins[-1]

    d_ff = get_down_proj(t.core_block[0]).in_features
    d_model = get_down_proj(t.core_block[0]).out_features

    # Collect per-step active masks for core loops 0..7 (both layers j=0,1)
    # We'll record during decode steps (B=1, passes=2 -> batch dim 2, take pass 1 index 1 for output stream!)
    state = {"active": False, "core_loop": 0, "step_masks": {}}
    stage_stats: Dict[str, Dict[str, float]] = {}

    def accum_stat(key: str, x: torch.Tensor):
        # x shape: [2*B, 1, d_ff] or [2*B, 1, 2, d_ff] -> flatten all leading dims
        xf = x.detach().float()
        # Focus on second pass (final output pass): second half of batch dim 0
        if xf.shape[0] >= 2:
            xf = xf[xf.shape[0] // 2 :]
        xf = xf.reshape(-1, xf.shape[-1])  # [N_vec, d_ff]
        zero_f = float((xf == 0.0).float().mean().item())
        rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        near0_f = float((xf.abs() < 1e-2 * rms).float().mean().item())
        d = stage_stats.setdefault(key, {"zero_sum": 0.0, "near0_sum": 0.0, "count": 0.0})
        d["zero_sum"] += zero_f
        d["near0_sum"] += near0_f
        d["count"] += 1.0
        return (xf != 0.0)  # bool [N_vec, d_ff]

    hooks = []
    for j, blk in enumerate(t.prelude):
        def make_pre_h(jj=j):
            def h(mod, inp):
                if state["active"]:
                    accum_stat(f"prelude_j{jj}", inp[0])
            return h
        hooks.append(get_down_proj(blk).register_forward_pre_hook(make_pre_h()))

    for j, blk in enumerate(t.core_block):
        def make_core_h(jj=j):
            def h(mod, inp):
                if state["active"]:
                    loop_i = state["core_loop"]
                    mask_nz = accum_stat(f"core_t{loop_i}_j{jj}", inp[0])
                    state["step_masks"][(loop_i, jj)] = mask_nz
                    if jj == len(t.core_block) - 1:
                        state["core_loop"] += 1
            return h
        hooks.append(get_down_proj(blk).register_forward_pre_hook(make_core_h()))

    for j, blk in enumerate(t.coda):
        def make_coda_h(jj=j):
            def h(mod, inp):
                if state["active"]:
                    accum_stat(f"coda_j{jj}", inp[0])
            return h
        hooks.append(get_down_proj(blk).register_forward_pre_hook(make_coda_h()))

    # Run prefill + n_decode real WikiText-2 tokens
    total_len = n_prompt + n_decode
    seq = [0] + tokens[256 : 256 + total_len]
    ids = torch.tensor([seq[:-1]], device=device, dtype=torch.long)
    banks = make_noise_banks(model, total_len, 1, device, dtype)
    arm = ARMS["last"]
    cache, prev_h0, _ = prefill_general(model, ids[:, :n_prompt], total_len, banks, arm)

    # Track cross-loop Jaccard, union active fraction across 8 loops, and per-neuron static activation frequency
    jacc_adj: Dict[int, List[float]] = {j: [] for j in range(len(t.core_block))}
    jacc_vs_t0: Dict[int, List[float]] = {j: [] for j in range(len(t.core_block))}
    union8_active: Dict[int, List[float]] = {j: [] for j in range(len(t.core_block))}
    inter8_active: Dict[int, List[float]] = {j: [] for j in range(len(t.core_block))}
    neuron_freq = {j: torch.zeros(d_ff, device=device, dtype=torch.float32) for j in range(len(t.core_block))}
    freq_cnt = 0

    cfg = model.config
    layout = slot_layout(cfg.stage_depth, 8)
    wte = model.get_input_embeddings()

    for p in range(n_prompt, total_len):
        state["active"] = True
        state["core_loop"] = 0
        state["step_masks"] = {}

        e = wte(ids[:, p : p + 1])
        boundary = ids[:, p - 1 : p].eq(1)
        second = model.inject_feedback(e, prev_h0, boundary)
        inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
        noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0)
        freq = model.base.freqs_cis[:, p : p + 1]
        end = p + 1
        call_idx = [0]

        def attend(q, key, val):
            idx = call_idx[0]
            call_idx[0] += 1
            stage, _, jj = layout[idx]
            qt, kt, vt = q.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2)
            kc, vc = cache[(stage, 0, jj)]
            kc[:, :, p : p + 1].copy_(kt)
            vc[:, :, p : p + 1].copy_(vt)
            return F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False).transpose(1, 2)

        h = trunk_hoisted(model, inp, noise, freq, 8, attend)
        prev_h0 = h[:1]
        state["active"] = False

        # Compute cross-loop overlap metrics for this token
        for jj in range(len(t.core_block)):
            # Collapse across streams (if 2 streams, union or mean per vector)
            ms = [state["step_masks"][(tt, jj)] for tt in range(8)]  # list of [N_vec, d_ff]
            for m in ms:
                neuron_freq[jj] += m.float().mean(dim=0)
            freq_cnt += 8 if jj == 0 else 0
            # Adjacent Jaccard t vs t+1
            for tt in range(7):
                inter = (ms[tt] & ms[tt + 1]).float().sum(dim=-1)
                union = (ms[tt] | ms[tt + 1]).float().sum(dim=-1).clamp(min=1.0)
                jacc_adj[jj].append(float((inter / union).mean().item()))
            # Loop t=7 vs t=0 Jaccard
            inter07 = (ms[0] & ms[7]).float().sum(dim=-1)
            union07 = (ms[0] | ms[7]).float().sum(dim=-1).clamp(min=1.0)
            jacc_vs_t0[jj].append(float((inter07 / union07).mean().item()))
            # Union & intersection across all 8 loops
            u8 = ms[0].clone()
            i8 = ms[0].clone()
            for tt in range(1, 8):
                u8 |= ms[tt]
                i8 &= ms[tt]
            union8_active[jj].append(float(u8.float().mean().item()))
            inter8_active[jj].append(float(i8.float().mean().item()))

    for hk in hooks:
        hk.remove()
    del cache, prev_h0, banks
    torch.cuda.empty_cache()

    per_stage = {
        k: {
            "exact_zero_pct": round(100.0 * v["zero_sum"] / max(1.0, v["count"]), 2),
            "near_zero_pct": round(100.0 * v["near0_sum"] / max(1.0, v["count"]), 2),
            "active_pct": round(100.0 * (1.0 - v["zero_sum"] / max(1.0, v["count"])), 2),
        }
        for k, v in stage_stats.items()
    }
    core_zeros = [per_stage[f"core_t{tt}_j{jj}"]["exact_zero_pct"] for tt in range(8) for jj in range(len(t.core_block))]
    cross_loop = {}
    for jj in range(len(t.core_block)):
        nf = neuron_freq[jj] / max(1, freq_cnt)
        cross_loop[f"layer_{jj}"] = {
            "adj_loop_jaccard_mean": round(statistics.mean(jacc_adj[jj]), 4),
            "loop0_vs_loop7_jaccard_mean": round(statistics.mean(jacc_vs_t0[jj]), 4),
            "union_8loops_active_pct": round(100.0 * statistics.mean(union8_active[jj]), 2),
            "inter_8loops_active_pct": round(100.0 * statistics.mean(inter8_active[jj]), 2),
            "neurons_active_gt50pct_of_time_pct": round(100.0 * float((nf > 0.5).float().mean().item()), 2),
            "neurons_active_lt5pct_of_time_pct": round(100.0 * float((nf < 0.05).float().mean().item()), 2),
        }

    print(
        f"[RELU2-SPARSITY] d_model={d_model} d_ff={d_ff} | core_mean_exact_zero={statistics.mean(core_zeros):.2f}% "
        f"| union8_active_j0={cross_loop['layer_0']['union_8loops_active_pct']:.1f}% "
        f"j1={cross_loop['layer_1']['union_8loops_active_pct']:.1f}% | adj_jaccard_j0={cross_loop['layer_0']['adj_loop_jaccard_mean']:.3f}",
        flush=True,
    )
    return {
        "mlp_repr": mlp_repr,
        "d_model": d_model,
        "d_ff": d_ff,
        "n_prompt": n_prompt,
        "n_decode": n_decode,
        "core_mean_exact_zero_pct": round(statistics.mean(core_zeros), 2),
        "core_mean_active_pct": round(100.0 - statistics.mean(core_zeros), 2),
        "per_stage": per_stage,
        "cross_loop_overlap": cross_loop,
    }


# =============================================================================
# Part 2: Real GSM8K 4-shot Greedy CoT Evaluation (B=1 exact, zero padding hacks)
# =============================================================================
GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: Let's think step by step. There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6 trees planted.
#### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: Let's think step by step. There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.
#### 5

Question: Leah had 32 chocolates and her sister had 42 chocolates. If they ate 35, how many pieces do they have left in total?
Answer: Let's think step by step. Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39.
#### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Let's think step by step. Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8.
#### 8

"""


def extract_gsm8k_gold(ans_text: str) -> str:
    m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", ans_text)
    if not m:
        return ""
    return m.group(1).replace(",", "").strip()


def extract_gsm8k_pred(gen_text: str) -> str:
    # Stop at next Question: if model kept going
    cut = gen_text.split("\nQuestion:")[0]
    m = re.search(r"####\s*\$?\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", cut)
    if m:
        return m.group(1).replace(",", "").strip()
    # Fallback: last number in generated answer
    nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", cut)
    if nums:
        return nums[-1].replace(",", "").strip()
    return ""


def norm_num(s: str) -> str:
    s = s.strip().replace(",", "")
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return f"{v:.6g}"
    except ValueError:
        return s


@torch.inference_mode()
def generate_gsm8k_single(
    model,
    tokenizer: Tokenizer,
    prompt_ids: List[int],
    max_new_tokens: int,
    arm: ArmSpec,
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
) -> Tuple[str, int, float]:
    n_prompt = len(prompt_ids)
    max_total = n_prompt + max_new_tokens
    banks = make_noise_banks(model, max_total, 1, device, dtype)
    ids = torch.zeros((1, max_total), device=device, dtype=torch.long)
    ids[0, :n_prompt] = torch.tensor(prompt_ids, device=device, dtype=torch.long)

    torch.cuda.synchronize()
    t0 = time.monotonic()
    cache, prev_h0, pre_logit = prefill_general(model, ids[:, :n_prompt], max_total, banks, arm)
    nxt = int(pre_logit[0].argmax().item())
    ids[0, n_prompt] = nxt
    gen_toks = [nxt]

    cfg = model.config
    layout = slot_layout(cfg.stage_depth, arm.depth)
    anchor_set = set(arm.anchors) if arm.anchors is not None else None
    use_merge = anchor_set is not None
    use_triton_edges = ids.is_cuda and use_merge and model.base.lm_head.weight.dtype in (torch.float16, torch.bfloat16)
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    for step_i in range(max_new_tokens - 1):
        p = n_prompt + step_i
        if nxt == 1:  # EOS
            break
        # Early stop check every 4 tokens once we have enough tokens
        if step_i >= 8 and step_i % 4 == 0:
            dec_str = tokenizer.decode(gen_toks)
            if "\nQuestion:" in dec_str or re.search(r"####\s*\$?\s*[-+]?[0-9,]+(?:\.[0-9]+)?\s*\n", dec_str):
                break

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
            stage, t_i, j = layout[idx]
            qt, kt, vt = q.transpose(1, 2).contiguous(), key.transpose(1, 2), val.transpose(1, 2)
            skey = (stage, t_i, j) if (arm.kv_mode == "reference" and stage == "core") else (stage, 0, j)
            kc, vc = cache[skey]
            kc[:, :, p : p + 1].copy_(kt)
            vc[:, :, p : p + 1].copy_(vt)
            if stage == "core" and use_merge and end > arm.sink + arm.window:
                cut = end - arm.window
                if t_i in anchor_set:
                    far_state_map[j] = far_state(qt, kc, vc, arm.sink, cut, backend=far_backend)
                if use_triton_edges:
                    if j in far_state_map:
                        fy, fz = far_state_map[j]
                        out = edges_merge(qt, kc, vc, fy, fz, sink=arm.sink, window=arm.window, end_len=end)
                    else:
                        out = edges_merge(qt, kc, vc, None, None, sink=arm.sink, window=arm.window, end_len=end)
                else:
                    k_e = torch.cat((kc[:, :, : arm.sink], kc[:, :, cut:end]), dim=2)
                    v_e = torch.cat((vc[:, :, : arm.sink], vc[:, :, cut:end]), dim=2)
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

        h = trunk_hoisted(model, inp, noise, freq, arm.depth, attend)
        prev_h0 = h[:1]
        nxt = int((h[1:, 0] @ lm_w_t).float()[0].argmax().item())
        ids[0, p + 1] = nxt
        gen_toks.append(nxt)

    torch.cuda.synchronize()
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    del cache, prev_h0, banks, ids
    return tokenizer.decode(gen_toks), len(gen_toks), elapsed_ms


def eval_gsm8k_arms(
    model,
    tokenizer: Tokenizer,
    cache_dir: Path,
    arm_names: List[str],
    n_questions: int,
    max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
) -> dict:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test", cache_dir=str(cache_dir))
    # Deterministic evenly spaced slice of n_questions from GSM8K test (1319 questions)
    stride = len(ds) // n_questions
    q_indices = [i * stride for i in range(n_questions)]
    items = []
    for qi in q_indices:
        q_txt = ds[qi]["question"].strip()
        gold = norm_num(extract_gsm8k_gold(ds[qi]["answer"]))
        prompt = GSM8K_4SHOT + f"Question: {q_txt}\nAnswer: Let's think step by step."
        p_ids = [0] + tokenizer.encode(prompt).ids
        items.append({"idx": qi, "gold": gold, "prompt_ids": p_ids})

    arms_out: Dict[str, Any] = {}
    for aname in arm_names:
        arm = ARMS[aname]
        correct = 0
        rows = []
        tot_tok = 0
        tot_ms = 0.0
        for it in items:
            gen_txt, n_tok, ms = generate_gsm8k_single(
                model, tokenizer, it["prompt_ids"], max_new_tokens, arm, device, dtype, far_backend
            )
            pred = norm_num(extract_gsm8k_pred(gen_txt))
            ok = (pred == it["gold"] and pred != "")
            correct += int(ok)
            tot_tok += n_tok
            tot_ms += ms
            rows.append({
                "idx": it["idx"],
                "gold": it["gold"],
                "pred": pred,
                "ok": ok,
                "gen_tokens": n_tok,
                "ms": round(ms, 1),
            })
        acc = round(100.0 * correct / n_questions, 2)
        mean_tok = round(tot_tok / n_questions, 1)
        mean_ms = round(tot_ms / n_questions, 1)
        arms_out[aname] = {
            "correct": correct,
            "n_questions": n_questions,
            "acc_pct": acc,
            "mean_gen_tokens": mean_tok,
            "mean_ms_per_q": mean_ms,
            "tok_per_sec": round(1000.0 * tot_tok / max(1.0, tot_ms), 2),
            "per_question": rows,
        }
        print(
            f"[GSM8K n={n_questions}] {aname:24s} acc={acc:5.2f}% ({correct}/{n_questions}) "
            f"mean_tok={mean_tok:5.1f} mean_ms={mean_ms:7.1f}ms",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    return {"n_questions": n_questions, "max_new_tokens": max_new_tokens, "question_indices": q_indices, "arms": arms_out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("copy_relu2", "gsm8k_ref", "gsm8k_comp", "gsm8k_single"), required=True)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--model", default="zgcagi/Recurloop-1.3B")
    ap.add_argument("--cache-dir", type=Path, default=Path("/cache/hf"))
    ap.add_argument("--n-gsm8k", type=int, default=48)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.out.exists():
        ap.error(f"Refusing to overwrite: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    from huggingface_hub import snapshot_download
    local_dir = Path(snapshot_download(args.model, cache_dir=str(args.cache_dir)))
    model = AutoModelForCausalLM.from_pretrained(
        str(local_dir), trust_remote_code=True, torch_dtype=dtype, use_safetensors=True
    ).to(device).eval()
    tokenizer = Tokenizer.from_file(str(local_dir / "tokenizer.json"))
    far_backend = detect_far_backend(str(device), dtype)

    # Verify bit-exact trunk_hoisted parity before running
    with torch.inference_mode():
        chk_ids = torch.tensor([[0, 10, 20, 30, 40]], device=device)
        chk_banks = make_noise_banks(model, 5, 1, device, dtype)
        e = model.get_input_embeddings()(chk_ids)
        z = torch.stack((e, e), -2)
        freq = model.base.freqs_cis[:, :5]
        def _att(q, k, v):
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True).transpose(1, 2)
        h_ref = model.trunk(z, chk_banks[0], freq, 8, _att)
        h_hst = trunk_hoisted(model, z, chk_banks[0], freq, 8, _att)
        hoist_diff = float((h_ref - h_hst).abs().max().item())
        assert hoist_diff == 0.0, f"Hoisted trunk mismatch: {hoist_diff}"
    print(f"Loaded {args.model} on {torch.cuda.get_device_name(0)} | hoist_diff={hoist_diff} | part={args.part} | arm={args.arm}", flush=True)

    res: Dict[str, Any] = {
        "script": "exp2a_quality_and_relu2.py",
        "part": args.part,
        "arm_filter": args.arm,
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "far_backend": far_backend,
        "hoist_max_abs_diff": hoist_diff,
    }

    if args.part == "copy_relu2":
        tokens = load_wikitext_val_and_test_tokens(tokenizer, args.cache_dir)
        res["relu2_ffn_sparsity"] = measure_relu2_ffn_sparsity(model, tokens, device, dtype, n_prompt=512, n_decode=64)
        res["copy8k_window_diag"] = diagnose_copy8k_windows(model, tokens, device, dtype, far_backend)
    elif args.part == "gsm8k_ref":
        res["gsm8k"] = eval_gsm8k_arms(
            model, tokenizer, args.cache_dir, ["reference", "ref_T4_both"], args.n_gsm8k, 220, device, dtype, far_backend
        )
    elif args.part == "gsm8k_comp":
        res["gsm8k"] = eval_gsm8k_arms(
            model,
            tokenizer,
            args.cache_dir,
            ["last", "last_pre6_dec8", "last_pre6_dec8_3anc_135", "last_T4_both"],
            args.n_gsm8k,
            220,
            device,
            dtype,
            far_backend,
        )
    elif args.part == "gsm8k_single":
        assert args.arm in ARMS, f"Unknown --arm {args.arm}"
        res["gsm8k"] = eval_gsm8k_arms(
            model, tokenizer, args.cache_dir, [args.arm], args.n_gsm8k, 220, device, dtype, far_backend
        )

    res["elapsed_sec"] = round(time.monotonic() - t0, 2)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    print(f"SAVED {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
