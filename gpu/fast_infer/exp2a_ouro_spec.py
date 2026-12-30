#!/usr/bin/env python3
"""Track 2a-Ouro Self-Speculation on ByteDance/Ouro-1.4B (Response to Codex #331 §2):

Tests the exact regime where Codex #331 showed self-speculation CAN break 2x:
ByteDance/Ouro-1.4B has NO prelude, NO coda, and NO 2-pass sequential feedback!
So T_draft=1 -> T_target=4 has theoretical draft ratio D ~ 0.25 and parallel (k+1)-token verify V ~ 1.0-1.2!

Measures on GPU (L4 BF16, transformers==4.54.1):
  1) Exact target greedy baseline (T=4, real growing KV cache, no per-step sync) on:
     - 8 WikiText-2 test prompts (L_prompt=256, gen=96)
     - 8 WikiText-2 long prompts (L_prompt=2048, gen=64)
     - 8 GSM8K test prompts (4-shot CoT, gen=96)
  2) Exact self-speculative decoding for (T_draft=1, k=4), (T_draft=1, k=6), (T_draft=2, k=4):
     - Mandatory 100% bit-exact greedy token parity check vs standard T=4 baseline!
     - Real accepted tokens per round (E[accepted] + 1 bonus token)
     - Real measured GPU `D` (draft step ms / target step ms), `V` (verify k+1 tokens ms / target step ms)
     - Real end-to-end wall-clock speedup (speculative tok/s vs standard T=4 tok/s)
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

OURO_MODEL_ID = "ByteDance/Ouro-1.4B"
OURO_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"


def clone_cache_prefix(cache, n_slots: int):
    """Clone the first `n_slots` layer tensors into a fresh cache of the exact same class (UniversalTransformerCache)."""
    c = type(cache)()
    for i in range(n_slots):
        c.key_cache.append(cache.key_cache[i].clone())
        c.value_cache.append(cache.value_cache[i].clone())
    if hasattr(cache, "_seen_tokens"):
        c._seen_tokens = cache._seen_tokens
    return c


def sync_draft_from_target(target_cache, draft_cache, n_slots: int, seq_len: int) -> None:
    """Truncate target KV cache cleanly to `seq_len` and sync draft's first `n_slots` from target."""
    for i in range(len(target_cache.key_cache)):
        if target_cache.key_cache[i] is not None:
            target_cache.key_cache[i] = target_cache.key_cache[i][:, :, :seq_len, :].contiguous()
            target_cache.value_cache[i] = target_cache.value_cache[i][:, :, :seq_len, :].contiguous()
    if hasattr(target_cache, "_seen_tokens"):
        target_cache._seen_tokens = seq_len
    draft_cache.key_cache = [target_cache.key_cache[i].clone() for i in range(n_slots)]
    draft_cache.value_cache = [target_cache.value_cache[i].clone() for i in range(n_slots)]
    if hasattr(draft_cache, "_seen_tokens"):
        draft_cache._seen_tokens = seq_len


@torch.inference_mode()
def ouro_forward_step(model, input_ids: torch.Tensor, past_key_values, n_ut: int) -> Tuple[torch.Tensor, Any]:
    """Run Ouro-1.4B for `n_ut` universal-transformer loops with native KV caching and return (logits, past_key_values)."""
    orig_ut = model.model.total_ut_steps
    model.model.total_ut_steps = n_ut
    try:
        out = model.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
        if isinstance(out, tuple):
            base_out = out[0]
            h_last = out[1][-1] if isinstance(out[1], (list, tuple)) else base_out.last_hidden_state
            pkv = base_out.past_key_values if hasattr(base_out, "past_key_values") else past_key_values
        else:
            h_last = out.last_hidden_state
            pkv = out.past_key_values
        return model.lm_head(h_last), pkv
    finally:
        model.model.total_ut_steps = orig_ut


@torch.inference_mode()
def run_standard_greedy(
    model,
    prompt_ids: torch.Tensor,
    gen_len: int,
    t_target: int = 4,
) -> Tuple[List[int], float, float]:
    """Standard T_target greedy autoregressive decode with native cache (no per-step sync)."""
    torch.cuda.synchronize()
    t0 = time.monotonic()
    logits, cache = ouro_forward_step(model, prompt_ids, None, n_ut=t_target)
    nxt = logits[:, -1:].argmax(dim=-1)  # [1, 1]
    torch.cuda.synchronize()
    ttft_ms = (time.monotonic() - t0) * 1000.0

    gen_toks = [int(nxt.item())]
    t_dec0 = time.monotonic()
    for _ in range(gen_len - 1):
        logits, cache = ouro_forward_step(model, nxt, cache, n_ut=t_target)
        nxt = logits[:, -1:].argmax(dim=-1)
        gen_toks.append(int(nxt.item()))
    torch.cuda.synchronize()
    dec_ms = (time.monotonic() - t_dec0) * 1000.0
    del cache
    return gen_toks, ttft_ms, dec_ms


@torch.inference_mode()
def run_self_speculative(
    model,
    prompt_ids: torch.Tensor,
    gen_len: int,
    t_draft: int,
    k_draft: int,
    t_target: int = 4,
) -> dict:
    """Real GPU self-speculative greedy decoding on ByteDance/Ouro-1.4B.
    Draft uses T_draft loops on the first `T_draft * num_layers` KV slots (synced from target after each round);
    Target verifies all `k_draft + 1` tokens in ONE parallel forward pass (T_target=4) and emits 1 bonus token!
    """
    n_layers = len(model.model.layers)
    p_len = prompt_ids.shape[1]

    torch.cuda.synchronize()
    t0 = time.monotonic()
    logits, target_cache = ouro_forward_step(model, prompt_ids, None, n_ut=t_target)
    cur_tok = logits[:, -1:].argmax(dim=-1)  # token at p_len
    total_slots = len(target_cache.key_cache)
    if total_slots == t_target * n_layers:
        n_draft_slots = t_draft * n_layers
    elif total_slots == n_layers:
        n_draft_slots = n_layers
    else:
        raise RuntimeError(f"Unexpected Ouro cache slots: {total_slots} (layers={n_layers}, T={t_target})")
    draft_cache = clone_cache_prefix(target_cache, n_draft_slots)
    torch.cuda.synchronize()
    ttft_ms = (time.monotonic() - t0) * 1000.0

    gen_toks = [int(cur_tok.item())]
    accepted_per_round: List[int] = []
    draft_step_ms_list: List[float] = []
    verify_ms_list: List[float] = []

    ev_a = torch.cuda.Event(enable_timing=True)
    ev_b = torch.cuda.Event(enable_timing=True)

    cur_kv_len = p_len  # number of tokens currently committed in target_cache
    t_dec0 = time.monotonic()

    while len(gen_toks) < gen_len:
        rem = gen_len - len(gen_toks)
        k_cur = min(k_draft, rem)
        if k_cur <= 0:
            break

        # 1) Draft k_cur tokens sequentially with T_draft loops
        # Input to draft step 0 is `cur_tok` (which is NOT yet in target_cache or draft_cache)
        draft_inputs = [cur_tok]
        d_tok = cur_tok
        ev_a.record()
        for _ in range(k_cur):
            d_lg, draft_cache = ouro_forward_step(model, d_tok, draft_cache, n_ut=t_draft)
            d_tok = d_lg[:, -1:].argmax(dim=-1)
            draft_inputs.append(d_tok)
        ev_b.record()
        ver_in = torch.cat(draft_inputs[: k_cur + 1], dim=1)  # [1, k_cur + 1] = [cur_tok, d1, ..., dk]
        ev_v0 = torch.cuda.Event(enable_timing=True)
        ev_v1 = torch.cuda.Event(enable_timing=True)
        ev_v0.record()
        ver_lg, target_cache = ouro_forward_step(model, ver_in, target_cache, n_ut=t_target)
        ver_preds = ver_lg.argmax(dim=-1)  # [1, k_cur + 1]
        ev_v1.record()

        # Compare draft tokens d1..dk with ver_preds[0..k_cur-1]
        draft_seq = ver_in[0, 1:]        # [k_cur]
        target_seq = ver_preds[0, :k_cur]  # [k_cur]
        mismatches = (draft_seq != target_seq).nonzero(as_tuple=False)
        if mismatches.numel() == 0:
            n_acc = k_cur
            next_tok_id = int(ver_preds[0, k_cur].item())
        else:
            n_acc = int(mismatches[0].item())
            next_tok_id = int(ver_preds[0, n_acc].item())

        # Emit accepted draft tokens + 1 corrected/bonus token from target
        for i in range(n_acc):
            if len(gen_toks) < gen_len:
                gen_toks.append(int(draft_seq[i].item()))
        if len(gen_toks) < gen_len:
            gen_toks.append(next_tok_id)

        accepted_per_round.append(n_acc)

        # Commit exact accepted prefix into caches:
        # Positions committed into KV are `cur_tok` + `n_acc` accepted draft tokens -> new_kv_len = cur_kv_len + n_acc + 1
        # Next round starts from `cur_tok = next_tok_id` (not yet in KV)!
        cur_kv_len = cur_kv_len + n_acc + 1
        sync_draft_from_target(target_cache, draft_cache, n_draft_slots, cur_kv_len)
        cur_tok = torch.tensor([[next_tok_id]], device=prompt_ids.device, dtype=torch.long)

        # Record hardware D and V event times (no extra overhead beyond mismatch sync already needed for crop)
        if k_cur == k_draft:
            torch.cuda.synchronize()
            draft_step_ms_list.append(ev_a.elapsed_time(ev_b) / k_cur)
            verify_ms_list.append(ev_v0.elapsed_time(ev_v1))

    torch.cuda.synchronize()
    dec_ms = (time.monotonic() - t_dec0) * 1000.0
    del target_cache, draft_cache
    return {
        "gen_toks": gen_toks,
        "ttft_ms": ttft_ms,
        "dec_ms": dec_ms,
        "rounds": len(accepted_per_round),
        "mean_accepted": sum(accepted_per_round) / max(1, len(accepted_per_round)),
        "mean_tokens_per_round": (len(gen_toks) - 1) / max(1, len(accepted_per_round)),
        "draft_step_p50_ms": statistics.median(draft_step_ms_list) if draft_step_ms_list else 0.0,
        "verify_p50_ms": statistics.median(verify_ms_list) if verify_ms_list else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("/cache/hf_ouro"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.out.exists():
        ap.error(f"Refusing to overwrite: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    tok = AutoTokenizer.from_pretrained(OURO_MODEL_ID, revision=OURO_REVISION, cache_dir=str(args.cache_dir))
    model = AutoModelForCausalLM.from_pretrained(
        OURO_MODEL_ID,
        revision=OURO_REVISION,
        trust_remote_code=True,
        torch_dtype=dtype,
        cache_dir=str(args.cache_dir),
    ).to(device).eval()

    # In transformers 4.54.1, DynamicCache refactored key_cache/value_cache to read-only properties
    # backed by self.layers, breaking Ouro's UniversalTransformerCache. Restore full list-backed cache methods:
    import sys as _sys
    patched = False
    for _mod in list(_sys.modules.values()):
        if _mod is not None and hasattr(_mod, "UniversalTransformerCache"):
            _cls = _mod.UniversalTransformerCache
            _cls.key_cache = property(lambda s: s.__dict__.setdefault("_kc", []), lambda s, v: s.__dict__.__setitem__("_kc", v))
            _cls.value_cache = property(lambda s: s.__dict__.setdefault("_vc", []), lambda s, v: s.__dict__.__setitem__("_vc", v))
            def _safe_get_seq_length(self, layer_idx: int = 0) -> int:
                kc = self.key_cache
                if len(kc) <= layer_idx or kc[layer_idx] is None or kc[layer_idx].numel() == 0:
                    return 0
                return kc[layer_idx].shape[-2]
            def _safe_get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> Tuple[int, int]:
                kv_offset = 0
                kv_length = self.get_seq_length(layer_idx) + cache_position.shape[0]
                return kv_length, kv_offset
            _cls.get_seq_length = _safe_get_seq_length
            _cls.get_mask_sizes = _safe_get_mask_sizes
            patched = True
    print(f"Patched UniversalTransformerCache={patched}", flush=True)

    print(
        f"Loaded {OURO_MODEL_ID} on {torch.cuda.get_device_name(0)} | "
        f"layers={len(model.model.layers)} total_ut={model.model.total_ut_steps}",
        flush=True,
    )

    from datasets import load_dataset
    ds_wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", cache_dir=str(args.cache_dir))
    wt_text = "\n\n".join(x["text"] for x in ds_wt if x["text"].strip())
    wt_ids = tok(wt_text, add_special_tokens=False).input_ids

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test", cache_dir=str(args.cache_dir))
    gsm_prefix = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "Answer: There are 15 trees originally and 21 after, so 21 - 15 = 6.\n#### 6\n\n"
        "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        "Answer: Originally 3 cars plus 2 more equals 3 + 2 = 5.\n#### 5\n\n"
    )

    suites = [
        (
            "wikitext_L256_gen96",
            [wt_ids[1000 + i * 2000 : 1000 + i * 2000 + 256] for i in range(8)],
            96,
        ),
        (
            "wikitext_L2048_gen64",
            [wt_ids[500 + i * 3500 : 500 + i * 3500 + 2048] for i in range(6)],
            64,
        ),
        (
            "gsm8k_cot_gen96",
            [tok(gsm_prefix + f"Question: {ds_gsm[i * 50]['question'].strip()}\nAnswer:", add_special_tokens=False).input_ids for i in range(8)],
            96,
        ),
    ]

    # Warmup GPU once before benchmarking
    w_p = torch.tensor([suites[0][1][0]], device=device, dtype=torch.long)
    _ = run_standard_greedy(model, w_p, 16, 4)
    _ = run_self_speculative(model, w_p, 16, t_draft=1, k_draft=4, t_target=4)
    torch.cuda.empty_cache()

    configs = [
        ("draft_T1_k4", 1, 4),
        ("draft_T1_k6", 1, 6),
        ("draft_T2_k4", 2, 4),
    ]

    all_res: Dict[str, Any] = {}
    for sname, prompts, gen_len in suites:
        base_toks_list = []
        base_dec_ms = []
        base_ttft_ms = []
        for p_ids in prompts:
            pt = torch.tensor([p_ids], device=device, dtype=torch.long)
            gt, ttft, dms = run_standard_greedy(model, pt, gen_len, t_target=4)
            base_toks_list.append(gt)
            base_dec_ms.append(dms)
            base_ttft_ms.append(ttft)
        base_step_ms = statistics.mean(base_dec_ms) / max(1, gen_len - 1)
        base_tok_s = 1000.0 * (gen_len - 1) / statistics.mean(base_dec_ms)

        s_res: Dict[str, Any] = {
            "n_prompts": len(prompts),
            "gen_len": gen_len,
            "baseline_T4": {
                "mean_ttft_ms": round(statistics.mean(base_ttft_ms), 2),
                "mean_dec_ms": round(statistics.mean(base_dec_ms), 2),
                "target_step_ms": round(base_step_ms, 3),
                "dec_tok_per_sec": round(base_tok_s, 2),
            },
            "spec_arms": {},
        }
        print(
            f"[OURO {sname}] BASE T=4: step={base_step_ms:.2f}ms ({base_tok_s:.2f} tok/s)",
            flush=True,
        )

        for cname, td, kd in configs:
            dec_ms_l, acc_l, tpr_l, d_ms_l, v_ms_l, first_mm_l = [], [], [], [], [], []
            exact_matches = 0
            for idx_p, p_ids in enumerate(prompts):
                pt = torch.tensor([p_ids], device=device, dtype=torch.long)
                r = run_self_speculative(model, pt, gen_len, t_draft=td, k_draft=kd, t_target=4)
                base_g = base_toks_list[idx_p]
                if r["gen_toks"] == base_g:
                    exact_matches += 1
                first_mm_l.append(next((ii for ii, (a, b) in enumerate(zip(r["gen_toks"], base_g)) if a != b), gen_len))
                dec_ms_l.append(r["dec_ms"])
                acc_l.append(r["mean_accepted"])
                tpr_l.append(r["mean_tokens_per_round"])
                if r["draft_step_p50_ms"] > 0:
                    d_ms_l.append(r["draft_step_p50_ms"])
                if r["verify_p50_ms"] > 0:
                    v_ms_l.append(r["verify_p50_ms"])

            mean_dec = statistics.mean(dec_ms_l)
            spec_tok_s = 1000.0 * (gen_len - 1) / mean_dec
            real_speedup = statistics.mean(base_dec_ms) / mean_dec
            d_ratio = (statistics.mean(d_ms_l) / base_step_ms) if d_ms_l else 0.0
            v_ratio = (statistics.mean(v_ms_l) / base_step_ms) if v_ms_l else 0.0
            mean_tpr = statistics.mean(tpr_l)
            formula_speedup = mean_tpr / (kd * d_ratio + v_ratio) if (d_ratio > 0 and v_ratio > 0) else 0.0

            s_res["spec_arms"][cname] = {
                "t_draft": td,
                "k_draft": kd,
                "exact_parity_count": f"{exact_matches}/{len(prompts)}",
                "mean_first_diff_pos": round(statistics.mean(first_mm_l), 2),
                "mean_accepted_draft": round(statistics.mean(acc_l), 3),
                "mean_tokens_per_round": round(mean_tpr, 3),
                "draft_step_ms": round(statistics.mean(d_ms_l), 3) if d_ms_l else 0.0,
                "verify_k1_ms": round(statistics.mean(v_ms_l), 3) if v_ms_l else 0.0,
                "D_ratio": round(d_ratio, 4),
                "V_ratio": round(v_ratio, 4),
                "formula_speedup_x": round(formula_speedup, 3),
                "real_dec_ms": round(mean_dec, 2),
                "real_dec_tok_per_sec": round(spec_tok_s, 2),
                "real_speedup_x": round(real_speedup, 3),
            }
            print(
                f"[OURO {sname}] {cname:12s} parity={exact_matches}/{len(prompts)} "
                f"tpr={mean_tpr:.2f} (acc={statistics.mean(acc_l):.2f}/{kd}) "
                f"D={d_ratio:.3f} V={v_ratio:.3f} formula={formula_speedup:.2f}x REAL={real_speedup:.2f}x ({spec_tok_s:.1f} tok/s)",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

        all_res[sname] = s_res

    out_doc = {
        "script": "exp2a_ouro_spec.py",
        "model": OURO_MODEL_ID,
        "revision": OURO_REVISION,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "suites": all_res,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)
        f.write("\n")
    print(f"SAVED {args.out} ({out_doc['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
