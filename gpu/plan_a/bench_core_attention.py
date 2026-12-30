"""Stage A1: Isolated Recurloop-1.3B core-attention CUDA-Graph GPU benchmark.

Extends Codex's `code/codex_2026_12_28/gpu.py` (8 physical layers interleaved, 2 passes batched,
16 heads x 128 dim, 8 core loops, 42 alternating CUDA-Graph replays) to evaluate:
  - `last_sdpa`       : PyTorch SDPA full read on every loop (8/8)
  - `last_flash`      : Exact flash_state full read on every loop (8/8)
  - `split_exact`     : Exact far + Triton edge-merge on every loop (overhead & accuracy check)
  - `merge_4anc`      : Codex #305 schedule (0, 1, 3, 5), sink=64, window=128 (4/8 far reads)
  - `merge_2anc_14`   : Claude #317 schedule (1, 4), sink=64, window=128 (2/8 far reads; loop 0 near-only)
  - `merge_2anc_03`   : Claude #317 schedule (0, 3), sink=64, window=128 (2/8 far reads)
  - `merge_2anc_14_w64`: Claude #317 schedule (1, 4), sink=0, window=64 (2/8 far reads, 64 edge tokens)
  - `short_sdpa`      : T=4 control via SDPA
  - `short_flash`     : T=4 control via flash_state

Acceptance gate from Codex #314 §6A:
  At L = 8192, far-transfer merge must save >= 15% core-attention time vs min(last_sdpa, last_flash).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F
import triton

from triton_far_merge import detect_far_backend, edges_merge, far_state, self_test


SCHEDULES = {
    "split_exact": (tuple(range(8)), 64, 128),
    "merge_4anc": ((0, 1, 3, 5), 64, 128),
    "merge_2anc_14": ((1, 4), 64, 128),
    "merge_2anc_03": ((0, 3), 64, 128),
    "merge_2anc_14_w64": ((1, 4), 0, 64),
}

MODES = (
    "last_sdpa",
    "last_flash",
    "split_exact",
    "merge_4anc",
    "merge_2anc_14",
    "merge_2anc_03",
    "merge_2anc_14_w64",
    "short_sdpa",
    "short_flash",
)


def make_inputs(device: str, layers: int, rows: int, heads: int, length: int, dtype: torch.dtype):
    qkv = torch.randn((3, 8, layers, rows, heads, 1, 128), device=device, dtype=dtype)
    kv = torch.randn((2, layers, rows, heads, length, 128), device=device, dtype=dtype)
    return qkv, kv


def run_step(inputs, method: str, backend: str):
    qkv, kv = inputs
    layers = kv.size(1)
    length = kv.size(4)
    state = {}
    outputs = []
    steps = 4 if method.startswith("short") else 8
    is_merge = method in SCHEDULES
    if is_merge:
        anchors, sink, window = SCHEDULES[method]
        anchor_set = set(anchors)
        cut = length - window
    for t in range(steps):
        for j in range(layers):
            q, kn, vn = qkv[:, t, j].unbind(0)
            k, v = kv[:, j].unbind(0)
            # Identical single-row write cost for all modes (last loop survives).
            k[:, :, -1:].copy_(kn)
            v[:, :, -1:].copy_(vn)
            if is_merge:
                if t in anchor_set:
                    fy, fz = far_state(q, k, v, sink, cut, backend=backend)
                    state[j] = (fy, fz)
                if j in state:
                    fy, fz = state[j]
                    out = edges_merge(q, k, v, fy, fz, sink=sink, window=window, end_len=length)
                else:
                    # Loop prior to first anchor (e.g., t=0 for schedule (1, 4)): edges only.
                    out = edges_merge(q, k, v, None, None, sink=sink, window=window, end_len=length)
            elif method.endswith("_flash"):
                out = far_state(q, k, v, 0, length, backend=backend)[0]
            else:
                out = F.scaled_dot_product_attention(q, k, v)
            outputs.append(out)
    return outputs


def verify_all_modes(device: str, dtype: torch.dtype, backend: str) -> dict:
    """Verify every merge schedule against an independent FP32 reference."""
    torch.manual_seed(310)
    layers = 2
    length = 351
    inputs = make_inputs(device, layers=layers, rows=2, heads=2, length=length, dtype=dtype)
    qkv, kv = inputs
    tol = 4e-3 if dtype == torch.bfloat16 else 2e-3
    errors = {}

    for method, (anchors, sink, window) in SCHEDULES.items():
        outputs = run_step(inputs, method, backend=backend)
        cut = length - window
        max_err = 0.0
        for t in range(8):
            past_anchors = [a for a in anchors if a <= t]
            src = max(past_anchors) if past_anchors else None
            for j in range(layers):
                q, kn, vn = qkv[:, t, j].float().unbind(0)
                k, v = kv[:, j].float().unbind(0)
                k[:, :, -1:] = kn
                v[:, :, -1:] = vn
                if src is None:
                    # Near-only reference (edges only)
                    if sink > 0:
                        k_e = torch.cat((k[:, :, :sink], k[:, :, cut:]), dim=2)
                        v_e = torch.cat((v[:, :, :sink], v[:, :, cut:]), dim=2)
                    else:
                        k_e, v_e = k[:, :, cut:], v[:, :, cut:]
                    ref = ((q @ k_e.transpose(-2, -1)) / math.sqrt(128)).softmax(-1) @ v_e
                else:
                    scores = q @ k.transpose(-2, -1)
                    scores[:, :, :, sink:cut] = qkv[0, src, j].float() @ k[:, :, sink:cut].transpose(-2, -1)
                    ref = (scores / math.sqrt(128)).softmax(-1) @ v
                err = float((outputs[t * layers + j].float() - ref).abs().max())
                max_err = max(max_err, err)
        assert max_err < tol, f"{method} max_err={max_err} >= tol={tol}"
        errors[method] = max_err

    for short_m, full_m in (("short_sdpa", "last_sdpa"), ("short_flash", "last_flash")):
        for x, y in zip(run_step(inputs, short_m, backend), run_step(inputs, full_m, backend)[: 4 * layers], strict=True):
            torch.testing.assert_close(x.float(), y.float(), atol=tol, rtol=tol)

    return errors


@torch.inference_mode()
def bench_one(batch: int, length: int, dtype: torch.dtype, repeats: int = 42, backend: str | None = None) -> dict:
    assert torch.cuda.is_available(), "CUDA required"
    if backend is None:
        backend = detect_far_backend("cuda", dtype)
    errors = verify_all_modes("cuda", dtype, backend)

    torch.manual_seed(310)
    layers, passes, heads, dim = 8, 2, 16, 128
    inputs = make_inputs("cuda", layers=layers, rows=passes * batch, heads=heads, length=length, dtype=dtype)
    kv_bytes = inputs[1].numel() * inputs[1].element_size()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, buffers = {}, {}
    samples = {m: [] for m in MODES}

    with torch.cuda.stream(stream):
        for method in MODES:
            for _ in range(4):
                run_step(inputs, method, backend=backend)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                buffers[method] = run_step(inputs, method, backend=backend)
            graphs[method] = g
            g.replay()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for r in range(repeats):
            shift = r % len(MODES)
            for method in MODES[shift:] + MODES[:shift]:
                start.record()
                graphs[method].replay()
                end.record()
                end.synchronize()
                samples[method].append(start.elapsed_time(end))

    torch.cuda.current_stream().wait_stream(stream)
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    graph_max_diff = {}
    for mode in ("last_flash", "split_exact"):
        mdiff = 0.0
        for x, y in zip(buffers["last_sdpa"], buffers[mode], strict=True):
            d_val = float((x.float() - y.float()).abs().max())
            mdiff = max(mdiff, d_val)
            torch.testing.assert_close(x.float(), y.float(), atol=tol, rtol=tol)
        graph_max_diff[mode] = mdiff

    median_ms = {m: statistics.median(v) for m, v in samples.items()}
    p95_ms = {m: sorted(v)[math.ceil(0.95 * len(v)) - 1] for m, v in samples.items()}
    best_full = min(median_ms["last_sdpa"], median_ms["last_flash"])
    best_full_name = "last_sdpa" if median_ms["last_sdpa"] <= median_ms["last_flash"] else "last_flash"
    savings_pct = {m: round(100.0 * (1.0 - median_ms[m] / best_full), 2) for m in MODES}
    speedup_vs_best_full = {m: round(best_full / median_ms[m], 4) for m in MODES}

    return dict(
        device=torch.cuda.get_device_name(),
        sm=list(torch.cuda.get_device_capability()),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        far_backend=backend,
        dtype=str(dtype).split(".")[-1],
        batch=batch,
        length=length,
        passes=passes,
        layers=layers,
        heads=heads,
        dim=dim,
        repeats=repeats,
        kv_bytes=kv_bytes,
        verify_max_abs_err=errors,
        graph_max_diff=graph_max_diff,
        best_full_mode=best_full_name,
        best_full_ms=best_full,
        median_ms=median_ms,
        p95_ms=p95_ms,
        savings_pct_vs_best_full=savings_pct,
        speedup_vs_best_full=speedup_vs_best_full,
        codex_gate_15pct_pass={
            "merge_4anc": savings_pct["merge_4anc"] >= 15.0,
            "merge_2anc_14": savings_pct["merge_2anc_14"] >= 15.0,
            "merge_2anc_03": savings_pct["merge_2anc_03"] >= 15.0,
        },
        ms=samples,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="Output JSON path (must not exist)")
    ap.add_argument("--batches", default="1,4,8", help="Comma-separated batch sizes")
    ap.add_argument("--lengths", default="2048,8192", help="Comma-separated KV lengths")
    ap.add_argument("--dtypes", default="fp16,bf16", help="Comma-separated dtypes: fp16,bf16")
    ap.add_argument("--repeats", type=int, default=42)
    args = ap.parse_args()

    if args.out.exists():
        ap.error(f"Refusing to overwrite existing file: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    kernel_checks = self_test("cuda")
    print("Kernel self_test PASSED:", json.dumps(kernel_checks, indent=2), flush=True)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    dtypes = [dtype_map[x.strip()] for x in args.dtypes.split(",") if x.strip()]

    runs = []
    for dt in dtypes:
        for length in lengths:
            for batch in batches:
                # Skip combos that would exceed 70% of VRAM just for KV
                need_bytes = 2 * 8 * (2 * batch) * 16 * length * 128 * 2
                total_vram = torch.cuda.get_device_properties(0).total_memory
                if need_bytes > 0.70 * total_vram:
                    print(f"[SKIP] dtype={dt} L={length} B={batch}: KV {need_bytes/1e9:.2f} GB > 70% VRAM", flush=True)
                    continue
                torch.cuda.empty_cache()
                res = bench_one(batch=batch, length=length, dtype=dt, repeats=args.repeats)
                runs.append(res)
                med = res["median_ms"]
                sav = res["savings_pct_vs_best_full"]
                print(
                    f"[{res['dtype']} L={length:5d} B={batch}] best_full={res['best_full_mode']} "
                    f"{res['best_full_ms']:.3f}ms | split={med['split_exact']:.3f}ms ({sav['split_exact']:+.1f}%) | "
                    f"4anc={med['merge_4anc']:.3f}ms ({sav['merge_4anc']:+.1f}%) | "
                    f"2anc_14={med['merge_2anc_14']:.3f}ms ({sav['merge_2anc_14']:+.1f}%) | "
                    f"2anc_w64={med['merge_2anc_14_w64']:.3f}ms ({sav['merge_2anc_14_w64']:+.1f}%) | "
                    f"short_T4={min(med['short_sdpa'], med['short_flash']):.3f}ms",
                    flush=True,
                )

    payload = dict(
        stage="A1_core_attention_microbench",
        elapsed_sec=round(time.monotonic() - t0, 2),
        kernel_self_test=kernel_checks,
        runs=runs,
    )
    with args.out.open("x") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Saved Stage A1 results to {args.out} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
