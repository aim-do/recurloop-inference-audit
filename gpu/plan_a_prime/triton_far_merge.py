"""Triton online-softmax far-attention merge kernels & exact (out, lse) far-state helpers.

Built for Plan A (joint GPU acceptance of #309 last-loop KV + #305 far-attention transfer
+ #317 2-anchor schedules). Generalizes Codex's `_edges` kernel (code/codex_2026_12_28/gpu.py)
to support:
  1. Dynamic valid sequence length `end_len <= max_len` on pre-allocated KV buffers (zero copy).
  2. Configurable `sink` (0 or 64) and `window` (64 or 128), plus arbitrary head_dim power-of-2 (128).
  3. `has_far=False` mode for loops prior to the first anchor (e.g. loop 0 in Claude's (1, 4) schedule).
  4. Both FP16 and BF16 inputs/outputs with FP32 online-softmax accumulation.
  5. Exact `(out, lse)` far-attention computation via PyTorch's `_scaled_dot_product_flash_attention`
     on SM80+ GPUs, with a portable Triton split-K flash-decoding fallback for SM75 (e.g. Kaggle T4).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _edges_merge_kernel(
    Q, K, V, FAR, LSE, OUT,
    STRIDE_BH,          # stride between consecutive (b, h) rows in K/V, in elements (= max_len * D)
    END_LEN,            # runtime valid length p + 1 (tokens [0 .. END_LEN-1])
    SINK: tl.constexpr,
    WINDOW: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_FAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Online softmax over edges [0 : SINK) U [END_LEN - WINDOW : END_LEN), optionally seeded with (FAR, LSE)."""
    row = tl.program_id(0)
    d = tl.arange(0, D)
    q = tl.load(Q + row * D + d).to(tl.float32)

    if HAS_FAR:
        num = tl.load(FAR + row * D + d).to(tl.float32)
        m = tl.load(LSE + row).to(tl.float32)
        den = tl.full((), 1.0, tl.float32)
    else:
        num = tl.zeros((D,), dtype=tl.float32)
        m = tl.full((), -float("inf"), tl.float32)
        den = tl.zeros((), dtype=tl.float32)

    total_edges: tl.constexpr = SINK + WINDOW
    kv_base = row * STRIDE_BH
    tail_start = END_LEN - WINDOW

    for i in tl.static_range(0, total_edges, BLOCK):
        local = i + tl.arange(0, BLOCK)
        valid = local < total_edges
        if SINK > 0:
            pos = tl.where(local < SINK, local, tail_start + (local - SINK))
        else:
            pos = tail_start + local
        pos_safe = tl.where(valid, pos, 0)
        offset = kv_base + pos_safe[:, None] * D + d[None, :]
        k = tl.load(K + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + offset, mask=valid[:, None], other=0.0).to(tl.float32)

        score = tl.sum(q[None, :] * k, axis=1) * SCALE
        score = tl.where(valid, score, -float("inf"))
        block_max = tl.max(score, axis=0)
        m1 = tl.maximum(m, block_max)
        rescale = tl.where(m == -float("inf"), 0.0, tl.exp(m - m1))
        w = tl.exp(score - m1)
        num = rescale * num + tl.sum(w[:, None] * v, axis=0)
        den = rescale * den + tl.sum(w, axis=0)
        m = m1

    tl.store(OUT + row * D + d, (num / den).to(OUT.dtype.element_ty))


def edges_merge(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    far_y: torch.Tensor | None,
    far_z: torch.Tensor | None,
    sink: int = 64,
    window: int = 128,
    end_len: int | None = None,
) -> torch.Tensor:
    """Merge cached far state (far_y, far_z) with edge tokens [0:sink) and [end_len-window:end_len).

    If far_y is None (e.g., core iteration prior to the first anchor), computes exact attention over
    the edge tokens only without launching a far read.
    """
    b, h, q_len, d = q.shape
    max_len = k.size(2)
    end = max_len if end_len is None else int(end_len)
    assert q_len == 1 and d == 128, f"Expected (B, H, 1, 128), got {q.shape}"
    assert k.shape == v.shape == (b, h, max_len, d)
    assert end > sink + window, f"end_len={end} must exceed sink+window={sink + window}"
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert k.numel() < 2**31

    has_far = far_y is not None
    if has_far:
        assert far_z is not None
        assert far_y.shape == q.shape and far_z.numel() == b * h
        assert far_y.is_contiguous() and far_z.is_contiguous()
        fy, fz = far_y, far_z
    else:
        # Unused dummy pointers when HAS_FAR=False (eliminated at compile time).
        fy = q
        fz = q

    out = torch.empty_like(q)
    stride_bh = k.stride(1)
    _edges_merge_kernel[(b * h,)](
        q, k, v, fy, fz, out,
        stride_bh,
        end,
        SINK=sink,
        WINDOW=window,
        D=d,
        SCALE=1.0 / math.sqrt(d),
        HAS_FAR=has_far,
        BLOCK=32,
        num_warps=4,
    )
    return out


# ---- Portable Triton Split-K Far Attention returning (out, lse) for SM75 / fallback ----

@triton.jit
def _splitk_far_stage1(
    Q, K, V, MID_OUT, MID_LSE,
    STRIDE_BH,
    START,
    FAR_LEN,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    split_id = tl.program_id(1)
    d = tl.arange(0, D)
    q = tl.load(Q + row * D + d).to(tl.float32)

    chunk = (FAR_LEN + NUM_SPLITS - 1) // NUM_SPLITS
    s_start = split_id * chunk
    s_end = tl.minimum(FAR_LEN, s_start + chunk)

    num = tl.zeros((D,), dtype=tl.float32)
    m = tl.full((), -float("inf"), tl.float32)
    den = tl.zeros((), dtype=tl.float32)

    kv_base = row * STRIDE_BH
    pos_idx = s_start
    while pos_idx < s_end:
        offs = pos_idx + tl.arange(0, BLOCK_N)
        valid = offs < s_end
        k_pos = START + tl.where(valid, offs, 0)
        offset = kv_base + k_pos[:, None] * D + d[None, :]
        k = tl.load(K + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + offset, mask=valid[:, None], other=0.0).to(tl.float32)
        score = tl.sum(q[None, :] * k, axis=1) * SCALE
        score = tl.where(valid, score, -float("inf"))
        bmax = tl.max(score, axis=0)
        m1 = tl.maximum(m, bmax)
        rescale = tl.where(m == -float("inf"), 0.0, tl.exp(m - m1))
        w = tl.exp(score - m1)
        num = rescale * num + tl.sum(w[:, None] * v, axis=0)
        den = rescale * den + tl.sum(w, axis=0)
        m = m1
        pos_idx += BLOCK_N

    out_idx = row * NUM_SPLITS + split_id
    if den > 0.0:
        tl.store(MID_OUT + out_idx * D + d, num / den)
        tl.store(MID_LSE + out_idx, m + tl.log(den))
    else:
        tl.store(MID_OUT + out_idx * D + d, tl.zeros((D,), dtype=tl.float32))
        tl.store(MID_LSE + out_idx, -float("inf"))


@triton.jit
def _splitk_far_stage2(
    MID_OUT, MID_LSE, OUT, LSE,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    s = tl.arange(0, NUM_SPLITS)
    lse_s = tl.load(MID_LSE + row * NUM_SPLITS + s)
    m = tl.max(lse_s, axis=0)
    w = tl.where(lse_s == -float("inf"), 0.0, tl.exp(lse_s - m))
    den = tl.sum(w, axis=0)
    out_acc = tl.zeros((D,), dtype=tl.float32)
    for k in tl.static_range(0, NUM_SPLITS):
        lk = tl.load(MID_LSE + row * NUM_SPLITS + k)
        wk = tl.where(lk == -float("inf"), 0.0, tl.exp(lk - m))
        vk = tl.load(MID_OUT + (row * NUM_SPLITS + k) * D + d)
        out_acc += wk * vk
    tl.store(OUT + row * D + d, (out_acc / den).to(OUT.dtype.element_ty))
    tl.store(LSE + row, m + tl.log(den))


def triton_flash_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start: int = 0,
    end: int | None = None,
    num_splits: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Portable Triton Split-K flash decoding returning (out, lse_fp32) over k[:, :, start:end]."""
    b, h, q_len, d = q.shape
    assert q_len == 1 and d == 128
    end_idx = k.size(2) if end is None else int(end)
    far_len = end_idx - start
    assert far_len > 0
    rows = b * h
    mid_out = torch.empty((rows, num_splits, d), device=q.device, dtype=torch.float32)
    mid_lse = torch.empty((rows, num_splits), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    lse = torch.empty((b, h, 1), device=q.device, dtype=torch.float32)
    _splitk_far_stage1[(rows, num_splits)](
        q, k, v, mid_out, mid_lse,
        k.stride(1),
        start,
        far_len,
        NUM_SPLITS=num_splits,
        D=d,
        SCALE=1.0 / math.sqrt(d),
        BLOCK_N=64,
        num_warps=4,
    )
    _splitk_far_stage2[(rows,)](
        mid_out, mid_lse, out, lse,
        NUM_SPLITS=num_splits,
        D=d,
        num_warps=4,
    )
    return out, lse


def dense_state(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference returning (out in q.dtype, lse in fp32)."""
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    out = (s.softmax(-1) @ v.float()).to(q.dtype).contiguous()
    lse = s.logsumexp(-1).contiguous()
    return out, lse


def aten_flash_state(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """PyTorch internal FlashAttention op returning (out, lse_fp32 in natural logs). Requires SM80+."""
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v)[:2]
    return out.contiguous(), lse.float().contiguous()


def detect_far_backend(device: str = "cuda", dtype: torch.dtype = torch.float16) -> str:
    """Probe and verify the fastest exact (out, lse) far-attention backend on this GPU (using strided K/V slice)."""
    if device != "cuda" or not torch.cuda.is_available():
        return "dense"
    q = torch.randn((2, 4, 1, 128), device="cuda", dtype=dtype)
    k = torch.randn((2, 4, 768, 128), device="cuda", dtype=dtype)
    v = torch.randn((2, 4, 768, 128), device="cuda", dtype=dtype)
    ks, vs = k[:, :, 64:449], v[:, :, 64:449]
    ref_y, ref_z = dense_state(q, ks, vs)
    try:
        y, z = aten_flash_state(q, ks, vs)
        err_y = float((y.float() - ref_y.float()).abs().max())
        err_z = float((z.float().reshape_as(ref_z) - ref_z.float()).abs().max())
        if err_y < 5e-3 and err_z < 5e-3:
            return "aten_flash"
    except Exception:
        pass
    # Verify portable Triton Split-K backend
    y, z = triton_flash_state(q, k, v, start=64, end=449)
    err_y = float((y.float() - ref_y.float()).abs().max())
    err_z = float((z.float().reshape_as(ref_z) - ref_z.float()).abs().max())
    assert err_y < 5e-3 and err_z < 5e-3, f"Triton far state failed: err_y={err_y}, err_z={err_z}"
    return "triton_flash"


def far_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start: int,
    end: int,
    backend: str = "aten_flash",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (far_out, far_lse) over k[:, :, start:end], v[:, :, start:end]."""
    if backend == "aten_flash":
        # Slicing along dim=2 is a zero-copy view; aten FA accepts strided K/V on dim=2.
        return aten_flash_state(q, k[:, :, start:end], v[:, :, start:end])
    if backend == "triton_flash":
        return triton_flash_state(q, k, v, start=start, end=end)
    if backend == "dense":
        return dense_state(q, k[:, :, start:end], v[:, :, start:end])
    raise ValueError(f"Unknown backend: {backend}")


def self_test(device: str = "cuda") -> dict:
    """Strict numerical checks against FP32 reference across all modes, dtypes, and dynamic lengths."""
    torch.manual_seed(42)
    dtypes = (torch.float16, torch.bfloat16) if device == "cuda" else (torch.float16,)
    report = {}
    for dtype in dtypes:
        backend = detect_far_backend(device, dtype)
        max_len = 768
        for end_len in (513, 768):
            for sink, window in ((64, 128), (0, 64)):
                q = torch.randn((2, 4, 1, 128), device=device, dtype=dtype)
                q_anc = torch.randn((2, 4, 1, 128), device=device, dtype=dtype)
                k = torch.randn((2, 4, max_len, 128), device=device, dtype=dtype)
                v = torch.randn((2, 4, max_len, 128), device=device, dtype=dtype)
                cut = end_len - window

                # 1. Exact split (same query for far and near)
                fy, fz = far_state(q, k, v, sink, cut, backend=backend)
                out_exact = edges_merge(q, k, v, fy, fz, sink=sink, window=window, end_len=end_len)
                s_ref = (q.float() @ k[:, :, :end_len].float().transpose(-2, -1)) / math.sqrt(128)
                ref_exact = s_ref.softmax(-1) @ v[:, :, :end_len].float()
                err_exact = float((out_exact.float() - ref_exact).abs().max())

                # 2. Transferred far state (q_anc for far, q for edges)
                fy_a, fz_a = far_state(q_anc, k, v, sink, cut, backend=backend)
                out_merge = edges_merge(q, k, v, fy_a, fz_a, sink=sink, window=window, end_len=end_len)
                s_mix = (q.float() @ k[:, :, :end_len].float().transpose(-2, -1)) / math.sqrt(128)
                s_mix[:, :, :, sink:cut] = (
                    q_anc.float() @ k[:, :, sink:cut].float().transpose(-2, -1)
                ) / math.sqrt(128)
                ref_merge = s_mix.softmax(-1) @ v[:, :, :end_len].float()
                err_merge = float((out_merge.float() - ref_merge).abs().max())

                # 3. Near-only (has_far=False, e.g. loop 0 in 2-anchor (1, 4))
                out_near = edges_merge(q, k, v, None, None, sink=sink, window=window, end_len=end_len)
                if sink > 0:
                    k_e = torch.cat((k[:, :, :sink], k[:, :, cut:end_len]), dim=2)
                    v_e = torch.cat((v[:, :, :sink], v[:, :, cut:end_len]), dim=2)
                else:
                    k_e, v_e = k[:, :, cut:end_len], v[:, :, cut:end_len]
                s_near = (q.float() @ k_e.float().transpose(-2, -1)) / math.sqrt(128)
                ref_near = s_near.softmax(-1) @ v_e.float()
                err_near = float((out_near.float() - ref_near).abs().max())

                tol = 4e-3 if dtype == torch.bfloat16 else 2e-3
                assert err_exact < tol, f"exact err {err_exact} >= {tol}"
                assert err_merge < tol, f"merge err {err_merge} >= {tol}"
                assert err_near < tol, f"near err {err_near} >= {tol}"
                key = f"{str(dtype).split('.')[-1]}_L{end_len}_s{sink}_w{window}"
                report[key] = dict(
                    backend=backend,
                    err_exact=err_exact,
                    err_merge=err_merge,
                    err_near=err_near,
                )
    return report


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = self_test(dev)
    for k, v in res.items():
        print(k, v)
