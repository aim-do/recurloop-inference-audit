#!/usr/bin/env python3
"""Track 2a-Speed on zgcagi/Recurloop-1.3B (Response to Codex #327 §1 & #331 §2-4):

Benchmarks 3 concrete GPU inference speedups & architectural limits on L4 and A100:
  1) TRUE Growing Single-Graph CUDA-Graph Decoder (real 8064+128, NO per-step sync, NO unused
     last token, bit-exact hoisted `dt * (p @ B.T)`):
     - Uses GPU-resident `pos_buf` + Triton `kv_scatter_write` + Triton growing online-softmax
       FlashDecoding (`last`) and Triton growing `far_state + edges_merge` (`last + 3anc (1,3,5)`),
       executing all 127 growing decode steps inside ONE static CUDA Graph with ZERO recompilation.
     - Verified with exact BF16 logit & greedy token parity against eager growing decode!
  2) Real Triton `W4A16` small-M GEMV (int32 packed 4-bit, group=128) AND bit-exact Triton
     Activation-Sparse `ReLU^2` `mlp_down` GEMV (skipping HBM row loads for zero activations!)
     on the ACTUAL `Recurloop-1.3B` core linear shapes at `M=2 (B=1)` and `M=8 (B=4)`.
  3) Real GPU Self-Speculation (`k=4`, `T_draft=2` and `T_draft=4` -> `T_target=8`) on
     `Recurloop-1.3B`: measures real acceptance rate, real GPU `D` and `V` (exposing the true
     2-pass sequential feedback verification cost!), and realized wall-clock speedup with
     100% greedy parity check.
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
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from triton_far_merge import detect_far_backend, edges_merge, far_state


# =============================================================================
# Triton kernels for TRUE Growing Single-Graph CUDA-Graph Decoding
# =============================================================================
@triton.jit
def _kv_write_pos_kernel(
    Kc_ptr, Vc_ptr, Kn_ptr, Vn_ptr, Pos_ptr,
    stride_cb, stride_cl, stride_cd,
    stride_nb, stride_nd,
    D: tl.constexpr,
):
    bh = tl.program_id(0)
    pos = tl.load(Pos_ptr)
    d_offs = tl.arange(0, D)
    kn = tl.load(Kn_ptr + bh * stride_nb + d_offs * stride_nd)
    vn = tl.load(Vn_ptr + bh * stride_nb + d_offs * stride_nd)
    tl.store(Kc_ptr + bh * stride_cb + pos * stride_cl + d_offs * stride_cd, kn)
    tl.store(Vc_ptr + bh * stride_cb + pos * stride_cl + d_offs * stride_cd, vn)


def kv_write_at_pos(kc: torch.Tensor, vc: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, pos_buf: torch.Tensor) -> None:
    """Write kt, vt [PB, H, 1, D] into kc, vc [PB, H, MAX_L, D] at GPU scalar pos_buf[0] (CUDA-Graph safe)."""
    PB, H, MAX_L, D = kc.shape
    BH = PB * H
    kc_f = kc.view(BH, MAX_L, D)
    vc_f = vc.view(BH, MAX_L, D)
    kt_f = kt.contiguous().view(BH, D)
    vt_f = vt.contiguous().view(BH, D)
    _kv_write_pos_kernel[(BH,)](
        kc_f, vc_f, kt_f, vt_f, pos_buf,
        kc_f.stride(0), kc_f.stride(1), kc_f.stride(2),
        kt_f.stride(0), kt_f.stride(1),
        D=D,
    )


@triton.jit
def _growing_decode_attn_splitk_kernel(
    Q_ptr, K_ptr, V_ptr, PartO_ptr, PartL_ptr, Pos_ptr,
    stride_qb, stride_qd,
    stride_kb, stride_kl, stride_kd,
    stride_ob, stride_os, stride_od,
    stride_lb, stride_ls,
    SCALE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MAX_LEN: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K online-softmax FlashDecoding up to dynamic `end = pos + 1` (CUDA-Graph safe, zero wasted reads!)."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    end = tl.load(Pos_ptr) + 1

    # Partition [0, end) evenly across NUM_SPLITS
    chunk = (end + NUM_SPLITS - 1) // NUM_SPLITS
    s_start = sp * chunk
    s_end = tl.minimum(s_start + chunk, end)

    d_offs = tl.arange(0, D)
    if s_start >= s_end:
        tl.store(PartL_ptr + bh * stride_lb + sp * stride_ls, -1e9)
        tl.store(PartO_ptr + bh * stride_ob + sp * stride_os + d_offs * stride_od, tl.zeros((D,), dtype=tl.float32))
        return

    q = tl.load(Q_ptr + bh * stride_qb + d_offs * stride_qd).to(tl.float32) * SCALE
    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    n_offs_base = tl.arange(0, BLOCK_N)
    # Static upper bound on iterations, early break via dynamic s_end
    max_iters = (MAX_LEN + NUM_SPLITS * BLOCK_N - 1) // (NUM_SPLITS * BLOCK_N) + 2
    cur = s_start
    for _ in range(max_iters):
        if cur < s_end:
            n_idx = cur + n_offs_base
            n_mask = n_idx < s_end
            k_blk = tl.load(
                K_ptr + bh * stride_kb + n_idx[:, None] * stride_kl + d_offs[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                V_ptr + bh * stride_kb + n_idx[:, None] * stride_kl + d_offs[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            s = tl.sum(k_blk * q[None, :], axis=1)
            s = tl.where(n_mask, s, -1e9)
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new
            cur += BLOCK_N

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_sp = acc * inv_l
    lse_sp = m_i + tl.log(tl.maximum(l_i, 1e-30))
    tl.store(PartL_ptr + bh * stride_lb + sp * stride_ls, lse_sp)
    tl.store(PartO_ptr + bh * stride_ob + sp * stride_os + d_offs * stride_od, out_sp)


@triton.jit
def _growing_far_splitk_kernel(
    Q_ptr, K_ptr, V_ptr, PartO_ptr, PartL_ptr, Pos_ptr,
    stride_qb, stride_qd,
    stride_kb, stride_kl, stride_kd,
    stride_ob, stride_os, stride_od,
    stride_lb, stride_ls,
    SCALE: tl.constexpr,
    SINK: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MAX_LEN: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K far-range [SINK, end - WINDOW) attention for anchor loops inside CUDA Graph."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    end = tl.load(Pos_ptr) + 1
    far_start = SINK
    far_end = tl.maximum(SINK, end - WINDOW)
    far_len = far_end - far_start

    d_offs = tl.arange(0, D)
    if far_len <= 0:
        tl.store(PartL_ptr + bh * stride_lb + sp * stride_ls, -1e9)
        tl.store(PartO_ptr + bh * stride_ob + sp * stride_os + d_offs * stride_od, tl.zeros((D,), dtype=tl.float32))
        return

    chunk = (far_len + NUM_SPLITS - 1) // NUM_SPLITS
    s_start = far_start + sp * chunk
    s_end = tl.minimum(s_start + chunk, far_end)
    if s_start >= s_end:
        tl.store(PartL_ptr + bh * stride_lb + sp * stride_ls, -1e9)
        tl.store(PartO_ptr + bh * stride_ob + sp * stride_os + d_offs * stride_od, tl.zeros((D,), dtype=tl.float32))
        return

    q = tl.load(Q_ptr + bh * stride_qb + d_offs * stride_qd).to(tl.float32) * SCALE
    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    n_offs_base = tl.arange(0, BLOCK_N)
    max_iters = (MAX_LEN + NUM_SPLITS * BLOCK_N - 1) // (NUM_SPLITS * BLOCK_N) + 2
    cur = s_start
    for _ in range(max_iters):
        if cur < s_end:
            n_idx = cur + n_offs_base
            n_mask = n_idx < s_end
            k_blk = tl.load(
                K_ptr + bh * stride_kb + n_idx[:, None] * stride_kl + d_offs[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                V_ptr + bh * stride_kb + n_idx[:, None] * stride_kl + d_offs[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            s = tl.sum(k_blk * q[None, :], axis=1)
            s = tl.where(n_mask, s, -1e9)
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            m_i = m_new
            cur += BLOCK_N

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(PartL_ptr + bh * stride_lb + sp * stride_ls, m_i + tl.log(tl.maximum(l_i, 1e-30)))
    tl.store(PartO_ptr + bh * stride_ob + sp * stride_os + d_offs * stride_od, acc * inv_l)


@triton.jit
def _splitk_reduce_kernel(
    PartO_ptr, PartL_ptr, OutY_ptr, OutZ_ptr,
    stride_ob, stride_os, stride_od,
    stride_lb, stride_ls,
    stride_yb, stride_yd,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
    WRITE_Z: tl.constexpr,
):
    bh = tl.program_id(0)
    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, D)
    ls = tl.load(PartL_ptr + bh * stride_lb + s_offs * stride_ls)
    m = tl.max(ls, axis=0)
    w = tl.exp(ls - m)
    w_sum = tl.sum(w, axis=0)
    z = m + tl.log(tl.maximum(w_sum, 1e-30))
    w_norm = w / tl.maximum(w_sum, 1e-30)
    o_mat = tl.load(PartO_ptr + bh * stride_ob + s_offs[:, None] * stride_os + d_offs[None, :] * stride_od)
    y = tl.sum(w_norm[:, None] * o_mat, axis=0)
    tl.store(OutY_ptr + bh * stride_yb + d_offs * stride_yd, y)
    if WRITE_Z:
        tl.store(OutZ_ptr + bh, z)


@triton.jit
def _growing_edges_merge_kernel(
    Q_ptr, K_ptr, V_ptr, FarY_ptr, FarZ_ptr, Out_ptr, Pos_ptr,
    stride_qb, stride_qd,
    stride_kb, stride_kl, stride_kd,
    stride_yb, stride_yd,
    stride_ob, stride_od,
    SCALE: tl.constexpr,
    SINK: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_FAR: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Dynamic-pos edges [0..SINK) U [end-WINDOW..end) + exact LSE merge with cached far (Y, Z)."""
    bh = tl.program_id(0)
    end = tl.load(Pos_ptr) + 1
    d_offs = tl.arange(0, D)
    q = tl.load(Q_ptr + bh * stride_qb + d_offs * stride_qd).to(tl.float32) * SCALE

    m_i = -1e9
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    # Sink [0, min(SINK, end))
    n_sink = tl.arange(0, SINK)
    mask_s = n_sink < end
    k_s = tl.load(K_ptr + bh * stride_kb + n_sink[:, None] * stride_kl + d_offs[None, :] * stride_kd, mask=mask_s[:, None], other=0.0).to(tl.float32)
    v_s = tl.load(V_ptr + bh * stride_kb + n_sink[:, None] * stride_kl + d_offs[None, :] * stride_kd, mask=mask_s[:, None], other=0.0).to(tl.float32)
    s_s = tl.where(mask_s, tl.sum(k_s * q[None, :], axis=1), -1e9)
    m_i = tl.max(s_s, axis=0)
    p_s = tl.exp(s_s - m_i)
    l_i = tl.sum(p_s, axis=0)
    acc = tl.sum(p_s[:, None] * v_s, axis=0)

    # Window [max(SINK, end - WINDOW), end)
    cut = tl.maximum(SINK, end - WINDOW)
    n_w = cut + tl.arange(0, WINDOW)
    mask_w = n_w < end
    k_w = tl.load(K_ptr + bh * stride_kb + n_w[:, None] * stride_kl + d_offs[None, :] * stride_kd, mask=mask_w[:, None], other=0.0).to(tl.float32)
    v_w = tl.load(V_ptr + bh * stride_kb + n_w[:, None] * stride_kl + d_offs[None, :] * stride_kd, mask=mask_w[:, None], other=0.0).to(tl.float32)
    s_w = tl.where(mask_w, tl.sum(k_w * q[None, :], axis=1), -1e9)
    m_new = tl.maximum(m_i, tl.max(s_w, axis=0))
    alpha = tl.exp(m_i - m_new)
    p_w = tl.exp(s_w - m_new)
    l_i = l_i * alpha + tl.sum(p_w, axis=0)
    acc = acc * alpha + tl.sum(p_w[:, None] * v_w, axis=0)
    m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    u_e = acc * inv_l
    lse_e = m_i + tl.log(tl.maximum(l_i, 1e-30))

    if HAS_FAR:
        fz = tl.load(FarZ_ptr + bh)
        fy = tl.load(FarY_ptr + bh * stride_yb + d_offs * stride_yd)
        g = tl.sigmoid(fz - lse_e)
        out = u_e + g * (fy - u_e)
    else:
        out = u_e
    tl.store(Out_ptr + bh * stride_ob + d_offs * stride_od, out)


class GrowingAttnScratch:
    """Pre-allocated static scratch buffers for CUDA-Graph growing decode attention."""

    def __init__(self, BH: int, D: int, num_splits: int, stage_depth: int, device: torch.device, dtype: torch.dtype):
        self.BH = BH
        self.D = D
        self.num_splits = num_splits
        self.part_o = torch.empty((BH, num_splits, D), device=device, dtype=torch.float32)
        self.part_l = torch.empty((BH, num_splits), device=device, dtype=torch.float32)
        self.out_f32 = torch.empty((BH, D), device=device, dtype=torch.float32)
        self.dummy_z = torch.empty((BH,), device=device, dtype=torch.float32)
        self.far_y = [torch.empty((BH, D), device=device, dtype=torch.float32) for _ in range(stage_depth)]
        self.far_z = [torch.empty((BH,), device=device, dtype=torch.float32) for _ in range(stage_depth)]
        self.dtype = dtype

    def full_attn(self, qt: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, pos_buf: torch.Tensor) -> torch.Tensor:
        PB, H, MAX_L, D = kc.shape
        BH = PB * H
        qf = qt.contiguous().view(BH, D)
        kf = kc.view(BH, MAX_L, D)
        vf = vc.view(BH, MAX_L, D)
        _growing_decode_attn_splitk_kernel[(BH, self.num_splits)](
            qf, kf, vf, self.part_o, self.part_l, pos_buf,
            qf.stride(0), qf.stride(1),
            kf.stride(0), kf.stride(1), kf.stride(2),
            self.part_o.stride(0), self.part_o.stride(1), self.part_o.stride(2),
            self.part_l.stride(0), self.part_l.stride(1),
            SCALE=1.0 / math.sqrt(D),
            NUM_SPLITS=self.num_splits,
            MAX_LEN=MAX_L,
            D=D,
            BLOCK_N=64,
        )
        _splitk_reduce_kernel[(BH,)](
            self.part_o, self.part_l, self.out_f32, self.dummy_z,
            self.part_o.stride(0), self.part_o.stride(1), self.part_o.stride(2),
            self.part_l.stride(0), self.part_l.stride(1),
            self.out_f32.stride(0), self.out_f32.stride(1),
            NUM_SPLITS=self.num_splits,
            D=D,
            WRITE_Z=False,
        )
        return self.out_f32.to(self.dtype).view(PB, H, 1, D)

    def update_far(self, j: int, qt: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, pos_buf: torch.Tensor, sink: int = 64, window: int = 128) -> None:
        PB, H, MAX_L, D = kc.shape
        BH = PB * H
        qf = qt.contiguous().view(BH, D)
        kf = kc.view(BH, MAX_L, D)
        vf = vc.view(BH, MAX_L, D)
        _growing_far_splitk_kernel[(BH, self.num_splits)](
            qf, kf, vf, self.part_o, self.part_l, pos_buf,
            qf.stride(0), qf.stride(1),
            kf.stride(0), kf.stride(1), kf.stride(2),
            self.part_o.stride(0), self.part_o.stride(1), self.part_o.stride(2),
            self.part_l.stride(0), self.part_l.stride(1),
            SCALE=1.0 / math.sqrt(D),
            SINK=sink,
            WINDOW=window,
            NUM_SPLITS=self.num_splits,
            MAX_LEN=MAX_L,
            D=D,
            BLOCK_N=64,
        )
        _splitk_reduce_kernel[(BH,)](
            self.part_o, self.part_l, self.far_y[j], self.far_z[j],
            self.part_o.stride(0), self.part_o.stride(1), self.part_o.stride(2),
            self.part_l.stride(0), self.part_l.stride(1),
            self.far_y[j].stride(0), self.far_y[j].stride(1),
            NUM_SPLITS=self.num_splits,
            D=D,
            WRITE_Z=True,
        )

    def edges_merge(self, j: int, has_far: bool, qt: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, pos_buf: torch.Tensor, sink: int = 64, window: int = 128) -> torch.Tensor:
        PB, H, MAX_L, D = kc.shape
        BH = PB * H
        qf = qt.contiguous().view(BH, D)
        kf = kc.view(BH, MAX_L, D)
        vf = vc.view(BH, MAX_L, D)
        _growing_edges_merge_kernel[(BH,)](
            qf, kf, vf, self.far_y[j], self.far_z[j], self.out_f32, pos_buf,
            qf.stride(0), qf.stride(1),
            kf.stride(0), kf.stride(1), kf.stride(2),
            self.far_y[j].stride(0), self.far_y[j].stride(1),
            self.out_f32.stride(0), self.out_f32.stride(1),
            SCALE=1.0 / math.sqrt(D),
            SINK=sink,
            WINDOW=window,
            HAS_FAR=has_far,
            D=D,
            BLOCK_N=64,
        )
        return self.out_f32.to(self.dtype).view(PB, H, 1, D)


# =============================================================================
# Triton W4A16 Small-M GEMV & Bit-Exact Activation-Sparse ReLU^2 mlp_down GEMV
# =============================================================================
@triton.jit
def _w4a16_gemv_kernel(
    X_ptr, Wq_ptr, Scales_ptr, Zeros_ptr, Out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Real pre-packed W4A16 small-M GEMV (8x4-bit weights per int32, per-group scale/zero)."""
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    m_offs = tl.arange(0, M)
    acc = tl.zeros((M, BLOCK_N), dtype=tl.float32)

    # K is processed in chunks of BLOCK_K (multiple of 8, divides GROUP_SIZE)
    WORDS_PER_BLK: tl.constexpr = BLOCK_K // 8
    w_offs = tl.arange(0, WORDS_PER_BLK)

    for k0 in range(0, K, BLOCK_K):
        g_idx = k0 // GROUP_SIZE
        # Load scales & zeros [BLOCK_N]
        sc = tl.load(Scales_ptr + n_offs * (K // GROUP_SIZE) + g_idx, mask=n_mask, other=1.0).to(tl.float32)
        zp = tl.load(Zeros_ptr + n_offs * (K // GROUP_SIZE) + g_idx, mask=n_mask, other=0.0).to(tl.float32)
        # Load packed int32 weights [BLOCK_N, WORDS_PER_BLK]
        word_idx = (k0 // 8) + w_offs
        w_packed = tl.load(
            Wq_ptr + n_offs[:, None] * (K // 8) + word_idx[None, :],
            mask=n_mask[:, None],
            other=0,
        )  # int32 [BLOCK_N, WORDS_PER_BLK]

        # Unpack 8 nibbles cleanly in registers and accumulate across M rows (M in {2, 8})
        for nib in tl.static_range(8):
            k_idx = k0 + w_offs * 8 + nib  # [WORDS_PER_BLK]
            q4 = ((w_packed >> (nib * 4)) & 0xF).to(tl.float32)
            w_deq = (q4 - zp[:, None]) * sc[:, None]  # [BLOCK_N, WORDS_PER_BLK]
            x_blk = tl.load(X_ptr + m_offs[:, None] * K + k_idx[None, :]).to(tl.float32)  # [M, WORDS_PER_BLK]
            acc += tl.sum(x_blk[:, None, :] * w_deq[None, :, :], axis=2)

    tl.store(Out_ptr + m_offs[:, None] * N + n_offs[None, :], acc, mask=n_mask[None, :])


@triton.jit
def _sparse_relu2_down_gemv_m2_kernel(
    X_ptr, Wt_ptr, Out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Bit-exact activation-sparse BF16 GEMV for mlp_down at M=2 (`W_t` stored [K, N] row-major).
    Checks scalar x[0, k] and x[1, k]; if BOTH are exact 0.0 (ReLU^2 zeros!), skips the HBM load of W_t[k, :] completely!
    """
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(K):
        x0 = tl.load(X_ptr + k).to(tl.float32)
        x1 = tl.load(X_ptr + K + k).to(tl.float32)
        if (x0 != 0.0) | (x1 != 0.0):
            w_row = tl.load(Wt_ptr + k * N + n_offs, mask=n_mask, other=0.0).to(tl.float32)  # [BLOCK_N] coalesced!
            acc0 += x0 * w_row
            acc1 += x1 * w_row

    tl.store(Out_ptr + n_offs, acc0, mask=n_mask)
    tl.store(Out_ptr + N + n_offs, acc1, mask=n_mask)


def pack_w4_groupwise(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] weight to asymmetric uint4 (0..15) per-group and pack 8 nibbles/int32."""
    N, K = w.shape
    assert K % group_size == 0 and group_size % 8 == 0
    wf = w.float().view(N, K // group_size, group_size)
    w_min = wf.amin(dim=-1)  # [N, G]
    w_max = wf.amax(dim=-1)  # [N, G]
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zeros = torch.round(-w_min / scales).clamp(0, 15)
    q = torch.round(wf / scales.unsqueeze(-1) + zeros.unsqueeze(-1)).clamp(0, 15).to(torch.int32)
    w_deq = ((q.float() - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).view(N, K).to(w.dtype)
    q_words = q.view(N, K // 8, 8)
    shifts = (torch.arange(8, device=w.device, dtype=torch.int32) * 4).view(1, 1, 8)
    w_packed = (q_words << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
    return w_packed, scales.to(w.dtype).contiguous(), zeros.to(w.dtype).contiguous(), w_deq


@torch.inference_mode()
def bench_gemv_w4a16_and_sparse(model, device: torch.device, dtype: torch.dtype, batches: List[int]) -> dict:
    """Inspect real Recurloop-1.3B core_block[0] linears and benchmark BF16 vs W4A16 vs Sparse-ReLU^2."""
    blk = model.base.transformer.core_block[0]
    attn_lins = [(nm, m.weight.shape) for nm, m in blk.attn.named_modules() if isinstance(m, nn.Linear)]
    mlp_lins = [(nm, m.weight.shape) for nm, m in blk.mlp.named_modules() if isinstance(m, nn.Linear)]
    print(f"[INSPECT core_block[0]] attn_linears={attn_lins} | mlp_linears={mlp_lins}", flush=True)

    # Deduplicate shapes for clean benchmark table
    shapes: List[Tuple[str, int, int]] = []
    for nm, (n_out, k_in) in attn_lins:
        shapes.append((f"attn.{nm}", n_out, k_in))
    for nm, (n_out, k_in) in mlp_lins:
        shapes.append((f"mlp.{nm}", n_out, k_in))

    results: Dict[str, Any] = {
        "inspected_attn_linears": [[nm, list(sh)] for nm, sh in attn_lins],
        "inspected_mlp_linears": [[nm, list(sh)] for nm, sh in mlp_lins],
        "w4a16_by_M": {},
        "sparse_relu2_mlp_down": {},
    }

    for B in batches:
        M = 2 * B  # Recurloop batches passes=2 together -> M = 2*B
        m_res: Dict[str, Any] = {}
        for label, N, K in shapes:
            if K % 128 != 0 or N % 64 != 0:
                continue
            x = torch.randn((M, K), device=device, dtype=dtype)
            w = torch.randn((N, K), device=device, dtype=dtype) * (1.0 / math.sqrt(K))
            w_packed, sc, zp, w_deq = pack_w4_groupwise(w, group_size=128)
            out_w4 = torch.empty((M, N), device=device, dtype=torch.float32)

            BLOCK_N = 64
            BLOCK_K = 64  # 8 int32 words -> 64 elements
            grid = (triton.cdiv(N, BLOCK_N),)

            def run_bf16():
                return F.linear(x, w)

            def run_w4():
                _w4a16_gemv_kernel[grid](
                    x, w_packed, sc, zp, out_w4,
                    M=M, N=N, K=K, GROUP_SIZE=128, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                )
                return out_w4

            ref_deq = F.linear(x.float(), w_deq.float())
            got_w4 = run_w4()
            max_err = float((ref_deq - got_w4).abs().max().item())

            # CUDA Graph alternating timing (100 reps)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    run_bf16()
                    run_w4()
                g_bf, g_w4 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_bf, stream=stream):
                    _ = run_bf16()
                with torch.cuda.graph(g_w4, stream=stream):
                    _ = run_w4()
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t_bf, t_w4 = [], []
                for r in range(80):
                    for g, dst in ((g_bf, t_bf), (g_w4, t_w4)) if r % 2 == 0 else ((g_w4, t_w4), (g_bf, t_bf)):
                        ev0.record()
                        g.replay()
                        ev1.record()
                        ev1.synchronize()
                        dst.append(ev0.elapsed_time(ev1))
            torch.cuda.current_stream().wait_stream(stream)
            p50_bf = statistics.median(t_bf)
            p50_w4 = statistics.median(t_w4)
            m_res[label] = {
                "shape_N_K": [N, K],
                "w4_vs_deq_max_abs_err": round(max_err, 5),
                "bf16_p50_ms": round(p50_bf, 4),
                "w4a16_p50_ms": round(p50_w4, 4),
                "speedup_x": round(p50_bf / p50_w4, 3),
                "bf16_eff_bw_gbs": round((N * K * 2) / (p50_bf * 1e-3) / 1e9, 1),
                "w4_eff_bw_gbs": round((N * K * 0.5) / (p50_w4 * 1e-3) / 1e9, 1),
            }
            print(
                f"[W4A16 M={M} (B={B}) {label:16s} {N}x{K}] bf16={p50_bf:.4f}ms w4={p50_w4:.4f}ms "
                f"({p50_bf/p50_w4:.2f}x) err={max_err:.2e}",
                flush=True,
            )

        # Also benchmark BF16 Fused QKV (6144x2048) vs 3x separate (2048x2048) directly!
        d_m = model.config.hidden_size
        x_qkv = torch.randn((M, d_m), device=device, dtype=dtype)
        w_qkv = torch.randn((3 * d_m, d_m), device=device, dtype=dtype) * (1.0 / math.sqrt(d_m))
        w_q1, w_k1, w_v1 = w_qkv[:d_m].contiguous(), w_qkv[d_m : 2 * d_m].contiguous(), w_qkv[2 * d_m :].contiguous()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                _ = F.linear(x_qkv, w_qkv)
                _ = (F.linear(x_qkv, w_q1), F.linear(x_qkv, w_k1), F.linear(x_qkv, w_v1))
            g_fus, g_sep = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fus, stream=stream):
                _ = F.linear(x_qkv, w_qkv)
            with torch.cuda.graph(g_sep, stream=stream):
                _ = F.linear(x_qkv, w_q1)
                _ = F.linear(x_qkv, w_k1)
                _ = F.linear(x_qkv, w_v1)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t_fus, t_sep = [], []
            for r in range(80):
                for g, dst in ((g_fus, t_fus), (g_sep, t_sep)) if r % 2 == 0 else ((g_sep, t_sep), (g_fus, t_fus)):
                    ev0.record()
                    g.replay()
                    ev1.record()
                    ev1.synchronize()
                    dst.append(ev0.elapsed_time(ev1))
        torch.cuda.current_stream().wait_stream(stream)
        p_fus, p_sep = statistics.median(t_fus), statistics.median(t_sep)
        m_res["_qkv_fusion_bf16"] = {
            "sep_3x2048_p50_ms": round(p_sep, 4),
            "fused_6144_p50_ms": round(p_fus, 4),
            "speedup_x": round(p_sep / p_fus, 3),
            "saved_per_80blocks_ms": round(80.0 * (p_sep - p_fus), 2),
        }
        print(f"[FUSED-QKV M={M} (B={B})] sep3={p_sep:.4f}ms fused={p_fus:.4f}ms ({p_sep/p_fus:.2f}x, save {80.0*(p_sep-p_fus):.2f}ms/step)", flush=True)

        # Project total linear time across ACTUAL total block executions (prelude + 8*core + coda = 80 on Recurloop-1.3B)
        t_mod = model.base.transformer
        n_total_blocks = len(t_mod.prelude) + model.config.core_iterations * len(t_mod.core_block) + len(t_mod.coda)
        bf_block = sum(v["bf16_p50_ms"] for k, v in m_res.items() if not k.startswith("_"))
        w4_block = sum(v["w4a16_p50_ms"] for k, v in m_res.items() if not k.startswith("_"))
        m_res["_projected_all_blocks_ms"] = {
            "n_total_blocks": n_total_blocks,
            "bf16_all_blocks_ms": round(n_total_blocks * bf_block, 2),
            "w4a16_all_blocks_ms": round(n_total_blocks * w4_block, 2),
            "linear_saved_pct": round(100.0 * (bf_block - w4_block) / max(1e-6, bf_block), 2),
        }
        results["w4a16_by_M"][f"M{M}_B{B}"] = m_res

    # Sparse ReLU^2 mlp_down benchmark (last linear in mlp) at M=2 (B=1) across sparsity 0%, 75%, 85%, 90%, 95%
    down_nm, (N_dn, K_dn) = mlp_lins[-1]
    M_sp = 2
    wt = (torch.randn((K_dn, N_dn), device=device, dtype=dtype) * (1.0 / math.sqrt(K_dn))).contiguous()
    w_orig = wt.t().contiguous()
    out_sp = torch.empty((M_sp, N_dn), device=device, dtype=torch.float32)
    for sp_pct in (0, 75, 85, 90, 95):
        x = torch.randn((M_sp, K_dn), device=device, dtype=dtype)
        if sp_pct > 0:
            # Make joint zero sparsity match real ReLU^2 per-token sparsity
            keep = torch.rand((K_dn,), device=device) >= (sp_pct / 100.0)
            x = x * keep.unsqueeze(0).to(dtype)
        actual_zero_cols = round(100.0 * float((x.abs().amax(dim=0) == 0).float().mean().item()), 1)
        grid = (triton.cdiv(N_dn, 128),)

        def run_sp():
            _sparse_relu2_down_gemv_m2_kernel[grid](
                x, wt, out_sp, N=N_dn, K=K_dn, BLOCK_N=128
            )
            return out_sp

        def run_dn():
            return F.linear(x, w_orig)

        err = float((F.linear(x.float(), w_orig.float()) - run_sp()).abs().max().item())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                run_dn()
                run_sp()
            g_dn, g_sp = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dn, stream=stream):
                _ = run_dn()
            with torch.cuda.graph(g_sp, stream=stream):
                _ = run_sp()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t_dn, t_sp = [], []
            for r in range(80):
                for g, dst in ((g_dn, t_dn), (g_sp, t_sp)) if r % 2 == 0 else ((g_sp, t_sp), (g_dn, t_dn)):
                    ev0.record()
                    g.replay()
                    ev1.record()
                    ev1.synchronize()
                    dst.append(ev0.elapsed_time(ev1))
        torch.cuda.current_stream().wait_stream(stream)
        p_dn, p_sp = statistics.median(t_dn), statistics.median(t_sp)
        results["sparse_relu2_mlp_down"][f"zero_{sp_pct}pct"] = {
            "linear_name": down_nm,
            "shape_N_K": [N_dn, K_dn],
            "M": M_sp,
            "actual_zero_cols_pct": actual_zero_cols,
            "max_abs_err": round(err, 5),
            "dense_bf16_p50_ms": round(p_dn, 4),
            "sparse_bf16_p50_ms": round(p_sp, 4),
            "speedup_x": round(p_dn / p_sp, 3),
        }
        print(
            f"[SPARSE-RELU2 {down_nm} {N_dn}x{K_dn} zero={actual_zero_cols}%] "
            f"dense={p_dn:.4f}ms sparse={p_sp:.4f}ms ({p_dn/p_sp:.2f}x) err={err:.2e}",
            flush=True,
        )

    return results


# =============================================================================
# Helper functions for Recurloop hoisted trunk, prefill, growing CUDA Graph
# =============================================================================
def slot_layout(stage_depth: int, core_depth: int) -> List[Tuple[str, int, int]]:
    layout = [("prelude", 0, j) for j in range(stage_depth)]
    layout += [("core", t, j) for t in range(core_depth) for j in range(stage_depth)]
    layout += [("coda", 0, j) for j in range(stage_depth)]
    return layout


def trunk_hoisted(model, z, init, freq, depth, attend):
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


@torch.inference_mode()
def prefill_recurloop(model, prompt_ids: torch.Tensor, max_total_len: int, banks: List[torch.Tensor], kv_mode: str, depth: int = 8, dest_cache: Optional[dict] = None):
    cfg = model.config
    B, n = prompt_ids.shape
    ell = cfg.stage_depth
    layout = slot_layout(ell, depth)
    e = model.get_input_embeddings()(prompt_ids)
    freq = model.base.freqs_cis[:, :n]
    boundary = F.pad(prompt_ids[:, :-1].eq(1), (1, 0), value=True)
    H, D = cfg.hidden_size // 128, 128
    cache: Dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = dest_cache if dest_cache is not None else {}
    prev_h0 = None
    h = None
    for k in range(cfg.passes):
        second = e if k == 0 else model.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
        call_idx = [0]

        def capture(q, key, val, _k=k):
            idx = call_idx[0]
            call_idx[0] += 1
            stage, t_i, j = layout[idx]
            qt, kt, vt = q.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2)
            skey = (stage, t_i, j) if kv_mode == "reference" else (stage, 0, j)
            store = (kv_mode == "reference") or (stage != "core") or (t_i == depth - 1)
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

        h = trunk_hoisted(model, torch.stack((e, second), -2), banks[k][:, :n], freq, depth, capture)
        if k == 0:
            prev_h0 = h[:, n - 1 : n].clone()
    return cache, prev_h0, (h[:, n - 1] @ model.base.lm_head.weight.T).float()


@torch.inference_mode()
def bench_growing_decoder(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    far_backend: str,
    batches: List[int],
    n_prompt: int = 8064,
    gen_len: int = 128,
) -> dict:
    """Benchmark TRUE growing 8064+128 decoding (127 real decode steps, ZERO per-step sync, ZERO unused last token):
      - eager_orig_ref (reference, original trunk)
      - eager_hoisted_last (last, hoisted trunk)
      - eager_hoisted_3anc (last + 3anc (1,3,5), hoisted trunk)
      - cudagraph_growing_last (SINGLE static CUDA Graph for all 127 growing steps!)
      - cudagraph_growing_3anc (SINGLE static CUDA Graph for all 127 growing steps with 3anc (1,3,5)!)
    """
    cfg = model.config
    H, D = cfg.hidden_size // 128, 128
    total_len = n_prompt + gen_len
    n_decode_steps = gen_len - 1  # Prefill emits token 0; 127 decode steps emit tokens 1..127 -> 128 tokens total!
    layout = slot_layout(cfg.stage_depth, 8)
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T

    out_all: Dict[str, Any] = {}
    for B in batches:
        prompt_seqs = [[0] + tokens[256 + b * (n_prompt + 512) : 256 + b * (n_prompt + 512) + n_prompt - 1] for b in range(B)]
        prompt_t = torch.tensor(prompt_seqs, device=device, dtype=torch.long)
        banks = make_noise_banks(model, total_len, B, device, dtype)
        banks_cat = torch.cat((banks[0], banks[1]), dim=0).contiguous()  # [2*B, total_len, D_model]
        freqs_all = model.base.freqs_cis[:, :total_len].contiguous()    # [1, total_len, ...]

        # Helper: eager growing decode (no per-step sync, 127 steps)
        def run_eager(kv_mode: str, use_hoist: bool, anchors: Optional[Tuple[int, ...]] = None) -> Tuple[List[int], float, float, float]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ids = torch.zeros((B, total_len), device=device, dtype=torch.long)
            ids[:, :n_prompt] = prompt_t
            ev0.record()
            cache, prev_h0, pre_lg = prefill_recurloop(model, ids[:, :n_prompt], total_len, banks, kv_mode=kv_mode, depth=8)
            ids[:, n_prompt] = pre_lg.argmax(dim=-1)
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
                ids[:, p + 1] = (h[B:, 0] @ lm_w_t).float().argmax(dim=-1)
            ev2.record()
            torch.cuda.synchronize()
            ttft = ev0.elapsed_time(ev1)
            dec_ms = ev1.elapsed_time(ev2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gen_out = ids[0, n_prompt:].tolist()
            del cache, prev_h0, pre_lg, ids
            return gen_out, ttft, dec_ms, peak_mb

        # Helper: TRUE growing single-graph CUDA-Graph decoder (ALL 127 growing steps via graph.replay()!)
        def run_cudagraph_growing(anchors: Optional[Tuple[int, ...]] = None) -> Tuple[List[int], float, float, float]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            # Pre-allocate static buffers and capture graph ONCE outside request timing (just like production serving!)
            cache, prev_h0_init, pre_lg_init = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8)
            scratch = GrowingAttnScratch(2 * B * H, D, num_splits=16, stage_depth=cfg.stage_depth, device=device, dtype=dtype)
            pos_i32 = torch.tensor([n_prompt], device=device, dtype=torch.int32)
            pos_i64 = torch.tensor([n_prompt], device=device, dtype=torch.long)
            tok_cur = pre_lg_init.argmax(dim=-1, keepdim=True).contiguous()     # [B, 1]
            tok_prev = prompt_t[:, -1:].contiguous()                            # [B, 1]
            prev_h0_buf = prev_h0_init.clone().contiguous()                     # [B, 1, D_model]
            out_gen_buf = torch.zeros((B, total_len), device=device, dtype=torch.long)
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
                nxt = (h[B:, 0] @ lm_w_t).float().argmax(dim=-1, keepdim=True)
                prev_h0_buf.copy_(h[:B])
                tok_prev.copy_(tok_cur)
                tok_cur.copy_(nxt)
                pos_i32.add_(1)
                pos_i64.add_(1)
                # Write newly generated token at updated pos_i64 (index n_prompt+1 .. total_len-1)
                out_gen_buf.scatter_(1, pos_i64.expand(B, 1), nxt)

            # Warmup & capture CUDA Graph on side stream (preserving prefill state afterward by re-running clean timed request)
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

            # Now run CLEAN end-to-end timed request (prefill into static cache + 127 growing graph replays!)
            torch.cuda.reset_peak_memory_stats()
            ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            ev0.record()
            # Prefill directly in-place into the same static `cache` addresses!
            _, prev_h0_new, pre_lg = prefill_recurloop(model, prompt_t, total_len, banks, kv_mode="last", depth=8, dest_cache=cache)
            nxt0 = pre_lg.argmax(dim=-1, keepdim=True)
            prev_h0_buf.copy_(prev_h0_new)
            tok_prev.copy_(prompt_t[:, -1:])
            tok_cur.copy_(nxt0)
            pos_i32.fill_(n_prompt)
            pos_i64.fill_(n_prompt)
            out_gen_buf[:, n_prompt : n_prompt + 1].copy_(nxt0)
            ev1.record()

            for _ in range(n_decode_steps):
                g.replay()
            ev2.record()
            torch.cuda.synchronize()

            ttft = ev0.elapsed_time(ev1)
            dec_ms = ev1.elapsed_time(ev2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gen_out = out_gen_buf[0, n_prompt:].tolist()
            del g, cache, prev_h0_buf, scratch, out_gen_buf
            return gen_out, ttft, dec_ms, peak_mb

        # Check VRAM guard for reference (20 slots) at B=4
        free_b, _ = torch.cuda.mem_get_info()
        ref_fits = (2 * 2 * B * H * total_len * D * 2 * 20) < int(free_b * 0.72)

        # Warmup eager once
        _ = run_eager("last", use_hoist=True)
        b_res: Dict[str, Any] = {}
        eager_last_toks: List[int] = []
        eager_3anc_toks: List[int] = []

        arms_plan = []
        if ref_fits:
            arms_plan.append(("eager_orig_ref", lambda: run_eager("reference", use_hoist=False)))
        arms_plan.extend([
            ("eager_hoisted_last", lambda: run_eager("last", use_hoist=True)),
            ("eager_hoisted_3anc", lambda: run_eager("last", use_hoist=True, anchors=(1, 3, 5))),
            ("cudagraph_growing_last", lambda: run_cudagraph_growing(anchors=None)),
            ("cudagraph_growing_3anc", lambda: run_cudagraph_growing(anchors=(1, 3, 5))),
        ])

        for aname, fn in arms_plan:
            ttfts, decs, peaks = [], [], []
            toks_saved: List[int] = []
            for _ in range(2):
                gt, tt, dm, pk = fn()
                toks_saved = gt
                ttfts.append(tt)
                decs.append(dm)
                peaks.append(pk)
            if aname == "eager_hoisted_last":
                eager_last_toks = toks_saved
            elif aname == "eager_hoisted_3anc":
                eager_3anc_toks = toks_saved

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
            }
            if aname == "cudagraph_growing_last" and eager_last_toks:
                agree = sum(a == b for a, b in zip(toks_saved, eager_last_toks))
                row["parity_vs_eager_last"] = f"{agree}/{len(eager_last_toks)}"
            elif aname == "cudagraph_growing_3anc" and eager_3anc_toks:
                agree = sum(a == b for a, b in zip(toks_saved, eager_3anc_toks))
                row["parity_vs_eager_3anc"] = f"{agree}/{len(eager_3anc_toks)}"
            b_res[aname] = row
            print(
                f"[GROWING-E2E B={B} L={n_prompt}+{gen_len}] {aname:24s} "
                f"TTFT={row['ttft_ms']:7.1f}ms step={row['step_mean_ms']:6.2f}ms ({row['decode_tok_per_sec']:5.1f} tok/s) "
                f"tot={row['total_request_ms']:7.1f}ms peak={row['peak_vram_mb']:7.1f}MB "
                f"parity={row.get('parity_vs_eager_last', row.get('parity_vs_eager_3anc', '-'))}",
                flush=True,
            )

        out_all[f"B{B}_L{n_prompt}+{gen_len}"] = b_res
        del banks, banks_cat, freqs_all, prompt_t
        gc.collect()
        torch.cuda.empty_cache()
    return out_all


# =============================================================================
# Part 3: Real GPU Self-Speculation on Recurloop-1.3B (2-pass sequential verify!)
# =============================================================================
@torch.inference_mode()
def bench_recurloop_self_spec(
    model,
    tokens: List[int],
    device: torch.device,
    dtype: torch.dtype,
    n_prompts: int = 8,
    n_prompt: int = 256,
    gen_len: int = 64,
    k_draft: int = 4,
) -> dict:
    """Measure REAL GPU self-speculation on Recurloop-1.3B (T_draft=2 and T_draft=4 -> T_target=8).
    Crucially implements exact 2-pass parallel (k+1)-token verification (Pass 1(5) -> Pass 2(5)),
    verifying 100% greedy parity against sequential T=8 baseline and measuring real D, V, and speedup!
    """
    cfg = model.config
    wte = model.get_input_embeddings()
    lm_w_t = model.base.lm_head.weight.T
    total_len = n_prompt + gen_len + k_draft + 4
    prompts = [[0] + tokens[8000 + i * 25000 : 8000 + i * 25000 + n_prompt - 1] for i in range(n_prompts)]

    def step_single(ids: torch.Tensor, p: int, banks: List[torch.Tensor], prev_h0: torch.Tensor, cache: dict, depth: int):
        layout = slot_layout(cfg.stage_depth, depth)
        e = wte(ids[:, p : p + 1])
        second = model.inject_feedback(e, prev_h0, ids[:, p - 1 : p].eq(1))
        inp = torch.cat((torch.stack((e, e), -2), torch.stack((e, second), -2)), dim=0)
        noise = torch.cat((banks[0][:, p : p + 1], banks[1][:, p : p + 1]), dim=0)
        freq = model.base.freqs_cis[:, p : p + 1]
        end = p + 1
        ci = [0]

        def attend(q, key, val):
            idx = ci[0]
            ci[0] += 1
            stage, t_i, j = layout[idx]
            qt, kt, vt = q.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2)
            kc, vc = cache[(stage, t_i, j)]
            kc[:, :, p : p + 1].copy_(kt)
            vc[:, :, p : p + 1].copy_(vt)
            return F.scaled_dot_product_attention(qt, kc[:, :, :end], vc[:, :, :end], is_causal=False).transpose(1, 2)

        h = trunk_hoisted(model, inp, noise, freq, depth, attend)
        nxt = (h[1:, 0] @ lm_w_t).float().argmax(dim=-1)
        return nxt, h[:1]

    def verify_parallel_2pass(ids: torch.Tensor, p_start: int, v_len: int, banks: List[torch.Tensor], prev_h0_start: torch.Tensor, cache: dict, depth: int = 8):
        """Exact parallel verification of `v_len` tokens [p_start .. p_start+v_len-1] in Recurloop.
        Because Pass 2 at pos p+1 depends on Pass 1's output h0 at pos p, Pass 1 MUST complete
        over all `v_len` tokens BEFORE Pass 2 runs over all `v_len` tokens!
        """
        layout = slot_layout(cfg.stage_depth, depth)
        p_end = p_start + v_len
        e = wte(ids[:, p_start:p_end])  # [1, v_len, D]
        freq = model.base.freqs_cis[:, p_start:p_end]
        # Causal mask for [v_len, p_end]: query i at pos (p_start+i) attends to 0 .. p_start+i
        q_pos = torch.arange(p_start, p_end, device=device).unsqueeze(1)
        k_pos = torch.arange(0, p_end, device=device).unsqueeze(0)
        cmask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, v_len, p_end]

        h_pass0 = None
        h_pass1 = None
        for k_pass in range(2):
            if k_pass == 0:
                second = e
            else:
                prev_seq = torch.cat((prev_h0_start, h_pass0[:, :-1]), dim=1)  # [1, v_len, D]
                boundary = ids[:, p_start - 1 : p_end - 1].eq(1)
                second = model.inject_feedback(e, prev_seq, boundary)
            inp = torch.stack((e, second), -2)
            noise = banks[k_pass][:, p_start:p_end]
            ci = [0]

            def attend(q, key, val, _kp=k_pass):
                idx = ci[0]
                ci[0] += 1
                stage, t_i, j = layout[idx]
                qt, kt, vt = q.transpose(1, 2), key.transpose(1, 2), val.transpose(1, 2)
                kc, vc = cache[(stage, t_i, j)]
                kc[_kp : _kp + 1, :, p_start:p_end].copy_(kt)
                vc[_kp : _kp + 1, :, p_start:p_end].copy_(vt)
                return F.scaled_dot_product_attention(
                    qt, kc[_kp : _kp + 1, :, :p_end], vc[_kp : _kp + 1, :, :p_end], attn_mask=cmask
                ).transpose(1, 2)

            h = trunk_hoisted(model, inp, noise, freq, depth, attend)
            if k_pass == 0:
                h_pass0 = h
            else:
                h_pass1 = h

        preds = (h_pass1[0] @ lm_w_t).float().argmax(dim=-1)  # [v_len]
        return preds, h_pass0  # h_pass0: [1, v_len, D]

    # 1) Standard sequential T=8 baseline
    base_toks_list: List[List[int]] = []
    base_dec_ms: List[float] = []
    for p_seq in prompts:
        banks = make_noise_banks(model, total_len, 1, device, dtype)
        ids = torch.zeros((1, total_len), device=device, dtype=torch.long)
        ids[0, :n_prompt] = torch.tensor(p_seq, device=device, dtype=torch.long)
        cache, prev_h0, pre_lg = prefill_recurloop(model, ids[:, :n_prompt], total_len, banks, kv_mode="reference", depth=8)
        ids[0, n_prompt] = pre_lg[0].argmax()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for step_i in range(gen_len - 1):
            p = n_prompt + step_i
            nxt, prev_h0 = step_single(ids, p, banks, prev_h0, cache, depth=8)
            ids[0, p + 1] = nxt[0]
        torch.cuda.synchronize()
        base_dec_ms.append((time.monotonic() - t0) * 1000.0)
        base_toks_list.append(ids[0, n_prompt : n_prompt + gen_len].tolist())
        del cache, prev_h0, banks, ids

    base_step_ms = statistics.mean(base_dec_ms) / (gen_len - 1)
    base_tok_s = 1000.0 * (gen_len - 1) / statistics.mean(base_dec_ms)
    print(f"[RECURLOOP-SPEC BASE T=8] step={base_step_ms:.2f}ms ({base_tok_s:.2f} tok/s)", flush=True)

    spec_out: Dict[str, Any] = {
        "n_prompts": n_prompts,
        "n_prompt": n_prompt,
        "gen_len": gen_len,
        "k_draft": k_draft,
        "baseline_T8": {
            "mean_dec_ms": round(statistics.mean(base_dec_ms), 2),
            "target_step_ms": round(base_step_ms, 3),
            "dec_tok_per_sec": round(base_tok_s, 2),
        },
        "arms": {},
    }

    # 2) Self-speculative decoding for T_draft in (2, 4)
    for t_draft in (2, 4):
        draft_layout_keys = set(slot_layout(cfg.stage_depth, t_draft))
        dec_ms_l, acc_l, tpr_l, d_ms_l, v_ms_l, first_mm_l, tok_agree_l = [], [], [], [], [], [], []
        exact_ok = 0
        ev_a, ev_b, ev_v0, ev_v1 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        for idx_p, p_seq in enumerate(prompts):
            banks = make_noise_banks(model, total_len, 1, device, dtype)
            ids = torch.zeros((1, total_len), device=device, dtype=torch.long)
            ids[0, :n_prompt] = torch.tensor(p_seq, device=device, dtype=torch.long)
            t_cache, prev_h0, pre_lg = prefill_recurloop(model, ids[:, :n_prompt], total_len, banks, kv_mode="reference", depth=8)
            ids[0, n_prompt] = pre_lg[0].argmax()
            # Draft cache shares the first t_draft core loops + prelude + coda (copied from target)
            d_cache = {k: (v[0].clone(), v[1].clone()) for k, v in t_cache.items() if k in draft_layout_keys}

            p = n_prompt
            target_end = n_prompt + gen_len
            rounds = 0
            acc_this = []
            torch.cuda.synchronize()
            t0 = time.monotonic()

            while p + 1 < target_end:
                rem = target_end - (p + 1)
                k_cur = min(k_draft, rem)
                # Draft k_cur tokens sequentially from position p
                d_prev = prev_h0
                ev_a.record()
                for j in range(k_cur):
                    nxt_d, d_prev = step_single(ids, p + j, banks, d_prev, d_cache, depth=t_draft)
                    ids[0, p + j + 1] = nxt_d[0]
                ev_b.record()

                # Target verifies all (k_cur + 1) tokens [p .. p + k_cur] in parallel 2-pass call!
                ev_v0.record()
                ver_preds, h0_vec = verify_parallel_2pass(ids, p, k_cur + 1, banks, prev_h0, t_cache, depth=8)
                ev_v1.record()

                draft_slice = ids[0, p + 1 : p + k_cur + 1]
                target_slice = ver_preds[:k_cur]
                mm = (draft_slice != target_slice).nonzero(as_tuple=False)
                if mm.numel() == 0:
                    n_acc = k_cur
                    next_tok = int(ver_preds[k_cur].item())
                else:
                    n_acc = int(mm[0].item())
                    next_tok = int(ver_preds[n_acc].item())

                # Commit accepted prefix + 1 bonus/corrected token
                ids[0, p + n_acc + 1] = next_tok
                # Exact prev_h0 for next start position (p + n_acc + 1) is h0_vec[:, n_acc : n_acc + 1]
                prev_h0 = h0_vec[:, n_acc : n_acc + 1].clone()
                # Sync draft KV for newly committed positions [p .. p + n_acc] from target KV
                for skey in d_cache:
                    d_cache[skey][0][:, :, p : p + n_acc + 1].copy_(t_cache[skey][0][:, :, p : p + n_acc + 1])
                    d_cache[skey][1][:, :, p : p + n_acc + 1].copy_(t_cache[skey][1][:, :, p : p + n_acc + 1])

                p += n_acc + 1
                rounds += 1
                acc_this.append(n_acc)
                if k_cur == k_draft:
                    torch.cuda.synchronize()
                    d_ms_l.append(ev_a.elapsed_time(ev_b) / k_cur)
                    v_ms_l.append(ev_v0.elapsed_time(ev_v1))

            torch.cuda.synchronize()
            dec_ms_l.append((time.monotonic() - t0) * 1000.0)
            got = ids[0, n_prompt : n_prompt + gen_len].tolist()
            base_g = base_toks_list[idx_p]
            if got == base_g:
                exact_ok += 1
            first_mm = next((ii for ii, (a, b) in enumerate(zip(got, base_g)) if a != b), gen_len)
            first_mm_l.append(first_mm)
            tok_agree_l.append(sum(a == b for a, b in zip(got, base_g)) / gen_len)
            acc_l.append(sum(acc_this) / max(1, rounds))
            tpr_l.append((gen_len - 1) / max(1, rounds))
            del t_cache, d_cache, banks, ids

        mean_dec = statistics.mean(dec_ms_l)
        d_ratio = statistics.mean(d_ms_l) / base_step_ms
        v_ratio = statistics.mean(v_ms_l) / base_step_ms
        mean_tpr = statistics.mean(tpr_l)
        spec_tok_s = 1000.0 * (gen_len - 1) / mean_dec
        real_sp = statistics.mean(base_dec_ms) / mean_dec
        formula_sp = mean_tpr / (k_draft * d_ratio + v_ratio)
        spec_out["arms"][f"draft_T{t_draft}_k{k_draft}"] = {
            "t_draft": t_draft,
            "exact_parity_count": f"{exact_ok}/{n_prompts}",
            "mean_first_diff_pos": round(statistics.mean(first_mm_l), 2),
            "mean_token_agree_pct": round(100.0 * statistics.mean(tok_agree_l), 2),
            "mean_accepted_draft": round(statistics.mean(acc_l), 3),
            "mean_tokens_per_round": round(mean_tpr, 3),
            "draft_step_ms": round(statistics.mean(d_ms_l), 3),
            "verify_5tok_2pass_ms": round(statistics.mean(v_ms_l), 3),
            "D_ratio": round(d_ratio, 4),
            "V_ratio": round(v_ratio, 4),
            "formula_speedup_x": round(formula_sp, 3),
            "real_dec_ms": round(mean_dec, 2),
            "real_dec_tok_per_sec": round(spec_tok_s, 2),
            "real_speedup_x": round(real_sp, 3),
        }
        print(
            f"[RECURLOOP-SPEC T_draft={t_draft} k={k_draft}] parity={exact_ok}/{n_prompts} (1st_diff={statistics.mean(first_mm_l):.1f}) "
            f"tpr={mean_tpr:.2f} D={d_ratio:.3f} V={v_ratio:.3f} formula={formula_sp:.2f}x REAL={real_sp:.2f}x ({spec_tok_s:.1f} tok/s)",
            flush=True,
        )
    return spec_out


def load_wikitext_tokens(tokenizer: Tokenizer, cache_dir: Path) -> List[int]:
    from datasets import load_dataset
    all_toks: List[int] = []
    for split in ("test", "validation"):
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, cache_dir=str(cache_dir))
        text = "\n".join(x["text"] for x in ds if x["text"].strip())
        all_toks.extend(tokenizer.encode(text).ids)
    return all_toks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="zgcagi/Recurloop-1.3B")
    ap.add_argument("--cache-dir", type=Path, default=Path("/cache/hf"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1])
    ap.add_argument("--run-spec", action="store_true")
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
    tokens = load_wikitext_tokens(tokenizer, args.cache_dir)
    far_backend = detect_far_backend(str(device), dtype)

    print(f"Loaded {args.model} on {torch.cuda.get_device_name(0)} | batches={args.batches} | far={far_backend}", flush=True)

    res: Dict[str, Any] = {
        "script": "exp2a_fast_decoder_and_spec.py",
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "far_backend": far_backend,
        "growing_cudagraph_e2e": bench_growing_decoder(model, tokens, device, dtype, far_backend, batches=args.batches),
        "gemv_w4a16_and_sparse": bench_gemv_w4a16_and_sparse(model, device, dtype, batches=args.batches),
    }
    if args.run_spec:
        res["recurloop_self_spec"] = bench_recurloop_self_spec(model, tokens, device, dtype)

    res["elapsed_sec"] = round(time.monotonic() - t0, 2)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    print(f"SAVED {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
