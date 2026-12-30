"""Paired comparison of layouts on the same real text (teacher-forced runs of longgen.py with the same prompt).

usage: compare_arms.py BASE=FILE.json ARM=FILE.json ...
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval.
"""
import json
import sys

import numpy as np

rng = np.random.default_rng(0)


def half(x):
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


def load(path):
    j = json.load(open(path))
    kl = np.array([r["kl_ref_arm"] for r in j["rows"]], dtype=float)
    d = np.array([r["nll_arm"] for r in j["rows"]], dtype=float) - np.array([r["nll_ref"] for r in j["rows"]], dtype=float)
    return [r["seq"] for r in j["rows"]], kl, d


(base_name, base_path), others = sys.argv[1].split("="), [a.split("=") for a in sys.argv[2:]]
seqs, kl0, d0 = load(base_path)
print(f"base {base_name}: KL {kl0.mean():.5f}, change of NLL {d0.mean():+.5f}; {len(seqs)} sequences, {kl0.shape[1]} segments")
print("   arm      KL          KL minus base, all segments     first segment              last segment               change of NLL minus base")
for name, path in others:
    s, kl, d = load(path)
    assert s == seqs
    x = kl - kl0
    print(f"   {name:6s}   {kl.mean():.5f}     {x.mean():+.5f} +- {half(x.mean(1)):.5f}             {x[:, 0].mean():+.5f} +- {half(x[:, 0]):.5f}       {x[:, -1].mean():+.5f} +- {half(x[:, -1]):.5f}       {(d - d0).mean():+.5f} +- {half((d - d0).mean(1)):.5f}")
    seg = np.arange(x.shape[1])
    slope = np.array([np.polyfit(seg, row, 1)[0] for row in x])
    print(f"            excess KL by segment: {' '.join(f'{v:+.5f}' for v in x.mean(0))};  last minus first {np.mean(x[:, -1] - x[:, 0]):+.5f} +- {half(x[:, -1] - x[:, 0]):.5f};  trend per segment {slope.mean():+.6f} +- {half(slope):.6f}")
