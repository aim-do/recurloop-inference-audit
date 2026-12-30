"""How the cost of the self-written history depends on its length.

Runs of one layout on the same real text differ only in the length N of the exact prompt. At a position p the history
written by the layout itself is p - N tokens long. For two runs with prompts N_long < N_ctrl the 255 positions right
after N_ctrl are compared: the control has almost no self-written history there, the long run has N_ctrl - N_long
tokens more of it, and the tokens are the same. The paired difference of KL(exact || arm) is the cost of that much
self-written far history. The share of the history is the extra self-written tokens divided by the history length
in the middle of the compared window.

usage: buildup.py NAME=N1:FILE1.npz,N2:FILE2.npz,...     (files written by pack.py)
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval.
"""
import sys

import numpy as np

rng = np.random.default_rng(0)


def half(x):
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


for spec in sys.argv[1:]:
    rng = np.random.default_rng(0)                            # the same draws for every layout, whatever the order of the arguments
    name, runs = spec.split("=")
    runs = {int(r.split(":")[0]): np.load(r.split(":")[1]) for r in runs.split(",")}
    kl = {n: z["kl"].astype(np.float64) for n, z in runs.items()}            # index i is position n + 1 + i
    ref = {n: z["nll_ref"].astype(np.float64) for n, z in runs.items()}
    rows, med = [], []
    for a in sorted(kl):
        for b in sorted(kl):
            if a < b:
                x, y = kl[a][:, b - a:b - a + 255], kl[b][:, :255]
                assert np.allclose(ref[a][:, b - a:b - a + 255], ref[b][:, :255], atol=2e-2), "not the same tokens"
                d = x.mean(1) - y.mean(1)
                rows.append((b - a, a, b, x.mean(), y.mean(), d))
                med.append((b - a, a, b, x, y))
    print(f"\n{name}: {next(iter(kl.values())).shape[0]} sequences; cost of the self-written far history, KL(exact || arm)")
    print("   self-written tokens more   exact prompt of the long run / of the control   positions compared   KL long run   KL control   difference, paired")
    for s, a, b, x, y, d in sorted(rows, key=lambda r: (r[0], r[1])):
        print(f"   {s:6d}                      {a:5d} / {b:<5d}                                  {b + 1}..{b + 255}        {x:.5f}       {y:.5f}      {d.mean():+.5f} +- {half(d):.5f}")
    by = {}
    for s, a, b, x, y, d in rows:
        by.setdefault(s, []).append(d)
    print("   mean over the pairs with the same length:")
    for s in sorted(by):
        d = np.mean(by[s], 0)
        print(f"   {s:6d}   {d.mean():+.5f} +- {half(d):.5f}   pairs: {len(by[s])}")
    lengths = sorted(by)
    if len(lengths) >= 3:
        per_seq = np.stack([np.mean(by[s], 0) for s in lengths])              # (lengths, sequences)
        slope = np.array([np.polyfit(lengths, per_seq[:, q], 1)[0] for q in range(per_seq.shape[1])]) * 256
        short, long_ = per_seq[:len(lengths) // 2].mean(0), per_seq[(len(lengths) + 1) // 2:].mean(0)
        print(f"   slope per 256 tokens of self-written history: {slope.mean():+.5f} +- {half(slope):.5f}")
        print(f"   longer half of the lengths minus the shorter half: {np.mean(long_ - short):+.5f} +- {half(long_ - short):.5f}")
    print("   the same by the median over positions (the mean is dominated by rare large values):")
    print("   self-written tokens more   prompts      their share of the history   median long run   median control   ratio          positions where the long run is worse   KL above 0.1: long run / control")
    for s_, a, b, x, y in sorted(med, key=lambda r: (r[0], r[1])):
        idx = rng.integers(0, x.shape[0], size=(2000, x.shape[0]))
        ratios = np.array([np.median(x[i]) / np.median(y[i]) for i in idx])
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        print(f"   {s_:6d}                      {a:5d} / {b:<5d}   {100 * s_ / (b + 128):5.0f}%                       {np.median(x):.5f}           {np.median(y):.5f}          {np.median(x) / np.median(y):.2f} [{lo:.2f}, {hi:.2f}]    {100 * (x > y).mean():.1f}%                                  {100 * (x > 0.1).mean():.2f}% / {100 * (y > 0.1).mean():.2f}%")
