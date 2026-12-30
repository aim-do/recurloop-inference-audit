"""Does the error grow with length at equal difficulty of the position?

In free generation the text of a small model becomes repetitive, so the mean KL falls with length and could hide an
accumulating error. Here the positions are grouped by the exact model's NLL of the token at that position, and the KL
of the early segments (1-3) is compared with the late ones (5-7) inside every group, paired by sequence.

usage: by_difficulty.py NAME=FILE.npz ...     (files written by pack.py: arrays kl, nll_ref of shape (sequences, positions))
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval.
"""
import sys

import numpy as np

SEG = 256
EDGES = [0.0, 0.05, 0.5, 2.0, np.inf]
rng = np.random.default_rng(0)


def half(x):
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


for spec in sys.argv[1:]:
    name, path = spec.split("=")
    z = np.load(path)
    pad = lambda a: np.concatenate((np.full((a.shape[0], 1), np.nan), a.astype(np.float64)), 1)   # the first token after the prompt is not scored
    kl, nll = pad(z["kl"]), pad(z["nll_ref"])
    seg = np.arange(kl.shape[1]) // SEG                       # 0..6
    early, late = seg <= 2, seg >= 4
    print(f"\n{name}: {kl.shape[0]} sequences; KL(exact || arm) by the exact model's NLL of the token")
    print("   NLL of the token     share of positions early / late     KL early (segments 1-3)   KL late (5-7)    late minus early, paired      sequences")
    for lo, hi in zip(EDGES, EDGES[1:]):
        inb = (nll >= lo) & (nll < hi)
        e, l, se, sl = [], [], [], []
        for s in range(kl.shape[0]):
            me, ml = inb[s] & early, inb[s] & late
            se.append(me.sum() / early.sum()), sl.append(ml.sum() / late.sum())
            if me.sum() >= 5 and ml.sum() >= 5:
                e.append(kl[s, me].mean()), l.append(kl[s, ml].mean())
        e, l = np.array(e), np.array(l)
        label = f"{lo:g}..{hi:g}" if np.isfinite(hi) else f"above {lo:g}"
        print(f"   {label:16s}     {100 * np.mean(se):5.1f}% / {100 * np.mean(sl):5.1f}%                    {e.mean():.5f}                  {l.mean():.5f}          {np.mean(l - e):+.5f} +- {half(l - e):.5f}           {len(e)}")
    w = lambda m: np.array([np.nanmean(np.where(m[None, :], kl, np.nan)[s]) for s in range(kl.shape[0])])
    print(f"   all positions                                               {w(early).mean():.5f}                  {w(late).mean():.5f}          {np.mean(w(late) - w(early)):+.5f} +- {half(w(late) - w(early)):.5f}           {kl.shape[0]}")
