"""Where the cost of the self-written history comes from: the last segment decoded twice.

LONG: the layout has written the history from position 256. CONTROL: the history is exact up to 1792, so inside the
last segment the control's own self-written history grows from 0 to 255 tokens. If the difference LONG - CONTROL
disappears along the segment, the cost comes from the recent tokens; if it stays, from the far history.

usage: history_cost.py NAME=LONG.npz:CONTROL.npz ...    (files written by pack.py)
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval; differences are paired.
"""
import sys

import numpy as np

rng = np.random.default_rng(0)


def half(x):
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


for spec in sys.argv[1:]:
    name, files = spec.split("=")
    long_f, ctrl_f = files.split(":")
    c = np.load(ctrl_f)["kl"].astype(np.float64)                 # (sequences, 255): positions 1793..2047
    l = np.load(long_f)["kl"].astype(np.float64)[:, -c.shape[1]:]
    assert np.allclose(np.load(long_f)["nll_ref"][:, -c.shape[1]:].astype(np.float64), np.load(ctrl_f)["nll_ref"].astype(np.float64), atol=2e-2), "not the same tokens"
    print(f"\n{name}: {c.shape[0]} sequences, last segment; KL(exact || arm)")
    print("   tokens after position 1792    history written from 256    exact history up to 1792    difference, paired")
    for a in range(0, c.shape[1], 64):
        x, y = l[:, a:a + 64].mean(1), c[:, a:a + 64].mean(1)
        print(f"   {a + 1:4d}..{min(a + 64, c.shape[1]):<4d}                     {x.mean():.5f}                     {y.mean():.5f}                {np.mean(x - y):+.5f} +- {half(x - y):.5f}")
    x, y = l.mean(1), c.mean(1)
    print(f"   all                           {x.mean():.5f}                     {y.mean():.5f}                {np.mean(x - y):+.5f} +- {half(x - y):.5f}")
    first, rest = (l - c)[:, :64].mean(1), (l - c)[:, 64:].mean(1)
    print(f"   difference in the first 64 tokens minus the rest: {np.mean(first - rest):+.5f} +- {half(first - rest):.5f}")
    q = lambda a: f"median {np.median(a):.5f}, 90th percentile {np.percentile(a, 90):.4f}, 99th {np.percentile(a, 99):.4f}, share above 0.1 {100 * (a > 0.1).mean():.2f}%, above 1.0 {100 * (a > 1.0).mean():.3f}%"
    print(f"   by position, history written from 256:  {q(l)}")
    print(f"   by position, exact history up to 1792:  {q(c)}")
