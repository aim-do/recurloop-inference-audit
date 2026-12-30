"""Tables for roles.py: the error by who wrote the history (rows) and who reads it (columns).

usage: show_roles.py OUT_DIR [PER_POSITION_DIR_OF_LONGGEN]
With the second argument the four cells that longgen.py measured with physically compact caches are compared position by position.
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval; differences are paired.
"""
import os
import sys

import numpy as np

d = sys.argv[1].rstrip("/")
RULES = ("exact", "last", "first_last")
rng = np.random.default_rng(0)


def half(x):
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


Z = {(w, r): np.load(f"{d}/{w}__{r}.npz") for w in RULES for r in RULES if os.path.exists(f"{d}/{w}__{r}.npz")}
kl = {k: z["kl"].astype(np.float64) for k, z in Z.items()}
n_seq, n_pos = next(iter(kl.values())).shape
print(f"{n_seq} sequences, {n_pos} scored positions each; KL(exact model || decoder), history writer in rows, reader in columns")
for title, f in (("mean KL", lambda x: f"{x.mean():.5f} +- {half(x.mean(1)):.5f}"), ("median KL over positions", lambda x: f"{np.median(x):.5f}"),
                 ("share of positions with KL above 0.1, %", lambda x: f"{100 * (x > 0.1).mean():.2f}"),
                 ("99th percentile of KL", lambda x: f"{np.percentile(x, 99):.4f}")):
    print(f"\n{title}")
    print("   writer \\ reader   " + "".join(f"{r:>22s}" for r in RULES))
    for w in RULES:
        print(f"   {w:16s}  " + "".join(f"{f(kl[(w, r)]):>22s}" if (w, r) in kl else f"{'-':>22s}" for r in RULES))

print("\nchange of NLL against the exact model, nats (mean +- half interval)")
print("   writer \\ reader   " + "".join(f"{r:>22s}" for r in RULES))
for w in RULES:
    cells = []
    for r in RULES:
        z = Z[(w, r)]
        x = (z["nll_arm"].astype(np.float64) - z["nll_ref"].astype(np.float64)).mean(1)
        cells.append(f"{x.mean():+.5f} +- {half(x):.5f}")
    print(f"   {w:16s}  " + "".join(f"{c:>22s}" for c in cells))

print("\nread error, write error and both, paired by sequence (mean KL)")
print("   layout        read: exact history,      write: its history,       both: its history,        both minus (read + write)    write minus read")
print("                 the layout reads          the exact model reads     the layout reads")
for p in ("last", "first_last"):
    rd, wr, both = kl[("exact", p)].mean(1), kl[(p, "exact")].mean(1), kl[(p, p)].mean(1)
    print(f"   {p:12s}  {rd.mean():.5f} +- {half(rd):.5f}     {wr.mean():.5f} +- {half(wr):.5f}     {both.mean():.5f} +- {half(both):.5f}     "
          f"{np.mean(both - rd - wr):+.5f} +- {half(both - rd - wr):.5f}         {np.mean(wr - rd):+.5f} +- {half(wr - rd):.5f}")

print("\nthe two compact layouts compared, first_last minus last, paired by sequence (mean KL)")
for name, a, b in (("read error (exact history)", ("exact", "first_last"), ("exact", "last")), ("write error (exact reader)", ("first_last", "exact"), ("last", "exact")),
                   ("both (own history, own reading)", ("first_last", "first_last"), ("last", "last"))):
    x = kl[a].mean(1) - kl[b].mean(1)
    print(f"   {name:34s} {x.mean():+.5f} +- {half(x):.5f}   ({100 * x.mean() / kl[b].mean():+.0f}%)")

print("\nmixed pairs against the matched ones, paired by sequence (mean KL)")
for (w, r), base in ((("first_last", "last"), ("last", "last")), (("last", "first_last"), ("last", "last")),
                     (("first_last", "last"), ("first_last", "first_last")), (("last", "first_last"), ("first_last", "first_last"))):
    x = kl[(w, r)].mean(1) - kl[base].mean(1)
    print(f"   writer {w:10s} reader {r:10s} minus writer {base[0]:10s} reader {base[1]:10s}: {x.mean():+.5f} +- {half(x):.5f}")

if len(sys.argv) > 2:
    pp = sys.argv[2].rstrip("/")
    print("\ncheck against the physically compact caches of longgen.py (the same positions): largest absolute difference of KL, and of the means")
    for (w, r), f in ((("exact", "last"), "tf1792_last"), (("last", "last"), "tf256_last"), (("exact", "first_last"), "tf1792_first_last"),
                      (("first_last", "first_last"), "tf256_first_last")):
        old = np.load(f"{pp}/{f}.npz")["kl"].astype(np.float64)[:, -n_pos:]
        new = kl[(w, r)]
        print(f"   writer {w:10s} reader {r:10s} vs {f:18s}: max |diff| {np.abs(old - new).max():.2e}, means {old.mean():.6f} and {new.mean():.6f}")
