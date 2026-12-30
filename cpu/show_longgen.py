"""Tables for longgen.py results.

usage: show_longgen.py tf  ARM=LONG.json[:CONTROL.json] ...
           LONG: teacher-forced run with a short exact prompt; CONTROL: the same sequences with an exact history up to
           the last segment. Prints KL and the change of NLL by segment, and the paired comparison on the last segment.
       show_longgen.py gen REFERENCE.json ARM=FILE.json ...
           free generation; REFERENCE is the run of the exact decoder with the same sampling noise.
Uncertainty: bootstrap over sequences, 2000 draws, half of the central 95% interval; differences are paired.
"""
import json
import sys

import numpy as np

rng = np.random.default_rng(0)


def half(x):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return (hi - lo) / 2


def arr(j, key):
    return np.array([r[key] for r in j["rows"]], dtype=float)             # (sequences, segments)


def pm(x, scale=1.0, digits=4):
    return f"{scale * np.mean(x):+.{digits}f} +- {scale * half(x):.{digits}f}"


mode, args = sys.argv[1], sys.argv[2:]
if mode == "tf":
    for spec in args:
        arm, files = spec.split("=")
        files = files.split(":")
        j = json.load(open(files[0]))
        kl, d = arr(j, "kl_ref_arm"), arr(j, "nll_arm") - arr(j, "nll_ref")
        n, L, seg = j["n_prompt"], j["L"], j["segment"]
        print(f"\n{arm}: teacher-forced, exact prompt of {n} tokens, {j['n_seq']} sequences, far reads {j['reads']}")
        print("   segment (positions)      KL(exact || arm)        change of NLL, nats      top-1 = exact")
        top = arr(j, "top1_same")
        for s in range(kl.shape[1]):
            print(f"   {n + s * seg:5d}..{n + (s + 1) * seg - 1:<5d}          {kl[:, s].mean():.5f} +- {half(kl[:, s]):.5f}     {pm(d[:, s], digits=5)}      {100 * top[:, s].mean():.2f}%")
        print(f"   all                       {kl.mean():.5f} +- {half(kl.mean(1)):.5f}     {pm(d.mean(1), digits=5)}      {100 * top.mean():.2f}%")
        print(f"   last minus first segment  {pm(kl[:, -1] - kl[:, 0], digits=5)}    {pm(d[:, -1] - d[:, 0], digits=5)}")
        slope = np.polyfit(np.arange(kl.shape[1]), kl.T, 1)[0]            # per sequence: KL change per segment
        print(f"   trend of KL per segment   {pm(slope, digits=6)}")
        if len(files) > 1:
            c = json.load(open(files[1]))
            assert [r["seq"] for r in c["rows"]] == [r["seq"] for r in j["rows"]] and c["L"] == L and c["n_prompt"] == L - seg
            ckl, cd = arr(c, "kl_ref_arm")[:, 0], arr(c, "nll_arm")[:, 0] - arr(c, "nll_ref")[:, 0]
            print(f"   last segment {L - seg}..{L - 1}, the same tokens, two histories:")
            print(f"      history written by the layout from {n}:   KL {kl[:, -1].mean():.5f}   change of NLL {d[:, -1].mean():+.5f}")
            print(f"      exact history up to {L - seg}:               KL {ckl.mean():.5f}   change of NLL {cd.mean():+.5f}")
            print(f"      difference (cost of the self-written history):  KL {pm(kl[:, -1] - ckl, digits=5)}   NLL {pm(d[:, -1] - cd, digits=5)}")
else:
    ref = json.load(open(args[0]))
    runs = [("reference", ref)] + [(s.split("=")[0], json.load(open(s.split("=")[1]))) for s in args[1:]]
    n, seg, nseg = ref["n_prompt"], ref["segment"], len(ref["rows"][0]["rep4"])
    print(f"free generation {ref['mode']}, prompt {n}, {ref['n_seq']} sequences, {nseg} segments of {seg} generated tokens")
    for title, key, scale, digits in (("KL(exact || arm) on the arm's own text", "kl_ref_arm", 1, 4), ("share of generated tokens that close a 4-gram seen before, %", "rep4", 100, 1),
                                      ("NLL of the generated tokens under the exact model, nats", "nll_ref", 1, 3), ("entropy of the exact model on the arm's text, nats", "ent_ref", 1, 3)):
        print(f"\n{title}")
        print("   arm          " + "".join(f"  seg {s + 1:<4d}" for s in range(nseg)) + "    all            last minus first     minus reference arm (all segments)")
        base = arr(ref, key)
        for arm, j in runs:
            x = arr(j, key)
            assert [r["seq"] for r in j["rows"]] == [r["seq"] for r in ref["rows"]]
            line = f"   {arm:12s} " + "".join(f"  {scale * x[:, s].mean():8.{digits}f}" for s in range(nseg))
            line += f"   {scale * x.mean():7.{digits}f} +- {scale * half(x.mean(1)):.{digits}f}   {pm(x[:, -1] - x[:, 0], scale, digits)}"
            if arm != "reference":
                line += f"     {pm(x.mean(1) - base.mean(1), scale, digits)}"
            print(line)
    print("\nagreement with the reference arm's tokens (same sampling noise)")
    for arm, j in runs[1:]:
        first, same = [], []
        for r0, r1 in zip(ref["rows"], j["rows"]):
            eq = [a == b for a, b in zip(r0["ids"], r1["ids"])]
            first.append(eq.index(False) if False in eq else len(eq))
            same.append(np.mean(eq))
        print(f"   {arm:12s} tokens before the first difference: median {int(np.median(first))}, range {min(first)}..{max(first)};  same token at the same position {100 * np.mean(same):.1f}%")
    print("\nsequences that end in a loop: share of the last 256 tokens that repeat the token 1..64 positions back (best period)")
    for arm, j in runs:
        vals = []
        for r in j["rows"]:
            x = np.array(r["ids"])
            vals.append(max(np.mean(x[-256:] == x[-256 - k:-k]) for k in range(1, 65)))
        print(f"   {arm:12s} mean {100 * np.mean(vals):5.1f}%   sequences above 50%: {sum(v > 0.5 for v in vals)} of {len(vals)}   largest {100 * max(vals):.0f}%")
