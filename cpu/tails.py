"""Rare large errors: distribution of the per-position KL(exact || arm) by segment.

usage: tails.py NAME=FILE.npz ...     (files written by pack.py: arrays kl, nll_ref, nll_arm of shape (sequences, positions))
"""
import sys

import numpy as np

SEG = 256
for spec in sys.argv[1:]:
    name, path = spec.split("=")
    kl = np.load(path)["kl"].astype(np.float64)
    kl = np.concatenate((np.full((kl.shape[0], 1), np.nan), kl), 1)     # the first token after the prompt is not scored
    print(f"\n{name}: {kl.shape[0]} sequences")
    print("   segment    mean      median    99th percentile   share above 0.1   share above 1.0   largest")
    for s in range(0, kl.shape[1], SEG):
        x = kl[:, s:s + SEG]
        x = x[~np.isnan(x)]
        print(f"   {s // SEG + 1:4d}      {x.mean():.5f}   {np.median(x):.5f}      {np.percentile(x, 99):.4f}          {100 * (x > 0.1).mean():5.2f}%            {100 * (x > 1.0).mean():5.3f}%        {x.max():.2f}")
    x = kl[~np.isnan(kl)]
    print(f"   all       {x.mean():.5f}   {np.median(x):.5f}      {np.percentile(x, 99):.4f}          {100 * (x > 0.1).mean():5.2f}%            {100 * (x > 1.0).mean():5.3f}%        {x.max():.2f}")
