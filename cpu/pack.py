"""Pack the per-position arrays that longgen.py saves with LONGGEN_KEEP into one small file per run.

usage: pack.py KEEP_DIR NAME OUT.npz      (reads KEEP_DIR/NAME.b*.pt in batch order; float16 arrays kl, nll_ref, nll_arm)
"""
import glob
import os
import sys

import numpy as np
import torch

keep, name, out = sys.argv[1:4]
files = sorted(glob.glob(f"{keep}/{name}.b*.pt"), key=lambda f: int(f.rsplit(".b", 1)[1][:-3]))
if not files:
    sys.exit(f"no files {keep}/{name}.b*.pt: run longgen.py with LONGGEN_KEEP={keep} first")
parts = [torch.load(f) for f in files]
cat = lambda k: torch.cat([p[k] for p in parts]).numpy().astype(np.float16)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
np.savez_compressed(out, kl=cat("kl_ref_arm"), nll_ref=cat("nll_ref"), nll_arm=cat("nll_arm"))
print(name, "batches", len(files), "shape", cat("kl_ref_arm").shape)
