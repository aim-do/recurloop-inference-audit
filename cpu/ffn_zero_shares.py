"""Share of feed-forward units that are not zero in Recurloop-113M: per pass, for the two passes of a token together,
and for several sequences decoded together.

Recurloop's feed-forward layers use a squared ReLU. A unit that is exactly zero needs no column of the second
matrix. But the two passes of a token run as one batch, and so do the sequences of a batch: a column has to be
read if any row needs it. This script counts those unions while the last-loop decoder of longgen.py decodes real text.

usage: ffn_zero_shares.py WIKITEXT2_TEST_TOKENS.json [N_PROMPT] [N_STEPS]
       the token file is the one built for crosscheck_gpu.py (see REPRODUCE.md); three windows of it are used,
       starting at tokens 1,000, 21,018 and 41,036
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longgen import LongDecoder, load  # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 64
starts = [1000, 21018, 41036]
b = len(starts)
model, tok = load()
ids = json.load(open(sys.argv[1]))
data = torch.tensor([[0] + ids[i:i + n + steps - 1] for i in starts])

masks = {}


def hook(name):
    def save(module, args):
        x = args[0]                                      # input of the second feed-forward matrix
        if x.shape[1] == 1:                              # decoding steps only: (2 passes * b sequences, 1, units)
            masks.setdefault(name, []).append(x[:, 0].ne(0).reshape(2, b, -1))
    return save


handles = [layer.mlp.proj.register_forward_pre_hook(hook((stage, j)))
           for stage in ("prelude", "core_block", "coda") for j, layer in enumerate(model.base.transformer[stage])]
LongDecoder(model, b, n + steps, "last").decode(data, n)
for h in handles:
    h.remove()

print(f"Recurloop-113M, last-loop cache, FP32, {n}-token prompt, {steps} decoded tokens, {b} sequences of WikiText-2")
print("units that are not zero, % of the hidden units of a feed-forward layer")
print(f"{'stage':12s} {'pass 1':>8s} {'pass 2':>8s} {'either pass':>12s} {'any pass, any sequence':>24s}")
for stage, label in (("prelude", "prelude"), ("core_block", "core"), ("coda", "coda")):
    x = torch.stack([torch.stack(v) for (s, j), v in masks.items() if s == stage])     # (layers, calls, 2, b, units)
    assert x.shape[1] == steps * (8 if stage == "core_block" else 1), x.shape
    vals = (x[:, :, 0], x[:, :, 1], x.any(2), x.any(2).any(2))
    print(f"{label:12s} " + " ".join(f"{v.double().mean().item() * 100:{w}.2f}" for v, w in zip(vals, (8, 8, 12, 24))))
