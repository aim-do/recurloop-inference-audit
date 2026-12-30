"""Shared helpers for the Recurloop measurements (CPU, fp32)."""
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

# RECURLOOP_REPO: a clone of github.com/zgcagi/recurloop (the model code is imported from it, not copied here).
# RECURLOOP_WORK: a folder with weights/recurloop-113M (the public checkpoint) and meas/c4_long_2048.pt (prep_data.py).
REPO = os.path.abspath(os.environ.get("RECURLOOP_REPO", "recurloop"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from recurloop.configuration_recurloop import RecurloopConfig  # noqa: E402
from recurloop.modeling_recurloop import RecurloopForCausalLM, attention  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

SCRATCH = Path(os.environ.get("RECURLOOP_WORK", "work"))  # holds weights/ and meas/
WEIGHTS = SCRATCH / "weights" / "recurloop-113M"
DATA = SCRATCH / "meas" / "c4_long_2048.pt"  # built by prep_data.py


def load(folder=WEIGHTS):
    config = RecurloopConfig.from_pretrained(folder)
    model = RecurloopForCausalLM.from_pretrained(folder, config=config, torch_dtype=torch.float32).eval()
    tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    return model, tok


def noise_banks(model, passes, update=0):
    """Initial-state noise exactly as the reference decoder draws it: one bank per pass, shape (1, context, d)."""
    cfg = model.config
    template = torch.empty(1, cfg.max_position_embeddings, cfg.hidden_size, dtype=torch.float32)
    return [model.initial(template, update, k) for k in range(passes)]


def slot_layout(model, depth):
    """Order of attention calls inside one trunk pass: prelude blocks, depth x core blocks, coda blocks."""
    ell = model.config.stage_depth
    layout = [("prelude", 0, j) for j in range(ell)]
    layout += [("core", t, j) for t in range(depth) for j in range(ell)]
    layout += [("coda", 0, j) for j in range(ell)]
    return layout


@torch.inference_mode()
def forward_parallel(model, ids, passes=2, depth=8, hook=None, banks=None):
    """Teacher-forced full-sequence forward, same maths as RecurloopForCausalLM.forward but with the
    reference decoder's noise banks and an optional hook(pass_index, slot_index, q, k, v) -> output or None."""
    e = model.get_input_embeddings()(ids)
    B, L, _ = e.shape
    boundary = F.pad(ids[:, :-1].eq(1), (1, 0), value=True)
    freq = model.base.freqs_cis[:, :L]
    banks = noise_banks(model, passes) if banks is None else banks
    h = None
    for k in range(passes):
        second = e if h is None else model.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
        init = banks[k][:, :L].expand(B, -1, -1)
        slot = [0]

        def attend(q, kk, v, _k=k):
            i = slot[0]
            slot[0] += 1
            if hook is not None:
                r = hook(_k, i, q, kk, v)
                if r is not None:
                    return r
            return attention(q, kk, v)

        h = model.trunk(torch.stack((e, second), -2), init, freq, depth, attend)
    logits = (h @ model.base.lm_head.weight.T).float()
    return logits


def token_ce(logits, ids):
    """Per-token next-token cross-entropy, shape (B, L-1)."""
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="none").view(ids.size(0), -1)
