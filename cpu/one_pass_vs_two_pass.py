"""One pass or two per generated token, with a full or a last-loop cache: distance from the full two-pass model.

Recurloop's authors offer a faster decoding mode ("Cached (2)" in their paper): two passes over the prompt, then one
pass per generated token. It keeps one pass's cache, half of the full two-pass cache. This script compares it with
keeping both passes and storing only the last loop, under the same protocol: a parallel two-pass prefill of N_PREFILL
tokens, then N_DECODE tokens decoded one at a time on real text, scored against the full two-pass model.

    per_iter/own/all   two passes per token, full cache, decoded token by token   (the floor of the measurement)
    rolling            one pass per generated token, one stored set per loop      (the authors' cached mode)
    rolling/last       one pass per generated token, last loop only
    last/own/all       two passes per token, last loop only                       (the layout of the article)

usage: one_pass_vs_two_pass.py OUT_JSON WEIGHTS_DIR BATCH N_PREFILL N_DECODE FIRST_SEQ POLICY [POLICY ...]
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, forward_parallel, DATA  # noqa: E402
from policy_prefill import PrefillDecoder  # noqa: E402

STAGES = {"all": ("prelude", "core", "coda"), "core": ("core",), "edge": ("prelude", "coda"), "none": ()}

if len(sys.argv) < 8:
    sys.exit(__doc__)
out_json, weights, B, n, n_dec, first = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
policies = sys.argv[7:]
if os.path.exists(out_json):
    sys.exit(f"{out_json} exists; choose a new name")
Path(out_json).resolve().parent.mkdir(parents=True, exist_ok=True)
L = n + n_dec
model, tok = load(weights)
d = model.config.hidden_size
ids = torch.load(DATA).long()[first:first + B, :L]


def make(policy):
    parts = policy.split("/")
    if parts[0] == "rolling":
        core = parts[1] if len(parts) > 1 else "per_iter"
        return PrefillDecoder(model, B, L, passes=2, depth=8, core=core, rolling=True)
    return PrefillDecoder(model, B, L, passes=2, depth=8, core=parts[0], cross=parts[1], cross_stages=STAGES[parts[2]])


# reference: the full two-pass model on the same tokens, log-probabilities at positions n..L-1, kept in FP32
lp = torch.cat([F.log_softmax(forward_parallel(model, ids[c:c + 2], passes=2, depth=8).float(), -1)[:, n:] for c in range(0, B, 2)])
ref_ce = -lp[:, :-1].gather(2, ids[:, n + 1:, None]).squeeze(2)
ref_top1 = lp[:, :-1].argmax(-1)


class Shift:                                             # reference log-probabilities indexed by absolute position
    def __getitem__(self, idx):
        rows, p = idx
        return lp[rows, p - n]


summary, t_all = {}, time.time()
for policy in policies:
    dec = make(policy)
    t = time.time()
    res = dec.run_after_prefill(ids, n, ref_logprobs=Shift())
    diff = res["ce"] - ref_ce
    summary[policy] = dict(kv_sets_per_token=dec.n_physical_slots(), kv_kib_per_token_bf16=dec.n_physical_slots() * 2 * d * 2 / 1024,
                           predictions=int(diff.numel()), loss=res["ce"].mean().item(), ref_loss=ref_ce.mean().item(),
                           dloss=diff.mean().item(), dloss_se_over_documents=(diff.mean(1).std() / B ** 0.5).item(),
                           kl=res["kl"].mean().item(), kl_min=res["kl"].min().item(), top1_agree=(res["top1"] == ref_top1).float().mean().item(),
                           seconds=time.time() - t)
    s = summary[policy]
    print(f"{policy:18s} sets/token {s['kv_sets_per_token']:3d}  loss {s['loss']:.4f}  ref {s['ref_loss']:.4f}  "
          f"dloss {s['dloss']:+.4f} ({s['dloss_se_over_documents']:.4f})  KL {s['kl']:.6f} (min {s['kl_min']:+.1e})  top-1 agreement {s['top1_agree']:.4f}  {s['seconds']:.0f}s",
          flush=True)
    del dec, res
json.dump(dict(model=Path(weights).name, documents=B, first_document=first, n_prefill=n, n_decode=n_dec, hidden=d, precision="fp32",
               reference_logprobs="fp32",
               seconds=time.time() - t_all, summary=summary), open(out_json, "w"), indent=1)
