"""Cross-check of the two independent decoders on Recurloop-113M: this CPU decoder (fp32) against the GPU decoder.

Rebuilds the windows of eval_recurloop_gpu.py::eval_continuation_and_copy(kind='text', total_len=1024, decode_len=128,
n_docs=16) from the WikiText-2 raw test split and decodes the last 128 positions with longgen.LongDecoder.
Prints the CPU values next to the ones stored in the GPU result file.

usage: crosscheck_gpu.py WIKITEXT2_TEST_TOKENS.json results/gpu/plan_a/stageA2_recurloop113m_fp32_v1.json
       the token file: json list of ids, tokenizer(''.join(rows of Salesforce/wikitext, wikitext-2-raw-v1, test))
"""
import json
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from longgen import LongDecoder, load, forward_parallel  # noqa: E402

tokens = json.load(open(sys.argv[1]))
theirs = json.load(open(sys.argv[2]))["text_L1024"]
total_len, decode_len, n_docs = theirs["total_len"], theirs["decode_len"], theirs["n_docs"]
stride = max(total_len + 128, (len(tokens) - total_len - 1000) // n_docs)
full = torch.tensor([[0] + tokens[1000 + i * stride:1000 + i * stride + total_len] for i in range(n_docs)])   # (docs, total_len + 1)
n, L = total_len - decode_len, total_len + 1          # predictions at positions n..total_len-1, targets full[:, n+1:]
model, tok = load()
ARMS = {"last": "last", "last_merge_4anc": "far:0,1,3,5:64:128", "last_merge_2anc_14": "far:1,4:64:128",
        "last_merge_2anc_03": "far:0,3:64:128", "last_merge_2anc_14_w64": "far:1,4:0:64"}
ref = torch.cat([F.log_softmax(forward_parallel(model, full[c:c + 4, :total_len]), -1)[:, n:] for c in range(0, n_docs, 4)])   # (docs, 128, V)
tgt = full[:, n + 1:, None]
ref_nll = -ref.gather(2, tgt).squeeze(2)
print(f"windows: {n_docs} x {total_len}, stride {stride}, corpus {len(tokens)} tokens; exact NLL on CPU {ref_nll.mean():.4f}, "
      f"reference arm on GPU {theirs['arms']['reference']['nll']['mean']:.4f}")
print("arm                          KL CPU     KL GPU        dNLL CPU    dNLL GPU       top-1 = exact, CPU / GPU")
for name, arm in ARMS.items():
    lps = []
    for c in range(0, n_docs, 8):
        dec = LongDecoder(model, 8, L, arm)
        lps.append(dec.decode(full[c:c + 8], n)[1])
    lp = torch.cat(lps)                               # (docs, 128, V)
    kl = (ref.exp() * (ref - lp)).sum(-1).mean().item()
    dnll = (-lp.gather(2, tgt).squeeze(2) - ref_nll).mean().item()
    agree = (lp.argmax(-1) == ref.argmax(-1)).float().mean().item()
    g = theirs["arms"][name]
    print(f"{name:26s} {kl:.6f}   {g['kl']['mean']:.6f}     {dnll:+.6f}   {g['dnll']['mean']:+.6f}      {100 * agree:.2f}% / {100 * g['top1_agree']['mean']:.2f}%", flush=True)
