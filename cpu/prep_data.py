"""Tokenise C4 validation documents and keep the long ones as fixed-length sequences: [BOS] + first L-1 tokens."""
import gzip
import json
import os
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import torch  # noqa: E402
from common import SCRATCH, WEIGHTS  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

src = sys.argv[1]
L = int(sys.argv[2])
max_seq = int(sys.argv[3])
out = sys.argv[4]

tok = Tokenizer.from_file(str(WEIGHTS / "tokenizer.json"))
rows, n_docs, n_long = [], 0, 0
with gzip.open(src, "rt", encoding="utf-8") as f:
    for line in f:
        text = json.loads(line)["text"]
        n_docs += 1
        if len(text) < 3 * L:  # cheap pre-filter: a token is rarely shorter than 3 characters on average
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= L - 1:
            n_long += 1
            rows.append([0] + ids[: L - 1])
            if len(rows) >= max_seq:
                break
t = torch.tensor(rows, dtype=torch.int32)
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
torch.save(t, out)
print(f"docs scanned {n_docs}, long docs kept {n_long}, tensor {tuple(t.shape)}, "
      f"special ids present: bos {(t == 0).sum().item()}, eos {(t == 1).sum().item()}, pad {(t == 2).sum().item()}")
print("sample:", repr(tok.decode(rows[0][1:60])))
