"""Self-test: the token-by-token decoder with the full cache must reproduce the parallel forward of the model."""
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import torch
from common import load, forward_parallel, token_ce, DATA
from policy_decoder import PolicyDecoder
model, tok = load()
data = torch.load(DATA).long()
B, L = 3, 160
ids = data[:B, :L]
ref = forward_parallel(model, ids, passes=2, depth=8)
dec = PolicyDecoder(model, B, L, passes=2, depth=8, core="per_iter", cross="own")
t = time.time(); out = dec.run(ids, keep_logits=True); dt = time.time() - t
d = (out["logits"] - ref).abs()
print(f"reference layout, sequential vs parallel: max |dlogit| {d.max().item():.3e}, mean {d.mean().item():.3e}; "
      f"CE seq {out['ce'].mean().item():.5f} vs par {token_ce(ref, ids).mean().item():.5f}; "
      f"argmax agree {(out['logits'].argmax(-1) == ref.argmax(-1)).float().mean().item():.4f}; {dt/L*1e3:.0f} ms/step; planes/token {dec.n_physical_slots()}")
# shared code path must reduce to the reference when both passes are fed identical rows: check slot accounting only
for core, cross in (("last", "own"), ("first", "own"), ("mod2", "own"), ("half", "own"), ("mod4", "own"), ("per_iter", "last"), ("last", "last")):
    dd = PolicyDecoder(model, B, L, passes=2, depth=8, core=core, cross=cross)
    print(f"{core:9s} cross={cross:5s}: planes/token {dd.n_physical_slots()}")
# three passes, reference layout: sequential must also match parallel
ref3 = forward_parallel(model, ids[:, :64], passes=3, depth=8)
d3 = PolicyDecoder(model, B, 64, passes=3, depth=8).run(ids[:, :64], keep_logits=True)["logits"]
print(f"3 passes: max |dlogit| {(d3 - ref3).abs().max().item():.3e}")
ok = bool(torch.isfinite(out["logits"]).all()) and d.max().item() < 1e-3 and (d3 - ref3).abs().max().item() < 1e-3
print("self-test passed" if ok else "SELF-TEST FAILED: the decoder differs from the parallel forward by more than 1e-3 in a logit")
sys.exit(0 if ok else 1)
