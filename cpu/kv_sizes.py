"""KV-cache size per token from the public configurations of an ordinary and three looped models.

usage: kv_sizes.py QWEN_CONFIG OURO_CONFIG RECURLOOP_CONFIG INKLING_CONFIG
Counts the stored key and value numbers per token for every attention call that keeps its own cache, in BF16 (2 bytes),
and the total at 8192 and 32768 tokens. Layers with a sliding window keep only the window, so they add a constant.
"""
import json
import sys

GiB = 2 ** 30
q, o, r, i = [json.load(open(p)) for p in sys.argv[1:5]]
rows = []          # (name, slots that grow with the context, numbers per slot and token, constant bytes)


def add(name, slots, per_slot, const=0.0):
    rows.append((name, slots, per_slot, const))


kv = lambda c: 2 * c["num_key_value_heads"] * c["head_dim"]
add("Qwen3-1.7B-Base, ordinary, 28 layers", q["num_hidden_layers"], kv(q))
add("Ouro-1.4B, 24 layers x 4 loops, a cache per loop", o["num_hidden_layers"] * o["total_ut_steps"], kv(o))
add("Ouro-1.4B, one cache for all loops", o["num_hidden_layers"], kv(o))
add("Ouro-1.4B, own cache for the first loop and one for the rest", 2 * o["num_hidden_layers"], kv(o))
ell, T, P, d = r["stage_depth"], r["core_iterations"], r["passes"], r["hidden_size"]
add("Recurloop-1.3B, full cache", (ell + ell * T + ell) * P, 2 * d)
add("Recurloop-1.3B, cache of the last loop", (ell + ell + ell) * P, 2 * d)
add("Recurloop-1.3B, first loop and last loop", (ell + 2 * ell + ell) * P, 2 * d)
t = i["text_config"]
loop = t["loop_config"]
core = range(loop["core_start"], loop["core_end"])
local = set(t["local_layer_ids"])
n, passes, W = t["num_hidden_layers"], loop["num_passes"], t["sliding_window_size"]
visits = [l for l in range(n)] + [l for _ in range(passes - 1) for l in core]            # a cache slot per layer visit, as llama.cpp allocates them
shared = list(range(n))
for label, slots in ((f"Inkling-2-Mini, {n} layers, middle {len(core)} x {passes} passes, a cache per pass", visits), ("Inkling-2-Mini, one cache for all passes", shared)):
    g = sum(1 for l in slots if l not in local)
    loc = sum(1 for l in slots if l in local)
    add(label + f" ({g} global and {loc} local slots)", g, kv(t), const=loc * kv(t) * W * 2)

print("model and cache layout                                                                 slots   numbers per token   MiB per token   GiB at 8192   GiB at 32768   GiB at 1048576")
base = None
for name, slots, per_slot, const in rows:
    per_tok = slots * per_slot
    g8, g32, g1m = [(per_tok * 2 * n + const) / GiB for n in (8192, 32768, 1048576)]
    base = base or g8
    print(f"{name:88s} {slots:4d}   {per_tok:10d}          {per_tok * 2 / 2 ** 20:6.3f}         {g8:6.2f}        {g32:6.2f}        {g1m:7.1f}       x{g8 / base:.1f} of the ordinary model at 8192")
