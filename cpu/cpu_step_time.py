"""Time of one decoding step on the CPU for an ordinary and two looped models of about the same size.

usage: cpu_step_time.py qwen|ouro|recurloop WEIGHTS_DIR TEXT_FILE [N_PROMPT] [N_STEPS]
Greedy decoding with the full KV cache, batch 1, FP32, PyTorch. The prompt is the beginning of TEXT_FILE cut to N_PROMPT
tokens of the model's own tokenizer. Prints the median and the spread of the step time and the peak memory of the process.
  qwen       AutoModelForCausalLM, 28 layers, one pass                          (transformers 4.57)
  ouro       24 layers x 4 loops, the cache of every loop is kept               (transformers 4.54 with a small cache shim)
  recurloop  the reference arm of longgen.py: 80 block calls x 2 passes, exact  (the paper's standard two-pass mode)
"""
import resource
import statistics
import sys
import time

import torch

kind, weights, text_file = sys.argv[1:4]
n_prompt = int(sys.argv[4]) if len(sys.argv) > 4 else 256
n_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 24
text = open(text_file, encoding="utf-8").read()
torch.manual_seed(0)
times = []

if kind in ("qwen", "ouro"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(weights)
    ids = tok(text)["input_ids"][:n_prompt]
    assert len(ids) == n_prompt, len(ids)
    if kind == "ouro":
        model = AutoModelForCausalLM.from_pretrained(weights, trust_remote_code=True, torch_dtype=torch.float32).eval()
        _mod = sys.modules[type(model).__module__]

        class _Cache(_mod.UniversalTransformerCache):      # compatibility shim for transformers 4.54
            key_cache = None
            value_cache = None

            def get_mask_sizes(self, cache_position, layer_idx=0):
                return cache_position.shape[0] + self.get_seq_length(0), 0
        _mod.UniversalTransformerCache = _Cache

        def step(x, cache):
            out, hs, _gates = model.model(input_ids=x, past_key_values=cache, use_cache=True)
            return out.past_key_values, model.lm_head(hs[-1][:, -1])
    else:
        model = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.float32).eval()

        def step(x, cache):
            out = model(input_ids=x, past_key_values=cache, use_cache=True)
            return out.past_key_values, out.logits[:, -1]
    n_params = sum(p.numel() for p in model.parameters())
    with torch.inference_mode():
        t0 = time.time()
        cache, logits = step(torch.tensor([ids]), None)
        t_prefill = time.time() - t0
        for _ in range(n_steps):
            nxt = logits.argmax(-1, keepdim=True)
            t0 = time.time()
            cache, logits = step(nxt, cache)
            times.append(time.time() - t0)
else:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import longgen
    from common import load
    model, tok = load(weights)
    ids = tok.encode(text).ids[:n_prompt - 1]
    ids = torch.tensor([[0] + ids + [0] * (n_steps + 1)])           # token 0 opens the document, as in the earlier runs; the tail is overwritten
    n_params = sum(p.numel() for p in model.parameters())
    dec = longgen.LongDecoder(model, 1, ids.size(1), "reference")
    trunk_marks, pre_end, orig_trunk, orig_prefill = [], [], model.trunk, dec.prefill

    def prefill(x):
        r = orig_prefill(x)
        pre_end.append(time.time())
        return r

    def trunk(*a, **k):
        r = orig_trunk(*a, **k)
        trunk_marks.append(time.time())
        return r
    dec.prefill, model.trunk = prefill, trunk                       # after the prefill one call of the trunk is one decoding step (both passes in one batch)
    gen = torch.Generator().manual_seed(0)
    first = longgen.forward_parallel(model, ids[:, :n_prompt])[:, n_prompt - 1]
    t0 = time.time()
    dec.decode(ids, n_prompt, temperature=1e-4, generator=gen, first_logits=first)
    t_prefill = pre_end[0] - t0
    steps = [pre_end[0]] + [m for m in trunk_marks if m > pre_end[0]]
    times = [b - a for a, b in zip(steps, steps[1:])]

times = times[2:]                                                   # the first steps warm the caches up
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
print(f"{kind}: {n_params / 1e9:.2f} billion parameters, prompt {n_prompt} tokens, {len(times)} timed steps, {torch.get_num_threads()} threads, FP32")
print(f"   step: median {1000 * statistics.median(times):.0f} ms, min {1000 * min(times):.0f}, max {1000 * max(times):.0f}  ->  {1 / statistics.median(times):.2f} tokens per second")
print(f"   prompt of {n_prompt} tokens: {t_prefill:.1f} s;  peak memory of the process {peak:.1f} GiB")
