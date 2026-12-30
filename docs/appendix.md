# Appendix to "How much of its history does a looped model need?"

Protocols, full tables, what did not work and what we did not try. The article is [recurloop.md](recurloop.md); the file behind every number is listed in [`results/README.md`](../results/README.md).

## Protocol and checks

- **Models.** Recurloop-113M and Recurloop-1.3B; Ouro-1.4B and Qwen3-1.7B-Base for comparison. All public checkpoints, no fine-tuning.
- **Metric.** Per-position KL divergence from the full model to the modified decoder on the same tokens, plus the change in next-token loss. We report medians and the share of positions with KL above 0.1 next to means, because the top 1% of positions carry about 40% of the mean.
- **Uncertainty.** Differences are paired. CPU tables: bootstrap over documents, 95%. GPU tables: Student's t intervals over windows, 95%, without correction for the number of variants tried.
- **Two independent decoders.** A CPU decoder and a GPU decoder were written separately. On the same 16 WikiText-2 windows of Recurloop-113M, both in FP32, they agree within 6e-6 in mean KL for five cache layouts.
- **Precision.** CPU results are FP32. GPU quality results are BF16 with FP32 logits. In BF16 the GPU decoder's token-by-token path with the full cache and its parallel forward differ by KL 0.002 on two short passages, with the same top prediction everywhere. That is the scale of the numeric noise. [Recency Is the Wrong Axis](https://arxiv.org/abs/2610.34436) warns that BF16 execution order can move results as much as a cache policy does.
- **Text.** Teacher-forced: the model always receives the true previous token. On GPU the last 128 predictions of each window are scored.
- **The copy task.** A 128-token span from early in the window is repeated at its end. The first 16 tokens of the repeat are the cue and the next 112 are scored. As a control, the source span was replaced by other text in 16 of the windows: accuracy of the full model on those windows falls from 95% to 57%.

## Cache sizes and CPU step time

| Model, cache layout | K/V sets growing with context | GiB at 8,192 tokens (BF16) | vs. Qwen3 |
|---|---:|---:|---:|
| Qwen3-1.7B-Base | 28 | 0.88 | 1 |
| Ouro-1.4B, one set per loop | 96 | 6.00 | 6.9 |
| Recurloop-1.3B, full | 160 | 10.00 | 11.4 |
| Recurloop-1.3B, last loop only | 48 | 3.00 | 3.4 |
| Recurloop-1.3B, first and last loop | 64 | 4.00 | 4.6 |

Computed from the public configurations. Loops are not the only thing that sizes a cache: the looped Inkling 2 Mini needs 0.41 GiB at the same length, because only 4 of its 24 layers attend globally.

| Model | Block calls per token | CPU step, ms | Tokens/s |
|---|---:|---:|---:|
| Qwen3-1.7B-Base | 28 | 161 | 6.2 |
| Ouro-1.4B, 4 loops | 96 | 531 | 1.9 |
| Recurloop-1.3B, 8 loops | 80, each on two rows | 518 | 1.9 |

4 cores, FP32, PyTorch, 256-token prompt, greedy decoding with the full cache. A Recurloop step makes 8 + 8 × 8 + 8 = 80 block calls: each prelude and coda block once, each core block eight times. The two passes of a token run as one batch of two rows.

## One pass or two

The Recurloop paper defines two decoding modes. *Full prefix (2)* runs two passes for every token and keeps a cache per pass; it is the mode of the paper's main results and of this article. *Cached (2)* runs two passes over the prompt and one pass per generated token, with one pass's cache.

| Recurloop-1.3B, 8 loops, from the paper | GSM8K | Four-task average | Tokens/s on an H100 |
|---|---:|---:|---:|
| Cached (2) | 67.48% | 48.60% | 157.6 |
| Full prefix (2) | 73.24% | 52.67% | 148.1 |

Table F.1 and Table 5 of the paper. Its depth sweep, Table F.3, gives 67.48% and 72.78% on GSM8K for the two modes at eight loops, and 70.13% for the two-pass mode at four loops.

Our comparison on a short test: a parallel two-pass prompt of 384 tokens, then 256 tokens of real text decoded one at a time, six C4 documents, 1,530 predictions, FP32 on a CPU, reference log-probabilities kept in FP32.

| Recurloop-1.3B | K/V sets per token | GiB at 8,192 tokens | Mean KL from the full model | Same top prediction |
|---|---:|---:|---:|---:|
| One pass per generated token, one set per loop | 80 | 5 | 0.0117 | 95.2% |
| Two passes, last loop only | 48 | 3 | 0.0029 | 98.5% |
| One pass, last loop only | 24 | 1.5 | 0.0127 | 94.6% |

- **The floor of the measurement.** On the first two documents, the full cache decoded token by token gives the same top prediction as the parallel forward on every position, and a mean KL below 1e-6 in absolute value.
- **What the table shows.** The distance is measured from the two-pass model, so this is how much each variant changes that model's predictions, not which mode is better at a task. For tasks, the paper's own numbers are above.
- **The sizes at 8,192 tokens** follow from the sets per token; the quality was measured on this short test only.

## One version per token: all checks

| Check | Result |
|---|---|
| Recurloop-113M, WikiText-2, 1,024 tokens | KL 0.0026; loss −0.0029 nats; same top prediction on 97.1% of positions |
| Recurloop-1.3B, text at 8,192 tokens, 32 windows | KL 0.0046; loss −0.0031 nats [−0.0062, +0.0000]; same top prediction on 97.1% |
| Recurloop-1.3B, copy at 4,096 tokens, 32 windows | 97.94% against 98.24%: −0.31 points [−0.55, −0.07] |
| Recurloop-1.3B, copy at 8,192 tokens, 32 windows | 94.56% against 95.12%: −0.56 points [−1.47, +0.36]; 3,389 correct predictions against 3,409 |
| Recurloop-1.3B, GSM8K, 48 questions, 4-shot | 36 correct against 34; the same extracted number in 45 answers |
| Peak GPU memory, 8,064 + 128 tokens, A100 | batch 1: 13.5 → 6.5 GiB; batch 4: 46.7 → 18.7 GiB |

**The failure at 8K by passage.** Worse on 9 passages (27 predictions lost), better on 4 (7 gained), equal on 19. The worst passage loses 15, from 97 to 82 of 112.

**Four passages re-run at batch 1,** two of them chosen because they had failed:

| Layout | Correct of 448 |
|---|---:|
| Full cache | 416 |
| Last loop only | 396 |
| First and last loop | 413 |
| Last loop, middle read on loops 0, 1, 3, 5 | 396 |
| Last loop, middle read on loops 1, 3, 5 | 385 |

Compressing only the prompt, or only the decoded part, loses less than compressing both. These variants do not isolate a single cause.

## The far-read merge

Split the history of each core layer into edges and a middle. The edges are the first 64 positions and the last 128 with the current token. The middle is everything between.

- On every loop, read the edges: attention output `u_L` and the log of their normalising sum `z_L`.
- On a few chosen loops, also read the middle in full and keep, per head, its attention output `u_F` and the log of its normalising sum `z_F`.
- On every loop, combine: `y = u_L + sigmoid(z_F − z_L) · (u_F − u_L)`.

On a loop that reads the middle this is exact attention, computed in two parts. On the other loops `u_F` and `z_F` come from the latest such loop of the same token. If loop 0 does not read the middle, as in the schedules `1, 3, 5` and `1, 4`, it has nothing saved yet and attends to the edges only. The state is kept per core layer, pass and head, and is reset at every token.

Merging attention parts through the log of the normalising sum is standard in attention engines ([FlashInfer](https://arxiv.org/abs/2501.01005)). Reusing attention across loops is published for looped models: [FlashLoop](https://arxiv.org/abs/2609.29812) selects the top key columns, carries their probability mass and corrects the previous output; [WISE](https://arxiv.org/abs/2609.27373) finds a working set in the early loops. What differs here is that the ranges are fixed in advance and the saved middle is reweighed against fresh edges on every loop.

## Reading the middle less often: full table

Recurloop-1.3B at 8,192 tokens, 32 windows. The first pair of columns compares with the full model, the second with the last-loop cache alone.

| Loops that read the middle (from 0) | Text loss vs. full, nats | Copy vs. full, points | Text loss vs. last-loop cache | Copy vs. last-loop cache |
|---|---:|---:|---:|---:|
| all 8 (last-loop cache alone) | −0.0031 [−0.0062, +0.0000] | −0.56 [−1.47, +0.36] | 0 | 0 |
| 0, 1, 3, 5 | −0.0019 [−0.0054, +0.0015] | −0.73 [−1.68, +0.23] | +0.0012 [−0.0018, +0.0041] | −0.17 [−0.41, +0.07] |
| 0, 3, 5 | −0.0031 [−0.0072, +0.0010] | −0.64 [−1.33, +0.04] | −0.0001 [−0.0043, +0.0042] | −0.08 [−0.45, +0.29] |
| 1, 3, 5 | +0.0013 [−0.0027, +0.0053] | −0.78 [−1.96, +0.40] | +0.0044 [+0.0002, +0.0086] | −0.22 [−0.66, +0.22] |
| 1, 4 | +0.0044 [−0.0030, +0.0119] | −2.46 [−3.90, −1.01] | +0.0075 [−0.0005, +0.0155] | −1.90 [−3.11, −0.69] |

- **At 4,096 tokens** the schedule `1, 4` lost 0.03 points [−0.28, +0.22] against the full model, and was 0.28 points [−0.03, +0.59] above the last-loop cache.
- **At 8,192 tokens** it loses 88 correct predictions of 3,409 against the full model: 19 on its worst passage and 69 on the other 31. Against the last-loop cache it loses 68: 17 on its worst passage and 51 on the others, and it is worse on 21 passages of 32.
- **The two three-read schedules compared directly** on the same 32 windows, `1, 3, 5` minus `0, 3, 5`: text loss +0.0045 nats [+0.0001, +0.0089], copy −0.14 points [−0.80, +0.52]. Several schedules were tried and the intervals are not corrected for that.
- **On Recurloop-113M** the extra KL of two reads over the last-loop cache grows along the text, from 0.0005 on the first 255 decoded tokens to 0.0023 on tokens 1,792–2,047.
- **The graph decoder was timed with `1, 3, 5`.** The schedule `0, 3, 5` looks at least as good in quality and has not been timed there.

## Who filled the cache: details

Recurloop-113M, 16 C4 documents of 2,048 tokens, FP32, teacher-forced. All rows of the table in the article score positions 1,793 to 2,047. Other pairs of runs, on other stretches of the text, give 1.39 for 768 self-built tokens and 1.61 for 1,280.

**Prefix layout × continuation layout,** mean KL on the last 255 positions, ± half of the 95% interval over documents:

| History written by ↓ / continued by → | full model | last loop | first + last |
|---|---:|---:|---:|
| full model | 0 | 0.0037 ± 0.0015 | 0.0032 ± 0.0014 |
| last-loop cache | 0.0041 ± 0.0017 | 0.0057 ± 0.0028 | 0.0049 ± 0.0023 |
| first + last cache | 0.0025 ± 0.0013 | 0.0058 ± 0.0030 | 0.0049 ± 0.0026 |

- **How it was run.** In this emulation every loop stores its own entries, so any layout can continue any history. The layout in the column also writes the entries of the scored tokens. The writer of the history also sets the first-pass state that feeds the second pass of the next token. The four cells that can be run with physically compact caches agree with them to six digits of the mean.
- **The two single switches are of similar size:** 0.0041 for a compact history read by the full model, 0.0037 for a full-model history read compactly; the difference is +0.0004 ± 0.0007. They do not add: both together give 0.0057.
- **The two compact histories cannot be told apart by a compact reader** on this sample: +0.0001 ± 0.0004 and 0.0000 ± 0.0006.
- **The full-model column is a diagnostic.** A running compact decoder does not keep the entries that reader needs.

## What each lever buys

Recurloop-1.3B, BF16, 8,064 prompt tokens and 128 generated unless a row says otherwise. Each row is compared within its own run.

| Lever | Cache at 8K | Time | Quality |
|---|---:|---|---|
| Full cache, 8 loops | 10 GiB | baseline | — |
| 4 loops instead of 8 | 6 GiB | request −40% in the PyTorch decoder: 27.4 → 16.3 s on L4, 27.2 → 16.1 s on A100 | GSM8K 72.8 → 70.1% in the authors' Table F.3; 33 against 34 on our 48 questions |
| Last-loop cache | 3 GiB | none: 27.4 → 27.3 s on L4, 27.2 → 27.3 s on A100 | text −0.0031 nats; copy −0.31 points at 4K and −0.56 at 8K |
| Last-loop cache with a first-loop slot | 4 GiB | not timed | four passages: 413 of 448 against 396 |
| Graph decoder instead of the PyTorch one, last-loop cache | 3 GiB | request −15% on L4, −58% on A100, −32% on A100 at batch 4 | not bit-identical: KL 0.003–0.004 between the two decoders |
| Middle read on loops 1, 3, 5 inside the graph decoder | 3 GiB | request −11%, −3.5%, −7%; the 127 decoding steps −22%, −6%, −17% | at 8K against the last-loop cache: text +0.0044 nats, copy −0.22 points |
| 6 loops on the prompt, 8 when decoding, last-loop cache | 3 GiB | time to first token −20% at 8K; the whole request −1% in the PyTorch decoder | measured at 4K only, 16 windows: loss +0.0015 [−0.0032, +0.0062] against the full model, where the last-loop cache alone gives +0.0034; GSM8K 35 of 48 |
| Self-speculative decoding, 2-loop draft; 256-token prompts, 64 generated | — | decoding 1.14 times faster | not token-exact in BF16 |

**Whole request, seconds,** last-loop cache. The first token comes from the prompt pass; 127 decoding steps follow.

| GPU, batch | Second PyTorch decoder | Graph decoder | Graph decoder, middle read on 1, 3, 5 | Of which prompt |
|---|---:|---:|---:|---:|
| L4, 1 | 26.8 | 22.8 | 20.3 | 11.2 |
| A100, 1 | 22.7 | 9.6 | 9.2 | 3.2 |
| A100, 4 | 31.8 | 21.6 | 20.2 | 12.7 |

**One decoding step at a fixed length of 8,192 tokens inside the graph decoder, A100, milliseconds.** Random keys and values, one step repeated, no prompt pass; middle read on loops 0, 1, 3, 5.

| Batch | Full cache | Last-loop cache | With four middle reads | Cache memory, last loop |
|---:|---:|---:|---:|---:|
| 1 | 50.4 | 50.4 | 48.9 (−3%) | 3 GiB |
| 4 | 71.5 | 71.5 | 62.0 (−13%) | 12 GiB |
| 8 | not run: 80 GiB of cache | 108.5 | 79.1 (−27%) | 24 GiB |
| 12 | not run: 120 GiB of cache | 136.4 | 96.4 (−29%) | 36 GiB |

**GPU kernel time of one PyTorch decoding step at 8,192 tokens, A100, milliseconds:**

| Batch, layout | Linear layers | Attention | Merge | Norms, element-wise | Copies | Total |
|---|---:|---:|---:|---:|---:|---:|
| 1, last-loop cache | 27.1 | 7.1 | — | 11.1 | 10.9 | 56.3 |
| 1, middle read on 1, 3, 5 | 27.1 | 3.5 | 1.2 | 11.0 | 10.9 | 53.8 |
| 4, last-loop cache | 27.8 | 26.8 | — | 11.4 | 11.2 | 77.1 |
| 4, middle read on 1, 3, 5 | 27.8 | 13.1 | 1.6 | 11.3 | 11.2 | 65.0 |

Notes on these timings:

- **Three decoders.** The quality suites and the 27-second requests of the article ran in our first PyTorch decoder. The "second PyTorch decoder" column is the plain path of the script that also holds the graph decoder. On an A100 the two took 27.3 and 22.7 seconds for this request, in different runs. The first runs one decoding step more and synchronises with the GPU on every step, so its absolute times are not comparable with the other two; its comparisons inside one run stand.
- **The graph decoder against the PyTorch one is a comparison of implementations.** The graph decoder also has a different attention kernel, buffers allocated in advance and no copying of logits to the CPU, and its graph is captured before the timer starts. Its timings are medians of two runs; the PyTorch column is one run.
- **The host matters.** The same PyTorch decoder took 26.8 s on one L4 machine and 33.4 s on another. Against the second, the gain of the graph decoder would read 31%.
- **Reduced reading in PyTorch is slower:** by 2–4% in the first decoder and by 4–26% in the second. Both use the same attention kernels; the second runs the rest of the step faster, so the extra kernel launches weigh more.
- **Parity of the graph decoder.** With the same attention kernel, running with and without the graph gives the same 128 tokens of 128; this was checked on the first row of the batch. Against the PyTorch decoder, free-running greedy outputs first differ at step 4 in four configurations of six and at steps 42 and 75 in the other two; teacher-forced top predictions agree on 31–33 steps of 33.

## What did not work

- **Two middle reads.** The idea was that one early and one late read are enough. The schedule `1, 4` holds at 4K and loses 2.46 points of copy accuracy at 8K.
- **A window of recent full entries.** The idea, from the literature on these caches, was that recent tokens need per-loop detail. Keeping all loops' entries for the last 8 tokens lowers KL from 0.0026 to 0.0018 on Recurloop-113M at 1,024 tokens and changes nothing on Recurloop-1.3B at 2,048 (0.0063 against 0.0064). [Recency Is the Wrong Axis](https://arxiv.org/abs/2610.34436) also finds that the use of such a window depends on the model and the metric.
- **Reduced reading without a graph decoder.** Slower than reading everything.
- **Self-speculative decoding.** Drafting with early loops and verifying a block in one batch is a natural fit for looped models. On Recurloop the second pass reads the first-pass state of the previous token; inside a block those states do not exist yet, so verification runs the two passes one after the other and costs two steps. We measured 1.14x with a 2-loop draft and 1.02–1.03x with a 4-loop draft. The output matched plain greedy decoding in 2 sequences of 8 on L4 and in none on A100: batched verification rounds differently in BF16. With the same plain scheme Ouro-1.4B gains 1.55x on GSM8K and 1.06x at 2,048 tokens of context.
- **Free generation as a test of the small model.** Recurloop-113M degenerates into repetition, and text statistics could not separate even a deliberately worse four-loop decoder. The self-built history result therefore rests on teacher-forced real text.

## What we did not try

Directions that follow from the numbers above. None was run by us on Recurloop; where a number is ours, it says so.

- **The self-built history test on the large model.** Recurloop-1.3B at 8K, the same passages, only the length of the full-model prefix changing. This is the first thing we would run.
- **The first-loop slot on all 32 copy passages,** and the schedule `0, 3, 5` in the graph decoder.
- **Fuse the small kernels.** In the kernel profile above, norms, element-wise kernels and copies take 22 ms of 56 at batch 1. [ExactLoop](https://arxiv.org/abs/2611.05150) counts 5,689 small kernels per token on Ouro and gains 1.11–1.59x by fusing them with identical outputs.
- **Merge the three query, key and value products into one.** Recurloop keeps three separate matrices. Timed on stand-alone matrices, one merged product saves 1.15 ms of a 50 ms graph step on A100 and 1.39 ms of 91 ms on L4 (our measurement; not built into the decoder).
- **A shorter pass over the prompt.** Our "6 loops on the prompt" is the crudest version. [LoopExit](https://arxiv.org/abs/2612.17080) exits the prompt pass midway and keeps all loops when decoding. [SinkLoop](https://arxiv.org/abs/2612.26528) removes 63–68% of the prefix cache and prompt compute on two other looped models. [RAMP](https://arxiv.org/abs/2610.13041) runs the early loops in low precision.
- **Speculation built for loops.** [2DSD](https://arxiv.org/abs/2612.35772) reports up to 9x on other looped models; [PackLoop](https://arxiv.org/abs/2611.30205) addresses the loss of that gain when requests share a GPU. On Recurloop the first thing to try is the authors' one-pass mode, where verification should cost one step.
- **A cache designed in training.** Grouped key/value heads and local attention shrink the cache more than any layout here. [TALA](https://arxiv.org/abs/2611.39694) shares one token-derived latent across layers and loops; [Post-Training Loops](https://arxiv.org/abs/2612.36244) keeps 91% of the gain of a second pass with one shared attention cache. [LoopKV](https://arxiv.org/abs/2611.04137) chooses precision and reuse per loop and layer.
- **Re-encoding the history at turn boundaries.** On the 113M model, a history rewritten by the full model removes a third of the error on a fixed text. We have not measured what that costs in a dialogue.

Directions for the weights, as opposed to the cache, are in the [engine note](https://github.com/aim-do/ffn-skip-engine).

## A by-product: small batches in llama.cpp

Counting how often a key/value cache is read on a CPU turned up a slow path in llama.cpp on x86. For batches of 2 to 63 tokens, the batches of speculative decoding and of short chat turns, flash attention re-read the cache for every token row. [Pull request #35550](https://github.com/ggml-org/llama.cpp/pull/35550) makes the threads split the cache cells instead, as one-token decoding already does.

- **Llama-3.1-8B, Q4_K_M, EPYC 9655P, 16 threads:** 1.3–1.5x for 2 to 63 tokens at a 2,048-token cache, 2.2–2.8x at 8,192, 3.4–12.8x at 32,768, the last from two pairs of runs.
- **Speculative decoding in `llama-server`** with a 1B draft model, 4 threads: 1.62x at 8,192 and 1.25x at 2,048.
- **Batches of one token and of 64 or more are unchanged.**
- **One outside report so far,** in the thread of the request: on Gemma 4 E2B with batches of 16 tokens, attention went from 164 to 76 ms per batch.

On 30 December 2026 the request was open and waiting for review. It concerns ordinary models and does not depend on Recurloop. Its numbers are in the request, not in this repository.

## Limits

- The self-built history and prefix × continuation results are for the 113M model and 2,048 tokens.
- GSM8K uses 48 questions; no difference there is significant.
- The first-loop slot was tried on four copy passages, two of them chosen for their failures.
- GPU timings come from two GPU types, in BF16, mostly from single runs.
- The graph decoder was checked against the PyTorch one on 33 teacher-forced steps and 128 generated tokens of the first row per configuration, not on the quality suites.
- The GPU scripts are published as they were run; their known problems are listed in [`gpu/README.md`](../gpu/README.md).

## References

**The model and its relatives.** [Recurloop](https://arxiv.org/abs/2612.03907) · [Ouro](https://arxiv.org/abs/2510.25741) · [Looped Transformers: From Parameter Efficiency to Inference-Time Scaling](https://arxiv.org/abs/2612.21644), a survey

**Caches of looped models.** [Recency Is the Wrong Axis](https://arxiv.org/abs/2610.34436) · [Good Readers Can Be Poor Writers](https://arxiv.org/abs/2612.41143) · [LoopKV](https://arxiv.org/abs/2611.04137) · [TALA](https://arxiv.org/abs/2611.39694) · [Post-Training Loops](https://arxiv.org/abs/2612.36244)

**Reusing attention across loops.** [FlashLoop](https://arxiv.org/abs/2609.29812) · [WISE](https://arxiv.org/abs/2609.27373) · [FlashInfer](https://arxiv.org/abs/2501.01005), for the merge

**The prompt pass, serving and speculation.** [SinkLoop](https://arxiv.org/abs/2612.26528) · [LoopExit](https://arxiv.org/abs/2612.17080) · [RAMP](https://arxiv.org/abs/2610.13041) · [ExactLoop](https://arxiv.org/abs/2611.05150) · [2DSD](https://arxiv.org/abs/2612.35772) · [PackLoop](https://arxiv.org/abs/2611.30205)

This is not a survey. These are the works our claims lean on, and most of them we know from their abstracts and the sections we needed.
