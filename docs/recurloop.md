# How much of its history does a looped model need?

*Cutting Recurloop's key–value cache from 10 GiB to 3 GiB without dropping a token.*

*Alexander Kamovich. December 2026.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25794096.svg)](https://doi.org/10.5281/zenodo.25794096)

[Recurloop-1.3B](https://arxiv.org/abs/2612.03907) looks like a small model: 1.3 billion weights, with a core of eight layers that runs eight times per token. Give it 8,192 tokens of context and its key–value cache is 10 GiB, eleven times the cache of Qwen3-1.7B at the same length.

We cut that cache to 3 GiB without dropping a token, a loop or a pass. Then we timed an 8,064-token prompt and 128 decoding steps on an A100: 27.3 seconds, against 27.2 before.

This note is about where the seven gigabytes went, what they cost in accuracy, why the clock did not move, and a test that made us trust our first numbers less.

**In short**

- **On Recurloop-1.3B** we kept both passes and all eight loops and stored only the last loop's keys and values. The cache at 8,192 tokens went from 10 GiB to 3 GiB per sequence. Text loss did not move. On a copying test, one passage accounted for 15 of the 20 net misses.
- **On Recurloop-113M,** at 2,048 tokens, we changed who filled the cache. When the compact decoder wrote 1,536 more tokens of the same text itself, median KL on the final 255 predictions rose by 45%.
- **The smaller cache barely changed request time.** Once we had a faster decoder, reading the middle of the prompt on three of the eight loops cut another 3.5–10.9% from a warm request.

## A small model with a large cache

Recurloop wraps a looped core in ordinary layers: 8 prelude layers, an 8-layer core applied 8 times, 8 coda layers. That is 80 block calls for one pass. It also runs two passes per token, and the second pass reads the first pass's state of the *previous* token. Every block call writes its own keys and values, so one token leaves 160 sets in the cache.

| Model, cache layout | K/V sets per token | GiB at 8,192 tokens (BF16) |
|---|---:|---:|
| Qwen3-1.7B-Base | 28 | 0.88 |
| Ouro-1.4B, one set per loop | 96 | 6.0 |
| Recurloop-1.3B, full | 160 | 10.0 |
| Recurloop-1.3B, last loop only | 48 | 3.0 |
| Recurloop-1.3B, first and last loop | 64 | 4.0 |

Two things multiply in the gap to Qwen3: 160 sets against 28, and full-width keys and values where Qwen3 shares 8 key/value heads among 16 query heads.

The authors already offer a cheaper mode. It runs two passes over the prompt and then one pass per generated token, which halves the cache. In their tables it is also weaker: 67.5% on GSM8K against 72.8% for the two-pass mode at 1.3B. We wanted to keep both passes and all eight loops, and change only what the next token can look up.

## One version per token

The full cache holds eight versions of each core layer's keys and values for every past token, one per loop. We keep the version written by the last loop, and all eight loops of later tokens read that one. Prelude and coda keep their own entries, and the two passes keep separate caches. That leaves 48 sets of 160. This layout is known as a [deepest-plane cache](https://arxiv.org/abs/2610.34436); what is new here is the model, with its prelude, coda and two passes.

Every loop still computes its keys and values, and still reads the whole history. What shrinks is what is stored.

The authors' one-pass mode is the other way to a smaller cache. On six short C4 passages, the two-pass decoder with the last-loop cache agreed with the full model's top prediction on 98.5% of positions, with 48 sets per token. The one-pass decoder agreed on 95.2%, with 80. The [appendix](appendix.md#one-pass-or-two) has the comparison.

On Recurloop-1.3B, with the prompt written by the full model:

- **Text.** On 32 WikiText-2 windows of 8,192 tokens the next-token loss changed by −0.0031 nats [−0.0062, +0.0000], and the top prediction stayed the same on 97.1% of positions.
- **GSM8K.** 36 of 48 questions correct against 34 with the full cache. Forty-eight questions can rule out a collapse and nothing finer.
- **Memory.** At batch 4 on an A100 the peak allocated by PyTorch fell from 46.7 to 18.7 GiB.
- **Long-range copy.** This is the test built to hurt. We repeat a 128-token span from early in the window at its end, give the model the first 16 tokens of the repeat and score the next 112, one prediction at a time, always feeding it the correct previous token. With the original span replaced by other text in 16 of the windows, the full model's accuracy on them falls from 95% to 57%, so the task does need the far read. The smaller cache scored 97.94% against 98.24% at 4,096 tokens, a difference of −0.31 points [−0.55, −0.07], and 94.56% against 95.12% at 8,192, −0.56 points [−1.47, +0.36].

## The passage that lost fifteen predictions

The 0.56 points at 8K are not spread evenly. Of the 32 passages, the smaller cache was worse on 9, equal on 19 and better on 4. One passage went from 97 correct predictions of 112 to 82. The other 31 together lost five.

We went back to four passages and ran them one at a time. Two of the four were picked because they had failed, so this is a look at the failure, not a new estimate of accuracy. The full cache scored 416 of 448, the last-loop cache 396. Then we gave the first loop its own slot, which makes the cache 4 GiB instead of 3: 413.

The first loop of a token sees the history before anything has been refined, and it seems to need entries written at the same stage. A survey of looped models reports [the same remedy for Ouro](https://arxiv.org/abs/2612.21644). We have not re-run all 32 passages with the extra slot. We would test it on fresh passages before making it the default.

## Who filled the cache?

In the 8K text and copying tests, the full model processed the prompt. We stored the entries the compact layout would have kept, and the compact decoder took over for the last 128 steps. That is how such layouts are usually tested. In a long generation the compact decoder builds the history itself.

[Li and Li](https://arxiv.org/abs/2612.41143) showed on two other looped models that changing who writes the prefix can reverse which cache policy wins. We asked a simpler question on Recurloop: how much does the length of the self-built history matter?

We ran Recurloop-113M on 16 documents from C4, 2,048 tokens each, always feeding the true text. In the control the full model wrote the first 1,792 tokens. In the other runs it stopped earlier and the last-loop decoder continued from there. All runs then score the same final 255 predictions with the same last-loop decoder, by their KL divergence from the full model.

| Tokens of history built by the compact decoder | Median KL, relative to the control |
|---:|---:|
| 256 | 1.14 [1.09, 1.20] |
| 768 | 1.27 [1.20, 1.45] |
| 1,536 | 1.45 [1.30, 1.78] |

With 1,536 self-built tokens the median KL rose from 0.00091 to 0.00133 nats. It rose in 15 of the 16 documents, and leaving out any one document keeps the ratio between 1.37 and 1.51. Large errors are rarer and less even: the count of positions with KL above 0.1 rose from 8 to 32 of 4,080, and two documents account for 17 of the net increase of 24.

This is a shift, not a collapse. Over the whole run the next-token loss stayed where the full model has it (−0.0017 ± 0.0020 nats). For the other layouts we tried, the first-loop slot and the reduced reading described below, the ratio ranged from 1.42 to 1.47.

![Recurloop-113M on C4. Left: median KL on the same 255 predictions, relative to a control whose history was written by the full model. Right: mean KL for each pair of the layout that wrote the history and the layout that continued it.](../figures/history.png)

The right panel separates the two roles. One layout writes the history up to token 1,792, another decodes the scored tokens. Read down the middle column, where the last-loop decoder continues. With the full model's history, mean KL is 0.0037. With its own history, 0.0057. With a history written by the layout that has the extra first-loop slot, 0.0058: no better.

The first-loop slot does help, in two other places. As the continuing decoder on a full-model history it lowers mean KL from 0.00368 to 0.00317. And a history written with it is easier for the full model to continue: 0.0025 against 0.0041. But a running compact decoder is not the full model, and it does not keep the entries the full model would need. In our control, a history written again by the full model, one parallel pass over the context, brings the mean back to 0.0037. We have not looked for a cheaper way, or measured what this costs in a dialogue.

We have not run this test on the 1.3B model or beyond 2,048 tokens. Whether the ratio keeps growing at 8K is the question we would pay to answer first.

## Reading the middle less often

With one stored version per token, the eight loops of a new token still scan the same history eight times. Can some of those reads be reused?

This has been done for looped models. [FlashLoop](https://arxiv.org/abs/2609.29812) picks the key columns that carry the most attention and updates only those across loops; [WISE](https://arxiv.org/abs/2609.27373) finds a working set in the early loops. We tried a plainer rule with ranges fixed in advance, which is convenient on a GPU.

Every loop reads the edges: the first 64 tokens, where the attention sink lives, and the most recent 128. On a few chosen loops we also read everything in between, and save two things per head: the attention output of that middle span and the log of its softmax normaliser. On the other loops the saved output is reused and weighed against the freshly read edges through the saved normaliser. On a loop that does read the middle, the result is exact attention computed in two parts. If loop 0 has nothing saved yet, it attends only to the edges. The state is reset at every token. The formula is in the [appendix](appendix.md#the-far-read-merge).

On Recurloop-1.3B at 8,192 tokens, compared with the last-loop cache alone:

| Loops that read the middle (from 0) | Text loss, nats | Copy accuracy, points |
|---|---:|---:|
| 0, 1, 3, 5 | +0.0012 [−0.0018, +0.0041] | −0.17 [−0.41, +0.07] |
| 0, 3, 5 | −0.0001 [−0.0043, +0.0042] | −0.08 [−0.45, +0.29] |
| 1, 3, 5 | +0.0044 [+0.0002, +0.0086] | −0.22 [−0.66, +0.22] |
| 1, 4 | +0.0075 [−0.0005, +0.0155] | −1.90 [−3.11, −0.69] |

Two reads looked safe at first: at 4,096 tokens the schedule `1, 4` was no worse than the last-loop cache on copying (+0.28 points [−0.03, +0.59]). At 8,192 it lost 1.90 points to it, and not through one bad passage: 17 predictions on its worst passage and 51 across the other 31. Three or four reads hold.

Of the two three-read schedules, the one that skips loop 0 has the higher text loss on the same 32 windows, by 0.0045 nats [+0.0001, +0.0089]. On copying the two are not separated: −0.14 points [−0.80, +0.52]. We tried several schedules and did not correct the intervals for that.

In plain PyTorch this reduced reading made decoding *slower*, by 2–26% depending on the decoder. The attention it saves is small next to the kernel launches it adds.

## Why the clock barely moved

The smaller cache changes which entries a loop reads, not how many. On our A100 that left the request almost unchanged: 27.2 seconds became 27.3. Reading less can only shorten attention, and at batch 1 attention is 7 of the 56 ms that a decoding step spends in GPU kernels. Linear layers take 27, norms and element-wise kernels 11, copies 11.

What moved the clock was the decoder itself. We rebuilt the decoding step as a CUDA graph with buffers allocated in advance and a custom attention kernel, starting from a second PyTorch decoder that was already faster than the first. On an A100 at batch 1 the same request went from 22.7 to 9.6 seconds. Turning on the middle reads on loops 1, 3 and 5 then brought it to 9.2.

![Time for an 8,064-token prompt and 128 generated tokens with the last-loop cache, split into the prompt pass and the 127 decoding steps that follow.](../figures/request_time.png)

The step from the PyTorch decoder to the graph decoder compares two implementations, not compilation alone, and the PyTorch bars are single runs. The last two bars of each group are the same warmed-up decoder with one switch flipped, timed twice each: there the reduced reading takes 10.9% off the request on the L4, 3.5% on the A100 and 6.8% on the A100 at batch 4.

Once the decoder is fast, the prompt pass is a third to three fifths of the request, and none of the above shortens it.

The gain from reading less grows with the batch, because attention is the part of a step that grows with it. At batch 4 attention is 27 of 77 ms, and three middle reads bring it to 15 ms with the merge included.

The next table is not a request. It times one decoding step at a fixed length of 8,192 tokens inside the graph decoder, with random keys and values and four middle reads:

| Batch | Last-loop cache, ms | With four middle reads, ms | Cache |
|---:|---:|---:|---:|
| 1 | 50.4 | 48.9 (−3%) | 3 GiB |
| 4 | 71.5 | 62.0 (−13%) | 12 GiB |
| 8 | 108.5 | 79.1 (−27%) | 24 GiB |
| 12 | 136.4 | 96.4 (−29%) | 36 GiB |

Batches of 8 and 12 would need 80 and 120 GiB with the full cache, so they exist on an 80 GB card only because the cache is smaller.

Two cautions about these timings. Quality was measured in the PyTorch decoder and speed in the graph decoder, and the two are not bit-identical: the KL between them is 0.003–0.004, as large as the effect of the cache layout. And the same PyTorch decoder took 26.8 seconds on one L4 machine and 33.4 on another.

The blunt lever remains the number of loops. Four loops instead of eight take 40% off the request, for 72.8 → 70.1% on GSM8K in the authors' own table.

## What we would do

- **If memory is the limit, keep one version per token.** 3 GiB instead of 10, and batches that did not fit before.
- **If exact long-range copying matters, test the first-loop slot on your own passages.** It costs one more gigabyte per 8K sequence.
- **Fix the decoder before the cache.** The decoder was worth 15–58% of the request; the cache layout, nothing.
- **Read the middle on three or four loops, not two,** and only in a decoder where a kernel launch is cheap. Expect little at batch 1.
- **When you evaluate a cache layout, let it build its own history,** and report the median and the share of large errors next to the mean.

## Scope

Everything here was measured on public checkpoints without fine-tuning, on single machines, not on a serving stack. Three results are narrower than they look. The self-built history test is Recurloop-113M at 2,048 tokens. The first-loop slot was tried on four passages. GPU timings come from two GPU types and mostly from single runs. Protocols, the full tables with both comparisons, what did not work and what we did not try are in the [appendix](appendix.md); every number has a file in [`results/`](../results/README.md).

## Related

- **The weights.** Recurloop's feed-forward units are exactly zero 83–96% of the time. A companion note asks whether a CPU can skip the weights of such units: [How early can we skip a feed-forward row?](https://github.com/aim-do/ffn-skip-engine)
- **llama.cpp.** Counting how often a cache is read on a CPU turned up a slow path for batches of 2 to 63 tokens on x86. The fix is [pull request #35550](https://github.com/ggml-org/llama.cpp/pull/35550); its numbers are in the [appendix](appendix.md#a-by-product-small-batches-in-llamacpp).

[Code and result files](../README.md) · [How to reproduce](../REPRODUCE.md) · Licence: MIT.

*Archived at Zenodo. Version 0.1: [doi:10.5281/zenodo.25794097](https://doi.org/10.5281/zenodo.25794097). All versions: [doi:10.5281/zenodo.25794096](https://doi.org/10.5281/zenodo.25794096).*

*Written with AI coding assistants (Claude, Codex, Gemini): they wrote most of the code, ran the experiments and drafted this text under the author's direction. The author is responsible for the claims.*
