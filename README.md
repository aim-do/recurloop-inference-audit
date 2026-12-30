# Recurloop inference audit

What it costs to run a looped language model, and what can be saved: a note with the code and the result file behind every number.

*Alexander Kamovich. December 2026.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25794096.svg)](https://doi.org/10.5281/zenodo.25794096)

## [How much of its history does a looped model need?](docs/recurloop.md)

Recurloop-1.3B keeps eight stored versions of every past token, and its key–value cache is 10 GiB at 8,192 tokens.

- **On Recurloop-1.3B** we kept both passes and all eight loops and stored only the last loop's keys and values. The cache went from 10 GiB to 3 GiB per sequence. Text loss did not move. On a copying test, one passage accounted for 15 of the 20 net misses.
- **On Recurloop-113M,** at 2,048 tokens, we changed who filled the cache. When the compact decoder wrote 1,536 more tokens of the same text itself, median KL on the final 255 predictions rose by 45%.
- **The smaller cache barely changed request time.** Once we had a faster decoder, reading the middle of the prompt on three of the eight loops cut another 3.5–10.9% from a warm request.

Protocols, full tables, what did not work and what we did not try are in the [appendix](docs/appendix.md).

## Check the numbers

```bash
pip install numpy
bash cpu/rebuild_tables.sh
```

This rebuilds eight CPU tables from the stored arrays and compares them with the stored tables. It needs no weights and no GPU. Everything else is in [`REPRODUCE.md`](REPRODUCE.md).

![Recurloop-113M on C4. Left: median KL on the same 255 predictions, relative to a history written by the full model. Right: mean KL for each pair of the layout that wrote the history and the layout that continued it.](figures/history.png)

![Time for an 8,064-token prompt and 128 generated tokens on Recurloop-1.3B with the last-loop cache.](figures/request_time.png)

## A companion note

[How early can we skip a feed-forward row?](https://github.com/aim-do/ffn-skip-engine) is a separate note with its own repository: a CPU engine for models with squared-ReLU feed-forward layers, measured on Minitron-4B.

## What is where

| Folder | Content |
|---|---|
| [`docs/`](docs/) | the cache note and its appendix |
| [`cpu/`](cpu/README.md) | the CPU decoder for Recurloop with all cache layouts, the experiments and the table scripts |
| [`gpu/`](gpu/README.md) | the GPU decoder, kernels and benchmark scripts as they were run, with their known problems |
| [`results/`](results/README.md) | the result files, and a map from each claim to its file |
| [`figures/`](figures/make_figures.py) | the two figures and the script that draws them from the result files |
| [`REPRODUCE.md`](REPRODUCE.md) | environment, data, model revisions and commands |

A by-product of this work is an open pull request to llama.cpp for batches of 2 to 63 tokens on x86: [#35550](https://github.com/ggml-org/llama.cpp/pull/35550).

The model code and weights are not redistributed: the scripts import them from the authors' repositories.

Licence: MIT, for our code and result files.
