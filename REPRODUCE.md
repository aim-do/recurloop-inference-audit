# Reproducing the measurements

Everything under `cpu/` runs on a 4-core machine with 16 GB of memory, in FP32, without a GPU. The scripts under `gpu/` need an L4 or an A100; see `gpu/README.md`. `cpu/README.md` says what each CPU script is for. The CPU engine of the companion note is in its own repository, https://github.com/aim-do/ffn-skip-engine.

## Check the tables first

No weights are needed for this. The script rebuilds the eight text tables of `results/cpu/` from the stored result files and compares them with the stored tables:

```bash
pip install numpy
bash cpu/rebuild_tables.sh
```

## What you need to run the model

- **Python 3.13** with `torch` 2.16, `tokenizers` 0.22, `transformers` 4.57, `safetensors`, `numpy`, `pyarrow` (`cpu/requirements.txt`). Ouro-1.4B needs `transformers` 4.54.1 in a separate environment. The recorded runs used 4 threads, the default of PyTorch on that machine.
- **The model code.** Clone `https://github.com/zgcagi/recurloop` and check out commit `c09c0768f03eb2798aa5ecbb83811c8275ff08ce`. Only `recurloop/configuration_recurloop.py` and `recurloop/modeling_recurloop.py` are imported. That repository had no licence file when we ran this, so nothing from it is copied here.
- **Weights** from Hugging Face, files `config.json`, `tokenizer.json`, `model.safetensors`:

  | Repository | Used for | Pinned by |
  |---|---|---|
  | `zgcagi/Recurloop-113M` | all CPU experiments | SHA-256 of `model.safetensors`: `be7baf670edd43033a05c9bc270dd5f6e9c71c6111ac2dc35dc0520097cb3077` |
  | `zgcagi/Recurloop-1.3B` | step timing, cache sizes | SHA-256 of `model.safetensors`: `e2ee2a58d4c0450fb83323c686f47eaa7be4de231ea7bcb4f81cca78f44d40cb` |
  | `ByteDance/Ouro-1.4B` | step timing, cache sizes | revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` |
  | `Qwen/Qwen3-1.7B-Base` | step timing, cache sizes | revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
  | `thinkingmachines/Inkling-2-Mini` | cache sizes: `config.json` only | downloaded 29 December 2026 |

- **Text.**
  - `allenai/c4`, file `en/c4-validation.00000-of-00008.json.gz`. `prep_data.py` keeps documents of at least `3 × L` characters and at least `L − 1` tokens, cuts them to `L − 1` tokens and puts the BOS token (id 0) in front.
  - For the cross-check with the GPU decoder: the test split of `Salesforce/wikitext`, `wikitext-2-raw-v1`, all rows joined without a separator and tokenised once (snippet below).

Two environment variables tell the scripts where things are:

| Variable | Meaning | Expected content |
|---|---|---|
| `RECURLOOP_REPO` | clone of the model code | folder `recurloop/` |
| `RECURLOOP_WORK` | working folder | `weights/recurloop-113M/`, `meas/c4_long_2048.pt`; for the timing and one-pass runs also `weights/recurloop-1.3B/`, `weights/qwen3-1.7B-base/`, `weights/ouro-1.4B/` |

Run Python with `-I` so that it does not pick up stray modules from the current folder. No two model runs at once: they slow each other down several times.

## Commands

```bash
export RECURLOOP_REPO=/path/to/recurloop RECURLOOP_WORK=/path/to/work
W=$RECURLOOP_WORK

# 1. Text: 256 C4 documents, each cut to 2,048 tokens with BOS in front
python3 -I cpu/prep_data.py c4-validation.00000-of-00008.json.gz 2048 256 $W/meas/c4_long_2048.pt

# 2. Self-test: the token-by-token decoder with the full cache reproduces the parallel forward (max logit difference about 3e-5)
python3 -I cpu/validate_decoder.py

# 3. The self-built history test: documents 16..31, 2,048 tokens in all, batches of 8.
#    Arguments: OUT.json ARM MODE N_PROMPT L FIRST_SEQ N_SEQ BATCH
#    arms: last | first_last | far:0,1,3,5:64:128 | far:1,4:64:128 | reference | depth4
#    LONGGEN_KEEP saves the per-position arrays that pack.py and the table scripts need.
export LONGGEN_KEEP=out/keep
python3 -I cpu/longgen.py out/tf256_last.json  last tf 256  2048 16 16 8      # history built under the layout from position 256
python3 -I cpu/longgen.py out/tf1792_last.json last tf 1792 2048 16 16 8      # control: exact prefix up to 1,792 (also 1,536 and 1,024)
python3 -I cpu/longgen.py out/gen08_reference.json reference gen0.8 256 2048 16 16 8   # free generation at temperature 0.8: the exact decoder
python3 -I cpu/longgen.py out/gen08_last.json      last      gen0.8 256 2048 16 16 8   # and the layout, with the same sampling noise
for run in tf256_last tf1792_last gen08_last; do python3 -I cpu/pack.py out/keep $run out/per_position/$run.npz; done
python3 -I cpu/show_longgen.py tf last=out/tf256_last.json:out/tf1792_last.json
python3 -I cpu/show_longgen.py gen out/gen08_reference.json last=out/gen08_last.json
python3 -I cpu/buildup.py last=256:out/per_position/tf256_last.npz,1792:out/per_position/tf1792_last.npz

# 4. Prefix layout x continuation layout: exact prompt 256, history up to 1,792, 2,048 in all
python3 -I cpu/roles.py out/roles 256 1792 2048 16 16 8
python3 -I cpu/show_roles.py out/roles                         # add out/per_position to compare with your own tf256_* and tf1792_* runs of last and first_last

# 5. Cross-check of the CPU decoder against the GPU numbers on Recurloop-113M
python3 - <<'EOF'
import json, os, pyarrow.parquet as pq
from tokenizers import Tokenizer
rows = pq.read_table("wikitext-2-raw-v1/test-00000-of-00001.parquet").column("text").to_pylist()
ids = Tokenizer.from_file(os.environ["RECURLOOP_WORK"] + "/weights/recurloop-113M/tokenizer.json").encode("".join(rows)).ids      # 322,322 tokens
json.dump(ids, open("wikitext2_test_tokens.json", "w"))
EOF
python3 -I cpu/crosscheck_gpu.py wikitext2_test_tokens.json results/gpu/plan_a/stageA2_recurloop113m_fp32_v1.json

# 6. Cache sizes from the public configuration files, and the CPU step time
python3 -I cpu/kv_sizes.py QWEN/config.json OURO/config.json RECURLOOP_1.3B/config.json INKLING_2_MINI/config.json
python3 -I cpu/cpu_step_time.py recurloop $W/weights/recurloop-1.3B PROMPT.txt 256 24
python3 -I cpu/cpu_step_time.py qwen $W/weights/qwen3-1.7B-base PROMPT.txt 256 24
python3 -I cpu/cpu_step_time.py ouro $W/weights/ouro-1.4B PROMPT.txt 256 24      # transformers 4.54.1

# 7. One pass or two per generated token on Recurloop-1.3B: 6 documents from row 32, 384-token prompt, 256 decoded (about 30 minutes)
python3 -I cpu/one_pass_vs_two_pass.py out/one_pass_vs_two_pass_1.3B.json $W/weights/recurloop-1.3B 6 384 256 32 last/own/all rolling/last rolling
#    the floor: the full cache decoded token by token, on two documents; with six it needs more than 16 GB of memory
python3 -I cpu/one_pass_vs_two_pass.py out/one_pass_vs_two_pass_1.3B_floor.json $W/weights/recurloop-1.3B 2 384 256 32 per_iter/own/all last/own/all

# 8. Feed-forward units that are not zero on Recurloop-113M, per pass and for rows that share a matrix product (a few minutes)
python3 -I cpu/ffn_zero_shares.py wikitext2_test_tokens.json
```

`PROMPT.txt` is any text longer than 256 tokens; the recorded run used the beginning of the WikiText-2 test split. `longgen.py` requires the decoded length to be a multiple of 256 and refuses to overwrite an existing result. `compare_arms.py` fits a trend over segments of 256 tokens and needs at least two of them. The scripts create their output folders.

## Tables from the stored results

`cpu/rebuild_tables.sh` runs these commands. They rebuild the text tables in `results/cpu/` from the stored result files without running a model.

```bash
R=results/cpu/long_generation; P=$R/per_position
python3 -I cpu/show_longgen.py tf last=$R/tf256_last.json:$R/tf1792_last.json far4=$R/tf256_far4.json:$R/tf1792_far4.json \
    far2=$R/tf256_far2.json:$R/tf1792_far2.json first_last=$R/tf256_first_last.json:$R/tf1792_first_last.json      # tf_tables.txt
python3 -I cpu/show_longgen.py gen $R/gen08_reference.json last=$R/gen08_last.json far4=$R/gen08_far4.json \
    far2=$R/gen08_far2.json depth4=$R/gen08_depth4.json                                                           # gen08_tables.txt
python3 -I cpu/compare_arms.py last=$R/tf256_last.json far4=$R/tf256_far4.json far2=$R/tf256_far2.json first_last=$R/tf256_first_last.json   # compare_arms.txt
python3 -I cpu/buildup.py last=256:$P/tf256_last.npz,1024:$P/tf1024_last.npz,1536:$P/tf1536_last.npz,1792:$P/tf1792_last.npz \
    far4=256:$P/tf256_far4.npz,1024:$P/tf1024_far4.npz,1536:$P/tf1536_far4.npz,1792:$P/tf1792_far4.npz \
    far2=256:$P/tf256_far2.npz,1792:$P/tf1792_far2.npz first_last=256:$P/tf256_first_last.npz,1792:$P/tf1792_first_last.npz   # buildup.txt
python3 -I cpu/history_cost.py last=$P/tf256_last.npz:$P/tf1792_last.npz far4=$P/tf256_far4.npz:$P/tf1792_far4.npz \
    far2=$P/tf256_far2.npz:$P/tf1792_far2.npz first_last=$P/tf256_first_last.npz:$P/tf1792_first_last.npz             # history_cost.txt
python3 -I cpu/tails.py tf_last=$P/tf256_last.npz tf_far4=$P/tf256_far4.npz tf_far2=$P/tf256_far2.npz tf_first_last=$P/tf256_first_last.npz \
    gen_last=$P/gen08_last.npz gen_far4=$P/gen08_far4.npz gen_far2=$P/gen08_far2.npz gen_depth4=$P/gen08_depth4.npz   # tails.txt
python3 -I cpu/by_difficulty.py gen_last=$P/gen08_last.npz gen_far4=$P/gen08_far4.npz gen_far2=$P/gen08_far2.npz gen_depth4=$P/gen08_depth4.npz \
    tf_last=$P/tf256_last.npz tf_far4=$P/tf256_far4.npz tf_far2=$P/tf256_far2.npz                                     # by_difficulty.txt
python3 -I cpu/show_roles.py results/cpu/reader_writer $P                                                         # reader_writer/tables.txt
```

In these tables `±` is half the width of the central 95% bootstrap interval, and the first segment of a run holds 255 predictions, of tokens 257 to 511; a run with a 256-token prompt scores 1,791 predictions.

## Time on 4 CPU cores

| Run | Time |
|---|---|
| `longgen.py`, 16 documents, 1,792 decoded tokens | 12–14 minutes per arm |
| `longgen.py`, control with an exact history up to 1,792 | 4 minutes |
| `roles.py`, nine pairs | 46 minutes, about 7 GiB |
| `crosscheck_gpu.py`, five arms | about 20 minutes |
| `cpu_step_time.py`, Recurloop-1.3B | a few minutes, 7 GiB |

## Checks built into the results

- The exact arm equals the parallel forward: KL up to 1e-8.
- Far-read transfer with a far read on all eight loops equals the last-loop cache: KL differs by at most 1.4e-8 per document.
- Builder `exact` with continuation `exact` gives KL 0.
- The four prefix × continuation cells that can also be run with physically compact caches agree with them to the sixth digit of the mean (`results/cpu/reader_writer/tables.txt`).
- The CPU decoder and the GPU decoder agree on five cache layouts within 6e-6 in mean KL over 16 windows (`results/cpu/long_generation/crosscheck_gpu.txt`). This is a comparison of means, not a bound for single positions.
