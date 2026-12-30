# CPU scripts

Everything here runs on a 4-core machine with 16 GB of memory, in FP32, without a GPU. Commands, data and model revisions are in [`REPRODUCE.md`](../REPRODUCE.md). To check the stored tables without any model, run `bash cpu/rebuild_tables.sh` from the repository root.

## The decoder

| File | What it does |
|---|---|
| `common.py` | loads a Recurloop checkpoint and runs the model's own parallel forward |
| `policy_decoder.py` | token-by-token decoding with a configurable cache layout: which stored version each loop reads |
| `policy_prefill.py` | the same after a parallel pass over the prompt, as a server would do it |
| `validate_decoder.py` | self-test: with the full cache the decoder must reproduce the parallel forward |

## Experiments

| File | Experiment | Result files |
|---|---|---|
| `prep_data.py` | builds the fixed set of C4 documents | — |
| `kv_sizes.py`, `cpu_step_time.py` | cache sizes and CPU step time of the four models | `results/cpu/sizes_and_speed/` |
| `one_pass_vs_two_pass.py` | the authors' one-pass decoding against two passes with the last-loop cache | `results/cpu/sizes_and_speed/one_pass_vs_two_pass_1.3B.json`, `..._floor.json` |
| `longgen.py` | long decoding where the compact layout builds its own history; also holds the far-read merge | `results/cpu/long_generation/` |
| `roles.py` | one layout writes the history, another continues it | `results/cpu/reader_writer/` |
| `crosscheck_gpu.py` | this decoder against the GPU decoder on the same windows | `results/cpu/long_generation/crosscheck_gpu.txt` |
| `ffn_zero_shares.py` | feed-forward units that are not zero, per pass and for rows that share a matrix product | `results/cpu/sizes_and_speed/ffn_zero_shares_113M.txt` |

## Tables

`show_longgen.py`, `compare_arms.py`, `buildup.py`, `history_cost.py`, `tails.py`, `by_difficulty.py` and `show_roles.py` print the text tables of `results/cpu/` from the stored arrays. `pack.py` turns the per-position arrays that `longgen.py` saves into one small file per run. `rebuild_tables.sh` runs all of them and compares the output with the stored tables.

The script to start from, if you want one: [`roles.py`](roles.py) for the prefix × continuation table, [`buildup.py`](buildup.py) for the effect of the length of the self-built history.
