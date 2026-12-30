# GPU decoder and benchmarks

These are the scripts behind the GPU tables of [the cache note](../docs/recurloop.md) and its appendix, as they were run. They are research code: long single files, with comments that cite our internal working notes by number (`#305`, `#317` and so on) and name the AI assistants that proposed a variant. Those notes are not published. The results the scripts produced are in `results/gpu/`, in folders of the same names.

| Folder | Script | What it measures |
|---|---|---|
| `plan_a` | `eval_recurloop_gpu.py` | Recurloop-113M in FP32 and Recurloop-1.3B in BF16: equivalence and causality checks, WikiText-2 text, long-range copy, free generation, step timing |
| | `bench_core_attention.py` | the repeated core alone inside a CUDA graph: last-loop cache, split read, far-read transfer with 2 to 4 full reads |
| | `triton_far_merge.py` | the fused kernel: the far part with the log of its normalising sum, and the merge with the edges |
| `plan_a_prime` | `eval_planA_prime.py` | 32 non-overlapping windows at 4K and 8K for text and copy, three-read variants, 6 loops on the prompt, whole-request timing in eager mode, CUDA kernel profile of one step |
| `fast_infer` | `exp2a_quality_and_relu2.py` | GSM8K on 48 questions, diagnosis of the 8K copy failure, share of zero units in the feed-forward layers |
| | `exp2a_fast_decoder_and_spec.py` | compiled decoder with a growing cache, stand-alone timings of the matrix products, naive 4-bit and sparse kernels, self-speculative decoding on Recurloop-1.3B |
| | `exp2a_verify_growing_parity.py` | step-by-step audit that found an aliasing bug at batch 1 in the first compiled decoder |
| | `exp2a_verify_growing_parity_v2.py` | the corrected compiled decoder: parity checks and whole-request timing |
| | `exp2a_ouro_spec.py` | self-speculative decoding on Ouro-1.4B |

`triton_far_merge.py` is the same file in the three folders; it is kept in each because every launcher packages its own folder and the scripts import it from next to themselves. The `modal_*.py` files are launchers for Modal; they use your own Modal login and a volume named `recurloop-planA-hf` for the weights.

## Requirements

- Python 3.12, `torch` 2.8.0 with CUDA 12.8, `triton` 3.3 or newer, `transformers` from 4.48 to below 5, `tokenizers`, `huggingface_hub`, `datasets`, `pyarrow`, `safetensors`, `accelerate`.
- Ouro-1.4B needs a separate environment with `transformers` 4.54.1.
- The model code is loaded from the Hugging Face repositories of the models with `trust_remote_code=True`, at whatever revision is current; pin a revision if you need the same code as the recorded runs of late December 2026. WikiText-2 and GSM8K are loaded with `datasets`.
- The list is in `requirements.txt`.

## Running

Run directly, every script refuses to overwrite an existing `--out` file. The Modal launchers do not give that protection: they delete an earlier result of the same stage and tag before a run, so give every run a new tag.

```bash
# the quality tables of the cache note: 32 windows, A100 with 80 GB
python3 -u gpu/plan_a_prime/eval_planA_prime.py --suite qual_32w_4k      --cache-dir ./work/hf --out out/qual_32w_4k.json
python3 -u gpu/plan_a_prime/eval_planA_prime.py --suite qual_32w_8k_text --cache-dir ./work/hf --out out/qual_32w_8k_text.json
python3 -u gpu/plan_a_prime/eval_planA_prime.py --suite qual_32w_8k_copy --cache-dir ./work/hf --out out/qual_32w_8k_copy.json
# the whole-request table: the CUDA-graph decoder. The stored L4 result has batch 1 only; batch 4 needs the A100
python3 -u gpu/fast_infer/exp2a_verify_growing_parity_v2.py --batches 1   --cache-dir ./work/hf --out out/graph_decoder_l4.json      # on an L4
python3 -u gpu/fast_infer/exp2a_verify_growing_parity_v2.py --batches 1 4 --cache-dir ./work/hf --out out/graph_decoder_a100.json    # on an A100

# other runs, directly on a GPU
python3 -u gpu/plan_a/eval_recurloop_gpu.py --model zgcagi/Recurloop-1.3B --suite timing_only --dtype bf16 --out my_timing.json
python3 -u gpu/plan_a/bench_core_attention.py --out my_core.json --batches 1,4 --lengths 2048,8192 --dtypes fp16,bf16
python3 -u gpu/fast_infer/exp2a_quality_and_relu2.py --part copy_relu2 --cache-dir /cache/hf --out my_copy_relu2.json
python3 -u gpu/fast_infer/exp2a_quality_and_relu2.py --part gsm8k_single --arm last --n-gsm8k 48 --cache-dir /cache/hf --out my_gsm8k_last.json
python3 -u gpu/fast_infer/exp2a_verify_growing_parity_v2.py --batches 1 4 --cache-dir /cache/hf --out my_compiled.json
python3 -u gpu/fast_infer/exp2a_ouro_spec.py --cache-dir /cache/hf --out my_ouro_spec.json

# through Modal
modal run gpu/plan_a/modal_runner.py --stage a2_113m --tag myrun
modal run --detach gpu/plan_a_prime/modal_runner_a_prime.py --stage qual_32w_8k_text --tag myrun --detach-only
modal run gpu/fast_infer/modal_parity_fixed_v2.py --tag myrun
```

The detached launchers write their JSON files to the Modal volume, under `out_ap/` for `plan_a_prime` and `out_t2/` for `fast_infer`; fetch them from the volume when the job is done. The usage lines inside `plan_a/modal_runner.py` still show the paths of our working repository; the code itself finds its folder.

## Recorded run times

| Run | GPU | Seconds |
|---|---|---:|
| 32 windows, text and copy at 4K | A100 | 1,918 |
| 32 windows, text at 8K | A100 | 1,198 |
| 32 windows, copy at 8K | A100 | 2,370 |
| whole-request timing in eager mode, batch 1 | L4 | 1,521 |
| GSM8K, 48 questions, one variant | L4 | 561–938 |
| corrected compiled decoder, batches 1 and 4 | A100 | 603 |

## Names used in the scripts and result files

| Name | Meaning |
|---|---|
| `reference` | eight loops, full cache |
| `last` | every loop reads the keys and values of the last loop |
| `last_plus_iter0` | the same, with a separate slot for the first loop |
| `last_merge_4anc`, `last_merge_3anc_135`, `last_merge_3anc_035`, `last_merge_2anc_14` | last-loop cache with far-read transfer; the digits are the loops with a full far read, counted from 0 |
| `ref_T4_both` | four loops on the prompt and when decoding, full cache |
| `last_pre6_dec8` | last-loop cache, six loops on the prompt, eight when decoding |
| `eager_orig_ref`, `eager_hoisted_last` | eager decoders: the stock one with the full cache, ours with the last-loop cache |
| `cudagraph_growing_last`, `cudagraph_growing_3anc` | the compiled step with the last-loop cache, without and with three far reads |

## Known problems of these scripts

They are kept as they were run, so the problems are listed instead of fixed.

- **The memory guard in `exp2a_fast_decoder_and_spec.py` underestimates the full cache four times.** It assumes 20 cache slots per pass, the number of the 113M model, where the 1.3B model with eight loops has 80. At batch 4 it expects 10 GiB where 40 are needed, so it can start a run that does not fit. The recorded runs did fit.
- **The first compiled decoder in that file has an aliasing bug at batch 1.** Use `exp2a_verify_growing_parity_v2.py`, as the example above does.
- **The eager timing in `eval_planA_prime.py` runs 128 decoding steps after the prompt pass,** one more than a request of 128 tokens needs, and synchronises on every step. Its comparisons inside one run stand; its absolute times are not comparable with those of the CUDA-graph decoder.
- **The eager and the CUDA-graph timings in `exp2a_verify_growing_parity_v2.py` are not taken under the same conditions.** The eager path copies the logits of the first row to the CPU during the prompt pass and the first 32 steps and is timed once; the graph path does not copy them, has its buffers ready, captures the graph before the timer starts and is timed twice.
- **The parity checks of the graph decoder look at the first row of the batch only,** and the forced token of that row is repeated in every row.
- **The zero shares of the feed-forward units in `exp2a_quality_and_relu2.py` are collected on the second pass only,** on one passage with a 512-token prompt and 64 decoded tokens; a comment at the top of the file still says 128.

One caution on the files `t2a_speed_*_v3.json`: their compiled-decoder entries at batch 1 come from the version with the aliasing bug. Use `t2a_growing_fixed_*_v2.json` for the compiled decoder; the eager entries and the kernel timings of the `v3` files are not affected.
