# Result files

Every number in the note and its appendix comes from a file in this folder, with two exceptions: the figures quoted from the Recurloop paper, and the llama.cpp numbers of the pull request, which are in the request itself.

Paths are relative to this folder. Scripts are relative to the repository root.

## The cache note ([docs/recurloop.md](../docs/recurloop.md) and its [appendix](../docs/appendix.md))

| Claim | File and key | Script |
|---|---|---|
| Cache sizes | `cpu/sizes_and_speed/kv_sizes.txt` | `cpu/kv_sizes.py` |
| CPU step time | `cpu/sizes_and_speed/cpu_step_time.txt` | `cpu/cpu_step_time.py` |
| One pass against two passes on a short test; the floor of that measurement | `cpu/sizes_and_speed/one_pass_vs_two_pass_1.3B.json`; `one_pass_vs_two_pass_1.3B_floor.json` | `cpu/one_pass_vs_two_pass.py` |
| The two decoders agree within 6e-6 in mean KL | `cpu/long_generation/crosscheck_gpu.txt`; `gpu/plan_a/stageA2_recurloop113m_fp32_v1.json` | `cpu/crosscheck_gpu.py` |
| Numeric noise of the GPU decoder in BF16 | `gpu/plan_a/stageA2_13b_text_bf16_v1.json`, key `preflight` | `gpu/plan_a/eval_recurloop_gpu.py` |
| Text at 8K, 32 windows | `gpu/plan_a_prime/planAp_qual_32w_8k_text_v1.json` | `gpu/plan_a_prime/eval_planA_prime.py` |
| Copy at 4K and 8K, 32 windows; per-passage counts | `gpu/plan_a_prime/planAp_qual_32w_4k_v1.json`; `planAp_qual_32w_8k_copy_v1.json`, key `copy_L8192_32w`, field `per_doc_acc` | same |
| Copy with the source replaced | `gpu/plan_a_prime/planAp_qual_32w_8k_copy_v1.json`, key `copy_replaced_L8192_same16w` | same |
| Recurloop-113M at 1,024 tokens; window of recent entries on 113M | `gpu/plan_a/stageA2_recurloop113m_fp32_v1.json`, arms `last` and `last_w8` | `gpu/plan_a/eval_recurloop_gpu.py` |
| Window of recent entries on 1.3B | `gpu/plan_a/stageA2_13b_text_bf16_v1.json`, key `text_L2048` | same |
| GSM8K, 48 questions | `gpu/fast_infer/t2a_gsm8k_*.json` | `gpu/fast_infer/exp2a_quality_and_relu2.py` |
| Four passages re-run; slot for the first loop | `gpu/fast_infer/t2a_copy_relu2_v1.json`, key `copy8k_window_diag` | same |
| Self-built history: ratios, medians, large errors | `cpu/long_generation/buildup.txt`, `history_cost.txt`, `tf_tables.txt`, `tails.txt`; arrays in `cpu/long_generation/per_position/` | `cpu/longgen.py`, then `cpu/rebuild_tables.sh` |
| Prefix layout × continuation layout | `cpu/reader_writer/tables.txt`; arrays `cpu/reader_writer/W__R.npz` | `cpu/roles.py`, `cpu/show_roles.py` |
| Cost of two middle reads along the text, 113M | `cpu/long_generation/compare_arms.txt` | `cpu/compare_arms.py` |
| Requests in the first PyTorch decoder: full cache, last loop, four loops, peak memory | `gpu/plan_a_prime/planAp_a100_profile_e2e_b1_v1.json`, key `e2e_requests_a100_b1`; `planAp_a100_e2e_b4_v1.json`; `planAp_l4_e2e_b1_v1.json`; `planAp_l4_e2e_b2_v1.json` | `gpu/plan_a_prime/eval_planA_prime.py` |
| Kernel profile of one step | `gpu/plan_a_prime/planAp_a100_profile_e2e_b1_v1.json`, key `cuda_step_profile_L8192` | same |
| Graph decoder: whole request, parity checks | `gpu/fast_infer/t2a_growing_fixed_l4_v2.json`, `t2a_growing_fixed_a100_v2.json` | `gpu/fast_infer/exp2a_verify_growing_parity_v2.py` |
| One step at a fixed length by batch | `gpu/plan_a/stageA2_13b_timing_a100_bf16_v3.json` | `gpu/plan_a/eval_recurloop_gpu.py` |
| Six loops on the prompt | `gpu/plan_a_prime/planAp_a100_pre6_qual_v1.json`; time in `planAp_a100_profile_e2e_b1_v1.json`, arm `last_pre6_dec8` | `gpu/plan_a_prime/eval_planA_prime.py` |
| Self-speculative decoding on Recurloop | `gpu/fast_infer/t2a_speed_*_v3.json`, key `recurloop_self_spec` | `gpu/fast_infer/exp2a_fast_decoder_and_spec.py` |
| Self-speculative decoding on Ouro | `gpu/fast_infer/t2a_ouro_spec_l4_v4.json` | `gpu/fast_infer/exp2a_ouro_spec.py` |
| Merged query, key and value products | `gpu/fast_infer/t2a_speed_a100_v3.json`, `t2a_speed_l4_v3.json`, key `_qkv_fusion_bf16` | `gpu/fast_infer/exp2a_fast_decoder_and_spec.py` |

Quoted from the Recurloop paper, not from a file of ours: accuracy by decoding mode and by number of loops (Tables F.1, F.3 and 5).

**A caution about `t2a_speed_*_v3.json`.** In these two files the graph decoder at batch 1 ran with a bug that was fixed in the `v2` script named above; use the `t2a_growing_fixed_*_v2.json` files for the graph decoder. The other parts of the `v3` files, and their PyTorch timings, are not affected.

## Measurements on Recurloop quoted in the [engine note](https://github.com/aim-do/ffn-skip-engine)

| Claim | File and key | Script |
|---|---|---|
| Zero units in the feed-forward layers of Recurloop-1.3B | `gpu/fast_infer/t2a_copy_relu2_v1.json`, key `relu2_ffn_sparsity` | `gpu/fast_infer/exp2a_quality_and_relu2.py` |
| Zero units of Recurloop-113M for rows that share a matrix product | `cpu/sizes_and_speed/ffn_zero_shares_113M.txt` | `cpu/ffn_zero_shares.py` |
| Naive 4-bit and sparse kernels on a GPU | `gpu/fast_infer/t2a_speed_*_v3.json`, key `gemv_w4a16_and_sparse` | `gpu/fast_infer/exp2a_fast_decoder_and_spec.py` |

The engine, its recorded runs and their result files are in that repository.

## CPU files

- `cpu/long_generation/tf{N}_{arm}.json` — teacher-forced decoding of real text with a full-model prompt of N tokens, 16 documents, 2,048 tokens in all; `*_log.txt` are the run logs. Arms: `last`, `first_last`, `far4` (middle read on loops 0, 1, 3, 5), `far2` (loops 1, 4). The token ids of the documents were removed from these files: the text is C4 and is not ours to redistribute. The documents are rows 16 to 31 of the file that `cpu/prep_data.py` builds.
- `cpu/long_generation/gen08_{arm}.json` — free generation at temperature 0.8; `depth4` is a deliberately worse control with four loops. These files keep the generated token ids.
- `cpu/long_generation/per_position/*.npz` — KL and losses by position, float16: arrays `kl`, `nll_ref`, `nll_arm` of shape (documents, decoded positions).
- `cpu/reader_writer/W__R.npz` — the same arrays for the layout W that wrote the history and the layout R that continued it; index i is the prediction of token 1,793 + i.

## GPU files

JSON as written by the scripts in `gpu/`; the names of the variants are explained in [`gpu/README.md`](../gpu/README.md). Differences to the full model carry the mean, the standard error and a 95% Student's t interval over windows inside the files. `peak_vram_mb` and `full_peak_vram_mb` are peaks of PyTorch's allocator in MiB.

In the GSM8K files an answer counts as identical when the number extracted from it is the same; the full texts of the answers are not stored.
