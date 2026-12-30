"""Zero-secret Modal serverless GPU launcher for Plan A (Stage A1 + Stage A2).

Uses the local Modal authentication (`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` from environment),
caches HuggingFace weights in a persistent Modal Volume (`recurloop-planA-hf`), executes
Stage A1 (`bench_core_attention.py`) and/or Stage A2 (`eval_recurloop_gpu.py`), and writes
the returned JSON payloads directly into `code/gemini_2026_12_28_planA_gpu/out/`.

Usage:
  modal run code/gemini_2026_12_28_planA_gpu/modal_runner.py --stage a1 --tag v1
  modal run code/gemini_2026_12_28_planA_gpu/modal_runner.py --stage a2_113m --tag v1
  modal run code/gemini_2026_12_28_planA_gpu/modal_runner.py --stage a2_13b --tag v1
  modal run code/gemini_2026_12_28_planA_gpu/modal_runner.py --stage all --tag v1
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "recurloop-planA-gpu"
CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = CODE_DIR / "out"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "triton>=3.3.0",
        "transformers>=4.48.0,<5.0.0",
        "tokenizers>=0.20.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyarrow>=17.0.0",
        "safetensors>=0.4.5",
        "accelerate>=1.0.0",
    )
    .add_local_dir(str(CODE_DIR), remote_path="/workspace/planA", ignore=["out", "__pycache__", "*.pyc"])
)

hf_vol = modal.Volume.from_name("recurloop-planA-hf", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def _run_script(cmd: list[str], out_path: Path, vol_copy: Path | None = None) -> str:
    import os
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print("RUNNING:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace/planA", text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    txt = out_path.read_text(encoding="utf-8")
    if vol_copy is not None:
        vol_copy.parent.mkdir(parents=True, exist_ok=True)
        vol_copy.write_text(txt, encoding="utf-8")
        hf_vol.commit()
    return txt


@app.function(
    gpu="A100-80GB",
    timeout=900,
    volumes={"/cache": hf_vol},
)
def run_stage_a1(batches: str = "1,4,8", lengths: str = "2048,8192", dtypes: str = "fp16,bf16", repeats: int = 42) -> str:
    out_path = Path("/tmp/stage_a1_out.json")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable, "-u", "/workspace/planA/bench_core_attention.py",
        "--out", str(out_path),
        "--batches", batches,
        "--lengths", lengths,
        "--dtypes", dtypes,
        "--repeats", str(repeats),
    ]
    return _run_script(cmd, out_path)


@app.function(
    gpu="L4",
    timeout=600,
    volumes={"/cache": hf_vol},
)
def run_stage_a1_l4(batches: str = "1,4", lengths: str = "2048,8192", dtypes: str = "fp16,bf16", repeats: int = 42) -> str:
    """Secondary Stage A1 check on L4 (24 GB, 300 GB/s) to contrast datacenter HBM vs 300 GB/s bandwidth."""
    out_path = Path("/tmp/stage_a1_l4_out.json")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable, "-u", "/workspace/planA/bench_core_attention.py",
        "--out", str(out_path),
        "--batches", batches,
        "--lengths", lengths,
        "--dtypes", dtypes,
        "--repeats", str(repeats),
    ]
    return _run_script(cmd, out_path)


@app.function(
    gpu="A100-80GB",
    timeout=900,
    volumes={"/cache": hf_vol},
)
def run_stage_a2(model: str, suite: str, dtype: str, vol_name: str = "") -> str:
    out_path = Path("/tmp/stage_a2_out.json")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable, "-u", "/workspace/planA/eval_recurloop_gpu.py",
        "--model", model,
        "--suite", suite,
        "--dtype", dtype,
        "--cache-dir", "/cache/hf",
        "--out", str(out_path),
    ]
    vol_copy = Path("/cache/out") / vol_name if vol_name else None
    data = _run_script(cmd, out_path, vol_copy=vol_copy)
    hf_vol.commit()
    return data


@app.function(
    gpu="L4",
    timeout=900,
    volumes={"/cache": hf_vol},
)
def run_stage_a2_l4(model: str, suite: str, dtype: str, vol_name: str = "") -> str:
    out_path = Path("/tmp/stage_a2_l4_out.json")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable, "-u", "/workspace/planA/eval_recurloop_gpu.py",
        "--model", model,
        "--suite", suite,
        "--dtype", dtype,
        "--cache-dir", "/cache/hf",
        "--out", str(out_path),
    ]
    vol_copy = Path("/cache/out") / vol_name if vol_name else None
    return _run_script(cmd, out_path, vol_copy=vol_copy)


@app.local_entrypoint()
def main(stage: str = "all", tag: str = "v1", include_l4: bool = True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def save_new(filename: str, content: str):
        target = OUT_DIR / filename
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing result file: {target}")
        json.loads(content)
        target.write_text(content, encoding="utf-8")
        print(f"Saved local artifact: {target} ({len(content)} bytes)", flush=True)

    def collect_all(handles: list[tuple[str, object]]):
        errors = []
        for fname, h in handles:
            try:
                save_new(fname, h.get())
            except Exception as e:
                print(f"[ERROR] {fname}: {e}", flush=True)
                errors.append((fname, str(e)))
        if errors:
            raise RuntimeError(f"Some parallel tasks failed: {errors}")

    if stage in ("a1", "all"):
        print("=== Launching Stage A1 on A100-80GB ===", flush=True)
        res_a1 = run_stage_a1.remote(batches="1,4,8", lengths="2048,8192", dtypes="fp16,bf16", repeats=42)
        save_new(f"stageA1_core_attn_a100_{tag}.json", res_a1)
        if include_l4:
            print("=== Launching Stage A1 on L4 (24GB) ===", flush=True)
            res_a1_l4 = run_stage_a1_l4.remote(batches="1,4", lengths="2048,8192", dtypes="fp16,bf16", repeats=42)
            save_new(f"stageA1_core_attn_l4_{tag}.json", res_a1_l4)

    if stage in ("a2_113m", "all"):
        print("=== Launching Stage A2-113M (FP32 quality + 2-anchor copy + two-keys) on A100-80GB ===", flush=True)
        res_113m = run_stage_a2.remote(model="zgcagi/Recurloop-113M", suite="113m_fast", dtype="fp32")
        save_new(f"stageA2_recurloop113m_fp32_{tag}.json", res_113m)

    if stage in ("a2_13b_parallel", "a2_13b", "all"):
        print("=== Launching 5 parallel Stage A2-1.3B containers (4x A100-80GB + 1x L4) ===", flush=True)
        handles = [
            (f"stageA2_13b_text_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_text", "bf16", f"text_{tag}.json")),
            (f"stageA2_13b_copy_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_copy", "bf16", f"copy_{tag}.json")),
            (f"stageA2_13b_keys_gen_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_keys_gen", "bf16", f"kgen_{tag}.json")),
            (f"stageA2_13b_timing_a100_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_timing", "bf16", f"time_a100_{tag}.json")),
        ]
        if include_l4:
            handles.append((f"stageA2_13b_timing_l4_bf16_{tag}.json", run_stage_a2_l4.spawn("zgcagi/Recurloop-1.3B", "1.3b_timing_l4", "bf16", f"time_l4_{tag}.json")))
        collect_all(handles)
    elif stage == "a2_13b_finish":
        # 6 fast parallel containers (~3-5 min each) completing all remaining 1.3B JSON artifacts
        handles = [
            (f"stageA2_13b_copy4k_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_copy4k", "bf16", f"copy4k_{tag}.json")),
            (f"stageA2_13b_copy8k_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_copy8k", "bf16", f"copy8k_{tag}.json")),
            (f"stageA2_13b_text8k_keys_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_text8k_keys", "bf16", f"text8k_keys_{tag}.json")),
            (f"stageA2_13b_freegen_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "1.3b_freegen", "bf16", f"freegen_{tag}.json")),
            (f"stageA2_13b_timing_a100_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "timing_only", "bf16", f"time_a100_{tag}.json")),
        ]
        if include_l4:
            handles.append((f"stageA2_13b_timing_l4_bf16_{tag}.json", run_stage_a2_l4.spawn("zgcagi/Recurloop-1.3B", "1.3b_timing_l4", "bf16", f"time_l4_{tag}.json")))
        collect_all(handles)
    elif stage == "a2_13b_timing_both":
        handles = [
            (f"stageA2_13b_timing_a100_bf16_{tag}.json", run_stage_a2.spawn("zgcagi/Recurloop-1.3B", "timing_only", "bf16", f"time_a100_{tag}.json")),
            (f"stageA2_13b_timing_l4_bf16_{tag}.json", run_stage_a2_l4.spawn("zgcagi/Recurloop-1.3B", "1.3b_timing_l4", "bf16", f"time_l4_{tag}.json")),
        ]
        collect_all(handles)
    elif stage in ("a2_13b_text", "a2_13b_copy", "a2_13b_keys_gen", "a2_13b_timing", "timing_only"):
        suite_name = stage.replace("a2_", "")
        res = run_stage_a2.remote(model="zgcagi/Recurloop-1.3B", suite=suite_name, dtype="bf16", vol_name=f"{suite_name}_{tag}.json")
        save_new(f"stageA2_{suite_name}_bf16_{tag}.json", res)
    elif stage == "a2_13b_timing_l4":
        res = run_stage_a2_l4.remote(model="zgcagi/Recurloop-1.3B", suite="1.3b_timing_l4", dtype="bf16", vol_name=f"time_l4_{tag}.json")
        save_new(f"stageA2_13b_timing_l4_bf16_{tag}.json", res)
