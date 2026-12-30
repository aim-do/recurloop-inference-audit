"""Modal parallel GPU launcher for Track 2a (Recurloop-1.3B & Ouro-1.4B quality, sparsity, and speed).

Cost-optimized split:
  - 5x L4 24GB ($0.80/hr):
      1) copy_relu2    (~5 min): copy 8K #16/#31 prefill vs decode diagnosis + ReLU^2 FFN sparsity
      2) gsm8k_ref     (~7 min): GSM8K n=48 greedy CoT for reference (8/8) & ref_T4_both (4/4)
      3) gsm8k_comp    (~11 min): GSM8K n=48 greedy CoT for last, 6/8+last, 6/8+last+3anc, 4/4+last
      4) speed_l4      (~7 min): growing single-graph CUDA Graph (B=1), W4A16 & sparse-ReLU^2 GEMV, Recurloop spec
      5) ouro_spec_l4  (~7 min): ByteDance/Ouro-1.4B real GPU self-speculation (transformers==4.54.1 image!)
  - 1x A100-80GB (~6 min):
      6) speed_a100    (~6 min): growing single-graph CUDA Graph (B=1 & B=4), W4A16 & sparse-ReLU^2 GEMV, Recurloop spec

All JSON outputs commit to Modal Volume `recurloop-planA-hf` under `/cache/out_t2/`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "gemini-track2-fast-infer"
CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = CODE_DIR / "out"

image_recurloop = (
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
    .add_local_dir(str(CODE_DIR), remote_path="/workspace/t2", ignore=["out", "__pycache__", "*.pyc"])
)

image_ouro = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.54.1",
        "tokenizers>=0.20.0,<0.22.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyarrow>=17.0.0",
        "safetensors>=0.4.5",
        "accelerate>=1.0.0",
    )
    .add_local_dir(str(CODE_DIR), remote_path="/workspace/t2", ignore=["out", "__pycache__", "*.pyc"])
)

hf_vol = modal.Volume.from_name("recurloop-planA-hf", create_if_missing=True)
app = modal.App(APP_NAME)


def _exec_and_commit(cmd: list[str], out_path: Path, vol_name: str) -> str:
    import os
    if out_path.exists():
        out_path.unlink()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    print("RUNNING:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace/t2", text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed (rc={proc.returncode}): {' '.join(cmd)}")
    txt = out_path.read_text(encoding="utf-8")
    vol_copy = Path(f"/cache/out_t2/{vol_name}")
    vol_copy.parent.mkdir(parents=True, exist_ok=True)
    vol_copy.write_text(txt, encoding="utf-8")
    hf_vol.commit()
    return txt


@app.function(image=image_recurloop, gpu="L4", timeout=2400, volumes={"/cache": hf_vol})
def run_qual_l4(part: str, tag: str = "v1") -> str:
    out_p = Path(f"/tmp/t2a_{part}_{tag}.json")
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_quality_and_relu2.py",
        "--part", part,
        "--n-gsm8k", "48",
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    return _exec_and_commit(cmd, out_p, f"t2a_{part}_{tag}.json")


@app.function(image=image_recurloop, gpu="L4", timeout=2400, volumes={"/cache": hf_vol})
def run_speed_l4(tag: str = "v1") -> str:
    out_p = Path(f"/tmp/t2a_speed_l4_{tag}.json")
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_fast_decoder_and_spec.py",
        "--batches", "1",
        "--run-spec",
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    return _exec_and_commit(cmd, out_p, f"t2a_speed_l4_{tag}.json")


@app.function(image=image_recurloop, gpu="A100-80GB", timeout=2400, volumes={"/cache": hf_vol})
def run_speed_a100(tag: str = "v1") -> str:
    out_p = Path(f"/tmp/t2a_speed_a100_{tag}.json")
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_fast_decoder_and_spec.py",
        "--batches", "1", "4",
        "--run-spec",
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    return _exec_and_commit(cmd, out_p, f"t2a_speed_a100_{tag}.json")


@app.function(image=image_ouro, gpu="L4", timeout=2400, volumes={"/cache": hf_vol})
def run_ouro_spec_l4(tag: str = "v1") -> str:
    out_p = Path(f"/tmp/t2a_ouro_spec_l4_{tag}.json")
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_ouro_spec.py",
        "--cache-dir", "/cache/hf_ouro",
        "--out", str(out_p),
    ]
    return _exec_and_commit(cmd, out_p, f"t2a_ouro_spec_l4_{tag}.json")


@app.function(image=image_recurloop, gpu="L4", timeout=2400, volumes={"/cache": hf_vol})
def run_gsm8k_arm_l4(arm: str, tag: str = "v2") -> str:
    out_p = Path(f"/tmp/t2a_gsm8k_{arm}_{tag}.json")
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_quality_and_relu2.py",
        "--part", "gsm8k_single",
        "--arm", arm,
        "--n-gsm8k", "48",
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    return _exec_and_commit(cmd, out_p, f"t2a_gsm8k_{arm}_{tag}.json")


@app.local_entrypoint()
def main(stage: str = "all", tag: str = "v1", detach_only: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    handles = []
    if stage in ("qual", "all"):
        handles.append((f"t2a_copy_relu2_{tag}.json", run_qual_l4.spawn("copy_relu2", tag)))
        handles.append((f"t2a_gsm8k_ref_{tag}.json", run_qual_l4.spawn("gsm8k_ref", tag)))
        handles.append((f"t2a_gsm8k_comp_{tag}.json", run_qual_l4.spawn("gsm8k_comp", tag)))
    if stage == "gsm8k_comp_split":
        for arm in ("last", "last_pre6_dec8", "last_pre6_dec8_3anc_135", "last_T4_both"):
            handles.append((f"t2a_gsm8k_{arm}_{tag}.json", run_gsm8k_arm_l4.spawn(arm, tag)))
    if stage in ("speed", "all"):
        handles.append((f"t2a_speed_l4_{tag}.json", run_speed_l4.spawn(tag)))
        handles.append((f"t2a_speed_a100_{tag}.json", run_speed_a100.spawn(tag)))
    if stage in ("ouro", "all"):
        handles.append((f"t2a_ouro_spec_l4_{tag}.json", run_ouro_spec_l4.spawn(tag)))

    if detach_only:
        print(f"Spawned {len(handles)} detached Track 2a jobs -> /cache/out_t2/:", [f for f, _ in handles], flush=True)
        return

    errors = []
    for fname, h in handles:
        try:
            content = h.get()
            target = OUT_DIR / fname
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite: {target}")
            json.loads(content)
            target.write_text(content, encoding="utf-8")
            print(f"SAVED {target} ({len(content)} bytes)", flush=True)
        except Exception as e:
            print(f"[ERROR] {fname}: {e}", flush=True)
            errors.append((fname, str(e)))
    if errors:
        raise RuntimeError(f"Failed tasks: {errors}")
