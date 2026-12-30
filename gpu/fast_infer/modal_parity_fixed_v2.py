"""Parallel L4 (B=1) + A100 (B=1, B=4) verification of fixed growing single-graph CUDA Graph decoder (~2.5 min)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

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

hf_vol = modal.Volume.from_name("recurloop-planA-hf", create_if_missing=True)
app = modal.App("gemini-track2-parity-fixed-v2")


def _run(batches: list[str], out_name: str) -> str:
    out_p = Path(f"/tmp/{out_name}")
    if out_p.exists():
        out_p.unlink()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_verify_growing_parity_v2.py",
        "--batches", *batches,
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    proc = subprocess.run(cmd, cwd="/workspace/t2", env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed rc={proc.returncode}")
    txt = out_p.read_text(encoding="utf-8")
    vol_p = Path(f"/cache/out_t2/{out_name}")
    vol_p.parent.mkdir(parents=True, exist_ok=True)
    vol_p.write_text(txt, encoding="utf-8")
    hf_vol.commit()
    return txt


@app.function(image=image_recurloop, gpu="L4", timeout=900, volumes={"/cache": hf_vol})
def run_fixed_l4(tag: str = "v2") -> str:
    return _run(["1"], f"t2a_growing_fixed_l4_{tag}.json")


@app.function(image=image_recurloop, gpu="A100-80GB", timeout=900, volumes={"/cache": hf_vol})
def run_fixed_a100(tag: str = "v2") -> str:
    return _run(["1", "4"], f"t2a_growing_fixed_a100_{tag}.json")


@app.local_entrypoint()
def main(tag: str = "v2"):
    h_l4 = run_fixed_l4.spawn(tag)
    h_a100 = run_fixed_a100.spawn(tag)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, h in [(f"t2a_growing_fixed_l4_{tag}.json", h_l4), (f"t2a_growing_fixed_a100_{tag}.json", h_a100)]:
        txt = h.get()
        p = OUT_DIR / name
        p.write_text(txt, encoding="utf-8")
        print(f"WROTE {p}")
