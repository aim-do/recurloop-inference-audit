"""Quick 90-second L4 Modal runner for exp2a_verify_growing_parity.py."""
from __future__ import annotations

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
app = modal.App("gemini-track2-parity-check")


@app.function(image=image_recurloop, gpu="L4", timeout=600, volumes={"/cache": hf_vol})
def run_parity_l4(tag: str = "v1") -> str:
    import os
    out_p = Path(f"/tmp/t2a_growing_parity_check_{tag}.json")
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, "-u", "/workspace/t2/exp2a_verify_growing_parity.py",
        "--cache-dir", "/cache/hf",
        "--out", str(out_p),
    ]
    proc = subprocess.run(cmd, cwd="/workspace/t2", text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed rc={proc.returncode}")
    txt = out_p.read_text(encoding="utf-8")
    vol_copy = Path(f"/cache/out_t2/t2a_growing_parity_check_{tag}.json")
    vol_copy.parent.mkdir(parents=True, exist_ok=True)
    vol_copy.write_text(txt, encoding="utf-8")
    hf_vol.commit()
    return txt


@app.local_entrypoint()
def main(tag: str = "v1"):
    txt = run_parity_l4.remote(tag)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"t2a_growing_parity_check_{tag}.json"
    p.write_text(txt, encoding="utf-8")
    print(f"WROTE {p}")
