"""Modal parallel GPU launcher for Plan A' (Codex #321 §4 follow-up).

Launches 5 parallel containers:
  1) L4 24GB   : l4_e2e (real full request prefill + 128 decode, B=1 4K/8K & B=2 8K, 3anc vs 4anc vs ref_T4_both)
  2) A100-80GB : a100_profile_pre6 (CUDA kernel profile B=1/4 + A100 E2E + T_pre=6 quality)
  3) A100-80GB : qual_32w_4k (32 non-overlapping windows text + copy + same-16 copy_replaced)
  4) A100-80GB : qual_32w_8k (32 non-overlapping windows text + copy + same-16 copy_replaced)
  5) A100-80GB : freegen_16p (16 prefixes x 2 seeds L=1024 + 8 long prefixes L=4096)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "recurloop-planA-prime-gpu"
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
    .add_local_dir(str(CODE_DIR), remote_path="/workspace/planAp", ignore=["out", "__pycache__", "*.pyc"])
)

hf_vol = modal.Volume.from_name("recurloop-planA-hf", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def _run(suite: str, tag: str) -> str:
    import os
    out_path = Path(f"/tmp/planAp_{suite}_{tag}.json")
    if out_path.exists():
        out_path.unlink()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable, "-u", "/workspace/planAp/eval_planA_prime.py",
        "--model", "zgcagi/Recurloop-1.3B",
        "--dtype", "bf16",
        "--cache-dir", "/cache/hf",
        "--suite", suite,
        "--out", str(out_path),
    ]
    print("RUNNING:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace/planAp", text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed (rc={proc.returncode}): {' '.join(cmd)}")
    txt = out_path.read_text(encoding="utf-8")
    vol_copy = Path(f"/cache/out_ap/planAp_{suite}_{tag}.json")
    vol_copy.parent.mkdir(parents=True, exist_ok=True)
    vol_copy.write_text(txt, encoding="utf-8")
    hf_vol.commit()
    return txt


@app.function(gpu="L4", timeout=3000, volumes={"/cache": hf_vol})
def run_l4(suite: str, tag: str = "v1") -> str:
    return _run(suite, tag)


@app.function(gpu="A100-80GB", timeout=3000, volumes={"/cache": hf_vol})
def run_a100(suite: str, tag: str = "v1") -> str:
    return _run(suite, tag)


@app.local_entrypoint()
def main(stage: str = "all", tag: str = "v1", detach_only: bool = False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def save_new(fname: str, content: str):
        target = OUT_DIR / fname
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
        json.loads(content)
        target.write_text(content, encoding="utf-8")
        print(f"SAVED {target} ({len(content)} bytes)", flush=True)

    handles = []
    if stage in ("l4_e2e_b1", "l4", "all"):
        handles.append((f"planAp_l4_e2e_b1_{tag}.json", run_l4.spawn("l4_e2e_b1", tag)))
    if stage in ("l4_e2e_b2", "l4", "all"):
        handles.append((f"planAp_l4_e2e_b2_{tag}.json", run_l4.spawn("l4_e2e_b2", tag)))
    if stage in ("l4_cudagraph_3anc", "split_followup"):
        handles.append((f"planAp_l4_cudagraph_3anc_{tag}.json", run_l4.spawn("l4_cudagraph_3anc", tag)))
    if stage in ("a100_profile_pre6", "all"):
        handles.append((f"planAp_a100_profile_pre6_{tag}.json", run_a100.spawn("a100_profile_pre6", tag)))
    if stage in ("a100_profile_e2e_b1", "split_followup"):
        handles.append((f"planAp_a100_profile_e2e_b1_{tag}.json", run_a100.spawn("a100_profile_e2e_b1", tag)))
    if stage in ("a100_e2e_b4", "split_followup"):
        handles.append((f"planAp_a100_e2e_b4_{tag}.json", run_a100.spawn("a100_e2e_b4", tag)))
    if stage in ("a100_pre6_qual", "split_followup"):
        handles.append((f"planAp_a100_pre6_qual_{tag}.json", run_a100.spawn("a100_pre6_qual", tag)))
    if stage in ("qual_32w_4k", "all"):
        handles.append((f"planAp_qual_32w_4k_{tag}.json", run_a100.spawn("qual_32w_4k", tag)))
    if stage in ("qual_32w_8k_text", "all"):
        handles.append((f"planAp_qual_32w_8k_text_{tag}.json", run_a100.spawn("qual_32w_8k_text", tag)))
    if stage in ("qual_32w_8k_copy", "all"):
        handles.append((f"planAp_qual_32w_8k_copy_{tag}.json", run_a100.spawn("qual_32w_8k_copy", tag)))
    if stage in ("freegen_16p", "all"):
        handles.append((f"planAp_freegen_16p_{tag}.json", run_a100.spawn("freegen_16p", tag)))

    if detach_only:
        print(f"Spawned {len(handles)} detached jobs writing to /cache/out_ap/:", [f for f, _ in handles], flush=True)
        return

    errors = []
    for fname, h in handles:
        try:
            save_new(fname, h.get())
        except Exception as e:
            print(f"[ERROR] {fname}: {e}", flush=True)
            errors.append((fname, str(e)))
    if errors:
        raise RuntimeError(f"Failed tasks: {errors}")
