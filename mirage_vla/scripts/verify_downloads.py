#!/usr/bin/env python
"""Verify that downloaded data + models are actually usable.

Runs 5 progressive checks and prints a clean pass/fail summary:

  1. Env vars set + directories exist on disk
  2. PaliGemma loads from cache (HF gate accepted, weights complete)
  3. OXE TFDS dataset discoverable + first episode reads without error
  4. LIBERO env imports + a task suite is iterable
  5. End-to-end MIRAGE-VLA forward pass with mock VLM (no GPU needed)

Usage:
    python scripts/verify_downloads.py
    python scripts/verify_downloads.py --check oxe         # single check
    python scripts/verify_downloads.py --full              # also run pytest
"""
from __future__ import annotations
import argparse
import importlib
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple


# ---------------------------------------------------------------------------
# Small printing helpers
# ---------------------------------------------------------------------------
G = "\033[32m"; R = "\033[31m"; Y = "\033[33m"; C = "\033[36m"; B = "\033[1m"; X = "\033[0m"


def hdr(msg: str) -> None:
    print(f"\n{B}{C}── {msg} ──{X}")


def ok(msg: str) -> None:
    print(f"  {G}✓{X} {msg}")


def fail(msg: str) -> None:
    print(f"  {R}✗{X} {msg}")


def info(msg: str) -> None:
    print(f"  {Y}·{X} {msg}")


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------
def check_env() -> bool:
    hdr("[1/5] Environment and paths")
    all_good = True
    required = ["HF_HOME", "TFDS_DATA_DIR", "LIBERO_DATA_DIR"]
    for k in required:
        v = os.environ.get(k)
        if not v:
            fail(f"{k} is unset")
            all_good = False
        elif not Path(v).exists():
            fail(f"{k}={v} (path does not exist)")
            all_good = False
        else:
            size_mb = sum(
                f.stat().st_size for f in Path(v).rglob("*") if f.is_file()
            ) / 1024 / 1024
            ok(f"{k}={v}  ({size_mb / 1024:.1f} GB on disk)")
    if not os.environ.get("MUJOCO_GL"):
        info("MUJOCO_GL is unset — set to 'egl' for headless LIBERO sim rollouts")
    return all_good


def check_paligemma() -> bool:
    hdr("[2/5] PaliGemma weights")
    try:
        from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    except ImportError as e:
        fail(f"transformers not installed: {e}")
        return False
    model_id = "google/paligemma-3b-pt-224"
    try:
        info(f"loading processor from {model_id} ...")
        _ = PaliGemmaProcessor.from_pretrained(model_id)
        ok("processor loaded")
    except Exception as e:
        fail(f"processor load failed: {e}")
        info("  → likely cause: HF license not accepted. Visit "
             "https://huggingface.co/google/paligemma-3b-pt-224 and click 'Acknowledge license',"
             " then run `huggingface-cli login`.")
        return False
    try:
        info(f"loading model weights (this can take ~1 min the first time) ...")
        import torch
        m = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
        )
        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        ok(f"model loaded: {params_m:.0f}M parameters")
        del m
        return True
    except Exception as e:
        fail(f"model load failed: {e}")
        return False


def check_oxe() -> bool:
    hdr("[3/5] OXE / TFDS data")
    data_dir = os.environ.get("TFDS_DATA_DIR")
    if not data_dir or not Path(data_dir).exists():
        fail("TFDS_DATA_DIR not set or missing")
        return False
    try:
        import tensorflow as tf
        import tensorflow_datasets as tfds
        tf.config.set_visible_devices([], "GPU")
    except ImportError as e:
        fail(f"tensorflow / tfds not installed: {e}  (pip install -e '.[oxe]')")
        return False
    found = sorted(d.name for d in Path(data_dir).iterdir() if d.is_dir())
    if not found:
        fail(f"no datasets in {data_dir}")
        return False
    info(f"found {len(found)} dataset folder(s) in {data_dir}:  {', '.join(found[:5])}{'...' if len(found) > 5 else ''}")
    # Try to actually read a small one.
    target = None
    for candidate in ("viola", "jaco_play", "austin_buds_dataset_converted_externally_to_rlds"):
        if candidate in found:
            target = candidate
            break
    if target is None:
        target = found[0]
    info(f"reading first episode of '{target}' ...")
    try:
        builder = tfds.builder(target, data_dir=data_dir)
        ds = builder.as_dataset(split="train").take(1)
        for ep in ds:
            steps = list(ep["steps"])
            ok(f"episode has {len(steps)} steps; obs keys = "
               f"{list(steps[0]['observation'].keys())[:4]}")
        return True
    except Exception as e:
        fail(f"failed to read TFDS episode: {e}")
        return False


def check_libero() -> bool:
    hdr("[4/5] LIBERO env + demonstrations")
    try:
        from libero.libero import benchmark, get_libero_path
    except ImportError as e:
        fail(f"libero not installed: {e}  "
             f"(pip install 'git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master')")
        return False
    suites = benchmark.get_benchmark_dict()
    ok(f"suites available: {list(suites.keys())}")
    # Pick one suite and read task 0.
    suite_name = "libero_object"
    suite = suites[suite_name]()
    ntasks = suite.n_tasks
    task = suite.get_task(0)
    init_states = suite.get_task_init_states(0)
    info(f"  → {suite_name}: {ntasks} tasks, task[0]='{task.language}', "
         f"{len(init_states)} init states")
    # Check demonstration HDF5 is on disk.
    libero_data = os.environ.get("LIBERO_DATA_DIR")
    if not libero_data:
        fail("LIBERO_DATA_DIR not set")
        return False
    demo_dir = Path(libero_data) / suite_name
    if not demo_dir.exists():
        fail(f"demonstration dir missing: {demo_dir}")
        info("  → run `scripts/download_data.py libero` to fetch demos")
        return False
    hdf5s = list(demo_dir.glob("*.hdf5"))
    if not hdf5s:
        fail(f"no HDF5 demos in {demo_dir}")
        return False
    ok(f"found {len(hdf5s)} demo files in {demo_dir}")
    return True


def check_end_to_end() -> bool:
    hdr("[5/5] End-to-end mock forward pass (no GPU needed)")
    try:
        import torch
        from omegaconf import OmegaConf
        from mirage_vla.models.mirage_vla import MirageVLA
        cfg = OmegaConf.create({
            "lam": {"chunk_len": 8, "latent_dim": 32, "hidden_dim": 128,
                    "n_layers": 2, "n_heads": 4, "flow_n_steps": 5, "dropout": 0.0},
            "world_model": {"hidden_dim": 128, "n_layers": 2, "rollout_horizon": 8,
                             "critic_hidden": 64, "obs_latent_dim": 256, "action_latent_dim": 32},
            "decoders": {"embodiments": [
                {"name": "franka_7dof", "action_dim": 7},
                {"name": "aloha_14dof", "action_dim": 14},
            ]},
            "vlm": {"type": "mock", "hidden_dim": 128, "n_layers": 2, "n_heads": 4},
            "s2": {"rollout_K": 3, "rollout_H": 8, "target_region_dim": 64, "temperature": 1.0},
            "s1": {"guidance_scale": 2.0, "noise_floor": 0.05},
            "s0": {"residual_scale": 0.1, "hidden_dim": 128},
        })
        m = MirageVLA(cfg)
        img = torch.rand(2, 3, 224, 224)
        out = m.plan(img, ["pick up the cup", "open the drawer"])
        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        ok(f"forward pass OK: {n_params:.1f}M params, latent_traj={tuple(out['latent_traj'].shape)}")
        return True
    except Exception as e:
        fail(f"end-to-end mock pass failed: {e}")
        traceback.print_exc()
        return False


CHECKS = {
    "env":       check_env,
    "paligemma": check_paligemma,
    "oxe":       check_oxe,
    "libero":    check_libero,
    "e2e":       check_end_to_end,
}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=list(CHECKS), default=None,
                    help="run a single check (default: all)")
    ap.add_argument("--full", action="store_true", help="also run pytest tests/")
    args = ap.parse_args()

    print(f"{B}MIRAGE-VLA download verification{X}")
    to_run = [args.check] if args.check else list(CHECKS)
    results: List[Tuple[str, bool, float]] = []
    for k in to_run:
        t0 = time.time()
        try:
            passed = CHECKS[k]()
        except Exception as e:
            traceback.print_exc()
            passed = False
        results.append((k, passed, time.time() - t0))

    if args.full:
        hdr("[bonus] pytest tests/")
        try:
            subprocess.check_call([sys.executable, "-m", "pytest", "tests/", "-q"])
            results.append(("pytest", True, 0.0))
        except Exception:
            results.append(("pytest", False, 0.0))

    hdr("Summary")
    total_ok = sum(1 for _, p, _ in results if p)
    for name, passed, dt in results:
        symbol = f"{G}PASS{X}" if passed else f"{R}FAIL{X}"
        print(f"  [{symbol}]  {name:<12}  ({dt:.1f}s)")
    print()
    if total_ok == len(results):
        print(f"  {G}{B}All {len(results)} checks passed.{X}  You are ready to train.")
        sys.exit(0)
    else:
        print(f"  {R}{B}{len(results) - total_ok}/{len(results)} checks failed.{X}  "
              f"Resolve the failures above before launching Stage-1.")
        sys.exit(1)


if __name__ == "__main__":
    main()
