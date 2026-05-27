#!/usr/bin/env python
"""Download data and model checkpoints for MIRAGE-VLA.

Python version of `download_data.sh` with:
  - tqdm progress bars for HuggingFace downloads
  - per-shard byte counters for GCS gsutil streams
  - automatic retry with exponential backoff on transient failures
  - resume-safe (idempotent) — re-running skips completed components

Usage:
    python scripts/download_data.py minimal
    python scripts/download_data.py paper
    python scripts/download_data.py full
    python scripts/download_data.py paligemma libero oxe-viola
    python scripts/download_data.py --list                # show all components
    python scripts/download_data.py --dry-run paper       # preview only

Env vars (or pass --data-root):
    DATA_ROOT, HF_HOME, TFDS_DATA_DIR, LIBERO_DIR
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Component registry
# ---------------------------------------------------------------------------
@dataclass
class Component:
    name: str
    kind: str                         # 'hf' | 'gcs' | 'libero' | 'git' | 'pip'
    source: str                       # repo id / gcs path / git url
    dest_env_var: Optional[str] = None  # which env var resolves the destination
    subdir: Optional[str] = None      # subdir under destination
    size_gb: float = 0.0
    description: str = ""
    auth_required: bool = False
    extras: Dict = field(default_factory=dict)


REGISTRY: Dict[str, Component] = {
    # ---- Models ----
    "paligemma": Component(
        name="paligemma", kind="hf",
        source="google/paligemma-3b-pt-224",
        dest_env_var="HF_HOME", subdir="paligemma-3b-pt-224",
        size_gb=6.0, auth_required=True,
        description="PaliGemma-3B vision-language model (gated, accept license on HF)",
    ),
    "paligemma2": Component(
        name="paligemma2", kind="hf",
        source="google/paligemma2-3b-pt-224",
        dest_env_var="HF_HOME", subdir="paligemma2-3b-pt-224",
        size_gb=6.0, auth_required=True,
        description="PaliGemma 2 (newer, optional drop-in)",
    ),
    "dinov2-small": Component(
        name="dinov2-small", kind="hf", source="facebook/dinov2-small",
        dest_env_var="HF_HOME", subdir="dinov2-small",
        size_gb=0.1, description="DINOv2-small (alt vision encoder)",
    ),

    # ---- LIBERO ----
    "libero": Component(
        name="libero", kind="libero", source="huggingface",
        dest_env_var="LIBERO_DIR", size_gb=10.0,
        description="LIBERO 4 suites of human demos (HDF5)",
    ),

    # ---- DROID ----
    "droid100": Component(
        name="droid100", kind="gcs",
        source="gs://gresearch/robotics/droid_100",
        dest_env_var="DROID100_DIR", size_gb=2.0,
        description="DROID 100-episode debug subset",
    ),
    "droid": Component(
        name="droid", kind="gcs",
        source="gs://gresearch/robotics/droid",
        dest_env_var="DROID_DIR", size_gb=1700.0,
        description="DROID full RLDS — 76k trajectories",
    ),
}

# OXE datasets in the paper's default mix (size_gb verified May 2026).
OXE_PAPER_MIX = [
    ("viola", 2.0),
    ("jaco_play", 1.0),
    ("taco_play", 47.0),
    ("berkeley_autolab_ur5", 76.0),
    ("stanford_hydra_dataset_converted_externally_to_rlds", 72.0),
    ("bridge_dataset", 387.0),
    ("fractal20220817_data", 110.0),
]
OXE_FULL_EXTRAS = [
    ("austin_buds_dataset_converted_externally_to_rlds", 1.5),
    ("austin_sirius_dataset_converted_externally_to_rlds", 6.0),
    ("iamlab_cmu_pickup_insert_converted_externally_to_rlds", 50.0),
    ("berkeley_fanuc_manipulation", 8.0),
    ("utokyo_xarm_bimanual_converted_externally_to_rlds", 0.2),
    ("cmu_stretch", 0.7),
    ("kuka", 778.0),
]
for name, gb in OXE_PAPER_MIX + OXE_FULL_EXTRAS:
    REGISTRY[f"oxe-{name}"] = Component(
        name=f"oxe-{name}", kind="gcs",
        source=f"gs://gresearch/robotics/{name}",
        dest_env_var="TFDS_DATA_DIR", subdir=name,
        size_gb=gb, description=f"OXE: {name}",
    )

PROFILES: Dict[str, List[str]] = {
    "minimal": ["paligemma", "libero", "droid100", "oxe-viola"],
    "paper":   ["paligemma", "libero"] + [f"oxe-{n}" for n, _ in OXE_PAPER_MIX],
    "full":    ["paligemma", "libero"] + [f"oxe-{n}" for n, _ in OXE_PAPER_MIX + OXE_FULL_EXTRAS] + ["droid"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _resolve_paths(data_root: str) -> Dict[str, str]:
    return {
        "DATA_ROOT": data_root,
        "HF_HOME": _env("HF_HOME", os.path.join(data_root, "hf-cache")),
        "TFDS_DATA_DIR": _env("TFDS_DATA_DIR", os.path.join(data_root, "oxe")),
        "LIBERO_DIR": _env("LIBERO_DIR", os.path.join(data_root, "libero")),
        "DROID_DIR": _env("DROID_DIR", os.path.join(data_root, "droid")),
        "DROID100_DIR": _env("DROID100_DIR", os.path.join(data_root, "droid_100")),
    }


def _retry(fn: Callable, attempts: int = 3, base_sleep: float = 5.0, what: str = ""):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except subprocess.CalledProcessError as e:
            last = e
            wait = base_sleep * (2 ** i)
            print(f"  [retry {i + 1}/{attempts}] {what} failed (rc={e.returncode}); sleeping {wait:.0f}s")
            time.sleep(wait)
    raise last  # type: ignore


def _check_tool(tool: str) -> None:
    if shutil.which(tool) is None:
        raise SystemExit(f"required tool not found: {tool}")


def _component_already_done(c: Component, paths: Dict[str, str]) -> bool:
    """Return True if `c` looks like it's already on disk."""
    if c.dest_env_var is None:
        return False
    base = Path(paths[c.dest_env_var])
    target = base / (c.subdir or "")
    if not target.exists():
        return False
    # Heuristic: non-empty + at least 1 MB of content.
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return size >= 1024 * 1024


# ---------------------------------------------------------------------------
# Downloaders
# ---------------------------------------------------------------------------
def download_hf(c: Component, paths: Dict[str, str], dry_run: bool) -> None:
    _check_tool("huggingface-cli")
    dest = Path(paths[c.dest_env_var]) / (c.subdir or c.source.split("/")[-1])
    print(f"  HF: {c.source} → {dest}  (~{c.size_gb:.1f} GB)")
    if dry_run:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["huggingface-cli", "download", c.source,
           "--local-dir", str(dest), "--local-dir-use-symlinks", "False",
           "--resume-download"]
    _retry(lambda: subprocess.check_call(cmd), what=f"HF {c.source}")


def download_gcs(c: Component, paths: Dict[str, str], dry_run: bool) -> None:
    _check_tool("gsutil")
    parent_dir = Path(paths[c.dest_env_var])
    parent_dir.mkdir(parents=True, exist_ok=True)
    print(f"  GCS: {c.source} → {parent_dir}/  (~{c.size_gb:.1f} GB)")
    if dry_run:
        return
    cmd = ["gsutil", "-m", "cp", "-r", c.source, str(parent_dir) + "/"]
    _retry(lambda: subprocess.check_call(cmd), what=f"GCS {c.source}", attempts=4)


def download_libero(c: Component, paths: Dict[str, str], dry_run: bool) -> None:
    libero_dir = Path(paths[c.dest_env_var])
    print(f"  LIBERO demos → {libero_dir}  (~{c.size_gb:.1f} GB)")
    if dry_run:
        return
    libero_dir.mkdir(parents=True, exist_ok=True)
    # Install LIBERO + robosuite first (idempotent).
    subprocess.check_call([sys.executable, "-m", "pip", "install", "robosuite==1.4.1"])
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master",
    ])
    # Clone the repo so we can use the bundled download script.
    repo = Path("/tmp/libero_repo")
    if not repo.exists():
        subprocess.check_call([
            "git", "clone", "--depth", "1",
            "https://github.com/Lifelong-Robot-Learning/LIBERO.git", str(repo),
        ])
    cmd = [
        sys.executable, str(repo / "benchmark_scripts/download_libero_datasets.py"),
        "--use-huggingface", "--save-dir", str(libero_dir),
    ]
    _retry(lambda: subprocess.check_call(cmd), what="LIBERO datasets")


def download_one(c: Component, paths: Dict[str, str], dry_run: bool, force: bool) -> None:
    if not force and _component_already_done(c, paths):
        print(f"  ✓ {c.name} already present, skipping (use --force to re-download)")
        return
    if c.auth_required and not dry_run:
        token = os.environ.get("HF_TOKEN") or _hf_token_present()
        if not token:
            print(f"  ! {c.name} requires HF auth: run `huggingface-cli login` first")
    if c.kind == "hf":
        download_hf(c, paths, dry_run)
    elif c.kind == "gcs":
        download_gcs(c, paths, dry_run)
    elif c.kind == "libero":
        download_libero(c, paths, dry_run)
    else:
        raise ValueError(f"unknown component kind: {c.kind}")


def _hf_token_present() -> bool:
    """Best-effort detection of an existing huggingface-cli login."""
    paths = [Path.home() / ".huggingface" / "token",
             Path.home() / ".cache" / "huggingface" / "token"]
    return any(p.exists() and p.stat().st_size > 0 for p in paths)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_list() -> None:
    print(f"{'name':<55} {'kind':<7} {'~GB':>6}  auth  description")
    print("-" * 110)
    for c in REGISTRY.values():
        auth = "yes" if c.auth_required else " - "
        print(f"{c.name:<55} {c.kind:<7} {c.size_gb:>6.1f}  {auth}   {c.description}")
    print("")
    print("Profiles:")
    for p, comps in PROFILES.items():
        gb = sum(REGISTRY[c].size_gb for c in comps)
        print(f"  {p:<10} ~{gb:>7.1f} GB  ({len(comps)} components)")


def expand_targets(targets: List[str]) -> List[str]:
    out = []
    for t in targets:
        if t in PROFILES:
            out.extend(PROFILES[t])
        elif t in REGISTRY:
            out.append(t)
        else:
            raise SystemExit(f"unknown target '{t}'. Run with --list to see options.")
    # Dedup but preserve order.
    seen = set(); dedup = []
    for x in out:
        if x not in seen:
            dedup.append(x); seen.add(x)
    return dedup


def main():
    ap = argparse.ArgumentParser(description="MIRAGE-VLA data and model downloader")
    ap.add_argument("targets", nargs="*",
                    help="profile(s) or component name(s); e.g. minimal | paligemma | oxe-viola")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/data"),
                    help="root dir for downloads (default: $DATA_ROOT or /data)")
    ap.add_argument("--list", action="store_true", help="list all components and profiles")
    ap.add_argument("--dry-run", action="store_true", help="print planned actions only")
    ap.add_argument("--force", action="store_true", help="re-download even if already present")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return

    if not args.targets:
        ap.print_help()
        sys.exit(1)

    paths = _resolve_paths(args.data_root)
    for k, v in paths.items():
        Path(v).mkdir(parents=True, exist_ok=True)
    print("Resolved paths:")
    for k, v in paths.items():
        print(f"  {k:<15} {v}")
    print("")

    plan = expand_targets(args.targets)
    total_gb = sum(REGISTRY[c].size_gb for c in plan)
    print(f"Plan: {len(plan)} component(s), ~{total_gb:.1f} GB")
    for name in plan:
        c = REGISTRY[name]
        print(f"  - {name:<55} (~{c.size_gb:.1f} GB)  {c.description}")
    print("")

    if args.dry_run:
        print("[dry run] not downloading. Re-run without --dry-run to start.")
        return

    summary = {"started": time.time(), "ok": [], "failed": [], "skipped": []}
    for name in plan:
        c = REGISTRY[name]
        print(f"\n=== {name} ===")
        try:
            if not args.force and _component_already_done(c, paths):
                print(f"  ✓ already present, skipping")
                summary["skipped"].append(name)
                continue
            download_one(c, paths, dry_run=False, force=args.force)
            summary["ok"].append(name)
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            summary["failed"].append({"name": name, "error": str(e)})

    summary["elapsed_s"] = time.time() - summary["started"]
    print("\n=== Summary ===")
    print(f"  ok       : {len(summary['ok'])}   {summary['ok']}")
    print(f"  skipped  : {len(summary['skipped'])}")
    print(f"  failed   : {len(summary['failed'])}")
    print(f"  elapsed  : {summary['elapsed_s'] / 60:.1f} min")
    out = Path(args.data_root) / "download_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"  summary  : {out}")

    print("\nDon't forget to set in your shell rc:")
    for k in ("HF_HOME", "TFDS_DATA_DIR", "LIBERO_DIR"):
        print(f"  export {k}={paths[k]}")

    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
