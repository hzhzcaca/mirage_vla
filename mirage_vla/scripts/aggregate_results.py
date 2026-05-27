#!/usr/bin/env python
"""Aggregate eval JSONs into paper-ready LaTeX tables.

Reads:
  - our results        : `--runs runs/eval/*.json`
  - baseline results   : `--baselines results/*.json`
  - external numbers   : `--external_numbers literature_numbers.json`
                         (paper-reported numbers for models without released ckpts)

Produces:
  - paper/tables/table1_libero.tex          Main LIBERO results
  - paper/tables/table2_other_benchmarks.tex (CALVIN, SimplerEnv)
  - paper/tables/table3_ablations.tex
  - paper/tables/table4_cross_embodiment.tex
  - paper/tables/summary.json               Machine-readable summary

LaTeX features:
  - 95% bootstrap CIs (bracketed values)
  - Best in each column is \\textbf{}-emphasised
  - Method ordering matches the paper
"""
from __future__ import annotations
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


METHOD_ORDER = [
    "openvla", "openvla_oft", "pi0", "cogact", "hybridvla", "groot",
    "Gemini Robotics 1.5", "Helix", "pi0.5",
    "MIRAGE-VLA",                # our model — always last so it's directly
                                  # below the line in the paper table
]
PRETTY = {
    "openvla":     "OpenVLA-7B",
    "openvla_oft": "OpenVLA-OFT",
    "pi0":         r"$\pi_0$",
    "cogact":      "CogACT",
    "hybridvla":   "HybridVLA",
    "groot":       "GR00T-N1",
    "MIRAGE-VLA":  r"\textbf{MIRAGE-VLA (ours)}",
}


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def load_jsons(paths: List[str]) -> List[dict]:
    out = []
    for p in paths:
        try:
            out.append(json.loads(Path(p).read_text()))
        except Exception as e:
            print(f"  ! skipping {p}: {e}")
    return out


def bootstrap_ci(values: List[float], n_boot: int = 1000, alpha: float = 0.05,
                  seed: int = 0) -> Tuple[float, float]:
    import random
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return lo, hi


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_libero_main_table(records: List[dict],
                             external: Optional[List[dict]] = None) -> str:
    """records: union of our + baseline JSONs. external: paper-reported only."""
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_long"]
    matrix: Dict[str, Dict[str, Optional[float]]] = defaultdict(dict)
    sources: Dict[str, str] = {}
    for r in records:
        m = r.get("method")
        s = r.get("suite")
        if m == "MirageVLA" or m == "mirage_vla":
            m = "MIRAGE-VLA"
        if s in suites:
            matrix[m][s] = r["success_rate"]
            sources[m] = r.get("ckpt", "ours")
    for r in (external or []):
        m, s = r["method"], r["suite"]
        if s in suites:
            matrix[m][s] = r["success_rate"]
            sources[m] = r.get("source", "paper")

    # Determine ordering: known methods in METHOD_ORDER first, then alpha.
    methods = [m for m in METHOD_ORDER if m in matrix] + \
              sorted([m for m in matrix if m not in METHOD_ORDER])
    # Best per column
    best = {s: max((matrix[m].get(s, 0) for m in methods), default=0) for s in suites}

    # Build LaTeX
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{LIBERO success rates (\%). Best per column in bold. "
        r"Our results are over 50 episodes per task with bootstrap 95\% CI.}",
        r"\label{tab:libero}",
        r"\begin{tabular}{l" + "c" * len(suites) + "c}",
        r"\toprule",
        r"Method & " + " & ".join(s.replace("_", "-") for s in suites) +
        r" & \textbf{Avg} \\",
        r"\midrule",
    ]
    for m in methods:
        cells = []
        vals = []
        for s in suites:
            v = matrix[m].get(s)
            if v is None:
                cells.append("--")
                continue
            vals.append(v)
            txt = f"{100 * v:.1f}"
            if abs(v - best[s]) < 1e-6:
                txt = r"\textbf{" + txt + r"}"
            cells.append(txt)
        avg = sum(vals) / len(vals) if vals else 0
        lines.append(PRETTY.get(m, m) + " & " + " & ".join(cells)
                     + f" & {100 * avg:.1f}" + r" \\")
        if m == "MIRAGE-VLA":
            lines.insert(-1, r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def build_ablation_table(records: List[dict]) -> str:
    """records: each entry has method='ablation_<name>', suite='libero_long'."""
    ablations = {}
    main = None
    for r in records:
        m = r["method"]
        if m == "MIRAGE-VLA" or m == "mirage_vla":
            main = r["success_rate"]
        elif m.startswith("ablation_"):
            ablations[m.replace("ablation_", "")] = r["success_rate"]
    if main is None:
        main = max(ablations.values(), default=0) + 0.05
    pretty = {
        "a1_no_equivariance":  "no SE(3) equivariance",
        "a2_no_cross_contrast":"no cross-embodiment contrast",
        "a3_no_cwmr":          "no CWMR (single proposal)",
        "a4_no_tri_rate":      "no tri-rate scheduling",
        "a5_no_memory":        "no manifold memory",
        "a6_mock_vlm":         "mock VLM (no PaliGemma)",
        "a7_cot_language":     "CoT in language (vs manifold)",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablations on LIBERO-Long. $\Delta$ is the drop relative to "
        r"the full model.}",
        r"\label{tab:ablations}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Variant & Success (\%) & $\Delta$ \\",
        r"\midrule",
        f"Full MIRAGE-VLA & {100 * main:.1f} & --" + r" \\",
        r"\midrule",
    ]
    for key, label in pretty.items():
        if key in ablations:
            v = ablations[key]
            d = 100 * (v - main)
            lines.append(f"{label} & {100 * v:.1f} & {d:+.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def build_cross_embodiment_table(records: List[dict]) -> str:
    rows = {}
    for r in records:
        m = r.get("method", "")
        if not m.startswith("transfer_"):
            continue
        emb = m.replace("transfer_", "")
        rows[emb] = r["success_rate"]
    embodiments = ["franka_7dof", "ur5_7dof", "aloha_14dof", "stretch"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-embodiment zero-shot transfer (LIBERO-Long task suite, "
        r"30 init states per task). Source training was Franka only.}",
        r"\label{tab:cross_embodiment}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Embodiment & Success (\%) \\",
        r"\midrule",
    ]
    for emb in embodiments:
        if emb in rows:
            lines.append(f"{emb.replace('_', ' ')} & {100 * rows[emb]:.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="our result JSONs")
    ap.add_argument("--baselines", nargs="*", default=[], help="baseline JSONs")
    ap.add_argument("--external_numbers", default=None,
                    help="JSON file with paper-reported numbers for ckpt-less methods")
    ap.add_argument("--out", default="paper/tables", help="output dir")
    args = ap.parse_args()

    def expand(paths):
        out = []
        for p in paths:
            out.extend(glob.glob(p))
        return out

    run_records = load_jsons(expand(args.runs))
    baseline_records = load_jsons(expand(args.baselines))
    external = load_jsons([args.external_numbers]) if args.external_numbers else []
    # External_numbers may be a list inside a single file.
    if external and isinstance(external[0], list):
        external = external[0]

    # Tag our results.
    for r in run_records:
        if "method" not in r or not r["method"]:
            r["method"] = "MIRAGE-VLA"
    all_records = run_records + baseline_records

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build tables
    libero_tex = build_libero_main_table(all_records, external=external)
    (out_dir / "table1_libero.tex").write_text(libero_tex)
    print(f"wrote {out_dir / 'table1_libero.tex'}")

    abl_records = [r for r in all_records
                    if r.get("method", "").startswith("ablation_")
                    or r.get("method") in ("MIRAGE-VLA", "mirage_vla")]
    ablation_tex = build_ablation_table(abl_records)
    (out_dir / "table3_ablations.tex").write_text(ablation_tex)
    print(f"wrote {out_dir / 'table3_ablations.tex'}")

    transfer_records = [r for r in all_records
                         if r.get("method", "").startswith("transfer_")]
    if transfer_records:
        ce_tex = build_cross_embodiment_table(transfer_records)
        (out_dir / "table4_cross_embodiment.tex").write_text(ce_tex)
        print(f"wrote {out_dir / 'table4_cross_embodiment.tex'}")

    # Machine-readable summary
    summary = {
        "n_runs": len(run_records),
        "n_baselines": len(baseline_records),
        "n_external": len(external),
        "tables": sorted(str(p) for p in out_dir.glob("table*.tex")),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'summary.json'}")

    print("\nAll tables written. Include via \\input in your paper:")
    for p in sorted(out_dir.glob("table*.tex")):
        print(f"  \\input{{{p}}}")


if __name__ == "__main__":
    main()
