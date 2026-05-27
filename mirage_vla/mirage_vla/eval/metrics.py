"""Evaluation metrics for MIRAGE-VLA.

Tracked per evaluation run:
  - success_rate          : episode-level success
  - mean_episode_return   : env reward sum
  - mean_episode_length   : steps to done
  - replan_rate           : average replans per episode  (S1↔S2 disagreement triggers)
  - mean_kl_s1_s2         : average disagreement signal
  - manifold_smoothness   : mean ||z_{t+1} - z_t||^2 along episode
  - per_task_success      : dict[task_str] -> success_rate
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class EpisodeRecord:
    task: str
    success: float
    episode_length: int
    episode_return: float
    n_replans: int = 0
    kl_trace: List[float] = field(default_factory=list)
    latent_trace: List[np.ndarray] = field(default_factory=list)


class EvalMetrics:
    """Accumulates per-episode records and produces a final summary dict."""

    def __init__(self):
        self.episodes: List[EpisodeRecord] = []

    def add(self, rec: EpisodeRecord) -> None:
        self.episodes.append(rec)

    def summarize(self) -> Dict[str, float]:
        if not self.episodes:
            return {"n_episodes": 0}

        success = np.array([e.success for e in self.episodes])
        ep_ret = np.array([e.episode_return for e in self.episodes])
        ep_len = np.array([e.episode_length for e in self.episodes])
        n_replans = np.array([e.n_replans for e in self.episodes])
        kl_means = np.array([np.mean(e.kl_trace) if e.kl_trace else 0.0
                             for e in self.episodes])

        smoothness = []
        for e in self.episodes:
            if len(e.latent_trace) < 2:
                continue
            diffs = np.diff(np.stack(e.latent_trace), axis=0)
            smoothness.append(float(np.mean(diffs ** 2)))
        smoothness = np.mean(smoothness) if smoothness else 0.0

        # Per-task breakdown
        per_task: Dict[str, List[float]] = defaultdict(list)
        for e in self.episodes:
            per_task[e.task].append(e.success)
        per_task_success = {k: float(np.mean(v)) for k, v in per_task.items()}

        return {
            "n_episodes": len(self.episodes),
            "success_rate": float(success.mean()),
            "success_rate_std": float(success.std()),
            "mean_episode_return": float(ep_ret.mean()),
            "mean_episode_length": float(ep_len.mean()),
            "replan_rate": float(n_replans.mean()),
            "mean_kl_s1_s2": float(kl_means.mean()),
            "manifold_smoothness": float(smoothness),
            "per_task_success": per_task_success,
        }

    def pretty_print(self) -> str:
        s = self.summarize()
        lines = [
            f"==== Eval summary over {s.get('n_episodes', 0)} episodes ====",
            f"  success_rate         {s.get('success_rate', 0):.3f} ± {s.get('success_rate_std', 0):.3f}",
            f"  mean_episode_return  {s.get('mean_episode_return', 0):.3f}",
            f"  mean_episode_length  {s.get('mean_episode_length', 0):.1f}",
            f"  replan_rate          {s.get('replan_rate', 0):.2f} per episode",
            f"  mean_kl_s1_s2        {s.get('mean_kl_s1_s2', 0):.3f}",
            f"  manifold_smoothness  {s.get('manifold_smoothness', 0):.4f}",
            "  per task:",
        ]
        for task, sr in s.get("per_task_success", {}).items():
            lines.append(f"    {task[:50]:50s} {sr:.3f}")
        return "\n".join(lines)


def bootstrap_confidence_interval(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Bootstrap CI for success rate. Useful when reporting on small benchmarks."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    means = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means.append(values[idx].mean())
    means = np.sort(np.array(means))
    lo = means[int(alpha / 2 * n_bootstrap)]
    hi = means[int((1 - alpha / 2) * n_bootstrap)]
    return float(lo), float(hi)
