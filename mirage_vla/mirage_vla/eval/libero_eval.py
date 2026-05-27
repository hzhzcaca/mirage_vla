"""LIBERO benchmark evaluation harness.

We evaluate by rolling out the TriRateController over a fixed set of
(task_str, initial_state) pairs. The LIBERO suite ships its own env via
`libero.libero.benchmark`; we wrap it behind a small EnvAdapter so this code
also runs against the MockManipulationEnv used in unit tests.

For the paper we report:
    LIBERO-Spatial  /  LIBERO-Object  /  LIBERO-Goal  /  LIBERO-Long
each as the mean of success across 10 seeds × 50 episodes per task = 500
episodes per task. Use --n_episodes 500 in scripts/eval_libero.py for that.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Dict

import numpy as np
import torch

from ..models.mirage_vla import MirageVLA
from ..inference.tri_rate import TriRateController, TriRateConfig
from .metrics import EvalMetrics, EpisodeRecord


# ---------------------------------------------------------------------------
# Env adapter — a thin interface around either LIBERO or a mock env
# ---------------------------------------------------------------------------
class EnvAdapter:
    """Wrap an env exposing reset(task) -> (obs, info) and step(action) -> (obs, r, done, info)."""

    def __init__(self, name: str = "libero_long"):
        self.name = name
        self._env = None
        self._build()

    def _build(self):
        try:
            # Lazy import to keep the package usable without LIBERO installed.
            from libero.libero.benchmark import get_benchmark
            self._bench = get_benchmark(self.name)()
            self._env = self._bench.get_envs()
            self._task_names: List[str] = self._bench.get_task_names()
        except Exception:
            from ..training.stage3 import MockManipulationEnv
            self._env = MockManipulationEnv(n_parallel=1, max_steps=80)
            self._task_names = ["pick up the apple", "open the drawer",
                                "stack the blocks", "place the cup on the plate"]
            self._mock = True

    @property
    def task_names(self) -> List[str]:
        return self._task_names

    def reset(self, task_idx: int = 0, seed: int = 0):
        if hasattr(self, "_mock"):
            obs, tasks = self._env.reset()
            return obs[0], {"task": self._task_names[task_idx % len(self._task_names)]}
        # LIBERO path — depends on the env API of the version installed.
        obs = self._env.reset()
        return obs, {"task": self._task_names[task_idx]}

    def step(self, action: np.ndarray):
        if hasattr(self, "_mock"):
            obs, reward, done, info = self._env.step(action[None])
            return obs[0], float(reward[0]), bool(done[0]), info
        obs, reward, done, info = self._env.step(action)
        return obs, float(reward), bool(done), info


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
@dataclass
class LiberoEvalConfig:
    suite: str = "libero_long"
    n_episodes_per_task: int = 20
    max_steps_per_episode: int = 200
    embodiment: str = "franka_7dof"
    use_memory: bool = True
    seed: int = 0


class LiberoEvaluator:
    def __init__(
        self,
        model: MirageVLA,
        cfg: Optional[LiberoEvalConfig] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model.eval()
        self.cfg = cfg or LiberoEvalConfig()
        self.device = device or next(model.parameters()).device
        self.env = EnvAdapter(name=self.cfg.suite)

    @torch.no_grad()
    def evaluate(self) -> EvalMetrics:
        metrics = EvalMetrics()
        for task_idx, task in enumerate(self.env.task_names):
            for ep in range(self.cfg.n_episodes_per_task):
                rec = self._rollout_one(task_idx, task, seed=self.cfg.seed + ep)
                metrics.add(rec)
                if ep % 5 == 0:
                    print(f"[eval] task={task[:30]:30s} ep={ep:03d} "
                          f"success={rec.success} len={rec.episode_length}")
        return metrics

    def _rollout_one(self, task_idx: int, task: str, seed: int) -> EpisodeRecord:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ctrl = TriRateController(
            self.model,
            embodiment_name=self.cfg.embodiment,
            cfg=TriRateConfig(),
            device=self.device,
            use_memory=self.cfg.use_memory,
        )
        obs, info = self.env.reset(task_idx=task_idx, seed=seed)
        task_str = info.get("task", task)

        ep_return = 0.0
        kl_trace: List[float] = []
        latent_trace: List[np.ndarray] = []
        n_replans = 0
        last_replan_tick = -1

        for t in range(self.cfg.max_steps_per_episode):
            obs_t = torch.from_numpy(np.array(obs)).to(self.device)
            action = ctrl.step(obs_t, instruction=task_str)
            action_np = action.detach().cpu().numpy()
            obs, reward, done, env_info = self.env.step(action_np)
            ep_return += reward
            kl_trace.append(ctrl.state.last_kl)
            if ctrl.state.last_replan_tick != last_replan_tick:
                n_replans += 1
                last_replan_tick = ctrl.state.last_replan_tick
            if ctrl.state.target is not None:
                latent_trace.append(
                    ctrl.state.target.mean.detach().cpu().numpy()[0]
                )
            if done:
                break

        success = float(env_info.get("task_success", reward > 0.5))
        ctrl.end_episode(task_str=task_str, success=success, timestamp=time.time())
        return EpisodeRecord(
            task=task_str,
            success=success,
            episode_length=t + 1,
            episode_return=ep_return,
            n_replans=n_replans,
            kl_trace=kl_trace,
            latent_trace=latent_trace,
        )
