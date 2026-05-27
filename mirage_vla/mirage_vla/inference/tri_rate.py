"""Tri-rate asynchronous control loop — contribution C3.

This is the single most important runtime file in the repo. It implements the
S0/S1/S2 scheduling described in the paper:

    S0 (reactor)     : 200 Hz, every tick.
    S1 (planner)     : 20 Hz, every T_s1 / dt ticks; resamples a chunk on M.
    S2 (strategist)  : 2 Hz, every T_s2 / dt ticks OR when KL(S1‖S2) > τ.

The implementation is *not* literal multithreading. We use a deterministic
scheduler that, at each control tick, decides which systems run based on a
phase counter and a replan flag. This is the same approach used by Helix and
GR00T-N1 internal loops — easier to debug and equivalent to async wall-clock
when GPU latency is small compared to the slowest cycle.

Usage
-----
    ctrl = TriRateController(model, embodiment_name="franka_7dof")
    for step in range(N):
        obs = env.observe()
        a = ctrl.step(obs, instruction="pick the apple")
        env.step(a)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List

import torch

from ..models.mirage_vla import MirageVLA
from ..models.s2_strategist import TargetRegion


@dataclass
class TriRateConfig:
    dt: float = 0.005             # 200 Hz base rate
    T_s1: float = 0.05            # 20 Hz
    T_s2: float = 0.5             # 2 Hz
    kl_replan_threshold: float = 0.5
    chunk_len: int = 16           # how many native actions S1 caches per call


@dataclass
class TriRateState:
    tick: int = 0
    target: Optional[TargetRegion] = None
    latent_traj: Optional[torch.Tensor] = None        # (B, H, d)
    action_buffer: List[torch.Tensor] = field(default_factory=list)  # native actions ready to emit
    task_emb: Optional[torch.Tensor] = None
    last_replan_tick: int = 0
    last_kl: float = 0.0


class TriRateController:
    def __init__(
        self,
        model: MirageVLA,
        embodiment_name: str,
        cfg: Optional[TriRateConfig] = None,
        device: Optional[torch.device] = None,
        use_memory: bool = True,
    ):
        self.model = model
        self.embodiment_name = embodiment_name
        self.cfg = cfg or TriRateConfig()
        self.device = device or next(model.parameters()).device
        self.use_memory = use_memory
        self.state = TriRateState()
        self.emb_id_tensor = torch.tensor(
            [model.embodiment_bank.name_to_id[embodiment_name]],
            device=self.device, dtype=torch.long
        )

    # -----------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------
    def _ticks_per(self, T: float) -> int:
        return max(1, int(round(T / self.cfg.dt)))

    def _need_s2(self) -> bool:
        steps_since = self.state.tick - self.state.last_replan_tick
        return (
            steps_since >= self._ticks_per(self.cfg.T_s2)
            or self.state.target is None
            or self.state.last_kl > self.cfg.kl_replan_threshold
        )

    def _need_s1(self) -> bool:
        return (
            len(self.state.action_buffer) == 0
            or self.state.tick % self._ticks_per(self.cfg.T_s1) == 0
        )

    # -----------------------------------------------------------
    # Step
    # -----------------------------------------------------------
    @torch.no_grad()
    def step(self, observation: torch.Tensor, instruction: str) -> torch.Tensor:
        """Single 5 ms tick. Returns one native action (A,)."""
        obs = observation
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        obs = obs.to(self.device)

        if self._need_s2():
            self._run_s2(obs, instruction)
            self.state.last_replan_tick = self.state.tick
        if self._need_s1():
            self._run_s1(obs)
        if not self.state.action_buffer:
            # Safety fallback: zero-action.
            action = torch.zeros(7, device=self.device)
        else:
            action = self.state.action_buffer.pop(0)

        self.state.tick += 1
        return action

    def _run_s2(self, obs: torch.Tensor, instruction: str):
        memory_prior = None
        if self.use_memory and len(self.model.memory) > 0:
            # Warm query using last target mean if any, else a zero vector.
            q = (self.state.target.mean if self.state.target is not None
                 else torch.zeros(1, self.model.lam.latent_dim, device=self.device))
            mp = self.model.memory.aggregate_prior(q, k=3)
            if mp is not None:
                memory_prior = TargetRegion(mean=mp[0], logvar=mp[1])
        target, _, task_emb, _ = self.model.s2(obs, [instruction], memory_prior=memory_prior)
        self.state.target = target
        self.state.task_emb = task_emb

    def _run_s1(self, obs: torch.Tensor):
        assert self.state.target is not None
        latent_traj = self.model.s1.latent_trajectory(
            self.state.target, H=self.cfg.chunk_len
        )
        self.state.latent_traj = latent_traj
        # Track disagreement (KL between S1 sample distribution and S2 region).
        _, kl, _ = self.model.s1.propose(self.state.target, n_samples=4)
        self.state.last_kl = float(kl.mean().item())
        # Decode into native actions and refill the buffer.
        decoded = self.model.decode_chunk(latent_traj, self.emb_id_tensor)
        chunk = decoded[0]                                    # (H, A_e)
        self.state.action_buffer = [chunk[i] for i in range(chunk.size(0))]

    # -----------------------------------------------------------
    # Episode-level book-keeping for memory
    # -----------------------------------------------------------
    def end_episode(self, task_str: str, success: float, timestamp: float = 0.0):
        """Push the just-completed episode into the manifold memory if successful."""
        if self.state.latent_traj is None or self.state.target is None:
            return
        self.model.memory.add(
            trajectory_latents=self.state.latent_traj[0],
            region_mean=self.state.target.mean[0],
            region_logvar=self.state.target.logvar[0],
            task_emb=(self.state.task_emb[0] if self.state.task_emb is not None
                      else torch.zeros(1, device=self.device)),
            task_str=task_str,
            success=success,
            timestamp=timestamp,
        )
        # Reset transient state but keep memory.
        self.state = TriRateState()
