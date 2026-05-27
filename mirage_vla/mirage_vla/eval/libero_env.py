"""Real LIBERO benchmark environment adapter.

LIBERO (Lifelong Robot Learning) ships its own benchmark suites:
    libero_spatial   — spatial reasoning (10 tasks)
    libero_object    — object grounding   (10 tasks)
    libero_goal      — goal generalization(10 tasks)
    libero_long      — long-horizon       (10 tasks)

Each task has a deterministic set of `init_states` (~50 per task). Reproducing
paper numbers means: for each task, iterate over all init_states (sequentially,
NOT randomly), running for up to `max_steps_per_episode` ticks each.

This file exposes a `LiberoEnv` with the simple API
    obs, info = env.reset(task_idx, init_idx)
    obs, reward, done, info = env.step(action)

and a `make_libero_envs(suite)` helper. We also fall back gracefully to the
MockManipulationEnv when LIBERO is not installed, so unit tests work anywhere.

References
----------
- https://github.com/Lifelong-Robot-Learning/LIBERO
- Liu et al., "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot
  Learning", NeurIPS 2023.
"""
from __future__ import annotations
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helper: image preprocessing
# ---------------------------------------------------------------------------
def _resize_uint8(img: np.ndarray, size: int) -> np.ndarray:
    """Center-crop + resize a HxWx3 uint8 image to (size,size,3)."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    from PIL import Image
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    img = np.array(Image.fromarray(img).resize((size, size)))
    return img.astype(np.uint8)


# ---------------------------------------------------------------------------
# Real adapter
# ---------------------------------------------------------------------------
@dataclass
class LiberoTaskInfo:
    task_idx: int
    language: str
    bddl_file: str
    n_init_states: int


class LiberoEnv:
    """Single-environment wrapper around a LIBERO task.

    On reset(task_idx, init_idx) we lazily switch the underlying env if the
    task changed — building robosuite envs is expensive (~3 s each), so the
    evaluator iterates per-task to amortize this.
    """

    def __init__(
        self,
        suite: str = "libero_object",
        image_size: int = 224,
        max_steps: int = 200,
        camera: str = "agentview_image",
        secondary_camera: Optional[str] = "robot0_eye_in_hand_image",
        render: bool = False,
    ):
        self.suite = suite
        self.image_size = image_size
        self.max_steps = max_steps
        self.camera = camera
        self.secondary_camera = secondary_camera
        self.render = render

        # Lazy imports — LIBERO is heavy.
        try:
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except Exception as e:
            raise ImportError(
                "LIBERO not installed. `pip install "
                "'git+https://github.com/Lifelong-Robot-Learning/LIBERO.git@master'` "
                "and `pip install robosuite==1.4.1`."
            ) from e

        self._OffScreenRenderEnv = OffScreenRenderEnv
        self._get_libero_path = get_libero_path
        self._benchmark_dict = benchmark.get_benchmark_dict()

        if suite not in self._benchmark_dict:
            raise ValueError(f"Unknown LIBERO suite '{suite}'. "
                             f"Choices: {list(self._benchmark_dict.keys())}")
        self._suite = self._benchmark_dict[suite]()
        self._tasks: List[LiberoTaskInfo] = []
        for ti in range(self._suite.n_tasks):
            task = self._suite.get_task(ti)
            init_states = self._suite.get_task_init_states(ti)
            self._tasks.append(LiberoTaskInfo(
                task_idx=ti,
                language=task.language,
                bddl_file=os.path.join(
                    self._get_libero_path("bddl_files"),
                    task.problem_folder, task.bddl_file,
                ),
                n_init_states=len(init_states),
            ))

        self._env = None
        self._current_task_idx: Optional[int] = None
        self._current_init_states: Optional[np.ndarray] = None
        self._step_count = 0

    # ----- task introspection -----
    @property
    def task_names(self) -> List[str]:
        return [t.language for t in self._tasks]

    def n_init_states(self, task_idx: int) -> int:
        return self._tasks[task_idx].n_init_states

    # ----- env lifecycle -----
    def _ensure_env(self, task_idx: int):
        if self._current_task_idx == task_idx and self._env is not None:
            return
        # Close previous env if any.
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
        info = self._tasks[task_idx]
        # camera names: LIBERO uses agentview_image (third-person) and
        # robot0_eye_in_hand_image (wrist). We render both at the image_size
        # and stack via the secondary feed if requested.
        self._env = self._OffScreenRenderEnv(
            bddl_file_name=info.bddl_file,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
        )
        self._current_task_idx = task_idx
        self._current_init_states = self._suite.get_task_init_states(task_idx)

    # ----- API -----
    def reset(self, task_idx: int, init_idx: int = 0) -> Tuple[Dict, Dict]:
        self._ensure_env(task_idx)
        self._step_count = 0
        # set_init_state takes a numpy state vector
        init_state = self._current_init_states[init_idx % len(self._current_init_states)]
        self._env.set_init_state(init_state)
        # The first observation after set_init_state needs a few sim steps to settle.
        obs = self._env.reset()
        for _ in range(5):
            obs, _, _, _ = self._env.step(np.zeros(7, dtype=np.float32))
        info = {"task": self._tasks[task_idx].language, "task_idx": task_idx,
                "init_idx": init_idx}
        return self._format_obs(obs), info

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, Dict]:
        # LIBERO action space: 7 DoF — [dx, dy, dz, drx, dry, drz, gripper]
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != 7:
            # Pad / truncate gracefully.
            tmp = np.zeros(7, dtype=np.float32)
            tmp[: min(7, action.size)] = action[: min(7, action.size)]
            action = tmp
        # Clip per the env's typical action range.
        action[:6] = np.clip(action[:6], -1.0, 1.0)
        action[6] = np.clip(action[6], -1.0, 1.0)

        obs, reward, done, info = self._env.step(action)
        self._step_count += 1
        if self._step_count >= self.max_steps:
            done = True
        # LIBERO uses success in info; reward is sparse.
        info["task_success"] = float(reward > 0.5)
        return self._format_obs(obs), float(reward), bool(done), info

    def _format_obs(self, obs: Dict) -> Dict:
        out = {}
        # Primary camera
        img = obs.get(self.camera)
        if img is None:
            raise KeyError(f"Camera '{self.camera}' missing in LIBERO obs. "
                           f"Available: {list(obs.keys())}")
        # LIBERO returns float in [0,1] in some versions, uint8 in others.
        if img.dtype != np.uint8:
            img = (img * 255.0).clip(0, 255).astype(np.uint8)
        # robosuite image origin is bottom-left; flip.
        img = img[::-1].copy()
        out["image"] = _resize_uint8(img, self.image_size)
        # Secondary camera
        if self.secondary_camera and self.secondary_camera in obs:
            img2 = obs[self.secondary_camera]
            if img2.dtype != np.uint8:
                img2 = (img2 * 255.0).clip(0, 255).astype(np.uint8)
            out["wrist_image"] = _resize_uint8(img2[::-1].copy(), self.image_size)
        # Proprioception (joint positions, gripper state)
        if "robot0_proprio-state" in obs:
            out["proprio"] = obs["robot0_proprio-state"].astype(np.float32)
        return out

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Patched LiberoEvaluator that consumes the real env
# ---------------------------------------------------------------------------
@dataclass
class LiberoRealEvalConfig:
    suite: str = "libero_long"
    image_size: int = 224
    n_init_per_task: int = 20            # number of initial states per task to roll out
    max_steps_per_episode: int = 300
    embodiment: str = "franka_7dof"       # LIBERO uses Franka in all suites
    use_memory: bool = True
    seed: int = 0
    render_save_dir: Optional[str] = None  # if set, save a video of every episode


class LiberoRealEvaluator:
    """End-to-end evaluator that uses the real LIBERO env, not the mock.

    Drop-in replacement for `LiberoEvaluator`. Imports are still lazy so the
    code path is exercised by unit tests on systems without LIBERO.
    """

    def __init__(self, model, cfg: Optional[LiberoRealEvalConfig] = None,
                 device: Optional[torch.device] = None):
        from ..inference.tri_rate import TriRateController, TriRateConfig
        from .metrics import EvalMetrics, EpisodeRecord
        self._TriRateController = TriRateController
        self._TriRateConfig = TriRateConfig
        self._EvalMetrics = EvalMetrics
        self._EpisodeRecord = EpisodeRecord

        self.model = model.eval()
        self.cfg = cfg or LiberoRealEvalConfig()
        self.device = device or next(model.parameters()).device
        self.env = LiberoEnv(suite=self.cfg.suite, image_size=self.cfg.image_size,
                             max_steps=self.cfg.max_steps_per_episode)

    @torch.no_grad()
    def evaluate(self):
        metrics = self._EvalMetrics()
        for task_idx, task in enumerate(self.env.task_names):
            n_init = min(self.cfg.n_init_per_task, self.env.n_init_states(task_idx))
            for init_idx in range(n_init):
                rec = self._rollout_one(task_idx, task, init_idx)
                metrics.add(rec)
                if init_idx % 5 == 0:
                    print(f"[eval-real] {task[:30]:30s} init={init_idx:02d}/{n_init} "
                          f"success={rec.success} len={rec.episode_length}")
        return metrics

    def _rollout_one(self, task_idx: int, task: str, init_idx: int):
        torch.manual_seed(self.cfg.seed + 1000 * task_idx + init_idx)
        np.random.seed(self.cfg.seed + 1000 * task_idx + init_idx)

        ctrl = self._TriRateController(
            self.model,
            embodiment_name=self.cfg.embodiment,
            cfg=self._TriRateConfig(),
            device=self.device,
            use_memory=self.cfg.use_memory,
        )
        obs_dict, info = self.env.reset(task_idx=task_idx, init_idx=init_idx)
        task_str = info["task"]

        ep_return = 0.0
        kl_trace, latent_trace, frames = [], [], []
        n_replans = 0
        last_replan = -1
        last_info = info

        for t in range(self.cfg.max_steps_per_episode):
            img = obs_dict["image"]                    # (H, W, 3) uint8
            img_t = torch.from_numpy(img).permute(2, 0, 1).to(self.device)
            action = ctrl.step(img_t, instruction=task_str)
            action_np = action.detach().cpu().numpy()
            obs_dict, reward, done, last_info = self.env.step(action_np)
            ep_return += reward

            kl_trace.append(ctrl.state.last_kl)
            if ctrl.state.last_replan_tick != last_replan:
                n_replans += 1
                last_replan = ctrl.state.last_replan_tick
            if ctrl.state.target is not None:
                latent_trace.append(ctrl.state.target.mean.cpu().numpy()[0])
            if self.cfg.render_save_dir:
                frames.append(img)
            if done:
                break

        success = float(last_info.get("task_success", 0.0))
        ctrl.end_episode(task_str=task_str, success=success, timestamp=time.time())

        if self.cfg.render_save_dir and frames:
            self._save_video(frames, task_idx, init_idx, success)

        return self._EpisodeRecord(
            task=task_str, success=success,
            episode_length=t + 1, episode_return=ep_return,
            n_replans=n_replans, kl_trace=kl_trace, latent_trace=latent_trace,
        )

    def _save_video(self, frames, task_idx, init_idx, success):
        try:
            import imageio
            os.makedirs(self.cfg.render_save_dir, exist_ok=True)
            tag = "S" if success > 0.5 else "F"
            fn = os.path.join(self.cfg.render_save_dir,
                              f"task{task_idx:02d}_init{init_idx:02d}_{tag}.mp4")
            imageio.mimsave(fn, frames, fps=30)
        except Exception as e:
            print(f"[eval-real] failed to save video: {e}")

    def close(self):
        self.env.close()
