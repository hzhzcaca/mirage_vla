#!/usr/bin/env python
"""External-baseline evaluation wrapper.

Loads a baseline VLA from its native API and rolls it out in our LiberoEnv,
producing JSON in the same schema as our `LiberoRealEvaluator`. This ensures
all baselines are evaluated on identical environments, init states, and
episode counts — the only thing that varies is the policy.

Supported backends:
    --backend openvla       Karl Pertsch et al. (HF: openvla/openvla-7b)
    --backend openvla_oft   OpenVLA-OFT (LIBERO-tuned variant)
    --backend pi0           Physical Intelligence π0 (via LeRobot)
    --backend cogact        Microsoft CogACT
    --backend hybridvla     PKU Hybrid-VLA
    --backend groot         NVIDIA GR00T-N1

Each backend imports its dependencies lazily so this script remains usable
even if only one baseline is installed.

Usage:
    python scripts/eval_external_baseline.py \\
        --backend openvla \\
        --ckpt $HF_HOME/openvla-7b \\
        --suite libero_long \\
        --n_episodes 50 \\
        --output_json results/openvla_libero_long.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Policy adapters — one per backend
# ---------------------------------------------------------------------------
class BasePolicy:
    """Common interface: step(image_uint8, instruction_str) -> action np.ndarray(7,)."""
    def step(self, image: np.ndarray, instruction: str) -> np.ndarray:
        raise NotImplementedError


class OpenVLAPolicy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        from transformers import AutoModelForVision2Seq, AutoProcessor
        import torch
        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(ckpt_dir, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            ckpt_dir, torch_dtype=torch.bfloat16, trust_remote_code=True,
        ).to(device)

    def step(self, image, instruction):
        from PIL import Image
        img = Image.fromarray(image)
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, img).to(self.device, dtype=self.torch.bfloat16)
        action = self.model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
        return np.asarray(action, dtype=np.float32).reshape(-1)[:7]


class OpenVLAOFTPolicy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        # openvla-oft uses a slightly different interface; we shim it via the
        # same predict_action call. Refer to upstream README for caveats.
        from transformers import AutoModelForVision2Seq, AutoProcessor
        import torch
        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(ckpt_dir, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            ckpt_dir, torch_dtype=torch.bfloat16, trust_remote_code=True,
        ).to(device)

    def step(self, image, instruction):
        from PIL import Image
        img = Image.fromarray(image)
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, img).to(self.device, dtype=self.torch.bfloat16)
        action = self.model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
        return np.asarray(action, dtype=np.float32).reshape(-1)[:7]


class Pi0Policy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
        self.policy = PI0Policy.from_pretrained(ckpt_dir).to(device).eval()
        self.device = device

    def step(self, image, instruction):
        import torch
        # π0 expects a dict with 'observation.image' and 'task'.
        obs = {
            "observation.image": torch.from_numpy(image).permute(2, 0, 1)[None].to(self.device) / 255.0,
            "task": [instruction],
        }
        with torch.no_grad():
            action = self.policy.select_action(obs)
        return action.cpu().numpy().reshape(-1)[:7]


class CogACTPolicy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        # Lazy upstream import.
        from cogact import CogACT
        self.policy = CogACT.from_pretrained(ckpt_dir).to(device).eval()
        self.device = device

    def step(self, image, instruction):
        import torch
        from PIL import Image
        img = Image.fromarray(image)
        with torch.no_grad():
            action = self.policy.predict(img, instruction)
        return np.asarray(action, dtype=np.float32).reshape(-1)[:7]


class HybridVLAPolicy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        from hybrid_vla import HybridVLA
        self.policy = HybridVLA.from_pretrained(ckpt_dir).to(device).eval()
        self.device = device

    def step(self, image, instruction):
        import torch
        with torch.no_grad():
            action = self.policy.predict(image, instruction)
        return np.asarray(action, dtype=np.float32).reshape(-1)[:7]


class GR00TPolicy(BasePolicy):
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        from gr00t.model.policy import Gr00tPolicy
        self.policy = Gr00tPolicy.from_pretrained(ckpt_dir).to(device).eval()
        self.device = device

    def step(self, image, instruction):
        import torch
        obs = {"image": image, "instruction": instruction}
        with torch.no_grad():
            action = self.policy.act(obs)
        # GR00T returns whole-body actions; take the right-arm 7-DoF slice.
        return np.asarray(action, dtype=np.float32).reshape(-1)[:7]


BACKENDS = {
    "openvla":     OpenVLAPolicy,
    "openvla_oft": OpenVLAOFTPolicy,
    "pi0":         Pi0Policy,
    "cogact":      CogACTPolicy,
    "hybridvla":   HybridVLAPolicy,
    "groot":       GR00TPolicy,
}


# ---------------------------------------------------------------------------
# Roll out one policy in LiberoEnv
# ---------------------------------------------------------------------------
@dataclass
class EpisodeOutcome:
    task: str
    init_idx: int
    success: float
    steps: int


def rollout_libero(
    policy: BasePolicy,
    suite: str,
    n_episodes: int,
    max_steps: int = 300,
    image_size: int = 224,
) -> List[EpisodeOutcome]:
    from mirage_vla.eval.libero_env import LiberoEnv
    env = LiberoEnv(suite=suite, image_size=image_size, max_steps=max_steps)
    outcomes: List[EpisodeOutcome] = []
    for task_idx, task in enumerate(env.task_names):
        n_init = min(n_episodes, env.n_init_states(task_idx))
        for init_idx in range(n_init):
            obs, info = env.reset(task_idx, init_idx)
            for t in range(max_steps):
                action = policy.step(obs["image"], info["task"])
                obs, reward, done, info = env.step(action)
                if done:
                    break
            success = float(info.get("task_success", 0.0))
            outcomes.append(EpisodeOutcome(task=info["task"], init_idx=init_idx,
                                           success=success, steps=t + 1))
            if init_idx % 5 == 0:
                print(f"  task={task[:30]:30s} init={init_idx:02d}/{n_init} "
                      f"success={success}")
    env.close()
    return outcomes


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=list(BACKENDS))
    ap.add_argument("--ckpt", required=True, help="local path or HF repo id")
    ap.add_argument("--suite", default="libero_long")
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    print(f"[external-eval] backend={args.backend} ckpt={args.ckpt} suite={args.suite}")
    t0 = time.time()
    PolicyCls = BACKENDS[args.backend]
    print(f"[external-eval] loading {args.backend} policy ...")
    policy = PolicyCls(args.ckpt, device=args.device)
    print(f"[external-eval] policy ready, starting rollouts")

    outcomes = rollout_libero(
        policy, suite=args.suite,
        n_episodes=args.n_episodes, max_steps=args.max_steps,
    )

    # Aggregate
    by_task = {}
    for o in outcomes:
        by_task.setdefault(o.task, []).append(o.success)
    per_task = {k: float(np.mean(v)) for k, v in by_task.items()}
    overall = float(np.mean([o.success for o in outcomes]))

    summary = {
        "method": args.backend,
        "suite": args.suite,
        "embodiment": "franka_7dof",
        "n_tasks": len(by_task),
        "episodes_per_task": args.n_episodes,
        "success_rate": overall,
        "per_task_success": per_task,
        "wall_time_s": time.time() - t0,
        "ckpt": args.ckpt,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[external-eval] success_rate = {overall:.3f}  "
          f"({sum(o.success for o in outcomes):.0f}/{len(outcomes)})")
    print(f"[external-eval] wrote {out}")


if __name__ == "__main__":
    main()
