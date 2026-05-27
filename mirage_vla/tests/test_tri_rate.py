"""Unit tests for the TriRateController.

Run:  pytest tests/test_tri_rate.py -v
"""
import torch
import pytest
from omegaconf import OmegaConf

from mirage_vla.models.mirage_vla import MirageVLA
from mirage_vla.inference.tri_rate import TriRateController, TriRateConfig


@pytest.fixture
def model():
    cfg = OmegaConf.create({
        "lam": {"chunk_len": 8, "latent_dim": 32, "hidden_dim": 128,
                "n_layers": 2, "n_heads": 4, "flow_n_steps": 5, "dropout": 0.0},
        "world_model": {"hidden_dim": 128, "n_layers": 2, "rollout_horizon": 8,
                         "critic_hidden": 64, "obs_latent_dim": 256, "action_latent_dim": 32},
        "decoders": {"embodiments": [
            {"name": "franka_7dof", "action_dim": 7},
            {"name": "aloha_14dof", "action_dim": 14},
        ]},
        "vlm": {"hidden_dim": 128, "n_layers": 2, "n_heads": 4, "frozen_layers": 0},
        "s2": {"rollout_K": 3, "rollout_H": 8, "target_region_dim": 64, "temperature": 1.0},
        "s1": {"guidance_scale": 2.0, "noise_floor": 0.05},
        "s0": {"residual_scale": 0.1, "hidden_dim": 128},
    })
    return MirageVLA(cfg)


def test_step_returns_action(model):
    ctrl = TriRateController(model, embodiment_name="franka_7dof",
                              cfg=TriRateConfig(chunk_len=8))
    obs = torch.rand(3, 224, 224) * 255
    obs = obs.to(torch.uint8)
    action = ctrl.step(obs, instruction="pick the apple")
    assert action.ndim == 1
    # Franka has 7-dim native actions.
    assert action.shape[0] == 7


def test_s2_runs_at_low_rate(model):
    cfg = TriRateConfig(dt=0.005, T_s1=0.05, T_s2=0.5, chunk_len=8)
    ctrl = TriRateController(model, embodiment_name="franka_7dof", cfg=cfg)
    obs = (torch.rand(3, 224, 224) * 255).to(torch.uint8)
    # Run 200 ticks ≈ 1s of wall-clock at 200Hz. S2 should fire at most ceil(1/0.5)+1 = 3 times.
    replan_ticks = set()
    for _ in range(200):
        ctrl.step(obs, instruction="pick")
        replan_ticks.add(ctrl.state.last_replan_tick)
    assert len(replan_ticks) <= 4, f"S2 fired too often: {replan_ticks}"


def test_disagreement_triggers_replan(model):
    cfg = TriRateConfig(kl_replan_threshold=1e-9, chunk_len=8)  # very low → always triggers
    ctrl = TriRateController(model, embodiment_name="franka_7dof", cfg=cfg)
    obs = (torch.rand(3, 224, 224) * 255).to(torch.uint8)
    last_replan = -1
    triggers = 0
    for t in range(30):
        ctrl.step(obs, instruction="pick")
        if ctrl.state.last_replan_tick != last_replan:
            triggers += 1
            last_replan = ctrl.state.last_replan_tick
    # With a near-zero threshold most S1 ticks should escalate to S2.
    assert triggers >= 2
