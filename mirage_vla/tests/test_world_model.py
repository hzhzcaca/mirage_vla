"""Unit tests for the latent-space world model.

Run:  pytest tests/test_world_model.py -v
"""
import torch
import pytest

from mirage_vla.models.world_model import LatentWorldModel


@pytest.fixture
def wm():
    return LatentWorldModel(
        obs_latent_dim=128, action_latent_dim=32,
        hidden_dim=128, n_layers=2, rollout_horizon=8,
        critic_hidden=64, task_emb_dim=128,
    )


def test_rollout_shapes(wm):
    z_obs = torch.randn(4, 128)
    m = torch.randn(4, 8, 32)
    z_next, z_traj = wm.rollout(z_obs, m)
    assert z_next.shape == (4, 128)
    assert z_traj.shape == (4, 9, 128)


def test_critic_value_shape(wm):
    z = torch.randn(4, 128)
    task = torch.randn(4, 128)
    v = wm.critic_value(z, task)
    assert v.shape == (4,)


def test_prediction_loss(wm):
    z_obs = torch.randn(4, 128)
    m = torch.randn(4, 8, 32)
    z_target = torch.randn(4, 128)
    loss, info = wm.prediction_loss(z_obs, m, z_target)
    assert torch.isfinite(loss)
    assert "wm_cos" in info and "wm_l2" in info


def test_critic_loss_masks_nan(wm):
    z_target = torch.randn(4, 128)
    task = torch.randn(4, 128)
    success = torch.tensor([1.0, float("nan"), 0.0, 1.0])
    loss, info = wm.critic_loss(z_target, task, success)
    assert info["critic_n"] == 3
    assert torch.isfinite(loss)
