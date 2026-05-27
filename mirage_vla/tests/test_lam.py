"""Unit tests for the Latent Action Manifold.

Run:  pytest tests/test_lam.py -v
"""
import torch
import pytest

from mirage_vla.models.lam import LatentActionManifold
from mirage_vla.utils.se3 import random_se3, apply_se3_to_action_chunk


@pytest.fixture
def lam():
    return LatentActionManifold(
        chunk_len=8, action_dim_common=10, latent_dim=32,
        hidden_dim=128, n_layers=2, n_heads=4, ctx_dim=0,
        flow_n_steps=5, dropout=0.0,
    )


def test_encode_decode_shapes(lam):
    a = torch.randn(4, 8, 10)
    z = lam.encode(a)
    assert z.shape == (4, 32)
    a_back = lam.decode(z)
    assert a_back.shape == (4, 8, 10)


def test_flow_matching_loss_is_finite(lam):
    a = torch.randn(4, 8, 10)
    loss, info = lam.flow_matching_loss(a)
    assert torch.isfinite(loss)
    assert "fm_loss" in info and "rec_loss" in info


def test_sample_shapes(lam):
    z = lam.sample(n=5)
    assert z.shape == (5, 32)
    a = lam.decode(z)
    assert a.shape == (5, 8, 10)


def test_equivariance_loss_finite(lam):
    a = torch.randn(4, 8, 10)
    R, t = random_se3(batch_shape=(4,), t_scale=0.05)
    a_g = apply_se3_to_action_chunk(a, R, t, rot_dim=6)
    loss, info = lam.equivariance_loss(a, a_g, R, t)
    assert torch.isfinite(loss)


def test_gradient_flows_through_encoder(lam):
    a = torch.randn(4, 8, 10, requires_grad=True)
    loss, _ = lam.flow_matching_loss(a)
    loss.backward()
    # Encoder weights should have grad.
    grad_sum = sum(p.grad.abs().sum().item()
                   for p in lam.encoder.parameters() if p.grad is not None)
    assert grad_sum > 0
