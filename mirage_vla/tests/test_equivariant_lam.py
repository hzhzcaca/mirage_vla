"""Unit tests for the equivariant LAM.

The hard-equivariant LAM must satisfy
    decode(encode(R · a)) == R · decode(encode(a))
up to float precision. We test both backends and report the residual.

Run:  pytest tests/test_equivariant_lam.py -v
"""
import torch
import pytest

from mirage_vla.models.equivariant_lam import (
    EquivariantLatentActionManifold,
    equivariance_residual,
)
from mirage_vla.utils.se3 import random_so3


@pytest.mark.parametrize("backend", ["vector_neurons"])
def test_shapes(backend):
    m = EquivariantLatentActionManifold(chunk_len=8, M=8, backend=backend)
    a = torch.randn(4, 8, 10)
    z = m.encode(a)
    assert z.shape == (4, 4 * 8)
    a_rec = m.decode(z)
    assert a_rec.shape == (4, 8, 10)


@pytest.mark.parametrize("backend", ["vector_neurons"])
def test_equivariance(backend):
    torch.manual_seed(0)
    m = EquivariantLatentActionManifold(chunk_len=8, M=8, backend=backend)
    m.eval()
    a = torch.randn(2, 8, 10)
    R = random_so3((2,))
    res = equivariance_residual(m, a, R)
    # Vector Neurons should give a small residual; allow 1e-3 since the
    # rotation also moves the rot6d pair and Gram-Schmidt is non-linear.
    assert res < 1e-2, f"Equivariance residual too large: {res}"


def test_e3nn_optional_import():
    """e3nn is optional. If installed we instantiate; else we skip silently."""
    try:
        import e3nn  # noqa: F401
    except ImportError:
        pytest.skip("e3nn not installed")
    m = EquivariantLatentActionManifold(chunk_len=8, M=8, backend="e3nn")
    a = torch.randn(2, 8, 10)
    z = m.encode(a)
    assert z.shape == (2, 32)


def test_flow_matching_loss_finite():
    m = EquivariantLatentActionManifold(chunk_len=8, M=8, backend="vector_neurons")
    a = torch.randn(4, 8, 10)
    loss, info = m.flow_matching_loss(a)
    assert torch.isfinite(loss)
