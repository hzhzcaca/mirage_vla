"""SE(3) operations used for the equivariance regularizer on the action manifold.

Conventions
-----------
- Rotations are stored as 6D representations (Zhou et al. 2019) for stability.
- Actions are 7-dim: [Δx, Δy, Δz, rot_6d_a, rot_6d_b, ..., gripper].
  When chunk_len > 1 the action chunk is shape [B, T, 7] (or per-embodiment).

All transforms accept and return torch tensors and are differentiable so the
equivariance loss can backprop into the encoder/decoder.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 6D rotation representation
# ---------------------------------------------------------------------------
def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to 3x3 rotation matrix.

    Args:
        rot6d: (..., 6) tensor; first 3 dims form a, last 3 form b.
    Returns:
        R: (..., 3, 3) orthonormal rotation matrix.
    """
    a, b = rot6d[..., :3], rot6d[..., 3:]
    e1 = F.normalize(a, dim=-1)
    b_proj = (e1 * b).sum(dim=-1, keepdim=True) * e1
    e2 = F.normalize(b - b_proj, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Inverse of `rot6d_to_matrix`: take first two columns of R."""
    return torch.cat([R[..., 0], R[..., 1]], dim=-1)


# ---------------------------------------------------------------------------
# Random SE(3) sampling
# ---------------------------------------------------------------------------
def random_so3(batch_shape, device=None, dtype=torch.float32) -> torch.Tensor:
    """Uniform sample on SO(3) via Gram–Schmidt of random Gaussians."""
    q = torch.randn(*batch_shape, 6, device=device, dtype=dtype)
    return rot6d_to_matrix(q)


def random_se3(batch_shape, t_scale: float = 0.1, device=None, dtype=torch.float32):
    """Random rigid transform. Translation drawn from N(0, t_scale^2 I)."""
    R = random_so3(batch_shape, device=device, dtype=dtype)
    t = t_scale * torch.randn(*batch_shape, 3, device=device, dtype=dtype)
    return R, t


# ---------------------------------------------------------------------------
# Apply SE(3) to an action chunk
# ---------------------------------------------------------------------------
def apply_se3_to_action_chunk(
    actions: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    rot_dim: int = 6,
) -> torch.Tensor:
    """Transform the spatial part of an action chunk by SE(3).

    Convention (7-dim per-step action):
      [Δp(3), rot6d(6), gripper(1)] — note real layout is 10. For the simple
      7-dim variant we treat actions[..., :3] as Δposition and actions[..., 3:6]
      as axis-angle rotation; we transform those, leave gripper untouched.

    For 10-dim 6D-rot actions, set rot_dim=6.

    Args:
        actions: (B, T, A) action chunk.
        R: (B, 3, 3) rotations (broadcast across T).
        t: (B, 3) translations.
    Returns:
        transformed actions of same shape.
    """
    B, T, A = actions.shape
    out = actions.clone()
    # translation part (first 3 dims)
    delta_p = actions[..., :3]                            # (B, T, 3)
    delta_p_rot = torch.einsum("bij,btj->bti", R, delta_p)
    out[..., :3] = delta_p_rot + t.unsqueeze(1)

    if rot_dim == 6 and A >= 9:
        rot6d = actions[..., 3:9]                         # (B, T, 6)
        Rmat = rot6d_to_matrix(rot6d)                     # (B, T, 3, 3)
        new_R = torch.einsum("bij,btjk->btik", R, Rmat)   # left-compose
        out[..., 3:9] = matrix_to_rot6d(new_R)
    elif rot_dim == 3 and A >= 6:
        # axis-angle: apply same rotation by left-multiplication of exp(.)
        # for small angles we approximate. For the codebase here we keep
        # the 6D convention; this branch is provided for completeness.
        aa = actions[..., 3:6]
        out[..., 3:6] = torch.einsum("bij,btj->bti", R, aa)
    return out


# ---------------------------------------------------------------------------
# Test helper
# ---------------------------------------------------------------------------
def se3_compose(R1, t1, R2, t2):
    """Compose two SE(3) transforms (R1 t1) ∘ (R2 t2)."""
    R = R1 @ R2
    t = (R1 @ t2.unsqueeze(-1)).squeeze(-1) + t1
    return R, t


if __name__ == "__main__":
    # quick sanity check: applying I, 0 leaves actions unchanged
    actions = torch.randn(4, 16, 10)
    R = torch.eye(3).unsqueeze(0).expand(4, -1, -1).contiguous()
    t = torch.zeros(4, 3)
    out = apply_se3_to_action_chunk(actions, R, t, rot_dim=6)
    assert torch.allclose(actions, out, atol=1e-5), "SE(3) identity is not preserved"
    print("SE(3) identity OK")
