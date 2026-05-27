"""Transforms used to convert raw RLDS step dicts into MIRAGE-VLA training samples.

We standardise everything to:
    {
        "image":           uint8 (3, H, W),
        "image_next":      uint8 (3, H, W),   observation N steps later
        "language":        str,
        "action_chunk":    float32 (T, A_native),   in the dataset's native dim
        "action_mask":     bool (T,),
        "embodiment_id":   int,
        "embodiment_name": str,
        "episode_id":      str,
        "task_success":    float,
    }

The Open X-Embodiment community has converged on a set of *action layouts*
(per-step convention used by each dataset). We support 5 of them:
  - "delta_xyz_rpy_gripper"          7-DoF, rotation in roll-pitch-yaw deltas.
  - "abs_xyz_rpy_gripper"            7-DoF, absolute pose. We convert to delta.
  - "delta_xyz_axisangle_gripper"    7-DoF, rotation in axis-angle.
  - "bimanual_14"                    ALOHA: 7-DoF × 2 arms.
  - "joint_pos"                      raw joint commands (we just pass through).

For each layout, ``normalize_action_chunk`` converts the raw native action to a
*standardised* native form ready to be fed through the ``EmbodimentAdapter`` in
``models/decoders.py``. The adapter then lifts it to the 10-dim common form.
"""
from __future__ import annotations
from typing import Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Rotation conversions
# ---------------------------------------------------------------------------
def rpy_to_rot6d(rpy: np.ndarray) -> np.ndarray:
    """Convert (T, 3) roll-pitch-yaw to (T, 6) Zhou 6D representation."""
    R = _rpy_to_matrix(rpy)
    return _matrix_to_rot6d(R)


def axisangle_to_rot6d(aa: np.ndarray) -> np.ndarray:
    R = _axisangle_to_matrix(aa)
    return _matrix_to_rot6d(R)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """ZYX intrinsic Euler -> rotation matrix. (T, 3) -> (T, 3, 3)."""
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    R = np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], axis=-1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], axis=-1),
        np.stack([-sp,     cp * sr,                cp * cr],                axis=-1),
    ], axis=-2)
    return R                                                       # (..., 3, 3)


def _axisangle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues formula. aa: (T, 3) where ||aa|| is the rotation angle."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True).clip(1e-8)
    k = aa / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    K = np.stack([
        np.stack([np.zeros_like(kx), -kz, ky], axis=-1),
        np.stack([kz, np.zeros_like(kx), -kx], axis=-1),
        np.stack([-ky, kx, np.zeros_like(kx)], axis=-1),
    ], axis=-2)
    I = np.broadcast_to(np.eye(3), K.shape).copy()
    th = theta[..., None]                                          # (..., 1, 1)
    R = I + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    return R


def _matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Take first two columns: (..., 3, 3) -> (..., 6)."""
    return np.concatenate([R[..., 0], R[..., 1]], axis=-1)


# ---------------------------------------------------------------------------
# Per-layout action normalisation
# ---------------------------------------------------------------------------
def normalize_action_chunk(
    raw: np.ndarray,
    layout: str,
    proprio_chunk: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a normalised native action chunk ready for the EmbodimentAdapter.

    Args:
        raw:           (T, A_raw)
        layout:        one of the registry's action_layout strings
        proprio_chunk: (T, P) optional — needed for `abs_xyz_rpy_gripper`
                       to convert absolute to delta.
    Returns:
        normalised:    (T, A_normalised)
                       For SE(3)-bearing layouts we expand to 10 dims
                       [Δp(3), rot6d(6), gripper(1)]. For joint_pos / bimanual
                       we keep the native size.
    """
    if layout == "delta_xyz_rpy_gripper":
        assert raw.shape[-1] == 7
        delta_p = raw[:, :3].astype(np.float32)
        rot6d = rpy_to_rot6d(raw[:, 3:6]).astype(np.float32)
        gripper = raw[:, 6:7].astype(np.float32)
        return np.concatenate([delta_p, rot6d, gripper], axis=-1)  # (T, 10)

    if layout == "delta_xyz_axisangle_gripper":
        assert raw.shape[-1] == 7
        delta_p = raw[:, :3].astype(np.float32)
        rot6d = axisangle_to_rot6d(raw[:, 3:6]).astype(np.float32)
        gripper = raw[:, 6:7].astype(np.float32)
        return np.concatenate([delta_p, rot6d, gripper], axis=-1)

    if layout == "abs_xyz_rpy_gripper":
        # Convert absolute pose to delta. Needs proprio for the first step.
        assert raw.shape[-1] == 7
        if proprio_chunk is None:
            raise ValueError("abs_xyz_rpy_gripper layout requires proprio_chunk")
        delta = np.zeros_like(raw)
        delta[1:] = raw[1:] - raw[:-1]
        delta[0] = raw[0] - proprio_chunk[0, :7]
        delta_p = delta[:, :3].astype(np.float32)
        rot6d = rpy_to_rot6d(delta[:, 3:6]).astype(np.float32)
        gripper = raw[:, 6:7].astype(np.float32)                   # gripper stays absolute
        return np.concatenate([delta_p, rot6d, gripper], axis=-1)

    if layout == "bimanual_14":
        # We keep ALOHA actions as 14-dim joint targets; the EmbodimentAdapter
        # for aloha_14dof handles the lift to common form.
        return raw.astype(np.float32)

    if layout == "joint_pos":
        return raw.astype(np.float32)

    raise ValueError(f"Unknown action layout: {layout}")


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(img: np.ndarray, size: int = 224) -> np.ndarray:
    """uint8 HxWx3 or 3xHxW -> uint8 3 x size x size."""
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[0] < img.shape[1]:
        img = np.transpose(img, (1, 2, 0))
    if img.shape[0] != size or img.shape[1] != size:
        from PIL import Image
        h, w = img.shape[:2]
        s = min(h, w)
        img = img[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
        img = np.array(Image.fromarray(img).resize((size, size)))
    if img.dtype != np.uint8:
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
    return np.transpose(img, (2, 0, 1))                            # 3, H, W
