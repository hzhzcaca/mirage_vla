"""Open X-Embodiment dataset registry.

Each entry tells the loader:
  - `embodiment`:        the robot family (maps to our EMBODIMENT_REGISTRY)
  - `image_keys`:        which keys in the RLDS `observation` dict to use,
                         in priority order (we pick the first present)
  - `action_layout`:     how to slice the raw action vector into our common
                         10-dim representation [Δp(3), rot6d(6), gripper(1)]
                         · "abs_xyz_rpy_gripper"    7-DoF absolute pose
                         · "delta_xyz_rpy_gripper"  7-DoF delta pose (most OXE)
                         · "delta_xyz_axisangle_gripper" 7-DoF delta with axis-angle rot
                         · "joint_pos"              raw joint pos (we don't lift these)
                         · "bimanual_14"            ALOHA 14-DoF
  - `language_key`:      where the task instruction lives
                         (some datasets have step-level, some episode-level)
  - `step_filter`:       optional callable to skip frames (e.g. unlabeled)
  - `freq_hz`:           native control frequency, used for action subsampling

Reference: Open X-Embodiment, RT-X paper (Padalkar et al., 2023),
           https://robotics-transformer-x.github.io/
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class OXESpec:
    name: str
    embodiment: str
    image_keys: Tuple[str, ...]
    action_layout: str
    action_dim_raw: int
    language_key: str = "language_instruction"
    freq_hz: float = 10.0
    proprio_keys: Tuple[str, ...] = ()
    notes: str = ""

    # If the dataset uses episode-level language (one string per episode rather
    # than per step), we read it from episode["language_instruction"] instead
    # of from each step.
    episode_level_language: bool = False


# Subset of the 22 OXE datasets used by π0 / OpenVLA / GR00T. The full list of
# 60+ datasets in TFDS is documented at:
#   https://github.com/google-deepmind/open_x_embodiment
OXE_REGISTRY: Dict[str, OXESpec] = {
    # --- Franka 7-DoF (most common) ---
    "fractal20220817_data": OXESpec(            # RT-1 / Everyday Robots
        name="fractal20220817_data",
        embodiment="franka_7dof",                # technically a mobile manip; we treat as 7-DoF arm
        image_keys=("image",),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=3.0,
        notes="RT-1 dataset, 130k episodes, used as VLA pretraining backbone.",
    ),
    "taco_play": OXESpec(
        name="taco_play",
        embodiment="franka_7dof",
        image_keys=("rgb_static", "rgb_gripper"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=15.0,
    ),
    "viola": OXESpec(
        name="viola",
        embodiment="franka_7dof",
        image_keys=("agentview_rgb", "eye_in_hand_rgb"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=20.0,
    ),
    "berkeley_autolab_ur5": OXESpec(
        name="berkeley_autolab_ur5",
        embodiment="ur5_7dof",
        image_keys=("image", "hand_image"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=5.0,
    ),
    "jaco_play": OXESpec(
        name="jaco_play",
        embodiment="franka_7dof",                # Jaco; lifted to common form
        image_keys=("image", "image_wrist"),
        action_layout="delta_xyz_axisangle_gripper",
        action_dim_raw=7,
        freq_hz=10.0,
    ),
    "stanford_hydra_dataset_converted_externally_to_rlds": OXESpec(
        name="stanford_hydra_dataset_converted_externally_to_rlds",
        embodiment="franka_7dof",
        image_keys=("image",),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=10.0,
    ),
    "austin_buds_dataset_converted_externally_to_rlds": OXESpec(
        name="austin_buds_dataset_converted_externally_to_rlds",
        embodiment="franka_7dof",
        image_keys=("image",),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
    ),
    "austin_sirius_dataset_converted_externally_to_rlds": OXESpec(
        name="austin_sirius_dataset_converted_externally_to_rlds",
        embodiment="franka_7dof",
        image_keys=("image",),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
    ),
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": OXESpec(
        name="iamlab_cmu_pickup_insert_converted_externally_to_rlds",
        embodiment="franka_7dof",
        image_keys=("image", "wrist_image"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
    ),
    "berkeley_fanuc_manipulation": OXESpec(
        name="berkeley_fanuc_manipulation",
        embodiment="franka_7dof",                # Fanuc; mapped to common 7-DoF
        image_keys=("image", "wrist_image"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
    ),
    # --- Bridge / Bridge V2 (WidowX 6-DoF + gripper = 7-D action) ---
    "bridge_dataset": OXESpec(
        name="bridge_dataset",
        embodiment="franka_7dof",                # WidowX; lifted to common form
        image_keys=("image_0", "image_1", "image_2", "image_3"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
        freq_hz=5.0,
        notes="Bridge V2, widely used pretraining set.",
    ),
    # --- Bimanual ALOHA ---
    "utokyo_xarm_bimanual_converted_externally_to_rlds": OXESpec(
        name="utokyo_xarm_bimanual_converted_externally_to_rlds",
        embodiment="aloha_14dof",
        image_keys=("image",),
        action_layout="bimanual_14",
        action_dim_raw=14,
        freq_hz=10.0,
    ),
    "aloha_static_dataset": OXESpec(             # synthetic id; real RLDS name varies
        name="aloha_static_dataset",
        embodiment="aloha_14dof",
        image_keys=("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"),
        action_layout="bimanual_14",
        action_dim_raw=14,
        freq_hz=50.0,
    ),
    # --- Mobile manip / wheeled ---
    "cmu_stretch": OXESpec(
        name="cmu_stretch",
        embodiment="stretch",
        image_keys=("image", "wrist_image"),
        action_layout="delta_xyz_rpy_gripper",
        action_dim_raw=7,
    ),
    # --- KUKA ---
    "kuka": OXESpec(
        name="kuka",
        embodiment="franka_7dof",                # KUKA; mapped to common form
        image_keys=("image",),
        action_layout="delta_xyz_axisangle_gripper",
        action_dim_raw=7,
        freq_hz=10.0,
    ),
    # --- Quadruped (Anymal / SOLO) ---
    "berkeley_gnm_recon": OXESpec(
        name="berkeley_gnm_recon",
        embodiment="quadruped",
        image_keys=("image",),
        action_layout="joint_pos",
        action_dim_raw=12,
        freq_hz=3.0,
        notes="Wheeled / quadruped; joint actions not lifted to SE(3)-form.",
    ),
}


def get_spec(name: str) -> OXESpec:
    if name not in OXE_REGISTRY:
        raise KeyError(
            f"OXE dataset '{name}' not in registry. "
            f"Available: {sorted(OXE_REGISTRY.keys())}"
        )
    return OXE_REGISTRY[name]


def list_datasets_by_embodiment(embodiment: str) -> List[str]:
    return [k for k, v in OXE_REGISTRY.items() if v.embodiment == embodiment]
