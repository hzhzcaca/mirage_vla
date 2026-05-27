"""Open X-Embodiment loader using TFDS / RLDS.

This is the production data path. It streams from the same RLDS shards used
by RT-2 / OpenVLA / π0 / GR00T-N1 and applies per-dataset transforms from
``oxe_transforms`` to produce samples in MIRAGE-VLA's standard schema.

Two consumer flavours are exposed:

  1. ``OXERLDSDataset`` — a torch ``IterableDataset`` that wraps a TFDS
     dataset stream. Recommended for multi-worker training because TFDS
     itself shards across workers.

  2. ``OXEMixedDataset`` — a meta-dataset that round-robins across N TFDS
     datasets with configurable sampling weights (so you can up-sample
     small-but-valuable sets like ``viola`` and down-sample huge sets
     like ``fractal20220817_data``).

The schema matches ``mirage_vla.data.oxe_dataset.OXEDataset.__getitem__`` so
the same ``collate_oxe`` and ``MultiEmbodimentBatchSampler`` apply.

Environment requirements
------------------------
- ``pip install tensorflow tensorflow-datasets[robotics]``
- OXE shards must be downloaded once via ``tfds.load(..., data_dir=...)`` or
  staged from the GCS bucket ``gs://gresearch/robotics``.
- Set ``TFDS_DATA_DIR=/path/to/oxe`` in the environment.
"""
from __future__ import annotations
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset

from .oxe_registry import OXESpec, get_spec
from .oxe_transforms import normalize_action_chunk, preprocess_image
from .oxe_dataset import EMBODIMENT_REGISTRY


# ---------------------------------------------------------------------------
# Step → sample assembly
# ---------------------------------------------------------------------------
def _select_image(step_obs: dict, spec: OXESpec) -> np.ndarray:
    for key in spec.image_keys:
        if key in step_obs:
            img = step_obs[key]
            if hasattr(img, "numpy"):
                img = img.numpy()
            return np.asarray(img)
    raise KeyError(
        f"No image found for {spec.name}. Looked for {spec.image_keys}, "
        f"got {list(step_obs.keys())}"
    )


def _episode_to_samples(
    episode: dict,
    spec: OXESpec,
    chunk_len: int,
    rollout_horizon: int,
    image_size: int,
    stride: int = 1,
):
    """Generator that walks an RLDS episode and yields chunked samples.

    Each yielded sample is a fully-built dict matching OXEDataset's schema.
    """
    # An RLDS episode is a dict whose `steps` is an iterable of step dicts.
    # In TFDS this is a `tf.data.Dataset` per-episode; we materialise to lists.
    steps = list(episode["steps"])
    n = len(steps)
    if n < chunk_len + 1:
        return

    # Pull per-step or episode-level language.
    if spec.episode_level_language:
        lang_raw = episode.get(spec.language_key, b"")
    else:
        lang_raw = steps[0].get(spec.language_key, b"")
    if hasattr(lang_raw, "numpy"):
        lang_raw = lang_raw.numpy()
    language = lang_raw.decode("utf-8") if isinstance(lang_raw, (bytes, bytearray)) else str(lang_raw)

    # Some datasets store success per-step in `step["is_terminal"]`; we treat
    # the final step's `is_terminal` as the episode success indicator.
    success = float(steps[-1].get("is_terminal", False))

    eid = EMBODIMENT_REGISTRY.get(spec.embodiment, 0)

    # Walk the episode with stride.
    for start in range(0, n - chunk_len - rollout_horizon, stride):
        # Build the action chunk (T, A_raw).
        action_raw = np.stack([
            np.asarray(steps[start + t]["action"]) for t in range(chunk_len)
        ]).astype(np.float32)
        action_norm = normalize_action_chunk(action_raw, spec.action_layout)

        img = _select_image(steps[start]["observation"], spec)
        img_next = _select_image(
            steps[min(start + rollout_horizon, n - 1)]["observation"], spec
        )

        yield {
            "image": torch.from_numpy(preprocess_image(img, image_size)),
            "image_next": torch.from_numpy(preprocess_image(img_next, image_size)),
            "language": language,
            "action_chunk": torch.from_numpy(action_norm),
            "action_mask": torch.ones(chunk_len, dtype=torch.bool),
            "embodiment_id": eid,
            "embodiment_name": spec.embodiment,
            "episode_id": str(episode.get("episode_id", "?")),
            "task_success": success,
        }


# ---------------------------------------------------------------------------
# Single-dataset IterableDataset
# ---------------------------------------------------------------------------
class OXERLDSDataset(IterableDataset):
    """A streaming IterableDataset over one OXE TFDS dataset."""

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        data_dir: Optional[str] = None,
        chunk_len: int = 16,
        rollout_horizon: int = 16,
        image_size: int = 224,
        stride: int = 1,
        shuffle_buffer: int = 256,
        seed: int = 0,
    ):
        super().__init__()
        self.spec = get_spec(dataset_name)
        self.split = split
        self.data_dir = data_dir or os.environ.get("TFDS_DATA_DIR")
        self.chunk_len = chunk_len
        self.rollout_horizon = rollout_horizon
        self.image_size = image_size
        self.stride = stride
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

    def _build_stream(self) -> Iterator[dict]:
        # Lazy TFDS import — keeps non-OXE users free of TF dep.
        try:
            import tensorflow_datasets as tfds
            import tensorflow as tf
        except Exception as e:
            raise ImportError(
                "OXERLDSDataset requires `tensorflow` and `tensorflow-datasets`. "
                "Install with: `pip install -e '.[oxe]'`"
            ) from e

        # Inform TF to use a small memory budget; we are CPU-only for I/O.
        tf.config.set_visible_devices([], "GPU")

        # Per-worker sharding.
        info = torch.utils.data.get_worker_info()
        n_workers = info.num_workers if info else 1
        worker_id = info.id if info else 0

        builder = tfds.builder(self.spec.name, data_dir=self.data_dir)
        builder.download_and_prepare(download_dir=self.data_dir)
        ds = builder.as_dataset(
            split=self.split,
            shuffle_files=True,
            read_config=tfds.ReadConfig(
                shuffle_seed=self.seed + worker_id,
                interleave_cycle_length=4,
            ),
        )
        # Shard across DataLoader workers.
        ds = ds.shard(n_workers, worker_id)
        ds = ds.shuffle(self.shuffle_buffer, seed=self.seed + worker_id)

        for episode in ds.as_numpy_iterator():
            yield from _episode_to_samples(
                episode, self.spec, self.chunk_len, self.rollout_horizon,
                self.image_size, self.stride,
            )

    def __iter__(self) -> Iterator[dict]:
        return self._build_stream()


# ---------------------------------------------------------------------------
# Mixed multi-dataset loader (round-robin with weights)
# ---------------------------------------------------------------------------
@dataclass
class OXEMixSpec:
    name: str
    weight: float = 1.0


class OXEMixedDataset(IterableDataset):
    """Round-robins across multiple OXERLDSDatasets with given sampling weights.

    Weights are normalised; sampling is per-step (not per-episode), so within
    a batch of size B we get roughly B * w_i / sum(w) samples from dataset i.
    """

    def __init__(
        self,
        mix: List[OXEMixSpec],
        data_dir: Optional[str] = None,
        chunk_len: int = 16,
        rollout_horizon: int = 16,
        image_size: int = 224,
        stride: int = 1,
        seed: int = 0,
    ):
        super().__init__()
        self.mix = mix
        total_w = sum(m.weight for m in mix)
        self.probs = [m.weight / total_w for m in mix]
        self.children = [
            OXERLDSDataset(
                dataset_name=m.name, data_dir=data_dir,
                chunk_len=chunk_len, rollout_horizon=rollout_horizon,
                image_size=image_size, stride=stride, seed=seed + i,
            )
            for i, m in enumerate(mix)
        ]
        self.seed = seed

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed + (torch.utils.data.get_worker_info().id
                                          if torch.utils.data.get_worker_info() else 0))
        iters = [iter(c) for c in self.children]
        while iters:
            idx = rng.choices(range(len(iters)), weights=self.probs)[0]
            try:
                yield next(iters[idx])
            except StopIteration:
                # Drop the exhausted child and re-normalise probs.
                iters.pop(idx)
                w = list(self.probs)
                w.pop(idx)
                s = sum(w) or 1.0
                self.probs = [x / s for x in w]
                if not iters:
                    return


# ---------------------------------------------------------------------------
# Convenience: build the "default π0 mix" from the registry
# ---------------------------------------------------------------------------
def default_pretraining_mix() -> List[OXEMixSpec]:
    """A reasonable starting mix mirroring the OpenVLA / π0 recipe.

    Weights are heuristics: larger datasets get less per-sample weight, and
    visually clean / language-rich datasets get more.
    """
    return [
        OXEMixSpec("fractal20220817_data", weight=2.5),
        OXEMixSpec("bridge_dataset", weight=2.0),
        OXEMixSpec("taco_play", weight=1.0),
        OXEMixSpec("viola", weight=0.8),
        OXEMixSpec("jaco_play", weight=0.6),
        OXEMixSpec("berkeley_autolab_ur5", weight=0.5),
        OXEMixSpec("stanford_hydra_dataset_converted_externally_to_rlds", weight=0.4),
        OXEMixSpec("austin_buds_dataset_converted_externally_to_rlds", weight=0.3),
        OXEMixSpec("austin_sirius_dataset_converted_externally_to_rlds", weight=0.3),
        OXEMixSpec("iamlab_cmu_pickup_insert_converted_externally_to_rlds", weight=0.3),
        OXEMixSpec("berkeley_fanuc_manipulation", weight=0.3),
        OXEMixSpec("utokyo_xarm_bimanual_converted_externally_to_rlds", weight=0.5),
        OXEMixSpec("kuka", weight=0.4),
        OXEMixSpec("cmu_stretch", weight=0.3),
    ]
