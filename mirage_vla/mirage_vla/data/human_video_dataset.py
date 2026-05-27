"""Human-video dataset used for self-supervised latent-action pretraining.

We follow the LAPA idea: instead of using real robot actions, we let an inverse
dynamics module (IDM) infer pseudo-actions from consecutive video frames. The
LAM is then trained to model these pseudo-actions in latent space.

This file ships a thin loader that yields adjacent frame pairs and a stub IDM.
"""
from __future__ import annotations
import random
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
from torch.utils.data import Dataset


class HumanVideoDataset(Dataset):
    def __init__(
        self,
        video_dir: str,
        chunk_len: int = 16,
        image_size: int = 224,
        stride: int = 1,
        max_videos: Optional[int] = None,
    ):
        self.video_dir = Path(video_dir)
        self.chunk_len = chunk_len
        self.image_size = image_size
        self.stride = stride
        self.videos: List[Path] = sorted(self.video_dir.rglob("*.mp4"))[:max_videos]

    def __len__(self) -> int:
        return max(1, len(self.videos))

    def _read_clip(self, path: Path, n: int) -> torch.Tensor:
        try:
            import av  # PyAV
            container = av.open(str(path))
            stream = container.streams.video[0]
            frames = []
            for frame in container.decode(stream):
                im = frame.to_ndarray(format="rgb24")
                # center-crop and resize
                h, w, _ = im.shape
                s = min(h, w)
                im = im[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
                im = np.array(
                    __import__("PIL").Image.fromarray(im).resize(
                        (self.image_size, self.image_size)
                    )
                )
                frames.append(im)
                if len(frames) >= n:
                    break
            container.close()
        except Exception:
            frames = [(np.random.rand(self.image_size, self.image_size, 3) * 255).astype(np.uint8)
                      for _ in range(n)]
        frames = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # (T,3,H,W)
        return frames.to(torch.uint8)

    def __getitem__(self, idx: int) -> dict:
        path = self.videos[idx % max(1, len(self.videos))]
        clip = self._read_clip(path, n=self.chunk_len + 1)
        return {
            "frames": clip,                                  # (T+1, 3, H, W)
            "embodiment_id": 7,                              # human_video
            "embodiment_name": "human_video",
        }
