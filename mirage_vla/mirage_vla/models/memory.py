"""Manifold-indexed skill memory.

Contribution C4. After each successful episode we store:
    key   = trajectory centroid on the LAM (mean of action latents)
    value = (task language embedding, target Gaussian region)

At inference, when S2 is computing its TargetRegion, we look up the top-k
nearest neighbors in the manifold space and use them as a *prior*. The S2
strategist's `forward(memory_prior=…)` performs a precision-weighted Bayesian
fusion between the data-conditional region and the retrieved prior.

The store is small (<200k entries in practice) and lives on CPU via FAISS.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import torch


@dataclass
class MemoryEntry:
    key: np.ndarray            # (d,)
    region_mean: np.ndarray    # (d,)
    region_logvar: np.ndarray  # (d,)
    task_emb: np.ndarray       # (task_emb_dim,)
    task_str: str
    success: float
    timestamp: float


class ManifoldMemory:
    def __init__(self, manifold_dim: int, max_size: int = 50000):
        self.d = manifold_dim
        self.max_size = max_size
        self.entries: List[MemoryEntry] = []
        self._index = None
        self._dirty = True
        self._try_faiss()

    def _try_faiss(self):
        try:
            import faiss
            self._faiss = faiss
        except Exception:
            self._faiss = None

    def _rebuild_index(self):
        if not self.entries:
            self._index = None
            return
        keys = np.stack([e.key for e in self.entries]).astype("float32")
        if self._faiss is not None:
            idx = self._faiss.IndexFlatL2(self.d)
            idx.add(keys)
            self._index = idx
        else:
            self._index = keys                              # numpy fallback
        self._dirty = False

    def __len__(self) -> int:
        return len(self.entries)

    def add(
        self,
        trajectory_latents: torch.Tensor,                   # (T, d)
        region_mean: torch.Tensor,
        region_logvar: torch.Tensor,
        task_emb: torch.Tensor,
        task_str: str,
        success: float,
        timestamp: float = 0.0,
    ) -> None:
        if success < 0.5:
            return                                          # only store successes
        key = trajectory_latents.mean(dim=0).detach().cpu().numpy().astype("float32")
        entry = MemoryEntry(
            key=key,
            region_mean=region_mean.detach().cpu().numpy().astype("float32"),
            region_logvar=region_logvar.detach().cpu().numpy().astype("float32"),
            task_emb=task_emb.detach().cpu().numpy().astype("float32"),
            task_str=task_str,
            success=float(success),
            timestamp=timestamp,
        )
        if len(self.entries) >= self.max_size:
            # FIFO eviction; in the paper we use cluster-thinning.
            self.entries.pop(0)
        self.entries.append(entry)
        self._dirty = True

    def retrieve(
        self,
        query: torch.Tensor,                               # (B, d)
        k: int = 3,
    ) -> List[List[MemoryEntry]]:
        """Return top-k entries for each query row."""
        if self._dirty:
            self._rebuild_index()
        if self._index is None:
            return [[] for _ in range(query.size(0))]
        q = query.detach().cpu().numpy().astype("float32")
        if self._faiss is not None:
            D, I = self._index.search(q, min(k, len(self.entries)))
        else:
            D = np.linalg.norm(self._index[None] - q[:, None], axis=-1)
            I = np.argsort(D, axis=-1)[:, :k]
            D = np.take_along_axis(D, I, axis=-1)
        return [[self.entries[i] for i in row if 0 <= i < len(self.entries)]
                for row in I]

    def aggregate_prior(
        self,
        query: torch.Tensor,
        k: int = 3,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Return precision-weighted mean/logvar over k retrieved priors.

        Falls back to None if memory is empty (caller skips Bayesian fusion).
        """
        retrieved = self.retrieve(query, k=k)
        if all(len(r) == 0 for r in retrieved):
            return None
        B, d = query.shape
        means, logvars = [], []
        for r in retrieved:
            if not r:
                means.append(np.zeros(d, dtype="float32"))
                logvars.append(np.zeros(d, dtype="float32"))
                continue
            mu = np.stack([e.region_mean for e in r])
            lv = np.stack([e.region_logvar for e in r])
            prec = np.exp(-lv)                              # 1/var
            mu_w = (mu * prec).sum(0) / prec.sum(0)
            var_w = 1.0 / prec.sum(0)
            means.append(mu_w)
            logvars.append(np.log(var_w + 1e-6))
        mean = torch.from_numpy(np.stack(means)).to(query.device)
        logvar = torch.from_numpy(np.stack(logvars)).to(query.device)
        return mean, logvar
