"""Visualization utilities used during training and at paper-figure time.

Includes:
  - manifold_tsne / manifold_umap     2-D scatter of LAM latents colored by task / embodiment
  - plot_action_chunk                 stacked subplots of a per-step action chunk
  - plot_disagreement_trace           S1↔S2 KL over time, with replan ticks marked
  - plot_critic_calibration           reliability diagram for the CWMR critic

All functions return a matplotlib Figure so they can be handed directly to
``Logger.log_figure``.
"""
from __future__ import annotations
from typing import List, Optional, Sequence

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _ensure_mpl():
    if not _HAS_MPL:
        raise RuntimeError("matplotlib not installed; install with `pip install matplotlib`")


# ---------------------------------------------------------------------------
# Manifold scatter
# ---------------------------------------------------------------------------
def manifold_tsne(
    z: np.ndarray,
    labels: Sequence[str],
    title: str = "LAM t-SNE",
    perplexity: float = 30.0,
):
    """t-SNE scatter colored by string label."""
    _ensure_mpl()
    from sklearn.manifold import TSNE
    if len(z) < 10:
        # Too few points for t-SNE — fall back to PCA.
        return manifold_pca(z, labels, title)
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(z) // 4),
                init="pca", random_state=0)
    z2 = tsne.fit_transform(z)
    return _scatter_2d(z2, labels, title)


def manifold_umap(z: np.ndarray, labels: Sequence[str],
                  title: str = "LAM UMAP", n_neighbors: int = 15):
    _ensure_mpl()
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=0)
    z2 = reducer.fit_transform(z)
    return _scatter_2d(z2, labels, title)


def manifold_pca(z: np.ndarray, labels: Sequence[str], title: str = "LAM PCA"):
    _ensure_mpl()
    from sklearn.decomposition import PCA
    z2 = PCA(n_components=2).fit_transform(z)
    return _scatter_2d(z2, labels, title)


def _scatter_2d(z2: np.ndarray, labels: Sequence[str], title: str):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=110)
    unique = sorted(set(labels))
    cmap = plt.get_cmap("tab20", max(20, len(unique)))
    for i, u in enumerate(unique):
        idx = [j for j, l in enumerate(labels) if l == u]
        ax.scatter(z2[idx, 0], z2[idx, 1], s=14, alpha=0.7,
                   color=cmap(i % cmap.N), label=str(u)[:24])
    ax.set_title(title)
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    if len(unique) <= 12:
        ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Action chunk plot
# ---------------------------------------------------------------------------
def plot_action_chunk(
    chunk: np.ndarray,
    labels: Optional[Sequence[str]] = None,
    title: str = "Action chunk",
):
    """chunk: (T, A) numpy array.

    Produces one subplot per dim. Useful for inspecting LAM decoder output.
    """
    _ensure_mpl()
    T, A = chunk.shape
    if labels is None:
        labels = [f"a[{i}]" for i in range(A)]
    fig, axes = plt.subplots(A, 1, figsize=(5, 1.2 * A), sharex=True, dpi=110)
    if A == 1:
        axes = [axes]
    for i in range(A):
        axes[i].plot(np.arange(T), chunk[:, i], lw=1.2)
        axes[i].set_ylabel(labels[i], fontsize=8)
        axes[i].grid(alpha=0.25)
    axes[-1].set_xlabel("step")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Disagreement / replan trace
# ---------------------------------------------------------------------------
def plot_disagreement_trace(
    kl: Sequence[float],
    replan_ticks: Optional[Sequence[int]] = None,
    threshold: Optional[float] = None,
    title: str = "S1 ↔ S2 disagreement",
):
    _ensure_mpl()
    fig, ax = plt.subplots(figsize=(6, 2.4), dpi=110)
    ax.plot(kl, color="C0", lw=1.3, label="KL(S1‖S2)")
    if threshold is not None:
        ax.axhline(threshold, color="C3", ls="--", lw=1.0, label="replan τ")
    if replan_ticks is not None:
        for t in replan_ticks:
            ax.axvline(t, color="C2", lw=0.6, alpha=0.5)
    ax.set_xlabel("tick (5 ms)")
    ax.set_ylabel("KL")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Critic calibration (reliability diagram)
# ---------------------------------------------------------------------------
def plot_critic_calibration(
    predicted: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    title: str = "CWMR critic calibration",
):
    """predicted ∈ [0,1] is V(z, task); actual ∈ {0,1} is observed success."""
    _ensure_mpl()
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.digitize(predicted, edges[1:-1])
    acc = np.zeros(n_bins); conf = np.zeros(n_bins); count = np.zeros(n_bins)
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            acc[b] = actual[mask].mean()
            conf[b] = predicted[mask].mean()
            count[b] = mask.sum()
    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=110)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.bar(centers, acc, width=1 / n_bins, alpha=0.5, edgecolor="black", label="empirical")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="perfect")
    ax.scatter(conf, acc, color="C3", s=10, zorder=5)
    ece = float(np.sum(count * np.abs(acc - conf)) / max(1, count.sum()))
    ax.set_xlabel("predicted success")
    ax.set_ylabel("empirical success")
    ax.set_title(f"{title}  (ECE = {ece:.3f})")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig
