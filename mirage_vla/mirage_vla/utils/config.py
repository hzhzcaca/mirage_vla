"""Tiny YAML config loader with `inherit_from` support and dotted access."""
from __future__ import annotations
import os
from copy import deepcopy
from omegaconf import OmegaConf, DictConfig


def _deep_merge(base: DictConfig, override: DictConfig) -> DictConfig:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, DictConfig) and k in out and isinstance(out[k], DictConfig):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> DictConfig:
    """Load a YAML file, honoring `inherit_from: another.yaml` relative paths."""
    cfg = OmegaConf.load(path)
    base = OmegaConf.create({})
    if "inherit_from" in cfg:
        parent_path = os.path.join(os.path.dirname(path), cfg.pop("inherit_from"))
        base = load_config(parent_path)
    return _deep_merge(base, cfg)


def save_config(cfg: DictConfig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    OmegaConf.save(cfg, path)


if __name__ == "__main__":
    import sys
    cfg = load_config(sys.argv[1])
    print(OmegaConf.to_yaml(cfg))
