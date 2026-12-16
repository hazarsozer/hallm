"""Load an experiment (model + training) config from YAML (NFR-1: file-based, not hard-coded).

A config names a `shape` (one of `SHAPES`) or an explicit `model:` block, an `arm` (A0–A3 or an
ablation), an optional `model_overrides:` block (ModelConfig fields set on top of the shape, e.g. E7's
`residual_scale_init`), and an optional `train:` override block. The four arm configs differ ONLY in `arm`, so the
matched-budget control is structurally guaranteed.
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace
from pathlib import Path

import yaml

from hallm.model.config import SHAPES, ModelConfig, arm_config
from hallm.train import TrainConfig


def load_experiment(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    """Return (model_config, train_config) from a YAML experiment file."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "shape" in spec:
        base = SHAPES[spec["shape"]]
    elif "model" in spec:
        base = ModelConfig(**spec["model"])
    else:
        raise ValueError(f"{path}: config must define either `shape` or `model`")
    if "model_overrides" in spec:
        base = _dc_replace(base, **spec["model_overrides"])   # unknown field → TypeError

    model_cfg = arm_config(base, spec.get("arm", "A0"))
    train_cfg = TrainConfig(**spec.get("train", {}))
    train_cfg.block_size = model_cfg.block_size  # keep loader/model block_size in sync
    return model_cfg, train_cfg


def load_vision_experiment(path: str | Path) -> tuple["VisionConfig", "VisionTrainConfig"]:
    """Return (vision_config, vision_train_config) from a YAML experiment file.

    Mirrors `load_experiment`: `vshape` names an entry in `VSHAPES`, `arm` selects the sharing
    flags through the same `arm_config` used by the LM ladder.
    """
    from hallm.model.config import VSHAPES, VisionConfig
    from hallm.vision_train import VisionTrainConfig

    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "vshape" in spec:
        base = VSHAPES[spec["vshape"]]
    elif "model" in spec:
        base = VisionConfig(**spec["model"])
    else:
        raise ValueError(f"{path}: vision config must define either `vshape` or `model`")
    model_cfg = arm_config(base, spec.get("arm", "A0"))
    train_cfg = VisionTrainConfig(**spec.get("train", {}))
    return model_cfg, train_cfg
