"""Config yükleme: configs/default.yaml + yöntem dosyası (ppo.yaml / ppo_asym.yaml / dqn.yaml)."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(method_file: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    with open(os.path.join(ROOT, "configs", "default.yaml")) as f:
        cfg = yaml.safe_load(f)
    path = method_file if os.path.isabs(method_file) else os.path.join(ROOT, method_file)
    with open(path) as f:
        cfg = _merge(cfg, yaml.safe_load(f))
    return _merge(cfg, overrides or {})
