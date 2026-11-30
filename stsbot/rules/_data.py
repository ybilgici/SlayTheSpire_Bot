"""Kural modüllerinin okuduğu veri dosyaları (sözleşme bölüm 7). Dosya yoksa None -> güvenli varsayılan."""
from __future__ import annotations

import json
import os
from functools import lru_cache

import yaml

from stsbot.config import ROOT


@lru_cache(maxsize=None)
def load_json(rel_path: str):
    p = os.path.join(ROOT, rel_path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_yaml(rel_path: str):
    p = os.path.join(ROOT, rel_path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return yaml.safe_load(f)


def card_values():
    """data/card_values.json (Süleyman, A1): {"KART": değer}. Yoksa None."""
    return load_json("data/card_values.json")
