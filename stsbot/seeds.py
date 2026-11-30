"""Seed yönetimi (Karar 9 + hile önleme 3).
- Test (200) ve validasyon (50) seed'leri configs/seeds.json'da sabit.
- Eğitimde her episode YENİ rastgele seed; val/test seed'leri asla eğitimde kullanılmaz.
"""
from __future__ import annotations

import json
import os
import random
from typing import List, Set

from stsbot.config import ROOT


def load_fixed_seeds() -> dict:
    with open(os.path.join(ROOT, "configs", "seeds.json")) as f:
        return json.load(f)


class TrainingSeedSampler:
    def __init__(self, rng_seed: int):
        fixed = load_fixed_seeds()
        self._excluded: Set[int] = set(fixed["validation"]) | set(fixed["test"])
        self._rng = random.Random(rng_seed)

    def next(self) -> int:
        while True:
            s = self._rng.randrange(1, 2**62)
            if s not in self._excluded:
                return s


def validation_seeds() -> List[int]:
    return load_fixed_seeds()["validation"]


def test_seeds() -> List[int]:
    return load_fixed_seeds()["test"]
