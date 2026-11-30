"""Random baseline (şablonda zorunlu): her adımda GEÇERLİ aksiyonlar arasından eşit olasılıkla."""
from __future__ import annotations

import numpy as np


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask: np.ndarray) -> int:
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise RuntimeError("geçerli aksiyon yok (maske hatası)")
        return int(self.rng.choice(valid))
