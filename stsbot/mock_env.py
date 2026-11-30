"""MockStsEnv: gerçek env (Yiğit) hazır olana kadar Süleyman ve Ege'nin kullandığı SAHTE ortam.
Gözlem/aksiyon uzayları, action_masks() ve info anahtarları gerçek env ile BİREBİR aynı (sözleşme).
İçerik oyuncak: her adımda bir "iyi aksiyon" var, gözlemde ipucu olarak duruyor; savaşı kazanmak
iyi aksiyon oranına bağlı. Amaç oyun değil, eğitim/log/değerlendirme hattının uçtan uca çalışması:
PPO ve DQN burada öğrenmiyorsa hata env'de değil, öğrenme kodundadır.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from stsbot.interfaces import (MAX_ENEMIES, MAX_HAND, MAX_POTIONS, MAX_SELECT, OBS_DIM, OBS_SLICES,
                               PRIV_DIM)

N_ACTIONS = MAX_HAND * MAX_ENEMIES + MAX_POTIONS * MAX_ENEMIES + 1 + MAX_SELECT   # = 76 (actions.py)
END_TURN = MAX_HAND * MAX_ENEMIES + MAX_POTIONS * MAX_ENEMIES


class MockStsEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, phase: int = 1, asymmetric: bool = False, steps_per_combat: int = 20,
                 combats_per_act: int = 5, seed: int = 0, strict: bool = True):
        self.phase, self.asymmetric, self.strict = phase, asymmetric, strict
        self.T, self.K = steps_per_combat, combats_per_act
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        box = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        if asymmetric:
            self.observation_space = gym.spaces.Dict(
                {"obs": box, "priv": gym.spaces.Box(-np.inf, np.inf, (PRIV_DIM,), np.float32)})
        else:
            self.observation_space = box
        self._rng = np.random.default_rng(seed)
        self._hint_base = OBS_SLICES["hand"].start

    # ------------------------------------------------------------ yardımcılar
    def _new_step(self):
        n_valid = self._rng.integers(3, 12)
        valid = self._rng.choice(N_ACTIONS - 1, n_valid, replace=False)
        self._mask = np.zeros(N_ACTIONS, bool)
        self._mask[valid] = True
        self._mask[END_TURN] = True
        self._good = int(self._rng.choice(valid))

    def _obs(self):
        o = self._rng.normal(0, 0.1, OBS_DIM).astype(np.float32)
        o[self._hint_base + self._good] = 1.0                 # öğrenilebilir ipucu
        if not self.asymmetric:
            return o
        p = np.zeros(PRIV_DIM, np.float32)
        p[0] = self._good_count / max(1, self._t)              # critic'e "gizli" bilgi
        return {"obs": o, "priv": p}

    # ------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = self._good_count = 0
        self._combat, self._hp, self._max_hp = 0, 80, 80
        self._ep = {"elites": 0, "rests": 0, "smiths": 0}
        self._new_step()
        return self._obs(), {}

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def step(self, action):
        if not self._mask[action]:
            if self.strict:                                    # eğitimde: maske hatasını yakala
                raise ValueError(f"maskeli aksiyon seçildi: {action}")
            action = END_TURN                                  # strict=False: geçersiz -> tur bitir
        self._t += 1
        self._good_count += int(action == self._good)
        reward, terminated, info = 0.0, False, {}
        if self._t >= self.T:                                  # savaş sonu
            frac = self._good_count / self.T
            won = frac >= 0.4
            hp_start = self._hp
            lost = int(round((1 - frac) * 40))
            hp_end = max(0, hp_start - lost) if won else 0
            reward = (1 + hp_end / self._max_hp - 2 * (min(lost, hp_start) / self._max_hp) ** 2) if won else -2.0
            info.update(combat_end=True, won=won, hp_start=hp_start, hp_end=hp_end,
                        max_hp=self._max_hp, encounter="MOCK", encounter_type="normal",
                        floor=self._combat + 1, game_seed=0)
            self._combat += 1
            self._hp = min(self._max_hp, hp_end + 6)
            self._t = self._good_count = 0
            terminated = (not won) or self.phase == 1 or self._combat >= self.K
            if terminated and self.phase == 2:
                info.update(act1_complete=won and self._combat >= self.K,
                            floor_reached=self._combat, **self._ep)
        self._new_step()
        return self._obs(), reward, terminated, False, info
