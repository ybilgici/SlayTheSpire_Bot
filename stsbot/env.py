"""StsAct1-v0: Gymnasium ortamı (sözleşme: stsbot/interfaces.py, bölüm 4).

Faz 1 (Karar 1): episode = tek savaş. Başlangıç, heuristik run'lardan toplanan dosyadan
                 (data/phase1_starts.json.gz: seed + trace) tekrar oynatılarak kurulur;
                 türler 50/25/25 (normal/elite/boss) örneklenir (A5). Ezberlemeyi önlemek için
                 her kullanımda çekme destesi ve savaş RNG'leri yeniden karıştırılır.
Faz 2:           episode = tam Act 1. Savaş dışını kurallar oynar (game_driver.py).
                 Bitiş: Act 1 boss'u yenilince (act1_complete) ya da ölünce.
Ödül: reward.py, her savaş sonunda; diğer adımlarda 0.
HİLE ÖNLEME (4): ajan sadece numpy dizisi görür; GameContext/BattleContext dışarı verilmez.
"""
from __future__ import annotations

import gzip
import json
import os
import random
from typing import Optional

import gymnasium as gym
import numpy as np

from stsbot.actions import LAYOUT, build_mask
from stsbot.config import ROOT, load_config
from stsbot.game_driver import GameDriver, replay
from stsbot.interfaces import OBS_DIM, PRIV_DIM
from stsbot.observation import build_observation, build_privileged
from stsbot.reward import combat_reward
from stsbot.seeds import TrainingSeedSampler
from stsbot.sim_state import to_battle_state

DEFAULT_STARTS = os.path.join(ROOT, "data", "phase1_starts.json.gz")
PHASE1_MIX = {"normal": 0.50, "elite": 0.25, "boss": 0.25}          # A5


def load_starts(path: str = DEFAULT_STARTS) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


class StsAct1Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[dict] = None, phase: int = 2, asymmetric: bool = False,
                 rng_seed: int = 0, fixed_seeds=None, starts_path: Optional[str] = None,
                 strict: bool = True, driver_kwargs: Optional[dict] = None):
        """fixed_seeds: validasyon/test seed listesi (faz 2); None ise her episode yeni eğitim seed'i.
        strict: maskeli aksiyon gelirse hata (eğitim); False ise tur bitirir (check_env için).
        driver_kwargs: faz 2'de GameDriver'a geçirilir (ölçüm araçları: hp_model, planner_config,
        planner_overrides). Eğitimde verilmez."""
        self.driver_kwargs = driver_kwargs or {}
        self.cfg = cfg or load_config("configs/default.yaml")      # yöntem dosyası olmadan ortak ayarlar
        self.phase, self.asymmetric, self.strict = phase, asymmetric, strict
        self.action_space = gym.spaces.Discrete(LAYOUT.n)
        box = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.observation_space = (gym.spaces.Dict({"obs": box, "priv": gym.spaces.Box(-np.inf, np.inf, (PRIV_DIM,), np.float32)})
                                  if asymmetric else box)
        self._rng = random.Random(rng_seed)
        self._sampler = TrainingSeedSampler(rng_seed) if fixed_seeds is None else None
        self._fixed = list(fixed_seeds) if fixed_seeds is not None else None
        self._starts = None
        if phase == 1:
            self._starts = load_starts(starts_path or DEFAULT_STARTS)
            self._by_type = {t: [i for i, s in enumerate(self._starts["starts"]) if s[2] == t] for t in PHASE1_MIX}
        self.driver: Optional[GameDriver] = None
        self.bc = None

    # ------------------------------------------------------------ yardımcılar
    def _next_seed(self) -> int:
        if self._sampler is not None:
            return self._sampler.next()
        if not self._fixed:
            raise RuntimeError("sabit seed listesi bitti")
        return self._fixed.pop(0)

    def _refresh(self):
        s = self.bc.state()
        draw = self.bc.draw_order() if self.asymmetric else None
        self._raw = s
        self._bs, sel_acts = to_battle_state(s, self._etype, draw)
        self._mask, self._table = build_mask(s, self.bc.actions(), sel_acts, LAYOUT, self.bc.card_damage)

    def _obs(self):
        o = build_observation(self._bs)
        if not self.asymmetric:
            return o
        return {"obs": o, "priv": build_privileged(self._bs)}

    def _begin_battle(self):
        self.bc, self._etype = self.driver.start_battle()
        self._hp_start = self.driver.gc.cur_hp
        self._refresh()

    def _start_next_battle(self) -> bool:
        """Sıradaki savaşa kadar ilerler ve başlatır. False: oyun bitti / Act 1 bitti.
        Başlar başlamaz biten savaşlar (ör. Neow's Lament ile 1 HP'lik düşmanı bir relic öldürünce)
        ajana gösterilmeden atlanır; ödül verilmez."""
        self._auto_boss_win = False
        while self.driver.advance_to_battle():
            self.bc, self._etype = self.driver.start_battle()
            if self.bc.outcome == "UNDECIDED":
                self._hp_start = self.driver.gc.cur_hp
                self._refresh()
                return True
            self.driver.end_battle(self.bc)
            if self._etype == "boss":
                self._auto_boss_win = self.bc.outcome == "PLAYER_VICTORY"
                return False
        return False

    # ------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:                                   # aynı seed -> aynı episode (Gymnasium kuralı)
            self._rng = random.Random(seed)
            if self._sampler is not None:
                self._sampler = TrainingSeedSampler(seed)
        if self.phase == 1:
            self._reset_phase1()
        else:
            while True:
                game_seed = self._next_seed()
                self.driver = GameDriver(game_seed, **self.driver_kwargs)
                if self._start_next_battle():
                    break                                      # (savaşsız biten seed: çok nadir, sıradakine geç)
        return self._obs(), {}

    def _reset_phase1(self):
        r = self._rng.random()
        acc = 0.0
        pool = None
        for t, p in PHASE1_MIX.items():
            acc += p
            if r <= acc and self._by_type.get(t):
                pool = self._by_type[t]
                break
        pool = pool or [i for lst in self._by_type.values() for i in lst]
        run_id, cut, etype, _enc = self._starts["starts"][self._rng.choice(pool)]
        run = self._starts["runs"][run_id]
        trace = [tuple(op) for op in run["trace"][:cut]]
        gc, _ = replay(run["seed"], trace)
        self.driver = GameDriver(run["seed"])
        self.driver.gc, self.driver.trace = gc, trace
        self.bc, _ = self.driver.start_battle()
        self._etype = etype
        self._hp_start = gc.cur_hp
        # Aynı başlangıç tekrar seçilirse ezberlenmesin: çekme destesi ve RNG'ler yeniden karıştırılır
        # (oyuncunun gördüğü başlangıç eli ve düşmanların ilk niyeti aynı kalır).
        self.bc.randomize_hidden(self._rng.randrange(2**62))
        self._refresh()

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def step(self, action):
        action = int(action)
        if not self._mask[action]:
            if self.strict:
                raise ValueError(f"maskeli aksiyon seçildi: {action} {LAYOUT.decode(action)}")
            action = LAYOUT.end_turn if self._mask[LAYOUT.end_turn] else int(np.flatnonzero(self._mask)[0])
        self.driver.battle_step(self.bc, self._table[action])

        if self.bc.outcome == "UNDECIDED":
            self._refresh()
            if not self._mask.any():
                # Simülatörün desteklemediği bir seçim durumu (çok nadir): episode kesilir (truncated),
                # ödül verilmez, info'da işaretlenir. Eğitim çökmez.
                return self._obs(), 0.0, False, True, {"sim_stuck": True, "game_seed": self.driver.seed}
            return self._obs(), 0.0, False, False, {}
        return self._finish_battle()

    def _finish_battle(self):
        gc = self.driver.gc
        won = self.bc.outcome == "PLAYER_VICTORY"
        hp_before_heal = self.bc.hp if won else 0               # Burning Blood'dan ÖNCE (ölçümler için)
        self.driver.end_battle(self.bc)
        hp_end = gc.cur_hp if won else 0                       # Burning Blood'dan SONRA
        reward = combat_reward(won, self._hp_start, hp_end, gc.max_hp, self.cfg["reward"])
        info = dict(combat_end=True, won=won, hp_start=self._hp_start, hp_end=hp_end, max_hp=gc.max_hp,
                    encounter=self._raw["encounter"], encounter_type=self._etype,
                    floor=gc.floor_num, game_seed=self.driver.seed, hp_end_before_heal=hp_before_heal)
        terminated = (not won) or self.phase == 1
        act1_complete = won and self._etype == "boss"
        if self.phase == 2 and won and not act1_complete:
            if not self._start_next_battle():
                terminated = True                              # oyun savaş dışında bitti (nadir)
                act1_complete = self._auto_boss_win
        if act1_complete:
            terminated = True
        if terminated and self.phase == 2:
            info.update(act1_complete=act1_complete, floor_reached=gc.floor_num,
                        elites=self.driver.stats["elites"], rests=self.driver.stats["rests"],
                        smiths=self.driver.stats["smiths"])
        return self._obs(), float(reward), terminated, False, info

    # ------------------------------------------------------------ baseline'lar ve araçlar için
    def battle_state(self) -> dict:
        """Ham simülatör durumu (heuristik ajan için). Ajanlara verilmez."""
        return self._raw

    def action_table(self) -> dict:
        return dict(self._table)
