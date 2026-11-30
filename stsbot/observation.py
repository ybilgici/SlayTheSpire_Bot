"""Gözlem (Karar 3: el yapımı sabit vektör). BattleState -> numpy dizisi. Simülatörden ve gerçek
oyundan ajana giden TEK yol burası (sim_state.py ve real_game/adapter.py ikisi de BattleState üretir).

HİLE ÖNLEME (1): `obs` sadece oyuncunun ekranda görebildiğini içerir.
  - Çekme / atılan / exhaust desteleri SAYIM olarak (sıra bilgisi yapısal olarak yok).
  - `priv` (sadece asymmetric critic): çekme destesinin üstteki k kartı. Gerçek oyunda sıfır.
Niyetler iki tarafta da aynı kaba kategorilere indirgenir (simülatör ayrıntılı niyet türü vermiyor):
ATTACK ailesi -> ATTACK, NONE/ESCAPE/SLEEP/STUN aynen, geri kalanı -> UNKNOWN.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np

from stsbot import vocab
from stsbot.interfaces import (CARD_SLOT, ENCOUNTER_TYPES, ENEMY_SLOT, INTENTS, MAX_ENEMIES, MAX_HAND,
                               MAX_POTIONS, MAX_SELECT, N_CARDS, N_INT, N_MON, N_POT,
                               N_REL, OBS_DIM, OBS_SLICES, PRIV_DIM, PRIV_TOP_K, BattleState, CardState)

_IDX = {k: {n: i for i, n in enumerate(lst)} for k, lst in [
    ("card", vocab.CARDS), ("mon", vocab.MONSTERS), ("rel", vocab.RELICS), ("pot", vocab.POTIONS),
    ("pst", vocab.PLAYER_STATUSES), ("mst", vocab.MONSTER_STATUSES), ("int", INTENTS)]}
_ENC = {n: i for i, n in enumerate(ENCOUNTER_TYPES)}
_ATTACK_FAMILY = {"ATTACK", "ATTACK_BUFF", "ATTACK_DEBUFF", "ATTACK_DEFEND"}
_KEEP = {"NONE", "ESCAPE", "SLEEP", "STUN"}


def card_index(name: str) -> int:
    return _IDX["card"].get(name, 0)                       # 0 = OTHER


def coarse_intent(intent: str) -> str:
    if intent in _ATTACK_FAMILY:
        return "ATTACK"
    return intent if intent in _KEEP else "UNKNOWN"


def _card_slot(v: np.ndarray, base: int, c: CardState) -> None:
    v[base + card_index(c.name)] = 1.0
    o = base + N_CARDS
    v[o] = c.cost / 3.0
    v[o + 1] = float(c.upgraded)
    v[o + 2] = float(c.playable)
    v[o + 3] = 1.0                                         # slot dolu


def _counts(v: np.ndarray, base: int, pile: List[str]) -> None:
    for name, n in Counter(pile).items():
        v[base + card_index(name)] += n / 5.0


def _statuses(v: np.ndarray, base: int, sts: Dict[str, int], index: Dict[str, int]) -> None:
    for name, val in sts.items():
        i = index.get(name)
        if i is not None:
            v[base + i] = val / 10.0


def build_observation(s: BattleState) -> np.ndarray:
    v = np.zeros(OBS_DIM, dtype=np.float32)

    b = OBS_SLICES["player"].start
    v[b:b + 5] = [s.hp / max(1, s.max_hp), s.max_hp / 100.0, s.block / 50.0, s.energy / 5.0, s.turn / 20.0]
    _statuses(v, b + 5, s.player_statuses, _IDX["pst"])

    b = OBS_SLICES["hand"].start
    for i, c in enumerate(s.hand[:MAX_HAND]):
        _card_slot(v, b + i * CARD_SLOT, c)

    _counts(v, OBS_SLICES["draw_counts"].start, s.draw_pile)
    _counts(v, OBS_SLICES["discard_counts"].start, s.discard_pile)
    _counts(v, OBS_SLICES["exhaust_counts"].start, s.exhaust_pile)

    b = OBS_SLICES["enemies"].start
    for i, e in enumerate(s.enemies[:MAX_ENEMIES]):
        if not e.alive:
            continue
        o = b + i * ENEMY_SLOT
        v[o] = 1.0
        v[o + 1 + _IDX["mon"].get(e.name, 0)] = 1.0
        o2 = o + 1 + N_MON
        v[o2:o2 + 5] = [e.hp / max(1, e.max_hp), e.hp / 100.0, e.block / 50.0,
                        e.intent_damage / 50.0, e.intent_hits / 5.0]
        v[o2 + 5 + _IDX["int"][coarse_intent(e.intent)]] = 1.0
        _statuses(v, o2 + 5 + N_INT, e.statuses, _IDX["mst"])

    b = OBS_SLICES["relics"].start
    for name, counter in s.relics.items():
        i = _IDX["rel"].get(name, 0)
        v[b + i] = 1.0
        if counter is not None and counter >= 0:
            v[b + N_REL + i] = counter / 10.0

    b = OBS_SLICES["potions"].start
    for p, name in enumerate(s.potions[:MAX_POTIONS]):
        if name is not None:
            v[b + p * N_POT + _IDX["pot"].get(name, 0)] = 1.0

    b = OBS_SLICES["context"].start
    v[b + _ENC.get(s.encounter_type, 0)] = 1.0
    v[b + len(ENCOUNTER_TYPES)] = s.floor / 16.0
    v[b + len(ENCOUNTER_TYPES) + 1] = float(s.select_mode)

    b = OBS_SLICES["select"].start
    if s.select_mode:
        for i, c in enumerate(s.select_options[:MAX_SELECT]):
            _card_slot(v, b + i * CARD_SLOT, c)
    return v


def build_privileged(s: BattleState) -> np.ndarray:
    """Sadece asymmetric critic. draw_order_top yoksa (gerçek oyun) sıfır vektör."""
    p = np.zeros(PRIV_DIM, dtype=np.float32)
    for k, name in enumerate((s.draw_order_top or [])[:PRIV_TOP_K]):
        p[k * N_CARDS + card_index(name)] = 1.0
    return p
