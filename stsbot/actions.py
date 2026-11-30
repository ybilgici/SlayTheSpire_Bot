"""Aksiyon uzayı (Karar 2: düz, sabit, maskeli) ve maske.

İndeks düzeni (76 aksiyon):
    [0, 50)    kart oyna:   el slotu i (0-9) × hedef j (0-4)  -> i*5 + j
    [50, 65)   iksir iç:    iksir slotu p (0-2) × hedef j     -> 50 + p*5 + j
    65         tur bitir
    [66, 76)   kart seç:    seçim ekranındaki i. seçenek (Armaments, Headbutt, True Grit...)
Hedefsiz kart/iksir: sadece j = 0 açık. Maske simülatörün geçerli aksiyon listesinden gelir.
Ek maske kuralı (Karar 4): oynanınca HP <= 0 yapacak ya da bu turki görünen düşman hasarıyla
ölüme sokacak HP kartları kapalı (düşmanlar hayattayken; kart son düşmanı öldürecekse açık).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SimAction = Tuple[int, int, int]    # (tür, i1, i2): 0 kart, 1 iksir, 2 seçim, 3 çoklu seçim, 4 tur bitir

# Kendine hasar veren kartlar: oynanınca kaybedilen HP (Karar 4 maskesi)
HP_COST_CARDS: Dict[str, int] = {"OFFERING": 6, "BLOODLETTING": 3, "HEMOKINESIS": 2}


@dataclass(frozen=True)
class ActionLayout:
    max_hand: int = 10
    max_enemies: int = 5
    max_potions: int = 3
    max_select: int = 10

    @property
    def potion_base(self) -> int:
        return self.max_hand * self.max_enemies

    @property
    def end_turn(self) -> int:
        return self.potion_base + self.max_potions * self.max_enemies

    @property
    def select_base(self) -> int:
        return self.end_turn + 1

    @property
    def n(self) -> int:
        return self.select_base + self.max_select

    def card(self, slot: int, target: int = 0) -> int:
        return slot * self.max_enemies + target

    def potion(self, slot: int, target: int = 0) -> int:
        return self.potion_base + slot * self.max_enemies + target

    def select(self, i: int) -> int:
        return self.select_base + i

    def decode(self, a: int):
        """İndeks -> ('card', slot, target) | ('potion', slot, target) | ('end',) | ('select', i)"""
        if a < self.potion_base:
            return ("card", a // self.max_enemies, a % self.max_enemies)
        if a < self.end_turn:
            b = a - self.potion_base
            return ("potion", b // self.max_enemies, b % self.max_enemies)
        if a == self.end_turn:
            return ("end",)
        if a < self.n:
            return ("select", a - self.select_base)
        raise ValueError(a)


LAYOUT = ActionLayout()


def layout_from_cfg(env_cfg: dict) -> ActionLayout:
    return ActionLayout(env_cfg["max_hand"], env_cfg["max_enemies"],
                        env_cfg["max_potions"], env_cfg["max_select"])


def incoming_damage(state: dict) -> int:
    """Bu tur görünen toplam düşman hasarı (niyet × vuruş)."""
    return sum(e["intent_damage"] * e["intent_hits"] for e in state["enemies"]
               if e["alive"] and e["intent"] == "ATTACK")


def hp_card_blocked(state: dict, hand_idx: int, target: int,
                    card_damage: Optional[Callable[[int, int], int]] = None) -> bool:
    """Karar 4 maskesi: True ise bu HP kartı oynanmamalı."""
    card = state["hand"][hand_idx]
    cost = HP_COST_CARDS.get(card["name"])
    if cost is None:
        return False
    hp_after = state["hp"] - cost
    if hp_after <= 0:
        return True                                         # kendini öldürür
    alive = [e for e in state["enemies"] if e["alive"]]
    if not alive:
        return False
    if card_damage is not None and card["needs_target"] and len(alive) == 1:
        e = state["enemies"][target]
        if e["alive"] and card_damage(hand_idx, target) >= e["hp"] + e["block"]:
            return False                                    # son düşmanı öldürür -> hasar gelmez
    exposed = incoming_damage(state) - state["block"]
    return hp_after <= exposed                              # bu turki saldırıyla ölüme sokar


def build_mask(state: dict, sim_actions: List[SimAction], select_map: List[SimAction],
               layout: ActionLayout = LAYOUT,
               card_damage: Optional[Callable[[int, int], int]] = None
               ) -> Tuple[np.ndarray, Dict[int, SimAction]]:
    """Simülatörün geçerli aksiyonları -> (bool maske [76], indeks -> simülatör aksiyonu).
    select_map: kart seçim slotu i -> simülatör aksiyonu (tekilleştirilmiş seçenekler, sim_state)."""
    mask = np.zeros(layout.n, dtype=bool)
    table: Dict[int, SimAction] = {}
    valid = set(sim_actions)
    for (t, i1, i2) in sim_actions:
        if t == 0:
            if i1 >= layout.max_hand or i2 >= layout.max_enemies:
                continue
            if hp_card_blocked(state, i1, i2, card_damage):
                continue
            idx = layout.card(i1, i2)
        elif t == 1:
            if i1 >= layout.max_potions or i2 >= layout.max_enemies:
                continue
            idx = layout.potion(i1, i2)
        elif t == 4:
            idx = layout.end_turn
        else:
            continue
        mask[idx] = True
        table[idx] = (t, i1, i2)
    for k, sa in enumerate(select_map[:layout.max_select]):
        if sa in valid:
            mask[layout.select(k)] = True
            table[layout.select(k)] = sa
    if not mask.any() and sim_actions:                      # güvenlik: HP maskesi her şeyi kapattıysa
        mask[layout.end_turn] = (4, 0, 0) in valid
        if mask[layout.end_turn]:
            table[layout.end_turn] = (4, 0, 0)
    return mask, table
