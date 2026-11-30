"""Simülatör savaş durumu (BattleContext.state() dict'i) -> sözleşmedeki BattleState.

Gerçek oyun tarafında Ege'nin adaptörü aynı BattleState'i CommunicationMod JSON'undan üretir;
observation.py ikisini ayırt etmez.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from stsbot.interfaces import MAX_POTIONS, MAX_SELECT, BattleState, CardState, EnemyState

SimAction = Tuple[int, int, int]


def dedup_select_options(options: List[dict]) -> Tuple[List[CardState], List[SimAction]]:
    """Kart seçim seçeneklerini (kart, upgrade) bazında tekilleştirir; en fazla MAX_SELECT.
    Aynı kartın iki kopyasından hangisinin seçildiği oyunu değiştirmez."""
    seen, cards, acts = set(), [], []
    for o in options:
        key = (o["name"], o["upgraded"])
        if key in seen:
            continue
        seen.add(key)
        cards.append(CardState(o["name"], o.get("cost", 0), o["upgraded"], True, False))
        acts.append(tuple(o["action"]))
        if len(cards) >= MAX_SELECT:
            break
    return cards, acts


def to_battle_state(s: dict, encounter_type: str, draw_order: Optional[List[str]] = None
                    ) -> Tuple[BattleState, List[SimAction]]:
    """(BattleState, seçim slotu -> simülatör aksiyonu)."""
    hand = [CardState(c["name"], c["cost"], c["upgraded"], c["playable"], c["needs_target"]) for c in s["hand"]]
    enemies = [EnemyState(e["name"], e["hp"], e["max_hp"], e["block"], e["intent"], e["intent_damage"],
                          e["intent_hits"], dict(e["statuses"]), e["alive"]) for e in s["enemies"]]
    potions = list(s["potions"])[:MAX_POTIONS]
    potions += [None] * (MAX_POTIONS - len(potions))
    select_mode = s["input_state"] == "CARD_SELECT"
    sel_cards, sel_acts = dedup_select_options(s["select_options"]) if select_mode else ([], [])
    bs = BattleState(
        hp=s["hp"], max_hp=s["max_hp"], block=s["block"], energy=s["energy"], turn=s["turn"],
        player_statuses=dict(s["player_statuses"]), hand=hand,
        draw_pile=list(s["draw_pile"]), discard_pile=list(s["discard_pile"]),
        exhaust_pile=list(s["exhaust_pile"]), enemies=enemies, relics=dict(s["relics"]),
        potions=potions, encounter_type=encounter_type, floor=s["floor"],
        select_mode=select_mode, select_options=sel_cards, draw_order_top=draw_order)
    return bs, sel_acts
