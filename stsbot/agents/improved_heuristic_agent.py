"""İyileştirilmiş heuristik (v2). HeuristicAgent (v1) aynen korunur; bu sınıf onun üstüne üç kural ekler.
Canlı oyun log'larında (20 Aralık) görülen iki eksikten çıktı: v1 hiç iksir kullanmıyor ve çok düşmanlı
savaşta alan saldırısıyla bitecek turu tek hedefli kartla oynuyor.

Yeni öncelik sırası (her adımda ilk uyan kural; v1'in kuralları değişmeden arkadan gelir):
  A. Bir alan saldırısı (Cleave, Thunderclap, Whirlwind, Immolate, Reaper) yaşayan BÜTÜN düşmanları bu
     hamlede öldürüyorsa onu oyna.
  B. Acil durum iksiri: gelen hasar block'u aşıp HP'yi %30'un altına indirecekse ya da öldürecekse
     savunma/iyileştirme iksiri.
  C. Elite ve boss savaşının 1. turunda saldırı/güç iksirleri (hedefliyse en yüksek HP'li düşmana).
  1-6. v1'in kuralları. Tek fark: çok düşmanlı savaşta "öldürebiliyorsan öldür" adayları sıralanırken
     alan saldırısının öldürdüğü düşman sayısı önce gelir; Whirlwind enerji kadar vurur.

Adalet: v1 gibi sadece gözlemde olan bilgiyi kullanır (çekme sırası, RNG yok).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from stsbot.actions import LAYOUT, incoming_damage
from stsbot.agents.heuristic_agent import AOE, HeuristicAgent

OPENING_POTIONS = ["STRENGTH_POTION", "FEAR_POTION", "WEAK_POTION", "CULTIST_POTION", "ANCIENT_POTION",
                   "DEXTERITY_POTION", "ESSENCE_OF_STEEL", "LIQUID_BRONZE", "HEART_OF_IRON", "SPEED_POTION",
                   "FLEX_POTION", "DUPLICATION_POTION", "FIRE_POTION", "EXPLOSIVE_POTION", "POWER_POTION",
                   "ATTACK_POTION", "SKILL_POTION", "SWIFT_POTION", "COLORLESS_POTION",
                   "BLESSING_OF_THE_FORGE", "DISTILLED_CHAOS"]
EMERGENCY_POTIONS = ["BLOCK_POTION", "BLOOD_POTION", "FRUIT_JUICE", "REGEN_POTION", "GHOST_IN_A_JAR",
                     "ANCIENT_POTION", "WEAK_POTION", "LIQUID_BRONZE", "ESSENCE_OF_STEEL", "DEXTERITY_POTION"]
TARGET_HIGH = {"FEAR_POTION", "WEAK_POTION", "FIRE_POTION"}


class ImprovedHeuristicAgent(HeuristicAgent):
    use_aoe = True          # kural A + çok düşmanlı öldürme önceliği (ablasyon için kapatılabilir)
    use_potions = True      # kural B + C

    def _aoe_damage(self, s: dict, h: int, t: int) -> int:
        per = self._damage(s, h, t)
        if s["hand"][h]["name"] == "WHIRLWIND":
            per *= max(0, s["energy"])
        return per

    def _potion_actions(self, table, valid, s, names: List[str], alive: List[int]) -> Optional[int]:
        by_slot = {}
        for a in valid:
            sa = table[a]
            if sa[0] == 1:
                by_slot.setdefault(sa[1], []).append((sa[2], int(a)))
        for want in names:
            for slot, opts in by_slot.items():
                if s["potions"][slot] != want:
                    continue
                if want in TARGET_HIGH and alive:
                    tgt = max(alive, key=lambda i: s["enemies"][i]["hp"])
                    pick = [a for t, a in opts if t == tgt]
                    if pick:
                        return pick[0]
                return opts[0][1]
        return None

    def act(self, obs, mask: np.ndarray) -> int:
        s = self.env.battle_state()
        if s["input_state"] == "CARD_SELECT":
            return super().act(obs, mask)
        table = self.env.action_table()
        valid = [a for a in np.flatnonzero(mask)]
        hand = s["hand"]
        alive = [i for i, e in enumerate(s["enemies"]) if e["alive"] and e["targetable"]]

        # A. alan saldırısı herkesi öldürüyorsa
        if alive and self.use_aoe:
            for a in valid:
                sa = table[a]
                if sa[0] != 0 or hand[sa[1]]["name"] not in AOE or hand[sa[1]]["base_damage"] <= 0:
                    continue
                if all(self._aoe_damage(s, sa[1], i) >= s["enemies"][i]["hp"] + s["enemies"][i]["block"]
                       for i in alive):
                    return int(a)

        # B. acil durum iksiri
        exposed = incoming_damage(s) - s["block"]
        if self.use_potions and exposed > 0 and s["hp"] - exposed <= 0.3 * s["max_hp"]:
            a = self._potion_actions(table, valid, s, EMERGENCY_POTIONS, alive)
            if a is not None:
                return a

        # C. elite/boss açılış iksirleri
        if self.use_potions and getattr(self.env, "_etype", "normal") in ("elite", "boss") and s["turn"] == 1:
            a = self._potion_actions(table, valid, s, OPENING_POTIONS, alive)
            if a is not None:
                return a

        # çok düşmanlı savaşta öldürme önceliği: alan saldırısının öldürdüğü düşman sayısı
        if self.use_aoe and len(alive) >= 2:
            energy = s["energy"]
            best = None
            for a in valid:
                sa = table[a]
                if sa[0] != 0 or hand[sa[1]]["type"] != "ATTACK" or hand[sa[1]]["base_damage"] <= 0:
                    continue
                if self._cost(hand[sa[1]], energy) > energy:
                    continue
                if hand[sa[1]]["name"] in AOE:
                    kills = sum(self._aoe_damage(s, sa[1], i) >= s["enemies"][i]["hp"] + s["enemies"][i]["block"]
                                for i in alive)
                else:
                    e = s["enemies"][sa[2]]
                    kills = int(self._damage(s, sa[1], sa[2]) >= e["hp"] + e["block"])
                if kills >= 2 and (best is None or kills > best[0]):
                    best = (kills, int(a))
            if best is not None:
                return best[1]

        return super().act(obs, mask)
