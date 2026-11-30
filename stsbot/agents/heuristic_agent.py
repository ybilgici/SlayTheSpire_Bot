"""Heuristik baseline (Karar 7A). Ayrıca faz 1 başlangıçlarını toplar ve HP kayıplarını ölçmek için
kullanılır (Karar 1, 11, A1).

Öncelik sırası (her adımda ilk uyan kural):
  1. Bir düşmanı bu tur öldürebiliyorsan (kalan enerjiyle saldırı toplamı >= HP + block) ona saldır
  2. Düşman Vulnerable değilse ve enerji yetiyorsa Bash
  3. Gelen hasar > block ise açığı kapatana kadar block kartı
  4. Bu tur saldırı gelmiyorsa power kartı
  5. Kalan enerjiyle enerji başına en çok hasar veren saldırı; hedef en düşük HP
  6. Tur bitir
İksir kullanmaz; kart seçim ekranında ilk geçerli seçenek.

Sözleşmedeki Policy arayüzü: act(obs, mask) -> int. Heuristik ajan yapılandırılmış duruma ihtiyaç
duyduğu için env'i (env.battle_state(), env.bc, env.action_table()) okur; ajanlar arası adalet için
gözlemde olmayan hiçbir bilgiyi KULLANMAZ (çekme sırası, RNG yok).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from stsbot.actions import LAYOUT, incoming_damage

# (temel block, upgrade'li block). Dexterity/Frail simülatörün card_block'u ile uygulanır.
BLOCK = {"DEFEND_RED": (5, 8), "SHRUG_IT_OFF": (8, 11), "IRON_WAVE": (5, 7), "TRUE_GRIT": (7, 9),
         "FLAME_BARRIER": (12, 16), "GHOSTLY_ARMOR": (10, 13), "POWER_THROUGH": (15, 20),
         "IMPERVIOUS": (30, 40), "SENTINEL": (5, 8)}
HITS = {"TWIN_STRIKE": (2, 2), "SWORD_BOOMERANG": (3, 4), "PUMMEL": (4, 5)}
AOE = {"CLEAVE", "THUNDERCLAP", "IMMOLATE", "WHIRLWIND", "REAPER"}
SKIP_POWERS = {"COMBUST", "BRUTALITY"}          # kendine hasar veren power'ları baseline oynamaz


class HeuristicAgent:
    def __init__(self, env):
        self.env = env

    # ------------------------------------------------------------ yardımcılar
    def _hits(self, c: dict) -> int:
        h = HITS.get(c["name"])
        return (h[1] if c["upgraded"] else h[0]) if h else 1

    def _damage(self, s: dict, h: int, t: int) -> int:
        c = s["hand"][h]
        if c["base_damage"] <= 0:
            return 0
        per = self.env.bc.card_damage(h, t)
        if c["name"] in AOE:
            return per                                        # hedef başına
        return per * self._hits(c)

    def _block(self, c: dict) -> int:
        b = BLOCK.get(c["name"])
        if not b:
            return 0
        return self.env.bc.card_block(b[1] if c["upgraded"] else b[0])

    @staticmethod
    def _cost(c: dict, energy: int) -> int:
        return energy if c["cost"] < 0 else c["cost"]        # X kart: bütün enerji

    # ------------------------------------------------------------ karar
    def act(self, obs, mask: np.ndarray) -> int:
        s = self.env.battle_state()
        table = self.env.action_table()
        valid = [a for a in np.flatnonzero(mask)]
        if s["input_state"] == "CARD_SELECT":
            sel = [a for a in valid if a >= LAYOUT.select_base]
            return int(sel[0] if sel else valid[0])

        cards: Dict[Tuple[int, int], int] = {}                # (el, hedef) -> aksiyon indeksi
        for a in valid:
            sa = table[a]
            if sa[0] == 0:
                cards[(sa[1], sa[2])] = int(a)
        end = LAYOUT.end_turn
        energy = s["energy"]
        hand = s["hand"]
        alive = [i for i, e in enumerate(s["enemies"]) if e["alive"] and e["targetable"]]

        def options(pred) -> List[Tuple[int, int, int]]:
            return [(h, t, a) for (h, t), a in cards.items() if pred(hand[h])]

        attacks = options(lambda c: c["type"] == "ATTACK" and c["base_damage"] > 0)

        # 1. öldürebiliyorsan öldür
        for t in sorted(alive, key=lambda i: s["enemies"][i]["hp"]):
            e = s["enemies"][t]
            need = e["hp"] + e["block"]
            cand = [(h, a) for (h, tt, a) in attacks if tt == t or hand[h]["name"] in AOE]
            cand.sort(key=lambda x: -self._damage(s, x[0], t))
            total, budget = 0, energy
            for h, _ in cand:
                c = self._cost(hand[h], energy)
                if c <= budget:
                    total += self._damage(s, h, t)
                    budget -= c
            if cand and total >= need:
                return cand[0][1]

        # 2. önce Bash
        for (h, t, a) in options(lambda c: c["name"] == "BASH"):
            if "VULNERABLE" not in s["enemies"][t]["statuses"] and energy >= self._cost(hand[h], energy):
                return a

        # 3. gelen hasarı karşıla (Gremlin Nob öfkeliyken skill oynamak ona Strength verir -> block yok)
        gap = incoming_damage(s) - s["block"]
        nob_angry = any(e["alive"] and e["name"] == "GREMLIN_NOB" and "ENRAGE" in e["statuses"]
                        for e in s["enemies"])
        if gap > 0 and not nob_angry:
            blocks = options(lambda c: c["name"] in BLOCK)
            if blocks:
                blocks.sort(key=lambda x: -self._block(hand[x[0]]) / max(1, self._cost(hand[x[0]], energy)))
                return blocks[0][2]

        # 4. saldırı yoksa kurulum
        if incoming_damage(s) == 0:
            powers = options(lambda c: c["type"] == "POWER" and c["name"] not in SKIP_POWERS)
            if powers:
                return powers[0][2]

        # 5. enerji başına en çok hasar, hedef en düşük HP
        if attacks and alive:
            low = min(alive, key=lambda i: s["enemies"][i]["hp"])
            scored = []
            for (h, t, a) in attacks:
                if t != low and hand[h]["needs_target"]:
                    continue
                dmg = (sum(self._damage(s, h, i) for i in alive) if hand[h]["name"] in AOE
                       else self._damage(s, h, t))
                scored.append((dmg / max(1, self._cost(hand[h], energy)), a))
            if scored:
                return max(scored)[1]

        # 6. tur bitir
        return end if mask[end] else int(valid[0])
