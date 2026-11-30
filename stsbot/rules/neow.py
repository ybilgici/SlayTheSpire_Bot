"""Neow bonusu (Karar 10A): kart çıkar > upgrade > max HP > relic > iksir.
Dezavantajlı seçenekler ve boss relic değiştirme (başlangıç relic'ini kaybettirir) hiç alınmaz.
options: ["BONUS|DRAWBACK", ...], örn. "REMOVE_CARD|NONE".
"""
from __future__ import annotations

from typing import List

PRIORITY = ["REMOVE_CARD", "REMOVE_TWO", "UPGRADE_CARD", "TEN_PERCENT_HP_BONUS",
            "RANDOM_COMMON_RELIC", "THREE_SMALL_POTIONS", "TRANSFORM_CARD", "HUNDRED_GOLD",
            "THREE_ENEMY_KILL", "THREE_CARDS", "ONE_RANDOM_RARE_CARD", "RANDOM_COLORLESS"]


def neow_choice(options: List[str]) -> int:
    parsed = [o.split("|") + ["NONE"] for o in options]
    safe = [i for i, (bonus, drawback, *_) in enumerate(parsed)
            if drawback == "NONE" and bonus != "BOSS_RELIC"]
    for want in PRIORITY:
        for i in safe:
            if parsed[i][0] == want:
                return i
    return safe[0] if safe else 0
