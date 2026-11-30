"""Kamp ateşi (Karar 10A). Eşik rota planlayıcının ProjectedParams.rest_if_below ile AYNI.
HP < %70 -> rest, değilse smith. Smith hedefi: önce upgrade'siz Bash, sonra kart değeri en yüksek.
"""
from __future__ import annotations

from typing import List

from stsbot.rules.card_pick import card_value

REST_IF_BELOW = 0.70


def campfire_choice(hp: int, max_hp: int) -> str:
    return "rest" if hp < REST_IF_BELOW * max_hp else "smith"


def smith_target(cards: List[str]) -> int:
    """cards: upgrade edilebilir kartların listesi (smith ekranının gösterdiği sırayla).
    Dönüş: bu listedeki indeks."""
    if "BASH" in cards:
        return cards.index("BASH")
    order = sorted(range(len(cards)), key=lambda i: (-card_value(cards[i]),
                                                     cards[i] in ("STRIKE_RED", "DEFEND_RED"), i))
    return order[0] if order else 0
