"""Dükkân kuralı (v3). v1 ve v2'de dükkân atlanır (shop=False).

Kapsam yalnızca Act 1 olduğu için Act 1 sonunda kalan altının değeri yoktur: kural parayı harcar.
Her adımda bir alım seçilir; dükkân ekranı her alımdan sonra yeniden değerlendirilir.

Öncelik (ORDER, ölçüm aracıyla seçilir, varsayılan aşağıda):
  remove  : destede lanet varsa her zaman ilk; yoksa Strike/Defend silme
  card    : kart değeri tablosuna göre değeri > 0 olan en değerli kart
  potion  : boş iksir yuvası varsa (v2'de iksir kazancın tamamıydı)
  relic   : herhangi bir relic
Aynı girdiler simülatörde (game_driver) ve canlı oyunda (real_game/adapter) kullanılır.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from stsbot.rules import card_pick

CURSES = {"ASCENDERS_BANE", "CURSE_OF_THE_BELL", "NECRONOMICURSE", "REGRET", "DOUBT", "INJURY", "PAIN",
          "PARASITE", "SHAME", "WRITHE", "DECAY", "CLUMSY", "NORMALITY"}
BASICS = ("STRIKE_RED", "DEFEND_RED")
DEFAULT_ORDER = ("potion", "card", "remove", "relic")
MIN_CARD_VALUE = 0.0
# Simülatörde hiç işe yaramayan ya da Act 1 kapsamında sadece zarar verebilen relic'ler
SKIP_RELICS = {"SMILING_MASK", "MEMBERSHIP_CARD", "COURIER", "MAW_BANK", "OLD_COIN", "CERAMIC_FISH",
               "SINGING_BOWL", "PRAYER_WHEEL", "QUESTION_CARD", "PRISMATIC_SHARD", "ORRERY"}


def plan(gold: int, deck: Sequence[str], free_slots: int,
         cards: Sequence[Tuple[str, bool, int]], relics: Sequence[Tuple[str, int]],
         potions: Sequence[Tuple[str, int]], remove_cost: int,
         values: Optional[dict] = None, order: Sequence[str] = DEFAULT_ORDER) -> Optional[Tuple[str, int]]:
    """Bir sonraki alım: ("remove", -1) | ("card", i) | ("relic", i) | ("potion", i) | None (çık).
    Fiyatı -1 olan ya da altının yetmediği ürün alınmaz."""
    ok = lambda price: price is not None and 0 <= price <= gold
    if ok(remove_cost) and any(c in CURSES for c in deck):
        return ("remove", -1)
    for kind in order:
        if kind == "remove" and ok(remove_cost) and any(c in BASICS for c in deck):
            return ("remove", -1)
        if kind == "card":
            best = None
            for i, (name, _up, price) in enumerate(cards):
                v = card_pick.card_value(name, values)
                if ok(price) and v > MIN_CARD_VALUE and (best is None or v > best[0]):
                    best = (v, i)
            if best:
                return ("card", best[1])
        if kind == "potion" and free_slots > 0:
            for i, (name, price) in enumerate(potions):
                if ok(price) and name:
                    return ("potion", i)
        if kind == "relic":
            for i, (name, price) in enumerate(relics):
                if ok(price) and name not in SKIP_RELICS:
                    return ("relic", i)
    return None


def remove_target(names: List[str], values: Optional[dict] = None) -> int:
    """Silinecek kart: önce lanet, sonra Strike, sonra Defend, sonra en düşük değerli kart."""
    def key(k):
        n = names[k]
        if n in CURSES:
            return (0, 0.0)
        if n in BASICS:
            return (1 + BASICS.index(n), 0.0)
        return (3, card_pick.card_value(n, values))
    return min(range(len(names)), key=key)
