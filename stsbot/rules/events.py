"""Act 1 event'leri (A2): HP koşullu tablo.

Kural formatı (sözleşme, data/events.yaml ile aynı):
    "EVENT_ADI": [{"if_hp_above": 0.6, "choose": 0}, {"if_hp_below": 0.5, "choose": 1}, {"choose": 2}]
Sırayla bakılır; koşulu tutan VE o an geçerli olan ilk seçenek seçilir.
Öncelik: data/events.yaml (Ege) > aşağıdaki DEFAULT tablo > son geçerli seçenek (genelde "ayrıl").

DEFAULT tablo simülatörün kaynak kodundaki seçenek sıralarına göre yazıldı (GameContext.cpp,
chooseEventOption). Shop'ları skip ettiğimiz için altın tek başına değersiz; altın karşılığı HP/curse
veren seçenekler alınmaz. Event isimleri simülatörün eventIdStrings isimleri.
"""
from __future__ import annotations

from typing import List, Union

from stsbot.rules._data import load_yaml

DEFAULT = {
    "Big Fish":            [{"if_hp_below": 0.5, "choose": 0}, {"choose": 1}],      # iyileş / +5 max HP (relic+curse yok)
    "Dead Adventurer":     [{"choose": 1}],                                         # elite riski -> ayrıl
    "Golden Idol":         [{"choose": 1}],                                         # altın değersiz -> ayrıl
    "Golden Shrine":       [{"choose": 0}],                                         # bedava altın
    "Golden Wing":         [{"if_hp_above": 0.5, "choose": 0}, {"choose": 2}],      # 7 HP -> kart çıkar
    "Liars Game":          [{"choose": 1}],                                         # altın + curse -> ayrıl
    "Living Wall":         [{"choose": 0}],                                         # kart çıkar
    "Mushrooms":           [{"choose": 1}],                                         # savaşa girme
    "Purifier":            [{"choose": 0}],                                         # kart çıkar
    "Scrap Ooze":          [{"if_hp_above": 0.6, "choose": 0}, {"choose": 1}],      # 3 HP -> relic şansı (tekrar)
    "Shining Light":       [{"if_hp_above": 0.6, "choose": 0}, {"choose": 1}],      # HP -> 2 upgrade
    "The Cleric":          [{"if_hp_below": 0.5, "choose": 0}, {"choose": 1}, {"choose": 2}],  # iyileş / kart çıkar
    "World of Goop":       [{"choose": 1}],                                         # altın için HP verme
    "Transmorgrifier":     [{"choose": 0}],
    "Upgrade Shrine":      [{"choose": 0}],
    "Duplicator":          [{"choose": 0}],
    "Lab":                 [{"choose": 0}],
    "Wheel of Change":     [{"choose": 0}],
    "Bonfire Elementals":  [{"choose": 0}],
}


def _table() -> dict:
    t = dict(DEFAULT)
    t.update(load_yaml("data/events.yaml") or {})
    return t


def event_choice(event: str, valid: Union[int, List[int]], hp: int, max_hp: int) -> int:
    """valid: o an geçerli seçenek indeksleri (ya da sözleşmedeki gibi seçenek sayısı n -> 0..n-1).
    Dönüş: seçilecek indeks (valid içinden)."""
    if isinstance(valid, int):
        valid = list(range(valid))
    if not valid:
        raise ValueError(f"{event}: geçerli seçenek yok")
    frac = hp / max(1, max_hp)
    for rule in _table().get(event, []):
        if "if_hp_above" in rule and not frac > rule["if_hp_above"]:
            continue
        if "if_hp_below" in rule and not frac < rule["if_hp_below"]:
            continue
        if rule["choose"] in valid:
            return rule["choose"]
    return valid[-1]
