"""Kart ödülü seçimi (A1): simülasyonla ölçülmüş kart değerleri tablosu.
Değeri pozitif olan en iyi kart alınır, hiçbiri pozitif değilse skip (None).
Tablo (data/card_values.json, Süleyman üretir) yoksa: her zaman skip (geçici kural).
"""
from __future__ import annotations

from typing import List, Optional

from stsbot.rules._data import card_values


def pick_card(offered: List[str], deck: List[str]) -> Optional[int]:
    values = card_values()
    if not values:
        return None
    best, best_v = None, 0.0
    for i, name in enumerate(offered):
        v = values.get(name, 0.0)
        if v > best_v:
            best, best_v = i, v
    return best


def card_value(name: str) -> float:
    """Kart seçim ekranları (çıkarma/kopyalama/smith) için yardımcı; tablo yoksa 0."""
    return (card_values() or {}).get(name, 0.0)
