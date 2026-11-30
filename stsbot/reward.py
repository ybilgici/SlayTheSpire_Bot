"""Ödül (Karar 4). Savaş sonunda bir kez verilir; ara adımlarda 0.

    kazandıysa:   r = 1 + HP_son/HP_max - beta * (ΔHP/HP_max)^2
    kaybettiyse:  r = -2

HP_son Burning Blood iyileştirmesinden SONRA ölçülür. ΔHP = savaş başı HP - savaş sonu HP
(iyileşme net kaybı azaltır, negatif olamaz). Kendi kartından kaybedilen HP de aynı sayılır.
"""
from __future__ import annotations


def combat_reward(won: bool, hp_start: int, hp_end: int, max_hp: int, cfg: dict) -> float:
    if not won:
        return float(cfg["loss"])
    lost = max(0, hp_start - hp_end)
    return (cfg["win_base"]
            + cfg["hp_term"] * hp_end / max_hp
            - cfg["beta"] * (lost / max_hp) ** 2)
