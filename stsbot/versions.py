"""Bot sürümleri: savaş modeli + savaş dışı kurallar ve ölçülmüş tablolar birlikte bir sürümdür.

| sürüm | öğretmen (savaş)         | model                     | savaş dışı kurallar                         |
|-------|--------------------------|---------------------------|---------------------------------------------|
| v1    | HeuristicAgent           | models/bc_ppo_final.zip   | kart değerleri/HP modeli/planlayıcı v1, shop yok |
| v2    | ImprovedHeuristicAgent   | models/bc_ppo_improved.zip| v1 ile aynı                                  |
| v3    | ImprovedHeuristicAgent   | models/bc_ppo_v3.zip      | v2 öğretmenle YENİDEN ölçülmüş tablolar + shop |

Simülatörde savaş dışı kural sürümü STSBOT_RULES ortam değişkeniyle seçilir (varsayılan v2 = v1 kuralları).
Böylece eğitim scriptleri ve alt süreçler (SubprocVecEnv) aynı kuralları kendiliğinden kullanır.
Canlı bot: stsbot/real_game/comm_bot.py <sürüm> (örn. v3).
"""
from __future__ import annotations

import os
from typing import Optional

from stsbot.rules._data import load_json, load_yaml

VERSIONS = {
    "v1": dict(teacher="heuristic", model="models/bc_ppo_final.zip", card_values="data/card_values.json",
               hp_model="data/hp_loss_model.json", planner="configs/planner.yaml", shop=False),
    "v2": dict(teacher="improved", model="models/bc_ppo_improved.zip", card_values="data/card_values.json",
               hp_model="data/hp_loss_model.json", planner="configs/planner.yaml", shop=False),
    "v3": dict(teacher="improved", model="models/bc_ppo_v3.zip", card_values="data/v3/card_values.json",
               hp_model="data/v3/hp_loss_model.json", planner="configs/planner_v3.yaml", shop=True),
}
DEFAULT = "v2"


def current() -> str:
    v = os.environ.get("STSBOT_RULES", DEFAULT)
    if v not in VERSIONS:
        raise ValueError(f"STSBOT_RULES={v}: bilinmeyen sürüm ({', '.join(VERSIONS)})")
    return v


def rules(version: Optional[str] = None) -> dict:
    """Savaş dışı kuralların girdileri: card_values, hp_model, planner_config (dict), shop (bool)."""
    v = VERSIONS[version or current()]
    return dict(card_values=load_json(v["card_values"]), hp_model=load_json(v["hp_model"]),
                planner_config=load_yaml(v["planner"]) or {}, shop=v["shop"])
