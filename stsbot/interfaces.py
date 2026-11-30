"""SÖZLEŞME (25 Kasım'da donduruldu). Üç branch'in ortak dili; değişiklik ancak üçünüzün onayıyla.

1. BattleState : simülatörün (Yiğit, sim tarafı) ve CommunicationMod'un (Ege, gerçek oyun) ürettiği
                 ORTAK ham savaş durumu. observation.py sadece bunu okur.
2. ObsLayout   : gözlem vektörünün sabit boyutu ve blokları. Süleyman ağları bu boyuta göre kurar.
3. Aksiyonlar  : stsbot/actions.py (76 aksiyon, değişmez).
4. Env arayüzü : reset/step/action_masks + INFO_KEYS (Süleyman logging/değerlendirmede kullanır).
5. Policy      : act(obs, mask) -> int  (Ege'nin comm_bot'u, Süleyman'ın modelleri ve baseline'lar).

Kanonik isimler = sts_lightspeed enum isimleri (stsbot/vocab.py), örn. "STRIKE_RED", "JAW_WORM".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol

import numpy as np

from stsbot import vocab

# ---------------------------------------------------------------- sabitler
MAX_HAND, MAX_ENEMIES, MAX_POTIONS, MAX_SELECT = 10, 5, 3, 10
PRIV_TOP_K = 5

INTENTS = ["NONE", "ATTACK", "ATTACK_BUFF", "ATTACK_DEBUFF", "ATTACK_DEFEND", "BUFF", "DEBUFF",
           "STRONG_DEBUFF", "DEFEND", "DEFEND_DEBUFF", "DEFEND_BUFF", "ESCAPE", "MAGIC", "SLEEP",
           "STUN", "UNKNOWN", "DEBUG"]          # oyunun kendi Intent listesi (CommunicationMod da bunu verir)
ENCOUNTER_TYPES = ["normal", "elite", "boss"]


# ---------------------------------------------------------------- 1. BattleState
@dataclass
class CardState:
    name: str                  # kanonik (vocab.CARDS); listede yoksa "OTHER"
    cost: int                  # o anki enerji maliyeti (X kart: -1)
    upgraded: bool = False
    playable: bool = True
    needs_target: bool = False


@dataclass
class EnemyState:
    name: str                  # kanonik (vocab.MONSTERS)
    hp: int
    max_hp: int
    block: int = 0
    intent: str = "UNKNOWN"    # INTENTS'ten biri
    intent_damage: int = 0     # vuruş başına (Strength/Vulnerable sonrası, ekranda görünen)
    intent_hits: int = 0
    statuses: Dict[str, int] = field(default_factory=dict)   # vocab.MONSTER_STATUSES -> miktar
    alive: bool = True


@dataclass
class BattleState:
    hp: int
    max_hp: int
    block: int
    energy: int
    turn: int
    player_statuses: Dict[str, int]          # vocab.PLAYER_STATUSES -> miktar (Strength vb.)
    hand: List[CardState]                    # sıra = el slotu (aksiyon indeksiyle aynı)
    draw_pile: List[str]                     # gözlemde SADECE SAYIM kullanılır (sıra yok sayılır)
    discard_pile: List[str]
    exhaust_pile: List[str]
    enemies: List[EnemyState]                # sıra = hedef slotu, savaş boyunca sabit
    relics: Dict[str, int]                   # relic -> sayaç (-1 = sayaçsız)
    potions: List[Optional[str]]             # MAX_POTIONS uzunluk, boş slot None
    encounter_type: str                      # ENCOUNTER_TYPES
    floor: int
    select_mode: bool = False                # kart seçim ekranı açık mı (Armaments, Headbutt...)
    select_options: List[CardState] = field(default_factory=list)
    # SADECE asymmetric critic için (priv). Gerçek oyunda None. Actor bunu ASLA görmez.
    draw_order_top: Optional[List[str]] = None


# ---------------------------------------------------------------- 2. ObsLayout
N_CARDS, N_MON, N_REL, N_POT = len(vocab.CARDS), len(vocab.MONSTERS), len(vocab.RELICS), len(vocab.POTIONS)
N_PST, N_MST, N_INT = len(vocab.PLAYER_STATUSES), len(vocab.MONSTER_STATUSES), len(INTENTS)

CARD_SLOT = N_CARDS + 4                       # one-hot + [cost/3, upgraded, playable, present]
ENEMY_SLOT = 1 + N_MON + 5 + N_INT + N_MST    # present + tür + [hp oranı, hp/100, block/50, hasar/50, vuruş/5] + niyet + statü

BLOCKS = [                                    # (isim, boyut) sırası sabit
    ("player", 5 + N_PST),                    # [hp/max, max/100, block/50, enerji/5, tur/20] + statüler
    ("hand", MAX_HAND * CARD_SLOT),
    ("draw_counts", N_CARDS),
    ("discard_counts", N_CARDS),
    ("exhaust_counts", N_CARDS),
    ("enemies", MAX_ENEMIES * ENEMY_SLOT),
    ("relics", 2 * N_REL),                    # var mı + sayaç/10
    ("potions", MAX_POTIONS * N_POT),
    ("context", len(ENCOUNTER_TYPES) + 2),    # karşılaşma türü + kat/16 + seçim modu
    ("select", MAX_SELECT * CARD_SLOT),
]


def _slices():
    out, i = {}, 0
    for name, n in BLOCKS:
        out[name] = slice(i, i + n)
        i += n
    return out, i


OBS_SLICES, OBS_DIM = _slices()
PRIV_DIM = PRIV_TOP_K * N_CARDS


# ---------------------------------------------------------------- 4. env arayüzü
# reset(seed) -> (obs, {}) · step(a) -> (obs, r, terminated, truncated, info) · action_masks() -> bool[76]
# Asymmetric modda obs = {"obs": OBS_DIM, "priv": PRIV_DIM}. Maskeli aksiyon: strict=True ise ValueError.
# Ödül sadece savaş sonunda (stsbot/reward.py), diğer adımlarda 0.
# step() her savaş sonunda info'ya bunları koyar (faz 1 ve 2):
COMBAT_INFO_KEYS = ["combat_end", "won", "hp_start", "hp_end", "max_hp", "encounter",
                    "encounter_type", "floor", "game_seed"]
# faz 2'de episode bitince ek olarak:
EPISODE_INFO_KEYS = ["act1_complete", "floor_reached", "elites", "rests", "smiths"]


# ---------------------------------------------------------------- 5. Policy
class Policy(Protocol):
    def act(self, obs: np.ndarray, mask: np.ndarray) -> int: ...


# ---------------------------------------------------------------- 6. kural modülleri (Yiğit yazar, Ege çağırır)
# stsbot/rules/card_pick.py : pick_card(offered: List[str], deck: List[str]) -> Optional[int]   (None = skip)
# stsbot/rules/campfire.py  : campfire_choice(hp, max_hp) -> "rest" | "smith"
#                             smith_target(deck: List[str]) -> int (deck indeksi)
# stsbot/rules/events.py    : event_choice(event: str, n_options: int, hp, max_hp) -> int
# stsbot/rules/neow.py      : neow_choice(options: List[str]) -> int
# stsbot/rules/route_planner.py : choose_next_projected(MapGraph, current, hp, max_hp, fights_done, params)
#                             MapGraph kaynakları: from_sts_lightspeed (Yiğit), from_comm_json (Ege, real_game/)
# Dosya yoksa/eksikse güvenli varsayılan: kart -> skip, event -> ayrıl (son seçenek), neow -> 0.

# ---------------------------------------------------------------- 7. veri dosyaları (Süleyman üretir, kurallar okur)
# data/card_values.json   : {"KART_ADI": float}            kart eklenince savaş ödülündeki ortalama değişim (A1)
# data/hp_loss_model.json : {"normal_easy"|"normal_hard"|"elite"|"boss": {"intercept": a, "per_card": b}}
#                           beklenen kayıp = a + b * (alınan kart sayısı)          (karar 11C)
# configs/planner.yaml    : {"boss_hp_frac": θ, "relic_value": v}                 (A6 grid search sonucu)
# data/events.yaml        : {"EVENT_ADI": [{"if_hp_above": 0.6, "choose": 0}, {"choose": 1}]}  (A2, Ege yazar)
