"""Gözlem: boyut, bloklar, sim -> BattleState -> vektör."""
import numpy as np

from stsbot.interfaces import OBS_DIM, OBS_SLICES, PRIV_DIM, BattleState, CardState, EnemyState
from stsbot.observation import build_observation, build_privileged, card_index, coarse_intent


def _state(**kw):
    s = dict(hp=60, max_hp=80, block=5, energy=3, turn=2, player_statuses={"STRENGTH": 2},
             hand=[CardState("BASH", 2, needs_target=True), CardState("DEFEND_RED", 1)],
             draw_pile=["STRIKE_RED", "STRIKE_RED", "DEFEND_RED"], discard_pile=["BASH"], exhaust_pile=[],
             enemies=[EnemyState("JAW_WORM", 30, 42, 0, "ATTACK", 11, 1)], relics={"BURNING_BLOOD": -1},
             potions=["FIRE_POTION", None, None], encounter_type="elite", floor=6)
    s.update(kw)
    return BattleState(**s)


def test_shape_and_values():
    v = build_observation(_state())
    assert v.shape == (OBS_DIM,) and v.dtype == np.float32
    assert v[OBS_SLICES["player"].start] == 60 / 80
    assert v[OBS_SLICES["draw_counts"].start + card_index("STRIKE_RED")] == 2 / 5
    assert v[OBS_SLICES["context"].start + 1] == 1.0                 # elite
    assert build_privileged(_state()).sum() == 0                       # gerçek oyun: priv yok


def test_draw_order_does_not_change_obs():
    a = build_observation(_state(draw_pile=["STRIKE_RED", "DEFEND_RED", "STRIKE_RED"]))
    b = build_observation(_state(draw_pile=["DEFEND_RED", "STRIKE_RED", "STRIKE_RED"]))
    assert np.array_equal(a, b)


def test_priv_encodes_top_cards():
    p = build_privileged(_state(draw_order_top=["DEFEND_RED", "STRIKE_RED"]))
    assert p.shape == (PRIV_DIM,) and p.sum() == 2


def test_unknown_names_go_to_other():
    assert card_index("NOT_A_CARD") == 0
    assert coarse_intent("ATTACK_DEBUFF") == "ATTACK" and coarse_intent("BUFF") == "UNKNOWN"
