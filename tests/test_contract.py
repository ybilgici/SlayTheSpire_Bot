"""Sözleşme testleri: üç branch'te de geçmeli. Biri kırılırsa sözleşme değişmiş demektir."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from stsbot import vocab
from stsbot.interfaces import (COMBAT_INFO_KEYS, EPISODE_INFO_KEYS, OBS_DIM, OBS_SLICES, PRIV_DIM,
                               BattleState, CardState, EnemyState)
from stsbot.mock_env import N_ACTIONS, MockStsEnv


def test_dimensions_frozen():
    assert N_ACTIONS == 76
    assert OBS_DIM == 4686 and PRIV_DIM == 730
    ends = [s.stop for s in OBS_SLICES.values()]
    assert ends[-1] == OBS_DIM


def test_vocab_has_core_names():
    for c in ["STRIKE_RED", "DEFEND_RED", "BASH", "DAZED", "SLIMED"]:
        assert c in vocab.CARDS
    for m in ["JAW_WORM", "CULTIST", "GREMLIN_NOB", "LAGAVULIN", "HEXAGHOST", "SLIME_BOSS", "THE_GUARDIAN"]:
        assert m in vocab.MONSTERS, m
    assert "BURNING_BLOOD" in vocab.RELICS


def test_battlestate_constructs():
    s = BattleState(hp=80, max_hp=80, block=0, energy=3, turn=1, player_statuses={},
                    hand=[CardState("BASH", 2, needs_target=True)], draw_pile=["STRIKE_RED"],
                    discard_pile=[], exhaust_pile=[], enemies=[EnemyState("JAW_WORM", 42, 42)],
                    relics={"BURNING_BLOOD": -1}, potions=[None, None, None],
                    encounter_type="normal", floor=1)
    assert s.draw_order_top is None


def _run(env, episodes=3):
    infos = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            m = env.action_masks()
            a = int(np.random.default_rng(0).choice(np.flatnonzero(m)))
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            if info:
                infos.append(info)
    return infos


def test_mock_env_matches_contract():
    for phase in (1, 2):
        for asym in (False, True):
            check_env(MockStsEnv(phase=phase, asymmetric=asym, strict=False), skip_render_check=True)
            env = MockStsEnv(phase=phase, asymmetric=asym)
            infos = _run(env)
            assert all(k in infos[0] for k in COMBAT_INFO_KEYS)
            if phase == 2:
                assert all(k in infos[-1] for k in EPISODE_INFO_KEYS)
