"""Gerçek env: sözleşme, maske = simülatör, random/heuristik, faz 1, replay."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from stsbot.agents.heuristic_agent import HeuristicAgent
from stsbot.env import StsAct1Env
from stsbot.interfaces import COMBAT_INFO_KEYS, EPISODE_INFO_KEYS


def test_check_env():
    check_env(StsAct1Env(phase=2, strict=False), skip_render_check=True)
    check_env(StsAct1Env(phase=2, strict=False, asymmetric=True), skip_render_check=True)


def test_mask_matches_simulator_and_info_keys():
    env = StsAct1Env(phase=2, rng_seed=7)
    rng = np.random.default_rng(0)
    for _ in range(5):
        obs, _ = env.reset()
        done = False
        while not done:
            m = env.action_masks()
            assert m.any()
            valid_sim = set(env.bc.actions())
            for a in np.flatnonzero(m):
                assert env.action_table()[a] in valid_sim          # maske açtıysa simülatörde geçerli
            obs, r, done, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
            if info:
                assert all(k in info for k in COMBAT_INFO_KEYS)
        assert all(k in info for k in EPISODE_INFO_KEYS)


def test_strict_rejects_masked_action():
    env = StsAct1Env(phase=2, rng_seed=1)
    env.reset()
    bad = int(np.flatnonzero(~env.action_masks())[0])
    with pytest.raises(ValueError):
        env.step(bad)


def test_heuristic_beats_random():
    def mean_floor(make_agent, n=20):
        env = StsAct1Env(phase=2, rng_seed=5)
        agent = make_agent(env)
        floors = []
        for _ in range(n):
            obs, _ = env.reset()
            done = False
            while not done:
                obs, _, done, _, info = env.step(agent.act(obs, env.action_masks()))
            floors.append(info["floor_reached"])
        return np.mean(floors)

    from stsbot.agents.random_agent import RandomAgent
    assert mean_floor(lambda e: HeuristicAgent(e)) > mean_floor(lambda e: RandomAgent(0)) + 1


def test_hp_card_mask():
    from stsbot.actions import hp_card_blocked
    s = {"hp": 7, "block": 0, "hand": [{"name": "OFFERING", "needs_target": False}],
         "enemies": [{"alive": True, "intent": "ATTACK", "intent_damage": 5, "intent_hits": 1, "hp": 20, "block": 0}]}
    assert hp_card_blocked(s, 0, 0)                                # 7-6=1 HP, 5 hasar gelecek -> ölür
    s["hp"] = 20
    assert not hp_card_blocked(s, 0, 0)
    s["hp"] = 6
    assert hp_card_blocked(s, 0, 0)                                # kendini öldürür
