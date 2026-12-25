"""Sürüm kaydı ve v3 dükkân kuralı."""
import os

import pytest

from stsbot import versions
from stsbot.rules import shop


def test_registry_files_exist():
    from stsbot.config import ROOT
    for name, v in versions.VERSIONS.items():
        for key in ("card_values", "hp_model", "planner"):
            assert os.path.exists(os.path.join(ROOT, v[key])), (name, v[key])
    assert versions.rules("v3")["shop"] and not versions.rules("v2")["shop"]


def test_shop_plan():
    deck = ["STRIKE_RED"] * 5 + ["DEFEND_RED"] * 4 + ["BASH"]
    cards = [("ANGER", False, 50), ("CLASH", False, 500)]
    assert shop.plan(100, deck, 1, cards, [], [], 75, {"ANGER": .1}, ("card", "remove")) == ("card", 0)
    assert shop.plan(100, deck + ["REGRET"], 1, cards, [], [], 75, {"ANGER": .1}) == ("remove", -1)
    assert shop.plan(10, deck, 1, cards, [], [], 75, {"ANGER": .1}) is None
    assert shop.plan(100, deck, 0, [], [], [("FIRE_POTION", 50)], -1, {}, ("potion",)) is None
    assert shop.remove_target(["BASH", "DEFEND_RED", "STRIKE_RED"]) == 2


def test_v3_driver_buys():
    pytest.importorskip("stsbot.sim", reason="sts_lightspeed derlenmemiş")
    from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent
    from stsbot.env import StsAct1Env
    buys = 0
    for sd in range(100, 115):
        env = StsAct1Env(phase=2, fixed_seeds=[sd], driver_kwargs=dict(shop=True))
        ag = ImprovedHeuristicAgent(env)
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, t, tr, _ = env.step(ag.act(obs, env.action_masks()))
            done = t or tr
        buys += env.driver.stats["shop_buys"]
    assert buys > 0
