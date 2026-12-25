"""Canlı oyun adaptörü: Ege'nin CommunicationMod kaydıyla (Adım 3a) offline testler.
Kayıt tests/data/comm_record.jsonl.gz (elle oynanmış bir Act 1 run'ı, Guardian kazanıldı)."""
import gzip
import json
import os

import numpy as np
import pytest

from stsbot.interfaces import OBS_DIM
from stsbot.real_game import adapter as ad

REC = os.path.join(os.path.dirname(__file__), "data", "comm_record.jsonl.gz")


@pytest.fixture(scope="module")
def states():
    with gzip.open(REC, "rt", encoding="utf-8") as f:
        return [json.loads(l)["state"] for l in f]


def test_all_ids_mapped(states):
    for msg in states:
        gs = msg.get("game_state") or {}
        for c in gs.get("deck", []):
            assert c["id"] in ad.ids.CARD, c["id"]
        for r in gs.get("relics", []):
            assert r["id"] in ad.ids.RELIC, r["id"]
        cs = gs.get("combat_state")
        for m in (cs or {}).get("monsters", []):
            assert m["id"] in ad.MONSTER, m["id"]


def test_combat_observation_and_commands(states):
    bot = ad.Adapter(ad.random_policy(0))
    n = 0
    for msg in states:
        gs = msg.get("game_state") or {}
        if not ad.in_combat(gs) or gs.get("screen_type") != "NONE" or ad.intents_pending(gs):
            continue
        o = bot.observe(msg)
        assert o is not None
        obs, mask, table = o
        assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32 and np.isfinite(obs).all()
        assert mask.any() and set(np.flatnonzero(mask)) == set(table)
        for cmd in table.values():
            assert cmd.split()[0] in msg["available_commands"], cmd
        n += 1
    assert n >= 30


def test_decide_every_state(states):
    bot = ad.Adapter(ad.random_policy(1))
    for msg in states:
        cmd = bot.decide(msg)
        if cmd is None:
            assert bot.result == "ACT1_COMPLETE"
            break
        verb = cmd.split()[0]
        assert verb in msg["available_commands"], (msg.get("game_state", {}).get("screen_type"), cmd)
    assert bot.result == "ACT1_COMPLETE"


def test_neow_keys():
    assert ad.neow_key("Max HP +8") == "TEN_PERCENT_HP_BONUS|NONE"
    assert ad.neow_key("Enemies in your next three combats have 1 HP") == "THREE_ENEMY_KILL|NONE"
    assert ad.neow_key("Lose 7 Max HP Remove 2 cards from your deck").endswith("|DRAWBACK")


def test_model_on_record(states):
    from stsbot import policy_io
    path = os.path.join(os.path.dirname(__file__), "..", "models", "bc_ppo_final.zip")
    bot = ad.Adapter(policy_io.load_policy(path))
    for msg in states:
        gs = msg.get("game_state") or {}
        if ad.in_combat(gs) and gs.get("screen_type") == "NONE" and not ad.intents_pending(gs):
            cmd = bot.decide(msg)
            assert cmd.split()[0] in msg["available_commands"]


def test_v3_shop(states):
    """v3 dükkâna girer ve alınabilir bir ürün seçer; v2 dükkânı atlar."""
    shop_room = next(m for m in states if (m.get("game_state") or {}).get("screen_type") == "SHOP_ROOM")
    screen = next(m for m in states if (m.get("game_state") or {}).get("screen_type") == "SHOP_SCREEN"
                  and "choose" in m["available_commands"])
    v2, v3 = ad.Adapter(ad.random_policy(0), version="v2"), ad.Adapter(ad.random_policy(0), version="v3")
    assert v2.decide(shop_room) == "proceed" and v2.decide(screen) == "leave"
    assert v3.decide(shop_room) == "choose 0"
    cmd = v3.decide(screen)
    assert cmd.startswith("choose ")
    assert int(cmd.split()[1]) < len(screen["game_state"]["choice_list"])
