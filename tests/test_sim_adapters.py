"""Ölçüm adaptörleri: Süleyman'ın araçlarının sözleşmelerine uyuyor mu (gerçek simülatörle)."""
import pytest

pytest.importorskip("slaythespire", reason="sts_lightspeed derlenmemiş")

from stsbot import vocab  # noqa: E402
from stsbot.experiments import card_values as cv  # noqa: E402
from stsbot.experiments import hp_loss  # noqa: E402
from stsbot.experiments import sim_adapters as sa  # noqa: E402

SEEDS = [1001, 1002, 1003, 1004]


@pytest.fixture(scope="module")
def runs():
    return sa.collect_runs(SEEDS)


def test_hp_rows_valid(runs):
    rows = hp_loss.validate_rows(runs["hp_rows"])
    assert rows and {r["category"] for r in rows} <= set(hp_loss.CATEGORIES)
    assert len(runs["snapshots"]) == len(runs["encounters"]) == len(runs["hp_rows"])
    assert [r["episode_seed"] for r in runs["runs"]] == SEEDS


def test_categories():
    assert sa.hp_category("normal", 0) == sa.hp_category("normal", 2) == "normal_easy"
    assert sa.hp_category("normal", 3) == "normal_hard"
    assert sa.hp_category("elite", 0) == "elite" and sa.hp_category("boss", 9) == "boss"


def test_card_evaluator_deterministic_and_contract(runs):
    ctx = cv.sample_contexts(runs["snapshots"], runs["encounters"], 3, 1)
    cards = [c for c in sa.candidate_cards(runs["offers"])][:3] or ["INFLAME"]
    assert all(c in vocab.CARDS for c in cards)
    ev = sa.create_card_evaluator()
    a = [ev.evaluate(c, card, c["seed"]) for c in ctx for card in [None] + cards]
    b = [ev.evaluate(c, card, c["seed"]) for c in ctx for card in [None] + cards]
    assert a == b                                   # aynı seed -> aynı sonuç (taze durum her çağrıda)
    model, stats, rows = cv.measure(ev, ctx, cards)
    assert set(model) == set(cards)


def test_planner_adapter():
    r = sa.create_planner({}).evaluate({"boss_hp_frac": 0.5, "relic_value": 6}, SEEDS[0])
    assert r["act1_complete"] in (0, 1)
