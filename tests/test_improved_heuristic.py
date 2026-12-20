"""İyileştirilmiş heuristik (v2): geçerli aksiyon, iksir kullanımı, v1'in değişmediği."""
import pytest

pytest.importorskip("stsbot.sim", reason="sts_lightspeed derlenmemiş")

from stsbot.agents.heuristic_agent import HeuristicAgent  # noqa: E402
from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent  # noqa: E402
from stsbot.env import StsAct1Env  # noqa: E402

SEEDS = list(range(5001, 5021))


def _play(cls, seed):
    env = StsAct1Env(phase=2, fixed_seeds=[seed], strict=True)
    agent, potions = cls(env), 0
    obs, _ = env.reset()
    done, info = False, {}
    while not done:
        mask = env.action_masks()
        a = agent.act(obs, mask)
        assert mask[a]
        potions += env.action_table()[a][0] == 1
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        assert not trunc
    env.close()
    return int(bool(info.get("act1_complete"))), potions


def test_v2_valid_and_uses_potions():
    res = [_play(ImprovedHeuristicAgent, s) for s in SEEDS]
    assert sum(p for _, p in res) > 0


def test_v1_never_uses_potions():
    assert sum(_play(HeuristicAgent, s)[1] for s in SEEDS[:5]) == 0


def test_ablation_flags_restore_v1_potion_behaviour():
    class NoPotions(ImprovedHeuristicAgent):
        use_potions = False
    assert sum(_play(NoPotions, s)[1] for s in SEEDS[:5]) == 0
