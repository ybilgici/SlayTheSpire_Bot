"""Hile önleme testleri (madde 2): gizli bilgi değişince actor'ün gözlemi DEĞİŞMEMELİ, priv değişmeli."""
import numpy as np

from stsbot.env import StsAct1Env
from stsbot.observation import build_observation, build_privileged
from stsbot.sim_state import to_battle_state


def test_observation_invariant_to_hidden_info():
    env = StsAct1Env(phase=2, rng_seed=11, asymmetric=True)
    checked = 0
    for _ in range(10):
        env.reset()
        bc = env.bc
        if len(bc.draw_order()) < 3:
            continue
        a = bc.copy()
        b = bc.copy()
        b.randomize_hidden(123456789)
        sa, _ = to_battle_state(a.state(), "normal", a.draw_order())
        sb, _ = to_battle_state(b.state(), "normal", b.draw_order())
        assert np.array_equal(build_observation(sa), build_observation(sb))      # actor aynı şeyi görür
        if a.draw_order() != b.draw_order():
            assert not np.array_equal(build_privileged(sa), build_privileged(sb))  # critic farkı görür
        checked += 1
    assert checked >= 5


def test_replay_is_exact():
    from replay_check import selftest, check
    assert all(check(r) for r in selftest(5))
