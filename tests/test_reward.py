from stsbot.config import load_config
from stsbot.reward import combat_reward

CFG = load_config("configs/ppo.yaml")["reward"]


def test_loss_is_minus_two():
    assert combat_reward(False, 80, 0, 80, CFG) == -2.0


def test_win_always_better_than_loss():
    assert combat_reward(True, 80, 1, 80, CFG) > combat_reward(False, 80, 0, 80, CFG)


def test_small_losses_cheap_big_losses_expensive():
    r0 = combat_reward(True, 80, 80, 80, CFG)
    r8 = combat_reward(True, 80, 72, 80, CFG)
    r40 = combat_reward(True, 80, 40, 80, CFG)
    assert r0 > r8 > r40
    assert (r0 - r8) < (r8 - r40) / 4


def test_healing_does_not_create_negative_loss():
    assert combat_reward(True, 70, 76, 80, CFG) == 1 + 76 / 80
