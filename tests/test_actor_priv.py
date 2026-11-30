"""Asymmetric actor cannot consume private values, before/after training/load."""

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from evaluate import MockStsEnv, OBS_DIM, PRIV_DIM, run_episodes
from train import TrainingSeedEnv
from stsbot.policies import AsymmetricMaskablePolicy
from stsbot.policy_io import load_policy


def assert_actor_independent(model):
    public = torch.randn(4, OBS_DIM)
    first = dict(obs=public, priv=torch.zeros(4, PRIV_DIM, requires_grad=True))
    second = dict(obs=public, priv=torch.randn(4, PRIV_DIM))
    masks = np.zeros((4, 76), bool)
    masks[:, [0, 3, 65]] = True
    a = model.policy.get_distribution(first, action_masks=masks).distribution.probs
    b = model.policy.get_distribution(second, action_masks=masks).distribution.probs
    assert torch.equal(a, b)
    assert torch.count_nonzero(a[:, ~masks[0]]) == 0
    gradient = torch.autograd.grad(a[:, 0].sum(), first["priv"])[0]
    assert torch.count_nonzero(gradient) == 0
    assert not torch.equal(model.policy.predict_values(first), model.policy.predict_values(second))


def test_asymmetric_policy_actor_privacy_training_and_serialization(tmp_path):
    torch.set_num_threads(1)
    env = TrainingSeedEnv(0, asymmetric=True)
    try:
        model = MaskablePPO(AsymmetricMaskablePolicy, env, seed=0, n_steps=32,
                            batch_size=32, n_epochs=1, policy_kwargs=dict(net_arch=dict(pi=[8], vf=[8])))
        assert_actor_independent(model)
        model.learn(64)
        assert_actor_independent(model)
        model.save(tmp_path / "asym")
        restored = MaskablePPO.load(tmp_path / "asym", device="cpu")
        assert_actor_independent(restored)
        adapter = load_policy(tmp_path / "asym.zip")
        observation, _ = env.reset(seed=800000)
        mask = env.action_masks()
        expected, _ = restored.predict(observation, deterministic=True, action_masks=mask)
        assert adapter.act(observation["obs"], mask) == int(expected)
        a = run_episodes("ppo_asym", 2, 0, [800000], model=model)
        b = run_episodes("ppo_asym", 2, 0, [800000], model=restored)
        assert a == b and a[0]["invalid_actions"] == 0
    finally:
        env.close()


def test_asymmetric_env_preserves_public_observation_and_rewards():
    regular, asymmetric = MockStsEnv(seed=7), MockStsEnv(seed=7, asymmetric=True)
    try:
        a, _ = regular.reset(seed=7)
        b, _ = asymmetric.reset(seed=7)
        for _ in range(20):
            np.testing.assert_array_equal(a, b["obs"])
            np.testing.assert_array_equal(regular.action_masks(), asymmetric.action_masks())
            action = int(np.flatnonzero(regular.action_masks())[0])
            a, ra, ta, ua, ia = regular.step(action)
            b, rb, tb, ub, ib = asymmetric.step(action)
            assert (ra, ta, ua, ia) == (rb, tb, ub, ib)
    finally:
        regular.close()
        asymmetric.close()
