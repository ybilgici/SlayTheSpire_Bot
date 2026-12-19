"""DQN core tests; full CartPole/mock training belongs to the training runner."""

import random
import unittest
import os
from pathlib import Path
import numpy as np
import pytest
import torch

from stsbot.dqn import (DQNAgent, DQNConfig, ReplayBuffer, epsilon_greedy_action,
                       masked_argmax, masked_batch_td_targets, masked_td_target)


@pytest.mark.skipif(os.environ.get("STSBOT_RUN_CARTPOLE") != "1",
                    reason="Set STSBOT_RUN_CARTPOLE=1 to run the 50k-step learning verification")
def test_dqn_learns_cartpole(tmp_path):
    from stsbot.experiments.cartpole import run_cartpole

    output = Path(os.environ.get("STSBOT_CARTPOLE_OUTPUT", str(tmp_path / "cartpole")))
    result = run_cartpole(output)
    assert result["checkpoint_reload_matches"]
    assert result["learning_verified"], result


@pytest.fixture(autouse=True)
def single_thread_torch():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def small_agent(**changes):
    config = dict(obs_dim=2, n_actions=3, hidden_sizes=(16,), buffer_capacity=128,
                  batch_size=8, learning_starts=8, target_update_interval=2)
    config.update(changes)
    return DQNAgent(DQNConfig(**config), seed=7)


def fill(agent, count=8):
    for _ in range(count):
        agent.remember([1, 0], 0, 1.0, [0, 1], False, False,
                       [True, False, True], [True, False, True])


def test_numpy_masks_are_accepted():
    assert masked_argmax(np.array([1, 999, 3]), np.array([True, False, True])) == 2


def test_slower_epsilon_ablation_preserves_formula_and_roundtrip(tmp_path):
    reference = small_agent(phase1_episodes=100)
    slower = small_agent(phase1_episodes=100, epsilon_decay_fraction=.5)
    reference.episodes = slower.episodes = 10
    assert reference.epsilon == pytest.approx(.05)
    assert slower.epsilon == pytest.approx(.05 ** .2)
    reference.episodes = slower.episodes = 50
    assert slower.epsilon == pytest.approx(.05)
    path = tmp_path / "slow.pt"
    slower.save(path)
    restored = DQNAgent.load(path)
    assert restored.config.epsilon_decay_fraction == .5
    assert restored.epsilon == slower.epsilon


@pytest.mark.parametrize("fraction", [0, -.1, 1.1, float("nan")])
def test_invalid_epsilon_decay_fractions_fail(fraction):
    with pytest.raises(ValueError):
        small_agent(epsilon_decay_fraction=fraction)


def test_legal_q_separation_excludes_invalid_and_single_action_gaps():
    from stsbot.dqn import legal_q_totals, summarize_legal_q
    values = torch.tensor([[1., 999., 1.], [2., 1., 999.], [8., 999., 999.]])
    masks = torch.tensor([[True, False, True], [True, True, False], [True, False, False]])
    metrics = summarize_legal_q(legal_q_totals(values, masks))
    assert metrics["legal_q_gap_states"] == 2
    assert metrics["legal_q_gap_mean"] == .5
    assert metrics["legal_q_exact_tie_fraction"] == .5
    assert metrics["legal_q_std_mean"] == pytest.approx(.5 / 3)
    assert metrics["legal_q_range_mean"] == pytest.approx(1 / 3)
    single = summarize_legal_q(legal_q_totals(torch.tensor([[2.]]), torch.tensor([[True]])))
    assert single["legal_q_gap_states"] == 0
    assert "legal_q_gap_mean" not in single


def test_replay_diagnostics_track_outcomes_and_eviction_without_sampling_side_effects():
    replay = ReplayBuffer(4, 2, 3, seed=9)
    control = ReplayBuffer(4, 2, 3, seed=9)
    for reward in (0, 1, 0, -2):
        for buffer in (replay, control):
            buffer.add([reward, 0], 0, reward, [0, 0], False, False,
                       [True, False, False], [True, False, False])
            if reward == 1:
                buffer.mark_combat_end(True)
            elif reward == -2:
                buffer.mark_combat_end(False)
    stats = replay.diagnostics()
    assert stats["buffer_positive_count"] == 1
    assert stats["buffer_won_combat_count"] == 2
    assert stats["buffer_unknown_combat_count"] == 0
    assert stats["buffer_won_combat_fraction"] == .5
    for _ in range(3):
        replay.diagnostics()
    torch.testing.assert_close(replay.sample(3).obs, control.sample(3).obs)
    for _ in range(2):
        replay.add([0, 0], 0, 0, [0, 0], False, False,
                   [True, False, False], [True, False, False])
    stats = replay.diagnostics()
    assert stats["buffer_positive_count"] == stats["buffer_won_combat_count"] == 0
    assert stats["buffer_unknown_combat_count"] == 2
    assert len(replay._combat_outcomes) == 1  # evicted winning combat metadata is removed


def test_group_td_metrics_are_exact_and_window_resets():
    agent = small_agent(batch_size=3, learning_starts=3, gamma=0.)
    with torch.no_grad():
        for p in agent.online.parameters():
            p.zero_()
    mask = [True, False, True]
    agent.remember([1, 0], 0, 0, [0, 1], False, False, mask, mask)
    agent.remember([0, 1], 0, 1, [0, 0], True, False, mask, mask, combat_won=True)
    agent.remember([0, 1], 0, -2, [0, 0], True, False, mask, mask, combat_won=False)
    agent.learn()
    stats = agent.pop_diagnostics()
    assert stats["sampled_transitions"] == 3 and stats["sampled_batches"] == 1
    assert stats["sample_won_combat_count"] == 2
    assert stats["sample_positive_fraction"] == pytest.approx(1 / 3)
    assert stats["positive_mean_q"] == 0
    assert stats["positive_mean_target"] == stats["positive_mean_abs_td"] == 1
    assert stats["negative_mean_abs_td"] == 2
    assert stats["won_combat_mean_abs_td"] == .5
    assert stats["all_mean_huber"] == pytest.approx(2 / 3)
    assert stats["batches_with_positive"] == 1
    assert "unknown_combat_mean_q" not in stats
    assert agent.pop_diagnostics()["sampled_transitions"] == 0


def test_diagnostics_do_not_change_learning_or_rng():
    observed, control = small_agent(), small_agent()
    fill(observed)
    fill(control)
    for _ in range(4):
        observed.replay.diagnostics()
        assert observed.learn() == control.learn()
        observed.pop_diagnostics()
        assert observed.rng.getstate() == control.rng.getstate()
        assert all(torch.equal(a, b) for a, b in zip(observed.online.parameters(), control.online.parameters()))


def test_replay_copies_inputs_retains_masks_and_overwrites_oldest():
    replay = ReplayBuffer(2, 2, 3, seed=0)
    obs = np.array([1, 0], dtype=np.float32)
    mask = np.array([True, False, True])
    replay.add(obs, 0, 10, obs, False, True, mask, mask)
    obs[:] = 99
    mask[:] = False
    first = replay.sample(1)
    assert first.obs.tolist() == [[1, 0]]
    assert first.masks.tolist() == [[True, False, True]]
    assert first.next_masks.tolist() == [[True, False, True]]
    assert first.truncated.item() and not first.terminated.item()
    for reward in (20, 30):
        replay.add([0, 1], 0, reward, [0, 1], True, False,
                   [True, False, False], [False, False, False])
    assert len(replay) == 2
    batch = replay.sample(2)
    assert set(batch.rewards.tolist()) == {20, 30}
    assert batch.actions.dtype == torch.long
    assert batch.obs.dtype == torch.float32
    with pytest.raises(ValueError):
        replay.sample(3)


@pytest.mark.parametrize("bad", [
    dict(action=-1), dict(action=3), dict(action=1), dict(action=True),
    dict(mask=[1, 0, 1]), dict(next_mask=[False, False, False]),
    dict(obs=[1]), dict(reward=float("nan")), dict(next_obs=[0, float("inf")]),
])
def test_replay_rejects_invalid_transitions(bad):
    args = dict(obs=[1, 0], action=0, reward=1, next_obs=[0, 1],
                terminated=False, truncated=False, mask=[True, False, True], next_mask=[True, False, True])
    args.update(bad)
    replay = ReplayBuffer(4, 2, 3)
    with pytest.raises(ValueError):
        replay.add(**args)
    assert len(replay) == 0


def test_batch_targets_exclude_illegal_values_and_terminal_bootstrap():
    q_values = torch.tensor([[2., 999., 3.], [float("nan"), 999., 4.]], requires_grad=True)
    targets = masked_batch_td_targets(
        torch.tensor([1., 5.]), .9, q_values,
        torch.tensor([[True, False, True], [False, False, False]]), torch.tensor([False, True]),
    )
    torch.testing.assert_close(targets, torch.tensor([3.7, 5.]))
    assert not targets.requires_grad


def test_truncation_bootstraps_and_missing_nonterminal_mask_fails():
    agent = small_agent(batch_size=1, learning_starts=1)
    agent.remember([1, 0], 0, 1, [0, 1], False, True,
                   [True, False, True], [False, False, True])
    batch = agent.replay.sample(1)
    targets = masked_batch_td_targets(batch.rewards, .9, torch.tensor([[2., 999., 3.]]),
                                      batch.next_masks, batch.terminated)
    torch.testing.assert_close(targets, torch.tensor([3.7]))
    with pytest.raises(ValueError):
        masked_batch_td_targets(batch.rewards, .9, torch.ones(1, 3), torch.zeros(1, 3, dtype=torch.bool), batch.terminated)


def test_learn_changes_online_but_target_only_syncs_on_schedule():
    agent = small_agent()
    assert agent.learn() is None
    fill(agent)
    before = [p.clone() for p in agent.target.parameters()]
    first = agent.learn()
    assert np.isfinite(first["loss"])
    assert not first["target_synced"]
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.online.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(before, agent.target.parameters()))
    assert all(p.grad is None and not p.requires_grad for p in agent.target.parameters())
    assert agent.learn()["target_synced"]
    assert all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters()))


def test_agent_masks_both_greedy_and_random_actions():
    agent = small_agent()
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        agent.online.layers[-1].bias.copy_(torch.tensor([1., 999., 3.]))
    mask = np.array([True, False, True])
    assert agent.act([0, 0], mask) == 2
    assert {agent.choose_action([0, 0], mask, epsilon=1) for _ in range(100)} == {0, 2}
    state = agent.rng.getstate()
    agent.act([0, 0], mask)
    assert agent.rng.getstate() == state


def test_episode_epsilon_formula_and_checkpoint_roundtrip(tmp_path):
    agent = small_agent(phase1_episodes=100)
    assert agent.epsilon == 1.0
    fill(agent)
    agent.learn()
    for _ in range(5):
        agent.end_episode()
    assert agent.epsilon == pytest.approx(0.05 ** .5)
    path = tmp_path / "dqn.pt"
    agent.save(path)
    restored = DQNAgent.load(path)
    assert restored.episodes == 5 and restored.updates == 1 and restored.env_steps == 8
    assert restored.epsilon == agent.epsilon
    assert restored.act([1, 0], [True, False, True]) == agent.act([1, 0], [True, False, True])
    for name in ("online", "target"):
        assert all(torch.equal(a, b) for a, b in zip(getattr(agent, name).parameters(), getattr(restored, name).parameters()))
    assert restored.rng.getstate() == agent.rng.getstate()
    assert restored.optimizer.state_dict()["state"]
    assert len(restored.replay) == 0 and restored.learn() is None
    for _ in range(20):
        restored.end_episode()
    assert restored.epsilon == 0.05


def test_dqn_learns_masked_contextual_bandit():
    # State identifies which of two legal actions gives +1; an illegal third
    # action is never selected. No reward labels are exposed to the policy.
    agent = small_agent(learning_rate=.01, batch_size=32, learning_starts=32,
                        buffer_capacity=256, target_update_interval=20)
    rng = np.random.default_rng(42)
    mask = np.array([True, True, False])
    before = sum(agent.act(np.eye(2)[s], mask) == s for s in (0, 1))
    for _ in range(600):
        state = int(rng.integers(2))
        obs = np.eye(2, dtype=np.float32)[state]
        action = agent.choose_action(obs, mask, epsilon=.3)
        assert mask[action]
        agent.remember(obs, action, 1 if action == state else -1, [0, 0],
                       True, False, mask, [False, False, False])
        agent.end_episode()
        agent.learn()
    assert all(agent.act(np.eye(2)[s], mask) == s for s in (0, 1))
    assert before < 2


class DqnMaskTests(unittest.TestCase):
    def test_exploitation_ignores_illegal_maximum(self):
        self.assertEqual(masked_argmax([2.0, 999.0, 3.0], [True, False, True]), 2)

    def test_exploration_samples_only_legal_actions(self):
        rng = random.Random(42)
        actions = {
            epsilon_greedy_action([1, 999, 2], [True, False, True], 1.0, rng)
            for _ in range(200)
        }
        self.assertEqual(actions, {0, 2})

    def test_zero_epsilon_uses_legal_greedy_action(self):
        self.assertEqual(
            epsilon_greedy_action([2, 999, 3], [True, False, True], 0, random.Random(0)),
            2,
        )

    def test_target_excludes_illegal_actions(self):
        self.assertAlmostEqual(
            masked_td_target(1, 0.9, [2, 999, 3], [True, False, True], terminated=False),
            3.7,
        )

    def test_terminated_state_does_not_bootstrap(self):
        self.assertEqual(masked_td_target(5, 0.9, [], [], terminated=True), 5)

    def test_invalid_masks_fail_explicitly(self):
        for values, mask in [([1], [False]), ([1, 2], [True]), ([1], [1])]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                masked_argmax(values, mask)

    def test_invalid_parameters_fail_explicitly(self):
        with self.assertRaises(ValueError):
            epsilon_greedy_action([1], [True], -0.1, random.Random(0))
        with self.assertRaises(ValueError):
            masked_td_target(1, 1.1, [1], [True], terminated=False)
        with self.assertRaises(ValueError):
            masked_argmax([float("nan")], [True])


if __name__ == "__main__":
    unittest.main()
