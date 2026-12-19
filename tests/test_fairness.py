"""Fair-comparison guards; no experiment training or held-out evaluation."""

import numpy as np
import pytest
import yaml

from evaluate import ROOT, summarize
from train import TrainingSeedEnv
from stsbot.dqn import DQNAgent, DQNConfig, ReplayBuffer
from stsbot.experiments.fairness_audit import validate_comparison_settings


def config(algo):
    return yaml.safe_load((ROOT / "configs" / f"{algo}.yaml").read_text())


def test_default_ppo_budget_cannot_silently_round_in_strict_comparison():
    settings = config("ppo")
    settings["total_steps"] = 200000
    with pytest.raises(ValueError, match="divisible"):
        validate_comparison_settings("ppo", settings)


def test_aligned_budget_and_validation_schedule_pass_for_both_methods():
    for algo in ("ppo", "dqn"):
        settings = config(algo)
        settings.update(total_steps=204800, val_every_steps=51200)
        validate_comparison_settings(algo, settings)


@pytest.mark.parametrize("change", [dict(success_replay_capacity=2000),
                                    dict(epsilon_decay_fraction=.5),
                                    dict(phase1_episodes=123), dict(gamma=.9)])
def test_dqn_diagnostic_settings_cannot_pass_as_standard(change):
    settings = config("dqn")
    settings.update(change)
    with pytest.raises(ValueError):
        validate_comparison_settings("dqn", settings)


@pytest.mark.parametrize("options", [dict(minutes=1), dict(resume="old.pt"),
                                     dict(observation_slice=slice(92,168)), dict(phase=2)])
def test_phase1_guard_rejects_noncomparable_run_modes(options):
    with pytest.raises(ValueError):
        validate_comparison_settings("dqn", config("dqn"), **options)


def test_default_dqn_is_uniform_and_initial_exploration_is_one():
    agent = DQNAgent(DQNConfig(obs_dim=2, n_actions=2, hidden_sizes=(8,)), seed=0)
    assert type(agent.replay) is ReplayBuffer
    assert agent.config.success_replay_capacity == 0
    assert agent.config.epsilon_decay_fraction == .1
    assert agent.epsilon == 1.


def test_algorithm_reset_conventions_produce_same_training_stream():
    ppo, dqn = TrainingSeedEnv(7), TrainingSeedEnv(7)
    try:
        for i in range(5):
            a, _ = ppo.reset(seed=7 if i == 0 else None)
            b, _ = dqn.reset()
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(ppo.action_masks(), dqn.action_masks())
    finally:
        ppo.close()
        dqn.close()


def test_report_std_is_across_independent_seed_rows():
    rows = [dict(agent="model", phase=1, agent_seed=i, reward=float(i), wins=0,
                 combats=1, hp_loss=80., invalid_actions=0) for i in range(5)]
    _, report = summarize(rows)
    assert report[0]["n_agent_seeds"] == 5
    assert report[0]["mean_reward"]["mean"] == 2.
    assert report[0]["mean_reward"]["std"] == pytest.approx(np.sqrt(2.5))
