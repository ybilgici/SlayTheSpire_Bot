"""Integration checks for masked PPO training and checkpoint round trips."""

import numpy as np
import torch
import csv
import pytest
from sb3_contrib import MaskablePPO

from train import TrainingSeedEnv, VALIDATION_SEEDS, Validation
from evaluate import MockStsEnv, write_csv, run_episodes
from train import train_dqn
from stsbot.dqn import DQNAgent
from types import SimpleNamespace
import json


def test_ppo_validation_observes_completed_optimizer_updates(tmp_path):
    class RecordUpdates(Validation):
        def measure(self):
            self.history.append(dict(steps=self.num_timesteps, updates=self.model._n_updates))  # pylint: disable=protected-access

    torch.set_num_threads(1)
    env = TrainingSeedEnv(0)
    try:
        model = MaskablePPO("MlpPolicy", env, seed=0, n_steps=32, batch_size=32,
                            n_epochs=1, policy_kwargs=dict(net_arch=[8]), device="cpu")
        callback = RecordUpdates(tmp_path, 32, 0)
        model.learn(64, callback=callback)
        assert callback.history == [dict(steps=0, updates=0), dict(steps=32, updates=1),
                                     dict(steps=64, updates=2)]
    finally:
        env.close()


def test_summary_accepts_one_phase_and_missing_agent_seed_combinations():
    from evaluate import summarize
    rows = [dict(agent="a", phase=1, agent_seed=0, reward=1., wins=1, combats=1,
                 hp_loss=2., invalid_actions=0),
            dict(agent="b", phase=1, agent_seed=1, reward=-2., wins=0, combats=1,
                 hp_loss=80., invalid_actions=0)]
    per_seed, aggregate = summarize(rows)
    assert len(per_seed) == len(aggregate) == 2
    assert all(row["n_agent_seeds"] == 1 for row in aggregate)
    assert all(row["mean_reward"]["std"] is None for row in aggregate)


def test_combat_csv_preserves_episode_end_metrics(tmp_path):
    path = tmp_path / "combats.csv"
    write_csv(path, [dict(combat_end=True, won=True),
                     dict(combat_end=True, won=True, act1_complete=True, rests=0)])
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["act1_complete"] == ""
    assert rows[1]["act1_complete"] == "True"
    assert rows[1]["rests"] == "0"


def test_mock_observer_does_not_change_actions_or_results():
    original = run_episodes("random", 1, 0, [100000, 100001])
    diagnostics = {}
    observed = run_episodes("random", 1, 0, [100000, 100001], mock_diagnostics=diagnostics)
    assert original == observed
    assert diagnostics["steps"] == 40
    assert 0 <= diagnostics["correct_actions"] <= 40
    assert 0 < diagnostics["random_expected_correct"] < 40


def test_dqn_projected_observation_training_and_reload(tmp_path, monkeypatch):
    import train
    from evaluate import OBS_SLICES, N_ACTIONS

    torch.set_num_threads(1)
    monkeypatch.setattr(train, "VALIDATION_SEEDS", [100000, 100001])
    start = OBS_SLICES["hand"].start
    selection = slice(start, start + N_ACTIONS)
    config = dict(total_steps=40, val_every_steps=20, train_freq=4, gradient_steps=1,
                  hidden_sizes=[8], learning_rate=.0003, gamma=.99,
                  buffer_capacity=64, batch_size=8, learning_starts=8,
                  target_update_interval=2, max_grad_norm=10., phase1_episodes=None)
    result = train_dqn(SimpleNamespace(seed=0, phase=1, resume=None, minutes=None), config,
                       tmp_path, observation_slice=selection,
                       activation_probe=np.zeros((2, 76), np.float32))
    assert result["final_validation"]["probe_states"] == 2
    assert "hidden_1_dead_units" in result["final_validation"]
    loaded = DQNAgent.load(tmp_path / "best_model.pt")
    assert loaded.config.obs_dim == N_ACTIONS == 76
    assert result["updates"] > 0
    rows = run_episodes("dqn", 1, 0, train.VALIDATION_SEEDS, model=loaded,
                        observation_slice=selection)
    assert all(row["invalid_actions"] == 0 for row in rows)
    with (tmp_path / "best_validation_episodes.csv").open() as stream:
        assert [float(row["reward"]) for row in csv.DictReader(stream)] == [r["reward"] for r in rows]
    # Public cue extraction solves the same unchanged reward task on these seeds.
    class CuePolicy:
        def act(self, obs, mask):
            assert obs.shape == (76,)
            return int(np.where(mask, obs, -np.inf).argmax())
    cue_rows = run_episodes("dqn", 1, 0, train.VALIDATION_SEEDS, model=CuePolicy(),
                            observation_slice=selection)
    assert all(row["wins"] == 1 for row in cue_rows)


def test_training_seeds_exclude_validation_and_are_reproducible():
    first, second = TrainingSeedEnv(7), TrainingSeedEnv(7)
    try:
        for _ in range(3):
            a, _ = first.reset()
            b, _ = second.reset()
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(first.action_masks(), second.action_masks())
        assert max(VALIDATION_SEEDS) >= min(VALIDATION_SEEDS) >= 100_000
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("phase", [1, 2])
def test_ppo_checkpoint_preserves_masked_predictions(tmp_path, phase):
    torch.set_num_threads(1)
    env = TrainingSeedEnv(0, phase=phase)
    validation = MockStsEnv(strict=True, phase=phase)
    try:
        model = MaskablePPO(
            "MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1,
            seed=0, device="cpu", policy_kwargs=dict(net_arch=[16]),
        )
        model.learn(64)
        checkpoint = tmp_path / "policy"
        model.save(checkpoint)
        loaded = MaskablePPO.load(checkpoint, device="cpu")
        obs, _ = validation.reset(seed=VALIDATION_SEEDS[0])
        for _ in range(20):
            mask = validation.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            restored, _ = loaded.predict(obs, action_masks=mask, deterministic=True)
            assert int(action) == int(restored)
            assert mask[int(restored)]
            obs, _, terminated, truncated, _ = validation.step(int(restored))
            if terminated or truncated:
                break
    finally:
        env.close()
        validation.close()


def test_phase2_selection_prioritizes_survival_over_hp(tmp_path):
    callback = Validation(tmp_path, 50_000, 0, phase=2)
    reliable = dict(alive_complete_rate=1.0, mean_final_hp=32, mean_reward=7.7)
    risky = dict(alive_complete_rate=0.98, mean_final_hp=60, mean_reward=8.0)
    improved = dict(alive_complete_rate=1.0, mean_final_hp=40, mean_reward=7.8)
    assert callback.selection_score(reliable) > callback.selection_score(risky)
    assert callback.selection_score(improved) > callback.selection_score(reliable)


def test_dqn_runner_saves_reloads_and_resumes_into_phase2(tmp_path, monkeypatch):
    import train

    torch.set_num_threads(1)
    monkeypatch.setattr(train, "VALIDATION_SEEDS", [100000, 100001, 100002])
    config = dict(total_steps=80, val_every_steps=40, train_freq=4, gradient_steps=1,
                  hidden_sizes=[8], learning_rate=.0003, gamma=.99,
                  buffer_capacity=128, batch_size=8, learning_starts=8,
                  target_update_interval=2, max_grad_norm=10., phase1_episodes=None)
    output = tmp_path / "phase1"
    output.mkdir()
    args = SimpleNamespace(seed=0, phase=1, resume=None, minutes=None)
    first = train_dqn(args, config, output)
    final = DQNAgent.load(output / "final_model.pt")
    assert first["additional_steps"] == 80 and first["updates"] > 0
    assert final.episodes == 4 and final.config.phase1_episodes == 4
    assert first["best_validation"]["invalid_actions"] == 0
    with (output / "diagnostics.csv").open() as stream:
        diagnostics = list(csv.DictReader(stream))
    assert int(diagnostics[-1]["sampled_transitions"]) > 0
    assert int(diagnostics[-1]["mock_observed_steps"]) == 80
    assert "all_mean_abs_td" in diagnostics[-1]
    assert (output / "config.yaml").exists() and (output / "meta.json").exists()
    assert list((output / "tensorboard").glob("events.out.tfevents.*"))
    with (output / "best_validation_episodes.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    with (output / "reloaded_validation_episodes.csv").open() as stream:
        assert list(csv.DictReader(stream)) == expected

    resumed_dir = tmp_path / "phase2"
    resumed_dir.mkdir()
    args.phase, args.resume = 2, output / "final_model.pt"
    resumed = train_dqn(args, dict(config, total_steps=40), resumed_dir)
    loaded = DQNAgent.load(resumed_dir / "final_model.pt")
    assert resumed["initial_steps"] == 80 and resumed["steps"] == 120
    assert loaded.episodes >= final.episodes
    assert loaded.config.phase1_episodes == final.config.phase1_episodes
    assert loaded.epsilon <= final.epsilon
    assert "mean_final_hp" in resumed["final_validation"]
    assert json.loads((resumed_dir / "meta.json").read_text())["phase"] == 2
