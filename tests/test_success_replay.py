"""Protected success replay: retention, unique sampling and training integration."""

import numpy as np
import pytest
import torch

from stsbot.dqn import ReplayBuffer, SuccessReplayBuffer, DQNAgent, DQNConfig


def add(buffer, index, reward=0., terminal=False):
    buffer.add([index, 0], 0, reward, [index + 1, 0], terminal, False,
               np.array([True, False]), np.array([not terminal, False]))


def test_won_combat_survives_recent_eviction_and_keeps_terminal_reward():
    buffer = SuccessReplayBuffer(8, 2, 2, success_capacity=4, success_fraction=.5)
    add(buffer, 0)
    add(buffer, 1, 2., True)
    assert buffer.diagnostics()["protected_size"] == 0  # no future outcome leakage
    buffer.mark_combat_end(True)
    for i in range(2, 18):
        add(buffer, i, -2., True)
        buffer.mark_combat_end(False)
    batch = buffer.sample(4)
    assert len(set(batch.obs[:, 0].tolist())) == 4
    won = batch.combat_outcomes == 1
    assert int(won.sum()) == 2
    assert set(batch.obs[won, 0].tolist()) == {0., 1.}
    assert batch.rewards[won].sum() == 2
    assert batch.terminated[won].sum() == 1
    assert not batch.masks[:, 1].any()
    assert buffer.diagnostics()["buffer_won_combat_count"] == 0
    assert buffer.diagnostics()["protected_sample_fraction"] == .5


def test_overlapping_memories_do_not_duplicate_rows_and_are_deterministic():
    buffers = [SuccessReplayBuffer(8, 2, 2, seed=7, success_capacity=8, success_fraction=.75)
               for _ in range(2)]
    for b in buffers:
        for i in range(8):
            add(b, i)
        b.mark_combat_end(True)
    for _ in range(5):
        a, b = [buffer.sample(8) for buffer in buffers]
        assert len(set(a.obs[:, 0].tolist())) == 8
        assert torch.equal(a.obs, b.obs)


def test_no_success_falls_back_to_exact_uniform_samples():
    uniform = ReplayBuffer(8, 2, 2, seed=8)
    protected = SuccessReplayBuffer(8, 2, 2, seed=8)
    for b in (uniform, protected):
        for i in range(8):
            add(b, i)
        b.mark_combat_end(False)
    for _ in range(3):
        assert torch.equal(uniform.sample(4).obs, protected.sample(4).obs)


def test_archive_fifo_and_pending_combat_are_bounded():
    b = SuccessReplayBuffer(8, 2, 2, success_capacity=3, success_fraction=1.)
    for i in range(10):
        add(b, i)
    assert b.diagnostics()["protected_pending_size"] == 3
    b.mark_combat_end(True)
    assert set(b.sample(3).obs[:, 0].tolist()) == {7., 8., 9.}
    add(b, 10)
    b.mark_combat_end(True)
    assert set(b.sample(3).obs[:, 0].tolist()) == {8., 9., 10.}
    assert b.diagnostics()["protected_pending_size"] == 0


def test_success_replay_learns_and_checkpoint_preserves_mode(tmp_path):
    torch.set_num_threads(1)
    config = DQNConfig(obs_dim=2, n_actions=2, hidden_sizes=(8,), buffer_capacity=8,
                       batch_size=4, learning_starts=4, success_replay_capacity=4)
    agent = DQNAgent(config, seed=1)
    for i in range(8):
        agent.remember([i, 0], 0, 1., [i+1, 0], True, False,
                       np.array([True, False]), np.array([False, False]), combat_won=True)
    assert agent.learn() is not None
    path = tmp_path / "agent.pt"
    agent.save(path)
    loaded = DQNAgent.load(path)
    assert loaded.config == config
    assert isinstance(loaded.replay, SuccessReplayBuffer)
    # Existing portable checkpoint contract: both replay memories start empty.
    assert len(loaded.replay) == loaded.replay.diagnostics()["protected_size"] == 0


@pytest.mark.parametrize("changes", [dict(success_replay_capacity=-1), dict(success_replay_capacity=True),
                                    dict(success_replay_fraction=0), dict(success_replay_fraction=1.1)])
def test_invalid_success_config(changes):
    with pytest.raises(ValueError):
        DQNConfig(obs_dim=2, n_actions=2, **changes)
