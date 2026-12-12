"""Checks for the read-only checkpoint diagnostic, not training changes."""

import numpy as np
import torch

from stsbot.dqn import DQNAgent, DQNConfig
from stsbot.experiments.terminal_audit import audit_model, collect_corpus, context_pairs, positive_terminal_gradients, activation_metrics


def test_context_pairs_have_opposite_terminal_rewards_for_identical_input():
    pairs = context_pairs([100000, 100001])
    assert len(pairs) == 2
    assert all(p["obs"].shape == (76,) for p in pairs)
    assert all(p["positive_reward"] == 2. and p["negative_reward"] == -2. for p in pairs)


def test_terminal_audit_uses_reward_targets_and_preserves_network():
    class PublicCue:
        def act(self, obs, mask):
            return int(np.where(mask, obs, -np.inf).argmax())

    torch.set_num_threads(1)
    rows = collect_corpus(PublicCue(), [100000, 100001])
    full_rows = collect_corpus(PublicCue(), [100000, 100001], include_full_observations=True)
    from evaluate import OBS_SLICES
    start = OBS_SLICES["hand"].start
    assert full_rows[0]["full_obs"].shape == (4686,)
    assert all(np.array_equal(r["obs"], f["full_obs"][start:start + 76])
               for r, f in zip(rows, full_rows))
    class FullPublicCue:
        from types import SimpleNamespace
        config = SimpleNamespace(obs_dim=4686)
        def act(self, obs, mask):
            assert obs.shape == (4686,)
            return PublicCue().act(obs[start:start + 76], mask)
    full_policy_rows = collect_corpus(FullPublicCue(), [100000, 100001], include_full_observations=True)
    assert [r["action"] for r in full_policy_rows] == [r["action"] for r in rows]
    agent = DQNAgent(DQNConfig(obs_dim=76, n_actions=76, hidden_sizes=(8,)))
    before = {k: v.clone() for k, v in agent.online.state_dict().items()}
    report, details = audit_model(agent, rows)
    assert len(rows) == 40 and len(details) == 2
    assert report["positive_terminal"]["count"] == 2
    assert report["nonterminal"]["count"] == 38
    assert all(d["target"] == d["reward"] == 2. for d in details)
    assert all(torch.equal(before[k], v) for k, v in agent.online.state_dict().items())
    assert agent.updates == 0


def test_dead_relu_blocks_hidden_gradients_but_not_output_bias():
    agent = DQNAgent(DQNConfig(obs_dim=76, n_actions=76, hidden_sizes=(8, 8)))
    with torch.no_grad():
        agent.online.layers[2].weight.zero_()
        agent.online.layers[2].bias.fill_(-1)
        agent.online.layers[4].bias.zero_()
    rows = [dict(obs=np.zeros(76, np.float32), action=0, reward=2., terminated=True)]
    gradients = positive_terminal_gradients(agent, rows)["max_abs_gradient"]
    assert all(value == 0 for name, value in gradients.items() if name != "layers.4.bias")
    assert gradients["layers.4.bias"] > 0
    assert all(p.grad is None for p in agent.online.parameters())
    random_state = torch.get_rng_state().clone()
    exploration_state = agent.rng.getstate()
    params = [p.clone() for p in agent.online.parameters()]
    report = activation_metrics(agent, np.zeros((10, 76), np.float32))
    assert report["hidden_2_dead_units"] == 8
    assert report["hidden_2_zero_fraction"] == 1.
    assert report["probe_q_state_std_mean"] == 0.
    assert torch.equal(torch.get_rng_state(), random_state)
    assert agent.rng.getstate() == exploration_state
    assert all(torch.equal(a, b) for a, b in zip(params, agent.online.parameters()))
