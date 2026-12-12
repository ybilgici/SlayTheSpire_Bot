"""Read-only checkpoint audit on a shared mock validation corpus.

Hidden mock fields are diagnostic labels only. Counterfactual oracle rollouts
demonstrate observation aliasing; they are never reported as policy performance.
No optimizer steps, replay sampling, or training updates are performed.
"""
# pylint: disable=protected-access
# Intentional mock-only diagnostic labels; never passed to the model.

import csv
import hashlib
import json

import numpy as np
import torch

from evaluate import ROOT, MockStsEnv, OBS_SLICES, N_ACTIONS, write_csv
from stsbot.dqn import DQNAgent, masked_batch_td_targets


@torch.no_grad()
def activation_metrics(agent, observations):
    """Passive metrics on one fixed public-observation batch; no RNG or gradients."""
    activations = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
    if activations.ndim != 2 or activations.shape[0] == 0 or activations.shape[1] != agent.config.obs_dim:
        raise ValueError("Expected nonempty (states, obs_dim) activation probe")
    if not torch.isfinite(activations).all():
        raise ValueError("Probe observations must be finite")
    result = {}
    hidden = 0
    for layer in agent.online.layers:
        activations = layer(activations)
        if isinstance(layer, torch.nn.ReLU):
            hidden += 1
            prefix = f"hidden_{hidden}_"
            result[prefix + "zero_fraction"] = float((activations == 0).float().mean())
            result[prefix + "dead_units"] = int((activations == 0).all(dim=0).sum())
            result[prefix + "total_units"] = int(activations.shape[1])
    result["probe_q_state_std_mean"] = float(activations.std(dim=0, unbiased=False).mean())
    result["probe_states"] = int(activations.shape[0])
    return result


def collect_corpus(policy, seeds, *, include_full_observations=False):
    rows = []
    start = OBS_SLICES["hand"].start
    env = MockStsEnv(phase=1, strict=True)
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            episode = []
            while not done:
                projected = obs[start:start + N_ACTIONS].copy()
                mask = env.action_masks()
                full_input = getattr(getattr(policy, "config", None), "obs_dim", N_ACTIONS) == obs.size
                action = policy.act(obs if full_input else projected, mask)
                good = env._good
                next_obs, reward, terminated, truncated, info = env.step(action)
                episode.append(dict(seed=seed, step=len(episode) + 1, obs=projected,
                                    action=action, good=good, mask=mask,
                                    next_obs=next_obs[start:start + N_ACTIONS].copy(),
                                    next_mask=env.action_masks(), reward=reward, terminated=terminated))
                if include_full_observations:
                    episode[-1]["full_obs"] = obs.copy()
                obs, done = next_obs, terminated or truncated
            for row in episode:
                row["won"] = bool(info["won"])
            rows.extend(episode)
    finally:
        env.close()
    return rows


def context_pairs(seeds):
    """Same seed and final action, different prefix correctness, identical input."""
    pairs = []
    start = OBS_SLICES["hand"].start
    for seed in seeds:
        versions = []
        for correct_prefix in (True, False):
            env = MockStsEnv(phase=1, strict=True)
            try:
                obs, _ = env.reset(seed=seed)
                for _ in range(env.T - 1):
                    legal = np.flatnonzero(env.action_masks())
                    action = env._good if correct_prefix else int(legal[legal != env._good][0])
                    obs, _, terminated, _, _ = env.step(action)
                    assert not terminated
                mask, action = env.action_masks(), env._good
                _, reward, terminated, _, _ = env.step(action)
                assert terminated
                versions.append((obs, mask, action, float(reward)))
            finally:
                env.close()
        a, b = versions[0], versions[1]
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
        assert a[3] > 0 and b[3] == -2.
        pairs.append(dict(seed=seed, obs=a[0][start:start + N_ACTIONS].copy(),
                          action=a[2], positive_reward=a[3], negative_reward=b[3]))
    return pairs


@torch.no_grad()
def audit_model(agent, rows):
    obs = torch.tensor(np.stack([r["obs"] for r in rows]))
    masks = torch.tensor(np.stack([r["mask"] for r in rows]))
    actions = torch.tensor([r["action"] for r in rows])
    good = torch.tensor([r["good"] for r in rows])
    rewards = torch.tensor([r["reward"] for r in rows], dtype=torch.float32)
    terminal = torch.tensor([r["terminated"] for r in rows])
    next_obs = torch.tensor(np.stack([r["next_obs"] for r in rows]))
    next_masks = torch.tensor(np.stack([r["next_mask"] for r in rows]))
    values = agent.online(obs)
    predictions = values.gather(1, actions[:, None]).squeeze(1)
    targets = masked_batch_td_targets(rewards, agent.config.gamma, agent.target(next_obs), next_masks, terminal)
    assert torch.equal(targets[terminal], rewards[terminal])
    # Perturbing next-state values cannot affect ANY terminal target.
    extreme = masked_batch_td_targets(rewards, agent.config.gamma,
                                      torch.full_like(values, 1e6), next_masks, terminal)
    assert torch.equal(extreme[terminal], rewards[terminal])
    good_q = values.gather(1, good[:, None]).squeeze(1)
    wrong_masks = masks.clone()
    wrong_masks.scatter_(1, good[:, None], False)
    wrong_q = values.masked_fill(~wrong_masks, -torch.inf).max(1).values
    greedy = values.masked_fill(~masks, -torch.inf).argmax(1)
    groups = dict(positive_terminal=terminal & (rewards > 0),
                  negative_terminal=terminal & (rewards < 0),
                  nonterminal=~terminal)
    summary = {}
    for name, selected in groups.items():
        count = int(selected.sum())
        if count:
            summary[name] = dict(count=count, mean_q=float(predictions[selected].mean()),
                                 mean_target=float(targets[selected].mean()),
                                 mean_abs_td=float((targets[selected] - predictions[selected]).abs().mean()),
                                 correct_action_rate=float((greedy[selected] == good[selected]).float().mean()),
                                 mean_correct_minus_best_wrong=float((good_q - wrong_q)[selected].mean()))
    summary["all_states"] = dict(count=len(rows),
        correct_action_rate=float((greedy == good).float().mean()),
        mean_correct_minus_best_wrong=float((good_q - wrong_q).mean()),
        mean_per_action_state_std=float(values.std(dim=0, unbiased=False).mean()))
    activations = obs
    layers = []
    for layer in agent.online.layers:
        activations = layer(activations)
        if isinstance(layer, torch.nn.ReLU):
            layers.append(dict(zero_activation_fraction=float((activations == 0).float().mean()),
                               units_never_active=int((activations == 0).all(dim=0).sum()),
                               total_units=int(activations.shape[1])))
    summary["relu_layers"] = layers
    summary["max_output_minus_final_bias"] = float((values - agent.online.layers[-1].bias).abs().max())
    # Swap cue and another legal coordinate, keeping all other values fixed.
    changed = obs.clone()
    alternative = torch.tensor([int(np.flatnonzero(r["mask"] & (np.arange(N_ACTIONS) != r["good"]))[0])
                                for r in rows])
    indices = torch.arange(len(rows))
    changed[indices, good] = obs[indices, alternative]
    changed[indices, alternative] = obs[indices, good]
    changed_values = agent.online(changed)
    changed_action = changed_values.masked_fill(~masks, -torch.inf).argmax(1)
    summary["cue_swap"] = dict(new_cue_action_rate=float((changed_action == alternative).float().mean()),
                               choice_changed_fraction=float((changed_action != greedy).float().mean()),
                               mean_new_cue_q_increase=float((changed_values[indices, alternative] - values[indices, alternative]).mean()))
    details = [dict(seed=r["seed"], step=r["step"], won=r["won"], action=r["action"],
                    good=r["good"], reward=r["reward"], q=float(predictions[i]), target=float(targets[i]),
                    absolute_td=float(abs(targets[i] - predictions[i])),
                    correct_minus_best_wrong=float(good_q[i] - wrong_q[i]))
               for i, r in enumerate(rows) if r["terminated"]]
    return summary, details


def positive_terminal_gradients(agent, rows):
    """Measure gradients without optimizer steps or writing parameter .grad."""
    selected = [r for r in rows if r["terminated"] and r["reward"] > 0]
    obs = torch.tensor(np.stack([r["obs"] for r in selected]))
    actions = torch.tensor([r["action"] for r in selected])
    targets = torch.tensor([r["reward"] for r in selected], dtype=torch.float32)
    predictions = agent.online(obs).gather(1, actions[:, None]).squeeze(1)
    loss = torch.nn.functional.smooth_l1_loss(predictions, targets)
    named = list(agent.online.named_parameters())
    gradients = torch.autograd.grad(loss, [p for _, p in named])
    return dict(loss=float(loss.detach()), max_abs_gradient={name: float(gradient.abs().max())
                for (name, _), gradient in zip(named, gradients)})


def main():
    torch.set_num_threads(1)
    run = ROOT / "runs/dqn_hint76_success_2m_seed0"
    output = run / "terminal_audit"
    output.mkdir(exist_ok=True)
    paths = {name: run / filename for name, filename in
             (("best", "best_model.pt"), ("final", "final_model.pt"))}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    agents = {name: DQNAgent.load(path) for name, path in paths.items()}
    seeds = json.loads((run / "meta.json").read_text())["validation_seeds"]
    rows = collect_corpus(agents["best"], seeds)
    report = dict(scope="Read-only mock development diagnostic; no retraining or held-out test",
                  corpus="Best-checkpoint deterministic trajectories on existing 50 validation seeds; BOTH models see identical transitions",
                  historical_replay_available=False, checkpoints=hashes, models={})
    for name, agent in agents.items():
        summary, details = audit_model(agent, rows)
        summary["positive_terminal_gradient_probe"] = positive_terminal_gradients(agent, rows)
        summary["checkpoint_steps"] = agent.env_steps
        report["models"][name] = summary
        write_csv(output / f"{name}_terminal_predictions.csv", details)
    pairs = context_pairs(seeds)
    pair_obs = torch.tensor(np.stack([p["obs"] for p in pairs]))
    actions = torch.tensor([p["action"] for p in pairs])
    context = []
    with torch.no_grad():
        q = {name: agent.online(pair_obs).gather(1, actions[:, None]).squeeze(1).tolist()
             for name, agent in agents.items()}
    for i, p in enumerate(pairs):
        context.append(dict(seed=p["seed"], identical_full_obs_and_mask=True, action=p["action"],
                            positive_target=p["positive_reward"], negative_target=p["negative_reward"],
                            best_q=q["best"][i], final_q=q["final"][i]))
    write_csv(output / "identical_input_conflicting_targets.csv", context)
    report["context_aliasing"] = dict(pairs=len(pairs), identical_full_observations=True,
        positive_targets=sorted({p["positive_reward"] for p in pairs}),
        negative_targets=sorted({p["negative_reward"] for p in pairs}),
        interpretation="Same observed terminal (obs,mask,action) has opposite rewards after different hidden histories. This proves observation aliasing, not that it alone caused the training regression.")
    with (run / "diagnostics.csv").open() as stream:
        history = list(csv.DictReader(stream))
    columns = ["steps", "all_mean_q", "all_mean_target", "all_mean_abs_td", "positive_mean_q",
               "positive_mean_target", "positive_mean_abs_td", "sample_positive_fraction",
               "sample_won_combat_fraction", "protected_size", "protected_sample_fraction"]
    write_csv(output / "historical_windows.csv",
              [{k: r.get(k, "") for k in columns} for r in history if int(r["steps"]) % 100000 == 0])
    report["verified"] = dict(terminal_targets_equal_rewards=True, terminal_targets_ignore_successor_q=True,
                               checkpoint_files_unchanged=all(hashlib.sha256(p.read_bytes()).hexdigest() == hashes[n]
                                                              for n, p in paths.items()))
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
