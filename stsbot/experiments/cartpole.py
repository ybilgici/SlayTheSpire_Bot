"""Reproducible CartPole-v1 learning check for the production DQN core.

Run with: python -m stsbot.experiments.cartpole --output runs/dqn_cartpole_seed0
The >=200 return threshold is our learning smoke check, not a claim that the
CartPole-v1 benchmark is solved or that five-seed performance is established.
"""

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from stsbot.dqn import DQNAgent, DQNConfig


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_cartpole(agent, seeds, *, random_seed=0):
    """Return one row per reset seed; both CartPole actions are always legal."""
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(random_seed)
    mask = np.ones(int(env.action_space.n), dtype=bool)
    rows = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            score, steps = 0.0, 0
            while True:
                action = int(rng.integers(2)) if agent is None else agent.act(obs, mask)
                obs, reward, terminated, truncated, _ = env.step(action)
                score += reward
                steps += 1
                if terminated or truncated:
                    rows.append(dict(episode_seed=seed, reward=score, steps=steps,
                                     terminated=bool(terminated), truncated=bool(truncated)))
                    break
    finally:
        env.close()
    return rows


def run_cartpole(output, total_steps=50_000, seed=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    config = DQNConfig(
        obs_dim=4, n_actions=2, hidden_sizes=(64, 64), learning_rate=.001,
        buffer_capacity=20_000, batch_size=64, learning_starts=1000,
        target_update_interval=250, phase1_episodes=5000,
    )
    validation_seeds = list(range(100_000, 100_020))
    confirmation_seeds = list(range(200_000, 200_020))
    agent = DQNAgent(config, seed=seed)
    agent.save(output / "initial_model.pt")
    metadata = dict(
        env="CartPole-v1", config=asdict(config), total_steps=total_steps, seed=seed,
        train_freq=1, gradient_steps=1, training_reset_seeds="[0, 99999]",
        validation_seeds=validation_seeds, confirmation_seeds=confirmation_seeds,
        criterion="Confirmation mean return >=200 and >3 times random mean; a learning check, not official solved status",
        scope="Single training seed CartPole verification; unrelated to STS test seeds",
        platform=platform.platform(),
        versions={p: importlib.metadata.version(p) for p in ("torch", "numpy", "gymnasium")},
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__), Path(__file__).resolve().parents[1] / "dqn.py")},
    )
    (output / "meta.json").write_text(json.dumps(metadata, indent=2))
    env = gym.make("CartPole-v1")
    writer = SummaryWriter(str(output / "tensorboard"))
    reset_rng = np.random.default_rng(seed)
    mask = np.ones(2, dtype=bool)
    history, training = [], []
    best_mean = -float("inf")
    started = time.perf_counter()

    def measure():
        nonlocal best_mean
        rows = evaluate_cartpole(agent, validation_seeds)
        mean = float(np.mean([r["reward"] for r in rows]))
        entry = dict(steps=agent.env_steps, mean_reward=mean, epsilon=agent.epsilon,
                     episodes=agent.episodes, updates=agent.updates)
        history.append(entry)
        _csv(output / "validation.csv", history)
        writer.add_scalar("validation/mean_reward", mean, agent.env_steps)
        if mean > best_mean:
            best_mean = mean
            agent.save(output / "best_model.pt")
            _csv(output / "best_validation_episodes.csv", rows)
        print(json.dumps(entry), flush=True)

    try:
        measure()
        obs, _ = env.reset(seed=int(reset_rng.integers(100_000)))
        episode_reward = 0.0
        latest_loss = None
        for step in range(1, total_steps + 1):
            action = agent.choose_action(obs, mask)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            # Store before reset; TimeLimit truncation must bootstrap from this
            # final observation, whereas physical termination must not.
            agent.remember(obs, action, reward, next_obs, terminated, truncated, mask, mask)
            update = agent.learn()
            if update is not None:
                latest_loss = update["loss"]
            episode_reward += reward
            obs = next_obs
            if terminated or truncated:
                agent.end_episode()
                training.append(dict(steps=step, episode=agent.episodes,
                                     reward=episode_reward, epsilon=agent.epsilon,
                                     terminated=bool(terminated), truncated=bool(truncated)))
                writer.add_scalar("train/episode_reward", episode_reward, step)
                obs, _ = env.reset(seed=int(reset_rng.integers(100_000)))
                episode_reward = 0.0
            if step % 1000 == 0 and latest_loss is not None:
                writer.add_scalar("train/loss", latest_loss, step)
                writer.add_scalar("train/epsilon", agent.epsilon, step)
            if step % 5000 == 0:
                measure()
        if history[-1]["steps"] != agent.env_steps:
            measure()
        agent.save(output / "final_model.pt")
        if training:
            _csv(output / "training_episodes.csv", training)
        best = DQNAgent.load(output / "best_model.pt")
        reloaded_rows = evaluate_cartpole(best, validation_seeds)
        _csv(output / "reloaded_validation_episodes.csv", reloaded_rows)
        with (output / "best_validation_episodes.csv").open() as stream:
            expected = list(csv.DictReader(stream))
        with (output / "reloaded_validation_episodes.csv").open() as stream:
            reload_matches = list(csv.DictReader(stream)) == expected
        results, episodes = {}, []
        for name, model in (("random", None), ("untrained", DQNAgent.load(output / "initial_model.pt")), ("trained", best)):
            rows = evaluate_cartpole(model, confirmation_seeds, random_seed=seed)
            results[name] = dict(mean_reward=float(np.mean([r["reward"] for r in rows])),
                                 std_reward=float(np.std([r["reward"] for r in rows], ddof=1)),
                                 min_reward=min(r["reward"] for r in rows), episodes=len(rows))
            episodes.extend(dict(agent=name, **r) for r in rows)
        _csv(output / "confirmation_episodes.csv", episodes)
        result = dict(
            env="CartPole-v1", training_seed=seed, steps=agent.env_steps,
            updates=agent.updates, elapsed_seconds=time.perf_counter() - started,
            best_steps=best.env_steps, best_validation_mean=best_mean,
            checkpoint_reload_matches=reload_matches, confirmation=results,
            learning_verified=(reload_matches and results["trained"]["mean_reward"] >= 200
                               and results["trained"]["mean_reward"] > 3 * results["random"]["mean_reward"]),
            std_definition="Sample std across 20 evaluation episodes, not training seeds",
        )
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        writer.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/dqn_cartpole_seed0"))
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    result = run_cartpole(args.output, args.steps, args.seed)
    raise SystemExit(0 if result["learning_verified"] else 1)


if __name__ == "__main__":
    main()
