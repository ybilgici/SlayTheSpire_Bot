"""Train masked PPO or DQN on either phase of the unchanged contract mock."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from evaluate import CONTRACT_FILES, ROOT, MockStsEnv, OBS_DIM, run_episodes, write_csv
from stsbot.dqn import DQNAgent, DQNConfig, summarize_legal_q


VALIDATION_SEEDS = list(range(100_000, 100_050))


def validation_metrics(rows, combats, steps, phase):
    metrics = dict(
        steps=steps, mean_reward=float(np.mean([r["reward"] for r in rows])),
        combat_win_rate=sum(r["wins"] for r in rows) / sum(r["combats"] for r in rows),
        hp_loss_per_combat=sum(r["hp_loss"] for r in rows) / sum(r["combats"] for r in rows),
        invalid_actions=sum(r["invalid_actions"] for r in rows),
    )
    if phase == 2:
        final_hp = {r["episode_seed"]: r["hp_end"] for r in combats}
        metrics.update(
            act1_complete_rate=float(np.mean([r["act1_complete"] for r in rows])),
            alive_complete_rate=float(np.mean([bool(r["act1_complete"]) and final_hp[r["episode_seed"]] > 0 for r in rows])),
            mean_final_hp=float(np.mean(list(final_hp.values()))),
            zero_hp_wins=sum(int(r["won"] and r["hp_end"] == 0) for r in combats),
        )
    return metrics


def checkpoint_score(metrics, phase):
    if phase == 2:
        return (metrics["alive_complete_rate"], metrics["mean_final_hp"], metrics["mean_reward"])
    return (metrics["mean_reward"],)


class TrainingSeedEnv(MockStsEnv):
    """Use fresh reproducible reset seeds below the reserved validation range."""

    def __init__(self, training_seed, stream_offset=0, phase=1, asymmetric=False):
        super().__init__(phase=phase, strict=True, asymmetric=asymmetric)
        self.stream_offset = stream_offset
        self.seed_rng = np.random.default_rng(training_seed + stream_offset)

    def reset(self, *, seed=None, options=None):
        # SB3's initial seed seeds this stream; all episodes use training-only seeds.
        if seed is not None:
            self.seed_rng = np.random.default_rng(seed + self.stream_offset)
        return super().reset(seed=int(self.seed_rng.integers(0, 100_000)), options=options)


class Validation(BaseCallback):
    def __init__(self, output, every, training_seed, max_seconds=None, phase=1):
        super().__init__()
        self.output, self.every, self.training_seed = output, every, training_seed
        self.next_step = every
        self.best_reward = -float("inf")
        self.history = []
        self.max_seconds = max_seconds
        self.deadline = None
        self.stopped_by_time = False
        self.phase = phase
        self.best_score = None

    def selection_score(self, metrics):
        return checkpoint_score(metrics, self.phase)

    def measure(self):
        combats = []
        label = "ppo_asym" if hasattr(self.model.observation_space, "spaces") else "ppo"
        rows = run_episodes(label, self.phase, self.training_seed, VALIDATION_SEEDS,
                            model=self.model, combat_records=combats)
        metrics = validation_metrics(rows, combats, self.num_timesteps, self.phase)
        self.history.append(metrics)
        write_csv(self.output / "validation.csv", self.history)
        for key, value in metrics.items():
            self.logger.record("validation/" + key, value)
        self.logger.dump(self.num_timesteps)
        score = self.selection_score(metrics)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_reward = metrics["mean_reward"]
            self.model.save(self.output / "best_model")
            write_csv(self.output / "best_validation_episodes.csv", rows)
            write_csv(self.output / "best_validation_combats.csv", combats)
        print(json.dumps(metrics), flush=True)

    def _on_training_start(self):
        self.measure()
        self.next_step = self.num_timesteps + self.every
        if self.max_seconds is not None:
            self.deadline = time.perf_counter() + self.max_seconds

    def _on_step(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.stopped_by_time = True
            return False
        return True

    def _on_rollout_start(self):
        # SB3 calls this after training the previous rollout. on_step and
        # on_rollout_end run BEFORE that optimizer update.
        if self.num_timesteps >= self.next_step:
            self.measure()
            while self.next_step <= self.num_timesteps:
                self.next_step += self.every

    def _on_training_end(self):
        # Always evaluate the actual final weights after the final update.
        self.measure()


def train_dqn(args, config, output, *, observation_slice=None, activation_probe=None,
              resume_agent=None, agent_sink=None):
    """Single-env DQN runner: store the actual successor before any reset."""
    if getattr(args, "strict_comparison", False):
        from stsbot.experiments.fairness_audit import validate_comparison_settings
        validate_comparison_settings("dqn", config, minutes=args.minutes, resume=args.resume,
                                     phase=args.phase, observation_slice=observation_slice)
    for key in ("total_steps", "val_every_steps", "train_freq", "gradient_steps"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    base_env = TrainingSeedEnv(args.seed, stream_offset=20000 if args.phase == 2 else (10000 if args.resume else 0), phase=args.phase)
    env = Monitor(base_env, str(output / "monitor.csv"))
    logger = configure(str(output / "tensorboard"), ["tensorboard"])
    try:
        core = {k: v for k, v in config.items() if k not in
                ("total_steps", "val_every_steps", "train_freq", "gradient_steps")}
        core.update(obs_dim=int(env.observation_space.shape[0]), n_actions=int(env.action_space.n))
        if observation_slice is not None:
            core["obs_dim"] = len(range(*observation_slice.indices(core["obs_dim"])))
        core["hidden_sizes"] = tuple(core["hidden_sizes"])
        if args.resume:
            agent = resume_agent if resume_agent is not None else DQNAgent.load(args.resume)
            if agent.seed != args.seed:
                raise ValueError("Resume seed must match saved DQN seed")
            if core["phase1_episodes"] is None:
                core["phase1_episodes"] = agent.config.phase1_episodes
            if DQNConfig(**core) != agent.config:
                raise ValueError("DQN resume config must match checkpoint; epsilon schedule is preserved")
        else:
            if core["phase1_episodes"] is None:
                if args.phase == 2 or args.minutes is not None:
                    raise ValueError("Supply phase1_episodes explicitly for phase-2 or timed DQN training")
                core["phase1_episodes"] = int(np.ceil(config["total_steps"] / base_env.T))
            agent = DQNAgent(DQNConfig(**core), seed=args.seed)
        initial_steps = agent.env_steps
        resolved_config = dict(config, **core)
        (output / "config.yaml").write_text(yaml.safe_dump(resolved_config))
        metadata = dict(
            algorithm="dqn", phase=args.phase, seed=args.seed, initial_steps=initial_steps,
            env="contract.MockStsEnv", observation_dim=agent.config.obs_dim, action_count=agent.config.n_actions,
            requested_additional_steps=config["total_steps"],
            strict_comparison=getattr(args, "strict_comparison", False),
            training_seed_range=[0, 99999], validation_seeds=VALIDATION_SEEDS,
            env_seed_stream_offset=base_env.stream_offset,
            device="cpu", torch_threads=torch.get_num_threads(), python=sys.version,
            platform=platform.platform(), target_update_unit="optimizer updates",
            epsilon_formula="max(.05, exp(log(.05)*episodes/(fraction*N1)))",
            epsilon_decay_fraction=agent.config.epsilon_decay_fraction,
            phase1_episodes=agent.config.phase1_episodes,
            epsilon_decay_d=float(0.05 ** (1 / (agent.config.epsilon_decay_fraction * agent.config.phase1_episodes))),
            initial_online_sha256=hashlib.sha256(b"".join(
                tensor.detach().cpu().numpy().tobytes() for tensor in agent.online.state_dict().values()
            )).hexdigest(),
            resume=str(args.resume.resolve()) if args.resume else None,
            resume_semantics="Restored optimizer, target, counters, epsilon and exploration RNG; replay starts empty and environment stream restarts",
            time_budget_seconds=args.minutes * 60 if args.minutes is not None else None,
            scope="Mock development validation; no held-out test seeds",
            observation_slice=([observation_slice.start, observation_slice.stop, observation_slice.step]
                               if observation_slice is not None else None),
            activation_probe=(dict(shape=list(activation_probe.shape),
                                   sha256=hashlib.sha256(np.asarray(activation_probe, dtype=np.float32).tobytes()).hexdigest())
                              if activation_probe is not None else None),
            checkpoint_selection="alive completion, then mean final HP, then reward" if args.phase == 2 else "mean validation reward",
            versions={p: importlib.metadata.version(p) for p in ("torch", "numpy", "gymnasium", "tensorboard")},
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [Path(__file__), ROOT / "evaluate.py", ROOT / "stsbot/dqn.py", *CONTRACT_FILES]},
        )
        if args.resume:
            metadata["resume_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
        if resume_agent is not None:
            metadata["resume_semantics"] = "In-memory curriculum: online/target, optimizer, replay and epsilon retained; fresh phase-2 environment"
        (output / "meta.json").write_text(json.dumps(metadata, indent=2))
        history, training_log, diagnostic_log = [], [], []
        action_diagnostics = dict(steps=0, correct_actions=0, random_expected_correct=0.)
        best_score = None
        (output / "diagnostics_meta.json").write_text(json.dumps(dict(
            buffer="Snapshot at log time; fractions use ALL currently retained transitions",
            samples="All actual optimizer batches since previous log; fractions use ALL sampled transitions",
            positive="reward > 0; distinct from membership in a won combat",
            combat="Retained transitions receive outcome label only after combat_end; in-progress or unlabelled combat = unknown",
            td="Absolute TD error, Q(s,a), target and Huber loss measured before optimizer update; weighted by sampled group size",
            missing_groups="Absent groups omit their means rather than reporting zero",
            accuracy="Mock-only observer reads _good after action selection; training includes exploration, validation is greedy",
            q_separation="Legal actions only; population std and range averaged across states; top-2 gap and exact ties omit states with fewer than 2 legal actions",
            sampling=("Biased mixture of protected won-combat transitions and uniform recent replay; no importance correction"
                      if agent.config.success_replay_capacity else "Uniform unchanged; diagnostics do not draw additional samples or alter RNG"),
            protected="Separate bounded FIFO archive; keeps up to capacity most recent won-combat steps; batch quota falls back to uniform when archive is scarce. Counts may overlap recent memory. Pending combat tail is capped at archive capacity.",
            history="Diagnostics and replay are not stored in model checkpoints; old runs cannot be reconstructed exactly",
        ), indent=2))

        def log_diagnostics():
            count = action_diagnostics["steps"]
            record = dict(steps=agent.env_steps, window_start_steps=agent.env_steps - count,
                          **agent.replay.diagnostics(), **agent.pop_diagnostics(),
                          mock_observed_steps=count, mock_correct_actions=action_diagnostics["correct_actions"])
            if count:
                record["mock_action_accuracy"] = action_diagnostics["correct_actions"] / count
                record["mock_random_expected_accuracy"] = action_diagnostics["random_expected_correct"] / count
            diagnostic_log.append(record)
            write_csv(output / "diagnostics.csv", diagnostic_log)
            for key, value in record.items():
                logger.record("diagnostics/" + key, value)
            action_diagnostics.update(steps=0, correct_actions=0, random_expected_correct=0.)

        def measure():
            nonlocal best_score
            combats = []
            observed = {}
            rows = run_episodes("dqn", args.phase, args.seed, VALIDATION_SEEDS,
                                model=agent, combat_records=combats, mock_diagnostics=observed,
                                observation_slice=observation_slice)
            metrics = validation_metrics(rows, combats, agent.env_steps, args.phase)
            metrics.update(mock_action_accuracy=observed["correct_actions"] / observed["steps"],
                           mock_random_expected_accuracy=observed["random_expected_correct"] / observed["steps"])
            metrics.update(summarize_legal_q(observed))
            if activation_probe is not None:
                from stsbot.experiments.terminal_audit import activation_metrics
                metrics.update(activation_metrics(agent, activation_probe))
            history.append(metrics)
            write_csv(output / "validation.csv", history)
            for key, value in metrics.items():
                logger.record("validation/" + key, value)
            logger.dump(agent.env_steps)
            score = checkpoint_score(metrics, args.phase)
            if best_score is None or score > best_score:
                best_score = score
                agent.save(output / "best_model.pt")
                write_csv(output / "best_validation_episodes.csv", rows)
                write_csv(output / "best_validation_combats.csv", combats)
            print(json.dumps(metrics), flush=True)

        started = time.perf_counter()
        measure()
        deadline = time.perf_counter() + args.minutes * 60 if args.minutes is not None else None
        next_validation = initial_steps + config["val_every_steps"]
        obs, _ = env.reset()
        if observation_slice is not None:
            obs = obs[observation_slice].copy()
        episode_reward = 0.0
        latest_update = {}
        stopped_by_time = False
        while deadline is not None or agent.env_steps - initial_steps < config["total_steps"]:
            if deadline is not None and time.perf_counter() >= deadline:
                stopped_by_time = True
                break
            mask = base_env.action_masks()
            action = agent.choose_action(obs, mask)
            action_diagnostics["steps"] += 1
            action_diagnostics["correct_actions"] += int(action == base_env._good)  # pylint: disable=protected-access
            action_diagnostics["random_expected_correct"] += 1 / int(mask.sum())
            next_obs, reward, terminated, truncated, info = env.step(action)
            if observation_slice is not None:
                next_obs = next_obs[observation_slice].copy()
            next_mask = base_env.action_masks()
            agent.remember(obs, action, reward, next_obs, terminated, truncated, mask, next_mask,
                           combat_won=info["won"] if info.get("combat_end") else None)
            if agent.env_steps % config["train_freq"] == 0:
                for _ in range(config["gradient_steps"]):
                    update = agent.learn()
                    if update is not None:
                        latest_update = update
            episode_reward += reward
            obs = next_obs
            if terminated or truncated:
                agent.end_episode()
                logger.record("train/episode_reward", episode_reward)
                obs, _ = env.reset()
                if observation_slice is not None:
                    obs = obs[observation_slice].copy()
                episode_reward = 0.0
            if agent.env_steps % 1000 == 0:
                log_diagnostics()
                record = dict(steps=agent.env_steps, episodes=agent.episodes, epsilon=agent.epsilon,
                              buffer_size=len(agent.replay), updates=agent.updates,
                              elapsed_seconds=time.perf_counter() - started, **{k: v for k, v in latest_update.items() if k != "updates"})
                training_log.append(record)
                write_csv(output / "training.csv", training_log)
                for key, value in record.items():
                    logger.record("train/" + key, value)
                logger.dump(agent.env_steps)
            if agent.env_steps >= next_validation:
                measure()
                next_validation += config["val_every_steps"]
        if history[-1]["steps"] != agent.env_steps:
            measure()
        if action_diagnostics["steps"]:
            log_diagnostics()
        logger.dump(agent.env_steps)
        agent.save(output / "final_model.pt")
        best = DQNAgent.load(output / "best_model.pt")
        combats = []
        rows = run_episodes("dqn", args.phase, args.seed, VALIDATION_SEEDS, model=best, combat_records=combats,
                            observation_slice=observation_slice)
        write_csv(output / "reloaded_validation_episodes.csv", rows)
        write_csv(output / "reloaded_validation_combats.csv", combats)
        result = dict(
            algorithm="dqn", phase=args.phase, seed=args.seed,
            initial_steps=initial_steps, steps=agent.env_steps, additional_steps=agent.env_steps - initial_steps,
            updates=agent.updates, episodes=agent.episodes, final_epsilon=agent.epsilon,
            stopped_by_time=stopped_by_time, elapsed_seconds=time.perf_counter() - started,
            initial_validation=history[0], final_validation=history[-1],
            best_validation=validation_metrics(rows, combats, best.env_steps, args.phase),
            best_checkpoint="best_model.pt", final_checkpoint="final_model.pt",
            note="Short integration runs verify training plumbing, not convergence or five-seed performance",
        )
        baseline_path = ROOT / "runs/mock_baselines/summary.json"
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text())
            reference = next(r for r in baseline["results"] if r["agent"] == "random" and r["phase"] == args.phase)
            result["random_reference"] = reference
            result["exceeds_random_reward"] = result["best_validation"]["mean_reward"] > reference["mean_reward"]["mean"]
        (output / "comparison.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        if agent_sink is not None:
            agent_sink(agent)
        return result
    finally:
        logger.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ppo", "ppo_asym", "dqn"), default="ppo")
    parser.add_argument("--env", choices=("mock", "real"), default="mock")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--name")
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", type=Path, help="Load the selected algorithm's checkpoint")
    parser.add_argument("--minutes", type=float, help="Wall-clock training budget including periodic validation")
    parser.add_argument("--strict-comparison", action="store_true",
                        help="Reject phase-1 settings that change standard fixed-budget comparison conditions")
    args = parser.parse_args()
    if args.env == 'real':
        from stsbot.experiments.real_training import train_real_cli
        return train_real_cli(args)
    args.config = args.config or ROOT / "configs" / f"{args.algo}.yaml"
    args.name = args.name or f"{args.algo}_mock"
    if args.minutes is not None and (not np.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("--minutes must be finite and positive")
    config = yaml.safe_load(args.config.read_text())
    if args.steps is not None:
        config["total_steps"] = args.steps
    if args.strict_comparison:
        from stsbot.experiments.fairness_audit import validate_comparison_settings
        validate_comparison_settings(args.algo, config, minutes=args.minutes, resume=args.resume, phase=args.phase)
    output = ROOT / "runs" / f"{args.name}_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    torch.set_num_threads(1)
    if args.algo == "dqn":
        train_dqn(args, config, output)
        return
    train_ppo(args, config, output)


def train_ppo(args, config, output):
    """Shared PPO/asymmetric PPO runner; identical optimizer hyperparameters."""
    metadata = dict(
        seed=args.seed, phase=args.phase, env="contract.MockStsEnv", python=sys.version,
        algorithm=args.algo, observation_dim=OBS_DIM, action_count=76,
        private_critic=args.algo == "ppo_asym",
        requested_additional_steps=config["total_steps"], strict_comparison=getattr(args, "strict_comparison", False),
        expected_additional_steps=(None if args.minutes is not None else
                                   int(np.ceil(config["total_steps"] / config["n_steps"]) * config["n_steps"])),
        validation_timing="After completed PPO rollout updates; final weights always evaluated",
        platform=platform.platform(), device="cpu", torch_threads=1,
        validation_seeds=VALIDATION_SEEDS, training_seed_range=[0, 99999],
        scope="Single training seed development validation; not held-out test performance",
        checkpoint_selection=("lexicographic: alive completion rate, mean final HP across ALL episodes, mean reward"
                              if args.phase == 2 else "maximum mean deterministic validation episode reward"),
        resume=str(args.resume.resolve()) if args.resume else None,
        time_budget_seconds=args.minutes * 60 if args.minutes is not None else None,
        env_seed_stream_offset=20000 if args.phase == 2 else (10000 if args.resume else 0),
        resume_semantics="Weights and optimizer restored; fresh training-only environment stream, not exact trajectory continuation",
        versions={p: importlib.metadata.version(p) for p in
                  ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy", "tensorboard")},
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__), ROOT / "evaluate.py", *CONTRACT_FILES]},
    )
    (output / "meta.json").write_text(json.dumps(metadata, indent=2))
    env = Monitor(TrainingSeedEnv(args.seed, stream_offset=metadata["env_seed_stream_offset"], phase=args.phase,
                                  asymmetric=args.algo == "ppo_asym"), str(output / "monitor.csv"))
    settings = {k: v for k, v in config.items() if k not in ("total_steps", "val_every_steps", "net_arch")}
    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, device="cpu")
        if model.seed != args.seed:
            raise ValueError("Resume seed must match saved PPO seed")
        # Reject a misleading config rather than silently changing loaded settings.
        for key, value in settings.items():
            loaded_value = getattr(model, key)
            if callable(loaded_value):
                loaded_value = loaded_value(1.0)
            if loaded_value != value:
                raise ValueError(f"Resume config mismatch: {key}")
        if model.policy.net_arch != dict(pi=config["net_arch"], vf=config["net_arch"]):
            raise ValueError("Resume config mismatch: net_arch")
        model.tensorboard_log = str(output / "tensorboard")
    else:
        from stsbot.policies import AsymmetricMaskablePolicy
        model = MaskablePPO(
            AsymmetricMaskablePolicy if args.algo == "ppo_asym" else "MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
            tensorboard_log=str(output / "tensorboard"),
            policy_kwargs=dict(net_arch=dict(pi=config["net_arch"], vf=config["net_arch"])),
            **settings,
        )
    initial_steps = model.num_timesteps
    metadata["initial_steps"] = initial_steps
    if args.resume:
        metadata["resume_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    (output / "meta.json").write_text(json.dumps(metadata, indent=2))
    callback = Validation(output, config["val_every_steps"], args.seed, metadata["time_budget_seconds"], phase=args.phase)
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=10**9 if args.minutes is not None else config["total_steps"],
                    callback=callback, reset_num_timesteps=not bool(args.resume))
        model.save(output / "final_model")
        # Check the actual serialized checkpoint, not only the in-memory model.
        best = MaskablePPO.load(output / "best_model", device="cpu")
        reloaded_combats = []
        rows = run_episodes(args.algo, args.phase, args.seed, VALIDATION_SEEDS,
                            model=best, combat_records=reloaded_combats)
        write_csv(output / "reloaded_validation_episodes.csv", rows)
        write_csv(output / "reloaded_validation_combats.csv", reloaded_combats)
        result = dict(
            algorithm=args.algo,
            steps=model.num_timesteps, elapsed_seconds=time.perf_counter() - started,
            initial_steps=initial_steps, additional_steps=model.num_timesteps - initial_steps,
            stopped_by_time=callback.stopped_by_time,
            phase=args.phase,
            best_steps=max(callback.history, key=callback.selection_score)["steps"],
            best_validation=max(callback.history, key=callback.selection_score),
            initial_validation=callback.history[0], final_validation=callback.history[-1],
            ppo_mean_reward=float(np.mean([r["reward"] for r in rows])),
            ppo_win_rate=sum(r["wins"] for r in rows) / sum(r["combats"] for r in rows),
            invalid_actions=sum(r["invalid_actions"] for r in rows),
            best_checkpoint="best_model.zip", final_checkpoint="final_model.zip",
            note=f"{args.algo}: one training seed, {len(VALIDATION_SEEDS)} validation episodes; no test-seed evaluation",
        )
        baseline_path = ROOT / "runs/mock_baselines/summary.json"
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text())
            random_result = next(r for r in baseline["results"] if r["agent"] == "random" and r["phase"] == args.phase)
            result["random_reference"] = random_result
            result["exceeds_random_reward"] = result["ppo_mean_reward"] > random_result["mean_reward"]["mean"]
        (output / "comparison.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        env.close()


if __name__ == "__main__":
    main()
