"""Reproducible mock validation baselines; no held-out test seeds are used."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from gymnasium import spaces

ROOT = Path(__file__).resolve().parent
# Team repository uses one regular stsbot package; no external contract path.
CONTRACT_FILES = [ROOT / 'stsbot' / name for name in
                  ('interfaces.py', 'vocab.py', 'actions.py', 'mock_env.py')]
OBS_SLICES = import_module("stsbot.interfaces").OBS_SLICES
OBS_DIM = import_module("stsbot.interfaces").OBS_DIM
PRIV_DIM = import_module("stsbot.interfaces").PRIV_DIM
_mock = import_module("stsbot.mock_env")
END_TURN, N_ACTIONS, MockStsEnv = _mock.END_TURN, _mock.N_ACTIONS, _mock.MockStsEnv


def run_episodes(agent, phase, agent_seed, episode_seeds, model=None, combat_records=None, mock_diagnostics=None, observation_slice=None, environment="mock"):
    rng = np.random.default_rng(agent_seed)
    asymmetric = model is not None and isinstance(getattr(model, "observation_space", None), spaces.Dict)
    if environment not in ('mock','real'):
        raise ValueError('Unknown environment')
    if environment=='real':
        if mock_diagnostics is not None or observation_slice is not None or agent=='mock_hint':
            raise ValueError('Mock diagnostics and observation slicing are not real evaluation')
        from stsbot.env import StsAct1Env
        env = StsAct1Env(phase=phase,strict=True,asymmetric=asymmetric)
    else:
        env = MockStsEnv(phase=phase, strict=True, asymmetric=asymmetric)
    rows = []
    try:
        for episode_seed in episode_seeds:
            if environment=='real' and phase==2:
                env.close()
                env=StsAct1Env(phase=2,strict=True,asymmetric=asymmetric,fixed_seeds=[episode_seed])
            obs, _ = env.reset(seed=episode_seed)
            reward_sum = steps = combats = wins = hp_loss = invalid = 0
            done = False
            while not done:
                mask = env.action_masks()
                legal = np.flatnonzero(mask)
                if model is not None:
                    model_obs = obs if observation_slice is None else obs[observation_slice].copy()
                    if hasattr(model, "act"):
                        action = int(model.act(model_obs, mask))
                    else:
                        prediction, _ = model.predict(model_obs, action_masks=mask, deterministic=True)
                        action = int(prediction)
                elif agent == "random":
                    action = int(rng.choice(legal))
                elif agent == "end_turn":
                    action = END_TURN
                elif agent == "mock_hint":
                    # Diagnostic only: exploits the mock's public cue layout.
                    # This is not a Slay the Spire heuristic or trained policy.
                    start = OBS_SLICES["hand"].start
                    values = obs[start:start + N_ACTIONS]
                    action = int(legal[np.argmax(values[legal])])
                else:
                    raise ValueError(agent)
                invalid += int(not mask[action])
                if mock_diagnostics is not None:
                    if model is not None and hasattr(model, "q_diagnostics"):
                        for key, value in model.q_diagnostics(model_obs, mask).items():
                            mock_diagnostics[key] = mock_diagnostics.get(key, 0) + value
                    # Observer only; reference is read AFTER policy action selection.
                    mock_diagnostics["steps"] = mock_diagnostics.get("steps", 0) + 1
                    mock_diagnostics["correct_actions"] = mock_diagnostics.get("correct_actions", 0) + int(action == env._good)  # pylint: disable=protected-access
                    mock_diagnostics["random_expected_correct"] = mock_diagnostics.get("random_expected_correct", 0.) + 1 / len(legal)
                obs, reward, terminated, truncated, info = env.step(action)
                reward_sum += float(reward)
                steps += 1
                if info.get("combat_end", False):
                    combats += 1
                    wins += int(info["won"])
                    hp_loss += info["hp_start"] - info["hp_end"]
                    if combat_records is not None:
                        combat_records.append(dict(
                            agent=agent, phase=phase, agent_seed=agent_seed,
                            episode_seed=episode_seed, combat_index=combats,
                            **info,
                        ))
                done = terminated or truncated
            rows.append(dict(
                agent=agent, phase=phase, agent_seed=agent_seed,
                episode_seed=episode_seed, reward=reward_sum, steps=steps,
                combats=combats, wins=wins, hp_loss=hp_loss,
                act1_complete=int(info.get("act1_complete", False)) if phase == 2 else None,
                floor_reached=info.get("floor_reached") if phase == 2 else None,
                invalid_actions=invalid,
            ))
    finally:
        env.close()
    return rows


def summarize(rows):
    per_seed = []
    for agent in sorted({r["agent"] for r in rows}):
        for phase in (1, 2):
            for seed in sorted({r["agent_seed"] for r in rows}):
                group = [r for r in rows if (r["agent"], r["phase"], r["agent_seed"]) == (agent, phase, seed)]
                if not group:
                    continue
                combats = sum(r["combats"] for r in group)
                per_seed.append(dict(
                    agent=agent, phase=phase, agent_seed=seed,
                    mean_reward=float(np.mean([r["reward"] for r in group])),
                    combat_win_rate=sum(r["wins"] for r in group) / combats,
                    hp_loss_per_combat=sum(r["hp_loss"] for r in group) / combats,
                    act1_complete_rate=float(np.mean([r["act1_complete"] for r in group])) if phase == 2 else None,
                    mean_floor=float(np.mean([r["floor_reached"] for r in group])) if phase == 2 else None,
                    invalid_actions=sum(r["invalid_actions"] for r in group),
                ))
    aggregate = []
    for agent in sorted({r["agent"] for r in rows}):
        for phase in (1, 2):
            group = [r for r in per_seed if r["agent"] == agent and r["phase"] == phase]
            if not group:
                continue
            entry = dict(agent=agent, phase=phase, n_agent_seeds=len(group))
            for metric in ("mean_reward", "combat_win_rate", "hp_loss_per_combat", "act1_complete_rate", "mean_floor"):
                values = [r[metric] for r in group if r[metric] is not None]
                entry[metric] = dict(mean=float(np.mean(values)),
                                     std=float(np.std(values, ddof=1)) if len(values) > 1 else None) if values else None
            entry["invalid_actions"] = sum(r["invalid_actions"] for r in group)
            aggregate.append(entry)
    return per_seed, aggregate


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env',choices=('mock','real'),default='mock')
    parser.add_argument("--output", type=Path, default=ROOT / "runs/mock_baselines")
    parser.add_argument("--model", type=Path, help="Evaluate a saved PPO or DQN checkpoint")
    parser.add_argument("--algo", choices=("ppo", "ppo_asym", "dqn"), default="ppo")
    parser.add_argument("--phase", type=int, choices=(1, 2), default=2)
    parser.add_argument("--overwrite", action="store_true", help="Replace reports in an existing output directory")
    args = parser.parse_args()
    if args.env=='real' and args.model is None:
        parser.error('--env real currently requires --model; mock baseline bundle is not a real evaluation')
    # Provisional validation-only allocation, pending the team's seeds.json.
    episode_seeds = list(range(100_000, 100_050))
    if args.env=='real':
        from stsbot.seeds import validation_seeds
        episode_seeds=validation_seeds()
    agent_seeds = list(range(5))
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    if args.model:
        import torch
        torch.set_num_threads(1)
        if args.algo == "dqn":
            from stsbot.dqn import DQNAgent
            model = DQNAgent.load(args.model, device="cpu")
            trained_steps = model.env_steps
        else:
            from sb3_contrib import MaskablePPO
            model = MaskablePPO.load(args.model, device="cpu")
            trained_steps = model.num_timesteps
        combats = []
        observed = {} if args.algo == "dqn" else None
        if args.env=='real': observed=None
        rows = run_episodes(args.algo, args.phase, 0, episode_seeds, model=model, combat_records=combats, mock_diagnostics=observed, environment=args.env)
        write_csv(args.output / "episodes.csv", rows)
        write_csv(args.output / "combats.csv", combats)
        total_combats = sum(r["combats"] for r in rows)
        final_hp_by_seed = {r["episode_seed"]: r["hp_end"] for r in combats}
        result = dict(
            phase=args.phase, episodes=len(rows), combats=total_combats,
            mean_reward=float(np.mean([r["reward"] for r in rows])),
            combat_win_rate=sum(r["wins"] for r in rows) / total_combats,
            hp_loss_per_combat=sum(r["hp_loss"] for r in rows) / total_combats,
            act1_complete_rate=float(np.mean([r["act1_complete"] for r in rows])) if args.phase == 2 else None,
            mean_floor=float(np.mean([r["floor_reached"] for r in rows])) if args.phase == 2 else None,
            mean_final_hp=float(np.mean(list(final_hp_by_seed.values()))),
            minimum_combat_end_hp=min(r["hp_end"] for r in combats),
            zero_hp_wins=sum(int(r["won"] and r["hp_end"] == 0) for r in combats),
            invalid_actions=sum(r["invalid_actions"] for r in rows),
        )
        baseline_path = ROOT / "runs/mock_baselines/summary.json"
        if observed is not None:
            from stsbot.dqn import summarize_legal_q
            result.update(summarize_legal_q(observed))
            result["mock_action_accuracy"] = observed["correct_actions"] / observed["steps"]
        if args.env=='mock' and baseline_path.exists():
            baseline = json.loads(baseline_path.read_text())
            result["random_reference"] = next(r for r in baseline["results"] if r["agent"] == "random" and r["phase"] == args.phase)
        report = dict(metadata=dict(
            checkpoint=str(args.model.resolve()), checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
            algorithm=args.algo, validation_seeds=episode_seeds, trained_steps=trained_steps,
            evaluation_only=True, deterministic=True,
            environment=args.env,
            scope=f"Saved policy validation in {args.env}; no training or final held-out test evaluation",
            hp_definition="Combat-end HP from environment info; real env may include post-combat healing",
            contract_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in CONTRACT_FILES},
        ), results=result)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    rows = [row for agent in ("random", "end_turn", "mock_hint")
            for phase in (1, 2) for seed in agent_seeds
            for row in run_episodes(agent, phase, seed, episode_seeds)]
    per_seed, aggregate = summarize(rows)
    write_csv(args.output / "episodes.csv", rows)
    write_csv(args.output / "per_seed.csv", per_seed)
    metadata = dict(
        scope="Mock validation only; not game performance or final test results",
        episode_seeds=episode_seeds, agent_seeds=agent_seeds,
        std="sample standard deviation across 5 agent seeds, not training seeds",
        seed_allocation="Provisional; reserve these validation seeds from future training",
        hp_loss="hp_start - hp_end from combat info; not post-combat healing",
        game_seed="Mock info reports constant 0; episode_seed records the actual reset seed",
        agents=dict(random="uniform legal actions", end_turn="always end turn",
                    mock_hint="mock-specific public-cue diagnostic; not a game baseline"),
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        contract_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in CONTRACT_FILES},
    )
    (args.output / "summary.json").write_text(json.dumps(dict(metadata=metadata, results=aggregate), indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
