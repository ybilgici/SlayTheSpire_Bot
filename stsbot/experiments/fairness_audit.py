"""Read-only fairness audit and explicit phase-1 comparison preflight.

This does not launch training or allocate the team's final test seeds. Historical
mock diagnostics cannot be promoted into the final five-seed comparison.
"""

import hashlib
import json
import math

import yaml

from evaluate import CONTRACT_FILES, ROOT, OBS_DIM


def validate_comparison_settings(algo, config, *, minutes=None, resume=None, phase=1,
                                 observation_slice=None):
    """Fail closed for an independent, fixed-budget standard phase-1 trial."""
    if phase != 1:
        raise ValueError("Strict preflight currently covers phase 1; phase 2 requires a paired curriculum manifest")
    if minutes is not None or resume is not None:
        raise ValueError("Strict phase-1 trials must start fresh and use a fixed step budget")
    if observation_slice is not None:
        raise ValueError("Strict comparison requires the full contract observation")
    for key in ("total_steps", "val_every_steps"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config.get("gamma", .99) != .99:
        raise ValueError("Standard comparison fixes gamma at 0.99")
    if algo in ("ppo", "ppo_asym"):
        rollout = config["n_steps"]  # current runner has exactly one environment
        if isinstance(rollout, bool) or not isinstance(rollout, int) or rollout <= 1:
            raise ValueError("PPO n_steps must be an integer greater than one")
        if config["total_steps"] % rollout or config["val_every_steps"] % rollout:
            raise ValueError("PPO step and validation budgets must be divisible by n_steps; otherwise rollout rounding changes the comparison")
    elif algo == "dqn":
        if config.get("success_replay_capacity", 0):
            raise ValueError("Success replay is a separate diagnostic, not the standard DQN baseline")
        if config.get("epsilon_decay_fraction", .1) != .1:
            raise ValueError("Standard epsilon decay fraction is 0.1")
        expected = math.ceil(config["total_steps"] / 20)  # unchanged phase-1 mock horizon
        if config.get("phase1_episodes") not in (None, expected):
            raise ValueError("phase1_episodes must match this phase-1 mock budget")
    else:
        raise ValueError("Unsupported standard comparison algorithm")


def main():
    from train import TrainingSeedEnv, VALIDATION_SEEDS
    from stsbot.dqn import DQNConfig

    configs = {algo: yaml.safe_load((ROOT / "configs" / f"{algo}.yaml").read_text())
               for algo in ("ppo", "dqn")}
    checks = []
    for algo, config in configs.items():
        try:
            validate_comparison_settings(algo, config)
            checks.append(dict(check=f"{algo}_default_phase1_preflight", status="pass"))
        except ValueError as error:
            checks.append(dict(check=f"{algo}_default_phase1_preflight", status="blocked", detail=str(error)))
    ppo = configs["ppo"]
    from stsbot.experiments.study import build_plan
    study_plan = build_plan(yaml.safe_load((ROOT / "configs/study.yaml").read_text()))
    checks.append(dict(check="shared_fifteen_run_curriculum_plan", status="pass"))
    report = dict(scope="Code/config readiness audit; no new experiment training or held-out test evaluation",
        checks=checks, shared=dict(observation_dim=OBS_DIM, action_count=76,
            env="contract.MockStsEnv", real_env_ready=False,
            gamma_equal=configs["ppo"]["gamma"] == configs["dqn"]["gamma"],
            validation_seeds=VALIDATION_SEEDS,
            training_seed_range=[0, 99999], default_dqn_replay="uniform",
            dqn_success_replay_default=DQNConfig(obs_dim=OBS_DIM, n_actions=76).success_replay_capacity,
            checkpoint_criterion="Both: phase1 mean reward; phase2 alive completion, final HP, reward"),
        ppo_budget_rounding=dict(requested=ppo["total_steps"], rollout=ppo["n_steps"],
            actual_without_strict_guard=math.ceil(ppo["total_steps"] / ppo["n_steps"]) * ppo["n_steps"],
            requested_200k_actual=math.ceil(200000 / ppo["n_steps"]) * ppo["n_steps"]),
        fixes=["PPO validation observes completed optimizer updates, including final weights",
               "Strict phase1 preflight rejects rollout rounding, timed/resumed trials, reduced observations and success replay",
               "Evaluation aggregation skips absent phase/seed groups and uses null std for one seed",
               "PPO resume rejects a different training seed"],
        implemented=dict(asymmetric_ppo=True, actor_privacy_tests=True, public_policy_loader=True,
                         shared_phase_steps=study_plan["phase_steps"], planned_models=study_plan["planned_runs"],
                         test_seed_count=len(study_plan["test_seeds"]), final_study_training_executed=False),
        limitations=["Real StsAct1Env, heuristic baseline and game rule integration are not implemented here",
                     "Study seed allocation is local; reconcile with the team manifest before real-environment experiments",
                     "Only tiny smoke tests ran; the 15 full trainings and real 200-seed final evaluation remain unexecuted",
                     "Equal tuning budgets cannot be established retrospectively: prior trials are development diagnostics",
                     "PPO Tanh actor/value networks and DQN ReLU online/target networks have algorithm-specific defaults; record these differences",
                     "CartPole learning verification is opt-in and was not rerun during this audit"],
        historical_result_policy="76-dimensional, success-replay, unequal/timed/resumed and repeatedly tuned mock runs are diagnostic evidence, not a fair final PPO-vs-DQN result",
        contract_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in CONTRACT_FILES})
    historical = ROOT / "runs/dqn_full4686_success_lr1e4_seed0/meta.json"
    if historical.exists():
        recorded = json.loads(historical.read_text())["source_sha256"]
        report["contract_unchanged_since_full_observation_reference"] = all(
            recorded.get(key) == digest for key, digest in report["contract_sha256"].items())
    first, second = TrainingSeedEnv(7), TrainingSeedEnv(7)
    import numpy as np
    try:
        same = True
        for index in range(5):
            a, _ = first.reset(seed=7 if index == 0 else None)
            b, _ = second.reset()
            same &= np.array_equal(a, b) and np.array_equal(first.action_masks(), second.action_masks())
        report["shared"]["ppo_initial_seed_and_dqn_reset_stream_match"] = bool(same)
    finally:
        first.close()
        second.close()
    output = ROOT / "runs/fairness_audit"
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
