"""Frozen mock study plan, 5-seed curriculum launcher, and held-out evaluator.

Default invocation writes a plan only. --execute runs training; --evaluate-test
evaluates frozen selected checkpoints once, after every planned run completes.
This is a mock implementation; no real-game heuristic is invented here.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from evaluate import CONTRACT_FILES, ROOT, run_episodes, summarize, write_csv
from stsbot.dqn import DQNAgent


ALGORITHMS = ("ppo", "ppo_asym", "dqn")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_plan(protocol):
    """Validate the complete schedule before creating outputs or training."""
    p = dict(protocol)
    smoke = p["scope"] == "smoke"
    total = p["total_steps"]
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0 or total % 10:
        raise ValueError("total_steps must be a positive multiple of ten")
    if p["phase1_fraction"] != .7:
        raise ValueError("The shared curriculum is fixed at 70/30")
    first, second = total * 7 // 10, total * 3 // 10
    if first % 20 or second % 20:
        raise ValueError("Mock phase budgets must end on complete 20-step combats")
    seeds, validation = p["training_seeds"], p["validation_seeds"]
    test = list(range(p["test_seed_start"], p["test_seed_start"] + p["test_seed_count"]))
    if len(set(seeds)) != len(seeds) or (not smoke and len(seeds) != 5) or not seeds:
        raise ValueError("Exactly five unique training seeds are required (smoke may use fewer)")
    if any(not isinstance(s, int) or s < 0 for s in seeds + validation + test):
        raise ValueError("Seeds must be nonnegative integers")
    if len(set(validation)) != len(validation) or not validation or not test:
        raise ValueError("Validation/test allocations must be nonempty and unique")
    if not smoke and (len(validation) != 50 or len(test) != 200):
        raise ValueError("Use 50 validation and 200 held-out test seeds")
    if set(validation) & set(test) or any(s < 100000 for s in validation + test):
        raise ValueError("Training reset range [0,99999], validation, and test must be disjoint")
    if set(p["algorithms"]) != set(ALGORITHMS):
        raise ValueError("Plan must contain PPO, asymmetric PPO and DQN")
    configs = {a: yaml.safe_load((ROOT / p["algorithms"][a]).read_text()) for a in ALGORITHMS}
    if configs["ppo"] != configs["ppo_asym"]:
        raise ValueError("PPO/asymmetric PPO hyperparameters must be identical")
    for a, c in configs.items():
        if c["gamma"] != .99:
            raise ValueError("Shared gamma must be .99")
        if a != "dqn":
            if any(n % c["n_steps"] for n in (first, second, p["val_every_steps"])):
                raise ValueError("Both phases and validation interval must align to PPO rollouts")
        elif c.get("success_replay_capacity", 0) or c.get("epsilon_decay_fraction", .1) != .1:
            raise ValueError("Standard DQN uses uniform replay and the agreed epsilon schedule")
    if not isinstance(p["val_every_steps"], int) or p["val_every_steps"] <= 0:
        raise ValueError("Validation interval must be positive")
    source_files = [ROOT / "train.py", ROOT / "evaluate.py", ROOT / "stsbot/dqn.py", ROOT / "stsbot/policies.py", ROOT / "stsbot/policy_io.py",
                    Path(__file__), *CONTRACT_FILES]
    plan = dict(protocol=p, configs=configs, phase_steps={"1": first, "2": second},
                training_reset_range=[0,99999], test_seeds=test,
                source_sha256={str(f.relative_to(ROOT)): file_hash(f) for f in source_files},
                planned_runs=len(seeds) * len(ALGORITHMS), environment="contract.MockStsEnv",
                phase_transfer="Phase1 final weights, not validation-best; optimizer retained; DQN replay retained in memory",
                scope="SMOKE ONLY" if smoke else "Mock study; local seed allocation, not real-game evidence")
    plan["fingerprint"] = digest(plan)
    return plan


def freeze_plan(output, plan):
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Study plan fingerprint is invalid")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Frozen study plan differs from current configs/source; use a new output directory")
    if not path.exists():
        path.write_text(json.dumps(plan, indent=2))
    return output


def run_study(output, plan, selected_seeds=None):
    import train
    output = freeze_plan(output, plan)
    seeds = plan["protocol"]["training_seeds"] if selected_seeds is None else selected_seeds
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(plan["protocol"]["training_seeds"]):
        raise ValueError("Requested seed partition is not in the frozen plan")
    old_validation = train.VALIDATION_SEEDS
    train.VALIDATION_SEEDS = plan["protocol"]["validation_seeds"]
    torch.set_num_threads(1)
    try:
        for algo in ALGORITHMS:
            for seed in seeds:
                job = output / algo / f"seed{seed}"
                done = job / "completed.json"
                if done.exists():
                    record = json.loads(done.read_text())
                    if record["plan_fingerprint"] != plan["fingerprint"] or file_hash(record["checkpoint"]) != record["checkpoint_sha256"]:
                        raise ValueError("Completed run does not match frozen study")
                    continue
                job.mkdir(parents=True, exist_ok=False)
                retained = []
                results = {}
                for phase in (1, 2):
                    directory = job / f"phase{phase}"
                    directory.mkdir()
                    c = dict(plan["configs"][algo], total_steps=plan["phase_steps"][str(phase)],
                             val_every_steps=plan["protocol"]["val_every_steps"])
                    if algo == "dqn":
                        c["phase1_episodes"] = plan["phase_steps"]["1"] // 20
                    (directory / "config.yaml").write_text(yaml.safe_dump(c))
                    extension = "pt" if algo == "dqn" else "zip"
                    resume = job / "phase1" / f"final_model.{extension}" if phase == 2 else None
                    args = SimpleNamespace(algo=algo, seed=seed, phase=phase, resume=resume,
                                           minutes=None, strict_comparison=False)
                    if algo == "dqn":
                        result = train.train_dqn(args, c, directory, resume_agent=retained[0] if retained else None,
                                                 agent_sink=retained.append if phase == 1 else None)
                    else:
                        result = train.train_ppo(args, c, directory)
                    if result["additional_steps"] != c["total_steps"]:
                        raise RuntimeError("Actual environment steps differ from the frozen budget")
                    results[str(phase)] = result["additional_steps"]
                checkpoint = (job / "phase2" / f"best_model.{extension}").resolve()
                done.write_text(json.dumps(dict(plan_fingerprint=plan["fingerprint"], algorithm=algo,
                    training_seed=seed, actual_phase_steps=results, checkpoint=str(checkpoint),
                    checkpoint_sha256=file_hash(checkpoint)), indent=2))
    finally:
        train.VALIDATION_SEEDS = old_validation


def evaluation_records(output, plan):
    frozen = Path(output) / "plan.json"
    if not frozen.exists() or json.loads(frozen.read_text()) != plan:
        raise ValueError("Evaluation requires the exact frozen study plan")
    if digest({k: v for k, v in plan.items() if k != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Study plan fingerprint is invalid")
    if any(file_hash(ROOT / name) != expected for name, expected in plan["source_sha256"].items()):
        raise ValueError("Source changed since the study was frozen")
    records = []
    for algo in ALGORITHMS:
        for seed in plan["protocol"]["training_seeds"]:
            path = Path(output) / algo / f"seed{seed}" / "completed.json"
            if not path.exists():
                raise ValueError("All planned models must complete before held-out evaluation")
            record = json.loads(path.read_text())
            if record["plan_fingerprint"] != plan["fingerprint"] or file_hash(record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint differs from the frozen completed record")
            if record["actual_phase_steps"] != plan["phase_steps"]:
                raise ValueError("A completed model has the wrong phase budget")
            records.append(record)
    return records


def evaluate_test(output, plan, heuristic=None):
    """One evaluation over the same 200 seeds per trained model; no selection."""
    from sb3_contrib import MaskablePPO
    records = evaluation_records(output, plan)
    directory = Path(output) / "test_evaluation"
    directory.mkdir(exist_ok=False)  # a test report is never silently overwritten
    inputs = dict(plan_fingerprint=plan["fingerprint"], records=records,
                  test_seeds=plan["test_seeds"], deterministic=True,
                  checkpoint_selection="Frozen before test; validation-only selection",
                  heuristic_status="provided" if heuristic is not None else "missing; real heuristic integration still required",
                  scope=plan["scope"])
    (directory / "frozen_inputs.json").write_text(json.dumps(inputs, indent=2))
    rows = []
    torch.set_num_threads(1)
    for record in records:
        algo = record["algorithm"]
        model = DQNAgent.load(record["checkpoint"]) if algo == "dqn" else MaskablePPO.load(record["checkpoint"], device="cpu")
        rows.extend(run_episodes(algo, 2, record["training_seed"], plan["test_seeds"], model=model))
    for seed in plan["protocol"]["training_seeds"]:
        rows.extend(run_episodes("random", 2, seed, plan["test_seeds"]))
        if heuristic is not None:
            rows.extend(run_episodes("heuristic", 2, seed, plan["test_seeds"], model=heuristic))
    per_seed, aggregate = summarize(rows)
    write_csv(directory / "episodes.csv", rows)
    write_csv(directory / "per_training_seed.csv", per_seed)
    report = dict(metadata=inputs, results=aggregate,
                  std="Sample standard deviation across training seeds for models; action seeds for random baseline")
    (directory / "summary.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/study.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/fair_study_mock")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, help="Optional machine partition of the five training seeds")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--heuristic-factory", help="Optional module:factory returning a Policy; no mock oracle substitute")
    args = parser.parse_args()
    plan = build_plan(yaml.safe_load(args.config.read_text()))
    freeze_plan(args.output, plan)
    if args.execute:
        run_study(args.output, plan, args.seeds)
    if args.evaluate_test:
        heuristic = None
        if args.heuristic_factory:
            module, name = args.heuristic_factory.split(":", 1)
            heuristic = getattr(importlib.import_module(module), name)()
        evaluate_test(args.output, plan, heuristic)
    print(json.dumps(dict(planned_runs=plan["planned_runs"], phase_steps=plan["phase_steps"],
                          test_seed_count=len(plan["test_seeds"]), output=str(args.output),
                          training_executed=args.execute, test_executed=args.evaluate_test), indent=2))


if __name__ == "__main__":
    main()
