"""Shared schedule, genuine tiny curriculum, and synthetic 200-seed evaluation."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from evaluate import ROOT
from stsbot.experiments import study


def protocol():
    return yaml.safe_load((ROOT / "configs/study.yaml").read_text())


def test_full_study_has_fifteen_models_and_exact_shared_budgets():
    plan = study.build_plan(protocol())
    assert plan["planned_runs"] == 15
    assert plan["phase_steps"] == {"1":716800, "2":307200}
    assert len(plan["test_seeds"]) == 200
    assert plan["configs"]["ppo"] == plan["configs"]["ppo_asym"]


@pytest.mark.parametrize("change", [dict(total_steps=1000000), dict(training_seeds=[0,0,1,2,3]),
                                     dict(test_seed_start=100000), dict(test_seed_count=50),
                                     dict(phase1_fraction=.5)])
def test_invalid_protocol_is_rejected_before_training(change):
    p = protocol()
    p.update(change)
    with pytest.raises(ValueError):
        study.build_plan(p)


def test_smoke_curriculum_trains_all_three_models_and_evaluates(tmp_path):
    p = protocol()
    for algo in study.ALGORITHMS:
        c = yaml.safe_load((ROOT / p["algorithms"][algo]).read_text())
        if algo == "dqn":
            c.update(hidden_sizes=[8], buffer_capacity=64, learning_starts=8,
                     batch_size=8, target_update_interval=2)
        else:
            c.update(net_arch=[8], n_steps=8, batch_size=8, n_epochs=1)
        path = tmp_path / f"{algo}.yaml"
        path.write_text(yaml.safe_dump(c))
        p["algorithms"][algo] = str(path)
    p.update(scope="smoke", total_steps=800, val_every_steps=80, training_seeds=[0],
             validation_seeds=[800000,800001], test_seed_start=900000, test_seed_count=2)
    plan = study.build_plan(p)
    output = tmp_path / "smoke_study"
    study.run_study(output, plan)
    records = study.evaluation_records(output, plan)
    assert len(records) == 3
    assert all(r["actual_phase_steps"] == {"1":560,"2":240} for r in records)
    dqn_meta = json.loads((output / "dqn/seed0/phase2/meta.json").read_text())
    assert "replay and epsilon retained" in dqn_meta["resume_semantics"]
    report = study.evaluate_test(output, plan)
    assert len(report["results"]) == 4  # three models and random; no invented heuristic
    assert report["metadata"]["scope"] == "SMOKE ONLY"
    assert report["metadata"]["test_seeds"] == [900000,900001]
    with pytest.raises(FileExistsError):
        study.evaluate_test(output, plan)


def test_evaluation_refuses_incomplete_or_changed_plan(tmp_path):
    plan = study.build_plan(protocol())
    study.freeze_plan(tmp_path, plan)
    with pytest.raises(ValueError, match="All planned"):
        study.evaluation_records(tmp_path, plan)
    altered = deepcopy(plan)
    altered["phase_steps"]["1"] += 1
    with pytest.raises(ValueError, match="fingerprint"):
        study.freeze_plan(tmp_path, altered)


def test_200_test_seeds_are_identical_for_all_fifteen_models(tmp_path, monkeypatch):
    from sb3_contrib import MaskablePPO
    plan = study.build_plan(protocol())
    study.freeze_plan(tmp_path, plan)
    for algo in study.ALGORITHMS:
        for seed in plan["protocol"]["training_seeds"]:
            job = tmp_path / algo / f"seed{seed}"
            job.mkdir(parents=True)
            checkpoint = job / "synthetic_checkpoint"
            checkpoint.write_bytes(b"unit-test fixture, not a trained model")
            (job / "completed.json").write_text(json.dumps(dict(algorithm=algo, training_seed=seed,
                plan_fingerprint=plan["fingerprint"], actual_phase_steps=plan["phase_steps"],
                checkpoint=str(checkpoint), checkpoint_sha256=study.file_hash(checkpoint))))
    monkeypatch.setattr(study.DQNAgent, "load", lambda *a, **k: object())
    monkeypatch.setattr(MaskablePPO, "load", lambda *a, **k: object())
    calls = []
    def fake_episodes(agent, phase, training_seed, seeds, **kwargs):
        calls.append((agent, training_seed, list(seeds)))
        return [dict(agent=agent, phase=phase, agent_seed=training_seed, episode_seed=s,
                     reward=0., wins=0, combats=1, hp_loss=80., invalid_actions=0,
                     act1_complete=0, floor_reached=1) for s in seeds]
    monkeypatch.setattr(study, "run_episodes", fake_episodes)
    report = study.evaluate_test(tmp_path, plan)
    assert len(calls) == 20  # 15 trained-model evaluations plus five random action seeds
    assert all(seeds == list(range(200000,200200)) for _,_,seeds in calls)
    assert all(row["n_agent_seeds"] == 5 for row in report["results"])
    assert all(row["mean_reward"]["std"] == 0. for row in report["results"])
