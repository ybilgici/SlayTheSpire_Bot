# Project Map

Read this map before searching the repository. Paths in this document are relative
to the team repository root. This repository is the delivery copy; the surrounding
workspace is historical mock development and is not required for imports.

## Current status

- Learning integration is on local `learning`, initially based on team main `818201c`.
- Simulator, real `StsAct1Env`, heuristic agent and phase-1 starts are available.
- Learning runners still use **MockStsEnv**. Real environment availability does not
  mean PPO/DQN training is connected to it.
- Team `stsbot` imports are direct. There is no external `contract/` dependency.
- Local simulator build succeeded. Last full check: **129 passed, 1 skipped,
  3 subtests passed** on 2026-12-01. The long CartPole test is opt-in.
- Historical mock results are not real-game evidence. DQN's mock learning
  criterion remains unresolved.

See [learning integration notes](docs/LEARNING.md) for scope and remaining work.

## Navigation

| Task | Owning files | Focused checks |
|---|---|---|
| Train PPO, asymmetric PPO or DQN | [train.py](train.py), [configs/](configs/) | [test_train_mock.py](tests/test_train_mock.py) |
| Masked DQN and replay | [dqn.py](stsbot/dqn.py) | [test_dqn.py](tests/test_dqn.py), [test_success_replay.py](tests/test_success_replay.py) |
| Public actor, private critic | [policies.py](stsbot/policies.py) | [test_actor_priv.py](tests/test_actor_priv.py) |
| Portable `act(obs, mask)` loading | [policy_io.py](stsbot/policy_io.py) | [test_actor_priv.py](tests/test_actor_priv.py), [test_dqn.py](tests/test_dqn.py) |
| Evaluation and aggregation | [evaluate.py](evaluate.py) | [test_train_mock.py](tests/test_train_mock.py), [test_fairness.py](tests/test_fairness.py) |
| Five-seed curriculum and held-out study | [study.py](stsbot/experiments/study.py), [study.yaml](configs/study.yaml) | [test_study.py](tests/test_study.py) |
| Fair-comparison preflight | [fairness_audit.py](stsbot/experiments/fairness_audit.py) | [test_fairness.py](tests/test_fairness.py) |
| HP loss regression, decision 11C | [hp_loss.py](stsbot/experiments/hp_loss.py) | [test_hp_loss.py](tests/test_hp_loss.py) |
| Paired card values, A1 / CRN | [card_values.py](stsbot/experiments/card_values.py) | [test_card_values.py](tests/test_card_values.py) |
| Planner grid search, A6 | [planner_grid.py](stsbot/experiments/planner_grid.py) | [test_planner_grid.py](tests/test_planner_grid.py) |
| Real environment integration | [env.py](stsbot/env.py), [game_driver.py](stsbot/game_driver.py), [SIM_ENV.md](docs/SIM_ENV.md) | [test_env.py](tests/test_env.py), [test_cheating_guards.py](tests/test_cheating_guards.py) |
| Canonical observation/action contract | [interfaces.py](stsbot/interfaces.py), [actions.py](stsbot/actions.py), [vocab.py](stsbot/vocab.py) | [test_contract.py](tests/test_contract.py), [test_actions.py](tests/test_actions.py) |
| Observation and reward | [observation.py](stsbot/observation.py), [reward.py](stsbot/reward.py) | [test_observation.py](tests/test_observation.py), [test_reward.py](tests/test_reward.py) |
| Shared game rules and heuristic | [rules/](stsbot/rules/), [heuristic_agent.py](stsbot/agents/heuristic_agent.py) | [test_route_planner.py](tests/test_route_planner.py), [test_env.py](tests/test_env.py) |
| Team seed allocation | [seeds.json](configs/seeds.json), [seeds.py](stsbot/seeds.py) | [test_seeds.py](tests/test_seeds.py) |
| Simulator build and setup | [README.md](README.md), [sim.py](stsbot/sim.py), [sts_lightspeed/](sts_lightspeed/) | Full suite after local build |

## Package and ownership boundaries

Learning-owned code: root training/evaluation runners; DQN, asymmetric policy and
policy loader; experiment utilities; algorithm configs and learning tests.
Interface files are frozen shared infrastructure. Simulator, rules and real-game
files belong to their respective teammates; do not alter them as an import fix.
Learning changes must preserve public observation 4686, private critic input 730,
76 masked actions and the shared reward contract.

The package is a regular [stsbot/](stsbot/) package. Evaluation exposes an explicit
list of contract source files for metadata hashes. Do not recreate the historical
`sys.path`/package-path bootstrap or silently omit contract files from provenance.

## Experiment flows

Training -> periodic deterministic validation -> best/final checkpoint -> reload
check -> per-run metadata and reports. Phase 2 continues phase-1 final weights;
the study retains DQN replay in memory between phases. Portable DQN checkpoints
do not contain replay.

[study.yaml](configs/study.yaml) currently defines a mock-only plan: three methods,
five seeds, 716800 phase-1 + 307200 phase-2 steps per model, 50 validation seeds
and 200 shared test seeds. This study-local allocation must be reconciled with
the team's seed manifest before real experiments. Its final evaluator includes
random; a real heuristic adapter is still required. Test evaluation is write-once
and requires frozen source/checkpoint hashes. Do not reuse old plans after migration.

Measurement utilities write new output directories:

- HP regression consumes combat records, includes defeats and splits by episode
  seed. Real fitting needs four encounter categories and acquired-card variation.
- Card measurement samples heuristic deck snapshots and an independent Act 1 pool;
  skip and candidates share contexts/seeds. Simulator/heuristic adapter must reset
  state and preserve exogenous random-stream coupling.
- Planner tuning compares the fixed 3x3 grid on common training seeds, maximizing
  Act 1 completion. Real mode requires the measured HP model and at least 200 runs
  per candidate. Freeze the result before RL training.

Mock HP/card/planner outputs are incomplete or null controls. Never deploy those
outputs as calibrated production data. Real adapters remain integration work.
Historical ablation scripts/configs are diagnostics, not final-comparison defaults.

## Verification and generated files

Run from this repository root using the configured Python environment:

```sh
python -m pytest -q tests/test_dqn.py
python -m pytest -q tests/test_actor_priv.py tests/test_train_mock.py tests/test_study.py
python -m pytest -q tests/test_hp_loss.py tests/test_card_values.py tests/test_planner_grid.py
python -m pytest -q
```

Real tests need a locally built simulator. Follow [README.md](README.md); do not
copy machine-specific binaries between machines. Virtual environments, build
products, TensorBoard logs, large checkpoints and raw runs are not branch deliverables.
Inspect named run summaries/validation files only when a task requires them;
prefer source/tests over a broad scan of historical outputs.

## Next integration milestones

1. Connect runners to real phase-1/phase-2 environments, asymmetric input and team seeds.
2. Verify one pilot seed per method; measure throughput and freeze step/epsilon budgets.
3. Connect real measurement adapters and the heuristic baseline; calibrate data files.
4. Freeze a clean commit and distribute final training seeds across machines.
5. Evaluate on held-out seeds and write report sections 3–6.

Update this map when the controlling entry points, dependencies or verified scope change.
