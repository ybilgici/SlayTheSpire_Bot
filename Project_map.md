# Project Map

Turkish progress report covering verified development, experiments, final test results
and outstanding work: [learning and experiments report](report/OGRENME_DENEYLER_RAPORU_2026-12-07.md).

Read this map before searching the repository. Paths in this document are relative
to the team repository root. This repository is the delivery copy; the surrounding
workspace is historical mock development and is not required for imports.

## Current status

- Final delivery package: [frozen demo policy](models/README.md),
  [raw development curves](report/results/learning_curves/README.md), and tracked
  [terminal_audit.py](stsbot/experiments/terminal_audit.py). The model hash is checked
  against frozen final-test inputs by [test_delivery_model.py](tests/test_delivery_model.py).
  No training/tuning or live-game success claim is part of this handoff.

- Learning integration is on local `learning`, initially based on team main `818201c`.
- Simulator, real `StsAct1Env`, heuristic agent and phase-1 starts are available.
- `train.py --env real` now dispatches to [real_training.py](stsbot/experiments/real_training.py)
  for fixed-step PPO/asymmetric PPO/DQN pilots in StsAct1Env. Default is still mock.
  `--n-envs` enables spawned SubprocVecEnv for PPO; DQN is single-env. Real DQN requires
  explicit phase1_episodes; no mock horizon is assumed. The new runner evaluates
  five team validation seeds at start/mid/end and checks checkpoint reload equality.
  Pilot phase-2 selection currently uses mean reward, not the final study selector.
  The final fair-study protocol still needs real-environment integration.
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

[final_bc_test.py](stsbot/experiments/final_bc_test.py) freezes five development-selected
BC/PPO checkpoints plus heuristic/random baselines before one evaluation on the
official 200 real test seeds. The write-once report is in the named final-test run;
do not tune subsequent settings on these results or claim these seeds remain unused.
Models have one training seed each; training-seed standard deviations are unavailable.
Input checkpoint/data/source hashes and paired per-seed outcomes are recorded.

[boss_ablation.py](stsbot/experiments/boss_ablation.py) compares final fixed-budget
phase-1 weights from an identical checkpoint: normal/elite/boss mixture 50/25/25
versus 20/20/60. A local subclass selects replay pools while delegating simulator,
reward and masks to the unchanged team environment. Source game seeds are split
by stable SHA256 bucket before training; reserved team seeds are excluded. A fixed
120-combat isolated panel (40 per type) measures boss gains and normal/elite regressions.
The same 400 reused BC-validation full runs record completion and failure encounter
counts before/after both arms. This is a single-seed development ablation, not final
test evidence or proof of generalization. No phase-2 training or BC auxiliary loss
is added. Check: [test_boss_ablation.py](tests/test_boss_ablation.py).

[bc_finetune.py](stsbot/experiments/bc_finetune.py) is a separate development
experiment: critic-only regression on valid BC return targets, then low-learning-rate
PPO in full real Act 1. Actor is checked unchanged during critic warmup. Source
BC is preserved, and development completion counts select the best checkpoint;
final weights may regress. No boss reweighting or auxiliary BC loss is included.
`--skip-warmup` continues an existing fine-tuned checkpoint. Repeated 100-seed
validation is tuning evidence, not proof of held-out superiority over the teacher.
Critic target masking/actor preservation check: [test_bc_finetune.py](tests/test_bc_finetune.py).

[behavior_clone.py](stsbot/experiments/behavior_clone.py) trains only the standard
PPO actor from frozen BC episode shards: masked negative log likelihood, actor
MLP/action-head Adam updates, no critic or PPO updates. Episode blocks are shuffled
and streamed rather than loading all dense observations at once. Minimum validation
label cross entropy selects the checkpoint; a fixed first 100 BC-validation seeds
then compare initial actor, BC and recorded heuristic outcomes. These are development
validation runs, never final test evidence. Critic equality and checkpoint reload
are verified. See [test_behavior_clone.py](tests/test_behavior_clone.py). The saved
PPO critic remains untrained and requires attention in later RL fine-tuning.

[collect_bc.py](stsbot/experiments/collect_bc.py) collects real heuristic public
demonstrations without training. Default 2000 unique game seeds are split 80/20
before collection, excluding team validation/test, phase-1 source snapshots and
the known 10000-seed transfer evaluation. Each whole episode is a compressed NPZ
with float32 public observations, boolean masks, legal action labels, rewards,
terminal/truncation flags, combat boundaries and gamma-.99 returns-to-go. No
private critic inputs are stored. Failed runs are retained. Truncated episodes
keep actor labels but their return targets are marked invalid (no false zero
bootstrap). Per-episode manifest includes split, result, path and SHA256. A source
and data-hash manifest is saved before collection. Source/split/return checks:
[test_collect_bc.py](tests/test_collect_bc.py). Collection must complete and its
files must be audited before BC training; this is not a trained BC model.

[vector_benchmark.py](stsbot/experiments/vector_benchmark.py) compares 1/4/8 real PPO
environments with equal 2048-transition rollout batches and 4096 total transitions.
Report training-only throughput separately from startup/validation/reload wall time.
These short timings are provisional, not a final multi-hour training budget.
Real training checks are in [test_real_training.py](tests/test_real_training.py).
The real pilot retains optimizer state (and DQN replay in memory) between phases.
BC, boss reweighting and critic pretraining are not included.
`evaluate.py --env real --model ...` validates saved policies in the real simulator
using team validation seeds; it does not silently run mock-specific baselines.

[real_rollouts.py](stsbot/experiments/real_rollouts.py) evaluates one explicitly
selected frozen checkpoint in real phase-2 StsAct1Env. It streams per-episode and
per-combat JSONL, saves unique random seeds excluding team validation/test lists,
checkpoint/data/source hashes and a progress summary. Current use is explicitly
mock-trained PPO transfer, not a real-trained model or final held-out comparison.
No optimization occurs. A 10000-step episode cap, truncations and exceptions are
recorded separately; all attempted seeds remain in the denominator.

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
