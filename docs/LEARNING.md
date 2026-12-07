# Learning integration status

The learning implementation lives directly in this repository. Run commands
from its root, with its dependencies installed in the selected Python environment.
It imports the team's `stsbot.interfaces`, `vocab`, `actions`, and `mock_env`
directly; no sibling workspace or external `contract/` directory is needed.
The frozen interface files and simulator-owned files are unchanged.
Use [Project_map.md](../Project_map.md) for source ownership, entry points and tests.

## Current scope

`train.py --env real` now supports fixed-step real PPO/asymmetric PPO/DQN pilots.
`evaluate.py --env real --model ...` supports real validation. Both default to mock;
`stsbot.experiments.study` remains mock-only. Configs `ppo.yaml`, `ppo_asym.yaml`,
and `dqn.yaml` contain the learning runner's flat mock-development settings.
Do not start the 15 real-environment final trainings with these commands.

Real pilot: `python -m stsbot.experiments.real_training --output runs/real_pilot`.
This trains each method for 4096 steps per phase with small pilot PPO updates;
it is a plumbing check, not convergence evidence. DQN uses a provisional explicit
1000-episode phase-1 epsilon horizon. `vector_benchmark` compares 1/4/8 workers.
All checkpoints, resolved configs and data/source hashes are written per phase.

```sh
python -m pytest -q tests/test_dqn.py tests/test_actor_priv.py tests/test_train_mock.py tests/test_study.py
python -m stsbot.experiments.study  # plan only; no training
```

Study plans and checkpoint hashes are tied to the source layout. Old outer-workspace
plans/checkpoints/results are not copied or silently reused in this branch.
No historical mock win rate is real-game evidence. DQN's mock learning criterion
remains unresolved; correct mechanics and passing tests alone do not establish it.

## Measurement utilities

```sh
python -m stsbot.experiments.hp_loss --mock --output runs/hp_loss_mock
python -m stsbot.experiments.card_values --mock --cards BASH ANGER --output runs/card_values_mock
python -m stsbot.experiments.planner_grid --mock --output runs/planner_mock
```

Each command writes a new directory and refuses to overwrite results. Mock outputs
are plumbing/null controls and must not replace production data or planner configs.
For real measurements, HP-loss accepts combat CSV; card-value and planner tools
accept simulator/heuristic factories. Their docstrings specify adapter APIs.
Adapters still need to be connected to the team's actual simulator.

## Remaining work

1. Other machines must build `slaythespire` locally and run all team tests; this Mac is verified below.
2. Connect training and evaluation to StsAct1Env, phase-1 starts and team seed lists.
3. Verify each method with one real pilot; measure speed and freeze step/epsilon budgets.
4. Connect real measurement adapters and heuristic baseline; calibrate HP/card/planner files.
5. Freeze one clean commit and machine/seed allocations before final training and held-out tests.

## Local verification (2026-12-01)

Based on team main `818201c` (sim-env merge). Simulator compiled locally with
AppleClang and Python 3.15.2. Full repository suite after learning integration:
**129 passed, 1 skipped, 3 subtests passed**. The skip is the opt-in long
CartPole learning check. Four warnings concern infinite Gymnasium observation
bounds. `git diff --check` passed. This verifies integration and tests, not
real-environment learning by PPO/DQN. No training was launched by this migration.

Dependencies are already listed in the team's requirements. CMake is a local build
tool, not a new learning runtime dependency. Simulator binaries and virtual environments
are machine-local and must not be committed. Diagnostic experiments and configs
are retained separately from the standard study settings for reproducibility.
