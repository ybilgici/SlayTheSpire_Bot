# Frozen demo policy handoff

The delivered [bc_ppo_final.zip](bc_ppo_final.zip) is the unmodified BC-to-PPO
checkpoint evaluated on the official 200 test seeds (124/200 completions).
Heuristic: 122/200; the paired difference is not significant (p approximately 0.885).
No new training or test-based tuning is part of this delivery.

SHA256:

```text
5c98f20714411a1d15a9971df1f963b864f60fe4b79a2f6c5a40b0b707b703f9
```

This matches `models.bc_ppo.sha256` in
[frozen_inputs.json](../report/results/final_bc_test_200_20261207/frozen_inputs.json).
The old `runs/` path there is historical provenance; use this delivered path now.

Run from the repository root after installing the project dependencies:

```python
from stsbot import policy_io
policy = policy_io.load_policy("models/bc_ppo_final.zip")
action = policy.act(obs, mask)
```

One-line loader, after the import:
`policy_io.load_policy("models/bc_ppo_final.zip")`.
Public observation: finite float32 shape (4686,). Mask: boolean shape (76,),
with at least one legal action. Inference is deterministic and CPU-based.
Private observations are not required. Live-game JSON conversion and action-to-command
mapping remain the real-game adapter's responsibility. Model transfer alone is not
evidence that live Act 1 play works.

## Delivery verification on 12 December 2026

- Focused model/audit/training checks: 14 passed.
- Fresh local Git clone of delivery commit `bbb2885`: 144 passed, 1 skipped,
  3 subtests passed. No untracked development modules were present.
- This clone reused the existing machine-local simulator binary via STS_BUILD_DIR.
  Rebuilding the simulator from scratch on a clean machine remains roadmap Step 2.
- The skipped test is the opt-in long CartPole check. Four Gymnasium warnings
  concern unbounded observation-space limits.

## Two versions (20 December 2026)

| Name in the report | Teacher (rule-based) | Trained model | Notes |
|---|---|---|---|
| v1 "heuristic" | `stsbot/agents/heuristic_agent.py` (`HeuristicAgent`) | `bc_ppo_final.zip` (sha256 `5c98f207…03f9`) | Frozen 7 Dec model, unchanged. Never uses potions. |
| v2 "improved heuristic" | `stsbot/agents/improved_heuristic_agent.py` (`ImprovedHeuristicAgent`) | `bc_ppo_improved.zip` (sha256 `6ef40c9b…63f6`) | Teacher adds potion use and multi-enemy kill rules. Same training protocol as v1. |
| v3 "improved heuristic + re-measured rules + shop" | same teacher as v2 | `bc_ppo_v3.zip` (sha256 `3504654a…7fb9`) | Non-combat tables re-measured with the v2 teacher (`data/v3/`, `configs/planner_v3.yaml`); buys in shops. Trained under `STSBOT_RULES=v3`, same protocol. |

v2 training protocol (identical to v1): 2,000 teacher demonstrations (`collect_bc --agent improved`), BC actor
20 epochs, critic warm-up, PPO fine-tune 131,072 steps, continue 262,144 steps from the best checkpoint;
checkpoint chosen on the same 100 development validation seeds. Curves: `report/results/learning_curves_v2/`.

Paired comparison on 1,000 new seeds (official test seeds excluded, they were used on 7 Dec):
`report/results/compare_v1_v2_20261220/summary.json` (v1, v2) and
`report/results/compare_v1_v2_v3_20261221/summary.json` (v1, v2, v3; another new seed set).
Versions bundle model + non-combat rules: `stsbot/versions.py`. Live bot model choice: first argument of
`stsbot/real_game/comm_bot.py` (default v1).
