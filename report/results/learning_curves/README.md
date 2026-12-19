# Raw development learning curves

These CSV files preserve the original run rows and numeric values. Git may normalize
line endings from CRLF to LF; this does not change the measurements.
They contain validation/development measurements, not new final-test results.

| Delivered file | Original run file | Horizontal axis |
|---|---|---|
| bc_5epochs.csv | runs/bc_actor_20261207/learning_curve.csv | BC epoch |
| bc_20epochs.csv | runs/bc_actor_20epochs_20261207/learning_curve.csv | BC epoch |
| ppo_finetune.csv | runs/bc_ppo_finetune_20261207/learning_curve.csv | Additional PPO environment steps in first run |
| ppo_continue.csv | runs/bc_ppo_continue_20261207/learning_curve.csv | Additional PPO environment steps since loading selected earlier checkpoint |
| critic_warmup.csv | runs/bc_ppo_finetune_20261207/critic_curve.csv | Critic-only epoch |

`accuracy` is a fraction over 47349 validation action labels from 400 held-out BC
episodes. `completions` is a count over the fixed first 100 BC-validation game seeds;
divide by 100 for a fraction, or retain the number as a percentage. The same
development panel was reused for checkpoint selection. It is not the official
200-seed final test set.

The continuation starts from an earlier validation-best checkpoint, not the first
run's final weights. Its zero point therefore repeats a selected earlier state;
do not concatenate the two PPO CSVs as one uninterrupted training trajectory.
The CSVs represent one training seed, so do not plot training-seed standard-deviation
bands. Final results remain fixed in [the final report](../final_bc_test_200_20261207/summary.json).
