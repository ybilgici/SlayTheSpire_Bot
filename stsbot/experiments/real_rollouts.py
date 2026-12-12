"""Stream frozen-policy Act 1 transfer evaluations; never train or select models."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from stsbot.env import StsAct1Env
from stsbot.policy_io import load_policy
from stsbot.seeds import load_fixed_seeds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=10000)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261207)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_policy(args.model)
    fixed = load_fixed_seeds()
    excluded = set(fixed['test']) | set(fixed['validation'])
    rng = random.Random(args.seed)
    seeds = []
    used = set(excluded)
    while len(seeds) < args.episodes:
        seed = rng.randrange(1, 2**62)
        if seed not in used:
            seeds.append(seed); used.add(seed)
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    meta = dict(model=str(args.model.resolve()), model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        scope='Mock-trained PPO transferred to real StsAct1Env; not real-trained policy',
        environment='StsAct1Env', phase=2, deterministic_policy=True,
        episode_count=args.episodes, rng_seed=args.seed, episode_seeds=seeds,
        reserved_validation_and_test_excluded=True, per_episode_step_cap=10000,
        source_hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [root/'stsbot/env.py',root/'stsbot/game_driver.py',root/'data/card_values.json',
                      root/'data/hp_loss_model.json',root/'configs/planner.yaml',Path(__file__)]})
    (args.output/'metadata.json').write_text(json.dumps(meta,indent=2))
    wins = errors = truncated_count = 0
    started = time.perf_counter()
    with (args.output/'episodes.jsonl').open('w',buffering=1) as episodes, (args.output/'combats.jsonl').open('w',buffering=1) as combats:
        for index, seed in enumerate(seeds):
            env = StsAct1Env(phase=2, fixed_seeds=[seed], strict=True)
            total = 0.; steps = fights = won = invalid = 0
            info = {}; term = trunc = False
            error = None
            try:
                obs, _ = env.reset()
                for steps in range(1,10001):
                    mask = env.action_masks()
                    action = model.act(obs,mask)
                    invalid += int(not mask[action])
                    obs,reward,term,trunc,info = env.step(action)
                    total += float(reward)
                    if info.get('combat_end'):
                        fights += 1; won += int(info['won'])
                        combats.write(json.dumps(dict(episode_index=index,requested_seed=seed,**info))+'\n')
                    if term or trunc:
                        break
                if not term and not trunc:
                    trunc = True
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                errors += 1
            finally:
                actual_seed = env.driver.seed if env.driver else None
                final_hp = env.driver.gc.cur_hp if env.driver else None
                env.close()
            complete = bool(info.get('act1_complete',False)) and error is None and not trunc
            wins += complete; truncated_count += bool(trunc)
            row = dict(episode_index=index,requested_seed=seed,actual_seed=actual_seed,
                act1_complete=complete,terminated=bool(term),truncated=bool(trunc),error=error,
                reward=total,steps=steps,combats=fights,wins=won,invalid_actions=invalid,
                floor=info.get('floor_reached',info.get('floor')),final_hp=final_hp,
                elites=info.get('elites'),rests=info.get('rests'),smiths=info.get('smiths'))
            episodes.write(json.dumps(row)+'\n')
            summary = dict(completed_episodes=index+1,requested_episodes=args.episodes,
                act1_completions=wins,completion_rate=wins/(index+1),errors=errors,
                truncated_episodes=truncated_count,elapsed_seconds=time.perf_counter()-started)
            if (index+1)%100 == 0 or index+1==args.episodes:
                (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
                print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
