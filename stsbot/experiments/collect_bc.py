"""Collect public-only heuristic demonstrations; no optimization or test seeds."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from evaluate import ROOT
from stsbot.agents.heuristic_agent import HeuristicAgent
from stsbot.agents.improved_heuristic_agent import ImprovedHeuristicAgent
AGENTS={'heuristic':HeuristicAgent,'improved':ImprovedHeuristicAgent}
from stsbot.env import StsAct1Env
from stsbot.interfaces import OBS_DIM
from stsbot.seeds import load_fixed_seeds


def seed_manifest(count, rng_seed, excluded):
    if count < 2:
        raise ValueError('At least two episodes required')
    rng=random.Random(rng_seed); used=set(excluded); seeds=[]
    while len(seeds)<count:
        seed=rng.randrange(1,2**62)
        if seed not in used:
            seeds.append(seed);used.add(seed)
    split=max(1,min(count-1,int(count*.8)))
    return dict(train=seeds[:split],validation=seeds[split:])


def discounted_returns(rewards,gamma):
    out=np.zeros(len(rewards),dtype=np.float32); value=0.
    for i in reversed(range(len(rewards))):
        value=float(rewards[i])+gamma*value;out[i]=value
    return out


def collect_episode(seed,gamma=.99,agent_name='heuristic'):
    env=StsAct1Env(phase=2,fixed_seeds=[seed],asymmetric=False,strict=True)
    observations=[];masks=[];actions=[];rewards=[];terminals=[];truncations=[];combat_ends=[]
    info={};total_steps=0
    try:
        agent=AGENTS[agent_name](env);obs,_=env.reset()
        assert env.driver.seed==seed
        for total_steps in range(1,10001):
            mask=env.action_masks();action=int(agent.act(obs,mask))
            if obs.shape!=(OBS_DIM,) or not np.isfinite(obs).all() or not mask[action]:
                raise ValueError('Invalid demonstration observation or action')
            observations.append(obs.copy());masks.append(mask.copy());actions.append(action)
            obs,r,term,trunc,info=env.step(action)
            rewards.append(float(r));terminals.append(term);truncations.append(trunc)
            combat_ends.append(bool(info.get('combat_end')))
            if term or trunc: break
        if not terminals[-1] and not truncations[-1]: truncations[-1]=True
        # No privileged inputs, raw simulator state, RNG state or draw order stored.
        arrays=dict(obs=np.asarray(observations,dtype=np.float32),
            masks=np.asarray(masks,dtype=np.bool_),actions=np.asarray(actions,dtype=np.int64),
            rewards=np.asarray(rewards,dtype=np.float32),terminated=np.asarray(terminals,dtype=np.bool_),
            truncated=np.asarray(truncations,dtype=np.bool_),combat_end=np.asarray(combat_ends,dtype=np.bool_))
        arrays['returns']=discounted_returns(rewards,gamma)
        arrays['return_target_valid']=np.full(len(rewards),not truncations[-1],dtype=np.bool_)
        summary=dict(seed=seed,steps=total_steps,reward=sum(rewards),
            act1_complete=bool(info.get('act1_complete',False)),truncated=bool(truncations[-1]),
            floor=info.get('floor_reached',info.get('floor')),final_hp=int(env.driver.gc.cur_hp))
        return arrays,summary
    finally:
        env.close()


def collect(output,count=2000,rng_seed=2026120702,agent_name='heuristic'):
    output=Path(output)
    fixed=load_fixed_seeds();excluded=set(fixed['test'])|set(fixed['validation'])
    # Exclude seeds used by phase-1 snapshots and our preceding transfer evaluation.
    with gzip.open(ROOT/'data/phase1_starts.json.gz','rt') as stream:
        starts=json.load(stream)
    excluded.update(int(s[0]) for s in starts['starts'])
    transfer=ROOT/'runs/ppo_real_transfer_10000_20261207/metadata.json'
    if transfer.exists(): excluded.update(json.loads(transfer.read_text())['episode_seeds'])
    manifest=seed_manifest(count,rng_seed,excluded)
    output.mkdir(parents=True,exist_ok=False)
    paths=['stsbot/agents/heuristic_agent.py','stsbot/agents/improved_heuristic_agent.py','stsbot/env.py','stsbot/game_driver.py',
        'stsbot/observation.py','stsbot/reward.py','stsbot/experiments/collect_bc.py',
        'data/card_values.json','data/hp_loss_model.json','configs/planner.yaml','configs/seeds.json']
    metadata=dict(scope='Heuristic BC demonstrations in real StsAct1Env; no model training',
        requested_episodes=count,rng_seed=rng_seed,teacher=agent_name,gamma=.99,split_unit='whole game seed',
        seed_manifest=manifest,excluded_seed_count=len(excluded),public_observation_dim=OBS_DIM,
        asymmetric=False,compression='lossless compressed NPZ; float32 observations',
        failures_included=True,return_definition='Discounted full-run return-to-go, gamma=.99',
        truncation_policy='Keep actor labels; return_target_valid=False for entire truncated episode',
        hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths})
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    stats={};started=time.perf_counter();finished=0
    with (output/'episodes.jsonl').open('w',buffering=1) as log:
        for split,seeds in manifest.items():
            (output/split).mkdir()
            stats[split]=dict(episodes=0,transitions=0,completions=0,truncations=0,bytes=0)
            for seed in seeds:
                arrays,record=collect_episode(seed,agent_name=agent_name)
                path=output/split/f'{seed}.npz'
                np.savez_compressed(path,**arrays)
                record.update(split=split,file=str(path.relative_to(output)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                log.write(json.dumps(record)+'\n')
                s=stats[split];s['episodes']+=1;s['transitions']+=record['steps']
                s['completions']+=record['act1_complete'];s['truncations']+=record['truncated'];s['bytes']+=path.stat().st_size
                finished+=1
                if finished%100==0 or finished==count:
                    summary=dict(completed_episodes=finished,requested_episodes=count,splits=stats,
                        elapsed_seconds=time.perf_counter()-started)
                    (output/'summary.json').write_text(json.dumps(summary,indent=2))
                    print(json.dumps(summary),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=2000)
    p.add_argument('--agent',choices=sorted(AGENTS),default='heuristic')
    args=p.parse_args();collect(args.output,args.episodes,agent_name=args.agent)


if __name__=='__main__':main()
