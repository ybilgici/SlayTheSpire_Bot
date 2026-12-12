"""Paired fixed-budget phase-1 mixture ablation; development validation only."""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from evaluate import ROOT,write_csv
from stsbot.env import StsAct1Env
from stsbot.policy_io import load_policy
from stsbot.seeds import load_fixed_seeds


def source_is_validation(seed):
    return int(hashlib.sha256(str(seed).encode()).hexdigest()[:8],16)%5==0


class MixtureEnv(StsAct1Env):
    """Select a pool, then delegate replay/reward/masks to unchanged team env."""
    def __init__(self,seed,weights,validation=False):
        super().__init__(phase=1,rng_seed=seed,strict=True)
        if len(weights)!=3 or min(weights)<0 or not np.isclose(sum(weights),1):
            raise ValueError('Expected normal/elite/boss probabilities summing to one')
        self.weights=weights
        fixed=load_fixed_seeds();reserved=set(fixed['test'])|set(fixed['validation'])
        self.pools={}
        for kind,indices in self._by_type.items():
            self.pools[kind]=[i for i in indices
                if (s:=self._starts['runs'][self._starts['starts'][i][0]]['seed']) not in reserved
                and source_is_validation(s)==validation]
            if not self.pools[kind]:raise ValueError(f'Empty {kind} pool')

    def _reset_phase1(self):
        kind=self._rng.choices(('normal','elite','boss'),weights=self.weights,k=1)[0]
        original=self._by_type
        self._by_type={kind:self.pools[kind]}
        try:super()._reset_phase1()
        finally:self._by_type=original


def full_runs(checkpoint,seeds,out):
    policy=load_policy(checkpoint);episodes=[];combats=[]
    for seed in seeds:
        env=StsAct1Env(phase=2,fixed_seeds=[seed],strict=True)
        try:
            obs,_=env.reset();term=trunc=False;info={};reward=0.;last={};boss_reached=False
            for steps in range(1,10001):
                mask=env.action_masks();action=policy.act(obs,mask)
                obs,r,term,trunc,info=env.step(action);reward+=r
                if info.get('combat_end'):
                    last=dict(info);boss_reached|=info['encounter_type']=='boss'
                    combats.append(dict(episode_seed=seed,**info))
                if term or trunc:break
            if not term:trunc=True
            episodes.append(dict(seed=seed,complete=int(info.get('act1_complete',False) and not trunc),
                boss_reached=int(boss_reached),reward=reward,truncated=int(trunc),
                failure_type=last.get('encounter_type') if not info.get('act1_complete') else None,
                failure_encounter=last.get('encounter') if not info.get('act1_complete') else None))
        finally:env.close()
    write_csv(out/'episodes.csv',episodes);write_csv(out/'combats.csv',combats)
    failures=[r for r in episodes if not r['complete']]
    boss=[r for r in combats if r['encounter_type']=='boss']
    return dict(episodes=len(episodes),completions=sum(r['complete'] for r in episodes),
        failures=len(failures),failure_types=dict(Counter(r['failure_type'] for r in failures)),
        failure_encounters=dict(Counter(r['failure_encounter'] for r in failures)),
        boss_combats=len(boss),boss_wins=sum(bool(r['won']) for r in boss),
        truncations=sum(r['truncated'] for r in episodes))


def isolated(checkpoint,out):
    policy=load_policy(checkpoint);rows=[]
    for kind,weights in [('normal',(1,0,0)),('elite',(0,1,0)),('boss',(0,0,1))]:
        env=MixtureEnv(99001,weights,validation=True)
        try:
            for index in range(40):
                obs,_=env.reset();term=trunc=False;info={};reward=0.
                for steps in range(1,10001):
                    obs,r,term,trunc,info=env.step(policy.act(obs,env.action_masks()));reward+=r
                    if term or trunc:break
                rows.append(dict(kind=kind,index=index,source_seed=env.driver.seed,
                    encounter=info.get('encounter'),won=int(info.get('won',False)),
                    truncated=int(trunc or not term),reward=reward))
        finally:env.close()
    write_csv(out/'isolated_combats.csv',rows)
    return {kind:dict(combats=40,wins=sum(r['won'] for r in rows if r['kind']==kind)) for kind in ('normal','elite','boss')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=65536);a=p.parse_args()
    if a.steps<=0 or a.steps%2048:raise ValueError('Steps must align with 2048 transition rollouts')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    manifest=json.loads((a.data/'metadata.json').read_text());seeds=manifest['seed_manifest']['validation']
    metadata=dict(checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        steps_per_arm=a.steps,n_envs=8,learning_rate=.00001,n_steps=256,n_epochs=4,batch_size=256,
        clip_range=.1,ent_coef=.001,target_kl=.01,training_rng_seeds=list(range(700,708)),
        arms=dict(standard=[.5,.25,.25],boss_weighted=[.2,.2,.6]),
        phase1_source_split='SHA256(game seed) prefix modulo 5 == 0 for validation, others train; team reserved seeds excluded',
        full_run_validation_seeds=seeds,selection='Final fixed-budget weights only; no checkpoint search',
        scope='Single-seed development ablation; 400 reused BC-validation seeds, not final tests',
        sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                 ['stsbot/env.py','stsbot/experiments/boss_ablation.py','data/phase1_starts.json.gz','data/card_values.json','data/hp_loss_model.json','configs/planner.yaml']})
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    results={};base=a.output/'baseline';base.mkdir()
    results['baseline']=dict(full_runs=full_runs(a.checkpoint,seeds,base),isolated=isolated(a.checkpoint,base))
    print(json.dumps(dict(arm='baseline',**results['baseline'])),flush=True)
    for name,weights in metadata['arms'].items():
        out=a.output/name;out.mkdir()
        env=SubprocVecEnv([partial(MixtureEnv,700+i,weights) for i in range(8)],start_method='spawn')
        try:
            model=MaskablePPO.load(a.checkpoint,env=env,device='cpu',learning_rate=.00001,n_steps=256,
                n_epochs=4,batch_size=256,clip_range=.1,ent_coef=.001,target_kl=.01)
            initial=model.num_timesteps;started=time.perf_counter()
            model.learn(total_timesteps=a.steps,reset_num_timesteps=False)
            assert model.num_timesteps-initial==a.steps
            model.save(out/'final_model.zip');elapsed=time.perf_counter()-started
        finally:env.close()
        results[name]=dict(actual_training_steps=a.steps,training_seconds=elapsed,
            full_runs=full_runs(out/'final_model.zip',seeds,out),isolated=isolated(out/'final_model.zip',out))
        (a.output/'summary.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(dict(arm=name,**results[name])),flush=True)
    (a.output/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
