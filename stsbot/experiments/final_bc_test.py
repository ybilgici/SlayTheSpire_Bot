"""One-shot frozen checkpoint comparison on the official 200 test game seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from evaluate import ROOT,write_csv
from stsbot.env import StsAct1Env
from stsbot.agents.heuristic_agent import HeuristicAgent
from stsbot.agents.random_agent import RandomAgent
from stsbot.experiments.boss_ablation import full_runs
from stsbot.seeds import load_fixed_seeds


def baseline(name,seeds,out):
    rows=[]
    for seed in seeds:
        env=StsAct1Env(phase=2,fixed_seeds=[seed],strict=True)
        try:
            agent=HeuristicAgent(env) if name=='heuristic' else RandomAgent(seed)
            obs,_=env.reset();term=trunc=False;info={};reward=0.
            for steps in range(1,10001):
                mask=env.action_masks();action=agent.act(obs,mask)
                obs,r,term,trunc,info=env.step(action);reward+=r
                if term or trunc:break
            if not term:trunc=True
            rows.append(dict(seed=seed,complete=int(info.get('act1_complete',False) and not trunc),
                truncated=int(trunc),reward=reward,steps=steps))
        finally:env.close()
    write_csv(out/'episodes.csv',rows)
    return dict(episodes=len(rows),completions=sum(r['complete'] for r in rows),truncations=sum(r['truncated'] for r in rows))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    seeds=load_fixed_seeds()['test']
    assert len(seeds)==200 and len(set(seeds))==200
    models=dict(bc5='runs/bc_actor_20261207/best_model.zip',
        bc20='runs/bc_actor_20epochs_20261207/best_model.zip',
        bc_ppo='runs/bc_ppo_continue_20261207/best_model.zip',
        phase1_standard='runs/boss_ablation_20261207/standard/final_model.zip',
        phase1_boss='runs/boss_ablation_20261207/boss_weighted/final_model.zip')
    for meta in (ROOT/'runs/bc_demonstrations_2000_20261207/metadata.json',):
        manifest=json.loads(meta.read_text())['seed_manifest']
        assert not set(seeds)&set(manifest['train']+manifest['validation'])
    out=args.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    frozen=dict(scope='Official real test seeds; single trained seed per model; no tuning or retraining',
        test_seeds=seeds,models={name:dict(path=path,sha256=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()) for name,path in models.items()},
        selection='Frozen before test from prior development comparisons; no post-test checkpoint search',
        baselines=['heuristic','random'],sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['stsbot/env.py','stsbot/game_driver.py','data/card_values.json','data/hp_loss_model.json','configs/planner.yaml','stsbot/experiments/final_bc_test.py']})
    (out/'frozen_inputs.json').write_text(json.dumps(frozen,indent=2))
    results={}
    for name in ('heuristic','random'):
        folder=out/name;folder.mkdir();results[name]=baseline(name,seeds,folder)
        print(json.dumps(dict(method=name,**results[name])),flush=True)
    for name,path in models.items():
        folder=out/name;folder.mkdir();results[name]=full_runs(ROOT/path,seeds,folder)
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==frozen['models'][name]['sha256']
        print(json.dumps(dict(method=name,**results[name])),flush=True)
        (out/'progress.json').write_text(json.dumps(results,indent=2))
    teacher=list(csv.DictReader((out/'heuristic/episodes.csv').open()))
    for name,result in results.items():
        result['completion_rate']=result['completions']/200
        rows=list(csv.DictReader((out/name/'episodes.csv').open()))
        assert [r['seed'] for r in rows]==[str(s) for s in seeds]
        result['paired_wins_vs_heuristic']=sum(a['complete']=='1' and b['complete']=='0' for a,b in zip(rows,teacher))
        result['paired_losses_vs_heuristic']=sum(a['complete']=='0' and b['complete']=='1' for a,b in zip(rows,teacher))
    report=dict(results=results,scope=frozen['scope'],limitations=[
        'One trained seed per model; cannot estimate training-seed standard deviation.',
        'Several models evaluated; do not use this test to choose further training settings.'])
    (out/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
