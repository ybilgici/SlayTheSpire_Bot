"""PPO end-to-end training throughput with equal environment-step budgets."""
import argparse
import json
import time

import yaml

from evaluate import ROOT
from stsbot.experiments.real_training import run_phase


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    args=p.parse_args()
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for count in (1,4,8):
        config=yaml.safe_load((ROOT/'configs/ppo.yaml').read_text())
        # Keep rollout batch (2048), optimizer batch and epochs equal.
        config.update(n_steps=2048//count,batch_size=64,n_epochs=2)
        started=time.perf_counter()
        _,result=run_phase('ppo',1,4096,out/f'envs{count}',n_envs=count,config=config)
        result['wall_seconds_including_setup_validation_reload']=time.perf_counter()-started
        results.append(result)
        (out/'summary.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
