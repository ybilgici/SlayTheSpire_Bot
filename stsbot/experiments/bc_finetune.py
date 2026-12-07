"""Development experiment: critic warm-up then low-LR full-run PPO from BC."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from evaluate import write_csv
from stsbot.experiments.real_training import make_env
from stsbot.experiments.behavior_clone import rollouts


def critic_epoch(policy,records,data,optimizer=None):
    total=n=0
    for row in records:
        with np.load(data/row['file'],allow_pickle=False) as d:
            keep=d['return_target_valid']
            obs=d['obs'][keep];targets=d['returns'][keep]
        for i in range(0,len(obs),256):
            x=torch.as_tensor(obs[i:i+256]); y=torch.as_tensor(targets[i:i+256])
            with torch.set_grad_enabled(optimizer is not None):
                pred=policy.predict_values(x).flatten()
                loss=torch.nn.functional.mse_loss(pred,y)
                if optimizer:
                    optimizer.zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(policy.mlp_extractor.value_net.parameters())+list(policy.value_net.parameters()),.5)
                    optimizer.step()
            total+=float(loss.detach())*len(y);n+=len(y)
    return total/max(1,n)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=131072)
    p.add_argument('--skip-warmup',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    if args.steps<=0 or args.steps%16384:
        raise ValueError('Steps must be a positive multiple of 16384')
    torch.set_num_threads(1);torch.manual_seed(0)
    rows=[json.loads(x) for x in (args.data/'episodes.jsonl').open()]
    train=[r for r in rows if r['split']=='train'];valid=[r for r in rows if r['split']=='validation']
    seeds=[r['seed'] for r in valid[:100]];teacher={r['seed']:r['act1_complete'] for r in valid}
    model=MaskablePPO.load(args.checkpoint,device='cpu')
    actor={n:t.detach().clone() for n,t in model.policy.named_parameters() if 'policy_net' in n or 'action_net' in n}
    params=list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters())
    opt=torch.optim.Adam(params,lr=.0003)
    warm=[];best=float('inf');started=time.perf_counter()
    metadata=dict(scope='Development validation; BC + critic warmup + PPO, not pure PPO',
        checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        data=str(args.data.resolve()),rollout_seeds=seeds,critic_epochs=0 if args.skip_warmup else 3,ppo_steps=args.steps,
        n_envs=8,learning_rate=.00001,n_steps=256,batch_size=256,n_epochs=4,
        clip_range=.1,ent_coef=.001,target_kl=.01,
        selection='Maximum completion count on same 100 development validation seeds; never final tests',
        boss_reweighting=False,bc_auxiliary_loss=False)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    for epoch in range(1 if args.skip_warmup else 4):
        train_loss=critic_epoch(model.policy,train,args.data,opt) if epoch else None
        val=critic_epoch(model.policy,valid,args.data)
        warm.append(dict(epoch=epoch,train_mse=train_loss,validation_mse=val))
        write_csv(out/'critic_curve.csv',warm)
        if val<best:
            best=val;model.save(out/'critic_warm.zip')
        print(json.dumps(warm[-1]),flush=True)
    assert all(torch.equal(actor[n],t) for n,t in model.policy.named_parameters() if n in actor)
    del model
    env=SubprocVecEnv([partial(make_env,2,100+i) for i in range(8)],start_method='spawn')
    try:
        model=MaskablePPO.load(out/'critic_warm.zip',env=env,device='cpu',learning_rate=.00001,
            n_steps=256,batch_size=256,n_epochs=4,clip_range=.1,ent_coef=.001,target_kl=.01)
        history=[];best_count=-1
        for steps in range(0,args.steps+1,16384):
            if steps:model.learn(total_timesteps=16384,reset_num_timesteps=False)
            model.save(out/'current_model.zip')
            results=rollouts(out/'current_model.zip',seeds)
            for r in results:r['heuristic_complete']=int(teacher[r['seed']])
            count=sum(r['act1_complete'] for r in results)
            row=dict(steps=steps,completions=count,heuristic_completions=sum(teacher[s] for s in seeds),
                elapsed_seconds=time.perf_counter()-started)
            history.append(row);write_csv(out/'learning_curve.csv',history)
            write_csv(out/f'rollouts_{steps}.csv',results)
            if count>best_count:
                best_count=count;model.save(out/'best_model.zip');write_csv(out/'best_rollouts.csv',results)
            (out/'summary.json').write_text(json.dumps(dict(history=history,best_completions=best_count,
                heuristic_completions=row['heuristic_completions'],rollout_count=100,
                scope='Repeated development validation; no claim of held-out superiority'),indent=2))
            print(json.dumps(row),flush=True)
        model.save(out/'final_model.zip')
    finally:env.close()


if __name__=='__main__':main()
