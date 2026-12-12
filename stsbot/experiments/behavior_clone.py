"""Actor-only BC with episode-disjoint validation and fixed rollout seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from evaluate import ROOT,write_csv
from stsbot.env import StsAct1Env
from stsbot.policy_io import load_policy


def actor_parameters(policy):
    return list(policy.mlp_extractor.policy_net.parameters())+list(policy.action_net.parameters())


def masked_loss(policy,obs,masks,actions):
    x=torch.as_tensor(obs,dtype=torch.float32)
    y=torch.as_tensor(actions,dtype=torch.long)
    legal=torch.as_tensor(masks,dtype=torch.bool)
    if not legal[torch.arange(len(y)),y].all():
        raise ValueError('Teacher label is masked out')
    dist=policy.get_distribution(x,action_masks=masks)
    return -dist.log_prob(y).mean(),(dist.distribution.probs.argmax(dim=1)==y).sum().item()


def batches(records,data,rng,batch_size=512,shuffle=False):
    order=np.arange(len(records))
    if shuffle:rng.shuffle(order)
    for offset in range(0,len(order),16):
        blocks=[]
        for index in order[offset:offset+16]:
            with np.load(data/records[index]['file'],allow_pickle=False) as d:
                blocks.append((d['obs'],d['masks'],d['actions']))
        obs=np.concatenate([b[0] for b in blocks]);masks=np.concatenate([b[1] for b in blocks]);actions=np.concatenate([b[2] for b in blocks])
        indices=np.arange(len(actions))
        if shuffle:rng.shuffle(indices)
        for i in range(0,len(indices),batch_size):
            take=indices[i:i+batch_size]
            yield obs[take],masks[take],actions[take]


def evaluate_labels(policy,records,data):
    loss=correct=n=0
    with torch.no_grad():
        for obs,masks,actions in batches(records,data,np.random.default_rng(0)):
            l,c=masked_loss(policy,obs,masks,actions)
            loss+=l.item()*len(actions);correct+=c;n+=len(actions)
    return dict(cross_entropy=loss/n,accuracy=correct/n,transitions=n)


def rollouts(checkpoint,seeds):
    model=load_policy(checkpoint);rows=[]
    for seed in seeds:
        env=StsAct1Env(phase=2,fixed_seeds=[seed],strict=True)
        try:
            obs,_=env.reset();total=0.;info={};term=trunc=False
            for steps in range(1,10001):
                mask=env.action_masks();action=model.act(obs,mask)
                obs,r,term,trunc,info=env.step(action);total+=r
                if term or trunc:break
            if not term:trunc=True
            rows.append(dict(seed=seed,act1_complete=int(info.get('act1_complete',False) and not trunc),
                reward=total,steps=steps,truncated=int(trunc),floor=info.get('floor_reached',info.get('floor'))))
        finally:env.close()
    return rows


def train(data,output,epochs=5):
    torch.set_num_threads(1)
    np.random.seed(0);torch.manual_seed(0)
    data=Path(data);output=Path(output)
    records=[json.loads(x) for x in (data/'episodes.jsonl').open()]
    groups={s:[r for r in records if r['split']==s] for s in ('train','validation')}
    assert not {r['seed'] for r in groups['train']}&{r['seed'] for r in groups['validation']}
    if not all(groups.values()):raise ValueError('Both dataset splits required')
    for r in records:
        if hashlib.sha256((data/r['file']).read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('Dataset hash mismatch')
    output.mkdir(parents=True,exist_ok=False)
    seeds=[r['seed'] for r in groups['validation'][:100]]
    (output/'metadata.json').write_text(json.dumps(dict(algorithm='BC-only PPO actor',
        epochs=epochs,learning_rate=.0003,batch_size=512,seed=0,architecture=[128,128],
        checkpoint_selection='Minimum validation label cross entropy; rollout results never select checkpoint',
        rollout_seeds=seeds,rollout_scope='100 BC-validation game seeds; not final held-out tests',
        critic_training=False,ppo_finetuning=False,dataset=str(data.resolve()),
        dataset_manifest_sha256=hashlib.sha256((data/'metadata.json').read_bytes()).hexdigest(),
        teacher_reference='Stored heuristic episode results on the identical seeds'),indent=2))
    env=StsAct1Env(phase=2,rng_seed=0)
    try:
        model=MaskablePPO('MlpPolicy',env,seed=0,device='cpu',
            policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128])))
        critic={n:p.detach().clone() for n,p in model.policy.named_parameters() if 'value' in n}
        params=actor_parameters(model.policy);optimizer=torch.optim.Adam(params,lr=.0003)
        history=[];best=float('inf');rng=np.random.default_rng(0);started=time.perf_counter()
        model.save(output/'initial_model.zip')
        for epoch in range(epochs+1):
            train_loss=train_n=0
            if epoch:
                for obs,masks,actions in batches(groups['train'],data,rng,shuffle=True):
                    loss,_=masked_loss(model.policy,obs,masks,actions)
                    optimizer.zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
                    optimizer.step();train_loss+=loss.item()*len(actions);train_n+=len(actions)
            metrics=evaluate_labels(model.policy,groups['validation'],data)
            history.append(dict(epoch=epoch,train_cross_entropy=train_loss/train_n if train_n else None,
                                **metrics,elapsed_seconds=time.perf_counter()-started))
            write_csv(output/'learning_curve.csv',history)
            if metrics['cross_entropy']<best:
                best=metrics['cross_entropy'];model.save(output/'best_model.zip')
            print(json.dumps(history[-1]),flush=True)
        assert all(torch.equal(critic[n],p) for n,p in model.policy.named_parameters() if n in critic)
        model.save(output/'final_model.zip')
        chosen=MaskablePPO.load(output/'best_model.zip',device='cpu')
        best_metrics=evaluate_labels(chosen.policy,groups['validation'],data)
        assert np.isclose(best_metrics['cross_entropy'],best)
        before=rollouts(output/'initial_model.zip',seeds)
        after=rollouts(output/'best_model.zip',seeds)
        teacher={r['seed']:r for r in groups['validation']}
        for row in after:row['heuristic_complete']=int(teacher[row['seed']]['act1_complete'])
        write_csv(output/'initial_rollouts.csv',before);write_csv(output/'bc_rollouts.csv',after)
        summary=dict(validation_initial=history[0],validation_best=best_metrics,
            rollout_count=len(seeds),initial_completions=sum(r['act1_complete'] for r in before),
            bc_completions=sum(r['act1_complete'] for r in after),
            heuristic_completions=sum(r['heuristic_complete'] for r in after),
            critic_unchanged=True,checkpoint_reload_verified=True,
            elapsed_seconds=time.perf_counter()-started,scope='BC validation only; no final test seeds')
        (output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
        return summary
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=5)
    args=p.parse_args();train(args.data,args.output,args.epochs)


if __name__=='__main__':main()
