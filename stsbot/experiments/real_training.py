"""Real simulator pilot training, no demonstrations or reward modifications."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from evaluate import ROOT, write_csv
from stsbot.env import StsAct1Env
from stsbot.seeds import validation_seeds
from stsbot.dqn import DQNAgent, DQNConfig
from stsbot.policies import AsymmetricMaskablePolicy


def make_env(phase, seed, asymmetric=False):
    return StsAct1Env(phase=phase, rng_seed=seed, asymmetric=asymmetric, strict=True)


def assess(model, algo, phase, count=5):
    """Dedicated fixed validation stream; never use training or final test seeds."""
    seeds = validation_seeds()[:count]
    rows = []
    for seed in seeds:
        env = make_env(phase, seed, algo == 'ppo_asym')
        if phase == 2:
            env.close()
            env = StsAct1Env(phase=2,fixed_seeds=[seed],asymmetric=algo=='ppo_asym')
        try:
            obs,_ = env.reset(seed=seed)
            total=0.; fights=wins=steps=0
            term=trunc=False; info={}
            while not (term or trunc):
                mask=env.action_masks()
                if algo == 'dqn':
                    action=model.act(obs,mask)
                else:
                    action=int(model.predict(obs,action_masks=mask,deterministic=True)[0])
                if not mask[action]:
                    raise RuntimeError('Invalid validation action')
                obs,r,term,trunc,info=env.step(action)
                total+=float(r); steps+=1
                if info.get('combat_end'):
                    fights+=1; wins+=int(info['won'])
                if steps>=10000:
                    trunc=True
            rows.append(dict(seed=seed,reward=total,combat_wins=wins,combats=fights,
                act1_complete=int(info.get('act1_complete',False)),truncated=int(trunc)))
        finally:
            env.close()
    return dict(mean_reward=float(np.mean([r['reward'] for r in rows])),
        combat_win_rate=sum(r['combat_wins'] for r in rows)/max(1,sum(r['combats'] for r in rows)),
        act1_complete_rate=float(np.mean([r['act1_complete'] for r in rows])),
        truncations=sum(r['truncated'] for r in rows)), rows


def run_phase(algo,phase,steps,output,seed=0,n_envs=1,model=None,config=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    config=config or yaml.safe_load((ROOT/'configs'/f'{algo}.yaml').read_text())
    torch.set_num_threads(1)
    if steps < 2 or n_envs < 1:
        raise ValueError('Positive environment count and at least two steps required')
    if algo=='dqn' and n_envs!=1:
        raise ValueError('DQN pilot currently uses one environment')
    factories=[partial(make_env,phase,seed+i,algo=='ppo_asym') for i in range(n_envs)]
    env=make_env(phase,seed) if algo=='dqn' else (DummyVecEnv(factories) if n_envs==1 else SubprocVecEnv(factories,start_method='spawn'))
    try:
        if model is None:
            if algo=='dqn':
                keys=set(DQNConfig.__dataclass_fields__)
                core={k:v for k,v in config.items() if k in keys}
                core.update(obs_dim=int(env.observation_space.shape[0]),n_actions=int(env.action_space.n))
                if core.get('phase1_episodes') is None:
                    raise ValueError('Real DQN needs explicit phase1_episodes from pilot horizon estimates')
                core['hidden_sizes']=tuple(core['hidden_sizes'])
                model=DQNAgent(DQNConfig(**core),seed=seed)
            else:
                settings={k:config[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','clip_range','ent_coef','vf_coef','max_grad_norm')}
                model=MaskablePPO(AsymmetricMaskablePolicy if algo=='ppo_asym' else 'MlpPolicy',env,
                    policy_kwargs=dict(net_arch=dict(pi=config['net_arch'],vf=config['net_arch'])),
                    seed=seed,device='cpu',**settings)
        elif algo!='dqn':
            model.set_env(env)
        quantum=1 if algo=='dqn' else model.n_steps*n_envs
        if steps%quantum:
            raise ValueError(f'Step budget must be divisible by rollout size {quantum}')
        source=['train.py','stsbot/experiments/real_training.py','stsbot/env.py','stsbot/dqn.py',
            'stsbot/policies.py','data/phase1_starts.json.gz','data/card_values.json','data/hp_loss_model.json','configs/planner.yaml']
        meta=dict(algorithm=algo,phase=phase,env='StsAct1Env',seed=seed,n_envs=n_envs,
            requested_steps=steps,config=config,scope='pilot plumbing and speed; not convergence evidence',
            validation_seeds=validation_seeds()[:5],
            hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source})
        (output/'meta.json').write_text(json.dumps(meta,indent=2))
        history=[]; best=-float('inf'); training_seconds=0.
        initial=model.env_steps if algo=='dqn' else model.num_timesteps
        obs=None
        if algo=='dqn': obs,_=env.reset()
        for target in (0,steps//2,steps):
            t=time.perf_counter()
            if algo=='dqn':
                while model.env_steps-initial<target:
                    mask=env.action_masks(); action=model.choose_action(obs,mask)
                    nxt,r,term,trunc,info=env.step(action)
                    model.remember(obs,action,r,nxt,term,trunc,mask,env.action_masks(),
                                   combat_won=bool(info['won']) if info.get('combat_end') else None)
                    if model.env_steps%config['train_freq']==0:
                        for _ in range(config['gradient_steps']): model.learn()
                    obs=nxt
                    if term or trunc:
                        model.end_episode();obs,_=env.reset()
            elif target:
                delta=target-(model.num_timesteps-initial)
                if delta%quantum: raise ValueError('Validation interval must align with rollout size')
                model.learn(total_timesteps=delta,reset_num_timesteps=False)
            training_seconds+=time.perf_counter()-t
            metrics,rows=assess(model,algo,phase)
            history.append(dict(steps=initial+target,**metrics))
            write_csv(output/'validation.csv',history)
            ext='.pt' if algo=='dqn' else '.zip'
            if metrics['mean_reward']>best:
                best=metrics['mean_reward'];model.save(output/f'best_model{ext}')
                write_csv(output/'best_episodes.csv',rows)
            print(json.dumps(dict(algo=algo,phase=phase,**history[-1])),flush=True)
        model.save(output/f'final_model{ext}')
        checkpoint=output/f'final_model{ext}'
        loaded=DQNAgent.load(checkpoint) if algo=='dqn' else MaskablePPO.load(checkpoint,device='cpu')
        reload_metrics,reload_rows=assess(loaded,algo,phase)
        assert reload_metrics==metrics, 'Checkpoint validation changed after reload'
        write_csv(output/'reloaded_episodes.csv',reload_rows)
        actual=(model.env_steps if algo=='dqn' else model.num_timesteps)-initial
        assert actual==steps
        result=dict(algorithm=algo,phase=phase,n_envs=n_envs,actual_steps=actual,
            training_seconds=training_seconds,training_steps_per_second=actual/training_seconds,
            initial_validation=history[0],final_validation=history[-1],reload_matches=True)
        (output/'summary.json').write_text(json.dumps(result,indent=2))
        return model,result
    finally:
        env.close()


def train_real_cli(args):
    if args.minutes or args.strict_comparison:
        raise ValueError('Real pilot supports fixed steps only; final fairness protocol is not implemented')
    if args.resume:
        model=DQNAgent.load(args.resume) if args.algo=='dqn' else MaskablePPO.load(args.resume,device='cpu')
    else: model=None
    config=yaml.safe_load((args.config or ROOT/'configs'/f'{args.algo}.yaml').read_text())
    run_phase(args.algo,args.phase,args.steps or config['total_steps'],
        ROOT/'runs'/f'{args.name or args.algo+"_real"}_seed{args.seed}',args.seed,args.n_envs,model,config)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=4096)
    parser.add_argument('--n-envs',type=int,default=1)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for algo in ('ppo','ppo_asym','dqn'):
        config=yaml.safe_load((ROOT/'configs'/f'{algo}.yaml').read_text())
        if algo=='dqn': config['phase1_episodes']=1000
        else:
            config.update(n_steps=256,batch_size=64,n_epochs=2)
        model=None
        for phase in (1,2):
            model,result=run_phase(algo,phase,args.steps,args.output/algo/f'phase{phase}',
                n_envs=1 if algo=='dqn' else args.n_envs,model=model,config=config)
            results.append(result)
    (args.output/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__': main()
