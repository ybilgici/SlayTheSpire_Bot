import numpy as np
import torch
from sb3_contrib import MaskablePPO

from stsbot.env import StsAct1Env
from stsbot.experiments.bc_finetune import critic_epoch


def test_critic_warmup_preserves_actor_and_ignores_invalid_targets(tmp_path):
    torch.set_num_threads(1)
    env=StsAct1Env(phase=2,rng_seed=0)
    try:
        model=MaskablePPO('MlpPolicy',env,seed=0,policy_kwargs=dict(net_arch=dict(pi=[8],vf=[8])))
        obs,_=env.reset()
        np.savez(tmp_path/'episode.npz',obs=np.stack([obs,obs]),returns=np.array([2.,np.nan],np.float32),
                 return_target_valid=np.array([True,False]))
        records=[dict(file='episode.npz')]
        actor={n:p.clone() for n,p in model.policy.named_parameters() if 'policy_net' in n or 'action_net' in n}
        params=list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters())
        old=[p.clone() for p in params]
        optimizer=torch.optim.Adam(params,lr=.001)
        loss=critic_epoch(model.policy,records,tmp_path,optimizer)
        assert np.isfinite(loss)
        assert any(not torch.equal(a,b) for a,b in zip(old,params))
        assert all(torch.equal(actor[n],p) for n,p in model.policy.named_parameters() if n in actor)
    finally:env.close()
