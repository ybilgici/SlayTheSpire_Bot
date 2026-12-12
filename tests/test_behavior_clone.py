import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from stsbot.env import StsAct1Env
from stsbot.experiments.behavior_clone import actor_parameters,masked_loss


def test_bc_changes_actor_preserves_critic_and_masks():
    torch.set_num_threads(1)
    env=StsAct1Env(phase=2,rng_seed=1)
    try:
        model=MaskablePPO('MlpPolicy',env,seed=0,policy_kwargs=dict(net_arch=dict(pi=[8],vf=[8])))
        obs,_=env.reset();mask=env.action_masks();action=int(np.flatnonzero(mask)[0])
        before={n:p.clone() for n,p in model.policy.named_parameters()}
        opt=torch.optim.Adam(actor_parameters(model.policy),lr=.001)
        loss,_=masked_loss(model.policy,obs[None],mask[None],np.array([action]))
        opt.zero_grad();loss.backward();opt.step()
        assert any(not torch.equal(before[n],p) for n,p in model.policy.named_parameters() if 'policy_net' in n or 'action_net' in n)
        assert all(torch.equal(before[n],p) for n,p in model.policy.named_parameters() if 'value' in n)
        with pytest.raises(ValueError,match='masked out'):
            masked_loss(model.policy,obs[None],np.zeros((1,76),bool),np.array([action]))
    finally:env.close()
