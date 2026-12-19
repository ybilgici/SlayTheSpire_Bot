import hashlib
import json

import numpy as np
import torch

from evaluate import ROOT
from stsbot.policy_io import load_policy


def test_delivered_model_matches_frozen_test_and_public_policy():
    torch.set_num_threads(1)
    path=ROOT/'models/bc_ppo_final.zip'
    frozen=json.loads((ROOT/'report/results/final_bc_test_200_20261207/frozen_inputs.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['models']['bc_ppo']['sha256']
    policy=load_policy(path)
    obs=np.zeros(4686,np.float32)
    mask=np.zeros(76,dtype=bool);mask[[0,65]]=True
    action=policy.act(obs,mask)
    assert mask[action]
    assert policy.act(obs,mask)==action
