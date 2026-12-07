import numpy as np

from stsbot.experiments.collect_bc import collect_episode,discounted_returns,seed_manifest


def test_seed_split_disjoint_and_repeatable():
    manifest=seed_manifest(20,1,{1,2})
    assert manifest==seed_manifest(20,1,{1,2})
    a=set(manifest['train']);b=set(manifest['validation'])
    assert len(a)==16 and len(b)==4 and not a&b and not (a|b)&{1,2}


def test_returns_include_rewards_across_combats():
    assert np.allclose(discounted_returns([0,2,0,4],.5),[1.5,3,2,4])


def test_real_demonstration_alignment_and_no_private_inputs():
    arrays,record=collect_episode(12345)
    n=record['steps']
    assert arrays['obs'].shape==(n,4686)
    assert arrays['obs'].dtype==np.float32
    assert arrays['masks'].shape==(n,76)
    assert arrays['masks'][np.arange(n),arrays['actions']].all()
    assert all(len(a)==n for a in arrays.values())
    assert 'priv' not in arrays
    assert arrays['terminated'][-1] or arrays['truncated'][-1]
    assert np.isclose(arrays['rewards'].sum(),record['reward'])
