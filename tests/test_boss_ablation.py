from stsbot.experiments.boss_ablation import MixtureEnv,source_is_validation


def test_source_split_and_forced_boss_pool():
    train=MixtureEnv(1,(0,0,1))
    valid=MixtureEnv(1,(0,0,1),validation=True)
    try:
        def sources(env):
            return {env._starts['runs'][env._starts['starts'][i][0]]['seed'] for pool in env.pools.values() for i in pool}
        a=sources(train);b=sources(valid)
        assert a and b and not a&b
        assert all(not source_is_validation(s) for s in a)
        assert all(source_is_validation(s) for s in b)
        for env in (train,valid):
            for _ in range(3):
                obs,_=env.reset()
                assert env._etype=='boss'
                assert obs.shape==(4686,)
                assert env.action_masks().any()
    finally:
        train.close();valid.close()
