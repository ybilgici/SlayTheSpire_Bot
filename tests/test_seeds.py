from stsbot import seeds


def test_fixed_seed_sets():
    v, t = seeds.validation_seeds(), seeds.test_seeds()
    assert len(v) == 50 and len(t) == 200
    assert not set(v) & set(t)


def test_training_never_uses_val_or_test():
    s = seeds.TrainingSeedSampler(0)
    fixed = set(seeds.validation_seeds()) | set(seeds.test_seeds())
    for _ in range(10000):
        assert s.next() not in fixed
