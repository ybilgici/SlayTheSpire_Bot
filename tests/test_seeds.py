from stsbot.seeds import TrainingSeedSampler, test_seeds, validation_seeds


def test_fixed_seed_sets():
    v, t = validation_seeds(), test_seeds()
    assert len(v) == 50 and len(t) == 200
    assert not set(v) & set(t)


def test_training_never_uses_val_or_test():
    s = TrainingSeedSampler(0)
    fixed = set(validation_seeds()) | set(test_seeds())
    for _ in range(10000):
        assert s.next() not in fixed
