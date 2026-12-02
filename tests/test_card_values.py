import copy
import json

import numpy as np
import pytest

from stsbot.experiments.card_values import MockNullEvaluator, measure, run, sample_contexts


def contexts():
    return sample_contexts([dict(deck=['STRIKE_RED'])], ['JAW_WORM','CULTIST'], 10, 42)


class ControlledEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate(self, context, added_card, seed):
        self.calls.append((copy.deepcopy(context), added_card, seed))
        context['snapshot']['deck'].append('BASH')  # adapter mutation must not escape
        noise = np.random.default_rng(seed).normal()
        return noise + {None:0, 'BASH':.3, 'ANGER':-.2}[added_card]


def test_crn_exact_effects_same_contexts_and_no_mutation(tmp_path):
    evaluator = ControlledEvaluator()
    sampled = contexts()
    original = copy.deepcopy(sampled)
    report = run(evaluator, sampled, ['BASH','ANGER'], tmp_path/'result',
                 scope='simulator-heuristic', provenance={'adapter':'controlled-test'})
    assert sampled == original
    model = json.loads((tmp_path/'result/card_values.json').read_text())
    assert model == pytest.approx({'BASH':.3, 'ANGER':-.2})
    assert report['statistics']['BASH']['paired_standard_error'] < 1e-15
    for i in range(0, len(evaluator.calls), 3):
        group = evaluator.calls[i:i+3]
        assert group[0][0] == group[1][0] == group[2][0]
        assert len({call[2] for call in group}) == 1
    with pytest.raises(FileExistsError):
        run(evaluator, sampled, ['BASH'], tmp_path/'result', scope='simulator-heuristic', provenance={})


def test_sampling_reproducible():
    assert contexts() == contexts()
    assert contexts() != sample_contexts([dict(deck=['STRIKE_RED'])], ['JAW_WORM','CULTIST'],10,43)


def test_mock_null_control():
    model, stats, rows = measure(MockNullEvaluator(), contexts()[:2], ['BASH','ANGER'])
    assert model == {'BASH':0.,'ANGER':0.}
    assert all(item['paired_std'] == 0 for item in stats.values())
    assert len(rows) == 4


@pytest.mark.parametrize('cards', [[], ['BASH','BASH'], ['NOT_A_CARD'], ['OTHER']])
def test_invalid_cards(cards):
    with pytest.raises(ValueError):
        measure(ControlledEvaluator(), contexts(), cards)


def test_invalid_reward():
    class Invalid:
        def evaluate(self, *_args):
            return np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        measure(Invalid(), contexts(), ['BASH'])
