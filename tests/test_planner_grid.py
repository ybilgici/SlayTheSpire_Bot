import copy

import pytest
import yaml

from stsbot.experiments.planner_grid import GRID, MockNullPlanner, run, search, validate_hp_model


def test_selects_completion_winner_same_seeds_and_preserves_grid(tmp_path):
    class Controlled:
        def __init__(self):
            self.calls = []

        def evaluate(self, params, seed):
            self.calls.append((copy.deepcopy(params), seed))
            won = params == dict(boss_hp_frac=.5, relic_value=6)
            params['relic_value'] = 999
            return dict(act1_complete=won)
    adapter = Controlled()
    grid = copy.deepcopy(GRID)
    report = run(adapter, [1,2,3], tmp_path/'result')
    assert report['selected'] == dict(boss_hp_frac=.5, relic_value=6)
    assert len(adapter.calls) == 27
    for i in range(9):
        assert [s for _,s in adapter.calls[i*3:i*3+3]] == [1,2,3]
    assert GRID == grid
    assert yaml.safe_load((tmp_path/'result/planner.yaml').read_text()) == report['selected']
    with pytest.raises(FileExistsError):
        run(adapter, [1,2,3], tmp_path/'result')


def test_mock_null_has_declared_tie_break(tmp_path):
    report = run(MockNullPlanner(), [10,11], tmp_path/'mock', mock=True)
    assert report['scope'] == 'mock-null-control'
    assert report['selected'] == GRID[0]
    assert len({r['act1_complete_rate'] for r in report['grid']}) == 1
    assert not (tmp_path/'mock/planner.yaml').exists()
    assert (tmp_path/'mock/mock_planner.yaml').exists()


@pytest.mark.parametrize('seeds', [[],[1],[1,1],[100000,100001],[-1,0],[1.1,2]])
def test_bad_seeds(seeds):
    with pytest.raises(ValueError):
        search(MockNullPlanner(), seeds)


def test_invalid_outcome():
    class Invalid:
        def evaluate(self, params, seed):
            return dict(act1_complete=.5)
    with pytest.raises(ValueError, match='0/1'):
        search(Invalid(), [1,2])


def test_incomplete_hp_model_rejected():
    with pytest.raises(ValueError, match='four'):
        validate_hp_model({'normal_easy':dict(intercept=80,per_card=0)})
