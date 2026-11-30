import json

import numpy as np
import pytest

from stsbot.experiments.hp_loss import CATEGORIES, collect_mock, fit_model, run


def fixture_rows():
    return [dict(episode_seed=seed, category=c, cards_taken=seed % 5,
                 hp_start=80, hp_end=80-(20-2*(seed % 5)))
            for seed in range(30) for c in CATEGORIES]


def test_exact_linear_recovery_and_episode_split(tmp_path):
    report = run(fixture_rows(), tmp_path / 'result')
    assert not set(report['training_seeds']) & set(report['validation_seeds'])
    model = json.loads((tmp_path / 'result/hp_loss_model.json').read_text())
    assert set(model) == set(CATEGORIES)
    for category in CATEGORIES:
        assert model[category] == pytest.approx(dict(intercept=20, per_card=-2))
        assert report['validation'][category]['mae'] < 1e-10
        assert report['validation'][category]['baseline_mae'] > 0
    with pytest.raises(FileExistsError):
        run(fixture_rows(), tmp_path / 'result')


def test_mock_collects_real_combat_loss_and_marks_unidentified(tmp_path):
    rows = collect_mock(range(300000, 300020))
    assert len(rows) == 20
    assert all(r['cards_taken'] == 0 for r in rows)
    report = run(rows, tmp_path / 'mock', mock=True)
    assert report['scope'] == 'mock-plumbing-only'
    assert not report['diagnostics']['normal_easy']['slope_identifiable']
    with pytest.raises(ValueError, match='not identifiable'):
        fit_model(rows)


@pytest.mark.parametrize('key,value', [('cards_taken',-1), ('cards_taken',.5),
    ('hp_end',81), ('hp_start',np.nan), ('category','normal')])
def test_invalid_measurements_rejected(key, value):
    rows = fixture_rows()
    rows[0][key] = value
    with pytest.raises(ValueError):
        fit_model(rows)


def test_missing_categories_rejected():
    with pytest.raises(ValueError, match='Missing category'):
        fit_model([r for r in fixture_rows() if r['category'] == 'normal_easy'])
