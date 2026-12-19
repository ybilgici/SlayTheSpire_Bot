"""Combat HP-loss regression (contract decision 11C).

Input CSV: episode_seed,category,cards_taken,hp_start,hp_end.
Categories must be assigned by the simulator adapter; ``normal`` alone cannot
distinguish normal_easy from normal_hard. Each combat is one observation,
including defeats. Healing between combats is excluded from the target.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import run_episodes, write_csv
from stsbot.policy_io import load_policy

CATEGORIES = ('normal_easy', 'normal_hard', 'elite', 'boss')


def validate_rows(rows):
    if not rows:
        raise ValueError('No combat measurements')
    clean = []
    for row in rows:
        category = row['category']
        seed = int(row['episode_seed'])
        cards = float(row['cards_taken'])
        start, end = float(row['hp_start']), float(row['hp_end'])
        if category not in CATEGORIES:
            raise ValueError(f'Unknown category: {category}')
        if not np.isfinite([cards, start, end]).all() or cards < 0 or cards != int(cards):
            raise ValueError('cards_taken must be a nonnegative integer; HP must be finite')
        if not 0 <= end <= start or start <= 0:
            raise ValueError('Expected positive starting HP and 0 <= hp_end <= hp_start')
        clean.append(dict(episode_seed=seed, category=category, cards_taken=cards,
                          hp_start=start, hp_end=end))
    return clean


def fit_model(rows, *, require_complete=True):
    rows = validate_rows(rows)
    model, diagnostics = {}, {}
    for category in CATEGORIES:
        group = [r for r in rows if r['category'] == category]
        if not group:
            if require_complete:
                raise ValueError(f'Missing category: {category}')
            continue
        x = np.array([r['cards_taken'] for r in group])
        y = np.array([r['hp_start'] - r['hp_end'] for r in group])
        identifiable = len(np.unique(x)) >= 2
        if not identifiable and require_complete:
            raise ValueError(f'Card effect is not identifiable: {category}')
        if identifiable:
            a, b = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        else:
            a, b = y.mean(), 0.0
        model[category] = dict(intercept=float(a), per_card=float(b))
        diagnostics[category] = dict(combats=len(group), episodes=len({r['episode_seed'] for r in group}),
            cards_min=float(x.min()), cards_max=float(x.max()), slope_identifiable=identifiable,
            train_mae=float(np.abs(y - (a + b*x)).mean()), mean_loss_baseline=float(y.mean()))
    return model, diagnostics


def score_model(model, diagnostics, rows):
    rows = validate_rows(rows)
    scores = {}
    for category, params in model.items():
        group = [r for r in rows if r['category'] == category]
        if not group:
            raise ValueError(f'No validation data for {category}')
        x = np.array([r['cards_taken'] for r in group])
        y = np.array([r['hp_start'] - r['hp_end'] for r in group])
        pred = params['intercept'] + params['per_card'] * x
        baseline = diagnostics[category]['mean_loss_baseline']
        scores[category] = dict(combats=len(group), mae=float(np.abs(y-pred).mean()),
            rmse=float(np.sqrt(np.mean((y-pred)**2))),
            baseline_mae=float(np.abs(y-baseline).mean()),
            extrapolation_count=int(np.sum((x < diagnostics[category]['cards_min']) |
                                          (x > diagnostics[category]['cards_max']))))
    return scores


def collect_mock(seeds, model=None, action_seed=0):
    """Plumbing check only: no card acquisition or real encounter categories."""
    combats = []
    run_episodes('model' if model else 'random', 1, action_seed, seeds,
                 model=model, combat_records=combats)
    return [dict(episode_seed=r['episode_seed'], category='normal_easy', cards_taken=0,
                 hp_start=r['hp_start'], hp_end=r['hp_end']) for r in combats]


def run(rows, output, *, mock=False, validation_fraction=.2, split_seed=0):
    rows = validate_rows(rows)
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must be between zero and one')
    seeds = np.array(sorted({r['episode_seed'] for r in rows}))
    if len(seeds) < 2:
        raise ValueError('At least two episode seeds are required')
    np.random.default_rng(split_seed).shuffle(seeds)
    n = min(len(seeds)-1, max(1, int(round(len(seeds)*validation_fraction))))
    held = set(seeds[:n].tolist())
    train = [r for r in rows if r['episode_seed'] not in held]
    validation = [r for r in rows if r['episode_seed'] in held]
    model, diagnostics = fit_model(train, require_complete=not mock)
    scores = score_model(model, diagnostics, validation)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'combats.csv', rows)
    write_csv(output / 'train.csv', train)
    write_csv(output / 'validation.csv', validation)
    (output / 'hp_loss_model.json').write_text(json.dumps(model, indent=2))
    report = dict(scope='mock-plumbing-only' if mock else 'combat-measurement',
        target='hp_start - hp_end, including defeats; excludes between-combat healing',
        split_seed=split_seed, training_seeds=sorted(set(seeds.tolist())-held), validation_seeds=sorted(held),
        diagnostics=diagnostics, validation=scores,
        limitations=['Observational regression is not a causal card-value estimate.',
            'Coefficients are specific to the measured policy and encounter/deck distribution.',
            'Predictions are unbounded linear values; consumers must handle physical HP bounds.'] +
            (['MOCK has no acquired cards or real categories. normal_easy is an explicit plumbing label.',
              'Only an intercept is measurable; per_card=0 is a placeholder, not an estimated effect.',
              'Incomplete mock model must not be deployed as data/hp_loss_model.json.'] if mock else []))
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--mock', action='store_true')
    source.add_argument('--input', type=Path, help='Simulator-adapter combat CSV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', type=Path, help='Frozen policy for mock collection')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed-start', type=int, default=300000)
    parser.add_argument('--split-seed', type=int, default=0)
    args = parser.parse_args()
    if args.policy and not args.mock:
        parser.error('--policy applies only to mock collection; label real CSV with its policy provenance')
    if args.mock and args.episodes < 2:
        parser.error('--episodes must be at least two')
    if args.mock:
        import torch
        torch.set_num_threads(1)
        rows = collect_mock(range(args.seed_start, args.seed_start+args.episodes),
                            load_policy(args.policy) if args.policy else None)
    else:
        with args.input.open() as stream:
            rows = list(csv.DictReader(stream))
    report = run(rows, args.output, mock=args.mock, split_seed=args.split_seed)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
