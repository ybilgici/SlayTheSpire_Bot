"""A6: nine planner candidates, paired training seeds, heuristic Act 1 runs.

Real factory: create(hp_loss_model=dict) -> adapter.
Adapter: evaluate(params, seed) -> {act1_complete: bool or 0/1}.
Each call must create fresh simulator and heuristic state, use the given
planner parameters and seed all randomness. Combat policy and all other rules
must remain fixed. HP measurements precede this search; its result is frozen
before RL training. Test/validation seeds must never select planner settings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

from evaluate import run_episodes, write_csv
from stsbot.experiments.hp_loss import CATEGORIES

GRID = tuple(dict(boss_hp_frac=theta, relic_value=value)
             for theta, value in itertools.product((.4, .5, .6), (4, 6, 8)))


def validate_hp_model(model):
    if set(model) != set(CATEGORIES):
        raise ValueError('HP model must contain all four encounter categories')
    for params in model.values():
        if set(params) != {'intercept', 'per_card'} or not np.isfinite(list(params.values())).all():
            raise ValueError('HP model requires finite intercept and per_card coefficients')
    return model


def search(evaluator, seeds):
    seeds = list(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Need at least two unique training seeds')
    if any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 100000 for s in seeds):
        raise ValueError('Use training seeds in [0, 100000), never validation/test seeds')
    episodes, ranking = [], []
    for candidate, params in enumerate(GRID):
        outcomes = []
        for seed in seeds:
            result = evaluator.evaluate(copy.deepcopy(params), seed)
            complete = result['act1_complete']
            if not isinstance(complete, (bool, int, np.bool_, np.integer)) or complete not in (0, 1):
                raise ValueError('act1_complete must be boolean or integer 0/1')
            outcomes.append(int(complete))
            episodes.append(dict(candidate=candidate, **params, episode_seed=seed, act1_complete=int(complete)))
        ranking.append(dict(candidate=candidate, **params, episodes=len(seeds), completions=sum(outcomes),
                            act1_complete_rate=float(np.mean(outcomes))))
    # Declared tie-break, no extra tuning metric: first in fixed grid order.
    best = max(ranking, key=lambda r: r['act1_complete_rate'])
    selected = {k: best[k] for k in ('boss_hp_frac', 'relic_value')}
    return selected, ranking, episodes


class MockNullPlanner:
    """Explicit null control: frozen mock has neither map nor planner params."""
    def evaluate(self, params, seed):
        row = run_episodes('random', 2, seed, [seed])[0]
        return dict(act1_complete=row['act1_complete'])


def run(evaluator, seeds, output, *, mock=False, provenance=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    selected, ranking, episodes = search(evaluator, seeds)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'episodes.csv', episodes)
    write_csv(output / 'grid_results.csv', ranking)
    filename = 'mock_planner.yaml' if mock else 'planner.yaml'
    (output / filename).write_text(yaml.safe_dump(selected, sort_keys=False))
    report = dict(scope='mock-null-control' if mock else 'simulator-heuristic',
        objective='Maximize Act 1 completion rate on common training seeds',
        tie_break='First candidate in fixed theta-then-relic grid order', selected=selected,
        grid=ranking, episode_seeds=sorted({r['episode_seed'] for r in episodes}),
        provenance=provenance or {},
        freeze_rule='Freeze planner and HP model before RL training; do not tune on held-out tests.',
        limitations=['Search scores are tuning scores, not held-out generalization estimates.',
            'All candidates must use the same heuristic policy and non-planner rules.'] +
            (['Mock has no map or planner intervention: selection is a tie-break plumbing result.',
              'Do not deploy mock_planner.yaml to configs/planner.yaml.'] if mock else []))
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mock', action='store_true')
    mode.add_argument('--factory', help='module:factory for simulator + heuristic + planner adapter')
    parser.add_argument('--hp-model', type=Path, help='Calibrated real four-category HP model')
    parser.add_argument('--episodes', type=int, default=200, help='Common runs per candidate')
    parser.add_argument('--seed-start', type=int, default=50000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = dict(adapter=args.factory or 'MockNullPlanner')
    if args.mock:
        if args.hp_model:
            parser.error('Mock null control does not consume a calibrated HP model')
        evaluator = MockNullPlanner()
    else:
        if not args.hp_model:
            parser.error('--factory requires --hp-model; measure HP losses first')
        if args.episodes < 200:
            parser.error('Real A6 search requires at least 200 runs per candidate')
        hp_model = validate_hp_model(json.loads(args.hp_model.read_text()))
        module, name = args.factory.split(':', 1)
        evaluator = getattr(importlib.import_module(module), name)(hp_loss_model=copy.deepcopy(hp_model))
        provenance['hp_model'] = dict(path=str(args.hp_model.resolve()),
            sha256=hashlib.sha256(args.hp_model.read_bytes()).hexdigest(), coefficients=hp_model)
    report = run(evaluator, range(args.seed_start, args.seed_start+args.episodes), args.output,
                 mock=args.mock, provenance=provenance)
    print(json.dumps(dict(scope=report['scope'], candidates=len(GRID), runs_per_candidate=args.episodes,
                         selected=report['selected'], output=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
