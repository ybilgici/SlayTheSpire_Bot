"""A1 paired card reward measurements with common random numbers.

Simulator factory returns an object with evaluate(context, added_card, seed).
Each call must create fresh simulator AND heuristic policy state, restore the
same deck/HP/relics/encounter, add exactly one unupgraded card (or None), seed
all simulator and policy randomness, and return the project's combat reward.
Same seeds enable CRN; the adapter must maintain exogenous random-stream
coupling when action sequences differ. Merely seeding a sequential RNG cannot
guarantee that coupling. No future encounter from a real run is used here.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from evaluate import run_episodes, write_csv
from stsbot import vocab


def sample_contexts(decks, encounters, count, seed):
    """Sample independently from heuristic snapshots and the Act 1 pool."""
    if not decks or not encounters or count < 2:
        raise ValueError('Need deck snapshots, encounter pool, and at least two pairs')
    rng = np.random.default_rng(seed)
    contexts = []
    for pair in range(count):
        deck = copy.deepcopy(decks[int(rng.integers(len(decks)))])
        if not isinstance(deck, dict) or not deck.get('deck'):
            raise ValueError('Each snapshot must contain a nonempty deck list')
        if not isinstance(deck['deck'], list) or any(c not in vocab.CARDS for c in deck['deck']):
            raise ValueError('Deck must contain canonical card names')
        contexts.append(dict(pair_id=pair, snapshot=deck,
            encounter=copy.deepcopy(encounters[int(rng.integers(len(encounters)))]),
            seed=int(rng.integers(0, 2**31-1))))
    return contexts


def measure(evaluator, contexts, cards):
    cards = list(cards)
    if not cards or len(set(cards)) != len(cards) or any(c not in vocab.CARDS or c == 'OTHER' for c in cards):
        raise ValueError('Candidates must be unique canonical card names excluding OTHER')
    if len(contexts) < 2 or len({r['pair_id'] for r in contexts}) != len(contexts):
        raise ValueError('At least two unique paired contexts required')
    rows = []
    for context in contexts:
        # Deep copies prevent treatment or adapter state from contaminating baseline.
        baseline = float(evaluator.evaluate(copy.deepcopy(context), None, context['seed']))
        if not np.isfinite(baseline):
            raise ValueError('Nonfinite baseline reward')
        for card in cards:
            reward = float(evaluator.evaluate(copy.deepcopy(context), card, context['seed']))
            if not np.isfinite(reward):
                raise ValueError('Nonfinite treatment reward')
            rows.append(dict(pair_id=context['pair_id'], seed=context['seed'], card=card,
                             baseline_reward=baseline, card_reward=reward, delta=reward-baseline))
    model, statistics = {}, {}
    for card in cards:
        group = [r for r in rows if r['card'] == card]
        differences = np.array([r['delta'] for r in group])
        value = float(differences.mean())
        model[card] = value
        statistics[card] = dict(pairs=len(group), mean_delta=value,
            paired_std=float(differences.std(ddof=1)),
            paired_standard_error=float(differences.std(ddof=1)/np.sqrt(len(group))),
            mean_baseline_reward=float(np.mean([r['baseline_reward'] for r in group])),
            mean_card_reward=float(np.mean([r['card_reward'] for r in group])))
    return model, statistics, rows


class MockNullEvaluator:
    """Explicit null control: MockStsEnv has no deck/card intervention."""
    def evaluate(self, context, added_card, seed):
        del context, added_card  # Mock has no deck/card intervention.
        return run_episodes('random', 1, seed, [seed])[0]['reward']


def run(evaluator, contexts, cards, output, *, scope, provenance):
    if scope not in ('mock-null-control', 'simulator-heuristic'):
        raise ValueError('Unsupported measurement scope')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    model, statistics, rows = measure(evaluator, contexts, cards)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'card_values.json').write_text(json.dumps(model, indent=2))
    (output / 'contexts.json').write_text(json.dumps(contexts, indent=2))
    write_csv(output / 'paired_rewards.csv', rows)
    report = dict(scope=scope, metric='mean paired combat reward difference: add card minus skip',
        provenance=provenance, statistics=statistics,
        limitations=['Heuristic-specific estimates may undervalue power cards.',
            'Standard errors assume independent sampled contexts; reused source snapshots limit generalization.',
            'Adapter must reset policy state and preserve exogenous RNG coupling across treatments.'] +
            (['Mock ignores deck/card interventions: all values are null-control zeros, not real card estimates.',
              'Do not deploy this mock table to data/card_values.json.'] if scope == 'mock-null-control' else []))
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mock', action='store_true')
    mode.add_argument('--factory', help='module:factory providing the simulator + heuristic adapter')
    parser.add_argument('--decks', type=Path, help='JSON list of heuristic-run snapshots')
    parser.add_argument('--encounters', type=Path, help='JSON list from the Act 1 encounter pool')
    parser.add_argument('--cards', nargs='+', required=True)
    parser.add_argument('--pairs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=400000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = dict(sampling_seed=args.seed, pairs=args.pairs, adapter=args.factory or 'MockNullEvaluator')
    if args.mock:
        if args.decks or args.encounters:
            parser.error('Mock null control does not consume real decks or encounters')
        decks, encounters = [dict(deck=['STRIKE_RED','DEFEND_RED'])], ['MOCK']
        evaluator = MockNullEvaluator()
    else:
        if not args.decks or not args.encounters:
            parser.error('--factory requires --decks and --encounters')
        decks, encounters = json.loads(args.decks.read_text()), json.loads(args.encounters.read_text())
        for key, path in [('decks', args.decks), ('encounters', args.encounters)]:
            provenance[key] = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        module, name = args.factory.split(':', 1)
        evaluator = getattr(importlib.import_module(module), name)()
    contexts = sample_contexts(decks, encounters, args.pairs, args.seed)
    report = run(evaluator, contexts, args.cards, args.output,
                 scope='mock-null-control' if args.mock else 'simulator-heuristic', provenance=provenance)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
