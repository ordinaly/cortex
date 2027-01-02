"""Frozen, paired prequential campaign for bounded exploration v0.1."""
import argparse
from collections import deque
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter

from bounded_exploration import ExplorationPolicy, ExploringLanguage
from compositional_language import Atom, Entity, Fact, LanguageModel, Symbol
from pattern_discovery import Episode, discover, select
from rule_revision import RevisionStep

PROTOCOL = 'bounded-exploration-v0.1'
FROZEN_PROTOCOL_COMMIT = 'c6bd06ae3bc146eef59f9a9ca2aec36679edcd08'
SHAPES = ('chain', 'fork', 'reversed_chain')
CONDITIONS = ('stationary_broad', 'stationary_narrow', 'broadening', 'narrowing',
              'recurrence', 'reversal', 'noisy_broadening', 'no_signal')
METHODS = ('frozen', 'revision_only', 'abstention', 'periodic')
SEEDS = tuple(range(100, 106))
EPISODES = 96


def vocabulary(seed):
    names = random.Random(f'vocabulary:{seed}').sample(range(10**8), 6)
    return tuple(Symbol(f'p{n}', 1, ('entity',) * (2 if i < 4 else 1))
                 for i, n in enumerate(names))


def sample(seed, shape, name, *, marked=True, positive=True, target=True):
    r, s, t, u, hot, cold = vocabulary(seed)
    rng = random.Random(f'{seed}:{shape}:{name}')
    a, b, c, x, y = [Entity(f'e{rng.getrandbits(96):024x}') for _ in range(5)]
    endpoints = {'chain': ((a, b), (b, c)), 'fork': ((a, b), (a, c)),
                 'reversed_chain': ((b, a), (c, b))}[shape]
    nuisance = Symbol(f'n{rng.randrange(3)}', 1, ('entity', 'entity'))
    atoms = [Atom(r, endpoints[0]), Atom(s, endpoints[1]),
             Atom(hot if marked else cold, (a,)), Atom(nuisance, (x, y))]
    rng.shuffle(atoms)
    facts = tuple(Fact(f'{name}:{i}', name, atom) for i, atom in enumerate(atoms))
    outcomes = ((Atom(t, (a, c), 1 if positive else -1),) if target else ()) + (Atom(u, (a, c)),)
    return Episode(name, facts, outcomes)


def material(condition, seed, shape):
    if condition not in CONDITIONS:
        raise ValueError('unknown condition')
    narrow = condition in ('stationary_narrow', 'broadening', 'recurrence', 'noisy_broadening')
    blocks = []
    for prefix in ('initial-proposal', 'initial-validation'):
        blocks.append(tuple(sample(seed, shape, f'{prefix}:{i}', marked=bool(i % 2),
                                   positive=bool(i % 2) if narrow else True,
                                   target=condition != 'no_signal') for i in range(4)))
    discovery = discover(blocks[0])
    initial = select(discovery, blocks[1])
    change = 13 + 8 * (seed % 3)
    noise = random.Random(f'labels:{seed}:{shape}:{condition}')
    episodes = []
    for i in range(EPISODES):
        marked = bool(i % 2)
        positive = marked if narrow else True
        if condition in ('broadening', 'noisy_broadening') and i >= change:
            positive = True
        elif condition == 'narrowing' and i >= change:
            positive = marked
        elif condition == 'recurrence':
            positive = True if change <= i < change + 24 or i >= change + 48 else marked
        elif condition == 'reversal' and i >= change:
            positive = False
        elif condition == 'no_signal':
            positive = noise.random() < 0.5
        if condition == 'noisy_broadening' and noise.random() < 0.1:
            positive = not positive
        episodes.append(sample(seed, shape, f'stream:{i}', marked=marked, positive=positive))
    payload = json.dumps([[asdict(e) for e in block] for block in (*blocks, episodes)],
                         sort_keys=True, separators=(',', ':'))
    return initial, tuple(episodes), dict(
        sha256=sha256(payload.encode()).hexdigest(), initial_examined=discovery.examined,
        initial_proposal_ids=discovery.episode_ids,
        initial_validation_ids=tuple(e.episode_id for e in blocks[1]))


class FrozenLanguage:
    def __init__(self, initial):
        self.active = {r.rule_id: r for r in initial.schemas}
        self.used_ids = set(initial.used_episode_ids)
        self.steps = []

    def step(self, episode):
        if episode.episode_id in self.used_ids:
            raise ValueError('episode must be fresh')
        if len(self.steps) >= EPISODES:
            raise RuntimeError('stream budget exceeded')
        model = LanguageModel(episode.facts, self.active.values())
        predictions = tuple(model.explain(Atom(a.symbol, a.terms), episode.facts[0].context).state
                            for a in episode.outcomes)
        result = RevisionStep(episode.episode_id, predictions,
                              sum(p == a.polarity for p, a in zip(predictions, episode.outcomes)),
                              sum(p != 0 and p != a.polarity for p, a in zip(predictions, episode.outcomes)),
                              predictions.count(0), (), ())
        self.used_ids.add(episode.episode_id)
        self.steps.append(result)
        return result


def retained_bytes(value, seen=None):
    """Reachable Python state, counting shared objects once; no module/class graph."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(retained_bytes(k, seen) + retained_bytes(v, seen) for k, v in value.items())
    elif isinstance(value, (list, tuple, set, frozenset, deque)):
        size += sum(retained_bytes(item, seen) for item in value)
    elif hasattr(value, '__dict__') and not isinstance(value, type):
        size += retained_bytes(vars(value), seen)
    return size


def controller(method, initial, seed):
    if method == 'frozen':
        return FrozenLanguage(initial)
    mode = 'off' if method == 'revision_only' else method
    return ExploringLanguage(initial, policy=ExplorationPolicy(mode=mode, phase=seed % 16))


def run_one(condition, seed, shape):
    initial, episodes, provenance = material(condition, seed, shape)
    methods = {}
    # Rotate measurement order; do not always time the same method first.
    shift = (seed + SHAPES.index(shape)) % len(METHODS)
    order = METHODS[shift:] + METHODS[:shift]
    stable = vocabulary(seed)[3]
    initial_stable = {rid for rid, r in ((r.rule_id, r) for r in initial.schemas)
                      if r.head.symbol == stable}
    for method in order:
        model = controller(method, initial, seed)
        scores = {target: dict(correct=0, wrong=0, abstained=0) for target in ('target', 'stable')}
        memory = [dict(after_steps=0, bytes=retained_bytes(model))]
        elapsed = 0.0
        preserved = True
        for index, episode in enumerate(episodes):
            started = perf_counter()
            result = model.step(episode)
            elapsed += perf_counter() - started
            for target, prediction, outcome in zip(('target', 'stable'), result.predictions, episode.outcomes):
                key = 'abstained' if prediction == 0 else 'correct' if prediction == outcome.polarity else 'wrong'
                scores[target][key] += 1
            preserved &= initial_stable <= set(model.active)
            if (index + 1) % 8 == 0:
                memory.append(dict(after_steps=index + 1, bytes=retained_bytes(model)))
        for score in scores.values():
            score['loss'] = 2 * score['wrong'] + score['abstained']
        total = {key: sum(s[key] for s in scores.values()) for key in scores['target']}
        counts = {key: getattr(model, key, 0) for key in (
            'searches', 'examined', 'validation_rounds', 'exploration_cycles',
            'exploration_searches', 'exploration_examined', 'exploration_validations')}
        counts['total_searches'] = counts['searches'] + counts['exploration_searches']
        counts['total_examined'] = counts['examined'] + counts['exploration_examined']
        events = getattr(model, 'events', [])
        cycle = getattr(model, 'cycle', None)
        methods[method] = dict(total=total, **scores, **counts, step_seconds=elapsed,
                               retained_byte_samples=memory,
                               max_sampled_retained_bytes=max(m['bytes'] for m in memory),
                               final_retained_bytes=memory[-1]['bytes'],
                               active_rules=len(model.active),
                               stable_rule_ids_preserved=preserved, events=events,
                               cancelled_cycles=sum(e['kind'] == 'cancel' for e in events),
                               unfinished_cycles=int(cycle is not None),
                               pending_repairs=len(getattr(model, 'pending', {})),
                               repair_budget_exhausted=counts['searches'] >= 8,
                               unfinished_evidence=None if cycle is None else dict(
                                   proposal_ids=[e.episode_id for e in cycle.proposal],
                                   validation_ids=[e.episode_id for e in cycle.validation]))
    return dict(condition=condition, seed=seed, shape=shape, evidence=provenance, methods=methods)


def aggregate(cases):
    means = {}
    for condition in sorted({c['condition'] for c in cases}):
        rows = [c for c in cases if c['condition'] == condition]
        means[condition] = {}
        for method in METHODS:
            values = [c['methods'][method] for c in rows]
            result = {target: {k: statistics.mean(v[target][k] for v in values)
                               for k in ('correct', 'wrong', 'abstained', 'loss')}
                      for target in ('target', 'stable', 'total')}
            for key in ('total_searches', 'total_examined', 'searches', 'exploration_searches',
                        'exploration_cycles', 'cancelled_cycles', 'unfinished_cycles',
                        'step_seconds', 'final_retained_bytes', 'max_sampled_retained_bytes'):
                result[key] = statistics.mean(v[key] for v in values)
            means[condition][method] = result
    return means


def gates(cases, means):
    # Tests provide the rest of gate 1; these are campaign invariants only.
    bounds = all(r['searches'] <= 8 and r['exploration_cycles'] <= 6 and
                 r['exploration_searches'] <= r['exploration_cycles'] and
                 r['examined'] <= 10000 * r['searches'] and
                 r['exploration_examined'] <= 10000 * r['exploration_searches'] and
                 r['total']['correct'] + r['total']['wrong'] + r['total']['abstained'] == 192
                 for c in cases for r in c['methods'].values())
    separation = all(not set(e['proposal_ids']) & set(e.get('validation_ids', ()))
                     for c in cases for r in c['methods'].values() for e in r['events']
                     if 'proposal_ids' in e)
    broadening = {}
    for shape in sorted({c['shape'] for c in cases}):
        rows = [c for c in cases if c['condition'] == 'broadening' and c['shape'] == shape]
        if rows:
            a, b = [dict((k, statistics.mean(c['methods'][m]['target'][k] for c in rows))
                         for k in ('correct', 'wrong', 'loss')) for m in ('abstention', 'revision_only')]
            broadening[shape] = a['correct'] > b['correct'] and a['loss'] < b['loss'] and a['wrong'] <= b['wrong']
    periodic = (means['broadening']['abstention']['target']['loss'] <=
                means['broadening']['periodic']['target']['loss']) if 'broadening' in means else None
    controls = {name: means[name]['abstention']['target']['wrong'] <=
                means[name]['revision_only']['target']['wrong']
                for name in ('stationary_broad', 'stationary_narrow', 'narrowing') if name in means}
    stable = all(c['methods'][m]['stable']['correct'] == EPISODES and
                 c['methods'][m]['stable_rule_ids_preserved'] for c in cases for m in METHODS)
    noise = {name: (means[name]['abstention']['target']['wrong'] -
                    means[name]['revision_only']['target']['wrong']) / EPISODES
             for name in ('noisy_broadening', 'no_signal') if name in means}
    full = (len(broadening) == len(SHAPES) and len(controls) == 3 and len(noise) == 2 and
            {c['condition'] for c in cases} == set(CONDITIONS))
    passed = (full and bounds and separation and all(broadening.values()) and periodic and
              all(controls.values()) and stable and all(v <= .02 for v in noise.values()))
    return dict(campaign_bounds=bounds, evidence_separation=separation,
                clean_broadening_by_shape=broadening, clean_broadening_vs_periodic=periodic,
                control_error_checks=controls, unaffected_targets=stable,
                additional_noise_target_error_rate=noise,
                noise_error_gate=all(v <= .02 for v in noise.values()) if len(noise) == 2 else None,
                complete_condition_shape_coverage=full,
                campaign_gates_passed=bool(passed) if full else None,
                correctness_gate='Requires the separately recorded regression-test result.')


def run(seeds=SEEDS, conditions=CONDITIONS, shapes=SHAPES):
    cases = []
    for condition in conditions:
        for shape in shapes:
            for seed in seeds:
                cases.append(run_one(condition, seed, shape))
        print(f'Completed {condition}: {len(cases)} paired cases', file=sys.stderr, flush=True)
    means = aggregate(cases)
    root = Path(__file__).resolve().parents[1]
    paths = ('docs/BOUNDED_EXPLORATION_V0_1_PROTOCOL.md', 'research/bounded_exploration.py',
             'research/bounded_exploration_campaign.py', 'research/pattern_discovery.py',
             'research/rule_revision.py', 'research/compositional_language.py', 'research/proof_dependency.py')
    return dict(protocol=PROTOCOL, frozen_protocol_commit=FROZEN_PROTOCOL_COMMIT,
                seeds=list(seeds), shapes=list(shapes), conditions=list(conditions),
                final_material=tuple(seeds) == SEEDS and tuple(conditions) == CONDITIONS and tuple(shapes) == SHAPES,
                episodes=EPISODES, error_cost=2, abstention_cost=1,
                policy=asdict(ExplorationPolicy()), periodic_phase='seed % 16',
                repair_policy=dict(block_size=4, counterexample_limit=2, evidence_window=4,
                                   max_searches=8, max_examined=10000),
                source_sha256={p: sha256((root / p).read_bytes()).hexdigest() for p in paths},
                environment=dict(python=sys.version, platform=platform.platform()),
                measurements='Controller-step time; sampled retained object bytes, not RSS or peak allocation.',
                means=means, gates=gates(cases, means), cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Development seed 0, one shape and condition only')
    args = parser.parse_args()
    report = run((0,), ('broadening',), ('chain',)) if args.smoke else run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')
    print(json.dumps(report['gates'], sort_keys=True, indent=2))
