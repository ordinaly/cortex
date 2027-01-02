from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
from bounded_exploration import ExplorationPolicy, ExploringLanguage
from bounded_exploration_campaign import material, sample, vocabulary, run_one, retained_bytes
from compositional_language import Atom, Schema, Variable
from pattern_discovery import Episode, Discovery, discover, select
from rule_revision import RevisingLanguage


def event(name, *, marked=False, positive=True):
    return sample(0, 'chain', name, marked=marked, positive=positive)


def initial():
    blocks = [[event(f'{phase}:{i}', marked=bool(i % 2), positive=bool(i % 2))
               for i in range(4)] for phase in ('train', 'val')]
    return select(discover(blocks[0]), blocks[1])


def test_broadening_requires_fresh_validation_and_preserves_known_rules():
    model = ExploringLanguage(initial())
    before = dict(model.active)
    for i in range(11):
        result = model.step(event(f'new:{i}'))
        assert result.predictions == (0, 1)  # Includes the last validation episode.
        assert bool(result.admitted) == (i == 10)
    assert before.items() <= model.active.items()
    assert model.step(event('after')).predictions == (1, 1)
    complete = next(e for e in model.events if e['kind'] == 'complete')
    assert complete['proposal_ids'] == tuple(f'new:{i}' for i in range(3, 7))
    assert complete['validation_ids'] == tuple(f'new:{i}' for i in range(7, 11))
    assert model.exploration_cycles == model.exploration_searches == 1


def test_trigger_does_not_read_current_label_polarity():
    model = ExploringLanguage(initial())
    for i in range(3):
        model.step(event(f'prefix:{i}'))
    positive, negative = deepcopy(model), deepcopy(model)
    assert positive.step(event('trigger', positive=True)).predictions == (0, 1)
    assert negative.step(event('trigger', positive=False)).predictions == (0, 1)
    assert positive.events == negative.events
    assert positive.requests == negative.requests
    assert positive.exploration_cycles == negative.exploration_cycles == 1


def test_many_queries_in_one_episode_count_once_and_missing_labels_do_not_advance():
    model = ExploringLanguage(initial())
    e = event('many')
    a, c = e.outcomes[0].terms
    extra = Atom(e.outcomes[0].symbol, (c, a))
    model.step(replace(e, outcomes=(*e.outcomes, extra)))
    target = vocabulary(0)[2]
    assert list(model.windows[target]) == [True]
    for i in range(10):
        e = event(f'unknown:{i}')
        model.step(replace(e, outcomes=()))
    assert list(model.windows[target]) == [True] and not model.cycle
    for i in range(3):
        model.step(event(f'queried:{i}'))
    assert model.cycle
    size = len(model.cycle.proposal)
    e = event('missing-during-cycle')
    model.step(replace(e, outcomes=()))
    assert len(model.cycle.proposal) == size


def test_cycle_keeps_answered_and_negative_evidence_and_rejects_overbroad_rule():
    model = ExploringLanguage(initial())
    original = dict(model.active)
    for i in range(4):
        model.step(event(f'trigger:{i}'))
    for i in range(3):
        model.step(event(f'proposal:{i}', marked=bool(i % 2)))
    assert len(model.cycle.proposal) == 4
    for i in range(4):
        result = model.step(event(f'validation:{i}', marked=bool(i % 2), positive=bool(i % 2)))
        assert not result.admitted
    assert model.active == original and model.cycle is None
    assert model.step(event('still-negative', positive=False)).predictions == (0, 1)


def test_counterexample_repair_cancels_exploration_without_refunding_or_starvation():
    model = ExploringLanguage(initial(), policy=ExplorationPolicy(max_cycles=1))
    for i in range(4):
        model.step(event(f'open:{i}'))
    for i in range(2):
        model.step(event(f'contradict:{i}', marked=True, positive=False))
    target = vocabulary(0)[2]
    assert target in model.pending and model.cycle is None
    assert model.exploration_cycles == 1
    assert [e for e in model.events if e['kind'] == 'cancel']
    for i in range(3):
        model.step(event(f'repair:{i}', marked=bool(i % 2), positive=bool(i % 2)))
    assert model.searches == 1  # The exhausted exploration allowance cannot block repair.


def test_exploration_allowance_and_cooldown_bound_unproductive_search():
    model = ExploringLanguage(initial(), policy=ExplorationPolicy(max_cycles=2))
    for i in range(64):
        model.step(event(f'unlearnable:{i}', positive=False))
    starts = [e['step'] for e in model.events if e['kind'] == 'start']
    assert starts == [3, 19]
    assert model.exploration_cycles == model.exploration_searches == 2
    assert model.exploration_examined <= 2 * model.max_examined
    assert model.steps[-1].predictions == (0, 1)


def test_repair_budget_exhaustion_keeps_quarantine_and_bounds_buffers():
    base = material('stationary_broad', 0, 'chain')[0]
    model = ExploringLanguage(base, max_repair_searches=0, policy=ExplorationPolicy(max_cycles=0))
    for i in range(12):
        model.step(event(f'bad:{i}', positive=False))
    target = vocabulary(0)[2]
    assert model.searches == 0 and len(model.pending[target].proposal) == 0
    assert model.steps[-1].predictions == (0, 1)


def test_failed_exploration_discovery_rolls_back_evidence_and_counters():
    model = ExploringLanguage(initial(), max_examined=1)
    for i in range(6):
        model.step(event(f'prefix:{i}'))
    before = deepcopy(vars(model))
    with pytest.raises(RuntimeError, match='budget'):
        model.step(event('exceeds-search-budget'))
    assert vars(model) == before
    assert 'exceeds-search-budget' not in model.used_ids


def test_input_freshness_and_step_bounds_are_atomic():
    model = ExploringLanguage(initial(), max_steps=1)
    with pytest.raises(ValueError, match='fresh'):
        model.step(event('train:0'))
    model.step(event('once'))
    before = deepcopy(vars(model))
    with pytest.raises(ValueError, match='fresh'):
        model.step(event('once'))
    with pytest.raises(RuntimeError, match='budget'):
        model.step(event('twice'))
    assert vars(model) == before
    small = ExploringLanguage(initial(), policy=ExplorationPolicy(max_facts=3))
    with pytest.raises(ValueError, match='input bounds'):
        small.step(event('too-large'))
    assert not small.steps and not small.events


def test_retained_portfolio_requires_marginal_gain_and_single_stratum():
    base, _, _ = material('stationary_broad', 0, 'chain')
    discovery = discover([event(f'new-proposal:{i}') for i in range(4)])
    validation = [event(f'new-validation:{i}') for i in range(4)]
    chosen = select(discovery, validation, retained=base.schemas)
    assert chosen.schemas == base.schemas and chosen.complexity_cost == 0
    # A target of a new rule cannot become a premise of an existing rule.
    r, s, t, _, _, _ = vocabulary(0)
    x, y = Variable('x'), Variable('y')
    retained = Schema('retained', (Atom(r, (x, y)),), Atom(t, (x, y)))
    candidate = Schema('candidate', (Atom(s, (x, y)),), Atom(r, (x, y)))
    chosen = select(Discovery((), (candidate,), ('fresh-source',), 0), validation, retained=(retained,))
    assert chosen.schemas == (retained,) and chosen.rejected == ('candidate',)


@pytest.mark.parametrize('condition', ('stationary_broad', 'narrowing', 'reversal', 'noisy_broadening'))
def test_off_mode_matches_existing_revision_on_every_step(condition):
    base, episodes, _ = material(condition, 0, 'chain')
    old = RevisingLanguage(base, max_steps=96, counterexample_limit=2, max_searches=8)
    off = ExploringLanguage(base, policy=ExplorationPolicy(mode='off'))
    for episode in episodes:
        assert off.step(episode) == old.step(episode)
        assert off.active == old.active
    assert off.searches == old.searches and off.examined == old.examined
    assert not off.events and not off.windows


def test_periodic_schedule_is_fixed_and_campaign_keeps_all_queries_and_costs():
    model = ExploringLanguage(initial(), policy=ExplorationPolicy(mode='periodic', phase=1))
    for i in range(20):
        model.step(event(f'periodic:{i}', positive=False))
    assert [e['step'] for e in model.events if e['kind'] == 'start'] == [1, 17]
    report = run_one('broadening', 0, 'chain')
    for row in report['methods'].values():
        assert row['total']['correct'] + row['total']['wrong'] + row['total']['abstained'] == 192
        assert row['stable']['correct'] == 96 and row['stable_rule_ids_preserved']
        assert row['step_seconds'] > 0
        assert [s['after_steps'] for s in row['retained_byte_samples']] == list(range(0, 97, 8))
        assert row['final_retained_bytes'] <= row['max_sampled_retained_bytes']
    assert report['methods']['abstention']['target']['correct'] > report['methods']['revision_only']['target']['correct']


def test_retained_bytes_count_shared_references_once():
    value = {'history': [object() for _ in range(10)]}
    assert retained_bytes([value, value]) < retained_bytes([value, deepcopy(value)])


@pytest.mark.parametrize('settings', ({'window': 0}, {'minimum_abstentions': 9},
                                     {'max_cycles': -1}, {'phase': 16},
                                     {'mode': 'oracle'}, {'cost_per_unit': float('nan')}))
def test_invalid_policy_rejected(settings):
    with pytest.raises(ValueError):
        ExplorationPolicy(**settings)
