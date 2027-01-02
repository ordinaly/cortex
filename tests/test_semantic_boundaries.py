"""Regressions for the January 2027 semantic-path audit."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
from compositional_language import Atom, Entity, Fact, LanguageModel, RuleExample, Symbol
from pattern_discovery import discover, select
from proof_dependency import Literal, ProofDependencyModel, Rule
from rule_revision import RevisingLanguage
from rule_revision_campaign import initial, sample


def test_proof_identifiers_cannot_hide_a_contradiction_with_delimited_source_ids():
    p, q = Literal('P'), Literal('Q')
    model = ProofDependencyModel(
        {'b|fact:c': p, 'c': q},
        [Rule('a', (p,), Literal('target')),
         Rule('a|fact:b', (q,), Literal('target', -1))],
    )
    explanation = model.explain('target')
    assert explanation.state == 0 and explanation.reason == 'conflict'
    assert len(explanation.positive_proof_ids) == len(explanation.negative_proof_ids) == 1
    assert model.validate_active_dag()
    model.retract_fact('c')
    assert model.explain('target').state == 1
    model.restore_fact('c')
    assert model.explain('target') == explanation


def test_proof_budget_includes_direct_sources_and_can_recover_after_retraction():
    model = ProofDependencyModel({'one': Literal('P'), 'two': Literal('P')}, [],
                                 max_proofs_per_literal=1)
    with pytest.raises(RuntimeError, match='proof bound'):
        model.explain('P')
    model.retract_fact('two')
    assert model.explain('P').state == 1
    model.restore_fact('two')
    with pytest.raises(RuntimeError, match='proof bound'):
        model.proof_nodes()


@pytest.mark.parametrize('observed_polarity', (-1, 1))
@pytest.mark.parametrize('premise_polarity', (-1, 1))
def test_rule_examples_reject_the_observed_answer_in_their_premises(observed_polarity, premise_polarity):
    target = Symbol('answer', 1, ('entity',))
    terms = (Entity('a'),)
    with pytest.raises(ValueError, match='withheld'):
        RuleExample('leaked', (Atom(target, terms, premise_polarity),),
                    Atom(target, terms, observed_polarity))


@pytest.mark.parametrize('field,value', (
    ('block_size', 2.5), ('block_size', float('nan')),
    ('max_steps', float('nan')), ('max_steps', float('inf')),
    ('max_examined', float('nan')), ('max_examined', True),
    ('counterexample_limit', 1.5), ('evidence_window', 4.5),
))
def test_revision_rejects_noninteger_resource_limits(field, value):
    with pytest.raises(ValueError, match='integer'):
        RevisingLanguage(initial(), **{field: value})


@pytest.mark.parametrize('field,value', (
    ('max_atoms', 3.0), ('max_examined', float('nan')),
    ('minimum_episodes', 2.5), ('minimum_episodes', float('nan')),
))
def test_discovery_rejects_noninteger_counts_before_search(field, value):
    with pytest.raises(ValueError, match='integer'):
        discover([sample('a'), sample('b')], **{field: value})


@pytest.mark.parametrize('field,value', (('max_groundings', float('nan')),
                                        ('max_proofs', 1.5), ('max_groundings', True)))
def test_language_model_rejects_noninteger_limits(field, value):
    fact = Fact('f', 'context', Atom(Symbol('R', 1, ('entity',)), (Entity('a'),)))
    with pytest.raises(ValueError, match='integer'):
        LanguageModel([fact], [], **{field: value})


def test_rule_selection_support_count_cannot_be_nan():
    proposal = discover([sample('train-a'), sample('train-b')])
    with pytest.raises(ValueError, match='integer'):
        select(proposal, [sample('val-a'), sample('val-b')], minimum_correct=float('nan'))


def test_repair_budget_assignment_is_deterministic_across_python_hash_seeds():
    code = '''
from compositional_language import Atom
from pattern_discovery import Episode
from rule_revision import RevisingLanguage
from rule_revision_campaign import initial, sample
model = RevisingLanguage(initial(), block_size=2, max_searches=1)
for index in range(2):
    e = sample('both-fail' + str(index))
    model.step(Episode(e.episode_id, e.facts,
                       tuple(Atom(a.symbol, a.terms, -1) for a in e.outcomes)))
print(sorted(s.name for s, repair in model.pending.items() if repair.discovery is not None))
'''
    results = []
    research = str(Path(__file__).resolve().parents[1] / 'research')
    for seed in range(4):
        env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=research)
        result = subprocess.run([sys.executable, '-c', code], env=env,
                                capture_output=True, text=True, check=True)
        results.append(result.stdout)
    assert len(set(results)) == 1


@pytest.mark.parametrize('field,value', (('max_frames', float('nan')),
                                        ('max_frames', 1.5), ('feature_dim', True)))
def test_perception_rejects_noninteger_frame_and_feature_limits(field, value):
    from cortex.perception import PerceptionAdapter
    settings = dict(feature_space='test', feature_dim=2, max_frames=4)
    settings[field] = value
    with pytest.raises(ValueError, match='integer'):
        PerceptionAdapter(object(), **settings)
