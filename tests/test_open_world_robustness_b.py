from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

import open_world_robustness_b_campaign as campaign
from open_world_robustness_b_campaign import run_world
from open_world_robustness_world import HiddenWorld, Observation, PROTOCOL, Query, build_world
from cortex.articulation_controller import ArticulationState


def test_owr_b_characterization_exposes_temporal_metadata():
    world = build_world("B", 201)
    assert world.oracle["missing_events"] > 0
    assert world.oracle["delayed_events"] > 0
    assert world.oracle["duplicate_events"] > 0
    assert world.oracle["boundary_delayed_events"] > 0
    assert world.oracle["fixture_revision"] == "boundary-collision-v2"
    assert any(row.arrival_time > row.event_time for row in world.observations)
    assert any(row.duplicate_of is not None for row in world.observations)


def test_owr_b_regime_recurrence_is_explicit():
    world = build_world("B", 202)
    schedule = world.oracle["regime_schedule"]
    assert schedule[0][2] == schedule[-1][2]
    assert schedule[1][2] != schedule[0][2]
    assert schedule[2][2] not in {schedule[0][2], schedule[1][2]}


def test_owr_b_has_current_and_public_metadata_controls():
    result = run_world(build_world("B", 203))
    assert set(result["metrics"]) == {
        "current_cortex_arrival_order",
        "current_cortex_public_dedupe",
        "event_time_replay",
        "event_time_replay_deduplicated",
        "recent7_arrival_vote",
        "recent7_deduplicated_vote",
        "recent7_event_time_vote",
        "recent7_event_time_deduplicated_vote",
        "oracle_current_truth",
    }
    for method in result["metrics"].values():
        assert set(method) == {
            "all",
            "pre_shift",
            "near_b",
            "settled_b",
            "near_c",
            "settled_c",
            "near_recurrence",
            "settled_recurrence",
            "transition",
            "novel_transition",
            "early_transition",
            "later_transition",
            "settled",
        }
        for metrics in method.values():
            assert 0.0 <= metrics["coverage"] <= 1.0
            assert 0.0 <= metrics["resolved_accuracy"] <= 1.0
            assert 0.0 <= metrics["selective_risk"] <= 1.0
    oracle = result["metrics"]["oracle_current_truth"]
    assert oracle["all"]["correct"] == oracle["all"]["queries"] == 80
    assert oracle["transition"]["queries"] == 48
    assert oracle["novel_transition"]["queries"] == 32
    assert oracle["early_transition"]["queries"] == 24
    assert oracle["later_transition"]["queries"] == 24
    assert oracle["settled"]["queries"] == 24


def test_owr_b_latency_tracks_all_noninitial_regimes():
    result = run_world(build_world("B", 204))
    for summary in result["transition_latency"].values():
        assert set(summary["by_regime_start"]) == {"45", "85", "125"}
        assert summary["novel"]["cases"] == 16
        assert summary["recurrence"]["cases"] == 8
        assert summary["all"]["eligible"] + summary["all"]["ineligible"] == 24
        assert (summary["all"]["resolved"] + summary["all"]["censored"]
                == summary["all"]["eligible"])


def _observation(eid, event_time, relation, *, arrival=None, duplicate_of=None):
    return Observation(
        eid, event_time, event_time if arrival is None else arrival,
        "source", ("ctx",), relation, duplicate_of=duplicate_of,
    )


def _world(observations, *, times=(2,), schedule=((0, 9, "A"), (10, 19, "B"))):
    return HiddenWorld(
        PROTOCOL, "B", 0, tuple(observations),
        tuple(Query(str(t), t, ("ctx",), "B", "test") for t in times),
        {"regime_schedule": schedule},
    )


def _public_predictions(world):
    return [
        campaign._current_cortex_rows(world, deduplicate=dedupe)
        for dedupe in (False, True)
    ] + [
        campaign._event_time_replay_rows(world, deduplicate=dedupe)
        for dedupe in (False, True)
    ] + [
        campaign._recent_vote_rows(world, deduplicate=dedupe, use_event_time=event)
        for dedupe in (False, True) for event in (False, True)
    ]


def test_public_methods_cannot_consume_future_arrivals_or_hidden_labels():
    world = _world([
        _observation("seen", 1, "B"),
        *[_observation(f"future-{i}", 0, "A", arrival=10 + i) for i in range(8)],
    ])
    predictions = _public_predictions(world)
    assert all(rows[0]["answer"] == "B" for rows in predictions)
    changed = replace(
        world, oracle={},
        observations=tuple(replace(row, tags=("secret-truth",)) for row in world.observations),
        queries=tuple(replace(q, expected_relation="SECRET", answerable=False,
                              tags=("secret-regime",)) for q in world.queries),
    )
    assert [[row["answer"] for row in rows] for rows in _public_predictions(changed)] == [
        [row["answer"] for row in rows] for rows in predictions
    ]


def test_duplicate_before_original_remains_available_without_double_counting():
    world = _world([
        _observation("copy", 1, "B", duplicate_of="root"),
        _observation("root", 1, "B", arrival=10),
    ], times=(2, 11))
    assert [row.event_id for row in campaign._arrival_order(world, deduplicate=True)] == ["copy"]
    for rows in (
        campaign._current_cortex_rows(world, deduplicate=True),
        campaign._event_time_replay_rows(world, deduplicate=True),
        campaign._recent_vote_rows(world, deduplicate=True),
    ):
        assert [row["answer"] for row in rows] == ["B", "B"]


def test_matched_vote_controls_separate_ordering_from_duplicate_weight():
    delayed = _world([
        *[_observation(f"fresh-{i}", 10 + i, "B") for i in range(7)],
        *[_observation(f"stale-{i}", i, "A", arrival=17 + i) for i in range(7)],
    ], times=(23,))
    assert campaign._recent_vote_rows(delayed, deduplicate=False)[0]["answer"] == "A"
    assert campaign._recent_vote_rows(delayed, deduplicate=False, use_event_time=True)[0]["answer"] == "B"
    duplicates = _world([
        _observation("root", 1, "A"),
        _observation("copy1", 1, "A", arrival=2, duplicate_of="root"),
        _observation("b1", 3, "B"),
        _observation("b2", 4, "B"),
        _observation("copy2", 1, "A", arrival=5, duplicate_of="root"),
        _observation("copy3", 1, "A", arrival=6, duplicate_of="root"),
    ], times=(6,))
    assert campaign._recent_vote_rows(duplicates, deduplicate=False)[0]["answer"] == "A"
    assert campaign._recent_vote_rows(duplicates, deduplicate=True)[0]["answer"] == "B"


def test_recent_vote_abstains_on_ties_and_ignores_missing_values():
    world = _world([
        _observation("a", 0, "A"), _observation("b", 1, "B"),
        _observation("missing", 2, None),
    ])
    assert campaign._recent_vote_rows(world, deduplicate=False)[0]["answer"] is None
    with pytest.raises(ValueError, match="window"):
        campaign._recent_vote_rows(world, deduplicate=False, window=0)


class _ImmediateMemory:
    """Deterministic adapter to test scoring boundaries, not adaptation policy."""

    def __init__(self, policy):
        self.policy = policy
        self.relations = {}

    def observe(self, observation):
        if observation.relation is not None:
            self.relations[observation.context] = observation.relation

    def snapshot(self, context):
        if context not in self.relations:
            return None
        return SimpleNamespace(state=ArticulationState.EXECUTE,
                               accepted_relation=self.relations[context])

    def missing_streak(self, context):
        return 0


def test_latency_censors_late_responses_and_retains_ineligible_contexts(monkeypatch):
    monkeypatch.setattr(campaign, "PhaseBTemporalMemory", _ImmediateMemory)
    world = _world([
        _observation("initial", 0, "A"),
        _observation("late-b", 11, "B", arrival=21),
        _observation("c", 22, "C"),
        _observation("a", 31, "A"),
    ], times=(12,), schedule=((0, 9, "A"), (10, 19, "B"), (20, 29, "C"), (30, 39, "A")))
    world = replace(world, queries=world.queries + (Query("silent", 12, ("silent",), "B", "test"),))
    records = campaign._transition_latencies(world)
    by_start = {row["start"]: row for row in records if row["context"] == ("ctx",)}
    assert by_start[10]["eligible"] and by_start[10]["censored"]
    assert by_start[10]["latency"] is None
    assert not by_start[20]["eligible"]
    assert by_start[30]["latency"] == 1
    assert by_start[30]["kind"] == "recurrence"
    assert len(records) == 6
    assert all(not row["eligible"] for row in records if row["context"] == ("silent",))


def test_latency_uses_complete_arrival_batches_and_exact_regime_end(monkeypatch):
    monkeypatch.setattr(campaign, "PhaseBTemporalMemory", _ImmediateMemory)
    prefix = [_observation("initial", 0, "A"), _observation("b", 10, "B", arrival=11),
              _observation("a", 11, "A")]
    record = campaign._transition_latencies(_world(prefix))[0]
    assert record["censored"] and record["latency"] is None
    at_end = campaign._transition_latencies(_world(prefix + [_observation("end", 19, "B")]))[0]
    assert at_end["latency"] == 9
    after_end = campaign._transition_latencies(_world(prefix + [_observation("after", 19, "B", arrival=20)]))[0]
    assert after_end["latency"] is None


def test_recurrence_is_detected_before_the_last_transition(monkeypatch):
    monkeypatch.setattr(campaign, "PhaseBTemporalMemory", _ImmediateMemory)
    world = _world([
        _observation("a", 0, "A"), _observation("b", 11, "B"),
        _observation("a2", 21, "A"), _observation("c", 31, "C"),
    ], schedule=((0, 9, "A"), (10, 19, "B"), (20, 29, "A"), (30, 39, "C")))
    assert [row["kind"] for row in campaign._transition_latencies(world)] == ["novel", "recurrence", "novel"]


def test_latency_summary_keeps_censoring_and_uses_pooled_nearest_rank_quantiles():
    rows = [{"eligible": True, "latency": value} for value in (1, 2, 3, 10, None)]
    rows.append({"eligible": False, "latency": None})
    summary = campaign._latency_summary(rows)
    assert (summary["cases"], summary["eligible"], summary["resolved"], summary["censored"]) == (6, 5, 4, 1)
    assert summary["success_rate"] == 0.8
    assert summary["mean"] == 4 and summary["median"] == 2.5 and summary["p95"] == 10
    empty = campaign._latency_summary([])
    assert empty["success_rate"] is None and empty["mean"] is None


def test_campaign_requires_at_least_one_world():
    with pytest.raises(ValueError, match="world count"):
        campaign.campaign(0)
