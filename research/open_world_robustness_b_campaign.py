#!/usr/bin/env python3
"""OWR-B development characterization: temporal disorder and recurrence.

No Cortex mechanism is changed. The campaign measures the frozen Phase-B
temporal surface in arrival order, then compares it with public-metadata
baselines that deduplicate and/or replay arrived evidence by event time.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import groupby
import json
from math import ceil
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cortex.articulation_controller import ArticulationState
from cortex.autonomy_robustness import TemporalObservation
from cortex.autonomy_temporal_phase_b import (
    PhaseBTemporalMemory,
    TemporalRobustnessPolicy,
)
from open_world_robustness_world import PROTOCOL, HiddenWorld, build_suite

PROTOCOL_B = "open-world-robustness-v1-owr-b-metadata-v3"
DEVELOPMENT_MATERIAL = "owr-b-development-characterization-v1"


def _arrival_order(world: HiddenWorld, *, deduplicate: bool = False):
    observations = sorted(
        world.observations,
        key=lambda row: (row.arrival_time, row.event_time, row.event_id),
    )
    if not deduplicate:
        return observations
    seen = set()
    selected = []
    for row in observations:
        key = (row.context, row.duplicate_of or row.event_id)
        if key not in seen:
            seen.add(key)
            selected.append(row)
    return selected


def _score(rows):
    resolved = [row for row in rows if row["answer"] is not None]
    correct = [row for row in resolved if row["answer"] == row["expected"]]
    wrong = len(resolved) - len(correct)
    return {
        "queries": len(rows),
        "resolved": len(resolved),
        "correct": len(correct),
        "wrong": wrong,
        "coverage": len(resolved) / max(1, len(rows)),
        "resolved_accuracy": len(correct) / max(1, len(resolved)),
        "accuracy": len(correct) / max(1, len(rows)),
        "selective_risk": wrong / max(1, len(resolved)),
    }


def _partitions(rows):
    return {
        "all": list(rows),
        "pre_shift": [row for row in rows if row["query_time"] == 35],
        "near_b": [row for row in rows if row["query_time"] in {47, 52}],
        "settled_b": [row for row in rows if row["query_time"] == 70],
        "near_c": [row for row in rows if row["query_time"] in {87, 92}],
        "settled_c": [row for row in rows if row["query_time"] == 110],
        "near_recurrence": [
            row for row in rows if row["query_time"] in {127, 132}
        ],
        "settled_recurrence": [
            row for row in rows if row["query_time"] == 160
        ],
        "transition": [row for row in rows if row["query_time"] in {47, 52, 87, 92, 127, 132}],
        "novel_transition": [row for row in rows if row["query_time"] in {47, 52, 87, 92}],
        "early_transition": [row for row in rows if row["query_time"] in {47, 87, 127}],
        "later_transition": [row for row in rows if row["query_time"] in {52, 92, 132}],
        "settled": [row for row in rows if row["query_time"] in {70, 110, 160}],
    }


def _metrics(rows):
    return {name: _score(selected) for name, selected in _partitions(rows).items()}


def _answer(memory: PhaseBTemporalMemory, context):
    snap = memory.snapshot(context)
    if snap is None:
        return None, ArticulationState.EXPLORE.value
    suspended = (
        snap.state is ArticulationState.EXECUTE
        and memory.missing_streak(context) > memory.policy.freshness_missing_grace
    )
    state = ArticulationState.EXPLORE if suspended else snap.state
    return (
        snap.accepted_relation if state is ArticulationState.EXECUTE else None,
        state.value,
    )


def _feed(memory, observation):
    memory.observe(
        TemporalObservation(
            context=observation.context,
            relation=observation.observed_relation,
            source=observation.source_id,
            source_reliability=1.0,
            bootstrap=observation.bootstrap,
        )
    )


def _current_cortex_rows(world: HiddenWorld, *, deduplicate: bool = False):
    memory = PhaseBTemporalMemory(
        TemporalRobustnessPolicy(source_weighting="unweighted")
    )
    observations = _arrival_order(world, deduplicate=deduplicate)
    cursor = 0
    rows = []
    for query in sorted(world.queries, key=lambda row: (row.query_time, row.query_id)):
        while cursor < len(observations) and observations[cursor].arrival_time <= query.query_time:
            _feed(memory, observations[cursor])
            cursor += 1
        answer, state = _answer(memory, query.context)
        rows.append({
            "query_id": query.query_id,
            "query_time": query.query_time,
            "context": query.context,
            "expected": query.expected_relation,
            "answer": answer,
            "state": state,
        })
    return rows


def _event_time_replay_rows(world: HiddenWorld, *, deduplicate: bool):
    """Public-data reference: replay only arrived evidence by event time."""
    rows = []
    arrivals = _arrival_order(world, deduplicate=deduplicate)
    for query in sorted(world.queries, key=lambda row: (row.query_time, row.query_id)):
        available = [row for row in arrivals if row.arrival_time <= query.query_time]
        available.sort(key=lambda row: (row.event_time, row.arrival_time, row.event_id))
        memory = PhaseBTemporalMemory(
            TemporalRobustnessPolicy(source_weighting="unweighted")
        )
        for observation in available:
            _feed(memory, observation)
        answer, state = _answer(memory, query.context)
        rows.append({
            "query_id": query.query_id,
            "query_time": query.query_time,
            "context": query.context,
            "expected": query.expected_relation,
            "answer": answer,
            "state": state,
        })
    return rows


def _recent_vote_rows(
    world: HiddenWorld, *, deduplicate: bool, window: int = 7,
    use_event_time: bool = False,
):
    if window < 1:
        raise ValueError("vote window must be positive")
    by_context = defaultdict(list)
    rows = []
    observations = _arrival_order(world, deduplicate=deduplicate)
    cursor = 0
    for query in sorted(world.queries, key=lambda row: (row.query_time, row.query_id)):
        while cursor < len(observations) and observations[cursor].arrival_time <= query.query_time:
            observation = observations[cursor]
            cursor += 1
            if observation.observed_relation is not None:
                by_context[observation.context].append(observation)
        available = by_context[query.context]
        if use_event_time:
            available = sorted(
                available,
                key=lambda row: (row.event_time, row.arrival_time, row.event_id),
            )
        values = [row.observed_relation for row in available[-window:]]
        counts = Counter(values)
        answer = None
        if counts:
            top = max(counts.values())
            winners = sorted(k for k, v in counts.items() if v == top)
            if len(winners) == 1:
                answer = winners[0]
        rows.append({
            "query_id": query.query_id,
            "query_time": query.query_time,
            "context": query.context,
            "expected": query.expected_relation,
            "answer": answer,
            "state": "vote",
        })
    return rows


def _oracle_rows(world: HiddenWorld):
    """Evaluator-only ceiling; never feed these answers into a learner."""
    return [{
        "query_id": query.query_id,
        "query_time": query.query_time,
        "context": query.context,
        "expected": query.expected_relation,
        "answer": query.expected_relation,
        "state": "oracle-current-truth",
    } for query in sorted(world.queries, key=lambda row: (row.query_time, row.query_id))]


def _transition_latencies(world: HiddenWorld, *, deduplicate: bool = False):
    """First correct executable response within a regime, with censoring.

    Oracle schedules define scoring windows only. The memory sees the same
    public observations as the corresponding arrival-order query adapter.
    """
    memory = PhaseBTemporalMemory(
        TemporalRobustnessPolicy(source_weighting="unweighted")
    )
    observations = _arrival_order(world, deduplicate=deduplicate)
    contexts = sorted({row.context for row in world.observations} |
                      {query.context for query in world.queries})
    schedule = tuple(world.oracle["regime_schedule"])
    records = []
    for index, (start, end, target) in enumerate(schedule[1:], start=1):
        prior = {relation for _, _, relation in schedule[:index]}
        for context in contexts:
            records.append({
                "start": int(start),
                "end": int(end),
                "context": context,
                "previous": str(schedule[index - 1][2]),
                "target": str(target),
                "kind": "recurrence" if target in prior else "novel",
                "eligible": None,
                "latency": None,
            })

    def capture_preconditions(time):
        for record in records:
            if record["eligible"] is None and time >= record["start"]:
                answer, state = _answer(memory, record["context"])
                record["eligible"] = (
                    state == ArticulationState.EXECUTE.value
                    and answer == record["previous"]
                )

    for time, batch in groupby(observations, key=lambda row: row.arrival_time):
        capture_preconditions(time)
        for observation in batch:
            _feed(memory, observation)
        # A query at this timestamp would see the complete arrival batch.
        for record in records:
            if (record["eligible"] and record["latency"] is None
                    and record["start"] <= time <= record["end"]):
                answer, state = _answer(memory, record["context"])
                if state == ArticulationState.EXECUTE.value and answer == record["target"]:
                    record["latency"] = time - record["start"]
    capture_preconditions(max((record["end"] for record in records), default=0))
    for record in records:
        record["censored"] = bool(record["eligible"] and record["latency"] is None)
    return records


def _latency_summary(rows):
    eligible = [row for row in rows if row["eligible"]]
    values = sorted(row["latency"] for row in eligible if row["latency"] is not None)
    return {
        "cases": len(rows),
        "eligible": len(eligible),
        "ineligible": len(rows) - len(eligible),
        "resolved": len(values),
        "censored": len(eligible) - len(values),
        "eligibility_rate": len(eligible) / len(rows) if rows else None,
        "success_rate": len(values) / len(eligible) if eligible else None,
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p95": values[ceil(0.95 * len(values)) - 1] if values else None,
        "max": max(values) if values else None,
    }


def _latency_partitions(rows):
    return {
        "all": _latency_summary(rows),
        "novel": _latency_summary([row for row in rows if row["kind"] == "novel"]),
        "recurrence": _latency_summary([row for row in rows if row["kind"] == "recurrence"]),
        "by_regime_start": {
            str(start): _latency_summary([row for row in rows if row["start"] == start])
            for start in sorted({row["start"] for row in rows})
        },
    }


def run_world(world: HiddenWorld):
    if world.stage != "B":
        raise ValueError("OWR-B campaign requires stage B")
    methods = {
        "current_cortex_arrival_order": _current_cortex_rows(world),
        "current_cortex_public_dedupe": _current_cortex_rows(world, deduplicate=True),
        "event_time_replay": _event_time_replay_rows(world, deduplicate=False),
        "event_time_replay_deduplicated": _event_time_replay_rows(world, deduplicate=True),
        "recent7_arrival_vote": _recent_vote_rows(world, deduplicate=False),
        "recent7_deduplicated_vote": _recent_vote_rows(world, deduplicate=True),
        "recent7_event_time_vote": _recent_vote_rows(world, deduplicate=False, use_event_time=True),
        "recent7_event_time_deduplicated_vote": _recent_vote_rows(world, deduplicate=True, use_event_time=True),
        "oracle_current_truth": _oracle_rows(world),
    }
    latency_rows = {
        "current_cortex_arrival_order": _transition_latencies(world),
        "current_cortex_public_dedupe": _transition_latencies(world, deduplicate=True),
    }
    return {
        "seed": world.seed,
        "fingerprint": world.fingerprint(),
        "metrics": {name: _metrics(rows) for name, rows in methods.items()},
        "transition_latency": {name: _latency_partitions(rows) for name, rows in latency_rows.items()},
        "latency_cases": latency_rows,
    }


def _pool(results, method, partition):
    rows = [r["metrics"][method][partition] for r in results]
    counts = {
        key: sum(row[key] for row in rows)
        for key in ("queries", "resolved", "correct", "wrong")
    }
    return {
        **counts,
        "coverage": counts["resolved"] / max(1, counts["queries"]),
        "resolved_accuracy": counts["correct"] / max(1, counts["resolved"]),
        "accuracy": counts["correct"] / max(1, counts["queries"]),
        "selective_risk": counts["wrong"] / max(1, counts["resolved"]),
    }


def campaign(worlds: int = 12, material: str = DEVELOPMENT_MATERIAL):
    if worlds < 1:
        raise ValueError("world count must be positive")
    suite = build_suite(material=material, count=worlds, stages=("B",), scale="development")
    results = [run_world(world) for world in suite]
    methods = tuple(results[0]["metrics"])
    partitions = tuple(results[0]["metrics"][methods[0]])
    aggregate = {
        method: {partition: _pool(results, method, partition) for partition in partitions}
        for method in methods
    }
    latency = {
        method: _latency_partitions([
            case for result in results for case in result["latency_cases"][method]
        ])
        for method in results[0]["latency_cases"]
    }
    configurations = {}
    for name in methods:
        configurations[name] = {
            "role": "oracle_ceiling" if name == "oracle_current_truth" else "public_data_method",
            "order": "oracle" if name == "oracle_current_truth" else (
                "event_time_after_arrival_cutoff" if "event_time" in name else "arrival"
            ),
            "deduplicates_public_roots": "deduplicated" in name or "public_dedupe" in name,
            "vote_window": 7 if name.startswith("recent7") else None,
        }
    memory = PhaseBTemporalMemory(TemporalRobustnessPolicy(source_weighting="unweighted"))
    return {
        "protocol": PROTOCOL_B,
        "parent_protocol": PROTOCOL,
        "mode": "development-characterization",
        "fixture_revision": "boundary-collision-v2",
        "material": material,
        "worlds": len(suite),
        "policy": asdict(memory.policy),
        "regime_policy": asdict(memory.regime_policy),
        "phase_b_memory_receives_event_time": False,
        "method_configuration": configurations,
        "aggregate": aggregate,
        "transition_latency": latency,
        "world_results": results,
        "official_seeds_used": False,
        "owr_e_used": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--material", default=DEVELOPMENT_MATERIAL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = campaign(args.worlds, args.material)
    rendered = json.dumps(payload, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
