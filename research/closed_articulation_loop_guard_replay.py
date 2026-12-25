#!/usr/bin/env python3
"""Replay the archived v0.2 guard baseline and selected policy, without tuning.

This checks integration on previously used development worlds. It is not an
independent evaluation or a parameter promotion campaign.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "research"))

from cortex.closed_articulation_loop import ClosedLoopPolicy
from cortex.regime_plasticity import RegimePlasticityPolicy
from closed_articulation_loop_tuning import (
    _eval_a, _eval_b, _eval_c, _eval_d, _stage_worlds,
)

ARCHIVE = ROOT / "docs/reviews/pr-95-temporal-guard-result.json"
MATERIAL = "closed-loop-v0.2-guard-validation"


def replay():
    archived = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    worlds = _stage_worlds(MATERIAL, archived["validation_worlds"])
    baseline = next(
        row for row in archived["validation_panel"]
        if row["candidate"]["label"] == "v0.1-baseline"
    )
    rows = []
    for prior in (baseline, archived["selected"]):
        candidate = prior["candidate"]
        policy = ClosedLoopPolicy(**candidate["policy"])
        regime = RegimePlasticityPolicy(**candidate["regime"])
        metrics = {}
        for stage, evaluate in zip("ABCD", (_eval_a, _eval_b, _eval_c, _eval_d)):
            metrics[stage] = evaluate(worlds[stage], policy, regime)
            print(f"{candidate['label']}: stage {stage} complete", file=sys.stderr)
        rows.append({
            "candidate": candidate,
            "matches_archived_metrics": metrics == prior["metrics"],
            "metrics": metrics,
        })
    return {
        "protocol": "closed-articulation-loop-v0.2-guard-integration-replay",
        "mode": "same-world-regression-replay",
        "source_report": ARCHIVE.relative_to(ROOT).as_posix(),
        "source_run": 35836609490,
        "source_commit": "ad8a2b92e338bc376a29d650829b51041c3bda3f",
        "validation_material": MATERIAL,
        "worlds_per_stage": archived["validation_worlds"],
        "rows": rows,
        "all_match": all(row["matches_archived_metrics"] for row in rows),
        "official_seeds_used": False,
        "owr_e_used": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay()
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if report["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
