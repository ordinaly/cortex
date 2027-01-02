"""Replay archived campaigns for compatibility, not as fresh research evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from bounded_exploration_campaign import aggregate, gates, run_one
from rule_revision_campaign import run as run_revision

ROOT = Path(__file__).resolve().parents[1]
PERFORMANCE_FIELDS = {'step_seconds', 'retained_byte_samples',
                      'max_sampled_retained_bytes', 'final_retained_bytes'}


def behavior(value):
    if isinstance(value, dict):
        return {k: behavior(v) for k, v in value.items() if k not in PERFORMANCE_FIELDS}
    if isinstance(value, (list, tuple)):
        return [behavior(v) for v in value]
    return value


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def replay(output):
    archive_path = ROOT / 'research/data/bounded_exploration_v0_1.json'
    archive = json.loads(archive_path.read_text())
    paths = (*archive['source_sha256'], 'research/finite_bounds.py',
             'research/replay_semantic_audit.py', 'research/rule_revision_campaign.py')
    report = dict(
        purpose='Regression replay of already-seen evaluation material; no new acceptance evidence.',
        complete=False, compatible=False,
        archived_report_sha256=sha256(archive_path.read_bytes()).hexdigest(),
        source_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
        excluded_fields=sorted(PERFORMANCE_FIELDS), cases=[],
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')

    replayed = []
    for old in archive['cases']:
        new = run_one(old['condition'], old['seed'], old['shape'])
        expected, actual = behavior(old), behavior(new)
        row = dict(condition=old['condition'], seed=old['seed'], shape=old['shape'],
                   matches=expected == actual, archived_sha256=digest(expected),
                   replayed_sha256=digest(actual))
        if not row['matches']:
            row.update(expected=expected, actual=actual)
        report['cases'].append(row)
        replayed.append(new)
        save()
        print(f"Replayed {len(replayed)}/{len(archive['cases'])}: "
              f"{old['condition']} {old['shape']} {old['seed']} matches={row['matches']}", flush=True)

    report['gates'] = gates(replayed, aggregate(replayed))
    report['gates_match'] = report['gates'] == archive['gates']
    previous_revision = json.loads((ROOT / 'research/data/rule_revision_v0_1.json').read_text())
    current_revision = run_revision()
    report['rule_revision_matches'] = current_revision == previous_revision
    report['rule_revision_sha256'] = digest(current_revision)
    report['complete'] = True
    report['compatible'] = (all(c['matches'] for c in report['cases']) and
                            report['gates_match'] and report['rule_revision_matches'])
    save()
    if not report['compatible']:
        raise SystemExit('Behavior changed; inspect the recorded differences.')
    print('Both archived campaigns reproduced exactly, excluding performance measurements.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    replay(parser.parse_args().output)
