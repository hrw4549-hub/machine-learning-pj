"""Independently verify merged handoff files and archived episode metrics."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def check_episodes(directory):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    episodes = json.loads((directory / 'episodes.json').read_text(encoding='utf-8'))
    protocol = json.loads((directory / 'protocol.json').read_text(encoding='utf-8'))
    traces = collections.defaultdict(list)
    with (directory / 'trajectory.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            traces[r['episode']].append(r)
    errors = []
    criterion = protocol.get('success_protocol', protocol)
    if (criterion.get('height_margin_m') != 0.04 or criterion.get('hold_steps') != 20
            or criterion.get('horizon') != 400):
        errors.append('protocol differs from 4cm / 20 steps / horizon400')
    successful = []
    for e in episodes:
        streak, maximum, first, completion = 0, 0, None, None
        for t in traces[e['episode']]:
            above = t['height_above_table_m'] > 0.04
            streak = streak + 1 if above else 0
            maximum = max(maximum, streak)
            if above and first is None:
                first = t['step']
            if streak >= 20 and completion is None:
                completion = t['step']
        if ((e['status'] == 'success') != (completion is not None)
                or e.get('completion_steps') != completion
                or e.get('first_height_success_step') != first
                or e.get('max_consecutive_success_steps') != maximum):
            errors.append('trajectory-derived metrics: episode %s' % e['episode'])
        if e['status'] == 'success':
            successful.append(e['completion_steps'])
    if not summary['complete'] or summary['planned_episodes'] != len(episodes):
        errors.append('incomplete summary')
    if summary['successes'] != len(successful) or summary['success_rate'] != len(successful)/len(episodes):
        errors.append('summary successes')
    if successful and abs(summary['completion_steps_mean_success_only'] - sum(successful)/len(successful)) > 1e-9:
        errors.append('summary completion steps')
    if not successful and summary.get('completion_steps_mean_success_only') is not None:
        errors.append('no-success completion mean must be null')
    return {'directory':str(directory), 'episodes':len(episodes), 'successes':len(successful),
            'trajectory_steps':sum(map(len,traces.values())), 'errors':errors,
            'protocol_sha256':sha(directory/'protocol.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    root = args.project.resolve()
    manifest = json.loads((root.parent/'handoff_files.json').read_text(encoding='utf-8'))
    file_errors=[]
    for e in manifest['files']:
        path = (root.parent/e['path']).resolve()
        if root.parent not in path.parents:
            raise ValueError('Unsafe path')
        if not path.is_file() or path.stat().st_size != e['bytes'] or sha(path) != e['sha256']:
            file_errors.append(e['path'])
    registry=json.loads((root/'optimization/run_registry.json').read_text(encoding='utf-8'))
    checked=[]
    for r in registry['runs']:
        for directory in r['evals'].values():
            checked.append(check_episodes(root/directory))
    splits=json.loads((root/'optimization/data/splits/manifest.json').read_text(encoding='utf-8'))['splits']
    sets={k:set(v) for k,v in splits.items()}
    overlap={a+'__'+b:sorted(sets[a]&sets[b]) for a,b in
             [('train_100','valid'),('train_100','test'),('valid','test')]}
    nested=sets['train_20']<=sets['train_50']<=sets['train_100']
    passed=(not file_errors and not any(r['errors'] for r in checked)
            and not any(overlap.values()) and nested)
    report=dict(passed=passed, file_count=len(manifest['files']),file_errors=file_errors,
                archived_evaluations=checked, archived_episode_count=sum(r['episodes'] for r in checked),
                split_counts={k:len(v) for k,v in sets.items()}, split_overlap=overlap,
                nested_20_50_100=nested,
                scope='Independent file/trajectory/metric audit; not new simulation rollouts')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='archived_evaluations'},ensure_ascii=False,indent=2))
    if not passed:
        raise SystemExit(1)


if __name__=='__main__':
    main()
