"""Run the fixed Task 4 protocol against an unmodified Task 3 handoff.

python run_reproduction.py --project PATH_TO_pj7_task3 --output NEW_DIRECTORY
Run with the handoff-compatible Python 3.9 environment, not system Python.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    project, out = args.project.resolve(), args.output.resolve()
    if out.exists() and not args.resume:
        raise FileExistsError('Use a new output directory or explicitly --resume')
    out.mkdir(parents=True, exist_ok=True)
    registry_path = project / 'optimization/run_registry.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    deployment = json.loads((project / 'package/deployment.json').read_text(encoding='utf-8'))['model']['chosen']['checkpoint']
    raw = 'inputs/lift_data/data/raw/low_dim_v15.hdf5'
    valid = 'optimization/data/splits/valid.txt'
    test = 'optimization/data/splits/test.txt'
    common = ['--device', 'cuda', '--seed', '42', '--horizon', '400', '--height-margin', '0.04', '--hold-seconds', '1']
    jobs = []

    def add(name, script, flags, kind, demos, seed, execution, reference=None):
        jobs.append(dict(id=name, script=script, flags=flags, kind=kind, demos=demos,
                         train_seed=seed, execution_horizon=execution, reference=reference))

    add('smoke_valid2', 'scripts/evaluate.py', ['--checkpoint', deployment, '--dataset', raw,
        '--split-file', valid, '--episodes', '2', '--execution-horizon', '1', '--video'] + common,
        'smoke', 50, 33, 1)
    if not args.smoke_only:
        for r in registry['runs']:
            if r['method'] != 'baseline' or r['demos'] not in [20, 50]:
                continue
            checkpoint = project / r['checkpoint']
            if digest(checkpoint) != r['checkpoint_sha256']:
                raise RuntimeError('Registry checkpoint mismatch: ' + r['checkpoint'])
            add('holdout60_train%d_seed%d' % (r['demos'], r['seed']), 'scripts/evaluate.py',
                ['--checkpoint', r['checkpoint'], '--dataset', raw, '--split-file', test,
                 '--execution-horizon', '1', '--video'] + common + r['policy_flags'],
                'data_size', r['demos'], r['seed'], 1, r['evals']['newholdout60'])
        for k in [1, 5, 10]:
            add('valid20_exec%d_seed33' % k, 'scripts/evaluate.py',
                ['--checkpoint', deployment, '--dataset', raw, '--split-file', valid,
                 '--execution-horizon', str(k), '--video'] + common,
                'execution_ablation', 50, 33, k)
        r = next(r for r in registry['runs'] if r['demos'] == 50 and r['seed'] == 33 and r['method'] == 'baseline')
        add('random200_train50_seed33', 'scripts/evaluate_randomized.py',
            ['--checkpoint', deployment, '--initial-states-file', 'optimization/random_holdout/manifest.json',
             '--device', 'cuda', '--seed', '42', '--episodes', '0', '--video', '3', '--execution-horizon', '1'],
            'random_initial_states', 50, 33, 1, r['evals']['random200'])

    frozen = dict(protocol='Task4 reproduction 2026-11-15', selection='handoff-frozen, no reselection',
                  registry_sha256=digest(registry_path), jobs=jobs)
    plan_path = out / 'plan.json'
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding='utf-8'))
        if previous != frozen:
            raise RuntimeError('Existing plan differs; choose a new root')
    else:
        write(plan_path, frozen)
    source_hashes = {str(p.relative_to(project)): digest(p) for p in
                     [project / 'scripts/evaluate.py', project / 'scripts/evaluate_randomized.py',
                      project / 'src/policy.py', project / 'src/model.py']}
    source_path = out / 'execution_sources.json'
    if source_path.exists() and json.loads(source_path.read_text(encoding='utf-8')) != source_hashes:
        raise RuntimeError('Execution sources changed since the plan began')
    if not source_path.exists():
        write(source_path, source_hashes)
    status_path = out / 'status.json'
    status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {'attempts': []}
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    for job in jobs:
        old = [r for r in status['attempts'] if r['job'] == job['id']]
        if old and old[-1].get('returncode') == 0:
            s = json.loads((Path(old[-1]['output']) / 'summary.json').read_text(encoding='utf-8'))
            if s.get('complete'):
                continue
        attempt = len(old) + 1
        target = out / (job['id'] if attempt == 1 else job['id'] + '_attempt%d' % attempt)
        command = [sys.executable, str(project / job['script'])] + job['flags'] + ['--output', str(target)]
        record = dict(job=job['id'], attempt=attempt, output=str(target), command=command,
                      start_utc=datetime.now(timezone.utc).isoformat())
        status['attempts'].append(record)
        status['active'] = job['id']
        write(status_path, status)
        print('START ' + job['id'], flush=True)
        with (out / (job['id'] + '_attempt%d.log' % attempt)).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=str(project), env=env, stdout=log, stderr=subprocess.STDOUT)
        record.update(returncode=result.returncode, end_utc=datetime.now(timezone.utc).isoformat())
        status['active'] = None
        write(status_path, status)
        if result.returncode:
            raise RuntimeError('Job failed, records preserved: ' + job['id'])
        summary = json.loads((target / 'summary.json').read_text(encoding='utf-8'))
        if not summary.get('complete') or summary['planned_episodes'] != summary['executed_episodes']:
            raise RuntimeError('Incomplete output: ' + job['id'])
        print('DONE %s %d/%d %.1fs' % (job['id'], summary['successes'],
              summary['executed_episodes'], summary['wall_seconds']), flush=True)
    status['complete'] = True
    write(status_path, status)
    print('ALL JOBS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
