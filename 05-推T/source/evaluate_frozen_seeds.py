"""Evaluate ACT on an explicit, pre-frozen seed list without editing the legacy runner."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pusht_act import ACTPolicy, new_env, seed_all, sustained_metrics, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds-file', type=Path, required=True)
    parser.add_argument('--execution-horizon', type=int, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    specification = json.loads(args.seeds_file.read_text(encoding='utf-8'))
    seeds = specification['seeds']
    if not seeds or len(seeds) != len(set(seeds)) or any(not isinstance(s,int) for s in seeds):
        raise ValueError('Seed list must be nonempty, unique integers')
    args.output.mkdir(parents=True, exist_ok=False)
    seed_all(42)
    policy = ACTPolicy(args.checkpoint, device=args.device, execution_horizon=args.execution_horizon)
    env = new_env()
    protocol = {'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':sha256(args.checkpoint),
                'seeds_file':str(args.seeds_file.resolve()),'seeds_file_sha256':sha256(args.seeds_file),
                'seeds':seeds,'execution_horizon':args.execution_horizon,'coverage_threshold':.95,
                'hold_steps':10,'horizon':300,'control_hz':10,'initial_states':[],
                'purpose':specification.get('purpose'), 'runner_sha256':sha256(__file__),
                'packages':{n:importlib.metadata.version(n) for n in ['gym-pusht','gymnasium','pymunk','torch']}}
    write_json(args.output/'protocol.json', protocol)
    rows, writer = [], None
    begun = time.perf_counter()
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            policy.reset()
            protocol['initial_states'].append({'seed':seed,'agent_pos':info['pos_agent'].tolist(),
                                               'block_pose':info['block_pose'].tolist()})
            write_json(args.output/'protocol.json',protocol)
            if args.video:
                writer = cv2.VideoWriter(str(args.output/f'{seed}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(384,384))
                if not writer.isOpened():
                    raise RuntimeError('Video encoder unavailable')
                writer.write(cv2.cvtColor(env.render(),cv2.COLOR_RGB2BGR))
            trace, streak = [], 0
            for step in range(1,301):
                action = policy.select_action({'agent_pos':obs['agent_pos'],'overhead_image':obs['pixels']})
                obs, _, _, _, info = env.step(action)
                coverage = float(info['coverage'])
                if not np.isfinite(coverage) or not np.isfinite(action).all():
                    raise FloatingPointError('Non-finite action or coverage')
                streak = streak+1 if coverage >= .95 else 0
                trace.append({'step':step,'coverage':coverage,'action':action.tolist(),'streak':streak})
                if writer:
                    writer.write(cv2.cvtColor(env.render(),cv2.COLOR_RGB2BGR))
                if streak >= 10:
                    break
            metrics = sustained_metrics([t['coverage'] for t in trace],.95,10)
            row = {'seed':seed,'steps':len(trace),**metrics,
                   'status':'success' if metrics['success'] else 'timeout',
                   'failure_category':None if metrics['success'] else (
                       'threshold_reached_but_not_held' if metrics['max_coverage']>=.95 else 'threshold_never_reached')}
            rows.append(row)
            write_json(args.output/f'trajectory_{seed}.json',trace)
            write_json(args.output/'episodes.json',rows)
            print(json.dumps(row),flush=True)
            if writer:
                writer.release()
                writer = None
    finally:
        if writer:
            writer.release()
        env.close()
        complete = len(rows)==len(seeds)
        success_steps = [r['completion_steps'] for r in rows if r['success']]
        write_json(args.output/'summary.json',{'complete':complete,'episodes':len(rows),'planned_episodes':len(seeds),
            'successes':len(success_steps),'sustained_success_rate':len(success_steps)/len(rows) if complete else None,
            'mean_max_coverage':float(np.mean([r['max_coverage'] for r in rows])) if rows else None,
            'mean_final_coverage':float(np.mean([r['final_coverage'] for r in rows])) if rows else None,
            'mean_completion_steps_success_only':float(np.mean(success_steps)) if success_steps else None,
            'elapsed_seconds':time.perf_counter()-begun})


if __name__ == '__main__':
    main()
