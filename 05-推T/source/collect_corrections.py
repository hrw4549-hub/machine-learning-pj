"""Watch ACT, press C to take over with the mouse, then save real human corrections."""
import argparse
from pathlib import Path
import json
import time

import cv2
import numpy as np

from pusht_act import ACTPolicy, new_env, seed_all
from correction_data import save_recording, quality, sha256, COLLECTION_SEED_MIN, COLLECTION_SEED_MAX

ROOT = Path(__file__).resolve().parent
TOP, SIZE = 138, 640
TITLE = 'PushT ACT - HUMAN CORRECTION RECORDER - C: takeover | S: save | N: next | Esc: exit'


def arrays_from_records(records):
    return {key: np.asarray([r[key] for r in records], dtype=dtype) for key, dtype in [
        ('images', np.uint8), ('agent_pos', np.float32), ('actions', np.float32),
        ('human', np.bool_), ('coverage_after', np.float64), ('state_after', np.float64)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--execution-horizon', type=int)
    parser.add_argument('--start-seed', type=int, default=COLLECTION_SEED_MIN)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/human_corrections')
    args = parser.parse_args()
    if not COLLECTION_SEED_MIN <= args.start_seed <= COLLECTION_SEED_MAX:
        parser.error('Human collection uses new scenes 300000..399999, not development/final test scenes')
    deployment = json.loads((ROOT / 'current_policy.json').read_text(encoding='utf-8'))
    checkpoint = (args.checkpoint or ROOT / deployment['checkpoint']).resolve()
    horizon = args.execution_horizon or deployment['execution_horizon']
    fingerprint = sha256(checkpoint)
    seed_all(42)
    policy = ACTPolicy(checkpoint, device='cuda', execution_horizon=horizon)
    env = new_env()
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    human, paused, saved = False, False, False
    target = np.array([256., 256.], dtype=np.float32)

    def mouse(event, x, y, flags, userdata):
        nonlocal target
        if human and 0 <= x < SIZE and TOP <= y < TOP + SIZE:
            target = np.clip(np.array([x, y - TOP], dtype=np.float32) * (512 / SIZE), 0, 512)

    cv2.setMouseCallback(TITLE, mouse)
    seed, records, reset, human_success_streak = args.start_seed, [], True, 0
    feedback = 'Watch ACT. Press C when you want to correct it.'

    def save(accepted, reason):
        nonlocal saved, feedback
        if saved or not records or not any(r['human'] for r in records):
            return None
        arrays = arrays_from_records(records)
        eligible = quality(arrays)['eligible']
        accepted = bool(accepted and eligible)
        meta = {'human_interface': 'cv2_mouse_takeover', 'scene_seed': seed,
                'source_checkpoint': str(checkpoint), 'source_checkpoint_sha256': fingerprint,
                'policy_execution_horizon': horizon, 'initial_state': initial_state,
                'save_reason': reason, 'control_hz': 10}
        path = save_recording(args.output, arrays, meta, accept=accepted)
        saved = True
        feedback = 'ACCEPTED for training. Press N for next scene.' if accepted else 'DRAFT saved; excluded from training. Press N to retry.'
        print(json.dumps({'saved': str(path), 'accepted': accepted, 'quality': quality(arrays)}), flush=True)
        return path

    print(f'Recorder ready; policy={checkpoint}; collection starts at seed {seed}', flush=True)
    try:
        while True:
            began = time.monotonic()
            if reset:
                if seed > COLLECTION_SEED_MAX:
                    break
                obs, info = env.reset(seed=seed)
                policy.reset()
                initial_state = {'agent_pos': np.asarray(info['pos_agent']).tolist(),
                                 'block_pose': np.asarray(info['block_pose']).tolist()}
                target = obs['agent_pos'].astype(np.float32).copy()
                records, human, paused, saved, reset = [], False, False, False, False
                human_success_streak = 0
                feedback = 'Watch ACT. C: take over; then move mouse in the scene.'
            elif not paused and not saved:
                action = target.copy() if human else policy.select_action(
                    {'agent_pos': obs['agent_pos'], 'overhead_image': obs['pixels']})
                before = {'images': obs['pixels'].copy(), 'agent_pos': obs['agent_pos'].copy(),
                          'actions': action.copy(), 'human': human}
                obs, _, _, _, info = env.step(action)
                before.update(coverage_after=float(info['coverage']),
                              state_after=np.r_[info['pos_agent'], info['block_pose']])
                records.append(before)
                human_success_streak = human_success_streak + 1 if human and info['coverage'] >= .95 else 0
                if human_success_streak >= 10:
                    paused = True
                    feedback = '95% held for 10 HUMAN steps. Press S to accept/save.'
                elif len(records) >= (900 if human else 300):
                    paused = True
                    feedback = 'Paused at limit. C: take over; Space: resume; N: new scene.'
            coverage = float(env._get_coverage())
            human_steps = sum(r['human'] for r in records)
            streak = human_success_streak
            screen = np.full((TOP + SIZE + 76, SIZE, 3), (35, 30, 25), dtype=np.uint8)
            screen[TOP:TOP + SIZE] = cv2.resize(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (SIZE, SIZE))
            labels = [f'ACT CORRECTION | {"HUMAN MOUSE" if human else "AUTO POLICY"} | {"PAUSED" if paused else "RUNNING"}',
                      f'Seed {seed} | Step {len(records)} | Human frames {human_steps}',
                      f'Coverage {coverage:.1%} | Human success hold {streak}/10',
                      'C takeover | S save | N next | Space pause | Esc exit']
            for i, label in enumerate(labels):
                cv2.putText(screen, label, (10, 27 + 30*i), cv2.FONT_HERSHEY_SIMPLEX, .57,
                            (130, 240, 170) if human else (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(screen, feedback, (10, TOP + SIZE + 28), cv2.FONT_HERSHEY_SIMPLEX, .48,
                        (220, 225, 235), 1, cv2.LINE_AA)
            cv2.putText(screen, 'Only accepted HUMAN frames enter training. Drafts are excluded.',
                        (10, TOP + SIZE + 57), cv2.FONT_HERSHEY_SIMPLEX, .45, (180, 195, 210), 1, cv2.LINE_AA)
            cv2.imshow(TITLE, screen)
            key = cv2.waitKey(max(1, int((.1 - (time.monotonic() - began)) * 1000))) & 0xff
            if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                save(False, 'exit_without_acceptance')
                break
            if key in (ord('c'), ord('C')) and not human and not saved:
                human, paused = True, False
                target = obs['agent_pos'].astype(np.float32).copy()
                policy.reset()
                feedback = 'HUMAN control: move mouse in scene. Hold goal, then press S.'
            elif key == ord(' ') and not saved:
                paused = not paused
            elif key in (ord('s'), ord('S')):
                if not human_steps:
                    feedback = 'No HUMAN frames yet. C: take over first.'
                else:
                    save(True, 'user_pressed_save')
                    paused = True
            elif key in (ord('n'), ord('N')):
                save(False, 'next_without_acceptance')
                seed, reset = seed + 1, True
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
