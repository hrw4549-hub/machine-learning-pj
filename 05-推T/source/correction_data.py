"""Validated human-takeover data, separate from the immutable public dataset.

Policy actions stay in the audit record but are NEVER training targets here.
Only successful, contiguous human-controlled suffixes can enter accepted data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

SCHEMA = 'pusht_human_correction_v1'
COLLECTION_SEED_MIN, COLLECTION_SEED_MAX = 300000, 399999


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def validate_arrays(arrays):
    required = {'images', 'agent_pos', 'actions', 'human', 'coverage_after', 'state_after'}
    if set(arrays) != required:
        raise ValueError(f'Unexpected array schema: {set(arrays)}')
    n = len(arrays['actions'])
    if n < 1:
        raise ValueError('Empty recording')
    shapes = {'images': (n, 96, 96, 3), 'agent_pos': (n, 2), 'actions': (n, 2),
              'human': (n,), 'coverage_after': (n,), 'state_after': (n, 5)}
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f'{key}: expected {shape}, got {arrays[key].shape}')
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'Non-finite {key}')
    if arrays['images'].dtype != np.uint8 or arrays['human'].dtype != np.bool_:
        raise ValueError('Images must be uint8; human flags must be bool')
    if np.any(arrays['actions'] < 0) or np.any(arrays['actions'] > 512):
        raise ValueError('Actions must be absolute target coordinates in [0,512]')
    if np.any(arrays['coverage_after'] < 0) or np.any(arrays['coverage_after'] > 1.000001):
        raise ValueError('Coverage outside [0,1]')
    human_indices = np.flatnonzero(arrays['human'])
    if len(human_indices) and not np.all(arrays['human'][human_indices[0]:]):
        raise ValueError('Only one policy-to-human transition is allowed per recording')


def quality(arrays):
    validate_arrays(arrays)
    human = arrays['human']
    streak = 0
    for controlled, coverage in zip(human, arrays['coverage_after']):
        streak = streak + 1 if controlled and coverage >= .95 else 0
    return {'human_steps': int(human.sum()), 'policy_steps': int((~human).sum()),
            'final_human_success_streak': streak,
            'eligible': bool(human.sum() >= 10 and streak >= 10),
            'threshold': .95, 'hold_steps': 10}


def save_recording(root, arrays, metadata, accept=False):
    root = Path(root).resolve()
    q = quality(arrays)
    if metadata.get('human_interface') != 'cv2_mouse_takeover':
        raise ValueError('A recording must identify its actual human interface')
    seed = int(metadata['scene_seed'])
    if not COLLECTION_SEED_MIN <= seed <= COLLECTION_SEED_MAX:
        raise ValueError('Use the reserved collection seed range 300000..399999, not evaluation scenes')
    if accept and not q['eligible']:
        raise ValueError('Acceptance requires a >=10-step human suffix ending in >=10 successful human steps')
    folder = root / ('accepted' if accept else 'drafts')
    folder.mkdir(parents=True, exist_ok=True)
    identifier = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:10]
    data_path = folder / f'{identifier}.npz'
    temporary = data_path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(data_path)
    record = {**metadata, 'schema': SCHEMA, 'id': identifier,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'accepted': bool(accept), 'quality': q,
              'npz_file': data_path.name, 'npz_sha256': sha256(data_path),
              'timing': 'images[t], agent_pos[t] and actions[t] are BEFORE env.step; coverage/state_after are AFTER env.step',
              'training_filter': 'Use only human==true; policy prefix is audit-only'}
    record_path = data_path.with_suffix('.json')
    write_json(record_path, record)
    return record_path


@dataclass
class HumanEpisode:
    identifier: str
    images: np.ndarray
    state: np.ndarray
    actions: np.ndarray
    metadata_path: Path


def load_accepted(path):
    path = Path(path).resolve()
    meta = json.loads(path.read_text(encoding='utf-8'))
    if meta.get('schema') != SCHEMA or meta.get('accepted') is not True:
        raise ValueError(f'Not an accepted correction: {path}')
    if meta.get('human_interface') != 'cv2_mouse_takeover':
        raise ValueError('No human controller provenance')
    if not COLLECTION_SEED_MIN <= int(meta['scene_seed']) <= COLLECTION_SEED_MAX:
        raise ValueError('Evaluation scene cannot become training correction')
    data_path = (path.parent / meta['npz_file']).resolve()
    if data_path.parent != path.parent or data_path.suffix != '.npz':
        raise ValueError('Unsafe correction data path')
    if sha256(data_path) != meta['npz_sha256']:
        raise ValueError('Correction data changed after recording')
    with np.load(data_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    q = quality(arrays)
    if not q['eligible'] or q != meta['quality']:
        raise ValueError('Correction quality metadata disagrees with the recording')
    mask = arrays['human']
    return HumanEpisode(meta['id'], arrays['images'][mask], arrays['agent_pos'][mask].astype(np.float32),
                        arrays['actions'][mask].astype(np.float32), path)


def freeze_accepted(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new snapshot path; a frozen training set must not change')
    paths = sorted((root / 'accepted').glob('*.json'))
    if not paths:
        raise ValueError('No accepted HUMAN corrections. Record them first; do not substitute generated examples.')
    entries = []
    for path in paths:
        episode = load_accepted(path)
        entries.append({'metadata_path': str(path), 'metadata_sha256': sha256(path),
                        'id': episode.identifier, 'human_steps': len(episode.actions)})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'schema': SCHEMA, 'correction_root': str(root), 'episodes': entries,
                        'human_steps': sum(e['human_steps'] for e in entries)})
    return output


def load_snapshot(path):
    frozen = json.loads(Path(path).read_text(encoding='utf-8'))
    if frozen.get('schema') != SCHEMA or not frozen.get('episodes'):
        raise ValueError('Invalid or empty correction snapshot')
    root = Path(frozen['correction_root']).resolve() / 'accepted'
    result = []
    for entry in frozen['episodes']:
        metadata = Path(entry['metadata_path']).resolve()
        if metadata.parent != root or sha256(metadata) != entry['metadata_sha256']:
            raise ValueError('Frozen correction metadata changed or is outside its accepted directory')
        episode = load_accepted(metadata)
        if episode.identifier != entry['id'] or len(episode.actions) != entry['human_steps']:
            raise ValueError('Snapshot episode mismatch')
        result.append(episode)
    return result


def fit_combined_stats(z, ids, corrections):
    ends = np.r_[0, z['meta/episode_ends'][:]].astype(int)
    result = {'train_episode_ids': list(ids), 'state_keys': ['agent_pos'],
              'correction_episode_ids': [e.identifier for e in corrections],
              'stats_source': 'public training split and accepted human actions only'}
    for name, key in [('state', 'state'), ('action', 'action')]:
        values = [z[f'data/{key}'][ends[i]:ends[i + 1], :2] for i in ids]
        values += [e.state if name == 'state' else e.actions for e in corrections]
        values = np.concatenate(values).astype(np.float64)
        result[name + '_mean'] = values.mean(0).tolist()
        result[name + '_std'] = np.maximum(values.std(0), .01).tolist()
    return result


class HumanCorrectionDataset:
    def __init__(self, episodes, stats, chunk):
        self.episodes, self.chunk = episodes, chunk
        self.offsets = np.r_[0, np.cumsum([len(e.actions) for e in episodes])]
        self.stats = {k: np.asarray(stats[k], dtype=np.float32)
                      for k in ['state_mean', 'state_std', 'action_mean', 'action_std']}

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep_index = int(np.searchsorted(self.offsets, index, side='right') - 1)
        episode = self.episodes[ep_index]
        t = index - int(self.offsets[ep_index])
        count = min(self.chunk, len(episode.actions) - t)
        targets = np.zeros((self.chunk, 2), dtype=np.float32)
        targets[:count] = (episode.actions[t:t + count] - self.stats['action_mean']) / self.stats['action_std']
        return {'state': (episode.state[t] - self.stats['state_mean']) / self.stats['state_std'],
                'images': episode.images[t].transpose(2, 0, 1)[None].astype(np.float32) / 255,
                'actions': targets, 'is_pad': np.arange(self.chunk) >= count}
