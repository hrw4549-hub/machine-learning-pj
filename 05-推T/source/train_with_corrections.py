"""Train ACT on public train_166 plus a frozen set of accepted human corrections."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from pusht_act import (ACTModel, PushTDataset, ROOT, LIFT, config_for, losses,
                       open_data, plot_training, seed_all, validate)
from correction_data import (HumanCorrectionDataset, fit_combined_stats,
                             load_snapshot, sha256, write_json)


def mixed_batch(public, human, count, probability, generator):
    choose_human = torch.rand(count, generator=generator) < probability
    public_ids = torch.randint(len(public), (count,), generator=generator)
    human_ids = torch.randint(len(human), (count,), generator=generator)
    samples = [human[int(human_ids[i])] if choose_human[i] else public[int(public_ids[i])]
               for i in range(count)]
    return default_collate(samples), int(choose_human.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=50000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--chunk-size', type=int, default=20)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--correction-fraction', type=float, default=.2)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check-data-only', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.chunk_size, args.eval_every) < 1 or not 0 < args.correction_fraction < 1:
        parser.error('Counts must be positive and correction-fraction strictly between 0 and 1')
    # Fail before any training if the user has not supplied accepted human data.
    corrections = load_snapshot(args.snapshot)
    z, manifest = open_data()
    ids, valid_ids, test_ids = [manifest['splits'][key] for key in ['train_all', 'valid', 'test']]
    assert len(ids) == 166 and not (set(ids) & (set(valid_ids) | set(test_ids)))
    assert not set(valid_ids) & set(test_ids)
    if sha256(ROOT / 'data/pusht.zip') != manifest['archive_sha256']:
        raise ValueError('Public data archive changed')
    stats = fit_combined_stats(z, ids, corrections)
    public = PushTDataset(z, ids, stats, args.chunk_size)
    human = HumanCorrectionDataset(corrections, stats, args.chunk_size)
    validation = PushTDataset(z, valid_ids, stats, args.chunk_size)
    dataset_summary = {'public_episodes': len(ids), 'public_frames': len(public),
                       'human_episodes': len(corrections), 'human_frames': len(human),
                       'validation_episodes': len(valid_ids), 'held_out_episodes': len(test_ids),
                       'correction_fraction': args.correction_fraction, 'snapshot_sha256': sha256(args.snapshot)}
    print(json.dumps(dataset_summary), flush=True)
    if args.check_data_only:
        return
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    args.split, args.no_pretrained = 'train_all_with_human', False
    config = config_for(args)
    config.update(name='pusht_act_small_human_corrected', correction_fraction=args.correction_fraction,
                  correction_snapshot=str(args.snapshot.resolve()), snapshot_sha256=sha256(args.snapshot))
    source_hashes = {str(path.relative_to(ROOT.parent)): sha256(path) for path in [
        Path(__file__).resolve(), ROOT / 'correction_data.py', ROOT / 'pusht_act.py',
        ROOT.parent / 'local_runtime.py', LIFT / 'src/model.py']}
    output = args.output.resolve()
    previous = None
    if args.resume:
        if args.resume.resolve() != output / 'last.pt':
            raise ValueError('Resume only this run\'s last.pt')
        previous = torch.load(args.resume, map_location='cpu', weights_only=False)
        for key, value in config.items():
            if key not in ('steps', 'eval_every') and value != previous['config'][key]:
                raise ValueError(f'Changed resume configuration: {key}')
        if previous['stats'] != stats or previous['source_hashes'] != source_hashes:
            raise ValueError('Source or training data changed')
        if args.steps <= previous['step']:
            raise ValueError('Resume target must exceed saved step')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite a training run')
    output.mkdir(parents=True, exist_ok=True)
    model = ACTModel(dict(config, pretrained_backbone=previous is None)).to(device)
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad]},
        {'params': [p for n, p in model.named_parameters() if 'backbone' in n and p.requires_grad], 'lr':config['lr_backbone']}
    ], lr=config['lr'], weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(args.seed + 1)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    best, history, start_step, previous_seconds, human_seen = float('inf'), [], 0, 0., 0
    if previous:
        model.load_state_dict(previous['model'], strict=True)
        optimizer.load_state_dict(previous['optimizer'])
        generator.set_state(previous['sampler_rng'])
        torch.set_rng_state(previous['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(previous['cuda_rng'])
        random.setstate(previous['python_rng'])
        np.random.set_state(previous['numpy_rng'])
        best, history, start_step = previous['best_val'], previous['history'], previous['step']
        previous_seconds, human_seen = previous['elapsed_seconds'], previous['human_samples_seen']
    write_json(output / 'config.json', config)
    write_json(output / 'stats.json', stats)
    write_json(output / 'data_manifest.json', {**dataset_summary, 'public_source': manifest})
    write_json(output / 'correction_snapshot.json', json.loads(args.snapshot.read_text(encoding='utf-8')))
    write_json(output / 'runtime.json', {'python': sys.executable, 'command': sys.argv,
        'source_hashes': source_hashes, 'amp_effective': amp, 'device': str(device),
        'packages': {n: importlib.metadata.version(n) for n in ['torch','torchvision','numpy','gym-pusht']}})
    with (output / 'pip_freeze.txt').open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
    if not history:
        history.append({'step': 0, **validate(model, validation, args.batch_size, device)})
    begun, totals, count = time.perf_counter(), np.zeros(3), 0
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        batch, sampled_human = mixed_batch(public, human, args.batch_size, args.correction_fraction, generator)
        human_seen += sampled_human
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss, l1, kl = losses(model(batch['state'], batch['images'], batch['actions'], batch['is_pad']), batch, config['kl_weight'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals += [loss.item(), l1.item(), kl.item()]
        count += 1
        if step % args.eval_every == 0 or step == args.steps:
            row = {'step': step, 'train_loss': totals[0]/count, 'train_l1': totals[1]/count,
                   'train_kl': totals[2]/count, **validate(model, validation, args.batch_size, device),
                   'elapsed_seconds': previous_seconds + time.perf_counter() - begun}
            history.append(row)
            improved = row['val_prior_l1'] < best
            best = min(best, row['val_prior_l1'])
            checkpoint = {'model': model.state_dict(), 'config': config, 'stats': stats, 'step': step,
                          'source_hashes': source_hashes, 'source_sha256': manifest['archive_sha256']}
            if improved:
                temporary = output / 'best.pt.tmp'
                torch.save(checkpoint, temporary)
                temporary.replace(output / 'best.pt')
            temporary = output / 'last.pt.tmp'
            torch.save({**checkpoint, 'optimizer': optimizer.state_dict(), 'sampler_rng': generator.get_state(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'best_val':best,
                'history':history, 'elapsed_seconds':row['elapsed_seconds'], 'human_samples_seen':human_seen}, temporary)
            temporary.replace(output / 'last.pt')
            write_json(output / 'metrics.json', history)
            print(json.dumps({**row, 'human_samples_seen': human_seen}), flush=True)
            totals, count = np.zeros(3), 0
    write_json(output / 'summary.json', {'complete':True, 'steps':args.steps, 'best_val_prior_l1':best,
        'human_samples_seen':human_seen, 'elapsed_seconds':previous_seconds + time.perf_counter()-begun,
        'note':'No model-generated actions used as human training targets. Offline loss is not task success.'})
    plot_training(output)


if __name__ == '__main__':
    main()
