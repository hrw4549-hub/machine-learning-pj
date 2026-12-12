"""Verify selected checkpoint metadata and independently refit train-only stats."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    root=args.project.resolve()
    registry=json.loads((root/'optimization/run_registry.json').read_text(encoding='utf-8'))
    splits=json.loads((root/'optimization/data/splits/manifest.json').read_text(encoding='utf-8'))['splits']
    expected={}
    with h5py.File(root/'inputs/lift_data/data/raw/low_dim_v15.hdf5','r') as data:
        for demos in [20,50]:
            states=[];actions=[]
            for identity in splits['train_%d'%demos]:
                d=data['data'][identity]
                states.append(np.concatenate([np.asarray(d['obs'][k],dtype=np.float32) for k in ['robot0_joint_pos','robot0_gripper_qpos']],axis=1))
                actions.append(np.asarray(d['actions'],dtype=np.float32))
            result={}
            for key,values in [('state',states),('action',actions)]:
                x=np.concatenate(values).astype(np.float64)
                result[key+'_mean']=x.mean(axis=0)
                result[key+'_std']=np.maximum(x.std(axis=0),0.01)
            expected[demos]=result
    reports=[]
    for r in registry['runs']:
        if r['demos'] not in [20,50] or r['method']!='baseline':continue
        # User-supplied, manifest-verified local checkpoint, not a remote pickle.
        path=root/r['checkpoint']
        saved=torch.load(path,map_location='cpu',weights_only=False)
        c,s=saved['config'],saved['stats']
        errors={key:float(np.max(np.abs(np.asarray(s[key])-value))) for key,value in expected[r['demos']].items()}
        ids_correct=s['train_demos']==splits['train_%d'%r['demos']]
        dims_correct=c['state_dim']==9 and c['action_dim']==7 and c['chunk_size']==20
        camera_correct=c['camera_names']==['agentview','robot0_eye_in_hand'] and c['image_size']==128
        state_order_correct=c['state_keys']==['robot0_joint_pos','robot0_gripper_qpos'] and s['state_keys']==c['state_keys']
        passed=ids_correct and dims_correct and camera_correct and state_order_correct and max(errors.values())<=1e-12
        reports.append(dict(checkpoint=r['checkpoint'],demos=r['demos'],seed=r['seed'],passed=passed,
            train_ids_correct=ids_correct,dimensions_correct=dims_correct,cameras_correct=camera_correct,
            state_order_correct=state_order_correct,normalization_max_abs_errors=errors))
        del saved
    report=dict(passed=len(reports)==10 and all(r['passed'] for r in reports),checkpoints=reports,
                scope='CPU-only audit; no rollout or training. Refit stats from each declared training subset only.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=report['passed'],checkpoints=len(reports))))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
