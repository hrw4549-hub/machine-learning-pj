"""Restore validation demo_0 and compare live camera pixels with training convention."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    root=args.project.resolve()
    sys.path.insert(0,str(root/'scripts'))
    os.environ['MUJOCO_GL']='glfw' if os.name=='nt' else 'egl'
    import robosuite as suite
    from PIL import Image
    from evaluate import decode,reset_to_demo
    args.output.mkdir(parents=True,exist_ok=False)
    cameras=['agentview','robot0_eye_in_hand']
    keys=['robot0_joint_pos','robot0_gripper_qpos']
    env=None
    report={'purpose':'validation image alignment diagnostic; no policy rollout','demo':'demo_0','cameras':{}}
    try:
        with h5py.File(root/'inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5','r') as f:
            metadata=json.loads(decode(f['data'].attrs['env_args']))
            kw=metadata['env_kwargs']
            kw.update(has_renderer=False,has_offscreen_renderer=True,use_camera_obs=False,
                      camera_names=cameras,camera_heights=128,camera_widths=128,camera_depths=False,horizon=400,ignore_done=True)
            env=suite.make(env_name=metadata['env_name'],**kw)
            obs,errors=reset_to_demo(env,f['data/demo_0'],keys,cameras,128)
            report['reset_errors']=errors
            for camera in cameras:
                expected=f['data/demo_0/obs/'+camera+'_image'][0]
                live=obs[camera+'_image']
                direct=np.abs(live.astype(float)-expected.astype(float))
                flipped=np.abs(live[::-1].astype(float)-expected.astype(float))
                report['cameras'][camera]=dict(shape=list(live.shape),dtype=str(live.dtype),
                    direct_mae=float(direct.mean()),direct_max=float(direct.max()),
                    incorrectly_flipped_mae=float(flipped.mean()),
                    identical_pixels=bool(np.array_equal(live,expected)))
                combined=np.concatenate([expected,live,np.clip(direct*5,0,255).astype(np.uint8)],axis=1)
                Image.fromarray(combined).save(args.output/(camera+'_stored_live_diff5x.png'))
        report['passed']=all(r['direct_mae']<r['incorrectly_flipped_mae'] and r['dtype']=='uint8' for r in report['cameras'].values())
        report['note']='Orientation/alignment check only; pixel equality is reported, not assumed across graphics environments.'
    finally:
        if env is not None:env.close()
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
