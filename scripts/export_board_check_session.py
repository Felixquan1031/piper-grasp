"""Export one predetermined stationary frame per pose, with full factory K/D."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml
from eye_in_hand_toolkit.joint_model import forward_kinematics

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'data/board_motion_check_20260911'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation',action='store_true')
    a=p.parse_args()
    if (a.output/'samples.jsonl').exists():
        raise ValueError('Export already exists; choose another output')
    meta=yaml.safe_load((ROOT/'data/calib_after_zero_20260911/session.yaml').read_text())
    cfg=yaml.safe_load((ROOT/'configs/my_setup.yaml').read_text())
    target_meta={'schema_version':1,'created_at_unix_s':time.time(),
                 'camera_matrix':meta['camera_matrix'],'distortion':meta['factory_distortion'],
                 'factory_distortion':meta['factory_distortion'],'distortion_policy':'factory_rational_8',
                 'board':meta['board'],'robot':meta['robot'],'calibration':cfg['calibration'],
                 'source':str(SOURCE),'sampling':'third of five settled frames per distinct commanded pose',
                 'timestamps':'host frame arrival and CAN feedback; settled poses, not hardware synchronization',
                 'motion_controller_calibration':'old model used only for bounded collision estimates; fit uses raw measured joints'}
    names={}
    for path in SOURCE.glob('*.json'):
        row=json.loads(path.read_text())
        if row.get('status') not in ('recorded','prepared_no_commands') or not row.get('samples'):
            continue
        name=row['name']
        if name.startswith('validate')!=a.validation or name.startswith('return'):
            continue
        names[name]=row
    selected=sorted(names.values(),key=lambda r:r['time'])
    if len(selected)<5:
        raise ValueError('Too few distinct poses')
    images=a.output/'images';images.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,record in enumerate(selected,1):
        row=record['samples'][2];q=np.array(row['joint_deg'])
        image=f'images/{i:04d}.png'
        shutil.copy2(SOURCE/f'{record["name"]}_2.png',a.output/image)
        rows.append({'index':i,'image':image,'joint_deg':q.tolist(),
                     'capture_timestamp_s':row['timestamp_s'],
                     'joint_feedback_timestamp_s':row['robot_state']['timestamps'][0],
                     'T_base_gripper':forward_kinematics(q,np.zeros(6),0).tolist(),
                     'source_pose':record['name'],'source_frame_index':2})
    (a.output/'session.yaml').write_text(yaml.safe_dump(target_meta,sort_keys=False,allow_unicode=True))
    (a.output/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({'output':str(a.output),'sample_count':len(rows),'poses':[r['source_pose'] for r in rows]}))


if __name__=='__main__':main()
