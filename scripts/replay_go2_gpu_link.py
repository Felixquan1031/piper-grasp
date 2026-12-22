"""Run the real two-stage planning IPC with saved inputs only. Never connects to hardware."""
import sys, json, time
from pathlib import Path
import numpy as np, cv2
sys.path[:0]=[str(Path.cwd()/'examples/piper_samples'),str(Path.cwd()/'scripts')]
import bottle_pick as bp
import bottle_high_table_start as ht
import high_table_gpu as link
from grasp_ipc import write_json

def read(p):
    return json.loads(p.read_text())

def source(tag):
    return Path('results/user_samples')/('20261213_'+tag+'_bottle')

def main():
    sock, dest, a, b=sys.argv[1:]
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    bp.check_calibration()
    c=ht.configuration(bp.load_config(bp.CONFIG),9,return_speed=9)
    c.update(gpu_approach_speed=9,gpu_high_table_socket=sock)
    print('view',link.view_assessment(sock,np.zeros(6),lambda:None),flush=True)
    for near in (False,True):
        src=source(b if near else a)
        folder=dest if near else dest/'primary'
        folder.mkdir(exist_ok=True)
        record=src if near else src/'primary'
        f=ht.read_frame((src/'secondary' if near else src)/'observed.npz')
        g=read(record/'geometry.json')
        if near:
            prior=read(source(a)/'near_claim.json')
            assert prior['run']==src.name
            write_json(dest/'secondary/secondary.json',read(src/'secondary/secondary.json'))
            rows=[g]
        else:
            mask=ht.read_frame(src/'network/masks.npz')['object_1']
            f['bottle_target_mask']=mask
            f['can_mask']=cv2.erode(mask.astype(np.uint8)*255,np.ones((5,5),np.uint8))
            rows=read(src/'measured.json')['frames']
        result,scene=ht.plan_pick(f,g,rows,c,folder,lambda:None,120,near=near)
        print('INDEPENDENT REPLAY',src,read(folder/'high_table_audit.json')['target'],
              result['grasp_proposal'],result['motion_planner']['backend'],flush=True)

if __name__ == '__main__':
    main()

