"""Recompute a nominal path from a new measured can observation. No hardware I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import least_squares
import yaml

from plan_bottle_approach import ROOT, Scene
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observation',required=True)
    p.add_argument('--revision',type=int,required=True)
    a=p.parse_args()
    out=ROOT/'results/grasp_factory8_20260911'
    obs=json.loads((out/a.observation).read_text())
    cal_path=ROOT/'results/eye_in_hand_factory8_20260911.yaml'
    cal=yaml.safe_load(cal_path.read_text())
    base=np.array(obs['joint_deg']);q=base.copy()
    cylinder=list(obs['cylinder_xyr_m']);cylinder[2]+=.002
    top=obs['can_top_z'];scene=Scene(cal,cylinder,opening=.070,can_center_z=top-.072)
    active=np.array([0,1,2,4]);tcp=np.array([0.,0.,.120])
    g=model_pose(q,cal['robot_model']);start=g[:3,3]+g[:3,:3]@tcp
    pitch0=np.arcsin(-g[2,2]);pitch1=np.radians(35)
    contact=np.array([cylinder[0],cylinder[1],top-.00735])
    pre=contact+np.array([-.085,0,.030])
    phases=([('preapproach',start,pre,16),('approach',pre,contact,24)]
            if cylinder[0]-start[0]>.09 else [('approach',start,contact,24)])
    lo=np.array([x for x,y in LIMITS_MDEG])/1000
    hi=np.array([y for x,y in LIMITS_MDEG])/1000
    rows=[]
    for phase,p0,p1,count in phases:
        for i in range(1,count+1):
            fraction=i/count;point=p0+(p1-p0)*fraction
            pitch=pitch0+(pitch1-pitch0)*fraction if phase=='preapproach' else pitch1
            def residual(v):
                full=base.copy();full[active]=v
                h=model_pose(full,cal['robot_model']);tip=h[:3,3]+h[:3,:3]@tcp
                return np.r_[(tip-point)*1000,(np.arcsin(-h[2,2])-pitch)*100]
            fit=least_squares(residual,q[active],bounds=(lo[active],hi[active]),max_nfev=200)
            if np.linalg.norm(fit.fun)>.1:raise RuntimeError('IK did not converge')
            next_q=base.copy();next_q[active]=fit.x
            for f in np.linspace(0,1,max(2,int(np.ceil(max(abs(next_q-q))/.5))+1))[1:]:
                waypoint=q+f*(next_q-q);check=scene.check(waypoint)
                if check['problems']:raise RuntimeError('Updated path collision: '+json.dumps(check))
                rows.append({'phase':phase,'joint_deg':waypoint.tolist(),'collision':check})
            q=next_q
    report={'status':'planned','rows':rows,'source_observation':obs,
            'cylinder_including_fit_uncertainty_xyr':cylinder,'opening_model_m':.070,
            'tcp_reference_m':tcp.tolist(),'can_center_z':top-.072,
            'calibration':str(cal_path),'calibration_sha256':hashlib.sha256(cal_path.read_bytes()).hexdigest(),
            'nominal_only':True,'pitch_deg':35,'contact_height_m':float(contact[2]),
            'reference_npz':obs['reference_npz'],'reference_roi':obs['reference_roi'],'revision':a.revision}
    archive=out/f'before_replan_{a.revision:02d}'
    archive.mkdir(exist_ok=False)
    for name in ('plan.json','progress.json'):
        if (out/name).exists():shutil.copy2(out/name,archive/name)
    (out/'plan.json').write_text(json.dumps(report,indent=2))
    (out/'progress.json').write_text(json.dumps({'index':-1,'revision':a.revision}))
    print(json.dumps({'revision':a.revision,'waypoints':len(rows),'contact':contact.tolist(),
                     'final':rows[-1],'camera_clearance_mm':min(r['collision']['camera_can_clearance_m'] for r in rows)*1000},indent=2))


if __name__=='__main__':main()
