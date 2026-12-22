"""Offline entry/exit construction using the frozen calibrated IK; no hardware."""
import copy
import math
from piper_grasp_runner.calibrated_placement import validate_basket_path


def basket_path(payload,ref,ik):
    x,y=payload['release_tcp_m'][:2];radius=math.hypot(x,y)
    inward=[-x/radius,-y/radius] if radius>1e-6 else [0.,-1.]
    candidates=[[0.,0.,1.]]
    candidates += [[inward[0]*s,inward[1]*s,1.] for s in (.4,.5,.6,.3,.2)]
    errors=[]
    for direction in candidates:
        joints=list(payload['release_joint_deg']);rows=[joints]
        try:
            for step in range(1,26):
                target=copy.deepcopy(payload['release_flange_matrix'])
                for i in range(3):target[i][3]+=direction[i]*step*.01
                joints=[float(q) for q in ik(target,joints)];rows.append(joints)
            value=copy.deepcopy(payload)
            value['basket_entry_exit']=dict(version=1,lift_z_m=.25,direction_per_z=direction,joint_path_deg=rows)
            validate_basket_path(value,ref)
            return value['basket_entry_exit']
        except (ValueError,RuntimeError) as error:errors.append(str(error))
    raise ValueError('本次放置点无法生成上方进出篮筐路径：'+errors[-1])
