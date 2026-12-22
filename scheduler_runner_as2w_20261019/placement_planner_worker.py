"""Read-only IK worker using the same frozen solver as the desktop calibration."""
import argparse
import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG, require_planned_j5


REPOSITIONABLE = (
    '当前停靠位无法解出满足关节余量的释放目标',
    '抬高后的放瓶目标无法满足现有关节余量',
    'AS2W 超出放置标定邻域',
    '本次放置点无法生成上方进出篮筐路径',
)


def solve(bundle,request):
    bundle=Path(bundle).resolve()
    sys.path.insert(0,str(bundle))
    from right_step_contract import checked_pose,geometry_pose,checked_proof
    from piper_grasp_runner.placement_math import (region_weights,MAX_EXTRAPOLATION_M,
        BOTTLE_RELEASE_HEIGHT_OFFSET_M,BAG_RELEASE_HEIGHT_OFFSET_M,release_height_offset)
    from piper_grasp_runner import calibrated_placement as cp
    reference=json.loads((bundle/'piper_grasp_runner/placement_reference.json').read_text(encoding='utf-8'))
    if request['profile_id']!=reference['profile_id']:raise ValueError('机械臂规划标定版本不一致')
    actual=checked_pose(request['pose']);proof=request.get('right_step_proof')
    if proof is not None:checked_proof(proof)
    station=cp.STATION_REFERENCE if actual['device_id']!='as2w' else None
    geometry=geometry_pose(actual,station,proof)
    source=(bundle/'placement_runtime_source.py').read_text(encoding='utf-8');tree=ast.parse(source)
    methods=[];nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('math_modules','placement_heading_range'):
            nodes.append(node)
        if isinstance(node,ast.ClassDef) and node.name=='PlacementResolver':
            methods=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='solve']
    if len(methods)!=1 or len(nodes)!=2:raise ValueError('冻结放置求解器结构不匹配')
    nodes.append(ast.ClassDef(name='FrozenSolver',bases=[],keywords=[],body=methods,decorator_list=[]))
    from piper_grasp_runner.adjusted_placement import validate_payload
    env=dict(ROOT=bundle,copy=copy,math=math,Path=Path,json=json,sys=sys,importlib=importlib,
             HEAD_MIN_RAD=0.,HEAD_MAX_RAD=math.radians(30),region_weights=region_weights,
             MAX_EXTRAPOLATION_M=MAX_EXTRAPOLATION_M,BOTTLE_RELEASE_HEIGHT_OFFSET_M=BOTTLE_RELEASE_HEIGHT_OFFSET_M,
             BAG_RELEASE_HEIGHT_OFFSET_M=BAG_RELEASE_HEIGHT_OFFSET_M,release_height_offset=release_height_offset)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 'frozen-placement-solver','exec'),env)
    solver=env['FrozenSolver']();solver.reference=copy.deepcopy(reference)
    solver.reference['kinematics_snapshot_dir']=str(bundle/'kinematics')
    solver.ensure_valid=lambda:None;solver.device_id='as2w';solver.default_mode='as2w_calibrated'
    solver.max_extrapolation_m=.30
    result=solver.solve(request['action'],geometry)
    result['payload']['robot_pose']=copy.deepcopy(actual)
    if station is not None:result['payload']['station_reference']=copy.deepcopy(station)
    if proof is not None:result['payload']['right_step_proof']=copy.deepcopy(proof)
    validate_payload(result['payload'],request['action'],reference)
    require_planned_j5([result['payload']['release_joint_deg']],'放置规划释放目标')
    if 'basket_entry_exit' in result['payload']:
        require_planned_j5(result['payload']['basket_entry_exit']['joint_path_deg'],'篮筐进出轨迹')
    result['planning_joint_constraints']={'j5_min_deg':MIN_PLANNED_J5_DEG, 'j5_max_deg':MAX_PLANNED_J5_DEG,
                                         'existing_joint_margin_preserved':True}
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True)
    args=parser.parse_args();request=json.load(sys.stdin)
    def audit(event,values):
        if event=='socket.__new__' and len(values)>1 and values[1]==29:
            raise RuntimeError('放置规划禁止连接 CAN')
        if event=='open' and values and isinstance(values[0],str) and values[0].startswith(('/dev/video','/dev/bus/usb','/dev/tty')):
            raise RuntimeError('放置规划禁止连接相机或执行器')
    sys.addaudithook(audit)
    try:result=dict(type='placement_plan_ready',plan=solve(args.bundle,request),hardware_opened=False)
    except (ValueError,RuntimeError) as exc:
        movable=any(str(exc).startswith(prefix) for prefix in REPOSITIONABLE)
        result=dict(type='placement_unreachable' if movable else 'placement_error',message=str(exc),hardware_opened=False)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
