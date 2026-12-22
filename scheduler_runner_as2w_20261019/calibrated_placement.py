"""Strict per-job placement configuration. Standard library only; no hardware."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from eye_in_hand_toolkit.planning_limits import require_planned_j5

if __package__:
    from .placement_math import bottle_center,release_height_offset
else:
    from placement_math import bottle_center,release_height_offset

LIMITS=[[-150,150],[0,180],[-170,0],[-100,100],[-70,70],[-120,120]]
FIELDS={'version','profile_id','object_kind','robot_pose','bottle_center_tcp_m','release_tcp_m',
    'release_flange_matrix','release_joint_deg','height_offset_m','offset_arm_xy_m',
    'arm_calibration_sha256','arm_model_source_sha256'}
STATION_REFERENCE={'version':1,'x':3.603334,'y':-4.208552,'yaw_rad':math.radians(20)}
STATION_RECIPIENTS=('as2','go2','go2_new','go2_third')


def geometry_pose(value):
    """Fixed station geometry is explicit; robot_pose always identifies the real recipient."""
    return value.get('station_reference',value['robot_pose'])


def reference():
    return json.loads(Path(__file__).with_name('placement_reference.json').read_text(encoding='utf-8'))


def vector(value,count):
    if not isinstance(value,list) or len(value)!=count or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
        raise ValueError('标定放置向量必须为有限数值')
    return value


def multiply(a,b):return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def forward(joints,model):
    """Same modified DH as the hash-verified calibration source, in metres."""
    alpha=[0,-90,0,90,-90,90];theta=[0,-174.22,-100.78,0,0,0]
    if model['dh_is_offset']:theta[1]+=2;theta[2]-=2
    lengths=[0,0,.28503,-.02198,0,0];distances=[.123,0,0,.25075,0,.091]
    result=[[float(i==j) for j in range(4)] for i in range(4)]
    for i in range(6):
        a=math.radians(alpha[i]);q=math.radians(joints[i]+model['joint_zero_offsets_deg'][i]+theta[i])
        ca,sa,c,s=math.cos(a),math.sin(a),math.cos(q),math.sin(q)
        transform=[[c,-s,0,lengths[i]],[s*ca,c*ca,-sa,-sa*distances[i]],[s*sa,c*sa,ca,ca*distances[i]],[0,0,0,1]]
        result=multiply(result,transform)
    return result


def validate_payload(value,action,ref=None):
    ref=ref or reference()
    if ref.get('calibration_valid') is False:
        raise ValueError(ref.get('calibration_blocker') or '旧四点放置标定已作废，请完成新的联合标定')
    model=ref['model']
    fields=FIELDS|{'basket_entry_exit'} if action=='place_only_home' else FIELDS
    station=isinstance(value,dict) and 'station_reference' in value
    if station:
        if action!='place_only_home' or value['station_reference']!=STATION_REFERENCE:
            raise ValueError('固定参考点仅适用于到放置点并回零，且必须沿用当前工位参考')
        fields=fields|{'station_reference'}
    if not isinstance(value,dict) or set(value)!=fields or type(value.get('version')) is not int or value['version']!=1:raise ValueError('标定放置参数不完整')
    kind='bottle' if action in ('grasp_bottle','place_only_home') else 'bag' if action=='grasp_bag' else None
    if kind is None or value['object_kind']!=kind:raise ValueError('放置物品类型不匹配')
    for key,expected in [('profile_id',ref['profile_id']),('arm_calibration_sha256',model['arm_calibration_sha256']),('arm_model_source_sha256',model['arm_model_source_sha256'])]:
        if value[key]!=expected:raise ValueError('机械臂与电脑使用的放置标定不同')
    height=release_height_offset(action)
    if type(value['height_offset_m']) not in (int,float) or not math.isfinite(value['height_offset_m']) or abs(value['height_offset_m']-height)>1e-9:
        raise ValueError('释放高度与当前放置设置不一致：放瓶为原标定 +5 cm，放袋为原标定 +30 cm')
    pose=value['robot_pose'];keys={'device_id','frame_id','boot_id','agent_instance_id','x','y','yaw_rad'}
    if not isinstance(pose,dict) or set(pose)!=keys:raise ValueError('放置任务的机械狗身份信息不完整')
    valid_frame=(pose['device_id'] in STATION_RECIPIENTS and pose['frame_id']=='map') if station else (
        pose['device_id']=='as2w' and pose['frame_id']=='as2w_map')
    if not valid_frame:raise ValueError('放置任务的机械狗地图参考无效')
    vector([pose[k] for k in ('x','y','yaw_rad')],3)
    if not all(isinstance(pose[k],str) and pose[k] for k in ('boot_id','agent_instance_id')):raise ValueError('AS2W 任务会话信息缺失')
    q=vector(value['release_joint_deg'],6);offset=vector(value['offset_arm_xy_m'],2)
    if any(min(x-lo,hi-x)<3-1e-7 for x,(lo,hi) in zip(q,LIMITS)):raise ValueError('释放目标不足 3° 关节限位余量')
    if math.hypot(*offset)>.060001:raise ValueError('筐内内收量超过 6 cm')
    basis=geometry_pose(value)
    fit=model['planar_fit'];yaw=basis['yaw_rad']
    expected=bottle_center(model,basis)
    bottle=vector(value['bottle_center_tcp_m'],3);tcp=vector(value['release_tcp_m'],3)
    if max(abs(a-b) for a,b in zip(bottle,expected))>1e-7:raise ValueError('放置中心与 AS2W 地图位置不一致')
    wanted=[expected[0]+offset[0],expected[1]+offset[1],expected[2]+height]
    if max(abs(a-b) for a,b in zip(tcp,wanted))>1e-7:raise ValueError('释放位置与高度、内收量不一致')
    angle=fit['rotation_rad']+yaw+math.radians(ref['basket_long_axis_in_robot_deg']);ca,sa=math.cos(angle),math.sin(angle)
    local=[ca*offset[0]+sa*offset[1],-sa*offset[0]+ca*offset[1]]
    if abs(local[0])+.07>.21+1e-8 or abs(local[1])+.07>.14+1e-8:raise ValueError('内收目标超出名义夹爪的筐内区域')
    transform=value['release_flange_matrix']
    if not isinstance(transform,list) or len(transform)!=4:raise ValueError('释放法兰矩阵无效')
    for row in transform:vector(row,4)
    actual=forward(q,model['arm_kinematic_model']);tool=model['bottle_tcp_offset_in_flange_m']
    actual_tcp=[actual[i][3]+sum(actual[i][j]*tool[j] for j in range(3)) for i in range(3)]
    if max(abs(actual[i][j]-transform[i][j]) for i in range(4) for j in range(4))>.001:raise ValueError('释放关节与法兰目标的正运动学不一致')
    if math.dist(actual_tcp,tcp)>.001:raise ValueError('释放关节与 TCP 的正运动学不一致')
    if action=='place_only_home':validate_basket_path(value,ref)
    require_planned_j5([q], '调度放置目标')
    if action=='place_only_home':
        require_planned_j5(value['basket_entry_exit']['joint_path_deg'], '篮筐进出轨迹')
    return copy.deepcopy(value)


def validate_basket_path(value,ref):
    """Check a fixed-orientation Cartesian entry/exit, never a low sideways sweep."""
    path=value.get('basket_entry_exit');keys={'version','lift_z_m','direction_per_z','joint_path_deg'}
    if not isinstance(path,dict) or set(path)!=keys or path['version']!=1:raise ValueError('缺少篮筐上方进入和退出路径')
    if path['lift_z_m']!=.25:raise ValueError('篮筐退出路径须向上抬升 25 cm')
    direction=vector(path['direction_per_z'],3)
    if direction[2]!=1. or math.hypot(*direction[:2])>.600001:raise ValueError('篮筐退出方向无效')
    rows=path['joint_path_deg'];model=ref['model'];start=value['release_flange_matrix']
    if not isinstance(rows,list) or len(rows)!=26:raise ValueError('篮筐路径需要连续的 1 cm 高度采样')
    if rows[0]!=value['release_joint_deg']:raise ValueError('篮筐路径未从本次放置点开始')
    center=value['bottle_center_tcp_m'];tcp0=value['release_tcp_m'];tool=model['bottle_tcp_offset_in_flange_m']
    angle=model['planar_fit']['rotation_rad']+geometry_pose(value)['yaw_rad']+math.radians(ref['basket_long_axis_in_robot_deg'])
    ca,sa=math.cos(angle),math.sin(angle)
    def check_pose(q,z):
        actual=forward(q,model['arm_kinematic_model'])
        tcp=[actual[i][3]+sum(actual[i][j]*tool[j] for j in range(3)) for i in range(3)]
        wanted=[tcp0[i]+direction[i]*z for i in range(3)]
        if math.dist(tcp,wanted)>.002:raise ValueError('进出篮筐路径偏离上方抽离方向')
        if max(abs(actual[i][j]-start[i][j]) for i in range(3) for j in range(3))>.003:
            raise ValueError('篮筐内不得改变夹爪朝向')
        # Basket height is measured from the original taught release reference.
        # Include the raised release offset when checking the same rim clearance.
        if z+value['height_offset_m']<model.get('basket_height_m',.175)+.03:
            delta=[tcp[i]-center[i] for i in range(2)]
            local=[ca*delta[0]+sa*delta[1],-sa*delta[0]+ca*delta[1]]
            if abs(local[0])+.07>.21+1e-7 or abs(local[1])+.07>.14+1e-7:
                raise ValueError('上方退出前夹爪轮廓越过篮筐边界')
    for index,row in enumerate(rows):
        q=vector(row,6)
        if any(min(x-lo,hi-x)<3-1e-7 for x,(lo,hi) in zip(q,LIMITS)):raise ValueError('篮筐路径不足 3° 关节余量')
        check_pose(q,index*.01)
        if index:
            if max(abs(a-b) for a,b in zip(q,rows[index-1]))>8:raise ValueError('篮筐路径关节分支发生跳变')
            for fraction in (.25,.5,.75):
                sample=[a+(b-a)*fraction for a,b in zip(rows[index-1],q)]
                check_pose(sample,(index-1+fraction)*.01)
    return copy.deepcopy(path)


def build_config(project,store,job_id,action,placement):
    ref=reference();value=validate_payload(placement,action,ref);project=Path(project)
    for name,key in [('results/eye_in_hand.yaml','arm_calibration_sha256'),('src/eye_in_hand_toolkit/joint_model.py','arm_model_source_sha256')]:
        if hashlib.sha256((project/name).read_bytes()).hexdigest()!=ref['model'][key]:raise ValueError('机械臂当前标定文件已变化，未加载旧目标')
    name='bag_config.json' if action=='grasp_bag' else 'config.json'
    config=json.loads((project/'examples/piper_samples'/name).read_text(encoding='utf-8'))
    if config['tcp_m']!=ref['model']['bottle_tcp_offset_in_flange_m']:raise ValueError('机械臂当前 TCP 与标定不同')
    key='bag_transfer' if action=='grasp_bag' else 'bottle_transfer'
    if config.get(key,{}).get('profile')!='fixed_waypoints':raise ValueError('当前机械臂流程不支持本次标定释放位')
    config['placement']['release_joint_deg']=value['release_joint_deg']
    config['placement']['source']='AS2W per-task calibrated basket release; original approach and retreat retained'
    config['as2w_calibrated_placement']=value
    target=Path(store)/'placement'/job_id/'config.json';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as stream:json.dump(config,stream,ensure_ascii=False,indent=2)
    target.chmod(0o600)
    return target


def verify_release(directory,placement):
    result=json.loads((Path(directory)/'release_completed.json').read_text(encoding='utf-8'))
    actual=vector(result.get('actual_release_deg'),6);wanted=placement['release_joint_deg']
    error=max(abs(a-b) for a,b in zip(actual,wanted))
    if error>.35:raise ValueError('实际释放关节与本次 AS2W 标定目标不一致')
    return {'verified':True,'profile_id':placement['profile_id'],'actual_release_deg':actual,'maximum_joint_error_deg':error}


def verify_placement_home(directory,placement):
    """No release is claimed: prove the placement visit and subsequent joint zero."""
    directory=Path(directory)
    reached=json.loads((directory/'placement_reached.json').read_text(encoding='utf-8'))
    home=json.loads((directory/'home_completed.json').read_text(encoding='utf-8'))
    actual=vector(reached.get('actual_placement_deg'),6)
    zero=vector(home.get('actual_home_deg'),6)
    error=max(abs(a-b) for a,b in zip(actual,placement['release_joint_deg']))
    if error>.35:raise ValueError('实际放置点关节与本次新标定目标不一致')
    if max(abs(q) for q in zero)>.3 or home.get('verified') is not True:
        raise ValueError('机械臂尚未确认六轴回零，不允许机械狗配送')
    if reached.get('profile_id')!=placement['profile_id'] or reached.get('verified') is not True:
        raise ValueError('放置点到位记录与本次标定不一致')
    times=[reached.get('completed_at'),home.get('completed_at')]
    # Consecutive writes may share one wall-clock tick on Windows test hosts.
    if any(type(t) not in (int,float) or not math.isfinite(t) for t in times) or times!=sorted(times):
        raise ValueError('尚未确认先到放置点、后回零的执行顺序')
    proof=dict(verified=True,profile_id=placement['profile_id'],actual_placement_deg=actual,
                maximum_joint_error_deg=error,actual_home_deg=zero,home_verified=True,
                basket_withdraw_verified=False,basket_withdraw_feedback_required=False,
                grasp_performed=False,gripper_commands_sent=False)
    if 'station_reference' in placement:
        proof.update(recipient_device_id=placement['robot_pose']['device_id'],
                     station_reference=copy.deepcopy(placement['station_reference']))
    return proof
