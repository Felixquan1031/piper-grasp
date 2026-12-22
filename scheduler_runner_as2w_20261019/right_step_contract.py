"""Fixed arm-requested body-right adjustment, shared without hardware imports."""
import copy
import math
import uuid

DISTANCE_M = .20
SPEED_M_S = .10
DEVICES = ('as2', 'go2', 'as2w', 'go2_new', 'go2_third')
POSE_KEYS = {'device_id', 'frame_id', 'boot_id', 'agent_instance_id', 'x', 'y', 'yaw_rad'}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def checked_pose(pose):
    if (not isinstance(pose, dict) or set(pose) != POSE_KEYS or pose['device_id'] not in DEVICES or
            pose['frame_id'] != ('as2w_map' if pose['device_id'] == 'as2w' else 'map') or
            not all(finite(pose[k]) for k in ('x', 'y', 'yaw_rad')) or
            not all(isinstance(pose[k], str) and pose[k] for k in ('boot_id', 'agent_instance_id'))):
        raise ValueError('交接侧移的机械狗位姿无效')
    return pose


def adjustment_id(request_id):
    return str(uuid.uuid5(uuid.UUID(request_id), 'body-right-20cm'))


def shift_request(request_id, ticket_id, profile_id, pose):
    checked_pose(pose)
    uuid.UUID(ticket_id)
    return dict(version=1, type='dog_shift_request', source='piper-grasp-runner',
                request_id=request_id, ticket_id=ticket_id, profile_id=profile_id,
                adjustment_id=adjustment_id(request_id), direction='body_right',
                distance_m=DISTANCE_M, speed_m_s=SPEED_M_S,
                origin_pose=copy.deepcopy(pose))


def check_request(value):
    fields={'version','type','source','request_id','ticket_id','profile_id','adjustment_id',
            'direction','distance_m','speed_m_s','origin_pose'}
    if (not isinstance(value,dict) or set(value)!=fields or value['version']!=1 or
            value['type']!='dog_shift_request' or value['source']!='piper-grasp-runner' or
            value['direction']!='body_right' or value['distance_m']!=DISTANCE_M or
            value['speed_m_s']!=SPEED_M_S or value['adjustment_id']!=adjustment_id(value['request_id']) or
            not isinstance(value['profile_id'],str) or not value['profile_id']):
        raise ValueError('机械臂右移请求无效；仅支持本单固定右移 20 厘米')
    uuid.UUID(value['ticket_id'])
    checked_pose(value['origin_pose'])
    return value


def displacement(before, after):
    checked_pose(before);checked_pose(after)
    if any(before[k]!=after[k] for k in ('device_id','frame_id','boot_id','agent_instance_id')):
        raise ValueError('侧移前后的机械狗身份或会话不一致')
    dx,dy=after['x']-before['x'],after['y']-before['y']
    c,s=math.cos(before['yaw_rad']),math.sin(before['yaw_rad'])
    return dict(right_m=s*dx-c*dy,forward_m=c*dx+s*dy,
                yaw_delta_rad=wrap(after['yaw_rad']-before['yaw_rad']))


def checked_proof(value):
    if (not isinstance(value,dict) or set(value)!={'version','request','before_pose','after_pose','command_id'} or
            value['version']!=1):
        raise ValueError('右移完成回执无效')
    request=check_request(value['request'])
    if value['command_id']!=request['adjustment_id']:
        raise ValueError('右移回执与机械臂请求不一致')
    before,after=value['before_pose'],value['after_pose']
    checked_pose(before);checked_pose(after)
    origin=request['origin_pose']
    if any(origin[k]!=before[k] for k in ('device_id','frame_id','boot_id','agent_instance_id')):
        raise ValueError('右移回执与机械臂接收狗不一致')
    result=displacement(before,after)
    if not .175<=result['right_m']<=.25 or abs(result['forward_m'])>.06 or abs(result['yaw_delta_rad'])>math.radians(8):
        raise ValueError('尚未确认本次已右移约 20 厘米并保持朝向')
    return value


def geometry_pose(pose, station_reference=None, proof=None):
    """Other dogs retain their taught reference, plus this task's measured delta."""
    checked_pose(pose)
    if proof is not None:
        checked_proof(proof)
        after=proof['after_pose']
        if any(pose[k]!=after[k] for k in ('device_id','frame_id','boot_id','agent_instance_id')):
            raise ValueError('放置对象与右移回执不一致')
    if station_reference is None:
        return copy.deepcopy(pose)
    result={**pose, **{k:station_reference[k] for k in ('x','y','yaw_rad')},
            'device_id':'as2w','frame_id':'as2w_map'}
    if proof is not None:
        before,after=proof['before_pose'],proof['after_pose']
        result['x']+=after['x']-before['x']
        result['y']+=after['y']-before['y']
        result['yaw_rad']+=wrap(after['yaw_rad']-before['yaw_rad'])
    return result
