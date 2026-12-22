"""Queue-only fixed-reference grasp placement; legacy arm files stay untouched."""
import copy
import json

if __package__:
    from . import calibrated_placement as original
else:
    import calibrated_placement as original


def geometry_payload(value, action):
    """Use station geometry internally while retaining the actual recipient on wire."""
    result=copy.deepcopy(value)
    if isinstance(result,dict) and 'station_reference' in result and action in ('grasp_bottle','grasp_bag'):
        if result['station_reference']!=original.STATION_REFERENCE:
            raise ValueError('放置参考点与当前工位不一致')
        pose=result.get('robot_pose') or {}
        if (set(pose)!={'device_id','frame_id','boot_id','agent_instance_id','x','y','yaw_rad'} or
                pose['device_id'] not in original.STATION_RECIPIENTS or pose['frame_id']!='map'):
            raise ValueError('固定参考放置的实际接收机械狗无效')
        original.vector([pose[k] for k in ('x','y','yaw_rad')],3)
        if not all(isinstance(pose[k],str) and pose[k] for k in ('boot_id','agent_instance_id')):
            raise ValueError('接收机械狗会话信息缺失')
        result.pop('station_reference')
        result['robot_pose']={**pose,**{k:original.STATION_REFERENCE[k] for k in ('x','y','yaw_rad')},
                              'device_id':'as2w','frame_id':'as2w_map'}
    return result


def validate_payload(value,action,ref=None):
    original.validate_payload(geometry_payload(value,action),action,ref)
    return copy.deepcopy(value)


def build_config(project,store,job_id,action,value):
    validate_payload(value,action)
    path=original.build_config(project,store,job_id,action,geometry_payload(value,action))
    # This is a newly created job-local file, never an original action config.
    config=json.loads(path.read_text(encoding='utf8'))
    config['as2w_calibrated_placement']=copy.deepcopy(value)
    path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    return path
