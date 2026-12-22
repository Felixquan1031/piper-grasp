"""Validate a measured right-step offset without changing the taught reference."""
import copy
import json

try:
    from . import calibrated_placement as native
except ImportError:
    import calibrated_placement as native
from right_step_contract import geometry_pose, checked_proof

_validate = native.validate_payload
_build = native.build_config


def geometry_payload(value, action):
    result=copy.deepcopy(value)
    if not isinstance(result,dict):return result
    proof=result.pop('right_step_proof',None)
    if proof is not None:checked_proof(proof)
    station=result.pop('station_reference',None)
    if station is not None and station!=native.STATION_REFERENCE:
        raise ValueError('其它机械狗仍须使用当前固定参考点')
    if station is not None and result.get('robot_pose',{}).get('device_id') not in native.STATION_RECIPIENTS:
        raise ValueError('固定参考点的接收机械狗无效')
    result['robot_pose']=geometry_pose(result['robot_pose'],station,proof)
    return result


def validate_payload(value,action,ref=None):
    _validate(geometry_payload(value,action),action,ref)
    return copy.deepcopy(value)


def build_config(project,store,job_id,action,value):
    validate_payload(value,action)
    path=_build(project,store,job_id,action,geometry_payload(value,action))
    config=json.loads(path.read_text(encoding='utf-8'))
    config['as2w_calibrated_placement']=copy.deepcopy(value)
    path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    return path


def install():
    """Process-local adapters only; original runner/project files stay intact."""
    native.validate_payload=validate_payload
    native.build_config=build_config
    return validate_payload,build_config
