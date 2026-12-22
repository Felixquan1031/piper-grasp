"""Local, expiring command mailbox shared by the desktop and the assistant CLI."""
import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'runtime/grasp'
ACTIONS = {'status', 'inspect', 'grasp', 'prepare', 'bottles', 'save_place','tri_inspect','tri_accept','tri_reject','tri_step','view_tilt','view_probe','joint_probe','j1_sweep_30','observation_home','observation_tilt'}


from piper_gripper.journal import write_json


def read_status(runtime=RUNTIME):
    value = json.loads((runtime / 'status.json').read_text())
    if not 0 <= time.time() - value['heartbeat'] < 3:
        raise RuntimeError('桌面程序未运行或没有响应，请先打开「PiPER 视觉抓取」')
    return value


def validate_request(request, instance, busy, now=None):
    now = time.time() if now is None else now
    if request.get('instance') != instance:
        raise ValueError('请求属于旧窗口，已丢弃')
    if not 0 <= now - request.get('time', 0) <= 10:
        raise ValueError('请求已过期，未执行')
    if request.get('action') not in ACTIONS:
        raise ValueError('未知操作')
    if busy:
        raise ValueError('正在执行操作；请求未排队，请等待完成')
    if request['action']=='joint_probe':
        joint=request.get('joint')
        if isinstance(joint,bool) or not isinstance(joint,int) or joint not in (1,2,3,4,6):
            raise ValueError('单关节测试仅接受 J1、J2、J3、J4、J6')
        degrees=request.get('degrees',5.)
        if isinstance(degrees,bool) or not isinstance(degrees,(int,float)) or not .4<=degrees<=5:
            raise ValueError('单关节测试总幅度必须在 0.4–5° 内')
    if request['action']=='view_tilt':
        amount=request.get('degrees',.8)
        if isinstance(amount,bool) or not isinstance(amount,(int,float)) or not 0<amount<=2:
            raise ValueError('抬头小步必须在 0–2° 以内')
        if abs(amount/.4-round(amount/.4))>1e-6:
            raise ValueError('观察小步总角度必须是 0.4° 的整数倍')
    if request['action']=='view_probe' and request.get('degrees') != .4:
        raise ValueError('响应阈值检查只允许一次 0.4°')
    if request['action'] == 'grasp' and not request.get('observation_id'):
        raise ValueError('先识别目标，再使用本次 observation_id 抓取')
    if request.get('timing') not in (None,'adaptive','verified'):
        raise ValueError('未知等待策略')
    if request['action']=='save_place' and (not request.get('cap') or not request.get('place_name')):
        raise ValueError('保存放置点需要桌面像素和名称')
    if request.get('category','auto') not in ('auto','takeout_bag','bottle','package'):
        raise ValueError('未知三类目标')
    if request.get('place_mode','keep') not in ('keep','upright','horizontal'):
        raise ValueError('未知放置姿态')
    if request['action'] in ('tri_accept','tri_reject','tri_step') and not request.get('observation_id'):
        raise ValueError('需要本次三类识别编号')
    for key in ('cap','place_pixel'):
        value=request.get(key)
        if value is not None and (not isinstance(value,(list,tuple)) or len(value)!=2 or any(not isinstance(x,int) or isinstance(x,bool) for x in value) or not (0<=value[0]<848 and 0<=value[1]<530)):
            raise ValueError('像素必须位于 848×530 图像内')


def submit(action, runtime=RUNTIME, **parameters):
    current = read_status(runtime)
    if action == 'stop':
        write_json(runtime / 'STOP.json', {'time': time.time(), 'instance': current['instance']})
        return 'stop'
    request_id = uuid.uuid4().hex
    value = {**parameters, 'action': action, 'time': time.time(),
             'id': request_id, 'instance': current['instance']}
    validate_request(value, current['instance'], current.get('busy', False))
    write_json(runtime / 'requests' / (request_id + '.json'), value)
    return request_id
