"""Small-goalset GPU planning with the existing bottle acceptance/execution flow."""
from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import subprocess
import time

import numpy as np
from bottle_obstacles import scene_obstacles

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_LAB=Path.home()/'piper-curobo-lab'


def verify_scene_response(request,result):
    expected=[obj['id'] for obj in scene_obstacles(request.get('geometry'))]
    if expected and request.get('action','plan') in ('geometry','closure','filter','plan','scene_transit'):
        if result.get('scene_obstacle_ids')!=expected:
            raise RuntimeError('cuRobo worker 未加载本轮邻瓶障碍模型；请重启 curobo 常驻服务')


def dense_joint_path(points,spacing=.5):
    points=np.asarray(points,float)
    rows=[points[0]]
    for a,b in zip(points[:-1],points[1:]):
        count=max(1,int(np.ceil(np.max(abs(b-a))/spacing)))
        rows.extend(np.linspace(a,b,count+1)[1:])
    return np.asarray(rows)


class CuroboClient:
    def __init__(self,run,lab=DEFAULT_LAB,*,persistent=True):
        self.run=Path(run);self.lab=Path(lab).expanduser().resolve();self.process=None;self.log=None
        self.persistent=persistent;self.worker=None
        self.service_name=('curobo_fast' if self.lab.name=='piper-curobo-fast-ab' else 'curobo')

    def close(self):
        if self.persistent:
            if self.worker is not None:self.worker.close()
            return
        if self.process is not None:
            self.process.terminate()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            self.process=None
        if self.log is not None:self.log.close();self.log=None

    def plan(self,q,g,c,candidates,calibration,cancel,deadline,*,selection_policy='legacy'):
        return self.request(q,g,c,candidates,calibration,cancel,deadline,
                            selection_policy=selection_policy)

    def filter(self,q,g,c,candidates,calibration,cancel,deadline):
        return self.request(q,g,c,candidates,calibration,cancel,deadline,action='filter')

    def request(self,q,g,c,candidates,calibration,cancel,deadline,*,action='plan',selection_policy='legacy'):
        poses=[]
        for candidate in candidates:
            pose=np.array(candidate['T_base_flange'],float)
            pose[:3,3]-=float(c.get('grasp_standoff_m',.012))*pose[:3,2]
            poses.append(pose.tolist())
        request={'action':action,'selection_policy':selection_policy,
                 'joint_deg':np.asarray(q).tolist(),'geometry':g,'config':c,
                 'calibration':calibration,'poses':poses}
        return self.send(request,cancel,deadline)

    def geometry(self,path,g,c,calibration,opening,attached,cancel,deadline,*,mesh_collision=False):
        return self.send({'action':'geometry','joint_path_deg':np.asarray(path).tolist(),
            'geometry':g,'config':c,'calibration':calibration,'opening_m':float(opening),
            'attached':None if attached is None else np.asarray(attached).tolist(),
            'mesh_collision':mesh_collision},cancel,deadline)

    def closure(self,q,g,c,calibration,compression_feedback_mm,cancel,deadline):
        result=self.send({'action':'closure','joint_deg':np.asarray(q).tolist(),'geometry':g,
            'config':c,'calibration':calibration,'compression_feedback_mm':compression_feedback_mm},cancel,deadline)
        if (c.get('bottle_camera_clearance_check_enabled',True) is False
                and result.get('camera_target_collision_check_enabled') is not False):
            raise RuntimeError('GPU 常驻 worker 尚未加载相机与目标瓶体检查开关，需要重载计算 worker')
        return result

    def observation_path(self,path,c,calibration,opening,cancel,deadline):
        return self.send({'action':'observation_path','joint_path_deg':np.asarray(path).tolist(),
            'config':c,'calibration':calibration,'opening_m':float(opening)},cancel,deadline)

    def lift_ik(self,q,g,c,calibration,cancel,deadline):
        return self.send({'action':'lift_ik','joint_deg':np.asarray(q).tolist(),
            'geometry':g,'config':c,'calibration':calibration},cancel,deadline)

    def scene_transit(self,start,target,g,c,calibration,attached,cancel,deadline):
        return self.send({'action':'scene_transit','joint_deg':np.asarray(start).tolist(),
            'target_deg':np.asarray(target).tolist(),'geometry':g,'config':c,'calibration':calibration,
            'attached':None if attached is None else np.asarray(attached).tolist()},cancel,deadline)

    def send(self,request,cancel,deadline):
        if self.persistent:
            from persistent_worker_client import PersistentJsonWorker
            if self.worker is None:
                self.worker=PersistentJsonWorker(self.service_name,
                    [str(self.lab/'.venv/bin/python'),str(ROOT/'scripts/curobo_worker.py')])
            response=self.worker.request(request,timeout_s=max(0.,deadline-time.monotonic()),cancel=cancel)
            if not response.get('ok'):raise RuntimeError('cuRobo: '+response['error'])
            verify_scene_response(request,response['result'])
            response['result']['worker']=response.get('_worker')
            return response['result']
        if self.process is None:
            folder=self.run/'curobo';folder.mkdir(parents=True,exist_ok=True)
            self.log=(folder/'worker.log').open('a')
            self.process=subprocess.Popen([str(self.lab/'.venv/bin/python'),'-u',
                str(ROOT/'scripts/curobo_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.log,text=True,bufsize=1,cwd=ROOT,
                env={**os.environ,'PYTHONUNBUFFERED':'1'})
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
        selector=selectors.DefaultSelector();selector.register(self.process.stdout,selectors.EVENT_READ)
        try:
            while True:
                cancel()
                if time.monotonic()>deadline:raise TimeoutError('cuRobo 规划超过当前规划时间预算')
                if selector.select(.1):
                    line=self.process.stdout.readline()
                    if not line:raise RuntimeError(f'cuRobo 进程已退出，详见 {self.run/"curobo/worker.log"}')
                    result=json.loads(line)
                    if not result['ok']:raise RuntimeError('cuRobo: '+result['error'])
                    verify_scene_response(request,result['result'])
                    return result['result']
        finally:selector.close()


class GpuGeometryBackend:
    """Reuse one CUDA worker for kinematics, original-mesh queries and closure."""
    def __init__(self,client,calibration,config,*,timeout_s=120.,mesh_collision=False):
        self.client=client;self.calibration=calibration;self.config=config
        self.timeout_s=timeout_s;self.calls=[];self.planning_deadline=None;self.worker=None
        self.mesh_collision=mesh_collision

    def deadline(self):
        deadline=time.monotonic()+self.timeout_s
        return deadline if self.planning_deadline is None else min(deadline,self.planning_deadline)

    def kinematics(self,path,g,opening,*,attached=None,cancel=lambda:None):
        cancel();started=time.monotonic()
        result=self.client.geometry(path,g,self.config,self.calibration,opening,attached,
                                    cancel,self.deadline(),mesh_collision=self.mesh_collision)
        self.worker=result.get('worker')
        self.calls.append({'action':'geometry','pose_count':result['pose_count'],
            'attached':attached is not None,'gpu_seconds':result['geometry_seconds'],
            'roundtrip_seconds':time.monotonic()-started})
        return result

    def closure(self,q,g,compression_feedback_mm,cancel=lambda:None):
        cancel();started=time.monotonic()
        result=self.client.closure(q,g,self.config,self.calibration,compression_feedback_mm,cancel,self.deadline())
        self.worker=result.get('worker')
        self.calls.append({'action':'closure','opening_count':result['opening_count'],
            'gpu_seconds':result['closure_seconds'],'roundtrip_seconds':time.monotonic()-started})
        return result

    def observation_path(self,path,opening,cancel=lambda:None):
        cancel();started=time.monotonic()
        result=self.client.observation_path(path,self.config,self.calibration,opening,cancel,self.deadline())
        self.worker=result.get('worker')
        self.calls.append({'action':'observation_path','pose_count':result['pose_count'],
            'gpu_seconds':result['geometry_seconds'],'roundtrip_seconds':time.monotonic()-started})
        return result

    def lift_ik(self,q,g,cancel=lambda:None):
        cancel();started=time.monotonic()
        result=self.client.lift_ik(q,g,self.config,self.calibration,cancel,
                                   self.deadline())
        self.worker=result.get('worker')
        self.calls.append({'action':'lift_ik','gpu_seconds':result['ik_seconds'],
            'roundtrip_seconds':time.monotonic()-started,
            'position_error_mm':result['position_error_mm'],
            'orientation_error_deg':result['orientation_error_deg']})
        return result

    def report(self):
        return {'backend':'cuda_float64','exact_mesh_contacts':'warp_mesh_float64' if self.mesh_collision else 'FCL','worker':self.worker,
                'calls':list(self.calls),'pose_count':sum(row.get('pose_count',0) for row in self.calls),
                'gpu_seconds':sum(row['gpu_seconds'] for row in self.calls),
                'roundtrip_seconds':sum(row['roundtrip_seconds'] for row in self.calls)}

    def scene_transit(self,start,target,g,*,attached=None,cancel=lambda:None):
        cancel();started=time.monotonic()
        result=self.client.scene_transit(start,target,g,self.config,self.calibration,attached,cancel,self.deadline())
        self.worker=result.get('worker')
        self.calls.append({'action':'scene_transit','attached':attached is not None,
            'gpu_seconds':result['gpu_planning_seconds'],'roundtrip_seconds':time.monotonic()-started})
        return result


def plan_pick_gpu(q,g,c,candidates,run,*,lab=DEFAULT_LAB,cancel=lambda:None,
                  timeout_s=120.,progress=None,reference=None,topk=50,persistent=True,
                  gpu_geometry=False,gpu_collision=True,client=None,geometry_backend=None,
                  selection_policy='legacy',timeopt_timing=False):
    import bottle_pick as pick
    from grasp_preference import rank_middle_candidates
    from grasp_ipc import write_json
    started=time.monotonic();deadline=started+timeout_s
    q=np.asarray(q,float)
    g={**g,'planning_object_margin_m':float(c.get('planning_object_margin_m',.004)),
       'camera_target_collision_check_enabled':c.get('bottle_camera_clearance_check_enabled',True)}
    # Retain the existing bottle body band, then keep model confidence order.
    rows,location=rank_middle_candidates(candidates,g,c)
    if location.get('status')=='enabled':rows=[row for row in rows if row['grasp_location']['in_allowed_body_band']]
    rows=sorted(rows,key=lambda row:row['proposal']['score'],reverse=True)
    reports=[];rejections=[];tested=set();singleton_retries=set()
    owns_client=client is None
    if client is None:client=CuroboClient(run,lab)
    if owns_client:client.persistent=persistent
    if gpu_geometry and geometry_backend is None:
        geometry_backend=GpuGeometryBackend(client,pick.guard.CAL,c,timeout_s=timeout_s,mesh_collision=gpu_collision)
    if geometry_backend is not None:geometry_backend.planning_deadline=deadline
    selection={'input_candidates':len(candidates),'body_band_candidates':len(rows),
               'topk':topk,'policy':('body_band_then_gpu_ik_then_existing_endpoints_then_score_topk'
                                      if selection_policy=='legacy' else 'paper_ik_goalset')}
    try:
        if selection_policy=='paper_ik':
            selection['planning_candidates']=len(rows)
            write_json(Path(run)/'curobo/candidate_selection.json',selection)
        elif rows:
            if progress:progress({'status':'planning','budget_s':timeout_s,
                'candidate_search':{'evaluated_candidates':0},'candidate_count':len(candidates),
                'candidate_index':0,'elapsed_s':time.monotonic()-started,
                'phase':f'GPU 并行检查候选可达性（{len(rows)} 个姿态）'})
            reachability=client.filter(q,g,c,rows,pick.guard.CAL,cancel,deadline)
            write_json(Path(run)/'curobo/reachability.json',reachability)
            reachable=[];endpoint_rejections=[]
            endpoints=[row for row in reachability['candidates']
                       if row['grasp_reachable'] and row['pregrasp_reachable']]
            endpoint_geometry=None
            if geometry_backend is not None and endpoints:
                path=[pose for row in endpoints for pose in (row['pregrasp_deg'],row['grasp_deg'])]
                endpoint_geometry=geometry_backend.kinematics(path,g,c['actual_max_opening_m'],cancel=cancel)
            endpoint_index=0
            for endpoint in reachability['candidates']:
                cancel()
                if time.monotonic()>deadline:raise TimeoutError('候选收敛超过当前规划时间预算')
                if not endpoint['grasp_reachable'] or not endpoint['pregrasp_reachable']:continue
                candidate=rows[endpoint['index']]
                options={}
                if endpoint_geometry is not None:
                    options['kinematics']=endpoint_geometry['samples'][endpoint_index:endpoint_index+2]
                    endpoint_index+=2
                try:
                    pick.robot_collision([endpoint['pregrasp_deg'],endpoint['grasp_deg']],g,
                        opening=c['actual_max_opening_m'],cancel=cancel,stop_on_first=True,**options)
                except RuntimeError as error:
                    endpoint_rejections.append({'proposal':candidate['proposal'],'reason':str(error)})
                    continue
                reachable.append(candidate)
            selection.update(gpu_reachable_candidates=sum(
                row['grasp_reachable'] and row['pregrasp_reachable'] for row in reachability['candidates']),
                endpoint_feasible_candidates=len(reachable),endpoint_rejections=endpoint_rejections,
                gpu_filter_seconds=reachability['gpu_filter_seconds'],
                initialization_seconds=reachability['initialization_seconds'])
            rows=reachable[:topk] if topk>0 else reachable
            selection['planning_candidates']=len(rows)
            write_json(Path(run)/'curobo/candidate_selection.json',selection)
        while rows:
            cancel();batch=rows[:1] if id(rows[0]) in singleton_retries else rows[:40]
            if progress:progress({'status':'planning','budget_s':timeout_s,
                'candidate_search':{'evaluated_candidates':len(tested)},
                'candidate_count':len(candidates),'candidate_index':len(tested),
                'elapsed_s':time.monotonic()-started,'phase':f'GPU 抓取路径规划（{len(batch)} 个目标）'})
            if selection_policy=='paper_ik':
                result=client.plan(q,g,c,batch,pick.guard.CAL,cancel,deadline,
                                   selection_policy='paper_ik')
            else:
                result=client.plan(q,g,c,batch,pick.guard.CAL,cancel,deadline)
            tested.update(id(row) for row in batch)
            reports.append({key:value for key,value in result.items() if 'trajectory' not in key})
            write_json(Path(run)/'curobo/planning_report.json',{'batches':reports,'rejections':rejections})
            if not result['success']:
                index=result.get('goal_index')
                if selection_policy=='paper_ik':
                    if index is None:rows=rows[len(batch):]
                    else:rows=[row for row in rows if row is not batch[index]]
                    continue
                # A reachable grasp can still have an unreachable pregrasp.
                # Remove that grasp only; the remaining goalset is untested.
                if index is not None and 0<=index<len(batch):
                    original=batch[index];rows=[row for row in rows if row is not original]
                elif len(batch)>1:
                    # Goalset search has finite IK seeds and no graph seeding.
                    # Individually reachable targets must not disappear just
                    # because that aggregate search failed. Single-pose calls
                    # also enable cuRobo's normal graph-assisted retries.
                    singleton_retries.update(id(row) for row in batch)
                else:rows=rows[len(batch):]
                continue
            selected=batch[result['goal_index']]
            pre=result['pregrasp_trajectory_deg'];grasp=result['grasp_trajectory_deg']
            route={'profile':'curobo','waypoints':[
                {'name':'pregrasp','joint_deg':pre[-1],'trajectory_deg':pre},
                {'name':'grasp','joint_deg':grasp[-1],'trajectory_deg':grasp}]}
            if timeopt_timing:
                for waypoint,samples,dt in (
                    (route['waypoints'][0],pre,result['pregrasp_sample_dt_s']),
                    (route['waypoints'][1],grasp,result['grasp_sample_dt_s'])):
                    waypoint['trajectory_time_s']=(np.arange(len(samples))*dt).tolist()
            selected={**selected,'gpu_solution':{'pregrasp_deg':pre[-1],'grasp_deg':grasp[-1],
                                                'approach_route':route}}
            try:
                remaining=max(1.,min(120.,deadline-time.monotonic()))
                options={'geometry_backend':geometry_backend} if geometry_backend is not None else {}
                plan=pick.plan_pick(q,g,c,cancel=cancel,timeout_s=remaining,reference=reference,
                                   candidate_provider=lambda *args,**kwargs:[selected],**options)
            except pick.PlanningFailure as error:
                if error.planning_report.get('status')=='timeout':raise
                rejections.append({'proposal':selected['proposal'],'report':error.planning_report})
                original=batch[result['goal_index']]
                rows=[row for row in rows if row is not original]
                continue
            plan['motion_planner']={'backend':'curobo','batches':reports,
                                    'candidate_selection':selection,
                                    'gpu_tested_goals':len(tested),
                                    'candidate_count_after_body_band':selection['body_band_candidates'],
                                    'selected_proposal':selected['proposal'],
                                    'cpu_acceptance_rejections':rejections,
                                    'total_seconds':time.monotonic()-started}
            if geometry_backend is not None:plan['gpu_geometry']=geometry_backend.report()
            plan['planning_seconds']=time.monotonic()-started
            plan['planning_budget_s']=timeout_s
            write_json(Path(run)/'curobo/planning_report.json',plan['motion_planner'])
            return plan
    except TimeoutError as error:
        raise pick.PlanningFailure(str(error),{'status':'timeout',
            'elapsed_s':time.monotonic()-started,'candidate_count':len(candidates),
            'batches':reports,'rejections':rejections,'candidate_selection':selection}) from error
    finally:
        if geometry_backend is not None:geometry_backend.planning_deadline=None
        if owns_client:client.close()
    failure={'status':'no_feasible_gpu_path','elapsed_s':time.monotonic()-started,
             'candidate_count':len(candidates),'batches':reports,'rejections':rejections,
             'candidate_selection':selection}
    write_json(Path(run)/'curobo/planning_report.json',failure)
    if selection_policy=='paper_ik':
        message='Fast IK 选姿态及后续路径未找到通过验收的抓取；详见 curobo/planning_report.json'
    elif not selection.get('gpu_reachable_candidates',0):
        message='GraspGenX 候选未找到同时满足抓取位和预抓取位的 cuRobo 逆解；详见 curobo/reachability.json'
    elif not reports:
        message='cuRobo 可达候选未通过原有端点碰撞检查；详见 curobo/candidate_selection.json'
    elif not rejections:
        message='cuRobo 可达候选的轨迹规划失败；详见 curobo/planning_report.json'
    else:
        message='cuRobo 轨迹未通过原有抓取或路径验收；详见 curobo/planning_report.json'
    raise pick.PlanningFailure(message,failure)
