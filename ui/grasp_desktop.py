#!/usr/bin/env python3
"""Desktop and local command service. Opening the window never sends motion."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import uuid
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import cv2
import numpy as np
from PIL import Image, ImageTk
from grasp_camera import CameraSource,ReplayCamera
from grasp_engine import Engine, check_calibration
from grasp_ipc import RUNTIME, validate_request, write_json, submit


class Desktop:
    def __init__(self, root, offline=False,replay=None):
        self.root = root
        self.offline = offline
        self.instance = uuid.uuid4().hex
        self.stop_event = threading.Event()
        self.busy = False
        self.closing = False
        self.phase = 'idle'
        self.message = '先识别目标，再开始抓取；打开程序不会运动'
        self.inspection = None
        self.robot_status = None
        self.last_result = None
        self.events = []
        self.event_lock = threading.Lock()
        self.cap = None
        self.last_stop_time = 0.
        self.camera = ReplayCamera(replay) if replay else CameraSource(offline)
        self.bottle_result=None
        self.bottle_analyzer=None
        self.tri_analyzer=None
        self.tri_report=None
        self.tri_overlay=None
        self.tri_place_pixel=None
        self.engine = Engine(self.camera, self.stop_event, self.on_event)
        self.worker = None
        self.build()
        self.camera.start()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<Escape>', lambda e: self.stop())
        self.root.after(100, self.tick)
        if not offline:
            self.root.after(1800, lambda: self.request('status'))

    def build(self):
        r = self.root
        # Some local Tk/Xft combinations double even negative pixel font sizes.
        # Measure the actual font, rather than guessing from the scaling value.
        line_height = tkfont.Font(root=r, family='Sans', size=-16).metrics('linespace')
        self.font_scale = min(1., 20. / line_height)
        def font(size, *options):
            return ('Sans', -max(7, round(size * self.font_scale)), *options)
        r.title('PiPER 视觉抓取')
        r.geometry('1400x1100')
        r.minsize(1200, 1000)
        r.configure(bg='#edf2f6')
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#edf2f6')
        style.configure('TLabel', background='#edf2f6', font=font(16))
        style.configure('TButton', font=font(16), padding=(12, 7))
        style.configure('TNotebook.Tab',font=font(16),padding=(8,6))
        style.configure('Accent.TButton', background='#167966', foreground='white')
        style.configure('Title.TLabel', font=font(30, 'bold'), foreground='#133847')
        main = ttk.Frame(r, padding=20)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='PiPER 视觉抓取', style='Title.TLabel').pack(anchor='w')
        ttk.Label(main, text='外卖袋提手  ·  水瓶  ·  包装袋  |  先核对识别，再验证动作').pack(anchor='w', pady=(4, 12))
        self.state_label = ttk.Label(main, text=self.message, wraplength=1080, foreground='#167966')
        self.state_label.pack(anchor='w', pady=(0, 8))
        body = ttk.Frame(main)
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body)
        left.pack(side='left', fill='both', expand=True)
        self.canvas = tk.Canvas(left, width=760, height=475, bg='#152631', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Button-1>', self.select_cap)
        self.camera_label = ttk.Label(left, text='相机准备中', wraplength=780)
        self.camera_label.pack(anchor='w', pady=6)
        self.hint = ttk.Label(left, text='三类验证：点目标，再识别。绿色为物体，蓝色为提手，红十字为部位候选。先核对实体位置；5 mm 验证不会闭爪。', wraplength=780)
        self.hint.pack(anchor='w')
        right = ttk.Frame(body, padding=(18, 0, 0, 0))
        right.pack(side='right', fill='y')
        self.buttons = {}
        notebook=ttk.Notebook(right);notebook.pack(fill='x')
        tri=ttk.Frame(notebook,padding=8);legacy=ttk.Frame(notebook,padding=8)
        notebook.add(tri,text='三类物体验证');notebook.add(legacy,text='原罐体流程')
        self.tri_category=tk.StringVar(value='自动选择三类')
        self.tri_place_mode=tk.StringVar(value='保持朝向')
        self.tri_mouse=tk.StringVar(value='选择抓取目标')
        form=ttk.Frame(tri);form.pack(fill='x');form.columnconfigure(1,weight=1)
        for row,(label,var,values) in enumerate([('目标类别',self.tri_category,['自动选择三类','外卖袋','水瓶','包装袋']),
                                 ('鼠标点选',self.tri_mouse,['选择抓取目标','选择放置位置']),
                                 ('放置要求',self.tri_place_mode,['保持朝向','立放','横放'])]):
            ttk.Label(form,text=label).grid(row=row,column=0,sticky='w',padx=(0,10))
            combo=ttk.Combobox(form,textvariable=var,values=values,state='readonly',width=20,font=font(16));combo.grid(row=row,column=1,sticky='ew',pady=(0,8))
            if var!=self.tri_mouse:combo.bind('<<ComboboxSelected>>',lambda e:self.clear_tri())
        for key,text in [('tri_inspect','① 识别类别与抓取部位'),('tri_accept','② 类别与部位正确'),('tri_reject','识别有误 / 保存纠正记录'),('tri_step','③ 非接触验证：最多 5 mm')]:
            button=ttk.Button(tri,text=text,command=lambda k=key:self.request(k));button.pack(fill='x',pady=(0,7));self.buttons[key]=button
        ttk.Button(tri,text='返回实时画面 / 清除选择',command=self.reset_tri_selection).pack(fill='x')
        ttk.Label(tri,text='新三类目前验证识别与非接触小步。\n闭爪、提起和放置须完成实物接触验收。',wraplength=370).pack(anchor='w',pady=6)
        self.timing_choice=tk.StringVar(value='自适应等待')
        ttk.Combobox(legacy,textvariable=self.timing_choice,values=['自适应等待','原验证等待'],state='readonly',width=25,font=font(16)).pack(fill='x',pady=(0,8))
        self.place_name=tk.StringVar(value='')
        ttk.Label(legacy,text='固定放置点名称（可留空预览）').pack(anchor='w')
        ttk.Entry(legacy,textvariable=self.place_name).pack(fill='x',pady=(0,8))
        for key, text in [('bottles','饮料瓶 / 抓放预览'),('save_place','保存所点桌面为放置点'),('inspect', '① 识别验证罐体'), ('grasp', '② 抓取并提起 5 mm'), ('status', '读取机械臂状态')]:
            b = ttk.Button(legacy, text=text, command=lambda k=key: self.request(k),
                           style='Accent.TButton' if key == 'grasp' else 'TButton')
            b.pack(fill='x', pady=(0, 10))
            self.buttons[key] = b
        tk.Button(right, text='停止后续动作  [Esc]', bg='#b83d42', fg='white', font=font(18, 'bold'),
                  relief='flat', padx=14, pady=14, command=self.stop).pack(fill='x', pady=(6, 16))
        ttk.Label(right, text='状态与识别', font=font(17, 'bold')).pack(anchor='w')
        self.details = tk.Text(right, width=31, height=8, wrap='word', font=font(16),
                               bg='#ffffff', relief='flat', padx=10, pady=10, state='disabled')
        self.details.pack(fill='x', pady=8)
        ttk.Button(right, text='打开使用说明', command=self.open_help).pack(fill='x', pady=4)
        ttk.Button(right, text='打开本轮记录', command=self.open_run).pack(fill='x', pady=4)
        ttk.Label(main, text='保持工作区与验证场景一致；停止按钮是软件停止，硬件急停应保持可达。',
                  foreground='#68584a').pack(anchor='w', pady=(12, 6))
        self.log = tk.Text(main, height=5, wrap='word', bg='#ffffff', relief='flat', padx=10, pady=8,
                           font=font(14), state='disabled')
        self.log.pack(fill='x')
        self.write_log('程序已启动。只读取画面和反馈，不自动使能、归零、松爪或移动。')

    def write_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', time.strftime('%H:%M:%S ') + text + '\n')
        if int(self.log.index('end-1c').split('.')[0]) > 300:
            self.log.delete('1.0', '100.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def on_event(self, event):
        # Worker threads never call Tcl/Tk.
        with self.event_lock:
            self.events.append(event)

    def request(self, action):
        if (self.offline and action not in ('bottles','tri_inspect','tri_accept','tri_reject')) or self.closing:
            return
        try:
            args=dict(cap=self.cap,observation_id=self.inspection.get('observation_id') if self.inspection else None,
                      timing='adaptive' if self.timing_choice.get()=='自适应等待' else 'verified',place_name=self.place_name.get().strip() or None)
            if action.startswith('tri_'):
                args.update(observation_id=self.tri_report['observation_id'] if self.tri_report else None,
                            category={'自动选择三类':'auto','外卖袋':'takeout_bag','水瓶':'bottle','包装袋':'package'}[self.tri_category.get()],
                            place_pixel=self.tri_place_pixel,place_mode={'保持朝向':'keep','立放':'upright','横放':'horizontal'}[self.tri_place_mode.get()])
            if self.offline:
                if not self.busy:self.start_job({'id':uuid.uuid4().hex,'action':action,**args})
            else:submit(action,**args)
        except Exception as e:
            self.write_log(str(e))

    def stop(self):
        self.last_stop_time = time.time()
        self.stop_event.set()
        if self.engine.observation:
            self.engine.observation['used'] = True
        self.inspection = None
        self.clear_tri()
        self.message = '正在停止并等待当前小步结束；保持使能和夹持'
        self.write_log('收到停止请求；本轮识别结果已作废。')

    def select_cap(self, event):
        if self.busy or not hasattr(self, 'image_box'):
            return
        x, y, w, h = self.image_box
        if not x <= event.x < x + w or not y <= event.y < y + h:
            return
        pixel=[min(847,round((event.x-x)*848/w)),min(529,round((event.y-y)*530/h))]
        self.clear_tri()
        if self.tri_mouse.get()=='选择放置位置':
            self.tri_place_pixel=pixel
            self.write_log(f'本次放置位置像素 {pixel}，重新识别时核对桌面与放置要求。')
            return
        self.cap = pixel
        self.inspection = None
        self.bottle_result=None
        self.write_log(f'已选择像素 {self.cap}，可识别物体或保存桌面放置点。')

    def clear_tri(self):
        self.tri_report=None;self.tri_overlay=None
        analyzer=getattr(self,'tri_analyzer',None)
        if analyzer and analyzer.current:analyzer.current['used']=True

    def reset_tri_selection(self):
        if self.busy:return
        self.clear_tri();self.cap=None;self.tri_place_pixel=None

    def start_job(self, request):
        self.busy = True
        self.stop_event.clear()
        action = request['action']
        self.bottle_result=None
        if action=='tri_inspect':self.clear_tri()
        if action in ('inspect', 'grasp', 'prepare','bottles','save_place','view_tilt','view_probe','joint_probe','j1_sweep_30','observation_home','observation_tilt'):
            self.inspection = None
            self.clear_tri()
        if action.startswith('tri_'):
            self.inspection=None;self.engine.observation=None
        def work():
            try:
                check_calibration()
                if request.get('timing'):
                    from grasp_timing import policy
                    self.engine.timing=policy(request['timing'])
                if action == 'status':
                    result = self.engine.status()
                elif action in ('observation_home','observation_tilt'):
                    if self.offline:raise RuntimeError('离线模式不得运动')
                    from j1_sweep_test import ObservationReposition
                    self.engine.observation=None
                    controller=ObservationReposition(self.camera,self.stop_event,self.on_event,kind='home' if action=='observation_home' else 'tilt')
                    try:result=controller.execute()
                    finally:self.engine.run=controller.run
                elif action=='j1_sweep_30':
                    if self.offline:raise RuntimeError('离线模式不得运动')
                    from j1_sweep_test import J1Sweep
                    self.engine.observation=None
                    controller=J1Sweep(self.camera,self.stop_event,self.on_event)
                    try:result=controller.execute()
                    finally:self.engine.run=controller.run
                elif action=='joint_probe':
                    if self.offline:raise RuntimeError('离线模式不得运动')
                    from joint_response_probe import JointResponseProbe
                    self.engine.observation=None
                    controller=JointResponseProbe(self.camera,self.stop_event,self.on_event)
                    try:
                        if request.get('return_run'):result=controller.return_from_record(request['return_run'])
                        else:result=controller.execute(request['joint'],request.get('degrees',5.))
                    finally:self.engine.run=controller.run
                elif action in ('view_tilt','view_probe'):
                    from observation_tilt import ObservationTilt
                    self.engine.observation=None
                    amount=request.get('degrees',.8)
                    count=round(amount/.4)
                    if not 1<=count<=5 or abs(count*.4-amount)>1e-6:
                        raise ValueError('观察运动必须为 1–5 个 0.4° 小步')
                    steps=[]
                    for _ in range(count):
                        self.engine.cancel_check()
                        controller=ObservationTilt(self.camera,self.stop_event,self.on_event)
                        try:steps.append(controller.execute(.4,single_segment_probe=action=='view_probe'))
                        finally:self.engine.run=controller.run
                    result={**steps[-1],'initial_deg':steps[0]['initial_deg'],'steps':steps}
                elif action.startswith('tri_'):
                    from multiclass_grasp import MultiClass
                    if self.tri_analyzer is None:self.tri_analyzer=MultiClass()
                    if action=='tri_inspect':
                        self.engine.run=ROOT/'results/desktop_grasp'/('three_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
                        self.on_event({'phase':'recognizing','message':'正在读取 RGB-D 并运行目标检测与部位分割，首次加载稍慢'})
                        if self.offline:f=self.camera.frame()
                        else:
                            from multiclass_trial import ObservationCapture
                            capture=ObservationCapture(self.camera,self.stop_event,self.on_event)
                            with capture.connection():f,_=capture.capture()
                        result=self.tri_analyzer.analyze(f,self.engine.run,request.get('category','auto'),request.get('cap'),
                                                       request.get('place_pixel'),request.get('place_mode','keep'),self.offline,self.engine.cancel_check)
                    elif action in ('tri_accept','tri_reject'):
                        result=self.tri_analyzer.feedback(request['observation_id'],action=='tri_accept',request.get('note',''))
                    elif action=='tri_step':
                        if self.offline:raise RuntimeError('离线模式不得运动')
                        from multiclass_trial import NoncontactTrial
                        trial=NoncontactTrial(self.camera,self.stop_event,self.on_event)
                        result=trial.run_trial(self.tri_analyzer.current,request['observation_id'])
                elif action in ('bottles','save_place'):
                    self.engine.observation=None
                    self.engine.run=ROOT/'results/desktop_grasp'/('preview_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
                    self.engine.run.mkdir(parents=True)
                    if self.offline:
                        if action!='bottles':raise RuntimeError('离线模式不保存真机放置点')
                        f=self.camera.frame()
                    else:
                        with self.engine.connection():f,_=self.engine.capture()
                    if action=='bottles':
                        from bottle_preview import BottlePreview
                        if self.bottle_analyzer is None:self.bottle_analyzer=BottlePreview()
                        result=self.bottle_analyzer.analyze(f,self.engine.run,request.get('cap'),request.get('place_name'),cancel=self.engine.cancel_check)
                    else:
                        from bottle_perception import cloud_from_frame,fit_table
                        from bottle_planning import save_location
                        import guarded_can_approach as guard
                        cap=request.get('cap');name=request.get('place_name')
                        if cap is None or not name:raise RuntimeError('先填写放置点名称并点击空桌面')
                        cloud,_=cloud_from_frame(f,guard.camera(f['joint_deg']));table=fit_table(cloud)
                        point=guard.points_base([cap],f['depth'],f['joint_deg'],.05)[0]
                        if not np.isfinite(point).all() or abs(point@np.array(table['normal'])+table['offset'])>.005:
                            raise RuntimeError('所选像素不在可靠桌面上，未保存')
                        result=save_location(name,point,table['normal'],source={'frame_timestamp_s':float(f['timestamp_s']),'joint_deg':f['joint_deg'].tolist(),'pixel':cap})
                elif action == 'inspect':
                    result = self.engine.inspect(request.get('cap'), request.get('reference_dir'))
                elif action == 'prepare':
                    from grasp_prepare import Preparation
                    preparation = Preparation(self.camera, self.stop_event, self.on_event)
                    self.engine.observation = None
                    try:
                        result = preparation.prepare(request.get('cap'), request.get('reference_dir'))
                    finally:
                        self.engine.run = preparation.run
                else:
                    result = self.engine.grasp(request['observation_id'])
                response = {'ok': True, 'action': action, 'result': result}
            except Exception as e:
                response = {'ok': False, 'action': action, 'error': str(e)}
            write_json(RUNTIME / 'responses' / (request['id'] + '.json'), response)
            self.on_event({'phase': 'job_finished', 'message': '', 'response': response})
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def poll_mailbox(self):
        raise_file = RUNTIME / 'RAISE.json'
        if raise_file.exists():
            raise_file.unlink(missing_ok=True)
            self.root.deiconify()
            self.root.lift()
        stop = RUNTIME / 'STOP.json'
        if stop.exists():
            try:
                info = json.loads(stop.read_text())
                if info.get('instance') == self.instance:
                    self.stop()
            finally:
                stop.unlink(missing_ok=True)
        for path in sorted((RUNTIME / 'requests').glob('*.json')):
            try:
                request = json.loads(path.read_text())
                validate_request(request, self.instance, self.busy or self.closing)
                if request['time'] <= self.last_stop_time:
                    raise ValueError('停止前提交的请求已取消，不会继续执行')
                if self.offline and request.get('action') not in ('bottles','tri_inspect','tri_accept','tri_reject'):
                    raise ValueError('离线检查不允许操作硬件')
                if request.get('id') != path.stem:
                    raise ValueError('请求编号不一致')
                self.start_job(request)
            except Exception as e:
                write_json(RUNTIME / 'responses' / path.name, {'ok': False, 'error': str(e)})
            finally:
                path.unlink(missing_ok=True)

    def drain_events(self):
        with self.event_lock:
            events, self.events = self.events, []
        for event in events:
            if event['phase'] == 'job_finished':
                self.busy = False
                response = event['response']
                self.last_result = response
                if self.stop_event.is_set() and self.engine.observation:
                    self.engine.observation['used'] = True
                if response['ok']:
                    if response['action'] == 'status':
                        self.robot_status = response['result']
                        self.message = '机械臂反馈已读取。' + ('夹爪可能仍持有物体，请先放稳再准备下一轮。'
                            if self.robot_status['gripper']['opening_mm'] < 84 else '可以识别当前罐体。')
                        self.phase = 'idle'
                    elif response['action'] == 'inspect' and not self.stop_event.is_set():
                        self.inspection = response['result']
                    elif response['action']=='bottles':
                        self.bottle_result=response['result']
                        self.phase='preview'
                        feasible=sum(p['status']=='preview_feasible' for p in self.bottle_result['plans'])
                        self.message=f'饮料瓶预览：{len(self.bottle_result["objects"])} 个尺寸候选，{feasible} 个可行路径；未发送运动指令。'
                    elif response['action']=='save_place':
                        self.message='固定放置点已保存；搬运路线需要另行预览与实机验收。'
                    elif response['action']=='tri_inspect':
                        self.tri_report=response['result'];self.phase='preview'
                        self.tri_overlay=cv2.imread(str(Path(self.tri_report['run'])/'preview.png'))
                        self.message='三类识别快照已生成，请核对类别、蓝色提手区域和红色抓取点。'
                        if self.stop_event.is_set():
                            self.clear_tri();self.message='识别已被停止，本轮观测不可用于动作。'
                    elif response['action'] in ('tri_accept','tri_reject'):
                        self.message='核对记录已保存。'+('可检查非接触小步是否满足条件。' if response['result']['correct'] else '请调整摆放或点选后重新识别。')
                    elif response['action']=='tri_step':
                        self.clear_tri();self.message='非接触小步已验证；重新识别后查看下一步。'
                    elif response['action'] in ('view_tilt','view_probe'):
                        self.clear_tri();self.message='J5 抬头小步已验证，请检查瓶盖和瓶底是否完整可见。'
                    elif response['action']=='joint_probe':
                        self.clear_tri();self.message=f'J{response["result"]["joint"]} 往返测试通过，已核对实际反馈与画面。'
                    elif response['action']=='j1_sweep_30':
                        self.clear_tri();self.message=f'J1 已转动 {response["result"]["measured_delta_deg"]:.3f}°，保持终点。'
                    elif response['action'] in ('observation_home','observation_tilt'):
                        self.clear_tri();self.message='观察方向调整完成，重新检查完整瓶体。'
                else:
                    self.inspection = None
                    self.phase = 'stopped'
                    self.message = response['error']
                self.write_log(self.message)
            else:
                self.phase = event['phase']
                self.message = event['message']
                if event['phase'] != 'moving':
                    self.write_log(event['message'])

    def preview(self):
        try:
            f = self.camera.frame()
            color = f['color'].copy()
            if self.tri_overlay is not None:color=self.tri_overlay.copy()
            if self.cap:
                cv2.drawMarker(color, tuple(self.cap), (0, 220, 255), cv2.MARKER_CROSS, 20, 2)
            if self.inspection:
                a, b, c, d = self.inspection['geometry']['reference_roi']
                cv2.rectangle(color, (a, b), (c, d), (70, 230, 130), 2)
            if self.bottle_result:
                for g in self.bottle_result['objects']:
                    a,b,c,d=g['bbox'];cv2.rectangle(color,(a,b),(c,d),(70,230,130),2)
            width = self.canvas.winfo_width(); height = self.canvas.winfo_height()
            scale = min(width / 848, height / 530)
            w, h = max(1, int(848 * scale)), max(1, int(530 * scale))
            x, y = (width - w) // 2, (height - h) // 2
            self.image_box = (x, y, w, h)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)).resize((w, h)))
            self.canvas.delete('all')
            self.canvas.create_image(x, y, anchor='nw', image=self.photo)
            label='识别快照（核对后重新识别）' if self.tri_overlay is not None else ('离线回放' if self.offline else 'RGB-D 实时画面')
            self.camera_label.configure(text=f'● {label}  |  {self.camera.source}  |  848 × 530')
            return True
        except Exception as e:
            self.camera_label.configure(text='● ' + str(e))
            if hasattr(self, 'photo'):
                self.canvas.delete('all')
            self.canvas.delete('notice')
            self.canvas.create_text(30, 35, anchor='nw', text='相机未就绪\n' + str(e), fill='white',
                                    font=('Sans', -max(7, round(18 * self.font_scale))), width=650, tags='notice')
            return False

    def tick(self):
        self.drain_events()
        self.poll_mailbox()
        camera_ok = self.preview()
        self.state_label.configure(text=self.message)
        for action, button in self.buttons.items():
            usable = not self.busy and not self.closing and not self.offline
            if action=='bottles':usable=not self.busy and not self.closing and camera_ok
            if action=='tri_inspect':usable=not self.busy and not self.closing and camera_ok
            if action in ('tri_accept','tri_reject'):usable=not self.busy and not self.closing and bool(self.tri_report)
            if action=='tri_step':
                usable=False
                if not self.busy and not self.closing and self.tri_report and self.tri_analyzer:
                    try:
                        from multiclass_trial import validate_trial
                        validate_trial(self.tri_analyzer.current,self.tri_report['observation_id']);usable=camera_ok
                    except RuntimeError:pass
            if action=='save_place':usable &= camera_ok and bool(self.cap) and bool(self.place_name.get().strip())
            if action == 'inspect':
                usable &= camera_ok
            if action == 'grasp':
                ob = self.engine.observation
                usable &= (camera_ok and bool(self.inspection and self.inspection.get('can_start'))
                           and bool(ob and not ob['used'] and 0 <= time.time() - ob['time'] < 60))
            button.configure(state='normal' if usable else 'disabled')
        lines = ['执行：原验证罐体 / 提起 5 mm','新瓶型：识别、抓取与放置预览', '等待：'+self.timing_choice.get()]
        if self.tri_report:
            r=self.tri_report;labels={'takeout_bag':'外卖袋','bottle':'水瓶','package':'包装袋','ambiguous':'类别待核对'}
            lines=['三类验证 / '+('离线' if r['offline'] else '实时采样'),'本次筛选：'+labels.get(r['category'],'自动'),
                   '推理：'+r['network']['device']+f" / {r['network']['inference_s']:.2f} s"]
            for item in r['objects'][:3]:lines.append(item['id']+' '+labels.get(item['category'],item['category']))
            if r['candidate']:lines+=['部位：'+r['candidate']['part'],'位置 mm：'+' / '.join(f'{v*1000:.1f}' for v in r['candidate']['contact_surface_m'])]
            lines+=r['reasons'][:2]
            if r['plan']:lines+=[f"非接触候选：{r['plan']['distance_m']*1000:.1f} mm",'闭爪/搬运尚待接触验收']
        if self.bottle_result:
            for i,g in enumerate(self.bottle_result['objects'][:2]):
                lines += [f'瓶 {i+1}：直径 {g["radius_m"]*2000:.1f} mm',f'高度 {g["height_m"]*1000:.1f} mm',f'夹爪可容纳：{"是" if g["fits_gripper"] else "否"}']
            for p in self.bottle_result['plans'][:1]:
                lines += ['路径：'+('预览可行，待实机验证' if p['best'] else '未找到可行路径')]
                if p['best'] and p['best'].get('outside_validated_joint_region'):lines += ['包含未验证的关节区域']
                if not p['best'] and p['rejections']:lines += [p['rejections'][0]]
        if self.robot_status:
            s = self.robot_status['state']
            lines += ['', '上次反馈 ' + time.strftime('%H:%M:%S', time.localtime(s['timestamps'][0])),
                      '六轴使能：' + ''.join('1' if x['enabled'] else '0' for x in s['motors']),
                      f'夹爪反馈：{self.robot_status["gripper"]["opening_mm"]:.1f} mm', '（反馈数字，不等于实际开口）']
        if self.inspection:
            g = self.inspection['geometry']
            lines += ['', '目标基座坐标 / mm：', '  '.join(f'{x * 1000:.1f}' for x in g['top_center_m']),
                      f'拟合误差：{g["body_rms_mm"]:.2f} mm', f'有效深度：{g["depth_consensus_fraction"]:.0%}']
        contents='\n'.join(lines)
        if self.details.get('1.0','end-1c')!=contents:
            self.details.configure(state='normal');self.details.delete('1.0','end')
            self.details.insert('end',contents);self.details.configure(state='disabled')
        write_json(RUNTIME / 'status.json', {'heartbeat': time.time(), 'instance': self.instance,
                    'pid': os.getpid(), 'busy': self.busy, 'phase': self.phase, 'message': self.message,
                    'camera_ok': camera_ok, 'camera_source': self.camera.source, 'inspection': self.inspection,
                    'robot': self.robot_status, 'run': str(self.engine.run) if self.engine.run else None,
                    'last_result': self.last_result, 'offline': self.offline})
        if self.closing and not self.busy:
            self.camera.quit.set()
            if self.tri_analyzer:self.tri_analyzer.close()
            self.root.destroy()
            return
        self.root.after(200, self.tick)

    def open_help(self):
        subprocess.Popen(['xdg-open', str(ROOT / 'docs/视觉抓取桌面程序使用说明.md')])

    def open_run(self):
        path = self.engine.run or ROOT / 'results/desktop_grasp'
        path.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(['xdg-open', str(path)])

    def close(self):
        self.closing = True
        if self.busy:
            self.stop()
        self.message = '正在关闭；保持夹爪和机械臂当前使能状态'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--replay',type=Path,help='离线显示已记录 RGB-D，不连接任何硬件')
    parser.add_argument('--smoke-test', action='store_true', help='离线构建窗口后退出，不连接硬件')
    args = parser.parse_args()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for name in ['requests', 'responses']:
        (RUNTIME / name).mkdir(exist_ok=True)
    lock = (RUNTIME / 'desktop.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        write_json(RUNTIME / 'RAISE.json', {'time': time.time()})
        print('PiPER 视觉抓取窗口已运行。', flush=True)
        return
    root = tk.Tk()
    # The host's very high inherited Xft DPI otherwise makes Tk's point fonts
    # overflow fixed pixel geometry, as in the original SDK UI.
    root.tk.call('tk', 'scaling', min(float(root.tk.call('tk', 'scaling')), 1.5))
    app = Desktop(root, args.offline or args.smoke_test or bool(args.replay),args.replay)
    signal.signal(signal.SIGTERM, lambda *_: app.close())
    signal.signal(signal.SIGINT, lambda *_: app.close())
    if args.smoke_test:
        root.after(2000, app.close)
    root.mainloop()
    if app.camera.thread:
        app.camera.thread.join(timeout=12)
    lock.close()


if __name__ == '__main__':
    main()
