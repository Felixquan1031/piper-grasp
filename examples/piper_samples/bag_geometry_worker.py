"""Isolate CPU-heavy geometry from the SDK's Python CAN receive thread.

The worker never constructs a camera/controller or connects to CAN. The parent
alone actuates; it waits cooperatively and still validates fresh feedback before
commands. Geometry results cannot waive controller faults or freshness limits.
"""
import multiprocessing as mp
import time
import traceback
import numpy as np


def _serve(connection,cancelled):
    import bag_pick as gbag
    scenes={};serial=0
    connection.send({'ok':True,'value':'ready'})
    while True:
        try:operation,args,kwargs=connection.recv()
        except EOFError:break
        if operation=='close':break
        def check():
            if cancelled.is_set():raise gbag.StopRequested('几何检查已取消')
        try:
            if operation=='plan':
                last_progress=[-float('inf')]
                def progress(update):
                    now=time.monotonic()
                    if update.get('force') or now-last_progress[0]>=5.:
                        connection.send({'progress':update})
                        last_progress[0]=now
                q,g,c=args;plan=gbag.plan_pick(q,g,c,cancel=check,progress=progress,**kwargs)
                value={'plan':plan,'geometry':g}
            elif operation=='table_resume_plan':
                from gbag3_resume_place import plan_resume
                value=plan_resume(*args,cancel=check,**kwargs)
            elif operation=='probe':
                value=gbag.plan_probe(*args,cancel=check,**kwargs)
            elif operation=='scene':
                serial+=1;scenes[serial]=gbag.BagScene(*args);value=serial
            elif operation=='swept':
                serial+=1;scenes[serial]=scenes[args[0]].swept(**kwargs);value=serial
            elif operation=='set':
                ident,name,value=args;setattr(scenes[ident],name,value);value=None
            elif operation=='check':
                ident,*rest=args;check();scenes[ident].check(*rest,**kwargs);value=None
            elif operation=='path':
                ident,*rest=args;scenes[ident].path(*rest,cancel=check,**kwargs);value=None
            else:raise ValueError('未知几何操作：'+operation)
            connection.send({'ok':True,'value':value})
        except Exception as error:
            details={key:getattr(error,key) for key in ('planning_report','collision_joint_deg','path_fraction') if hasattr(error,key)}
            connection.send({'ok':False,'type':type(error).__name__,'error':str(error),'details':details,
                             'traceback':traceback.format_exc()})
    connection.close()


class GeometryWorker:
    def __init__(self,cancel=lambda:None):
        context=mp.get_context('spawn')
        self.connection,child=context.Pipe();self.cancelled=context.Event();self.cancel=cancel
        self.process=context.Process(target=_serve,args=(child,self.cancelled),daemon=True)
        self.process.start();child.close();self.closed=False
        try:self._receive(30.)
        except BaseException:self.close();raise

    def _receive(self,timeout):
        deadline=None if timeout is None else time.monotonic()+timeout
        last_reply=time.monotonic()
        while True:
            try:self.cancel()
            except BaseException:
                self.cancelled.set();raise
            now=time.monotonic()
            if ((deadline is not None and now>deadline)
                    or (deadline is None and now-last_reply>150.)):
                self.cancelled.set();raise TimeoutError('几何进程响应超时，未允许继续运动')
            # poll waits without holding the GIL, leaving SDK RX free to drain.
            if self.connection.poll(.01):
                try:reply=self.connection.recv()
                except EOFError:raise RuntimeError('几何进程意外退出，未允许继续运动')
                last_reply=time.monotonic()
                if 'progress' in reply:
                    print(reply['progress']['message'],flush=True)
                    continue
                if reply['ok']:return reply['value']
                if reply['type']=='BagPlanningFailure':
                    from bag_pick import BagPlanningFailure
                    error=BagPlanningFailure(reply['error'],reply['details']['planning_report'])
                else:
                    from bag_pick import StopRequested
                    kind={'ValueError':ValueError,'TimeoutError':TimeoutError,
                          'StopRequested':StopRequested}.get(reply['type'],RuntimeError)
                    error=kind(reply['error'])
                for key,value in reply['details'].items():setattr(error,key,value)
                raise error
            if not self.process.is_alive():raise RuntimeError('几何进程已退出，未允许继续运动')

    def call(self,operation,*args,timeout=150.,**kwargs):
        if self.closed:raise RuntimeError('几何进程已关闭')
        self.cancel()
        if not self.process.is_alive():raise RuntimeError('几何进程已退出，未允许继续运动')
        self.cancelled.clear()
        try:self.connection.send((operation,args,kwargs))
        except (BrokenPipeError,EOFError,OSError) as error:
            raise RuntimeError('几何进程连接已断开，未允许继续运动') from error
        return self._receive(timeout)

    def plan(self,q,g,c,timeout_s):
        result=self.call('plan',q,g,c,timeout_s=timeout_s,
                         timeout=None if timeout_s is None else timeout_s+10.)
        g.clear();g.update(result['geometry']);return result['plan']

    def scene(self,g,c,pose):
        return SceneProxy(self,self.call('scene',g,c,pose))

    def close(self):
        if self.closed:return
        self.closed=True;self.cancelled.set()
        try:
            if self.process.is_alive():self.connection.send(('close',(),{}))
        except (BrokenPipeError,EOFError,OSError):pass
        self.process.join(timeout=2.)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=2.)
        self.connection.close()


class SceneProxy:
    def __init__(self,worker,ident):self.worker,self.ident=worker,ident
    @property
    def grasp(self):raise AttributeError('remote scene pose is write-only')
    @grasp.setter
    def grasp(self,value):self.worker.call('set',self.ident,'grasp',np.asarray(value))
    @property
    def g(self):raise AttributeError('remote scene geometry is write-only')
    @g.setter
    def g(self,value):self.worker.call('set',self.ident,'g',value)
    def check(self,q,opening,**kwargs):self.worker.call('check',self.ident,q,opening,**kwargs)
    def path(self,a,b,opening,cancel,**kwargs):
        cancel();self.worker.call('path',self.ident,a,b,opening,**kwargs);cancel()
    def swept(self,**kwargs):return SceneProxy(self.worker,self.worker.call('swept',self.ident,**kwargs))
