"""GPU queue extension; shared runner and GPU sources are imported unchanged."""
import argparse
import os
from pathlib import Path
import ssl
import time
from aiohttp import web

if __package__:
    from .queue_runner import QueueRunner,create_app
    from .gpu_pickup_contract import BACKEND,preflight as gpu_preflight
else:
    from queue_runner import QueueRunner,create_app
    from gpu_pickup_contract import BACKEND,preflight as gpu_preflight


class GpuQueueRunner(QueueRunner):
    def preflight(self,action=None):
        result=super().preflight(action)
        if self.hardware_check and action in (None,'grasp_bottle','grasp_bag'):
            contract=gpu_preflight(self.project)
            result['checks']['gpu_entry_points']=contract['ready']
            result['conflicts'].extend(contract['errors'])
            result['ready']=result['ready'] and contract['ready']
        return result

    def hello(self,request,host):
        result=super().hello(request,host)
        result.update(supports_gpu_pregrasp=True,grasp_execution_backend=BACKEND,
            gpu_grasp_pipeline=gpu_preflight(self.project))
        return result

    async def execute(self,job,argv):
        if job.get('deferred_placement') and job['action'] in ('grasp_bottle','grasp_bag'):
            # Only replace our adapter. Legacy validation, speed and other actions stay as-is.
            expected=Path(__file__).with_name('deferred_grasp.py')
            if len(argv)<2 or Path(argv[1])!=expected:
                job.update(state='failed',phase='failed',finished_at=time.time(),
                    error={'code':'GPU_ADAPTER_MISMATCH','message':'预抓适配器入口不一致，未执行动作'})
                self.active=None;self.persist();await self.emit({'type':'completed',**job});return
            argv=list(argv);argv[1]=str(Path(__file__).with_name('gpu_deferred_grasp.py'))
            job.update(execution_backend=BACKEND,gpu_entry='bottle_pick.py' if job['action']=='grasp_bottle' else 'bag_graspgenx_pick.py')
            self.persist()
        await super().execute(job,argv)

    async def emit(self,event):
        job=self.jobs.get(event.get('job_id'))
        if job and job.get('execution_backend'):
            event={**event,'execution_backend':job['execution_backend'],'gpu_entry':job['gpu_entry']}
        await super().emit(event)


def main():
    p=argparse.ArgumentParser()
    for name in ('project','store','cert','key'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    import fcntl
    a.store.mkdir(parents=True,exist_ok=True)
    lock=open(a.store/'instance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runner=GpuQueueRunner(a.project,a.store,os.environ.get('PIPER_RUNNER_TOKEN',''));runner.process_lock=lock
    tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.minimum_version=ssl.TLSVersion.TLSv1_2;tls.load_cert_chain(a.cert,a.key)
    web.run_app(create_app(runner),host=a.host,port=a.port,ssl_context=tls,access_log=None)


if __name__=='__main__':main()
