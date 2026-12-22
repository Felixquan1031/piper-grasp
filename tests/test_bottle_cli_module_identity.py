"""Exercise real script loading and GPU rejection without cameras or CAN."""
from pathlib import Path
import subprocess
import sys
import textwrap


ROOT=Path(__file__).resolve().parents[1]


def test_cli_gpu_failure_uses_the_entry_exception_and_retries_position_two():
    script=textwrap.dedent('''\
        import contextlib
        import io
        from pathlib import Path
        import runpy
        import sys
        import tempfile
        import threading
        from types import SimpleNamespace
        import numpy as np

        root=Path.cwd()
        entry=root/'examples/piper_samples/bottle_pick.py'
        sys.path[:0]=[str(entry.parent),str(root/'scripts'),str(root/'src')]
        # --help exits before desktop checks, camera/CAN setup or motion.
        sys.argv=[str(entry),'--help']
        with contextlib.redirect_stdout(io.StringIO()):
            try:runpy.run_path(str(entry),run_name='__main__')
            except SystemExit as error:assert error.code==0
        pick=sys.modules.get('bottle_pick')
        assert pick is not None, 'CLI entry has no canonical module alias'
        assert pick.PlanningFailure.__module__=='__main__', 'GPU and CLI loaded separate exception types'

        import curobo_bridge
        import grasp_preference
        grasp_preference.rank_middle_candidates=lambda *args:([],{'status':'disabled'})
        first={'timestamp_s':1.};second={'timestamp_s':2.}
        search=SimpleNamespace(independent_observation_used=False,matches=lambda frame:False)
        calls=[];retries=[]
        def recover(arm,error,run,client,config,stop,**kwargs):
            assert isinstance(error,pick.PlanningFailure)
            assert error.planning_report['status']=='no_feasible_gpu_path'
            assert kwargs['observation_frame'] is first
            retries.append(error)
            search.independent_observation_used=True
            return {},second,np.ones(6)
        pick.recover_bottle_geometry=recover
        def planner(geometry,frame,q,config,remaining,cancel):
            calls.append(frame)
            if frame is first:
                # Actual bridge code raises its native PlanningFailure. Empty
                # candidates avoid GPU workers, kinematics and hardware access.
                return curobo_bridge.plan_pick_gpu(q,geometry,config,[],run,
                    client=object(),timeout_s=remaining)
            return {'source':'position_2'}
        config={'allow_observation_reposition':True,'bottle_active_perception':{
            'enabled':True,'max_extra_views':2,'observation_joint_deg':[0,2,-2,0,0,0]}}
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            geometry,plan,frame,q=pick.plan_bottle_observations(
                SimpleNamespace(cancel_check=lambda:None),{},first,np.zeros(6),run,None,
                config,None,threading.Event(),search,planner,execute=True,timeout_s=120.)
        assert calls==[first,second] and len(retries)==1
        assert plan['source']=='position_2' and frame is second
        print('CLI/GPU exception identity and second-position retry passed; no hardware accessed.')
    ''')
    result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,
        capture_output=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
