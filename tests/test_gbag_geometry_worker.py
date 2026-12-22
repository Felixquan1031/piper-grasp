"""Geometry IPC must preserve collision and stop errors; no CAN connection."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import gbag
from gbag_geometry_worker import GeometryWorker


def test_remote_geometry_preserves_results_collision_errors_and_dead_worker():
    c=gbag.load_config(gbag.CONFIG)
    geometry={'table':{'normal':[0,0,1],'offset':0},'body_lower_m':[3,3,0],
              'body_upper_m':[3.2,3.2,.2],'contact_surface_m':[3.1,3.1,.3],
              'handle_points_m':[[3.1,3.1,.3]],'grasp_j1_deg':0}
    worker=GeometryWorker()
    try:
        scene=worker.scene(geometry,c,np.eye(4))
        scene.check(np.zeros(6),.07)
        scene.grasp=np.eye(4);scene.g=geometry
        sweep=scene.swept(release_sliding_contact=True)
        q=gbag.configured_waypoints(c)[1];q[0]=0
        with pytest.raises(RuntimeError,match='table:link'):
            sweep.check(q,0.)
        worker.process.terminate();worker.process.join(timeout=3)
        with pytest.raises(RuntimeError,match='进程已退出'):scene.check(np.zeros(6),.07)
    finally:worker.close()


def test_stop_request_prevents_dispatch_to_worker():
    stop=[False]
    def cancel():
        if stop[0]:raise gbag.StopRequested('test stop')
    worker=GeometryWorker(cancel)
    try:
        stop[0]=True
        with pytest.raises(gbag.StopRequested):worker.call('invalid')
    finally:worker.close()
