"""High-table attempt journal. It owns no motor, CAN or camera interface."""
from contextlib import contextmanager
import json
from pathlib import Path
import time

from grasp_ipc import write_json


class PlanRejected(RuntimeError):
    pass


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def stage(arm, name):
    """Only phase boundaries are recorded, never individual feedback samples."""
    entry = getattr(arm, 'table_task', None)
    if entry is not None and entry.get('stage') != name:
        entry.update(stage=name, time=time.time())
        write_json(arm.run/'task.json', entry)


def read_task(folder):
    path = folder/'task.json'
    return json.loads(path.read_text()) if path.is_file() else None


def stopped_at(folder, *phases):
    """A new record always takes precedence over legacy exception strings."""
    item = read_task(folder)
    return (item is not None and item['status']=='stopped' and item['stage'] in phases
            and item.get('reason')!='cancelled' and item['boot_id']==boot_id() and item['attempt']==folder.name
            and not (folder/'STOP').exists() and not (folder/'result.json').exists())


@contextmanager
def attempt(arm, execute, source=None):
    prior = read_task(source) if source else None
    entry = dict(task_id=prior['task_id'] if prior else (source or arm.run).name,
                 attempt=arm.run.name, source=source.name if source else None,
                 boot_id=boot_id(), status='running' if execute else 'preview')
    arm.table_task = entry
    try:
        stage(arm,'start')
        yield
    except Exception as error:
        from bottle_controller import stale_feedback
        from bottle_high_table_geometry import PatchClearanceError
        from common import StopRequested
        reason = ('cancelled' if isinstance(error, StopRequested) else
                  'stale' if stale_feedback(error) else
                  'clearance' if isinstance(error, PatchClearanceError) else
                  'planning' if isinstance(error, PlanRejected) else 'error')
        entry.update(status='stopped' if execute else 'preview_failed', reason=reason, error=str(error))
        raise
    else:
        entry.update(status='completed' if execute else 'preview')
    finally:
        arm.additional_scene_check = arm.table_task = None
        entry['time'] = time.time()
        write_json(arm.run/'task.json', entry)
