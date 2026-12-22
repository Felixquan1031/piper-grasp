"""Bounded opening-only check. Never sends arm joint or zero/reset commands."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from piper_gripper import diagnostics
from piper_sdk import C_PiperInterface_V2
from eye_in_hand_toolkit.jog_control import read_state, check_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--open-mm', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--initialize-disabled', action='store_true', help='Use the vendor gripper-only disabled initialization sequence, only if no fault is reported')
    a = p.parse_args()
    if not 5 <= a.open_mm <= 100:
        raise ValueError('Opening command must be in 5..100 mm and within the queried controller range')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / '.piper-ui.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r = C_PiperInterface_V2('can0', judge_flag=False)
    events = []
    def emit(e):
        e = {'time': time.time(), **e}
        events.append(e)
        with (a.output / 'gripper_actions.jsonl').open('a') as f:
            f.write(json.dumps(e) + '\n')
        print(json.dumps(e), flush=True)
    try:
        r.ConnectPort(piper_init=False)
        time.sleep(1.2)
        s = read_state(r); check_state(s)
        return diagnostics.open_step(r, a, emit, s, read_state, check_state)
    except Exception as e:
        emit({'event': 'aborted', 'reason': str(e)})
        # Opening-only probe: on failure cancel the gripper enable request.
        # Never disable the six supporting arm joints.
        diagnostics.cancel_open(r, a)
        emit({'event': 'cancel_gripper_enable', 'arm_disable_sent': False})
        raise
    finally:
        r.DisconnectPort()
        lock.close()


if __name__ == '__main__':
    main()
