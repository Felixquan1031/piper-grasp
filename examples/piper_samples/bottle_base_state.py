"""Read Go2 battery state only. Scene registration uses the wrist camera."""
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen, TimeoutExpired


def check_report(report, now):
    if not 0 <= now - report['stamp'] < .25:
        raise RuntimeError('电量反馈过期')
    if not 30 <= report['soc'] <= 100:
        raise RuntimeError(f"电量不足或读数无效，当前 {report['soc']}%")


def observe(run):
    # Unitree DDS is available in the Jetson system interpreter only.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, 'eth0')
    channel = ChannelSubscriber('rt/lowstate', LowState_)
    latest = None

    def receive(message):
        nonlocal latest
        latest = dict(stamp=time.monotonic(), soc=message.bms_state.soc)

    owner = os.getppid()
    channel.Init(receive, 1)
    try:
        tmp = run/'.battery.tmp'
        while owner != 1 and os.getppid() == owner and not (run/'monitor.done').exists():
            if latest is not None:
                tmp.write_text(json.dumps(latest))
                tmp.replace(run/'battery.json')
            time.sleep(.04)
    finally:
        channel.Close()


@contextmanager
def monitor(run):
    command = """
unset PYTHONNOUSERSITE
cd "$HOME/go2_ws_telemetry" || exit 1
source "$HOME/unitree_ros2/setup.sh" >/dev/null || exit 1
export PYTHONPATH="$HOME/go2_ws_telemetry/vendor:$HOME/unitree_sdk2_python-master:${PYTHONPATH:-}"
exec /usr/bin/python3 -Bu "$1" "$2"
"""
    path = run/'battery.json'
    child = Popen(['bash','-c',command,'monitor',str(Path(__file__).resolve()),str(run.resolve())])
    try:
        deadline = time.monotonic()+10
        while not path.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)

        def check():
            if child.poll() is not None or not path.is_file():
                raise RuntimeError('未取得 Go2 电量反馈')
            check_report(json.loads(path.read_text()), time.monotonic())

        check()
        yield check
    finally:
        (run/'monitor.done').touch()
        try:
            child.wait(timeout=2)
        except TimeoutExpired:
            child.terminate()
            child.wait(timeout=3)


if __name__ == '__main__':
    observe(Path(sys.argv[1]))
