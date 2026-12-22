"""Cooperate with the optional PiPER LAN UI without closing its camera page."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

LAN = Path.home()/'piper'


def shared_camera():
    return (LAN/'project_access.py').is_file() and (Path.home()/'.config/systemd/user/piper-rgbd.service').is_file()


@contextmanager
def project_access(cancel, folder=LAN):
    if not (folder/'project_access.py').is_file():
        yield
        return
    flags = fcntl.LOCK_EX | fcntl.LOCK_NB
    with (folder/'project.request').open('a') as request, (folder/'project-can.lock').open('a') as bus:
        try:
            fcntl.flock(request,flags)
        except BlockingIOError:
            raise RuntimeError('已有另一个抓取项目正在接管机械臂')
        deadline=time.monotonic()+6.
        while True:
            cancel()
            try:
                fcntl.flock(bus,flags)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('网页未释放机械臂，检查手动控制或运动状态')
                time.sleep(.05)
        yield
