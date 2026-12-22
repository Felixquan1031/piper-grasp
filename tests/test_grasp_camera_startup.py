"""Camera startup ownership diagnostics; no camera or CAN connections."""
import os
import signal
import sys
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import grasp_camera


def test_usb_holder_reports_pid_command_and_device(tmp_path):
    process=tmp_path/'1234';fd=process/'fd';fd.mkdir(parents=True)
    (process/'cmdline').write_bytes(b'/opt/ros/component_container\0--ros-args\0')
    os.symlink('/dev/bus/usb/003/008',fd/'33')
    assert grasp_camera.usb_device_holders(tmp_path)==[{
        'pid':1234,'command':'/opt/ros/component_container --ros-args',
        'devices':['/dev/bus/usb/003/008']}]


def test_uvc_busy_error_names_the_ros_holder():
    holders=[{'pid':252592,'command':'component_container --ros-args camera_container',
              'devices':['/dev/bus/usb/003/008']}]
    message=grasp_camera.camera_start_error(
        RuntimeError('uvc_open failed: Return Code: -6'),holders)
    assert 'PID 252592' in message
    assert 'ROS 相机/预览程序' in message


def test_non_busy_error_is_not_rewritten():
    assert grasp_camera.camera_start_error('no device',[])=='no device'


def process(proc_root,pid,ppid,command):
    path=proc_root/str(pid);(path/'fd').mkdir(parents=True)
    (path/'status').write_text(f'Name:\ttest\nPPid:\t{ppid}\n')
    (path/'cmdline').write_bytes(command.replace(' ','\0').encode()+b'\0')
    return path


def test_takeover_plan_only_accepts_project_preview_ancestor(tmp_path,monkeypatch):
    preview=process(tmp_path,100,1,
                    '/bin/bash /home/user/Eye in hand/scripts/camera_live_view.sh')
    launch=process(tmp_path,101,100,'/opt/ros/humble/bin/ros2 launch orbbec_camera')
    owner=process(tmp_path,102,101,'/opt/ros/component_container camera_container')
    process(tmp_path,103,100,'python3 /opt/ros/rqt_image_view')
    os.symlink('/dev/bus/usb/003/013',owner/'fd'/'33')
    monkeypatch.setattr(grasp_camera,'PROJECT_CAMERA_PREVIEW',
                        '/home/user/Eye in hand/scripts/camera_live_view.sh')
    plan=grasp_camera.project_preview_takeover_plan(proc_root=tmp_path)
    assert plan['preview_pids']==[100]
    assert plan['usb_owner_pids']==[102]
    assert plan['rqt_pids']==[103]
    assert plan['usb_devices']==['/dev/bus/usb/003/013']

    external=process(tmp_path,200,1,'/opt/ros/component_container camera_container')
    os.symlink('/dev/bus/usb/004/009',external/'fd'/'44')
    holders=[item for item in grasp_camera.usb_device_holders(tmp_path)
             if item['pid']==200]
    assert grasp_camera.project_preview_takeover_plan(holders,tmp_path) is None


def test_release_signals_only_preview_and_rqt(monkeypatch):
    plan={'preview_pids':[100],'usb_owner_pids':[102],
          'usb_devices':['/dev/bus/usb/003/013'],'rqt_pids':[103],
          'policy':'test'}
    holder={'pid':102,'command':'component_container',
            'devices':['/dev/bus/usb/003/013']}
    calls={'holders':0};signals=[]
    monkeypatch.setattr(grasp_camera,'project_preview_takeover_plan',lambda **kw:plan)
    def holders(_):
        calls['holders']+=1
        return [holder] if calls['holders']==1 else []
    monkeypatch.setattr(grasp_camera,'usb_device_holders',holders)
    report=grasp_camera.release_project_camera_preview(
        proc_root=Path('/proc-test'),send_signal=lambda pid,sig:signals.append((pid,sig)))
    assert signals==[(103,signal.SIGTERM),(100,signal.SIGTERM)]
    assert report['status']=='released_for_direct_rgbd'
