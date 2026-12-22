"""Use the running desktop's controller; never open a second CAN writer."""
import argparse
import json
import time
from grasp_ipc import RUNTIME, read_status, submit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['status', 'inspect', 'grasp', 'prepare', 'bottles', 'save_place', 'stop','tri_inspect','tri_accept','tri_reject','tri_step','view_tilt','view_probe'])
    p.add_argument('--degrees',type=float,default=.8,help='view_tilt 总角度为 0.4° 的整数倍，最大 2°；view_probe 固定 0.4°')
    p.add_argument('--category',choices=['auto','takeout_bag','bottle','package'],default='auto')
    p.add_argument('--place-pixel',type=int,nargs=2)
    p.add_argument('--place-mode',choices=['keep','upright','horizontal'],default='keep')
    p.add_argument('--note',default='',help='核对部位时记录的说明')
    p.add_argument('--cap', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--observation-id')
    p.add_argument('--timing',choices=['adaptive','verified'])
    p.add_argument('--place-name',help='保存固定放置点的名称，或瓶子预览时使用的已有放置点')
    p.add_argument('--reference-dir', help='prepare/inspect 使用最近可靠的罐体形状记录，并实时核验对应关系')
    p.add_argument('--refresh', action='store_true', help='status 时请求一次新的机械臂反馈')
    p.add_argument('--wait', type=float, default=0, help='等待秒数；0 立即返回请求编号')
    a = p.parse_args()
    if a.action == 'status' and not a.refresh:
        print(json.dumps(read_status(), ensure_ascii=False, indent=2)); return
    if a.refresh and a.action == 'status' and not a.wait:
        a.wait = 10
    ident = submit(a.action, cap=a.cap, observation_id=a.observation_id, reference_dir=a.reference_dir,timing=a.timing,place_name=a.place_name,
                   category=a.category,place_pixel=a.place_pixel,place_mode=a.place_mode,note=a.note,degrees=a.degrees)
    print(json.dumps({'request_id': ident}, ensure_ascii=False), flush=True)
    if a.wait > 0 and ident != 'stop':
        deadline = time.monotonic() + a.wait
        while time.monotonic() < deadline:
            result = RUNTIME / 'responses' / (ident + '.json')
            if result.exists():
                print(result.read_text()); return
            time.sleep(.2)
        print('操作仍可在窗口中继续；使用 status 查看状态。')


if __name__ == '__main__':
    main()
