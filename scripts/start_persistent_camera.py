#!/usr/bin/env python3
"""Open/reuse the resident RGB-D camera without connecting CAN or moving."""
import json
from pathlib import Path
import sys
from persistent_worker_client import PersistentJsonWorker


def main():
    worker=PersistentJsonWorker('camera',[sys.executable,str(Path(__file__).resolve().with_name('camera_worker.py'))])
    response=worker.request({'action':'ready'},timeout_s=20.)
    if not response.get('ok'):raise RuntimeError(response['error'])
    print(json.dumps({**response['result'],'worker':response.get('_worker')},ensure_ascii=False,indent=2))
    print('相机已保留，后续抓瓶任务会复用；停止：.venv/bin/python scripts/stop_persistent_workers.py --name camera')


if __name__=='__main__':main()
