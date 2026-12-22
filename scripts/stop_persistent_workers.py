#!/usr/bin/env python3
"""Ask selected local inference services to release their models and exit."""
from __future__ import annotations

import argparse
from persistent_worker_client import PERSISTENT_ROOT, socket_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', action='append', choices=['camera','vision','vision_cpu','graspgenx','curobo','curobo_fast','bag_curobo'],
                        help='repeat to select services; default: graspgenx and curobo')
    args = parser.parse_args()
    for name in args.name or ['graspgenx','curobo']:
        path = PERSISTENT_ROOT / f'{name}.sock'
        if not path.exists():
            print(f'{name}: 未运行')
            continue
        try:
            response = socket_request(path, {'_worker_control':'shutdown'}, timeout_s=10.)
        except (OSError, RuntimeError, TimeoutError) as error:
            print(f'{name}: {error}')
            continue
        if response.get('ok') and '_worker' in response:
            print(f'{name}: 已请求停止并释放模型')
        else:
            print(f'{name}: 服务未接受关闭命令：{response.get("error", "旧版服务需手动重启")}')


if __name__ == '__main__':
    main()
