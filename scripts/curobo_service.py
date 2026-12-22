#!/usr/bin/env python3
"""Run the Fast cuRobo worker under the user service manager."""
from __future__ import annotations

import argparse
from pathlib import Path

from persistent_worker import serve
from persistent_worker_client import PERSISTENT_ROOT, ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab',type=Path,required=True)
    parser.add_argument('--name',default='curobo_fast')
    args=parser.parse_args()
    command=[str(args.lab.expanduser().resolve()/'.venv/bin/python'),
             str(ROOT/'scripts/curobo_worker.py')]
    serve(PERSISTENT_ROOT/f'{args.name}.sock',command,ROOT)


if __name__=='__main__':main()
