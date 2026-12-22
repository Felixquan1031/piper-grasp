#!/usr/bin/env python3
"""Grasp a bottle, hand off AS2W placement and record both cameras through home."""
from handoff_waiting_bag import cli


if __name__ == '__main__':
    raise SystemExit(cli(action='grasp_bottle'))
