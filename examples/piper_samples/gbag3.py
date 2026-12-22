#!/usr/bin/env python3
"""gbag3: grasp at the new view, lift, and return to bag2's tabletop pickup area."""
from pathlib import Path

import common
import gbag as base


CONFIG = Path(__file__).with_name('gbag3_config.json')


def _context(name):
    return common.context('gbag3' if name == 'gbag' else name)


def main():
    base.CONFIG = CONFIG
    base.context = _context
    return base.main()


if __name__ == '__main__':
    raise SystemExit(main())
