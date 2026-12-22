"""Compatibility entry point for the shared release policy."""
import sys
from piper_gripper import release

sys.modules[__name__] = release
