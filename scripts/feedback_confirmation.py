"""All controllers share the same feedback clock and confirmation policy."""
import sys
from piper_gripper import confirmation

sys.modules[__name__] = confirmation
