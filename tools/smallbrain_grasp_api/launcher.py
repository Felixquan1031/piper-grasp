"""Start the HTTPS API using the currently running local PiPER runner token."""

from __future__ import annotations

import os
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scheduler_runner_as2w_20261019"))

from handoff_waiting_bag import runner_credentials  # noqa: E402
from tools.smallbrain_grasp_api.server import main  # noqa: E402


if __name__ == "__main__":
    token, _certificate = runner_credentials()
    os.environ["PIPER_RUNNER_TOKEN"] = token
    main()
