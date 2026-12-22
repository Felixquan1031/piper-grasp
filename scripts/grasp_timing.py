"""Pure timing policy: no camera, network or CAN initialization."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TimingPolicy:
    name: str
    adaptive: bool
    minimum_window_s: float
    full_window_s: float = 3.0
    frame_count: int = 5
    poll_s: float = .03
    # Recheck stability throughout the grasp; motor speed/step/force are unchanged.
    post_move_wait_s: float = 0.0


POLICIES={
    'adaptive':TimingPolicy('adaptive',True,.75),
    'verified':TimingPolicy('verified',False,3.,post_move_wait_s=1.5),
}


def policy(name):
    try:return POLICIES[name]
    except KeyError:raise ValueError('未知速度策略；只能使用 adaptive 或 verified')
