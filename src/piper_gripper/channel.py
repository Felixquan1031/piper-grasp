"""Synchronous command topic and retained status topic on the owning control thread.

Each task owns the process lock and SDK connection. No background reader or
queued commands survive STOP. Observers receive immutable state transitions.
"""

from dataclasses import asdict, dataclass
from enum import Enum
import json
import logging
import threading
import time
from typing import Callable

from .confirmation import FeedbackConfirmation

log = logging.getLogger(__name__)


class State(str, Enum):
    UNKNOWN = "unknown"
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    GRASPED = "grasped"
    UNCERTAIN = "uncertain"
    FAULT = "fault"


@dataclass(frozen=True)
class Status:
    state: State = State.UNKNOWN
    sequence: int = 0
    time_s: float = 0.0
    detail: str = ""


@dataclass(frozen=True)
class Open:
    config: dict
    # Checks the stationary pose and its full opening sweep before actuation.
    check_view: Callable[[], None]
    location: str = "1 号位"
    required_gap_m: float = 0.0
    read_window: Callable = lambda read: read()


@dataclass(frozen=True)
class Close:
    config: dict
    continuous: bool = True
    operator_confirmed_target: bool = False
    empty_at_home: bool = False
    home_verified: bool = False


class Commands:
    """One subscriber per command type, no fan-out to multiple actuators."""

    def __init__(self):
        self._handlers = {}

    def subscribe(self, kind, handler):
        if kind in self._handlers:
            raise RuntimeError("夹爪命令已有执行者")
        self._handlers[kind] = handler

    def publish(self, command):
        if type(command) not in self._handlers:
            raise TypeError("expected Open or Close")
        return self._handlers[type(command)](command)


class Gripper:
    def __init__(self, arm):
        self.arm = arm
        self.status = Status()
        self.opening = None
        self.commands = Commands()
        self.commands.subscribe(Open, self._execute)
        self.commands.subscribe(Close, self._execute)
        self._subscribers = []
        self._gate = threading.Lock()
        self._active = False
        self._notifying = False
        self._load = FeedbackConfirmation()
        self._cycle = None
        self._sample = None
        self._holding = None

    def subscribe(self, callback, *, replay=True):
        """Receive status changes. Returns an idempotent unsubscribe function."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)
        if replay:
            self._notify((callback,))

        def unsubscribe():
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def _notify(self, observers):
        before, self._notifying = self._notifying, True
        try:
            for callback in observers:
                try:
                    callback(self.status)
                except Exception:
                    log.exception("gripper status observer failed")
        finally:
            self._notifying = before

    def report(self, state, detail=""):
        if (self.status.state, self.status.detail) == (state, detail):
            return
        self.status = Status(state, self.status.sequence + 1, time.time(), detail)
        run = getattr(self.arm, "run", None)
        if run is not None:
            try:
                with (run / "gripper_status.jsonl").open("a") as stream:
                    stream.write(json.dumps(asdict(self.status), ensure_ascii=False) + "\n")
            except OSError:
                log.exception("gripper status journal unavailable")
        self._notify(tuple(self._subscribers))

    def publish(self, command: Open | Close):
        """Submit an intent and return the measured outcome before the arm advances."""
        return self.commands.publish(command)

    def _execute(self, command):
        if getattr(self.arm, "arm_only_observation", False):
            raise RuntimeError("仅六轴观察段不接受夹爪命令")
        if self._notifying or not self._gate.acquire(blocking=False):
            raise RuntimeError("已有夹爪命令正在执行")
        try:
            self._active = True
            if getattr(self.arm, "bottle_hold_command", None) is not None:
                raise RuntimeError("仍有持瓶指令，禁止自动张爪或重复闭爪")
            if isinstance(command, Open):
                from .opening import ensure_open

                changed = ensure_open(self, command)
                self.report(State.OPEN)
                return changed
            from .contact import close_empty_at_home, close_bottle_by_torque

            self.opening = None
            self._load.reset("weak")
            self.report(State.CLOSING)
            if command.empty_at_home:
                result = close_empty_at_home(self.arm, command.config, home_verified=command.home_verified)
                self.report(State.CLOSED)
            else:
                result = close_bottle_by_torque(
                    self.arm,
                    command.config,
                    continuous=command.continuous,
                    operator_confirmed_target=command.operator_confirmed_target,
                )
                self.report(State.GRASPED)
            return result
        except Exception as error:
            self.report(State.FAULT, str(error))
            raise
        finally:
            self._active = False
            self._gate.release()

    def record_cycle(self, state, sample, holding):
        # Only reuse with this exact state object, never in another control cycle.
        self._cycle, self._sample, self._holding = state, sample, holding
        if self._active:
            return
        if getattr(self.arm, "bottle_hold_command", None) is not None:
            # A vanished load alone cannot prove release. Do not auto-open.
            result = self._load.update("weak", abs(sample["effort_nm"]) < 0.05, sample)
            if result["status"] == "pending":
                return
            if result["status"] == "confirmed":
                self.report(State.UNCERTAIN, "夹持力矩偏低，未确认物品状态")
            elif self.status.state != State.FAULT or self.status.detail.startswith("夹爪反馈过期"):
                self.report(State.GRASPED)

    def cycle_sample(self, state, holding):
        if state is not None and self._cycle is state and self._holding == holding:
            return self._sample
        return None


def channel(arm) -> Gripper:
    bus = getattr(arm, "_gripper_channel", None)
    if bus is None:
        arm._gripper_channel = bus = Gripper(arm)
    return bus


def telemetry(arm):
    """Diagnostic snapshot for recordings and old evidence files, never a command."""
    return arm.grip()
