"""Conservative joint jogging helpers; no imports that connect hardware."""
import time

LIMITS_MDEG = [(-150000, 150000), (0, 180000), (-170000, 0), (-100000, 100000), (-70000, 70000), (-120000, 120000)]


def check_targets(target):
    if len(target) != 6:
        raise ValueError("需要六轴完整目标")
    bad = [str(i+1) for i, (q, (low, high)) in enumerate(zip(target, LIMITS_MDEG)) if not low <= q <= high]
    if bad:
        raise ValueError("关节 " + ", ".join(bad) + " 读数/目标超出名义范围，普通小步运动已锁定；不能自动限幅")


def recovery_target(state, known_safe_target, now=None):
    """Allow one bounded return to a previously observed safe, in-range pose."""
    check_state(state, require_enabled=True, allow_standby=True, now=now)
    target = [int(v) for v in known_safe_target]
    check_targets(target)
    if len(state["joints_mdeg"]) != 6 or max(abs(a-b) for a, b in zip(target, state["joints_mdeg"])) > 30000:
        raise ValueError("当前位置与已知安全姿态相差超过 30°，拒绝自动返回")
    return target


def read_state(robot):
    joint = robot.GetArmJointMsgs()
    status = robot.GetArmStatus()
    low = robot.GetArmLowSpdInfoMsgs()
    motors = []
    fault_keys = ("voltage_too_low", "motor_overheating", "driver_overcurrent",
                  "driver_overheating", "collision_status", "driver_error_status", "stall_status")
    for i in range(1, 7):
        motor = getattr(low, f"motor_{i}"); f = motor.foc_status
        reasons = [key for key in fault_keys if bool(getattr(f, key))]
        motors.append({"enabled": bool(f.driver_enable_status), "fault": bool(reasons),
                       "fault_reasons": reasons, "status_code": int(motor.foc_status_code),
                       "voltage_v": motor.vol * .1, "driver_temp_c": int(motor.foc_temp),
                       "motor_temp_c": int(motor.motor_temp),
                       "bus_current_a": motor.bus_current * .001})
    return {"joints_mdeg": [int(getattr(joint.joint_state, f"joint_{i}")) for i in range(1, 7)],
            "timestamps": [float(joint.time_stamp), float(status.time_stamp), float(low.time_stamp)],
            "mode": int(status.arm_status.ctrl_mode), "arm_status": int(status.arm_status.arm_status),
            "move_mode": int(status.arm_status.mode_feed),
            "teach_status": int(status.arm_status.teach_status),
            "motion_status": int(status.arm_status.motion_status),
            "error_code": int(status.arm_status.err_code), "motors": motors}


def check_feedback_health(state, now=None):
    """Validate live controller/motor feedback without requiring a control mode."""
    now = time.time() if now is None else now
    if any(t <= 0 or not 0 <= now - t <= .3 for t in state["timestamps"]):
        raise ValueError("反馈未更新或已过期，请检查 CAN")
    if state["arm_status"] != 0 or state["error_code"]:
        raise ValueError("主控制器报告异常，停止调整并检查状态")
    labels={"voltage_too_low":"欠压","motor_overheating":"电机过温",
            "driver_overcurrent":"驱动过流","driver_overheating":"驱动过温",
            "collision_status":"碰撞保护","driver_error_status":"驱动错误",
            "stall_status":"堵转保护"}
    faults=[]
    for i,motor in enumerate(state["motors"]):
        if not motor["fault"]:continue
        reasons=[labels.get(value,value) for value in motor.get("fault_reasons",[])]
        faults.append(str(i+1)+(f"（{'、'.join(reasons)}）" if reasons else ""))
    if faults:
        raise ValueError("关节 " + ", ".join(faults) + " 报告保护/驱动异常，不发送运动指令")


def check_state(state, require_enabled=True, allow_standby=False, now=None):
    check_feedback_health(state, now=now)
    allowed_modes = (0, 1) if allow_standby else (1,)
    if state["mode"] not in allowed_modes:
        raise ValueError("机械臂尚未处于 Slave 待机或 CAN 控制模式")
    if require_enabled and not all(m["enabled"] for m in state["motors"]):
        raise ValueError("关节尚未全部使能")


def jog_target(state, joint_index, delta_deg, now=None):
    # A valid position command is what moves the controller from standby to
    # CAN control mode, so mode 0 is a valid pre-command state for a slave arm.
    check_state(state, allow_standby=True, now=now)
    if joint_index not in range(6) or not 0 < abs(delta_deg) <= 2:
        raise ValueError("一次仅允许单关节调整 0–2°")
    target = list(state["joints_mdeg"])
    check_targets(target)
    target[joint_index] += round(delta_deg * 1000)
    check_targets(target)
    return target
