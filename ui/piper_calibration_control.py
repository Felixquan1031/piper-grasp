#!/usr/bin/env python3
"""Calibration UI: live feedback, explicit enable, bounded single-joint steps."""
import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QGridLayout, QLabel, QPushButton, QDoubleSpinBox, QTextEdit, QMessageBox
from eye_in_hand_toolkit.jog_control import (
    read_state, check_feedback_health, check_state, check_targets, jog_target,
    recovery_target,
)


class ControlWindow(QWidget):
    def __init__(self, connect=True):
        super().__init__()
        self.setWindowTitle("PiPER 上位机 · 标定小步控制")
        self.resize(690, 660)
        self.robot = None
        self.history = deque(maxlen=4)
        self.pending = None
        self.labels, self.jog_buttons = [], []
        layout = QVBoxLayout(self)
        self.status = QLabel("正在连接 can0（只读）…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(QLabel("每次以实时反馈为起点，只改变所选关节；其余目标保持当前读数。"))
        controls = QGridLayout()
        self.can_mode_button = QPushButton("切为 Slave / CAN 控制")
        self.enable_button = QPushButton("使能关节")
        self.disable_button = QPushButton("失能（需先支撑）")
        self.recovery_button = QPushButton("返回上次安全姿态")
        self.step = QDoubleSpinBox()
        self.step.setRange(.5, 2)
        self.step.setSingleStep(.5)
        self.step.setValue(1)
        self.step.setSuffix(" ° / 次")
        controls.addWidget(self.can_mode_button, 0, 0)
        controls.addWidget(self.enable_button, 0, 1)
        controls.addWidget(self.disable_button, 0, 2)
        controls.addWidget(self.recovery_button, 1, 0)
        controls.addWidget(QLabel("步长；运动速度固定 10%"), 1, 1)
        controls.addWidget(self.step, 1, 2)
        self.can_mode_button.clicked.connect(self.enter_can_mode)
        self.enable_button.clicked.connect(self.enable_arm)
        self.disable_button.clicked.connect(self.disable_arm)
        self.recovery_button.clicked.connect(self.recover)
        for i in range(6):
            label = QLabel(f"J{i+1}：等待反馈")
            minus, plus = QPushButton(f"J{i+1} −"), QPushButton(f"J{i+1} ＋")
            minus.clicked.connect(lambda checked=False, j=i: self.jog(j, -1))
            plus.clicked.connect(lambda checked=False, j=i: self.jog(j, 1))
            controls.addWidget(label, i+2, 0)
            controls.addWidget(minus, i+2, 1)
            controls.addWidget(plus, i+2, 2)
            self.labels.append(label)
            self.jog_buttons.extend([minus, plus])
        layout.addLayout(controls)
        notice = QLabel("调整时观察机械臂并保持硬件急停可触达。\n本窗口不改零点、不自动清错、不执行回零或随机运动。关闭窗口不会使能或失能机械臂。")
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)
        if connect:
            try:
                from piper_sdk import C_PiperInterface_V2
                self.robot = C_PiperInterface_V2("can0", judge_flag=False)
                self.robot.ConnectPort(piper_init=False)
                self.message("已连接 can0，仅接收反馈；尚未发送运动或使能指令。")
            except Exception as exc:
                self.message(str(exc))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)
        self.refresh()

    def known_safe_target(self):
        path = ROOT / "data" / "verify_joint_model_20260911" / "samples.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError("没有可用的已验证安全姿态")
        return [round(float(v) * 1000) for v in rows[-1]["joint_deg"]]

    def message(self, text):
        self.log.append(time.strftime("%H:%M:%S ") + text)

    def record(self, action, **details):
        path = ROOT / "results" / "host_20260911" / "jog_actions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"time": time.time(), "action": action, **details}) + "\n")

    def stationary(self):
        if len(self.history) < 4:
            return False
        return all(max(abs(a-b) for a, b in zip(s["joints_mdeg"], self.history[-1]["joints_mdeg"])) <= 150 for s in self.history)

    def refresh(self):
        feedback_ok, control_ready, target_ok, moving = False, False, False, False
        s = None
        try:
            if self.robot is None:
                raise ValueError("未连接机械臂。确认 CAN 已启动后重新打开。")
            s = read_state(self.robot)
            self.history.append(s)
            enabled = "".join("1" if m["enabled"] else "0" for m in s["motors"])
            for i, label in enumerate(self.labels):
                label.setText(f"J{i+1}：{s['joints_mdeg'][i]/1000:.3f}°")
            check_feedback_health(s)
            feedback_ok = True
            control_ready = s["mode"] in (0, 1)
            if s["mode"] == 0:
                self.status.setText(
                    f"Slave 待机就绪 · 故障标志正常 · 六轴使能：{enabled} · "
                    "使能后首个有效关节目标会进入 CAN 模式"
                )
                try:
                    check_targets(s["joints_mdeg"])
                    target_ok = True
                except ValueError as range_error:
                    self.status.setText(
                        f"Slave 待机就绪 · 六轴使能：{enabled} · {range_error}"
                    )
            elif s["mode"] != 1:
                mode_names = {0: "待机", 2: "示教", 3: "以太网", 4: "Wi-Fi", 7: "离线轨迹"}
                mode_name = mode_names.get(s["mode"], "未知")
                self.status.setText(
                    f"CAN 反馈正常 · 六轴使能：{enabled} · 当前为{mode_name}模式({s['mode']})；"
                    "请先点击“切为 Slave / CAN 控制”"
                )
            else:
                try:
                    check_targets(s["joints_mdeg"])
                    target_ok = True
                    self.status.setText(f"CAN 控制模式正常 · 故障标志正常 · 六轴使能：{enabled}")
                except ValueError as range_error:
                    self.status.setText(f"CAN 控制模式正常 · 六轴使能：{enabled} · {range_error}")
            if self.pending:
                target, started = self.pending
                if max(abs(a-b) for a, b in zip(target, s["joints_mdeg"])) < 150 and self.stationary():
                    self.pending = None
                    self.message("已到达并静止，可以切回采集窗口按空格。")
                elif time.monotonic() - started > 5:
                    self.pending = None
                    self.message("目标未在 5 秒内确认到达；停止追加目标，请检查现场和反馈。")
            moving = (control_ready and target_ok and all(m["enabled"] for m in s["motors"])
                      and self.stationary() and self.pending is None)
        except Exception as exc:
            self.status.setText(str(exc))
            if self.pending:
                self.pending = None
                self.message("检测到状态异常；不再追加目标。请观察机械臂，必要时使用硬件急停。")
        stationary = self.stationary()
        motors = [] if s is None else s["motors"]
        self.can_mode_button.setEnabled(
            feedback_ok and stationary and self.pending is None and s["mode"] == 2
        )
        for button in self.jog_buttons:
            button.setEnabled(moving)
        self.enable_button.setEnabled(
            control_ready and stationary and self.pending is None
            and motors and not all(m["enabled"] for m in motors)
        )
        self.disable_button.setEnabled(
            feedback_ok and self.pending is None and any(m["enabled"] for m in motors)
        )
        recover_ok = False
        if control_ready and stationary and self.pending is None:
            try:
                recovery_target(self.history[-1], self.known_safe_target())
                recover_ok = True
            except (ValueError, OSError, KeyError):
                pass
        self.recovery_button.setEnabled(recover_ok)

    def enter_can_mode(self):
        """Change a teaching-input arm into a motion-output (slave) arm."""
        try:
            if self.pending or not self.stationary():
                raise ValueError("等待机械臂静止")
            s = read_state(self.robot)
            check_feedback_health(s)
            if s["mode"] in (0, 1):
                self.message("机械臂已经处于 Slave 待机/CAN 控制状态。")
                return
            if s["mode"] != 2:
                raise ValueError(f"当前控制模式为 {s['mode']}，可能由其他控制端占用；未覆盖该模式")
            self.record("configure_motion_output_arm", feedback=s["joints_mdeg"], previous_mode=s["mode"])
            self.robot.MasterSlaveConfig(0xFC, 0, 0, 0)
            self.message("已配置为运动输出臂（Slave）；未发送关节位置或使能指令。请等待状态变为 Slave 待机。")
        except Exception as exc:
            self.message(str(exc))

    def jog(self, joint, direction):
        try:
            if self.pending or not self.stationary():
                raise ValueError("等待上一个动作完成并静止")
            s = read_state(self.robot)
            target = jog_target(s, joint, direction*self.step.value())
            self.record("jog", before=s["joints_mdeg"], target=target, speed_percent=10)
            self.robot.MotionCtrl_2(0x01, 0x01, 10, 0x00)
            self.robot.JointCtrl(*target)
            self.pending = (target, time.monotonic())
            self.message(f"J{joint+1} 调整 {direction*self.step.value():+.1f}°；等待到达…")
            self.refresh()
        except Exception as exc:
            self.message(str(exc))

    def enable_arm(self):
        try:
            if not self.stationary():
                raise ValueError("机械臂未静止，暂不使能")
            s = read_state(self.robot)
            check_state(s, require_enabled=False, allow_standby=True)
            self.record("enable_only", feedback=s["joints_mdeg"])
            self.robot.EnableArm(7)
            self.message("已请求使能；未发送关节位置、运动模式或夹爪指令。请观察机械臂是否保持原位。")
        except Exception as exc:
            self.message(str(exc))

    def recover(self):
        try:
            if self.pending or not self.stationary():
                raise ValueError("等待机械臂静止")
            s = read_state(self.robot)
            target = recovery_target(s, self.known_safe_target())
            delta = [round((b-a)/1000, 1) for a, b in zip(s["joints_mdeg"], target)]
            prompt = "将以 5% 速度返回刚才成功采集的姿态。各轴变化(°)：\n" + str(delta) + "\n已清空运动空间并保持硬件急停可触达吗？"
            if QMessageBox.question(self, "确认返回安全姿态", prompt, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self.record("recover_last_validated_pose", before=s["joints_mdeg"], target=target, speed_percent=5)
            self.robot.MotionCtrl_2(0x01, 0x01, 5, 0x00)
            self.robot.JointCtrl(*target)
            self.pending = (target, time.monotonic())
            self.message("正在以 5% 速度返回上次验证姿态，请观察机械臂…")
        except Exception as exc:
            self.message(str(exc))

    def disable_arm(self):
        if QMessageBox.question(self, "确认已支撑", "失能后机械臂可能下落。是否已做好支撑，并确定失能？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.robot.DisableArm(7)
            self.record("disable_operator_confirmed")
            self.message("已请求失能，请继续保持支撑。")

    def closeEvent(self, event):
        if self.pending:
            self.message("请等待本次小步动作完成后关闭窗口。")
            event.ignore()
            return
        self.timer.stop()
        if self.robot:
            self.robot.DisconnectPort()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Sans", 11))
    smoke = "--smoke-test" in sys.argv
    window = ControlWindow(connect=not smoke)
    window.show()
    if smoke:
        app.processEvents()
        window.grab().save(str(ROOT / "results" / "host_20260911" / "calibration_ui.png"))
        QTimer.singleShot(500, app.quit)
    sys.exit(app.exec_())
