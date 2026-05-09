#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
LINE_ROOT = ROOT.parent / "line"
CONTROL_ROOT = ROOT.parent / "control"
RUNTIME_LOG = ROOT / "linerun_runtime.log"
for extra_path in (LINE_ROOT, CONTROL_ROOT):
    extra = str(extra_path)
    if extra not in sys.path:
        sys.path.insert(0, extra)

if TYPE_CHECKING:
    from line_core.geometry import CenterlineResult
    from line_core.pipeline import FrameResult, MaskPipeline
    from fw_mini_controller import BodyCommand, FWMiniController, IOCommand, SteeringCommand


CenterlineResult = Any
FrameResult = Any
MaskPipeline = Any
BodyCommand = Any
FWMiniController = Any
IOCommand = Any
SteeringCommand = Any
draw_centerline = None
find_centerline_bottom_roi = None
auto_park = None


def ensure_ros_python_available() -> None:
    ros_dist_path = Path("/opt/ros/noetic/lib/python3/dist-packages")
    system_dist_path = Path("/usr/lib/python3/dist-packages")
    conda_rknn_path = Path("/opt/miniconda3/envs/py310/lib/python3.10/site-packages")
    for path in (ros_dist_path, system_dist_path, conda_rknn_path):
        text = str(path)
        if path.exists() and text not in sys.path:
            sys.path.append(text)


def load_runtime_dependencies() -> None:
    global CenterlineResult
    global BodyCommand
    global FWMiniController
    global IOCommand
    global MaskPipeline
    global SteeringCommand
    global auto_park
    global draw_centerline
    global find_centerline_bottom_roi

    from line_core.geometry import CenterlineResult as centerline_result_impl
    from line_core.geometry import draw_centerline as draw_centerline_impl
    from line_core.geometry import find_centerline_bottom_roi as find_centerline_bottom_roi_impl
    from line_core.pipeline import MaskPipeline as mask_pipeline_impl
    from fw_mini_controller import BodyCommand as body_command_impl
    from fw_mini_controller import FWMiniController as fw_mini_controller_impl
    from fw_mini_controller import IOCommand as io_command_impl
    from fw_mini_controller import SteeringCommand as steering_command_impl
    from fw_mini_controller import auto_park as auto_park_impl

    CenterlineResult = centerline_result_impl
    BodyCommand = body_command_impl
    FWMiniController = fw_mini_controller_impl
    IOCommand = io_command_impl
    MaskPipeline = mask_pipeline_impl
    SteeringCommand = steering_command_impl
    auto_park = auto_park_impl
    draw_centerline = draw_centerline_impl
    find_centerline_bottom_roi = find_centerline_bottom_roi_impl


@dataclass
class ControlState:
    body: BodyCommand
    steering: SteeringCommand
    io: IOCommand
    sequence: int = 0


class RosPublisherBridge:
    def __init__(self, image_topic: str, status_topic: str) -> None:
        ensure_ros_python_available()
        try:
            import rosgraph.roslogging  # type: ignore
            import rospy  # type: ignore
            from sensor_msgs.msg import CompressedImage  # type: ignore
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ROS publish mode requires rospy, sensor_msgs, and std_msgs") from exc

        for name, level in (
            ("CRITICAL", logging.CRITICAL),
            ("ERROR", logging.ERROR),
            ("WARNING", logging.WARNING),
            ("WARN", logging.WARNING),
            ("INFO", logging.INFO),
            ("DEBUG", logging.DEBUG),
            ("NOTSET", logging.NOTSET),
        ):
            logging._nameToLevel.setdefault(name, level)
            logging._levelToName.setdefault(level, name)

        original_configure_logging = rosgraph.roslogging.configure_logging

        def safe_configure_logging(*args: Any, **kwargs: Any) -> str:
            try:
                return original_configure_logging(*args, **kwargs)
            except Exception:
                ros_home = Path(os.environ.get("ROS_HOME", "/tmp/linerun_ros_home"))
                log_dir = ros_home / "log"
                log_dir.mkdir(parents=True, exist_ok=True)
                logging.basicConfig(level=logging.INFO)
                return str(log_dir / "rospy.log")

        rosgraph.roslogging.configure_logging = safe_configure_logging
        self._rospy = rospy
        self._compressed_image_type = CompressedImage
        self._string_type = String
        if not rospy.core.is_initialized():
            rospy.init_node("plant_row_runner", anonymous=True, disable_signals=True)
        self._image_pub = rospy.Publisher(image_topic, CompressedImage, queue_size=1)
        self._status_pub = rospy.Publisher(status_topic, String, queue_size=1)

    def publish(self, image_bytes: bytes, status: dict[str, Any], image_format: str = "jpeg") -> None:
        image_msg = self._compressed_image_type()
        image_msg.header.stamp = self._rospy.Time.now()
        image_msg.format = image_format
        image_msg.data = image_bytes
        self._image_pub.publish(image_msg)
        self._status_pub.publish(self._string_type(data=json.dumps(status, ensure_ascii=True)))


class RosControlBridge:
    def __init__(self, cmd_vel_topic: str, drive_mode_topic: str) -> None:
        ensure_ros_python_available()
        try:
            import rosgraph.roslogging  # type: ignore
            import rospy  # type: ignore
            from geometry_msgs.msg import Twist  # type: ignore
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ROS control mode requires rospy, geometry_msgs, and std_msgs") from exc

        for name, level in (
            ("CRITICAL", logging.CRITICAL),
            ("ERROR", logging.ERROR),
            ("WARNING", logging.WARNING),
            ("WARN", logging.WARNING),
            ("INFO", logging.INFO),
            ("DEBUG", logging.DEBUG),
            ("NOTSET", logging.NOTSET),
        ):
            logging._nameToLevel.setdefault(name, level)
            logging._levelToName.setdefault(level, name)

        original_configure_logging = rosgraph.roslogging.configure_logging

        def safe_configure_logging(*args: Any, **kwargs: Any) -> str:
            try:
                return original_configure_logging(*args, **kwargs)
            except Exception:
                ros_home = Path(os.environ.get("ROS_HOME", "/tmp/linerun_ros_home"))
                log_dir = ros_home / "log"
                log_dir.mkdir(parents=True, exist_ok=True)
                logging.basicConfig(level=logging.INFO)
                return str(log_dir / "rospy.log")

        rosgraph.roslogging.configure_logging = safe_configure_logging

        self._rospy = rospy
        self._twist_type = Twist
        self._string_type = String
        self._lock = threading.Lock()
        self._drive_mode: dict[str, Any] = {
            "enable": True,
            "reverse": False,
            "cruise_vx": None,
            "gear": None,
            "low_beam": None,
            "target_center_offset_px": None,
            "vehicle_direction_angle_deg": None,
        }
        if not rospy.core.is_initialized():
            rospy.init_node("plant_row_runner", anonymous=True, disable_signals=True)
        self._cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
        rospy.Subscriber(drive_mode_topic, String, self._on_drive_mode, queue_size=1)

    def _on_drive_mode(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        normalized = {
            "enable": bool(payload.get("enable", True)),
            "reverse": bool(payload.get("reverse", False)),
            "cruise_vx": payload.get("cruise_vx"),
            "gear": payload.get("gear"),
            "low_beam": payload.get("low_beam"),
            "target_center_offset_px": payload.get("target_center_offset_px"),
            "vehicle_direction_angle_deg": payload.get("vehicle_direction_angle_deg"),
        }
        with self._lock:
            self._drive_mode.update(normalized)

    def mode_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._drive_mode)

    def publish(self, body_cmd: BodyCommand) -> None:
        msg = self._twist_type()
        msg.linear.x = float(body_cmd.vx)
        msg.linear.y = float(body_cmd.vy)
        msg.angular.z = float(body_cmd.wz)
        self._cmd_pub.publish(msg)


class CommandSender:
    def __init__(
        self,
        interface: str,
        channel: str,
        bitrate: int,
        period_s: float,
        initial_state: ControlState,
        startup_unlock_cycles: int = 0,
        command_timeout_s: float = 0.0,
    ) -> None:
        self.interface = interface
        self.channel = channel
        self.bitrate = int(bitrate)
        self.period_s = float(period_s)
        self.command_timeout_s = max(0.0, float(command_timeout_s))
        self.startup_unlock_cycles = max(0, int(startup_unlock_cycles))
        self._unlock_pending = self.startup_unlock_cycles
        self._state = initial_state
        self._last_update_ts = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._controller: FWMiniController | None = None
        self._error: BaseException | None = None
        self._feedback: dict[str, Any] = {}
        self._unlock_sequence: list[bool] = []
        self._unlock_confirmed_until = 0.0
        self._motion_unlocked_session = False
        self._unlock_request_active = False
        self._motion_unlock_armed = True
        self._unlock_force_started_at = 0.0
        self._last_unlock_pulse_ts = 0.0
        self._last_sent_gear: str | None = None
        self._last_motion_log_ts = 0.0
        self._active_gear_sync_count = 0
        self._runtime_state: dict[str, Any] = {
            "waiting_unlock": False,
            "motion_active": False,
            "effective_unlock_ok": False,
            "gear_sync_wait": False,
            "gear_sync_count": 0,
            "sent_body_vx": 0.0,
            "sent_body_vy": 0.0,
            "sent_body_wz": 0.0,
            "unlock_now": False,
            "unlock_fallback": False,
            "unlock_wait_s": 0.0,
            "command_stale": False,
            "command_age_s": 0.0,
        }
        self._stop_requested = False

    def _log_runtime(self, message: str) -> None:
        try:
            stamp = time.strftime("%H:%M:%S")
            with RUNTIME_LOG.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} {message}\n")
        except Exception:
            pass

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="fwmini-can-sender", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        if self._error is not None:
            raise RuntimeError(f"failed to start CAN sender: {self._error}") from self._error

    def update(self, body: BodyCommand, steering: SteeringCommand, io: IOCommand) -> None:
        with self._lock:
            self._state = ControlState(body=body, steering=steering, io=io, sequence=self._state.sequence + 1)
            self._last_update_ts = time.monotonic()

    def request_unlock(self, cycles: int = 8) -> None:
        with self._lock:
            self._unlock_pending = max(self._unlock_pending, int(cycles))

    def feedback_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = dict(self._feedback)
            snapshot["_runtime"] = dict(self._runtime_state)
            return snapshot

    def _queue_unlock_sequence(self, repeat: int = 1) -> None:
        sequence = [True, True, False, False] * max(1, int(repeat))
        if not self._unlock_sequence:
            self._unlock_sequence = sequence.copy()
        else:
            self._unlock_sequence.extend(sequence)

    def _run(self) -> None:
        try:
            self._log_runtime("CommandSender thread starting")
            controller = FWMiniController(self.interface, self.channel, self.bitrate)
            self._controller = controller
            self._ready.set()
            next_tick = time.monotonic()
            while not self._stop.is_set():
                with self._lock:
                    state = self._state
                    command_age_s = time.monotonic() - self._last_update_ts
                    if self._unlock_pending > 0:
                        self._queue_unlock_sequence(max(1, self._unlock_pending // 4))
                        self._unlock_pending = 0

                command_stale = self.command_timeout_s > 0.0 and command_age_s > self.command_timeout_s
                if command_stale and state.body.gear not in {"park", "neutral"}:
                    state = ControlState(
                        body=BodyCommand(gear=state.body.gear, vx=0.0, vy=0.0, wz=0.0),
                        steering=state.steering,
                        io=state.io,
                        sequence=state.sequence,
                    )

                io_feedback = self._feedback.get("io_fb", {})
                gear = state.body.gear
                steering_feedback = self._feedback.get("steering_ctrl_fb", {})
                if gear != self._last_sent_gear:
                    self._log_runtime(f"gear request {self._last_sent_gear}->{gear}")
                    controller.send_body(BodyCommand(gear=gear, vx=0.0, vy=0.0, wz=0.0))
                    # Synchronize body and steering once when the mode changes.
                    # Autorun2, which is confirmed to move this chassis, does not
                    # keep sending 4t4d steering zero-speed frames while driving.
                    controller.send_steering(SteeringCommand(gear=gear, speed=0.0, angle=0.0))
                    self._last_sent_gear = gear
                    self._active_gear_sync_count = 0

                reported_unlock_ok = bool(io_feedback.get("unlock_ok", False))
                now = time.monotonic()
                self._active_gear_sync_count = 1000

                if reported_unlock_ok:
                    self._unlock_confirmed_until = now + 2.0
                    self._motion_unlocked_session = True
                    self._unlock_request_active = False
                    self._unlock_force_started_at = 0.0
                effective_unlock_ok = (
                    self._motion_unlocked_session
                    or reported_unlock_ok
                    or now < self._unlock_confirmed_until
                )
                motion_active = state.body.gear not in {"park", "neutral"} and any(
                    abs(value) > 1e-6 for value in (state.body.vx, state.body.vy, state.body.wz)
                )
                waiting_unlock = motion_active and not effective_unlock_ok
                if motion_active and self._motion_unlock_armed:
                    self._unlock_request_active = True
                    self._queue_unlock_sequence()
                    self._motion_unlock_armed = False
                    self._unlock_force_started_at = now
                    self._last_unlock_pulse_ts = now
                elif self._unlock_request_active and not effective_unlock_ok and not self._unlock_sequence:
                    self._queue_unlock_sequence()
                    self._last_unlock_pulse_ts = now
                elif not motion_active:
                    self._motion_unlock_armed = True
                    self._unlock_force_started_at = 0.0
                    self._last_unlock_pulse_ts = 0.0

                unlock_wait_s = 0.0
                unlock_fallback = False
                # Some chassis do not report unlock_ok reliably. Autorun uses this
                # same practical fallback: keep asserting unlock briefly, then allow
                # motion instead of blocking forever with sent_vx=0.
                if motion_active and not effective_unlock_ok:
                    if self._unlock_force_started_at <= 0.0:
                        self._unlock_force_started_at = now
                    unlock_wait_s = now - self._unlock_force_started_at
                    if unlock_wait_s >= 0.6:
                        effective_unlock_ok = True
                        waiting_unlock = False
                        unlock_fallback = True
                        self._motion_unlocked_session = True

                gear_sync_wait = False
                if motion_active and not self._unlock_sequence and now - self._last_unlock_pulse_ts >= 0.8:
                    # This chassis often reports unlock_ok as false even while it
                    # accepts motion. Keep sending the documented 1,1,0,0 falling
                    # edge periodically so the VCU does not drift back to park.
                    self._queue_unlock_sequence()
                    self._last_unlock_pulse_ts = now

                # Keep the body control frame alive while unlock pulses are being
                # sent, but do not continuously send 4t4d steering zero-speed
                # frames. Autorun2 only sends those on gear changes/resync, and
                # this avoids overwriting the body velocity path on this chassis.
                body_cmd = state.body

                if body_cmd.gear != "crab":
                    controller.send_body(body_cmd)
                if state.steering.gear != "4t4d":
                    controller.send_steering(state.steering)

                io_cmd = state.io
                unlock_now = self._unlock_sequence.pop(0) if self._unlock_sequence else False
                if motion_active and state.body.gear in {"4t4d", "crab"}:
                    # Match the proven headless gamepad behavior: keep asserting
                    # unlock while actively commanding motion. Some FW-mini units
                    # accept the gear but hold vx=0 unless unlock is kept high.
                    unlock_now = True
                if unlock_now:
                    io_cmd = IOCommand(
                        light_mode=state.io.light_mode,
                        unlock=True,
                        low_beam=state.io.low_beam,
                        turn=state.io.turn,
                        brake=state.io.brake,
                    )
                if io_cmd.active() or unlock_now or bool(self._unlock_sequence):
                    controller.send_io(io_cmd)
                if motion_active and now - self._last_motion_log_ts >= 1.0:
                    self._log_runtime(
                        "send "
                        f"gear={body_cmd.gear} vx={body_cmd.vx:+.3f} "
                        f"wz={body_cmd.wz:+.2f} unlock={unlock_now} "
                        f"fb_unlock={reported_unlock_ok} steer_sync={str(steering_feedback.get('gear', '-'))}"
                    )
                    self._last_motion_log_ts = now

                with self._lock:
                    self._runtime_state = {
                        "waiting_unlock": waiting_unlock,
                        "motion_active": motion_active,
                        "effective_unlock_ok": effective_unlock_ok,
                        "gear_sync_wait": gear_sync_wait,
                        "gear_sync_count": self._active_gear_sync_count,
                        "sent_body_vx": body_cmd.vx,
                        "sent_body_vy": body_cmd.vy,
                        "sent_body_wz": body_cmd.wz,
                        "unlock_now": unlock_now,
                        "unlock_fallback": unlock_fallback,
                        "unlock_wait_s": unlock_wait_s,
                        "command_stale": command_stale,
                        "command_age_s": command_age_s,
                    }

                msgs = controller.poll(limit=10)
                if msgs:
                    with self._lock:
                        for msg in msgs:
                            self._feedback[msg["name"]] = msg["data"]
                next_tick += self.period_s
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.monotonic()
        except BaseException as exc:  # noqa: BLE001
            self._log_runtime(f"CommandSender error: {exc!r}")
            self._error = exc
            self._ready.set()
        finally:
            self._log_runtime(f"CommandSender thread exiting stop_requested={self._stop_requested}")
            controller = self._controller
            if controller is not None:
                try:
                    if self._stop_requested:
                        auto_park(controller, self.period_s)
                finally:
                    controller.close()

    def stop(self) -> None:
        self._stop_requested = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._error is not None:
            raise RuntimeError(f"CAN sender stopped with error: {self._error}") from self._error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实时植株间直线行走：视觉中线 + FW-mini CAN 控制")
    parser.add_argument("--model", required=True, help="line 工程使用的 .onnx 或 .rknn 模型")
    parser.add_argument("--require-npu", action="store_true", help="强制要求使用 RKNN/NPU；若模型不是 .rknn 则直接报错退出")
    parser.add_argument("--source", default="/dev/video0", help="相机编号、/dev/videoX 或视频文件")
    parser.add_argument("--classes", type=int, required=True, help="分割类别数")
    parser.add_argument("--target-class", type=int, default=0, help="目标通道类别 id")
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--mask-thres", type=float, default=0.5)
    parser.add_argument("--center-width-ratio", type=float, default=1.0, help="只跑图像中心区域，减轻算力压力")
    parser.add_argument("--bottom-ratio", type=float, default=0.6, help="中线拟合只看底部多少比例")
    parser.add_argument("--max-fps", type=float, default=9.0, help="视觉处理最大帧率")
    parser.add_argument("--cv-threads", type=int, default=8)
    parser.add_argument("--npu-cores", default="0_1_2", choices=["auto", "0", "1", "2", "0_1", "1_2", "0_1_2"])
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-fourcc", default="MJPG", help="常见可选 MJPG / YUYV")
    parser.add_argument("--flip", choices=["none", "horizontal", "vertical", "both"], default="none")
    parser.add_argument("--show", action="store_true", help="显示可视化窗口")
    parser.add_argument("--save", default="", help="可选：保存叠加视频")
    parser.add_argument("--period-ms", type=int, default=20, help="底盘发包周期，推荐 10-50ms")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=500000)
    parser.add_argument("--gear", choices=["neutral", "4t4d"], default="4t4d")
    parser.add_argument("--cruise-vx", type=float, default=0.08, help="直行巡航速度 m/s")
    parser.add_argument("--reverse", action="store_true", help="独立运行时直接进入倒车模式，不依赖 ROS drive_mode")
    parser.add_argument("--max-vx", type=float, default=0.35)
    parser.add_argument("--max-wz", type=float, default=1.6, help="最大角速度 deg/s")
    parser.add_argument("--min-effective-wz", type=float, default=1.20, help="最小有效角速度补偿，非零小转向会被抬到该值")
    parser.add_argument("--forward-search-raw-limit", type=float, default=1.25, help="前进大偏差时 raw wz 的最大限幅")
    parser.add_argument("--reverse-search-raw-limit", type=float, default=1.45, help="倒车大偏差时 raw wz 的最大限幅")
    parser.add_argument("--forward-search-turn-limit", type=float, default=1.35, help="前进大偏差时允许的最大转向")
    parser.add_argument("--reverse-search-turn-limit", type=float, default=1.60, help="倒车大偏差时允许的最大转向")
    parser.add_argument("--forward-search-min-wz", type=float, default=0.30, help="前进大偏差时的最小纠偏角速度")
    parser.add_argument("--reverse-search-min-wz", type=float, default=0.36, help="倒车大偏差时的最小纠偏角速度")
    parser.add_argument("--steer-sign", type=float, default=-1.0, help="转向符号，默认适配 a=左转、d=右转")
    parser.add_argument("--kp-offset", type=float, default=7.0, help="横向偏差比例增益")
    parser.add_argument("--kp-heading", type=float, default=0.08, help="朝向偏差比例增益")
    parser.add_argument("--heading-deadband-deg", type=float, default=0.0, help="朝向误差小于该角度时不参与转向")
    parser.add_argument("--max-offset-norm", type=float, default=0.055, help="横向偏差超过该比例时强制回中")
    parser.add_argument("--target-center-offset-px", type=float, default=0.0, help="Vehicle reference line offset in image pixels; positive moves right")
    parser.add_argument("--vehicle-direction-angle-deg", type=float, default=0.0, help="Vehicle reference line angle in image degrees; positive tilts top to the right")
    parser.add_argument("--control-lookahead-ratio", type=float, default=0.78, help="控制参考点在中线上的前视比例，0=底部，1=顶部")
    parser.add_argument("--control-point-near-y-ratio", type=float, default=0.65, help="控制参考点固定整图高度比例，0=顶部，1=底部")
    parser.add_argument("--control-point-far-y-ratio", type=float, default=0.65, help="控制参考点固定整图高度比例，0=顶部，1=底部")
    parser.add_argument("--reverse-control-point-y-ratio", type=float, default=0.54, help="倒车时默认控制点高度比例，越小越看上半段")
    parser.add_argument("--reverse-heading-focus-start-deg", type=float, default=4.0, help="倒车时 heading 超过该角度开始把控制点往上提")
    parser.add_argument("--reverse-heading-focus-full-deg", type=float, default=10.0, help="倒车时 heading 到该角度时完全切到上半段控制点")
    parser.add_argument("--reverse-heading-focus-y-ratio", type=float, default=0.40, help="倒车大 heading 时使用的上半段控制点高度比例")
    parser.add_argument("--reverse-intersection-gain", type=float, default=2.00, help="倒车时红线蓝线交点驱动的附加转向增益")
    parser.add_argument("--reverse-intersection-max", type=float, default=1.45, help="倒车时红线蓝线交点驱动的附加转向上限")
    parser.add_argument("--reverse-intersection-upper-start-ratio", type=float, default=0.62, help="倒车时交点进入上半区后开始增强修正")
    parser.add_argument("--reverse-intersection-upper-full-ratio", type=float, default=0.28, help="倒车时交点进入更高位置后使用完整增强修正")
    parser.add_argument("--reverse-upper-diff-gain", type=float, default=1.35, help="倒车时上半段红蓝线横向差附加增益")
    parser.add_argument("--reverse-upper-diff-max", type=float, default=1.10, help="倒车时上半段红蓝线横向差附加上限")
    parser.add_argument("--reverse-geometry-override-min-wz", type=float, default=0.80, help="倒车几何关系和当前转向冲突时，强制切换到的最小角速度")
    parser.add_argument("--reverse-top-x-deadband", type=float, default=0.010, help="倒车时顶部红蓝线 x 偏差死区")
    parser.add_argument("--reverse-top-x-gain", type=float, default=15.0, help="倒车时顶部红蓝线 x 偏差转向增益")
    parser.add_argument("--reverse-top-x-min-wz", type=float, default=0.0, help="倒车时顶部红蓝线 x 偏差最小修正角速度")
    parser.add_argument("--reverse-top-x-max-wz", type=float, default=4.5, help="倒车时顶部红蓝线 x 偏差最大修正角速度")
    parser.add_argument("--reverse-speed-linear-full-wz", type=float, default=4.0, help="倒车时角速度达到该值时降到最小速度比例")
    parser.add_argument("--reverse-speed-linear-min-scale", type=float, default=0.35, help="倒车大角速度时的最小速度比例")
    parser.add_argument("--reverse-force-turn-test", action="store_true", help="倒车时按红蓝线偏向直接固定大角速度，用于排查底盘是否响应 wz")
    parser.add_argument("--reverse-force-turn-threshold-norm", type=float, default=0.015, help="倒车强制转向测试触发的最小偏差")
    parser.add_argument("--reverse-force-turn-wz", type=float, default=1.60, help="倒车强制转向测试使用的固定角速度")
    parser.add_argument("--control-point-angle-small-deg", type=float, default=3.0, help="控制参考点使用近处比例的角度差")
    parser.add_argument("--control-point-angle-large-deg", type=float, default=12.0, help="控制参考点使用远处比例的角度差")
    parser.add_argument("--crossing-reset-norm", type=float, default=0.16, help="误差越过中线且小于该值时快速回正")
    parser.add_argument("--low-pass", type=float, default=0.35, help="0-1，越大越跟手，越小越平滑")
    parser.add_argument("--offset-filter-alpha", type=float, default=0.42, help="横向偏差滤波，越小越稳")
    parser.add_argument("--heading-filter-alpha", type=float, default=0.36, help="朝向偏差滤波，越小越稳")
    parser.add_argument("--centerline-stabilize-alpha", type=float, default=0.46, help="梯形中线跨帧滤波，越小越稳")
    parser.add_argument("--centerline-max-jump-norm", type=float, default=0.055, help="中线单帧最大跳变比例，超过则保持上一帧")
    parser.add_argument("--forward-large-offset-norm", type=float, default=0.10, help="Forward mode offset threshold for stronger recovery")
    parser.add_argument("--forward-small-offset-norm", type=float, default=0.045, help="Forward mode offset threshold for gentle steering")
    parser.add_argument("--forward-large-turn-boost", type=float, default=0.35, help="Forward mode extra turn limit for large offsets")
    parser.add_argument("--forward-small-turn-scale", type=float, default=0.35, help="Forward mode yaw scale near center")
    parser.add_argument("--forward-immediate-offset-start-norm", type=float, default=0.0, help="Forward mode begins tiny real-time recentering at this offset")
    parser.add_argument("--forward-immediate-offset-full-norm", type=float, default=0.028, help="Forward mode full tiny recentering by this offset")
    parser.add_argument("--forward-immediate-min-wz", type=float, default=0.05, help="Forward mode minimum tiny recenter yaw")
    parser.add_argument("--forward-immediate-max-wz", type=float, default=0.20, help="Forward mode maximum tiny recenter yaw")
    parser.add_argument("--reverse-heading-recenter-start-deg", type=float, default=6.0, help="倒车时 heading 超过该角度开始强制回正")
    parser.add_argument("--reverse-heading-recenter-full-deg", type=float, default=12.0, help="倒车时 heading 到该角度时使用完整强制回正")
    parser.add_argument("--reverse-heading-recenter-min-wz", type=float, default=0.55, help="倒车 heading 回正的最小角速度")
    parser.add_argument("--reverse-heading-recenter-max-wz", type=float, default=1.35, help="倒车 heading 回正的最大角速度")
    parser.add_argument("--forward-precenter-norm", type=float, default=0.12, help="Forward mode begins straightening before crossing center")
    parser.add_argument("--forward-precenter-damping", type=float, default=0.92, help="Forward mode yaw damping while approaching center")
    parser.add_argument("--forward-speed-turn-reference-vx", type=float, default=0.08, help="Forward mode speed used as neutral turn scale")
    parser.add_argument("--forward-speed-turn-exponent", type=float, default=0.65, help="Forward mode continuous speed-to-turn exponent")
    parser.add_argument("--forward-speed-turn-min-scale", type=float, default=0.65, help="Forward mode minimum turn scale at higher speed")
    parser.add_argument("--forward-speed-turn-max-scale", type=float, default=1.25, help="Forward mode maximum turn scale at lower speed")
    parser.add_argument("--forward-error-slow-vx", type=float, default=0.05, help="Forward mode speed when path error is large")
    parser.add_argument("--forward-error-slow-offset-start-norm", type=float, default=0.045, help="Forward mode offset where speed begins slowing")
    parser.add_argument("--forward-error-slow-offset-full-norm", type=float, default=0.12, help="Forward mode offset where slow speed is fully applied")
    parser.add_argument("--forward-error-slow-heading-start-deg", type=float, default=3.0, help="Forward mode heading where speed begins slowing")
    parser.add_argument("--forward-error-slow-heading-full-deg", type=float, default=9.0, help="Forward mode heading where slow speed is fully applied")
    parser.add_argument("--forward-speed15-start-vx", type=float, default=0.13, help="Speed where 0.15 m/s turn limiting begins")
    parser.add_argument("--forward-speed15-full-vx", type=float, default=0.15, help="Speed where 0.15 m/s turn limiting is fully applied")
    parser.add_argument("--forward-speed15-lookahead-y-ratio", type=float, default=0.54, help="Control point y ratio around 0.15 m/s, smaller looks farther ahead")
    parser.add_argument("--forward-speed15-near-y-ratio", type=float, default=0.72, help="Control point y ratio for large heading around 0.15 m/s")
    parser.add_argument("--forward-speed15-near-heading-start-deg", type=float, default=6.0, help="Heading where 0.15 m/s control point starts moving near")
    parser.add_argument("--forward-speed15-near-heading-full-deg", type=float, default=13.0, help="Heading where 0.15 m/s near control point is fully applied")
    parser.add_argument("--forward-speed15-prediction-gain", type=float, default=1.25, help="Extra prediction gain around 0.15 m/s")
    parser.add_argument("--forward-speed15-max-wz", type=float, default=0.66, help="Yaw limit around 0.15 m/s")
    parser.add_argument("--forward-speed15-large-heading-max-wz", type=float, default=1.05, help="Yaw limit for large heading around 0.15 m/s")
    parser.add_argument("--forward-speed15-max-step", type=float, default=0.36, help="Yaw step limit around 0.15 m/s")
    parser.add_argument("--forward-speed15-large-heading-max-step", type=float, default=0.58, help="Yaw step limit for large heading around 0.15 m/s")
    parser.add_argument("--forward-speed15-low-pass", type=float, default=0.58, help="Yaw smoothing alpha around 0.15 m/s")
    parser.add_argument("--forward-speed15-large-heading-low-pass", type=float, default=0.66, help="Yaw smoothing alpha for large heading around 0.15 m/s")
    parser.add_argument("--forward-speed15-slow-scale", type=float, default=0.68, help="Speed scale while turning around 0.15 m/s")
    parser.add_argument("--forward-speed15-turn-start-norm", type=float, default=0.0, help="Offset where 0.15 m/s early turn begins")
    parser.add_argument("--forward-speed15-heading-start-deg", type=float, default=0.0, help="Heading where 0.15 m/s early turn begins")
    parser.add_argument("--forward-speed15-parallel-offset-start-norm", type=float, default=0.010, help="Parallel offset where 0.15 m/s recentering begins")
    parser.add_argument("--forward-speed15-parallel-heading-max-deg", type=float, default=2.0, help="Maximum heading for parallel recentering")
    parser.add_argument("--forward-speed15-parallel-min-wz", type=float, default=0.14, help="Minimum yaw for parallel recentering")
    parser.add_argument("--forward-speed15-parallel-max-wz", type=float, default=0.30, help="Maximum yaw for parallel recentering")
    parser.add_argument("--forward-align-heading-start-deg", type=float, default=5.0, help="Forward mode begins heading-first alignment at this angle")
    parser.add_argument("--forward-align-heading-full-deg", type=float, default=10.0, help="Forward mode full heading-first alignment at this angle")
    parser.add_argument("--forward-align-max-wz", type=float, default=0.85, help="Forward mode max yaw while heading-first alignment is active")
    parser.add_argument("--forward-align-speed-scale", type=float, default=0.28, help="Forward mode speed scale while heading-first alignment is active")
    parser.add_argument("--forward-prediction-enable", action="store_true", default=True, help="Forward mode predicts near-future error from recent trend")
    parser.add_argument("--forward-prediction-process-gain", type=float, default=0.10, help="Forward mode extra prediction lead from current processing time")
    parser.add_argument("--forward-prediction-max-lead-s", type=float, default=0.08, help="Forward mode maximum prediction lead time in seconds")
    parser.add_argument("--forward-prediction-offset-gain", type=float, default=0.18, help="Forward mode prediction gain for lateral trend")
    parser.add_argument("--forward-prediction-heading-gain", type=float, default=0.16, help="Forward mode prediction gain for heading trend")
    parser.add_argument("--forward-prediction-offset-limit-norm", type=float, default=0.008, help="Forward mode maximum added predicted lateral error")
    parser.add_argument("--forward-prediction-heading-limit-deg", type=float, default=0.8, help="Forward mode maximum added predicted heading error")
    parser.add_argument("--no-forward-drift-correction", action="store_true", help="Disable correction when the centerline keeps drifting sideways")
    parser.add_argument("--forward-drift-rate-alpha", type=float, default=0.35, help="Low-pass alpha for centerline drift rate")
    parser.add_argument("--forward-drift-rate-start-norm-s", type=float, default=0.0, help="Minimum persistent offset drift rate")
    parser.add_argument("--forward-drift-lead-s", type=float, default=0.92, help="Prediction lead for persistent centerline drift")
    parser.add_argument("--forward-drift-offset-limit-norm", type=float, default=0.035, help="Maximum added offset from drift correction")
    parser.add_argument("--forward-drift-counter-min-offset-norm", type=float, default=0.004, help="Minimum immediate offset bias once the red line starts drifting")
    parser.add_argument("--forward-heading-drift-rate-alpha", type=float, default=0.35, help="Low-pass alpha for centerline heading drift rate")
    parser.add_argument("--forward-heading-drift-rate-start-deg-s", type=float, default=0.0, help="Minimum persistent heading drift rate")
    parser.add_argument("--forward-heading-drift-lead-s", type=float, default=0.90, help="Prediction lead for persistent heading drift")
    parser.add_argument("--forward-heading-drift-limit-deg", type=float, default=3.4, help="Maximum added heading from drift correction")
    parser.add_argument("--forward-heading-counter-min-deg", type=float, default=0.30, help="Minimum immediate heading bias once the red line starts rotating")
    parser.add_argument("--forward-exit-offset-start-norm", type=float, default=0.022, help="Post-turn orange-point offset where recentering begins")
    parser.add_argument("--forward-exit-heading-max-deg", type=float, default=4.0, help="Maximum heading for post-turn offset recentering")
    parser.add_argument("--forward-exit-min-wz", type=float, default=0.12, help="Minimum yaw for post-turn offset recentering")
    parser.add_argument("--forward-exit-max-wz", type=float, default=0.28, help="Maximum yaw for post-turn offset recentering")
    parser.add_argument("--forward-speed20-start-vx", type=float, default=0.19, help="Speed where 0.20 m/s response boost begins")
    parser.add_argument("--forward-speed20-full-vx", type=float, default=0.20, help="Speed where 0.20-0.30 m/s response boost is fully applied")
    parser.add_argument("--forward-speed20-drift-scale", type=float, default=1.00, help="Drift prediction scale around 0.20 m/s")
    parser.add_argument("--forward-speed20-max-step", type=float, default=0.24, help="Yaw step floor around 0.20 m/s")
    parser.add_argument("--forward-speed20-low-pass", type=float, default=0.36, help="Yaw smoothing alpha floor around 0.20 m/s")
    parser.add_argument("--forward-speed20-precenter-norm", type=float, default=0.070, help="Offset where 0.20 m/s starts straightening before center")
    parser.add_argument("--forward-speed20-precenter-damping", type=float, default=0.30, help="Yaw damping while 0.20 m/s is approaching center")
    parser.add_argument("--forward-large-turn-counter-enable", action="store_true", default=True, help="Enable opposite yaw after large turns")
    parser.add_argument("--forward-large-turn-counter-heading-start-deg", type=float, default=10.0, help="Heading that arms large-turn counter yaw")
    parser.add_argument("--forward-large-turn-counter-heading-scale", type=float, default=0.5, help="Opposite yaw as a fraction of heading-based yaw")
    parser.add_argument("--forward-large-turn-counter-min-wz", type=float, default=0.22, help="Minimum large-turn counter yaw")
    parser.add_argument("--forward-large-turn-counter-max-wz", type=float, default=0.75, help="Maximum large-turn counter yaw")
    parser.add_argument("--forward-speed20-heading-start-deg", type=float, default=0.0, help="Heading where 0.20 m/s slope-based yaw begins")
    parser.add_argument("--forward-speed20-heading-full-deg", type=float, default=14.0, help="Heading where 0.20 m/s slope-based yaw is fully applied")
    parser.add_argument("--forward-speed20-heading-wz-per-deg", type=float, default=0.050, help="Slope-based yaw gain around 0.20 m/s")
    parser.add_argument("--forward-speed20-heading-min-wz", type=float, default=0.00, help="Minimum slope-based yaw around 0.20 m/s")
    parser.add_argument("--forward-speed20-heading-max-wz", type=float, default=0.72, help="Maximum slope-based yaw around 0.20 m/s")
    parser.add_argument("--forward-speed20-heading-offset-weight", type=float, default=0.22, help="How much offset still contributes when 0.20 m/s heading control is active")
    parser.add_argument("--forward-speed20-offset-start-norm", type=float, default=0.0, help="Offset where 0.20 m/s offset weighting begins")
    parser.add_argument("--forward-speed20-offset-full-norm", type=float, default=0.090, help="Offset where 0.20 m/s offset weighting is fully applied")
    parser.add_argument("--forward-speed20-offset-max-weight", type=float, default=0.55, help="Maximum offset weight around 0.20 m/s")
    parser.add_argument("--no-obstacle-stop", action="store_true", help="Disable stop when the path center is blocked")
    parser.add_argument("--obstacle-stop-y-start-ratio", type=float, default=0.42, help="Top of center obstacle check band, 0=top 1=bottom")
    parser.add_argument("--obstacle-stop-y-end-ratio", type=float, default=0.82, help="Bottom of center obstacle check band, 0=top 1=bottom")
    parser.add_argument("--obstacle-stop-center-width-scale", type=float, default=0.28, help="Checked center corridor width as a fraction of path width")
    parser.add_argument("--obstacle-stop-min-fill-ratio", type=float, default=0.50, help="Minimum path fill ratio inside the checked center corridor")
    parser.add_argument("--obstacle-stop-row-hit-ratio", type=float, default=0.40, help="Fraction of sampled rows that must look blocked to stop")
    parser.add_argument("--obstacle-stop-min-samples", type=int, default=8, help="Minimum sampled rows for obstacle stop")
    parser.add_argument("--lost-stop-frames", type=int, default=12, help="连续多少帧丢线后停车")
    parser.add_argument("--command-timeout-s", type=float, default=0.0, help="超过该时间没有新视觉命令则停车；0 表示不按时间硬停车")
    parser.add_argument("--max-process-s", type=float, default=0.0, help="单帧视觉处理超过该时间则本帧停车；0 表示不按推理耗时硬停车")
    parser.add_argument("--safety-stop-offset-norm", type=float, default=0.26, help="横向偏差超过该比例则停车")
    parser.add_argument("--safety-stop-heading-deg", type=float, default=18.0, help="中线角度超过该值则停车")
    parser.add_argument("--no-latest-frame-reader", action="store_true", help="禁用后台最新帧读取线程")
    parser.add_argument("--startup-unlock-cycles", type=int, default=8, help="上电时发送若干次 unlock")
    parser.add_argument("--low-beam", action="store_true", help="运行时打开近光灯")
    parser.add_argument("--no-control", action="store_true", help="Run vision only without sending vehicle control")
    parser.add_argument("--ros-publish", action="store_true", help="Publish preview and status through ROS topics")
    parser.add_argument("--ros-control", action="store_true", help="Publish /linerun/cmd_vel and consume /linerun/drive_mode instead of direct CAN")
    parser.add_argument("--ros-image-topic", default="/linerun/preview/compressed", help="ROS compressed image topic")
    parser.add_argument("--ros-status-topic", default="/linerun/status", help="ROS status json topic")
    parser.add_argument("--ros-cmd-vel-topic", default="/linerun/cmd_vel", help="ROS cmd_vel topic")
    parser.add_argument("--ros-drive-mode-topic", default="/linerun/drive_mode", help="ROS drive mode json topic")
    parser.add_argument("--ros-preview-width", type=int, default=640, help="Published preview width")
    parser.add_argument("--ros-preview-height", type=int, default=360, help="Published preview height")
    parser.add_argument("--ros-preview-jpeg-quality", type=int, default=35, help="Published preview JPEG quality (lower is lighter)")
    parser.add_argument("--forward-wz-sign", type=float, default=1.0, help="Forward mode yaw sign multiplier after control output")
    parser.add_argument("--reverse-wz-sign", type=float, default=1.0, help="Reverse mode yaw sign multiplier after control output")
    parser.add_argument("--reverse-turn-scale", type=float, default=1.0, help="Reverse mode yaw multiplier")
    parser.add_argument("--reverse-kp-offset", type=float, default=9.0, help="Reverse mode lateral gain")
    parser.add_argument("--reverse-kp-heading", type=float, default=0.08, help="Reverse mode heading gain")
    parser.add_argument("--reverse-max-wz", type=float, default=4.5, help="Reverse mode max yaw")
    parser.add_argument("--reverse-min-effective-wz", type=float, default=1.20, help="Reverse mode minimum effective yaw compensation")
    parser.add_argument("--reverse-control-lookahead-ratio", type=float, default=0.78, help="Reverse mode control lookahead")
    parser.add_argument("--reverse-crossing-reset-norm", type=float, default=0.15, help="Reverse mode crossing reset threshold")
    parser.add_argument("--reverse-side-avoid-gain", type=float, default=2.2, help="Reverse mode side clearance avoidance gain")
    parser.add_argument("--reverse-side-avoid-deadband", type=float, default=0.04, help="Reverse mode side clearance normalized deadband")
    parser.add_argument("--reverse-side-avoid-max", type=float, default=1.2, help="Reverse mode side clearance max yaw add")
    parser.add_argument("--reverse-near-gain", type=float, default=1.4, help="Reverse mode near-camera lateral correction gain")
    parser.add_argument("--reverse-near-ratio", type=float, default=0.06, help="Reverse mode near-camera point ratio, 0=bottom, 1=top")
    parser.add_argument("--reverse-near-max", type=float, default=0.30, help="Reverse mode max near-camera yaw add")
    parser.add_argument("--reverse-heading-turn-gain", type=float, default=0.055, help="Reverse mode extra turn limit per heading degree")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def open_capture(args: argparse.Namespace) -> cv2.VideoCapture:
    source = args.source
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
    elif source.startswith("/dev/video"):
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(f"failed to open source: {source}")

    if source.isdigit() or source.startswith("/dev/video"):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.camera_width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.camera_height))
        capture.set(cv2.CAP_PROP_FPS, float(args.camera_fps))
        if len(args.camera_fourcc) == 4:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.camera_fourcc))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def is_camera_source(source: str) -> bool:
    return source.isdigit() or source.startswith("/dev/video")


class LatestFrameReader:
    def __init__(self, capture: cv2.VideoCapture) -> None:
        self.capture = capture
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._timestamp = 0.0
        self._error: BaseException | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="latest-camera-frame", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)
        if self._error is not None:
            raise RuntimeError(f"failed to start camera reader: {self._error}") from self._error

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    self._error = RuntimeError("camera stream ended or read failed")
                    self._ready.set()
                    break
                with self._lock:
                    self._frame = frame
                    self._timestamp = time.perf_counter()
                self._ready.set()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._ready.set()

    def read(self, timeout_s: float = 1.0) -> tuple[bool, np.ndarray | None, float]:
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        while True:
            if self._error is not None:
                raise RuntimeError(f"camera reader stopped: {self._error}") from self._error
            with self._lock:
                if self._frame is not None:
                    return True, self._frame.copy(), self._timestamp
            if time.perf_counter() >= deadline:
                return False, None, 0.0
            time.sleep(0.005)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def flip_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "horizontal":
        return cv2.flip(frame, 1)
    if mode == "vertical":
        return cv2.flip(frame, 0)
    if mode == "both":
        return cv2.flip(frame, -1)
    return frame


def build_mask(result: FrameResult) -> np.ndarray:
    height, width = result.frame_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for lane_mask, lane_box in result.masks_with_boxes:
        if lane_mask.size == 0 or lane_box.size != 4:
            continue
        x1, y1, x2, y2 = lane_box.astype(int).tolist()
        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        lane_mask_u8 = np.where(lane_mask > 0, 255, 0).astype(np.uint8, copy=False)
        roi = mask[y1:y2, x1:x2]
        np.maximum(roi, lane_mask_u8, out=roi)
    return mask


def compute_heading_deg(centerline: CenterlineResult) -> float:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return 0.0
    dx = float(centerline.bottom[0] - centerline.top[0])
    dy = float(centerline.bottom[1] - centerline.top[1])
    if abs(dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, dy))


def centerline_control_point(
    centerline: CenterlineResult,
    args: argparse.Namespace,
    image_height: int | None = None,
) -> tuple[float, float] | None:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return None
    if image_height is not None and image_height > 1:
        y_ratio = float(np.clip(getattr(args, "control_point_near_y_ratio", 0.65), 0.0, 1.0))
        y = float(image_height - 1) * y_ratio
        return centerline_point_at_y(centerline, y)
    lookahead = float(np.clip(getattr(args, "control_lookahead_ratio", 0.55), 0.0, 1.0))
    return centerline_point_at_ratio(centerline, lookahead)


def centerline_point_at_y(centerline: CenterlineResult, y: float) -> tuple[float, float] | None:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return None
    bottom_x, bottom_y = centerline.bottom
    top_x, top_y = centerline.top
    dy = float(top_y) - float(bottom_y)
    if abs(dy) < 1e-6:
        return float(bottom_x), float(y)
    t = (float(y) - float(bottom_y)) / dy
    x = (1.0 - t) * float(bottom_x) + t * float(top_x)
    return x, float(y)


def centerline_point_at_ratio(centerline: CenterlineResult, ratio: float) -> tuple[float, float] | None:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return None
    lookahead = float(np.clip(ratio, 0.0, 1.0))
    bottom_x, bottom_y = centerline.bottom
    top_x, top_y = centerline.top
    x = (1.0 - lookahead) * float(bottom_x) + lookahead * float(top_x)
    y = (1.0 - lookahead) * float(bottom_y) + lookahead * float(top_y)
    return x, y


def control_args_for_direction(args: argparse.Namespace, reverse: bool) -> argparse.Namespace:
    if not reverse:
        return args
    tuned = copy.copy(args)
    tuned.kp_offset = float(getattr(args, "reverse_kp_offset", 9.0))
    tuned.kp_heading = float(getattr(args, "reverse_kp_heading", 0.14))
    tuned.max_wz = float(getattr(args, "reverse_max_wz", 1.5))
    tuned.min_effective_wz = float(getattr(args, "reverse_min_effective_wz", getattr(args, "min_effective_wz", 1.20)))
    tuned.control_lookahead_ratio = float(getattr(args, "reverse_control_lookahead_ratio", 0.78))
    tuned.control_point_near_y_ratio = float(getattr(args, "reverse_control_point_y_ratio", 0.54))
    tuned.crossing_reset_norm = float(getattr(args, "reverse_crossing_reset_norm", 0.15))
    tuned.heading_turn_gain = float(getattr(args, "reverse_heading_turn_gain", 0.10))
    tuned.disable_offset_heading_protection = False
    return tuned


def side_clearance_balance(
    centerline: CenterlineResult,
    control_point: tuple[float, float] | None,
    width: int,
) -> float | None:
    trapezoid = getattr(centerline, "trapezoid", None)
    if control_point is None or trapezoid is None or len(trapezoid) != 4:
        return None
    left_top, right_top, right_bottom, left_bottom = trapezoid
    y_top = float(left_top[1] + right_top[1]) * 0.5
    y_bottom = float(left_bottom[1] + right_bottom[1]) * 0.5
    if abs(y_bottom - y_top) < 1.0:
        return None
    t = float(np.clip((float(control_point[1]) - y_top) / (y_bottom - y_top), 0.0, 1.0))
    left_x = (1.0 - t) * float(left_top[0]) + t * float(left_bottom[0])
    right_x = (1.0 - t) * float(right_top[0]) + t * float(right_bottom[0])
    cp_x = float(control_point[0])
    left_clearance = max(0.0, cp_x - left_x)
    right_clearance = max(0.0, right_x - cp_x)
    total = max(1.0, left_clearance + right_clearance, float(width) * 0.15)
    return float((right_clearance - left_clearance) / total)


def apply_reverse_side_avoidance(
    body_cmd: BodyCommand,
    centerline: CenterlineResult,
    control_point: tuple[float, float] | None,
    width: int,
    args: argparse.Namespace,
) -> BodyCommand:
    gain = float(getattr(args, "reverse_side_avoid_gain", 0.0))
    if gain <= 0.0:
        return body_cmd
    balance = side_clearance_balance(centerline, control_point, width)
    if balance is None:
        return body_cmd
    deadband = float(getattr(args, "reverse_side_avoid_deadband", 0.04))
    if abs(balance) <= deadband:
        return body_cmd
    correction = math.copysign(abs(balance) - deadband, balance)
    reverse_wz_sign = float(getattr(args, "reverse_wz_sign", 1.0))
    reverse_turn_scale = float(np.clip(getattr(args, "reverse_turn_scale", 1.0), 0.05, 1.0))
    # This function runs before the final reverse yaw multiplier is applied.
    # Divide by that multiplier so the sent yaw moves away from the closer side.
    output_to_pre_reverse = 1.0 / max(0.05, abs(reverse_wz_sign * reverse_turn_scale))
    output_sign = 1.0 if reverse_wz_sign >= 0.0 else -1.0
    add_wz = (
        float(args.steer_sign)
        * output_sign
        * correction
        * gain
        * output_to_pre_reverse
    )
    add_wz = clamp(add_wz, -float(getattr(args, "reverse_side_avoid_max", 1.2)), float(getattr(args, "reverse_side_avoid_max", 1.2)))
    max_wz = max(0.2, float(getattr(args, "reverse_max_wz", getattr(args, "max_wz", 1.5))))
    body_cmd.wz = clamp(body_cmd.wz + add_wz, -max_wz, max_wz)
    return body_cmd


def apply_reverse_near_correction(
    body_cmd: BodyCommand,
    centerline: CenterlineResult,
    width: int,
    target_center_offset_px: float,
    args: argparse.Namespace,
) -> BodyCommand:
    gain = float(getattr(args, "reverse_near_gain", 0.0))
    if gain <= 0.0:
        return body_cmd
    near_point = centerline_point_at_ratio(centerline, float(getattr(args, "reverse_near_ratio", 0.10)))
    if near_point is None:
        return body_cmd
    target_x = target_center_x(width, argparse.Namespace(target_center_offset_px=target_center_offset_px))
    near_offset_norm = (float(near_point[0]) - target_x) / max(1.0, float(width) * 0.5)
    if abs(near_offset_norm) < 0.045:
        return body_cmd
    effective_offset = math.copysign(abs(near_offset_norm) - 0.045, near_offset_norm)
    add_wz = float(args.steer_sign) * effective_offset * gain
    add_wz = clamp(add_wz, -float(getattr(args, "reverse_near_max", 0.65)), float(getattr(args, "reverse_near_max", 0.65)))
    max_wz = max(0.2, float(getattr(args, "reverse_max_wz", getattr(args, "max_wz", 1.5))))
    body_cmd.wz = clamp(body_cmd.wz + add_wz, -max_wz, max_wz)
    return body_cmd


def apply_reverse_intersection_correction(
    body_cmd: BodyCommand,
    centerline: CenterlineResult,
    width: int,
    height: int,
    reference_args: argparse.Namespace,
    args: argparse.Namespace,
) -> BodyCommand:
    simple_cmd, _, _, _ = compute_simple_reverse_track_command(
        centerline,
        width,
        height,
        body_cmd.vx,
        body_cmd.wz,
        0.0,
        0,
        reference_args,
        args,
    )
    return simple_cmd


def compute_simple_reverse_track_command(
    centerline: CenterlineResult,
    width: int,
    height: int,
    cruise_vx: float,
    smoothed_wz: float,
    previous_control_error_norm: float,
    reverse_drift_streak: int,
    reference_args: argparse.Namespace,
    args: argparse.Namespace,
) -> tuple[BodyCommand, float, float, int]:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return BodyCommand(gear=args.gear, vx=cruise_vx, wz=0.0, vy=0.0), 0.0, 0.0, 0

    red_top = centerline_point_at_y(centerline, 0.0)
    red_bottom = centerline_point_at_y(centerline, float(height - 1))
    if red_top is None or red_bottom is None:
        return BodyCommand(gear=args.gear, vx=cruise_vx, wz=0.0, vy=0.0), 0.0, 0.0, 0
    blue_bottom_x = vehicle_reference_x(width, height, float(height - 1), reference_args)
    blue_top_x = vehicle_reference_x(width, height, 0.0, reference_args)
    top_diff_norm = (float(red_top[0]) - blue_top_x) / max(1.0, float(width) * 0.5)
    bottom_diff_norm = (float(red_bottom[0]) - blue_bottom_x) / max(1.0, float(width) * 0.5)
    intersection = line_intersection(
        (float(red_top[0]), 0.0),
        (float(red_bottom[0]), float(height - 1)),
        (blue_top_x, 0.0),
        (blue_bottom_x, float(height - 1)),
    )
    upper_probe_y = float(height - 1) * float(getattr(args, "reverse_upper_probe_base_ratio", 0.10))
    if intersection is not None:
        _, iy = intersection
        upper_limit_y = float(np.clip(iy, 0.0, float(height - 1)))
        upper_probe_y = float(getattr(args, "reverse_upper_probe_intersection_scale", 0.28)) * upper_limit_y
    red_upper = centerline_point_at_y(centerline, upper_probe_y)
    if red_upper is None:
        red_upper = red_top
    blue_upper_x = vehicle_reference_x(width, height, upper_probe_y, reference_args)
    upper_diff_norm = (float(red_upper[0]) - blue_upper_x) / max(1.0, float(width) * 0.5)
    control_error_norm = (
        float(getattr(args, "reverse_top_error_weight", 0.58)) * top_diff_norm
        + (1.0 - float(getattr(args, "reverse_top_error_weight", 0.58))) * upper_diff_norm
    )
    heading_abs = abs(compute_heading_deg(centerline) - float(getattr(reference_args, "vehicle_direction_angle_deg", 0.0)))
    parallel_amount = 1.0 - linear_ramp(
        heading_abs,
        float(getattr(args, "reverse_parallel_heading_start_deg", 4.0)),
        float(getattr(args, "reverse_parallel_heading_full_deg", 10.0)),
    )
    parallel_error_norm = (
        float(getattr(args, "reverse_parallel_bottom_weight", 0.65)) * bottom_diff_norm
        + (1.0 - float(getattr(args, "reverse_parallel_bottom_weight", 0.65))) * upper_diff_norm
    )
    overlap_error_norm = (
        float(getattr(args, "reverse_overlap_bottom_weight", 0.55)) * bottom_diff_norm
        + (1.0 - float(getattr(args, "reverse_overlap_bottom_weight", 0.55))) * top_diff_norm
    )
    parallel_mix = float(np.clip(getattr(args, "reverse_parallel_mix", 0.75), 0.0, 1.0)) * parallel_amount
    control_error_norm = (1.0 - parallel_mix) * control_error_norm + parallel_mix * parallel_error_norm
    active_alignment_error_norm = max(
        abs(top_diff_norm),
        abs(upper_diff_norm),
        abs(bottom_diff_norm),
        abs(parallel_error_norm),
        abs(overlap_error_norm),
        abs(control_error_norm),
    )
    error_delta_norm = control_error_norm - float(previous_control_error_norm)
    drift_delta_start_norm = float(getattr(args, "reverse_drift_error_delta_norm", 0.012))
    drift_streak_start_norm = float(getattr(args, "reverse_drift_streak_error_norm", 0.010))
    if (
        previous_control_error_norm * control_error_norm > 0.0
        and abs(control_error_norm) > abs(previous_control_error_norm)
        and abs(error_delta_norm) > drift_delta_start_norm
        and abs(control_error_norm) > drift_streak_start_norm
    ):
        reverse_drift_streak = max(0, int(reverse_drift_streak)) + 1
    elif previous_control_error_norm * control_error_norm <= 0.0 or abs(control_error_norm) <= drift_streak_start_norm * 0.5:
        reverse_drift_streak = 0
    else:
        reverse_drift_streak = max(0, int(reverse_drift_streak) - 1)
    gain = float(getattr(args, "reverse_top_x_gain", 15.0))
    if bool(getattr(args, "reverse_force_turn_test", False)):
        threshold = max(0.0, float(getattr(args, "reverse_force_turn_threshold_norm", 0.015)))
        if abs(control_error_norm) <= threshold:
            desired_geom_wz = 0.0
        else:
            fixed_wz = abs(float(getattr(args, "reverse_force_turn_wz", 1.60)))
            desired_geom_wz = -math.copysign(fixed_wz, control_error_norm)
    else:
        desired_geom_wz = -control_error_norm * gain
    desired_geom_wz += -overlap_error_norm * float(getattr(args, "reverse_overlap_gain", 7.5))
    if abs(overlap_error_norm) >= float(getattr(args, "reverse_overlap_start_norm", 0.004)):
        overlap_min_wz = abs(float(getattr(args, "reverse_overlap_min_wz", 0.18)))
        overlap_full_norm = max(
            float(getattr(args, "reverse_overlap_start_norm", 0.004)) + 1e-6,
            float(getattr(args, "reverse_overlap_full_norm", 0.030)),
        )
        overlap_amount = linear_ramp(
            abs(overlap_error_norm),
            float(getattr(args, "reverse_overlap_start_norm", 0.004)),
            overlap_full_norm,
        )
        overlap_wz = overlap_min_wz + overlap_amount * abs(float(getattr(args, "reverse_overlap_max_wz", 0.65)) - overlap_min_wz)
        if abs(desired_geom_wz) < overlap_wz:
            desired_geom_wz = -math.copysign(overlap_wz, overlap_error_norm)
    if parallel_amount > 0.0:
        parallel_gain = float(getattr(args, "reverse_parallel_gain", 8.0))
        desired_geom_wz += -parallel_error_norm * parallel_gain * parallel_amount
        parallel_boost = linear_ramp(
            abs(parallel_error_norm),
            float(getattr(args, "reverse_parallel_boost_start_norm", 0.05)),
            float(getattr(args, "reverse_parallel_boost_full_norm", 0.18)),
        ) * float(getattr(args, "reverse_parallel_wz_boost", 0.80)) * parallel_amount
        if parallel_boost > 0.0:
            desired_geom_wz += -math.copysign(parallel_boost, parallel_error_norm)
    if (
        previous_control_error_norm * control_error_norm > 0.0
        and abs(control_error_norm) < abs(previous_control_error_norm)
        and abs(control_error_norm) < float(getattr(args, "reverse_precenter_error_norm", 0.160))
    ):
        shrink = linear_ramp(
            abs(control_error_norm),
            0.0,
            max(1e-6, float(getattr(args, "reverse_precenter_error_norm", 0.160))),
        )
        precenter_damping = float(np.clip(getattr(args, "reverse_precenter_damping", 0.18), 0.0, 1.0))
        desired_geom_wz *= precenter_damping + shrink * (1.0 - precenter_damping)
    if (
        previous_control_error_norm * control_error_norm > 0.0
        and abs(control_error_norm) < abs(previous_control_error_norm)
    ):
        counter_start_norm = float(getattr(args, "reverse_precenter_counter_start_norm", 0.10))
        counter_full_norm = float(getattr(args, "reverse_precenter_counter_full_norm", 0.025))
        if counter_start_norm < counter_full_norm:
            counter_start_norm, counter_full_norm = counter_full_norm, counter_start_norm
        if abs(control_error_norm) <= counter_start_norm:
            center_amount = 1.0 - linear_ramp(
                abs(control_error_norm),
                counter_full_norm,
                max(counter_full_norm + 1e-6, counter_start_norm),
            )
            approach_amount = linear_ramp(
                abs(previous_control_error_norm) - abs(control_error_norm),
                float(getattr(args, "reverse_precenter_counter_delta_start_norm", 0.003)),
                float(getattr(args, "reverse_precenter_counter_delta_full_norm", 0.016)),
            )
            counter_amount = center_amount * approach_amount
            if counter_amount > 0.0:
                counter_min_wz = abs(float(getattr(args, "reverse_precenter_counter_min_wz", 0.10)))
                counter_max_wz = abs(float(getattr(args, "reverse_precenter_counter_max_wz", 0.26)))
                counter_mag = counter_min_wz + counter_amount * max(0.0, counter_max_wz - counter_min_wz)
                counter_wz = math.copysign(counter_mag, control_error_norm)
                counter_blend = float(np.clip(getattr(args, "reverse_precenter_counter_blend", 0.85), 0.0, 1.0)) * counter_amount
                desired_geom_wz = (1.0 - counter_blend) * desired_geom_wz + counter_blend * counter_wz
    if (
        previous_control_error_norm * control_error_norm > 0.0
        and abs(control_error_norm) > abs(previous_control_error_norm)
        and abs(error_delta_norm) > drift_delta_start_norm
    ):
        streak_start = max(1, int(getattr(args, "reverse_drift_streak_start_frames", 3)))
        if reverse_drift_streak >= streak_start:
            drift_boost = abs(float(getattr(args, "reverse_drift_wz_boost", 0.10)))
            max_extra = abs(float(getattr(args, "reverse_drift_streak_extra_wz", 0.18)))
            full_frames = max(streak_start, int(getattr(args, "reverse_drift_streak_full_frames", 8)))
            streak_amount = linear_ramp(float(reverse_drift_streak), float(streak_start), float(full_frames))
            desired_geom_wz += -math.copysign(drift_boost + max_extra * streak_amount, control_error_norm)
    min_wz = abs(float(getattr(args, "reverse_top_x_min_wz", 0.0)))
    max_wz_geom = abs(float(getattr(args, "reverse_top_x_max_wz", 4.50)))
    if 0.0 < abs(desired_geom_wz) < min_wz:
        desired_geom_wz = math.copysign(min_wz, desired_geom_wz)
    desired_geom_wz = clamp(desired_geom_wz, -max_wz_geom, max_wz_geom)

    max_wz = max(0.2, float(getattr(args, "reverse_max_wz", getattr(args, "max_wz", 1.5))))
    smoothed_wz = clamp(desired_geom_wz, -max_wz, max_wz)
    min_effective_wz = max(0.0, float(getattr(args, "min_effective_wz", getattr(args, "reverse_min_effective_wz", 1.20))))
    active_hold_error_norm = max(
        1e-4,
        float(getattr(args, "reverse_active_hold_error_norm", 0.0012)),
    )
    if active_alignment_error_norm >= active_hold_error_norm:
        direction_source = desired_geom_wz
        if abs(direction_source) <= 1e-6:
            for candidate in (
                overlap_error_norm,
                control_error_norm,
                parallel_error_norm,
                upper_diff_norm,
                top_diff_norm,
                bottom_diff_norm,
            ):
                if abs(candidate) > 1e-6:
                    direction_source = -candidate
                    break
        if abs(smoothed_wz) < min_effective_wz and abs(direction_source) > 1e-6:
            smoothed_wz = math.copysign(min_effective_wz, direction_source)
    elif 0.0 < abs(smoothed_wz) < min_effective_wz:
        smoothed_wz = 0.0
    speed_full_wz = max(0.2, float(getattr(args, "reverse_speed_linear_full_wz", 4.0)))
    speed_min_scale = float(np.clip(getattr(args, "reverse_speed_linear_min_scale", 0.35), 0.05, 1.0))
    turn_amount = float(np.clip(abs(smoothed_wz) / speed_full_wz, 0.0, 1.0))
    speed_scale = 1.0 - turn_amount * (1.0 - speed_min_scale)
    offset_slow_amount = linear_ramp(
        abs(control_error_norm),
        float(getattr(args, "reverse_offset_slow_start_norm", 0.018)),
        float(getattr(args, "reverse_offset_slow_full_norm", 0.080)),
    )
    offset_slow_min_scale = float(np.clip(getattr(args, "reverse_offset_slow_min_scale", 0.82), 0.05, 1.0))
    if offset_slow_amount > 0.0:
        speed_scale = min(speed_scale, (1.0 - offset_slow_amount) + offset_slow_amount * offset_slow_min_scale)
    vx_mag = clamp(abs(float(cruise_vx)) * speed_scale, 0.0, float(args.max_vx))
    body_cmd = BodyCommand(
        gear=args.gear,
        vx=vx_mag * (-1.0 if float(cruise_vx) < 0.0 else 1.0),
        wz=smoothed_wz,
        vy=0.0,
    )
    return body_cmd, smoothed_wz, control_error_norm, reverse_drift_streak


def detect_center_obstacle_stop(
    mask: np.ndarray,
    centerline: CenterlineResult,
    args: argparse.Namespace,
) -> tuple[bool, tuple[int, int, int, int] | None, float]:
    if bool(getattr(args, "no_obstacle_stop", False)):
        return False, None, 0.0
    if mask.ndim != 2 or mask.size == 0 or not centerline.found or centerline.trapezoid is None:
        return False, None, 0.0

    h, w = mask.shape[:2]
    y_start_ratio = float(np.clip(getattr(args, "obstacle_stop_y_start_ratio", 0.42), 0.0, 1.0))
    y_end_ratio = float(np.clip(getattr(args, "obstacle_stop_y_end_ratio", 0.82), 0.0, 1.0))
    if y_end_ratio <= y_start_ratio:
        y_end_ratio = min(1.0, y_start_ratio + 0.05)
    y0 = int(round((h - 1) * y_start_ratio))
    y1 = int(round((h - 1) * y_end_ratio))
    if y1 <= y0:
        return False, None, 0.0

    top_left, top_right, _, bottom_left = centerline.trapezoid
    top_y = float(top_left[1])
    bottom_y = float(bottom_left[1])
    if abs(bottom_y - top_y) < 1.0:
        return False, None, 0.0

    center_width_scale = float(np.clip(getattr(args, "obstacle_stop_center_width_scale", 0.28), 0.05, 0.8))
    min_fill_ratio = float(np.clip(getattr(args, "obstacle_stop_min_fill_ratio", 0.55), 0.05, 1.0))
    min_samples = max(4, int(getattr(args, "obstacle_stop_min_samples", 8)))
    sample_rows = max(min_samples, int((y1 - y0 + 1) / 6))
    blocked_rows = 0
    sampled_rows = 0
    min_x = w - 1
    max_x = 0

    for y in np.linspace(y0, y1, num=sample_rows):
        y_f = float(y)
        point = centerline_point_at_y(centerline, y_f)
        if point is None:
            continue
        t = float(np.clip((y_f - top_y) / (bottom_y - top_y), 0.0, 1.0))
        left_x = (1.0 - t) * float(top_left[0]) + t * float(bottom_left[0])
        right_x = (1.0 - t) * float(top_right[0]) + t * float(centerline.trapezoid[2][0])
        lane_width = max(8.0, right_x - left_x)
        center_width = max(6.0, lane_width * center_width_scale)
        x1 = int(round(np.clip(point[0] - center_width * 0.5, 0.0, w - 1.0)))
        x2 = int(round(np.clip(point[0] + center_width * 0.5, 0.0, w - 1.0)))
        if x2 <= x1:
            continue
        row = mask[int(round(np.clip(y_f, 0.0, h - 1.0))), x1:x2]
        if row.size < 3:
            continue
        fill_ratio = float(np.count_nonzero(row > 0)) / float(row.size)
        sampled_rows += 1
        min_x = min(min_x, x1)
        max_x = max(max_x, x2)
        if fill_ratio < min_fill_ratio:
            blocked_rows += 1

    if sampled_rows < max(3, min_samples // 2):
        return False, None, 0.0

    blocked_ratio = float(blocked_rows) / float(sampled_rows)
    blocked = blocked_ratio >= float(np.clip(getattr(args, "obstacle_stop_row_hit_ratio", 0.35), 0.05, 1.0))
    zone = None if min_x >= max_x else (int(min_x), int(y0), int(max_x), int(y1))
    return blocked, zone, blocked_ratio


def _point_distance(a: tuple[int, int] | None, b: tuple[int, int] | None) -> float:
    if a is None or b is None:
        return float("inf")
    dx = float(a[0] - b[0])
    dy = float(a[1] - b[1])
    return float((dx * dx + dy * dy) ** 0.5)


def _lerp_point(a: tuple[int, int], b: tuple[int, int], alpha: float) -> tuple[int, int]:
    return (
        int(round((1.0 - alpha) * float(a[0]) + alpha * float(b[0]))),
        int(round((1.0 - alpha) * float(a[1]) + alpha * float(b[1]))),
    )


def stabilize_centerline(
    previous: CenterlineResult | None,
    current: CenterlineResult,
    frame_shape: tuple[int, int],
    args: argparse.Namespace,
) -> CenterlineResult:
    if not current.found or current.top is None or current.bottom is None:
        return current
    if previous is None or not previous.found or previous.top is None or previous.bottom is None:
        return current

    height, width = frame_shape[:2]
    max_jump = max(18.0, float(args.centerline_max_jump_norm) * max(float(width), float(height)))
    top_jump = _point_distance(previous.top, current.top)
    bottom_jump = _point_distance(previous.bottom, current.bottom)
    if max(top_jump, bottom_jump) > max_jump:
        top_alpha = min(1.0, max_jump / max(1.0, top_jump))
        bottom_alpha = min(1.0, max_jump / max(1.0, bottom_jump))
        top = _lerp_point(previous.top, current.top, top_alpha)
        bottom = _lerp_point(previous.bottom, current.bottom, bottom_alpha)
        dx = float(bottom[0] - top[0])
        dy = float(bottom[1] - top[1])
        length = float((dx * dx + dy * dy) ** 0.5)
        return CenterlineResult(found=True, top=top, bottom=bottom, length=length, trapezoid=getattr(current, "trapezoid", None))

    alpha = float(np.clip(args.centerline_stabilize_alpha, 0.0, 1.0))
    top = _lerp_point(previous.top, current.top, alpha)
    bottom = _lerp_point(previous.bottom, current.bottom, alpha)
    trapezoid = None
    prev_trapezoid = getattr(previous, "trapezoid", None)
    curr_trapezoid = getattr(current, "trapezoid", None)
    if prev_trapezoid is not None and curr_trapezoid is not None and len(prev_trapezoid) == len(curr_trapezoid):
        trapezoid = tuple(_lerp_point(pa, ca, alpha) for pa, ca in zip(prev_trapezoid, curr_trapezoid))
    elif curr_trapezoid is not None:
        trapezoid = curr_trapezoid

    dx = float(bottom[0] - top[0])
    dy = float(bottom[1] - top[1])
    length = float((dx * dx + dy * dy) ** 0.5)
    return CenterlineResult(found=True, top=top, bottom=bottom, length=length, trapezoid=trapezoid)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smooth_value(previous: float, current: float, alpha: float) -> float:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (1.0 - alpha) * previous + alpha * current


def slew_limit(target: float, previous: float, max_step: float) -> float:
    if max_step <= 0.0:
        return target
    return clamp(target, previous - max_step, previous + max_step)


def linear_ramp(value: float, start: float, full: float) -> float:
    if full <= start:
        return 1.0 if value >= full else 0.0
    return float(np.clip((value - start) / (full - start), 0.0, 1.0))


def speed15_amount_for_vx(vx: float, args: argparse.Namespace) -> float:
    return linear_ramp(
        abs(float(vx)),
        float(getattr(args, "forward_speed15_start_vx", 0.13)),
        float(getattr(args, "forward_speed15_full_vx", 0.15)),
    )


def speed20_amount_for_vx(vx: float, args: argparse.Namespace) -> float:
    return linear_ramp(
        abs(float(vx)),
        float(getattr(args, "forward_speed20_start_vx", 0.19)),
        float(getattr(args, "forward_speed20_full_vx", 0.20)),
    )


def adjust_control_point_for_speed15(
    centerline: CenterlineResult,
    control_point: tuple[float, float] | None,
    image_height: int,
    cruise_vx: float,
    reverse: bool,
    args: argparse.Namespace,
) -> tuple[float, float] | None:
    if control_point is None or not centerline.found or image_height <= 1:
        return control_point
    amount = speed15_amount_for_vx(cruise_vx, args)
    if amount <= 0.0:
        return control_point
    current_ratio = float(control_point[1]) / max(1.0, float(image_height - 1))
    far_ratio = float(np.clip(getattr(args, "forward_speed15_lookahead_y_ratio", 0.54), 0.0, 1.0))
    heading_abs = abs(compute_heading_deg(centerline))
    near_amount = linear_ramp(
        heading_abs,
        float(getattr(args, "forward_speed15_near_heading_start_deg", 6.0)),
        float(getattr(args, "forward_speed15_near_heading_full_deg", 13.0)),
    )
    near_ratio = float(np.clip(getattr(args, "forward_speed15_near_y_ratio", 0.72), 0.0, 1.0))
    speed15_ratio = (1.0 - near_amount) * far_ratio + near_amount * near_ratio
    y_ratio = (1.0 - amount) * current_ratio + amount * speed15_ratio
    return centerline_point_at_y(centerline, float(image_height - 1) * y_ratio) or control_point


def adjust_control_point_for_reverse_heading(
    centerline: CenterlineResult,
    control_point: tuple[float, float] | None,
    image_height: int,
    heading_deg: float,
    reverse: bool,
    args: argparse.Namespace,
) -> tuple[float, float] | None:
    if not reverse or control_point is None or not centerline.found or image_height <= 1:
        return control_point
    amount = linear_ramp(
        abs(float(heading_deg)),
        float(getattr(args, "reverse_heading_focus_start_deg", 4.0)),
        float(getattr(args, "reverse_heading_focus_full_deg", 10.0)),
    )
    if amount <= 0.0:
        return control_point
    current_ratio = float(control_point[1]) / max(1.0, float(image_height - 1))
    focus_ratio = float(np.clip(getattr(args, "reverse_heading_focus_y_ratio", 0.40), 0.0, 1.0))
    y_ratio = (1.0 - amount) * current_ratio + amount * focus_ratio
    return centerline_point_at_y(centerline, float(image_height - 1) * y_ratio) or control_point


def apply_centerline_drift_bias(
    offset_norm: float,
    offset_rate_norm_s: float,
    cruise_vx: float,
    reverse: bool,
    args: argparse.Namespace,
) -> float:
    if bool(getattr(args, "no_forward_drift_correction", False)):
        return offset_norm
    if abs(float(cruise_vx)) <= 1e-6:
        return offset_norm

    rate = float(offset_rate_norm_s)
    threshold = float(getattr(args, "forward_drift_rate_start_norm_s", 0.030))
    if abs(rate) <= max(1e-6, threshold):
        return offset_norm

    effective_rate = math.copysign(abs(rate) - threshold, rate)
    lead_s = max(0.0, float(getattr(args, "forward_drift_lead_s", 0.28)))
    limit = max(0.0, float(getattr(args, "forward_drift_offset_limit_norm", 0.020)))
    speed20_amount = speed20_amount_for_vx(cruise_vx, args)
    scale = 1.0 + speed20_amount * (float(getattr(args, "forward_speed20_drift_scale", 1.10)) - 1.0)
    drift_add = effective_rate * lead_s * scale
    min_add = max(0.0, float(getattr(args, "forward_drift_counter_min_offset_norm", 0.0)))
    if min_add > 0.0 and abs(drift_add) < min_add:
        drift_add = math.copysign(min_add, effective_rate)
    drift_add = clamp(drift_add, -limit, limit)
    return float(offset_norm + drift_add)


def apply_heading_drift_bias(
    heading_deg: float,
    heading_rate_deg_s: float,
    cruise_vx: float,
    reverse: bool,
    args: argparse.Namespace,
) -> float:
    if bool(getattr(args, "no_forward_drift_correction", False)):
        return heading_deg
    if abs(float(cruise_vx)) <= 1e-6:
        return heading_deg

    rate = float(heading_rate_deg_s)
    threshold = float(getattr(args, "forward_heading_drift_rate_start_deg_s", 2.5))
    if abs(rate) <= max(1e-6, threshold):
        return heading_deg

    effective_rate = math.copysign(abs(rate) - threshold, rate)
    lead_s = max(0.0, float(getattr(args, "forward_heading_drift_lead_s", 0.30)))
    limit = max(0.0, float(getattr(args, "forward_heading_drift_limit_deg", 2.2)))
    speed20_amount = speed20_amount_for_vx(cruise_vx, args)
    scale = 1.0 + speed20_amount * (float(getattr(args, "forward_speed20_drift_scale", 1.10)) - 1.0)
    heading_add = effective_rate * lead_s * scale
    min_add = max(0.0, float(getattr(args, "forward_heading_counter_min_deg", 0.0)))
    if min_add > 0.0 and abs(heading_add) < min_add:
        heading_add = math.copysign(min_add, effective_rate)
    heading_add = clamp(heading_add, -limit, limit)
    return float(heading_deg + heading_add)


def predict_track_state(
    offset_norm: float,
    heading_deg: float,
    previous_offset_norm: float,
    previous_heading_deg: float,
    dt_s: float,
    frame_age_s: float,
    process_s: float,
    args: argparse.Namespace,
) -> tuple[float, float]:
    if bool(getattr(args, "disable_offset_heading_protection", False)):
        return offset_norm, heading_deg
    if not bool(getattr(args, "forward_prediction_enable", True)):
        return offset_norm, heading_deg
    dt_s = max(1e-3, float(dt_s))
    lead_s = float(
        np.clip(
            float(frame_age_s) + float(process_s) * float(getattr(args, "forward_prediction_process_gain", 0.10)),
            0.0,
            float(getattr(args, "forward_prediction_max_lead_s", 0.08)),
        )
    )
    if lead_s <= 1e-4:
        return offset_norm, heading_deg

    offset_rate = (float(offset_norm) - float(previous_offset_norm)) / dt_s
    heading_rate = (float(heading_deg) - float(previous_heading_deg)) / dt_s
    speed15_amount = speed15_amount_for_vx(float(getattr(args, "cruise_vx", 0.0)), args)
    speed15_gain = 1.0 + speed15_amount * (float(getattr(args, "forward_speed15_prediction_gain", 1.45)) - 1.0)
    offset_add = float(getattr(args, "forward_prediction_offset_gain", 0.18)) * offset_rate * lead_s
    heading_add = float(getattr(args, "forward_prediction_heading_gain", 0.16)) * heading_rate * lead_s
    offset_add *= speed15_gain
    heading_add *= speed15_gain
    offset_add = float(
        np.clip(
            offset_add,
            -float(getattr(args, "forward_prediction_offset_limit_norm", 0.008)),
            float(getattr(args, "forward_prediction_offset_limit_norm", 0.008)),
        )
    )
    heading_add = float(
        np.clip(
            heading_add,
            -float(getattr(args, "forward_prediction_heading_limit_deg", 0.8)),
            float(getattr(args, "forward_prediction_heading_limit_deg", 0.8)),
        )
    )
    return float(offset_norm + offset_add), float(heading_deg + heading_add)


def compute_track_command(
    offset_norm: float,
    heading_deg: float,
    cruise_vx: float,
    smoothed_wz: float,
    args: argparse.Namespace,
    previous_offset_norm: float = 0.0,
) -> tuple[BodyCommand, float]:
    offset_abs = abs(offset_norm)
    motion_vx = abs(float(cruise_vx))
    reverse_mode = float(cruise_vx) < -1e-6
    speed15_amount = 0.0
    speed20_amount = 0.0
    if motion_vx > 0.0:
        speed15_amount = speed15_amount_for_vx(motion_vx, args)
        speed20_amount = speed20_amount_for_vx(motion_vx, args)
    recenter_mode = offset_abs > float(args.max_offset_norm)
    heading_for_control = 0.0 if abs(heading_deg) < float(args.heading_deadband_deg) else heading_deg
    heading_abs = abs(heading_for_control)
    large_heading_amount = 0.0
    speed20_heading_amount = 0.0
    disable_offset_heading_protection = bool(getattr(args, "disable_offset_heading_protection", False))
    heading_align_amount = 0.0
    if not disable_offset_heading_protection:
        align_start_deg = float(getattr(args, "forward_align_heading_start_deg", 5.0))
        align_full_deg = float(getattr(args, "forward_align_heading_full_deg", 10.0))
        if reverse_mode:
            align_start_deg = float(getattr(args, "reverse_align_heading_start_deg", 3.0))
            align_full_deg = float(getattr(args, "reverse_align_heading_full_deg", 6.0))
        heading_align_amount = linear_ramp(
            heading_abs,
            align_start_deg,
            align_full_deg,
        )
        if speed15_amount > 0.0:
            large_heading_amount = linear_ramp(
                heading_abs,
                float(getattr(args, "forward_speed15_near_heading_start_deg", 6.0)),
                float(getattr(args, "forward_speed15_near_heading_full_deg", 13.0)),
            )
        if speed20_amount > 0.0:
            speed20_heading_amount = speed20_amount * linear_ramp(
                heading_abs,
                float(getattr(args, "forward_speed20_heading_start_deg", 3.0)),
                float(getattr(args, "forward_speed20_heading_full_deg", 14.0)),
            )
    far_offline = (
        (not disable_offset_heading_protection)
        and (
            offset_abs > float(getattr(args, "safety_stop_offset_norm", 0.26))
            or heading_abs > float(getattr(args, "safety_stop_heading_deg", 18.0))
        )
    )
    parallel_recenter_wz = 0.0
    exit_recenter_wz = 0.0
    immediate_recenter_wz = 0.0
    heading_recenter_wz = 0.0

    # With slow inference, corrections must be short. Once the line is close to
    # center, decay yaw quickly so the chassis straightens before the next frame.
    if offset_abs < 1e-4 and heading_abs < 1e-3:
        raw_wz = 0.0
    elif heading_align_amount > 0.0:
        offset_weight = 1.0 - 0.75 * heading_align_amount
        heading_weight = 1.0 + 0.65 * heading_align_amount
        raw_wz = args.steer_sign * (
            args.kp_offset * offset_weight * offset_norm + args.kp_heading * heading_weight * heading_for_control
        )
    elif recenter_mode:
        raw_wz = args.steer_sign * (
            (args.kp_offset * 0.9) * offset_norm + (args.kp_heading * 0.35) * heading_for_control
        )
    else:
        raw_wz = args.steer_sign * (
            args.kp_offset * offset_norm + args.kp_heading * heading_for_control
        )
    if not disable_offset_heading_protection:
        reference_vx = max(0.03, float(getattr(args, "forward_speed_turn_reference_vx", 0.08)))
        speed_vx = max(0.03, abs(float(cruise_vx)))
        exponent = max(0.0, float(getattr(args, "forward_speed_turn_exponent", 0.65)))
        speed_turn_scale = float(
            np.clip(
                (reference_vx / speed_vx) ** exponent,
                float(getattr(args, "forward_speed_turn_min_scale", 0.75)),
                float(getattr(args, "forward_speed_turn_max_scale", 1.15)),
            )
        )
        raw_wz *= speed_turn_scale
        immediate_start = float(getattr(args, "forward_immediate_offset_start_norm", 0.003))
        immediate_full = float(getattr(args, "forward_immediate_offset_full_norm", 0.028))
        immediate_min = abs(float(getattr(args, "forward_immediate_min_wz", 0.05)))
        immediate_max = abs(float(getattr(args, "forward_immediate_max_wz", 0.20)))
        if reverse_mode:
            immediate_start = float(getattr(args, "reverse_immediate_offset_start_norm", 0.002))
            immediate_full = float(getattr(args, "reverse_immediate_offset_full_norm", 0.020))
            immediate_min = abs(float(getattr(args, "reverse_immediate_min_wz", max(float(getattr(args, "min_effective_wz", 1.20)), 0.14))))
            immediate_max = abs(float(getattr(args, "reverse_immediate_max_wz", 0.34)))
        if motion_vx > 0.0 and offset_abs >= immediate_start:
            immediate_amount = linear_ramp(offset_abs, immediate_start, max(immediate_start + 1e-6, immediate_full))
            immediate_mag = immediate_min + immediate_amount * max(0.0, immediate_max - immediate_min)
            immediate_recenter_wz = math.copysign(immediate_mag, args.steer_sign * offset_norm)
        if reverse_mode and heading_abs >= float(getattr(args, "reverse_heading_recenter_start_deg", 6.0)):
            heading_start = float(getattr(args, "reverse_heading_recenter_start_deg", 6.0))
            heading_full = max(heading_start + 1e-6, float(getattr(args, "reverse_heading_recenter_full_deg", 12.0)))
            heading_amount = linear_ramp(heading_abs, heading_start, heading_full)
            heading_min = abs(float(getattr(args, "reverse_heading_recenter_min_wz", 0.35)))
            heading_max = abs(float(getattr(args, "reverse_heading_recenter_max_wz", 0.95)))
            heading_mag = heading_min + heading_amount * max(0.0, heading_max - heading_min)
            heading_recenter_wz = math.copysign(heading_mag, args.steer_sign * heading_for_control)
        if speed15_amount > 0.0:
            early_raw = args.steer_sign * (
                args.kp_offset * 0.52 * offset_norm + args.kp_heading * 0.45 * heading_deg
            )
            if abs(early_raw) > abs(raw_wz):
                raw_wz = (1.0 - speed15_amount) * raw_wz + speed15_amount * early_raw
            else:
                raw_wz = (1.0 - 0.5 * speed15_amount) * raw_wz + (0.5 * speed15_amount) * early_raw
            parallel_offset = float(getattr(args, "forward_speed15_parallel_offset_start_norm", 0.010))
            parallel_heading = float(getattr(args, "forward_speed15_parallel_heading_max_deg", 2.0))
            if offset_abs >= parallel_offset and heading_abs <= parallel_heading:
                span = max(1e-6, float(getattr(args, "forward_speed15_turn_start_norm", 0.026)) - parallel_offset)
                amount = linear_ramp(offset_abs, parallel_offset, parallel_offset + span)
                min_wz = abs(float(getattr(args, "forward_speed15_parallel_min_wz", 0.14)))
                max_wz = abs(float(getattr(args, "forward_speed15_parallel_max_wz", 0.30)))
                parallel_mag = min_wz + amount * max(0.0, max_wz - min_wz)
                parallel_recenter_wz = math.copysign(parallel_mag, args.steer_sign * offset_norm)
        exit_offset = float(getattr(args, "forward_exit_offset_start_norm", 0.022))
        exit_heading = float(getattr(args, "forward_exit_heading_max_deg", 4.0))
        if cruise_vx > 0.0 and offset_abs >= exit_offset and heading_abs <= exit_heading:
            amount = linear_ramp(offset_abs, exit_offset, max(exit_offset + 1e-6, float(getattr(args, "max_offset_norm", 0.055))))
            min_wz = abs(float(getattr(args, "forward_exit_min_wz", 0.16)))
            max_wz = abs(float(getattr(args, "forward_exit_max_wz", 0.38)))
            exit_mag = min_wz + amount * max(0.0, max_wz - min_wz)
            exit_recenter_wz = math.copysign(exit_mag, args.steer_sign * offset_norm)
        if speed20_heading_amount > 0.0:
            slope_raw = args.steer_sign * float(getattr(args, "forward_speed20_heading_wz_per_deg", 0.050)) * heading_deg
            base_offset_weight = float(getattr(args, "forward_speed20_heading_offset_weight", 0.22))
            max_offset_weight = float(getattr(args, "forward_speed20_offset_max_weight", 0.55))
            offset_weight = base_offset_weight + (max_offset_weight - base_offset_weight) * linear_ramp(
                offset_abs,
                float(getattr(args, "forward_speed20_offset_start_norm", 0.020)),
                float(getattr(args, "forward_speed20_offset_full_norm", 0.090)),
            )
            slope_raw += (
                args.steer_sign
                * offset_weight
                * float(args.kp_offset)
                * offset_norm
            )
            min_wz = abs(float(getattr(args, "forward_speed20_heading_min_wz", 0.00)))
            max_wz = abs(float(getattr(args, "forward_speed20_heading_max_wz", 0.72)))
            if 0.0 < abs(slope_raw) < min_wz:
                slope_raw = math.copysign(min_wz, slope_raw)
            slope_raw = clamp(slope_raw, -max_wz, max_wz)
            raw_wz = (1.0 - speed20_heading_amount) * raw_wz + speed20_heading_amount * slope_raw

    searching_forward = (not disable_offset_heading_protection) and (offset_abs > 0.22 or heading_abs > 14.0)
    search_raw_limit = abs(
        float(
            getattr(
                args,
                "reverse_search_raw_limit" if reverse_mode else "forward_search_raw_limit",
                1.45 if reverse_mode else 1.25,
            )
        )
    )
    search_turn_limit = abs(
        float(
            getattr(
                args,
                "reverse_search_turn_limit" if reverse_mode else "forward_search_turn_limit",
                1.60 if reverse_mode else 1.35,
            )
        )
    )
    search_min_wz = abs(
        float(
            getattr(
                args,
                "reverse_search_min_wz" if reverse_mode else "forward_search_min_wz",
                0.36 if reverse_mode else 0.30,
            )
        )
    )
    if searching_forward:
        raw_wz = clamp(raw_wz, -search_raw_limit, search_raw_limit)
    if far_offline:
        recovery_raw = args.steer_sign * (
            args.kp_offset * 1.10 * offset_norm + args.kp_heading * 0.45 * heading_for_control
        )
        recovery_sign = recovery_raw if abs(recovery_raw) > 1e-6 else (
            raw_wz if abs(raw_wz) > 1e-6 else args.steer_sign * offset_norm
        )
        recovery_mag = max(abs(raw_wz), search_min_wz, abs(recovery_raw))
        raw_wz = clamp(math.copysign(recovery_mag, recovery_sign), -search_raw_limit, search_raw_limit)

    # In plant rows with delayed vision, avoid sustained arcs. Use small pulses,
    # then return toward zero quickly.
    turn_limit = min(float(args.max_wz), 0.55 + 2.2 * min(offset_abs, 0.22))
    if reverse_mode:
        turn_limit = min(float(args.max_wz), max(turn_limit, 0.80 + 2.6 * min(offset_abs, 0.18)))
    if not disable_offset_heading_protection:
        turn_limit *= speed_turn_scale
    if not disable_offset_heading_protection:
        large_offset_norm = float(getattr(args, "forward_large_offset_norm", 0.10))
        if offset_abs > large_offset_norm:
            extra = (offset_abs - large_offset_norm) / max(1e-6, 0.22 - large_offset_norm)
            turn_limit = min(
                float(args.max_wz),
                turn_limit + float(getattr(args, "forward_large_turn_boost", 0.65)) * float(np.clip(extra, 0.0, 1.0)),
            )
    heading_turn_gain = float(getattr(args, "heading_turn_gain", 0.0))
    if heading_turn_gain > 0.0 and heading_abs > 4.0:
        turn_limit = max(turn_limit, min(float(args.max_wz), 0.35 + heading_turn_gain * heading_abs))
    if recenter_mode:
        turn_limit = max(turn_limit, min(float(args.max_wz), 1.2))
    if heading_align_amount > 0.0:
        align_limit = min(
            float(getattr(args, "forward_align_max_wz", 0.85)),
            0.30 + 0.055 * heading_abs,
        )
        turn_limit = max(turn_limit, align_limit)
    if searching_forward:
        turn_limit = max(turn_limit, min(float(args.max_wz), search_turn_limit))
    if speed20_heading_amount > 0.0:
        min_wz = abs(float(getattr(args, "forward_speed20_heading_min_wz", 0.28)))
        max_wz = abs(float(getattr(args, "forward_speed20_heading_max_wz", 0.95)))
        slope_limit = min_wz + speed20_heading_amount * max(0.0, max_wz - min_wz)
        turn_limit = max(turn_limit, min(float(args.max_wz), slope_limit))
    if speed15_amount > 0.0:
        normal_speed15_limit = float(getattr(args, "forward_speed15_max_wz", 0.66))
        large_speed15_limit = float(getattr(args, "forward_speed15_large_heading_max_wz", 1.05))
        speed15_limit = (1.0 - large_heading_amount) * normal_speed15_limit + large_heading_amount * large_speed15_limit
        speed15_limit = min(float(args.max_wz), speed15_limit)
        turn_limit = (1.0 - speed15_amount) * turn_limit + speed15_amount * min(turn_limit, speed15_limit)
    target_wz = clamp(raw_wz, -turn_limit, turn_limit)
    if immediate_recenter_wz != 0.0 and abs(target_wz) < abs(immediate_recenter_wz):
        target_wz = clamp(immediate_recenter_wz, -turn_limit, turn_limit)
    if heading_recenter_wz != 0.0 and abs(target_wz) < abs(heading_recenter_wz):
        target_wz = clamp(heading_recenter_wz, -turn_limit, turn_limit)
    if (
        speed20_amount > 0.0
        and cruise_vx > 0.0
        and previous_offset_norm * offset_norm > 0.0
        and abs(offset_norm) < abs(previous_offset_norm)
        and offset_abs < float(getattr(args, "forward_speed20_precenter_norm", 0.070))
        and heading_abs < 7.0
    ):
        damping = float(np.clip(getattr(args, "forward_speed20_precenter_damping", 0.30), 0.0, 1.0))
        target_wz *= (1.0 - speed20_amount) + speed20_amount * damping
    elif (
        bool(getattr(args, "forward_large_turn_counter_enable", True))
        and speed20_amount <= 0.0
        and cruise_vx > 0.0
        and previous_offset_norm * offset_norm > 0.0
        and abs(offset_norm) < abs(previous_offset_norm)
        and heading_abs >= float(getattr(args, "forward_large_turn_counter_heading_start_deg", 10.0))
    ):
        scale = max(0.0, float(getattr(args, "forward_large_turn_counter_heading_scale", 0.5)))
        counter_mag = abs(float(args.kp_heading) * heading_for_control) * scale
        counter_mag = max(counter_mag, abs(float(getattr(args, "forward_large_turn_counter_min_wz", 0.22))))
        counter_mag = min(counter_mag, abs(float(getattr(args, "forward_large_turn_counter_max_wz", 0.75))))
        counter_wz = -math.copysign(counter_mag, target_wz if abs(target_wz) > 1e-6 else args.steer_sign * heading_for_control)
        target_wz = clamp(counter_wz, -turn_limit, turn_limit)
    if parallel_recenter_wz != 0.0 and abs(target_wz) < abs(parallel_recenter_wz):
        target_wz = clamp(parallel_recenter_wz, -turn_limit, turn_limit)
    if exit_recenter_wz != 0.0 and abs(target_wz) < abs(exit_recenter_wz):
        target_wz = clamp(exit_recenter_wz, -turn_limit, turn_limit)
    max_step = 0.45
    alpha = min(float(args.low_pass), 0.35)
    if reverse_mode:
        max_step = max(max_step, float(getattr(args, "reverse_max_step", 0.70)))
        alpha = max(alpha, float(getattr(args, "reverse_low_pass", 0.55)))
    if not disable_offset_heading_protection:
        if offset_abs > float(getattr(args, "forward_large_offset_norm", 0.10)) or heading_abs > 8.0:
            max_step = 0.55
            alpha = max(alpha, 0.36)
            if reverse_mode:
                max_step = max(max_step, float(getattr(args, "reverse_large_error_max_step", 0.85)))
                alpha = max(alpha, float(getattr(args, "reverse_large_error_low_pass", 0.66)))
        if reverse_mode and heading_abs > float(getattr(args, "reverse_heading_recenter_start_deg", 6.0)):
            max_step = max(max_step, 1.10)
            alpha = max(alpha, 0.78)
        if speed15_amount > 0.0:
            speed15_step = float(getattr(args, "forward_speed15_max_step", 0.34))
            large_speed15_step = float(getattr(args, "forward_speed15_large_heading_max_step", 0.58))
            speed15_step = (1.0 - large_heading_amount) * speed15_step + large_heading_amount * large_speed15_step
            speed15_alpha = float(getattr(args, "forward_speed15_low_pass", 0.48))
            large_speed15_alpha = float(getattr(args, "forward_speed15_large_heading_low_pass", 0.66))
            speed15_alpha = (1.0 - large_heading_amount) * speed15_alpha + large_heading_amount * large_speed15_alpha
            max_step = (1.0 - speed15_amount) * max_step + speed15_amount * min(max_step, speed15_step)
            alpha = (1.0 - speed15_amount) * alpha + speed15_amount * max(alpha, speed15_alpha)
        if speed20_amount > 0.0:
            speed20_step = float(getattr(args, "forward_speed20_max_step", 0.40))
            speed20_alpha = float(getattr(args, "forward_speed20_low_pass", 0.60))
            max_step = (1.0 - speed20_amount) * max_step + speed20_amount * max(max_step, speed20_step)
            alpha = (1.0 - speed20_amount) * alpha + speed20_amount * max(alpha, speed20_alpha)
    limited_wz = slew_limit(target_wz, smoothed_wz, max_step=max_step)
    if target_wz == 0.0:
        alpha = max(alpha, 0.72)
    smoothed_wz = smooth_value(smoothed_wz, limited_wz, alpha)
    if (not disable_offset_heading_protection) and offset_abs < 1e-4 and heading_abs < 1e-3:
        smoothed_wz = smooth_value(smoothed_wz, 0.0, 0.78)
    if target_wz == 0.0 and abs(smoothed_wz) < 0.18:
        smoothed_wz = 0.0
    min_effective_wz = max(0.0, float(getattr(args, "min_effective_wz", 1.20)))
    if target_wz != 0.0 and 0.0 < abs(smoothed_wz) < min_effective_wz:
        smoothed_wz = math.copysign(min_effective_wz, smoothed_wz)

    speed_scale = 1.0
    slow_amount = 0.0
    if not disable_offset_heading_protection:
        slow_amount = max(
            linear_ramp(
                offset_abs,
                float(getattr(args, "forward_error_slow_offset_start_norm", 0.045)),
                float(getattr(args, "forward_error_slow_offset_full_norm", 0.12)),
            ),
            linear_ramp(
                heading_abs,
                float(getattr(args, "forward_error_slow_heading_start_deg", 3.0)),
                float(getattr(args, "forward_error_slow_heading_full_deg", 9.0)),
            ),
        )
    if (not disable_offset_heading_protection) and (offset_abs > 0.055 or heading_abs > 4.0):
        speed_scale = 0.68
    if (not disable_offset_heading_protection) and (offset_abs > 0.11 or heading_abs > 8.0):
        speed_scale = 0.45
    if reverse_mode and (offset_abs > 0.045 or heading_abs > 3.0):
        speed_scale = min(speed_scale, float(getattr(args, "reverse_turning_speed_scale", 0.55)))
    if reverse_mode and (offset_abs > 0.09 or heading_abs > 6.0):
        speed_scale = min(speed_scale, float(getattr(args, "reverse_large_error_speed_scale", 0.38)))
    if (not disable_offset_heading_protection) and heading_align_amount > 0.0:
        align_speed = float(getattr(args, "forward_align_speed_scale", 0.28))
        speed_scale = min(speed_scale, (1.0 - heading_align_amount) * 0.68 + heading_align_amount * align_speed)
    if (not disable_offset_heading_protection) and (offset_abs > 0.18 or heading_abs > 14.0):
        speed_scale = 0.45
    if (not disable_offset_heading_protection) and recenter_mode:
        speed_scale = min(speed_scale, 0.65)
    if searching_forward:
        speed_scale = min(speed_scale, 0.68)
    if far_offline:
        speed_scale = min(speed_scale, 0.42)
    if speed15_amount > 0.0 and (offset_abs > 0.055 or heading_abs > 3.5):
        speed15_slow_scale = float(getattr(args, "forward_speed15_slow_scale", 0.78))
        speed_scale = min(speed_scale, (1.0 - speed15_amount) + speed15_amount * speed15_slow_scale)
    if abs(smoothed_wz) > 1.0:
        speed_scale = min(speed_scale, 0.65)
    if abs(smoothed_wz) > 2.0:
        speed_scale = min(speed_scale, 0.45)

    vx_target = abs(cruise_vx) * speed_scale
    if slow_amount > 0.0:
        slow_vx = min(abs(cruise_vx), float(getattr(args, "forward_error_slow_vx", 0.05)))
        vx_target = (1.0 - slow_amount) * vx_target + slow_amount * slow_vx
    min_floor_vx = 0.05
    if (not disable_offset_heading_protection) and heading_align_amount > 0.0:
        min_floor_vx = 0.03
    min_track_vx = 0.0 if speed_scale <= 0.0 else min(abs(cruise_vx), max(min_floor_vx, abs(cruise_vx) * 0.30))
    if searching_forward:
        min_track_vx = max(min_track_vx, min(abs(cruise_vx), 0.06))
    if far_offline:
        min_track_vx = max(min_track_vx, min(abs(cruise_vx), 0.08))
    if slow_amount > 0.0:
        slow_vx = min(abs(cruise_vx), float(getattr(args, "forward_error_slow_vx", 0.05)))
        min_track_vx = (1.0 - slow_amount) * min_track_vx + slow_amount * slow_vx
    vx_mag = max(vx_target, min_track_vx)
    vx = math.copysign(clamp(vx_mag, 0.0, args.max_vx), cruise_vx if abs(cruise_vx) > 1e-6 else 1.0)

    # If we're already moving quite slowly, shrink yaw even more so we still arc
    # gently instead of appearing to pivot in place.
    if abs(vx) < 0.12:
        smoothed_wz = clamp(smoothed_wz, -2.0, 2.0)

    body_cmd = BodyCommand(
        gear=args.gear,
        vx=vx,
        wz=clamp(smoothed_wz, -turn_limit, turn_limit),
        vy=0.0,
    )
    return body_cmd, smoothed_wz


def compute_search_command(
    cruise_vx: float,
    smoothed_wz: float,
    args: argparse.Namespace,
) -> BodyCommand:
    # When the centerline briefly disappears, keep moving forward gently in the
    # previous direction so we can reacquire the next stable line instead of
    # stopping in place.
    search_vx_mag = min(abs(cruise_vx), max(0.10, abs(cruise_vx) * 0.75))
    vx = math.copysign(
        clamp(search_vx_mag, 0.0, args.max_vx),
        cruise_vx if abs(cruise_vx) > 1e-6 else 1.0,
    )
    wz = clamp(smoothed_wz, -1.2, 1.2)
    if abs(wz) < 1.20:
        wz = 0.0
    return BodyCommand(
        gear=args.gear,
        vx=vx,
        wz=wz,
        vy=0.0,
    )


def enforce_min_effective_wz_value(wz: float, min_effective_wz: float) -> float:
    min_effective_wz = max(0.0, float(min_effective_wz))
    wz = float(wz)
    if abs(wz) < 1e-9:
        return 0.0
    if 0.0 < abs(wz) < min_effective_wz:
        return math.copysign(min_effective_wz, wz)
    return wz


def target_center_x(width: int, args: argparse.Namespace) -> float:
    offset_px = float(getattr(args, "target_center_offset_px", 0.0))
    return float(np.clip(width * 0.5 + offset_px, 0.0, max(0.0, width - 1.0)))


def vehicle_reference_x(width: int, height: int, y: float, args: argparse.Namespace) -> float:
    base_x = target_center_x(width, args)
    angle_deg = float(getattr(args, "vehicle_direction_angle_deg", 0.0))
    dy_from_bottom = float(height - 1) - float(y)
    x = base_x + math.tan(math.radians(angle_deg)) * dy_from_bottom
    return float(np.clip(x, 0.0, max(0.0, width - 1.0)))


def line_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = map(float, p1)
    x2, y2 = map(float, p2)
    x3, y3 = map(float, p3)
    x4, y4 = map(float, p4)
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    px = (det1 * (x3 - x4) - (x1 - x2) * det2) / denom
    py = (det1 * (y3 - y4) - (y1 - y2) * det2) / denom
    return float(px), float(py)


def draw_vehicle_direction_line(
    frame: np.ndarray,
    target_center_offset_px: float = 0.0,
    vehicle_direction_angle_deg: float = 0.0,
) -> np.ndarray:
    h, w = frame.shape[:2]
    args = argparse.Namespace(
        target_center_offset_px=target_center_offset_px,
        vehicle_direction_angle_deg=vehicle_direction_angle_deg,
    )
    y_bottom = h - 1
    y_top = max(0, int(h * 0.18))
    start = (int(round(vehicle_reference_x(w, h, y_bottom, args))), y_bottom)
    end = (int(round(vehicle_reference_x(w, h, y_top, args))), y_top)
    cv2.line(frame, start, end, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, start, 4, (255, 255, 0), -1, cv2.LINE_AA)
    return frame


def draw_extended_centerline(frame: np.ndarray, centerline: CenterlineResult) -> np.ndarray:
    if not centerline.found or centerline.top is None or centerline.bottom is None:
        return frame

    h, w = frame.shape[:2]
    x1, y1 = centerline.top
    x2, y2 = centerline.bottom

    if x1 == x2:
        cv2.line(frame, (x1, 0), (x2, h - 1), (0, 0, 255), 3, cv2.LINE_AA)
        return frame

    dx = float(x2 - x1)
    dy = float(y2 - y1)
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return frame

    intersections: list[tuple[int, int]] = []

    def add_point(x: float, y: float) -> None:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            point = (xi, yi)
            if point not in intersections:
                intersections.append(point)

    for y in (0.0, float(h - 1)):
        if abs(dy) > 1e-6:
            t = (y - y1) / dy
            add_point(x1 + t * dx, y)
    for x in (0.0, float(w - 1)):
        if abs(dx) > 1e-6:
            t = (x - x1) / dx
            add_point(x, y1 + t * dy)

    if len(intersections) >= 2:
        cv2.line(frame, intersections[0], intersections[1], (0, 0, 255), 3, cv2.LINE_AA)
    return frame


def make_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    centerline: CenterlineResult,
    offset_px: float,
    offset_norm: float,
    heading_deg: float,
    body_cmd: BodyCommand,
    found: bool,
    infer_fps: float,
    target_center_offset_px: float = 0.0,
    vehicle_direction_angle_deg: float = 0.0,
    process_ms: float = 0.0,
    frame_age_ms: float = 0.0,
    timing_detail: str = "",
    command_stale: bool = False,
    sent_wz: float = 0.0,
    control_point: tuple[float, float] | None = None,
    obstacle_blocked: bool = False,
    obstacle_zone: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    overlay = frame.copy()
    overlay = draw_extended_centerline(overlay, centerline)
    overlay = draw_vehicle_direction_line(overlay, target_center_offset_px, vehicle_direction_angle_deg)
    if control_point is not None:
        px = int(round(np.clip(control_point[0], 0, frame.shape[1] - 1)))
        py = int(round(np.clip(control_point[1], 0, frame.shape[0] - 1)))
        cv2.circle(overlay, (px, py), 6, (0, 165, 255), -1, cv2.LINE_AA)
    if obstacle_zone is not None:
        x1, y1, x2, y2 = obstacle_zone
        zone_color = (0, 0, 255) if obstacle_blocked else (64, 64, 64)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), zone_color, 2, cv2.LINE_AA)

    h, w = overlay.shape[:2]
    cv2.line(overlay, (0, h - 1), (w - 1, h - 1), (64, 64, 64), 1, cv2.LINE_AA)

    status = "BLOCKED" if obstacle_blocked else ("STALE" if command_stale else ("TRACK" if found else "LOST"))
    text_color = (0, 0, 0)
    cv2.putText(
        overlay,
        status,
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        text_color,
        3,
        cv2.LINE_AA,
    )
    display_wz = 0.0 if command_stale else float(sent_wz)
    details = (
        f"FPS {infer_fps:.1f}  off {offset_px:+.0f}px/{offset_norm:+.3f}  "
        f"head {heading_deg:+.1f}  vx {body_cmd.vx:+.2f} wz {display_wz:+.1f}"
    )
    cv2.putText(
        overlay,
        details,
        (18, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        text_color,
        2,
        cv2.LINE_AA,
    )
    steer_base_origin = (42, 154)
    steer_length = 56
    steer_tip = 0.32
    steer_color = (0, 0, 255)
    steer_text = f"STEER {display_wz:+.2f}"
    steer_origin = steer_base_origin
    blue_line_x = int(round(np.clip((w * 0.5) + target_center_offset_px, 0, w - 1)))
    if display_wz > 1e-3:
        cv2.arrowedLine(
            overlay,
            steer_origin,
            (steer_origin[0] + steer_length, steer_origin[1]),
            steer_color,
            3,
            cv2.LINE_AA,
            0,
            steer_tip,
        )
    elif display_wz < -1e-3:
        steer_origin = (
            int(np.clip(blue_line_x + 28, steer_length + 18, w - 18)),
            steer_base_origin[1],
        )
        cv2.arrowedLine(
            overlay,
            steer_origin,
            (steer_origin[0] - steer_length, steer_origin[1]),
            steer_color,
            3,
            cv2.LINE_AA,
            0,
            steer_tip,
        )
    else:
        cv2.arrowedLine(
            overlay,
            steer_origin,
            (steer_origin[0], steer_origin[1] - steer_length),
            steer_color,
            3,
            cv2.LINE_AA,
            0,
            steer_tip,
        )
    cv2.putText(
        overlay,
        steer_text,
        (
            int(np.clip(steer_origin[0] + 22, 8, max(8, w - 180))),
            steer_origin[1] - steer_length // 2 + 6,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        steer_color,
        2,
        cv2.LINE_AA,
    )
    latency = f"infer {process_ms:.0f}ms  age {frame_age_ms:.0f}ms"
    if timing_detail:
        latency = f"{latency}  {timing_detail}"
    cv2.putText(
        overlay,
        latency,
        (18, 186),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        text_color,
        2,
        cv2.LINE_AA,
    )
    return overlay


def create_writer(path_text: str, frame_size: tuple[int, int], fps: float) -> cv2.VideoWriter | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frame_size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open writer: {path}")
    return writer


def prepare_publish_preview(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    target_width = max(1, int(width))
    target_height = max(1, int(height))
    h, w = frame.shape[:2]
    scale = min(target_width / float(w), target_height / float(h))
    scale = max(scale, 1e-6)
    resized_w = max(1, int(w * scale))
    resized_h = max(1, int(h * scale))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (resized_w, resized_h), interpolation=interpolation)


def run_with_args(args: argparse.Namespace) -> int:
    if not 10 <= args.period_ms <= 50:
        raise SystemExit("error: period-ms must stay within 10-50 ms")
    if args.require_npu and Path(args.model).suffix.lower() != ".rknn":
        raise SystemExit("error: --require-npu 已开启，--model 必须是 .rknn 模型，.onnx 会走 CPU")
    # Make ROS/system packages and py310 RKNN packages visible before importing
    # line_core, otherwise yolo_seg_onnx may cache RKNNLite=None at import time.
    ensure_ros_python_available()
    load_runtime_dependencies()

    cv2.setNumThreads(max(1, int(args.cv_threads)))
    cv2.setUseOptimized(True)

    pipeline = MaskPipeline(
        model_path=args.model,
        num_classes=args.classes,
        target_class=args.target_class,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        mask_thres=args.mask_thres,
        npu_cores=args.npu_cores,
        center_width_ratio=args.center_width_ratio,
        debug=args.debug,
    )
    backend = getattr(pipeline.model, "backend", "unknown")
    if args.require_npu and backend != "rknn":
        raise SystemExit(f"error: require NPU but backend={backend}")
    print(f"[runner] inference_backend={backend} model={args.model}", flush=True)

    capture = open_capture(args)
    writer: cv2.VideoWriter | None = None
    frame_reader: LatestFrameReader | None = None
    if is_camera_source(str(args.source)) and not bool(getattr(args, "no_latest_frame_reader", False)):
        frame_reader = LatestFrameReader(capture)
        frame_reader.start()
    body_cmd = BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)
    steering_cmd = SteeringCommand(gear=args.gear, speed=0.0, angle=0.0)
    io_cmd = IOCommand(light_mode="free" if args.low_beam else "auto", low_beam=bool(args.low_beam))
    sender: CommandSender | None = None
    if not args.no_control and not args.ros_control:
        sender = CommandSender(
            interface=args.interface,
            channel=args.channel,
            bitrate=args.bitrate,
            period_s=args.period_ms / 1000.0,
            initial_state=ControlState(body=body_cmd, steering=steering_cmd, io=io_cmd),
            startup_unlock_cycles=args.startup_unlock_cycles,
            command_timeout_s=args.command_timeout_s,
        )
    ros_bridge: RosPublisherBridge | None = None
    if getattr(args, "ros_publish", False):
        ros_bridge = RosPublisherBridge(args.ros_image_topic, args.ros_status_topic)
    ros_control: RosControlBridge | None = None
    if getattr(args, "ros_control", False):
        ros_control = RosControlBridge(args.ros_cmd_vel_topic, args.ros_drive_mode_topic)

    last_loop_done = 0.0
    next_deadline = 0.0
    min_interval = 0.0 if args.max_fps <= 0 else 1.0 / float(args.max_fps)
    smoothed_wz = 0.0
    filtered_offset_norm = 0.0
    filtered_heading_deg = 0.0
    filtered_offset_rate_norm_s = 0.0
    filtered_heading_rate_deg_s = 0.0
    previous_heading_deg = 0.0
    stable_centerline: CenterlineResult | None = None
    lost_frames = 0
    previous_offset_norm = 0.0
    previous_reverse_error_norm = 0.0
    reverse_drift_streak = 0
    previous_control_ts = 0.0
    obstacle_blocked = False
    obstacle_zone: tuple[int, int, int, int] | None = None

    try:
        if sender is not None:
            sender.start()
            sender.request_unlock()
        if args.show:
            cv2.namedWindow("plant_row_runner", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("plant_row_runner", max(640, args.camera_width), max(360, args.camera_height))

        while True:
            if min_interval > 0.0:
                now = time.perf_counter()
                if next_deadline == 0.0:
                    next_deadline = now
                wait_s = next_deadline - now
                if wait_s > 0.0:
                    time.sleep(wait_s)
                next_deadline += min_interval

            if frame_reader is not None:
                ok, frame, frame_ts = frame_reader.read(timeout_s=1.0)
            else:
                ok, frame = capture.read()
                frame_ts = time.perf_counter()
            if not ok or frame is None:
                raise RuntimeError("camera stream ended or read failed")
            frame = flip_frame(frame, args.flip)

            start_tick = time.perf_counter()
            result = pipeline.process(frame)
            mask = build_mask(result)
            centerline = find_centerline_bottom_roi(mask, bottom_ratio=args.bottom_ratio)
            centerline = stabilize_centerline(stable_centerline, centerline, mask.shape[:2], args)
            if centerline.found:
                stable_centerline = centerline
            process_done = time.perf_counter()
            process_s = process_done - start_tick
            frame_age_s = process_done - frame_ts
            process_too_slow = args.max_process_s > 0.0 and process_s > args.max_process_s
            timings_ms = getattr(result, "timings_ms", {}) or {}
            timing_detail = (
                f"pre {float(timings_ms.get('preprocess', 0.0)):.0f} "
                f"ses {float(timings_ms.get('session', 0.0)):.0f} "
                f"post {float(timings_ms.get('postprocess', 0.0)):.0f}"
            )

            if last_loop_done > 0.0:
                infer_fps = 1.0 / max(1e-6, process_done - last_loop_done)
            else:
                infer_fps = 1.0 / max(1e-6, process_done - start_tick)
            if args.max_fps > 0:
                infer_fps = min(infer_fps, float(args.max_fps))

            height, width = mask.shape[:2]
            offset_px = 0.0
            offset_norm = 0.0
            heading_deg = 0.0
            obstacle_blocked = False
            obstacle_zone = None
            mode_snapshot = ros_control.mode_snapshot() if ros_control is not None else {}
            mode_enable = bool(mode_snapshot.get("enable", True))
            mode_reverse = bool(mode_snapshot.get("reverse", args.reverse if ros_control is None else False))
            mode_cruise_vx = mode_snapshot.get("cruise_vx")
            mode_gear = mode_snapshot.get("gear")
            mode_low_beam = mode_snapshot.get("low_beam")
            mode_target_center_offset_px = mode_snapshot.get("target_center_offset_px")
            mode_vehicle_direction_angle = mode_snapshot.get("vehicle_direction_angle_deg")

            if mode_cruise_vx is None:
                effective_cruise_mag = abs(args.cruise_vx)
            else:
                try:
                    effective_cruise_mag = abs(float(mode_cruise_vx))
                except Exception:
                    effective_cruise_mag = abs(args.cruise_vx)
            effective_cruise_vx = -effective_cruise_mag if mode_reverse else effective_cruise_mag
            effective_gear = str(mode_gear) if mode_gear else args.gear
            effective_low_beam = bool(mode_low_beam) if mode_low_beam is not None else bool(args.low_beam)
            steering_cmd = SteeringCommand(gear=effective_gear, speed=0.0, angle=0.0)
            io_cmd = IOCommand(light_mode="free" if effective_low_beam else "auto", low_beam=effective_low_beam)
            control_args = control_args_for_direction(args, mode_reverse)
            reference_args = copy.copy(args)
            if mode_target_center_offset_px is not None:
                try:
                    reference_args.target_center_offset_px = float(mode_target_center_offset_px)
                except Exception:
                    reference_args.target_center_offset_px = float(getattr(args, "target_center_offset_px", 0.0))
            if mode_vehicle_direction_angle is not None:
                try:
                    reference_args.vehicle_direction_angle_deg = float(mode_vehicle_direction_angle)
                except Exception:
                    reference_args.vehicle_direction_angle_deg = float(getattr(args, "vehicle_direction_angle_deg", 0.0))

            control_point = centerline_control_point(centerline, control_args, image_height=height)
            control_point = adjust_control_point_for_speed15(
                centerline,
                control_point,
                height,
                effective_cruise_vx,
                mode_reverse,
                control_args,
            )
            rough_heading_deg = compute_heading_deg(centerline)
            obstacle_blocked, obstacle_zone, _ = detect_center_obstacle_stop(mask, centerline, control_args)
            if mode_reverse:
                obstacle_blocked = False
                obstacle_zone = None
            if mode_enable and (not process_too_slow) and control_point is not None:
                lost_frames = 0
                target_x = target_center_x(width, reference_args)
                offset_px = float(control_point[0] - target_x)
                offset_norm = offset_px / max(1.0, width * 0.5)
                heading_deg = rough_heading_deg
                filtered_offset_norm = smooth_value(filtered_offset_norm, offset_norm, args.offset_filter_alpha)
                filtered_heading_deg = smooth_value(filtered_heading_deg, heading_deg, args.heading_filter_alpha)
                predict_dt_s = process_done - previous_control_ts if previous_control_ts > 0.0 else max(process_s, 1e-3)
                offset_rate_norm_s = (filtered_offset_norm - previous_offset_norm) / max(1e-3, predict_dt_s)
                heading_rate_deg_s = (filtered_heading_deg - previous_heading_deg) / max(1e-3, predict_dt_s)
                filtered_offset_rate_norm_s = smooth_value(
                    filtered_offset_rate_norm_s,
                    offset_rate_norm_s,
                    getattr(args, "forward_drift_rate_alpha", 0.35),
                )
                filtered_heading_rate_deg_s = smooth_value(
                    filtered_heading_rate_deg_s,
                    heading_rate_deg_s,
                    getattr(args, "forward_heading_drift_rate_alpha", 0.35),
                )
                crossing_reset = (
                    previous_offset_norm * filtered_offset_norm < 0.0
                    and abs(filtered_offset_norm) < float(getattr(control_args, "crossing_reset_norm", 0.10))
                )
                precenter_reset = (
                    (not mode_reverse)
                    and abs(filtered_offset_norm) < float(getattr(args, "forward_precenter_norm", 0.075))
                    and abs(filtered_offset_norm) < abs(previous_offset_norm)
                    and previous_offset_norm * filtered_offset_norm > 0.0
                )
                if crossing_reset:
                    smoothed_wz = 0.0
                    filtered_heading_deg *= 0.35
                elif precenter_reset:
                    smoothed_wz = 0.0
                    filtered_heading_deg *= 0.25
                control_args.cruise_vx = effective_cruise_vx
                control_offset_norm, control_heading_deg = predict_track_state(
                    filtered_offset_norm,
                    filtered_heading_deg,
                    previous_offset_norm,
                    previous_heading_deg,
                    predict_dt_s,
                    frame_age_s,
                    process_s,
                    control_args,
                )
                control_offset_norm = apply_centerline_drift_bias(
                    control_offset_norm,
                    filtered_offset_rate_norm_s,
                    effective_cruise_vx,
                    mode_reverse,
                    control_args,
                )
                control_heading_deg = apply_heading_drift_bias(
                    control_heading_deg,
                    filtered_heading_rate_deg_s,
                    effective_cruise_vx,
                    mode_reverse,
                    control_args,
                )
                body_cmd, smoothed_wz = compute_track_command(
                    offset_norm=control_offset_norm,
                    heading_deg=control_heading_deg,
                    cruise_vx=effective_cruise_vx,
                    smoothed_wz=smoothed_wz,
                    args=control_args,
                    previous_offset_norm=previous_offset_norm,
                )
                if mode_reverse:
                    body_cmd, smoothed_wz, previous_reverse_error_norm, reverse_drift_streak = compute_simple_reverse_track_command(
                        centerline,
                        width,
                        height,
                        effective_cruise_vx,
                        smoothed_wz,
                        previous_reverse_error_norm,
                        reverse_drift_streak,
                        reference_args,
                        control_args,
                    )
                else:
                    previous_reverse_error_norm = 0.0
                    reverse_drift_streak = 0
                if obstacle_blocked:
                    smoothed_wz = smooth_value(smoothed_wz, 0.0, 0.70)
                    body_cmd = BodyCommand(gear=effective_gear, vx=0.0, wz=0.0, vy=0.0)
                previous_offset_norm = filtered_offset_norm
                previous_heading_deg = filtered_heading_deg
                previous_control_ts = process_done
            else:
                previous_reverse_error_norm = 0.0
                reverse_drift_streak = 0
                if mode_enable:
                    lost_frames += 1
                smoothed_wz = smooth_value(smoothed_wz, 0.0, args.low_pass)
                filtered_offset_norm = smooth_value(filtered_offset_norm, 0.0, min(args.offset_filter_alpha, 0.20))
                filtered_heading_deg = smooth_value(filtered_heading_deg, 0.0, min(args.heading_filter_alpha, 0.18))
                filtered_offset_rate_norm_s = smooth_value(filtered_offset_rate_norm_s, 0.0, 0.30)
                filtered_heading_rate_deg_s = smooth_value(filtered_heading_rate_deg_s, 0.0, 0.30)
                if (not mode_enable) or lost_frames >= args.lost_stop_frames:
                    body_cmd = BodyCommand(gear=effective_gear, vx=0.0, wz=0.0, vy=0.0)
                else:
                    body_cmd = compute_search_command(
                        cruise_vx=effective_cruise_vx,
                        smoothed_wz=smoothed_wz,
                        args=control_args,
                    )
            if obstacle_blocked:
                smoothed_wz = smooth_value(smoothed_wz, 0.0, 0.70)
                body_cmd = BodyCommand(gear=effective_gear, vx=0.0, wz=0.0, vy=0.0)
            body_cmd.gear = effective_gear
            if body_cmd.vx >= 0.0:
                body_cmd.wz *= float(args.forward_wz_sign)
            else:
                body_cmd.wz *= float(args.reverse_wz_sign)
            effective_min_wz = max(
                float(getattr(control_args, "min_effective_wz", getattr(args, "min_effective_wz", 1.20))),
                float(getattr(args, "min_effective_wz", 1.20)),
            )
            body_cmd.wz = enforce_min_effective_wz_value(body_cmd.wz, effective_min_wz)

            if ros_control is not None:
                ros_control.publish(body_cmd)
                feedback = {
                    "_runtime": {
                        "sent_body_vx": body_cmd.vx,
                        "sent_body_vy": body_cmd.vy,
                        "sent_body_wz": body_cmd.wz,
                        "waiting_unlock": False,
                        "command_stale": process_too_slow,
                    }
                }
            elif sender is not None:
                sender.update(body_cmd, steering_cmd, io_cmd)
                feedback = sender.feedback_snapshot()
            else:
                feedback = {}

            runtime_fb = feedback.get("_runtime", {})
            command_stale = bool(runtime_fb.get("command_stale", False)) or process_too_slow
            sent_wz = 0.0
            try:
                sent_wz = enforce_min_effective_wz_value(
                    float(runtime_fb.get("sent_body_wz", 0.0)),
                    effective_min_wz,
                )
            except Exception:
                sent_wz = 0.0
            overlay = make_overlay(
                frame=frame,
                mask=mask,
                centerline=centerline,
                offset_px=offset_px,
                offset_norm=offset_norm,
                heading_deg=heading_deg,
                body_cmd=body_cmd,
                found=centerline.found,
                infer_fps=infer_fps,
                target_center_offset_px=float(getattr(reference_args, "target_center_offset_px", 0.0)),
                vehicle_direction_angle_deg=float(getattr(reference_args, "vehicle_direction_angle_deg", 0.0)),
                process_ms=process_s * 1000.0,
                frame_age_ms=frame_age_s * 1000.0,
                timing_detail=timing_detail,
                command_stale=command_stale,
                sent_wz=sent_wz,
                control_point=control_point,
                obstacle_blocked=obstacle_blocked,
                obstacle_zone=obstacle_zone,
            )

            if ros_bridge is not None:
                publish_preview = prepare_publish_preview(
                    overlay,
                    width=args.ros_preview_width,
                    height=args.ros_preview_height,
                )
                ok_publish, encoded_publish = cv2.imencode(
                    ".jpg",
                    publish_preview,
                    [cv2.IMWRITE_JPEG_QUALITY, max(10, min(80, int(args.ros_preview_jpeg_quality)))],
                )
                if ok_publish:
                    ctrl_fb = feedback.get("ctrl_fb", {})
                    io_fb = feedback.get("io_fb", {})
                    ros_bridge.publish(
                        encoded_publish.tobytes(),
                        {
                            "state": "BLOCKED" if obstacle_blocked else ("STALE" if command_stale else ("TRACK" if centerline.found else "LOST")),
                            "backend": backend,
                            "fps": f"{infer_fps:.1f}",
                            "offset_px": f"{offset_px:+.1f}",
                            "offset_norm": f"{offset_norm:+.3f}",
                            "heading_deg": f"{heading_deg:+.2f}",
                            "cmd_vx": f"{body_cmd.vx:+.3f}",
                            "cmd_wz": f"{body_cmd.wz:+.2f}",
                            "sent_vx": f"{float(runtime_fb.get('sent_body_vx', 0.0)):+.3f}",
                            "sent_wz": f"{float(runtime_fb.get('sent_body_wz', 0.0)):+.2f}",
                            "fb_gear": str(ctrl_fb.get("gear", "-")),
                            "fb_vx": str(ctrl_fb.get("vx_mps", "-")),
                            "fb_wz": str(ctrl_fb.get("wz_dps", "-")),
                            "fb_unlock": str(io_fb.get("unlock_ok", "-")),
                            "waiting_unlock": str(runtime_fb.get("waiting_unlock", "-")),
                            "fb_estop": str(io_fb.get("estop", "-")),
                            "fb_remote": str(io_fb.get("remote_control", "-")),
                            "lost_frames": str(lost_frames),
                            "process_ms": f"{process_s * 1000.0:.0f}",
                            "frame_age_ms": f"{frame_age_s * 1000.0:.0f}",
                            "command_stale": str(command_stale),
                            "obstacle_blocked": str(obstacle_blocked),
                            "reverse": str(mode_reverse),
                            "drive_enable": str(mode_enable),
                        },
                        image_format="jpeg",
                    )

            if writer is None and args.save:
                writer = create_writer(args.save, (overlay.shape[1], overlay.shape[0]), max(1.0, infer_fps))
            if writer is not None:
                writer.write(overlay)

            if args.show:
                cv2.imshow("plant_row_runner", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            if args.debug:
                print(
                    f"[runner] found={centerline.found} offset_px={offset_px:+.1f} "
                    f"offset_norm={offset_norm:+.3f} heading_deg={heading_deg:+.2f} "
                    f"vx={body_cmd.vx:+.3f} wz={body_cmd.wz:+.2f}",
                    flush=True,
                )
            last_loop_done = time.perf_counter()
            if min_interval > 0.0:
                now = time.perf_counter()
                if now - next_deadline > min_interval:
                    next_deadline = now
    except KeyboardInterrupt:
        return 130
    finally:
        if frame_reader is not None:
            frame_reader.stop()
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        if sender is not None:
            sender.stop()
    return 0


def main() -> int:
    return run_with_args(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
