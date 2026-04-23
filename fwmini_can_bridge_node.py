#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plant_row_runner import CommandSender, ControlState, ensure_ros_python_available, load_runtime_dependencies  # noqa: E402

CONTROL_ROOT = ROOT.parent / "control"
if str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))

from fw_mini_controller import BodyCommand, IOCommand, SteeringCommand  # noqa: E402


def configure_ros_logging_safely() -> None:
    ensure_ros_python_available()
    try:
        import rosgraph.roslogging  # type: ignore
    except ImportError:
        return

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FW-mini CAN bridge for linerun ROS control")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=500000)
    parser.add_argument("--period-ms", type=int, default=20)
    parser.add_argument("--gear", choices=["neutral", "4t4d"], default="4t4d")
    parser.add_argument("--startup-unlock-cycles", type=int, default=8)
    parser.add_argument("--low-beam", action="store_true")
    parser.add_argument("--ros-cmd-vel-topic", default="/linerun/cmd_vel")
    parser.add_argument("--ros-drive-mode-topic", default="/linerun/drive_mode")
    parser.add_argument("--ros-chassis-status-topic", default="/linerun/chassis_status")
    parser.add_argument("--cmd-timeout", type=float, default=0.6)
    return parser.parse_args()


class BridgeNode:
    def __init__(self, args: argparse.Namespace) -> None:
        load_runtime_dependencies()
        ensure_ros_python_available()
        configure_ros_logging_safely()
        import rospy  # type: ignore
        from geometry_msgs.msg import Twist  # type: ignore
        from std_msgs.msg import String  # type: ignore

        self.args = args
        self.rospy = rospy
        self._lock = threading.Lock()
        self._cmd_vel = BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)
        self._last_cmd_ts = 0.0
        self._mode = {
            "enable": True,
            "reverse": False,
            "gear": args.gear,
            "low_beam": bool(args.low_beam),
        }
        self._sender = CommandSender(
            interface=args.interface,
            channel=args.channel,
            bitrate=args.bitrate,
            period_s=args.period_ms / 1000.0,
            initial_state=ControlState(
                body=BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0),
                steering=SteeringCommand(gear=args.gear, speed=0.0, angle=0.0),
                io=IOCommand(light_mode="free" if args.low_beam else "auto", low_beam=bool(args.low_beam)),
            ),
            startup_unlock_cycles=args.startup_unlock_cycles,
            command_timeout_s=args.cmd_timeout,
        )
        if not rospy.core.is_initialized():
            rospy.init_node("fwmini_can_bridge", anonymous=True, disable_signals=True)
        rospy.Subscriber(args.ros_cmd_vel_topic, Twist, self._on_cmd_vel, queue_size=1)
        rospy.Subscriber(args.ros_drive_mode_topic, String, self._on_drive_mode, queue_size=1)
        self._status_pub = rospy.Publisher(args.ros_chassis_status_topic, String, queue_size=1)
        self._string_type = String

    def _on_cmd_vel(self, msg) -> None:
        motion_active = any(abs(float(value)) > 1e-6 for value in (msg.linear.x, msg.linear.y, msg.angular.z))
        with self._lock:
            self._cmd_vel = BodyCommand(
                gear=str(self._mode.get("gear") or self.args.gear),
                vx=float(msg.linear.x),
                vy=float(msg.linear.y),
                wz=float(msg.angular.z),
            )
            self._last_cmd_ts = time.monotonic()
            if motion_active:
                self._sender.request_unlock()

    def _on_drive_mode(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        with self._lock:
            enable_before = bool(self._mode.get("enable", False))
            self._mode.update(
                {
                    "enable": bool(payload.get("enable", False)),
                    "reverse": bool(payload.get("reverse", False)),
                    "gear": str(payload.get("gear") or self.args.gear),
                    "low_beam": bool(payload.get("low_beam", self.args.low_beam)),
                }
            )
            if (not enable_before) and bool(self._mode["enable"]):
                self._sender.request_unlock()

    def run(self) -> int:
        self._sender.start()
        self._sender.request_unlock()
        rate = self.rospy.Rate(max(1.0, 1000.0 / float(self.args.period_ms)))
        try:
            while not self.rospy.is_shutdown():
                now = time.monotonic()
                with self._lock:
                    mode = dict(self._mode)
                    cmd = BodyCommand(
                        gear=str(mode.get("gear") or self.args.gear),
                        vx=self._cmd_vel.vx,
                        vy=self._cmd_vel.vy,
                        wz=self._cmd_vel.wz,
                    )
                    last_cmd_ts = self._last_cmd_ts
                cmd_timeout = max(0.0, float(self.args.cmd_timeout))
                cmd_timed_out = cmd_timeout > 0.0 and (now - last_cmd_ts) > cmd_timeout
                if (not mode.get("enable", False)) or cmd_timed_out:
                    cmd = BodyCommand(gear=str(mode.get("gear") or self.args.gear), vx=0.0, vy=0.0, wz=0.0)
                io_cmd = IOCommand(
                    light_mode="free" if bool(mode.get("low_beam", False)) else "auto",
                    low_beam=bool(mode.get("low_beam", False)),
                )
                steering_cmd = SteeringCommand(gear=str(mode.get("gear") or self.args.gear), speed=0.0, angle=0.0)
                self._sender.update(cmd, steering_cmd, io_cmd)
                feedback = self._sender.feedback_snapshot()
                ctrl_fb = feedback.get("ctrl_fb", {})
                steering_fb = feedback.get("steering_ctrl_fb", {})
                io_fb = feedback.get("io_fb", {})
                runtime_fb = feedback.get("_runtime", {})
                cmd_age = now - last_cmd_ts if last_cmd_ts > 0.0 else float("inf")
                self._status_pub.publish(
                    self._string_type(
                        data=json.dumps(
                            {
                                "sent_vx": f"{float(runtime_fb.get('sent_body_vx', 0.0)):+.3f}",
                                "sent_wz": f"{float(runtime_fb.get('sent_body_wz', 0.0)):+.2f}",
                                "fb_gear": str(ctrl_fb.get("gear", "-")),
                                "fb_steer_gear": str(steering_fb.get("gear", "-")),
                                "fb_vx": str(ctrl_fb.get("vx_mps", "-")),
                                "fb_wz": str(ctrl_fb.get("wz_dps", "-")),
                                "fb_unlock": str(io_fb.get("unlock_ok", "-")),
                                "waiting_unlock": str(runtime_fb.get("waiting_unlock", "-")),
                                "gear_sync_wait": str(runtime_fb.get("gear_sync_wait", "-")),
                                "gear_sync_count": str(runtime_fb.get("gear_sync_count", "-")),
                                "fb_estop": str(io_fb.get("estop", "-")),
                                "fb_remote": str(io_fb.get("remote_control", "-")),
                                "drive_enable": str(bool(mode.get("enable", False))),
                                "cmd_age": "inf" if not last_cmd_ts else f"{cmd_age:.2f}",
                                "unlock_fallback": str(runtime_fb.get("unlock_fallback", "-")),
                                "unlock_wait_s": f"{float(runtime_fb.get('unlock_wait_s', 0.0)):.2f}",
                            },
                            ensure_ascii=True,
                        )
                    )
                )
                rate.sleep()
        except KeyboardInterrupt:
            return 130
        finally:
            self._sender.stop()
        return 0


def main() -> int:
    return BridgeNode(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
