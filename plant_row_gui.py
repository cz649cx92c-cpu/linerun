#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

import plant_row_runner as runner


CONFIG_PATH = Path(__file__).resolve().with_name("plant_row_gui_config.json")
RUNTIME_LOG = Path(__file__).resolve().with_name("linerun_runtime.log")


def log_runtime(message: str) -> None:
    try:
        stamp = time.strftime("%H:%M:%S")
        with RUNTIME_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {message}\n")
    except Exception:
        pass


def ensure_ros_python_available() -> None:
    ros_dist_path = Path("/opt/ros/noetic/lib/python3/dist-packages")
    system_dist_path = Path("/usr/lib/python3/dist-packages")
    for path in (ros_dist_path, system_dist_path):
        text = str(path)
        if path.exists() and text not in sys.path:
            sys.path.append(text)


def configure_ros_logging_safely() -> None:
    ensure_ros_python_available()
    try:
        import logging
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

    def safe_configure_logging(*args, **kwargs):
        try:
            return original_configure_logging(*args, **kwargs)
        except Exception:
            ros_home = Path(os.environ.get("ROS_HOME", "/tmp/linerun_ros_home"))
            log_dir = ros_home / "log"
            log_dir.mkdir(parents=True, exist_ok=True)
            logging.basicConfig(level=logging.INFO)
            return str(log_dir / "rospy.log")

    rosgraph.roslogging.configure_logging = safe_configure_logging


def normalize_device_path(source: str) -> str:
    text = str(source).strip()
    if text.isdigit():
        return f"/dev/video{text}"
    return text


def list_v4l2_devices() -> list[str]:
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception:
        return ["/dev/video0"]

    devices: list[str] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("/dev/video"):
            devices.append(stripped)
    return devices or ["/dev/video0"]


def query_v4l2_capabilities(device: str) -> dict[str, dict[str, list[str]]]:
    result = subprocess.run(
        ["v4l2-ctl", "-d", device, "--list-formats-ext"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    capabilities: dict[str, dict[str, list[str]]] = {}
    current_format = ""
    current_size = ""
    for line in result.stdout.splitlines():
        fmt_match = re.search(r"\[\d+\]:\s+'([^']+)'", line)
        if fmt_match:
            current_format = fmt_match.group(1)
            capabilities.setdefault(current_format, {})
            continue
        size_match = re.search(r"Size:\s+Discrete\s+(\d+x\d+)", line)
        if size_match and current_format:
            current_size = size_match.group(1)
            capabilities[current_format].setdefault(current_size, [])
            continue
        fps_match = re.search(r"\(([\d.]+)\s+fps\)", line)
        if fps_match and current_format and current_size:
            fps_text = fps_match.group(1)
            fps_list = capabilities[current_format][current_size]
            if fps_text not in fps_list:
                fps_list.append(fps_text)
    if not capabilities:
        raise RuntimeError(f"No V4L2 capabilities found for {device}")
    return capabilities


def query_can_state(channel: str) -> str:
    try:
        result = subprocess.run(
            ["ip", "-details", "link", "show", channel],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception:
        return "Unavailable"

    text = result.stdout
    match = re.search(r"state\s+([A-Z]+)", text)
    if match:
        return match.group(1)
    if "<NOARP,UP" in text or ",UP" in text:
        return "UP"
    return "UNKNOWN"


def load_saved_config() -> dict[str, str]:
    try:
        if not CONFIG_PATH.exists():
            return {}
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(config: dict[str, str]) -> None:
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plant row runner GUI")
    parser.add_argument("--model", required=True, help="Path to .rknn or .onnx model")
    parser.add_argument("--require-npu", action="store_true", help="Require .rknn model and NPU backend")
    parser.add_argument("--source", default="/dev/video0", help="Camera index, /dev/videoX, or video file")
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--mask-thres", type=float, default=0.5)
    parser.add_argument("--center-width-ratio", type=float, default=1.0)
    parser.add_argument("--bottom-ratio", type=float, default=0.6)
    parser.add_argument("--max-fps", type=float, default=9.0)
    parser.add_argument("--cv-threads", type=int, default=8)
    parser.add_argument("--npu-cores", default="0_1_2", choices=["auto", "0", "1", "2", "0_1", "1_2", "0_1_2"])
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-fourcc", default="MJPG")
    parser.add_argument("--flip", choices=["none", "horizontal", "vertical", "both"], default="none")
    parser.add_argument("--period-ms", type=int, default=20)
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=500000)
    parser.add_argument("--gear", choices=["neutral", "4t4d"], default="4t4d")
    parser.add_argument("--cruise-vx", type=float, default=0.08)
    parser.add_argument("--max-vx", type=float, default=0.35)
    parser.add_argument("--max-wz", type=float, default=1.6)
    parser.add_argument("--steer-sign", type=float, default=-1.0)
    parser.add_argument("--kp-offset", type=float, default=7.0)
    parser.add_argument("--kp-heading", type=float, default=0.08)
    parser.add_argument("--heading-deadband-deg", type=float, default=0.0)
    parser.add_argument("--max-offset-norm", type=float, default=0.055)
    parser.add_argument("--target-center-offset-px", type=float, default=0.0)
    parser.add_argument("--vehicle-direction-angle-deg", type=float, default=0.0)
    parser.add_argument("--control-lookahead-ratio", type=float, default=0.78)
    parser.add_argument("--control-point-near-y-ratio", type=float, default=0.65)
    parser.add_argument("--control-point-far-y-ratio", type=float, default=0.65)
    parser.add_argument("--control-point-angle-small-deg", type=float, default=3.0)
    parser.add_argument("--control-point-angle-large-deg", type=float, default=12.0)
    parser.add_argument("--crossing-reset-norm", type=float, default=0.16)
    parser.add_argument("--low-pass", type=float, default=0.35)
    parser.add_argument("--offset-filter-alpha", type=float, default=0.42)
    parser.add_argument("--heading-filter-alpha", type=float, default=0.36)
    parser.add_argument("--centerline-stabilize-alpha", type=float, default=0.46)
    parser.add_argument("--centerline-max-jump-norm", type=float, default=0.055)
    parser.add_argument("--forward-large-offset-norm", type=float, default=0.10)
    parser.add_argument("--forward-small-offset-norm", type=float, default=0.045)
    parser.add_argument("--forward-large-turn-boost", type=float, default=0.35)
    parser.add_argument("--forward-small-turn-scale", type=float, default=0.35)
    parser.add_argument("--forward-immediate-offset-start-norm", type=float, default=0.0)
    parser.add_argument("--forward-immediate-offset-full-norm", type=float, default=0.028)
    parser.add_argument("--forward-immediate-min-wz", type=float, default=0.05)
    parser.add_argument("--forward-immediate-max-wz", type=float, default=0.20)
    parser.add_argument("--forward-precenter-norm", type=float, default=0.12)
    parser.add_argument("--forward-precenter-damping", type=float, default=0.92)
    parser.add_argument("--forward-speed-turn-reference-vx", type=float, default=0.08)
    parser.add_argument("--forward-speed-turn-exponent", type=float, default=0.65)
    parser.add_argument("--forward-speed-turn-min-scale", type=float, default=0.65)
    parser.add_argument("--forward-speed-turn-max-scale", type=float, default=1.25)
    parser.add_argument("--forward-error-slow-vx", type=float, default=0.05)
    parser.add_argument("--forward-error-slow-offset-start-norm", type=float, default=0.045)
    parser.add_argument("--forward-error-slow-offset-full-norm", type=float, default=0.12)
    parser.add_argument("--forward-error-slow-heading-start-deg", type=float, default=3.0)
    parser.add_argument("--forward-error-slow-heading-full-deg", type=float, default=9.0)
    parser.add_argument("--forward-speed15-start-vx", type=float, default=0.13)
    parser.add_argument("--forward-speed15-full-vx", type=float, default=0.15)
    parser.add_argument("--forward-speed15-lookahead-y-ratio", type=float, default=0.54)
    parser.add_argument("--forward-speed15-near-y-ratio", type=float, default=0.72)
    parser.add_argument("--forward-speed15-near-heading-start-deg", type=float, default=6.0)
    parser.add_argument("--forward-speed15-near-heading-full-deg", type=float, default=13.0)
    parser.add_argument("--forward-speed15-prediction-gain", type=float, default=1.25)
    parser.add_argument("--forward-speed15-max-wz", type=float, default=0.66)
    parser.add_argument("--forward-speed15-large-heading-max-wz", type=float, default=1.05)
    parser.add_argument("--forward-speed15-max-step", type=float, default=0.36)
    parser.add_argument("--forward-speed15-large-heading-max-step", type=float, default=0.58)
    parser.add_argument("--forward-speed15-low-pass", type=float, default=0.58)
    parser.add_argument("--forward-speed15-large-heading-low-pass", type=float, default=0.66)
    parser.add_argument("--forward-speed15-slow-scale", type=float, default=0.68)
    parser.add_argument("--forward-speed15-turn-start-norm", type=float, default=0.0)
    parser.add_argument("--forward-speed15-heading-start-deg", type=float, default=0.0)
    parser.add_argument("--forward-speed15-parallel-offset-start-norm", type=float, default=0.010)
    parser.add_argument("--forward-speed15-parallel-heading-max-deg", type=float, default=2.0)
    parser.add_argument("--forward-speed15-parallel-min-wz", type=float, default=0.14)
    parser.add_argument("--forward-speed15-parallel-max-wz", type=float, default=0.30)
    parser.add_argument("--forward-align-heading-start-deg", type=float, default=5.0)
    parser.add_argument("--forward-align-heading-full-deg", type=float, default=10.0)
    parser.add_argument("--forward-align-max-wz", type=float, default=0.85)
    parser.add_argument("--forward-align-speed-scale", type=float, default=0.28)
    parser.add_argument("--forward-prediction-enable", action="store_true", default=True)
    parser.add_argument("--forward-prediction-process-gain", type=float, default=0.10)
    parser.add_argument("--forward-prediction-max-lead-s", type=float, default=0.08)
    parser.add_argument("--forward-prediction-offset-gain", type=float, default=0.18)
    parser.add_argument("--forward-prediction-heading-gain", type=float, default=0.16)
    parser.add_argument("--forward-prediction-offset-limit-norm", type=float, default=0.008)
    parser.add_argument("--forward-prediction-heading-limit-deg", type=float, default=0.8)
    parser.add_argument("--no-forward-drift-correction", action="store_true")
    parser.add_argument("--forward-drift-rate-alpha", type=float, default=0.35)
    parser.add_argument("--forward-drift-rate-start-norm-s", type=float, default=0.0)
    parser.add_argument("--forward-drift-lead-s", type=float, default=0.92)
    parser.add_argument("--forward-drift-offset-limit-norm", type=float, default=0.035)
    parser.add_argument("--forward-drift-counter-min-offset-norm", type=float, default=0.004)
    parser.add_argument("--forward-heading-drift-rate-alpha", type=float, default=0.35)
    parser.add_argument("--forward-heading-drift-rate-start-deg-s", type=float, default=0.0)
    parser.add_argument("--forward-heading-drift-lead-s", type=float, default=0.90)
    parser.add_argument("--forward-heading-drift-limit-deg", type=float, default=3.4)
    parser.add_argument("--forward-heading-counter-min-deg", type=float, default=0.30)
    parser.add_argument("--forward-exit-offset-start-norm", type=float, default=0.022)
    parser.add_argument("--forward-exit-heading-max-deg", type=float, default=4.0)
    parser.add_argument("--forward-exit-min-wz", type=float, default=0.12)
    parser.add_argument("--forward-exit-max-wz", type=float, default=0.28)
    parser.add_argument("--forward-speed20-start-vx", type=float, default=0.19)
    parser.add_argument("--forward-speed20-full-vx", type=float, default=0.20)
    parser.add_argument("--forward-speed20-drift-scale", type=float, default=1.00)
    parser.add_argument("--forward-speed20-max-step", type=float, default=0.24)
    parser.add_argument("--forward-speed20-low-pass", type=float, default=0.36)
    parser.add_argument("--forward-speed20-precenter-norm", type=float, default=0.070)
    parser.add_argument("--forward-speed20-precenter-damping", type=float, default=0.30)
    parser.add_argument("--forward-large-turn-counter-enable", action="store_true", default=True)
    parser.add_argument("--forward-large-turn-counter-heading-start-deg", type=float, default=10.0)
    parser.add_argument("--forward-large-turn-counter-heading-scale", type=float, default=0.5)
    parser.add_argument("--forward-large-turn-counter-min-wz", type=float, default=0.22)
    parser.add_argument("--forward-large-turn-counter-max-wz", type=float, default=0.75)
    parser.add_argument("--forward-speed20-heading-start-deg", type=float, default=0.0)
    parser.add_argument("--forward-speed20-heading-full-deg", type=float, default=14.0)
    parser.add_argument("--forward-speed20-heading-wz-per-deg", type=float, default=0.050)
    parser.add_argument("--forward-speed20-heading-min-wz", type=float, default=0.00)
    parser.add_argument("--forward-speed20-heading-max-wz", type=float, default=0.72)
    parser.add_argument("--forward-speed20-heading-offset-weight", type=float, default=0.22)
    parser.add_argument("--forward-speed20-offset-start-norm", type=float, default=0.0)
    parser.add_argument("--forward-speed20-offset-full-norm", type=float, default=0.090)
    parser.add_argument("--forward-speed20-offset-max-weight", type=float, default=0.55)
    parser.add_argument("--no-obstacle-stop", action="store_true")
    parser.add_argument("--obstacle-stop-y-start-ratio", type=float, default=0.42)
    parser.add_argument("--obstacle-stop-y-end-ratio", type=float, default=0.82)
    parser.add_argument("--obstacle-stop-center-width-scale", type=float, default=0.28)
    parser.add_argument("--obstacle-stop-min-fill-ratio", type=float, default=0.50)
    parser.add_argument("--obstacle-stop-row-hit-ratio", type=float, default=0.40)
    parser.add_argument("--obstacle-stop-min-samples", type=int, default=8)
    parser.add_argument("--lost-stop-frames", type=int, default=12)
    parser.add_argument("--command-timeout-s", type=float, default=0.0)
    parser.add_argument("--max-process-s", type=float, default=0.0)
    parser.add_argument("--safety-stop-offset-norm", type=float, default=0.26)
    parser.add_argument("--safety-stop-heading-deg", type=float, default=18.0)
    parser.add_argument("--no-latest-frame-reader", action="store_true")
    parser.add_argument("--startup-unlock-cycles", type=int, default=8)
    parser.add_argument("--low-beam", action="store_true")
    parser.add_argument("--no-control", action="store_true", help="Show GUI only without sending vehicle control")
    parser.add_argument("--ros-image-topic", default="/linerun/preview/compressed")
    parser.add_argument("--ros-status-topic", default="/linerun/status")
    parser.add_argument("--ros-cmd-vel-topic", default="/linerun/cmd_vel")
    parser.add_argument("--ros-drive-mode-topic", default="/linerun/drive_mode")
    parser.add_argument("--ros-chassis-status-topic", default="/linerun/chassis_status")
    parser.add_argument("--topic-control", action="store_true", help="Use ROS cmd_vel + CAN bridge instead of local direct CAN")
    parser.add_argument("--ros-preview-width", type=int, default=960)
    parser.add_argument("--ros-preview-height", type=int, default=540)
    parser.add_argument("--gui-preview-width", type=int, default=640)
    parser.add_argument("--gui-preview-height", type=int, default=360)
    parser.add_argument("--gui-max-fps", type=float, default=5.0)
    parser.add_argument("--window-width", type=int, default=1280)
    parser.add_argument("--forward-wz-sign", type=float, default=1.0)
    parser.add_argument("--reverse-wz-sign", type=float, default=1.0)
    parser.add_argument("--reverse-turn-scale", type=float, default=0.8)
    parser.add_argument("--reverse-kp-offset", type=float, default=9.0)
    parser.add_argument("--reverse-kp-heading", type=float, default=0.08)
    parser.add_argument("--reverse-max-wz", type=float, default=4.5)
    parser.add_argument("--reverse-speed-linear-full-wz", type=float, default=4.0)
    parser.add_argument("--reverse-speed-linear-min-scale", type=float, default=0.35)
    parser.add_argument("--reverse-force-turn-test", action="store_true")
    parser.add_argument("--reverse-force-turn-threshold-norm", type=float, default=0.015)
    parser.add_argument("--reverse-force-turn-wz", type=float, default=1.60)
    parser.add_argument("--reverse-control-lookahead-ratio", type=float, default=0.62)
    parser.add_argument("--reverse-crossing-reset-norm", type=float, default=0.15)
    parser.add_argument("--reverse-side-avoid-gain", type=float, default=2.2)
    parser.add_argument("--reverse-side-avoid-deadband", type=float, default=0.04)
    parser.add_argument("--reverse-side-avoid-max", type=float, default=1.2)
    parser.add_argument("--reverse-near-gain", type=float, default=1.4)
    parser.add_argument("--reverse-near-ratio", type=float, default=0.06)
    parser.add_argument("--reverse-near-max", type=float, default=0.30)
    parser.add_argument("--reverse-heading-turn-gain", type=float, default=0.055)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


class RosSubscriberBridge:
    def __init__(self, image_topic: str, status_topic: str, chassis_status_topic: str = "/linerun/chassis_status") -> None:
        self.image_topic = image_topic
        self.status_topic = status_topic
        self.chassis_status_topic = chassis_status_topic
        self._lock = threading.Lock()
        self._started = False
        self._last_frame_b64: str | None = None
        self._last_status: dict[str, str] = {}
        self._last_frame_ts = 0.0

    def start(self) -> None:
        if self._started:
            return
        ensure_ros_python_available()
        configure_ros_logging_safely()
        try:
            import rospy  # type: ignore
            from sensor_msgs.msg import CompressedImage  # type: ignore
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ROS subscribe mode requires rospy, sensor_msgs, and std_msgs") from exc

        self._rospy = rospy
        if not rospy.core.is_initialized():
            rospy.init_node("plant_row_gui", anonymous=True, disable_signals=True)
        rospy.Subscriber(self.image_topic, CompressedImage, self._on_image, queue_size=1)
        rospy.Subscriber(self.status_topic, String, self._on_status, queue_size=10)
        rospy.Subscriber(self.chassis_status_topic, String, self._on_status, queue_size=10)
        self._started = True

    def _on_image(self, msg) -> None:
        frame_b64 = base64.b64encode(bytes(msg.data)).decode("ascii")
        with self._lock:
            self._last_frame_b64 = frame_b64
            self._last_frame_ts = time.monotonic()

    def _on_status(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            payload = {"state": "ERROR", "backend": "invalid_status_json"}
        with self._lock:
            self._last_status.update({str(key): str(value) for key, value in payload.items()})

    def snapshot(self) -> tuple[str | None, dict[str, str], float]:
        with self._lock:
            return self._last_frame_b64, dict(self._last_status), self._last_frame_ts

    def reset(self) -> None:
        with self._lock:
            self._last_frame_b64 = None
            self._last_status = {}
            self._last_frame_ts = 0.0


class RosDriveModePublisher:
    def __init__(self, drive_mode_topic: str) -> None:
        self.drive_mode_topic = drive_mode_topic
        self._started = False
        self._publisher = None

    def start(self) -> None:
        if self._started:
            return
        ensure_ros_python_available()
        configure_ros_logging_safely()
        try:
            import rospy  # type: ignore
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ROS drive mode publishing requires rospy and std_msgs") from exc
        self._rospy = rospy
        self._string_type = String
        if not rospy.core.is_initialized():
            rospy.init_node("plant_row_gui", anonymous=True, disable_signals=True)
        self._publisher = rospy.Publisher(self.drive_mode_topic, String, queue_size=1, latch=True)
        self._started = True

    def publish(self, payload: dict[str, object]) -> None:
        if not self._started or self._publisher is None:
            return
        self._publisher.publish(self._string_type(data=json.dumps(payload, ensure_ascii=True)))


class PlantRowGUI:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.runtime_args = copy.deepcopy(args)
        self.saved_config = load_saved_config()
        self.root = tk.Tk()
        self.screen_width = int(self.root.winfo_screenwidth())
        self.screen_height = int(self.root.winfo_screenheight())
        self.root.title("Plant Row Runner GUI")
        window_width = min(self.screen_width, max(1200, int(self.screen_width * 0.96)))
        window_height = min(self.screen_height, max(800, int(self.screen_height * 0.92)))
        self.root.geometry(f"{window_width}x{window_height}+0+0")
        self.root.minsize(1100, 760)
        self.root.configure(bg="#1e1f22")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        cv2.setNumThreads(max(1, int(args.cv_threads)))
        cv2.setUseOptimized(True)

        if args.require_npu and Path(args.model).suffix.lower() != ".rknn":
            raise SystemExit("error: --require-npu requires a .rknn model")

        self.pipeline = None
        self.backend = "pending"
        self.direction_mode = self.saved_config.get("direction", "forward")
        self.ros_bridge = RosSubscriberBridge(args.ros_image_topic, args.ros_status_topic, args.ros_chassis_status_topic)
        self.mode_publisher = RosDriveModePublisher(args.ros_drive_mode_topic)
        self.roscore_process: subprocess.Popen | None = None
        self.runner_process: subprocess.Popen | None = None
        self.bridge_process: subprocess.Popen | None = None

        self.capture: cv2.VideoCapture | None = None
        self.sender: runner.CommandSender | None = None
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.closing = False
        self.last_photo: tk.PhotoImage | None = None
        self.last_frame_b64: str | None = None
        self.right_panel_width = max(320, min(460, int(window_width * 0.24)))
        self.video_target_width = max(640, window_width - self.right_panel_width - 48)
        self.video_target_height = max(480, window_height - 110)
        self.camera_devices = list_v4l2_devices()
        self.camera_caps: dict[str, dict[str, list[str]]] = {}
        self.can_status_var = tk.StringVar(value="Unknown")
        self.latest_status = {
            "state": "READY",
            "backend": self.backend,
            "fps": "0.0",
            "offset_px": "0.0",
            "offset_norm": "0.000",
            "heading_deg": "0.00",
            "cmd_vx": "0.000",
            "cmd_wz": "0.00",
            "sent_vx": "0.000",
            "sent_wz": "0.00",
            "summary": "b=- s=- sent=0 fb=0 unlock=-",
            "fb_gear": "-",
            "fb_steer_gear": "-",
            "fb_vx": "-",
            "fb_wz": "-",
            "fb_unlock": "-",
            "fb_charger": "-",
            "waiting_unlock": "-",
            "gear_sync_wait": "-",
            "gear_sync_count": "-",
            "fb_estop": "-",
            "fb_remote": "-",
            "drive_enable": "-",
            "cmd_age": "-",
            "diag": "Ready",
            "lost_frames": "0",
        }
        self.latest_lock = threading.Lock()
        self.worker_error: str | None = None
        self._last_drive_mode_publish_ts = 0.0

        self._build_layout()
        self.refresh_can_status()
        signal.signal(signal.SIGINT, self.handle_sigint)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(40, self.refresh_ui)
        self.root.after(150, self.auto_connect_can_on_launch)

    def _terminate_process(self, process: subprocess.Popen | None) -> None:
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except Exception:
            try:
                process.terminate()
            except Exception:
                return
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    return
            process.wait(timeout=2.0)

    def ensure_ros_master(self) -> None:
        if self.roscore_process is not None and self.roscore_process.poll() is None:
            return
        ros_env = os.environ.copy()
        ros_python = "/opt/ros/noetic/lib/python3/dist-packages"
        system_python = "/usr/lib/python3/dist-packages"
        ros_home = "/tmp/linerun_ros_home"
        Path(ros_home).mkdir(parents=True, exist_ok=True)
        existing_pythonpath = ros_env.get("PYTHONPATH", "")
        extra_paths = [ros_python, system_python]
        merged = [path for path in extra_paths if path]
        if existing_pythonpath:
            merged.append(existing_pythonpath)
        ros_env["PYTHONPATH"] = ":".join(merged)
        ros_env["ROS_HOME"] = ros_home
        self.roscore_process = subprocess.Popen(
            ["/opt/ros/noetic/bin/roscore"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=ros_env,
            start_new_session=True,
        )
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            try:
                ensure_ros_python_available()
                configure_ros_logging_safely()
                import rospy  # type: ignore

                if not rospy.core.is_initialized():
                    rospy.init_node("plant_row_gui_probe", anonymous=True, disable_signals=True)
                rospy.get_master().getPid()
                return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("ROS master did not become ready in time")

    def ensure_pipeline_ready(self) -> None:
        if self.pipeline is not None:
            return
        args = self.runtime_args
        runner.load_runtime_dependencies()
        self.pipeline = runner.MaskPipeline(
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
        self.backend = getattr(self.pipeline.model, "backend", "unknown")
        if args.require_npu and self.backend != "rknn":
            raise RuntimeError(f"Require NPU but backend={self.backend}")
        print(f"[gui] inference_backend={self.backend} model={args.model}", flush=True)
        with self.latest_lock:
            self.latest_status["backend"] = self.backend

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(container)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.Frame(container, width=self.right_panel_width)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        title = ttk.Label(left, text="Live View / Centerline / Vehicle Direction", font=("TkDefaultFont", 15, "bold"))
        title.pack(anchor=tk.W, pady=(0, 8))

        self.video_label = ttk.Label(left, text="Waiting to start video stream", anchor=tk.CENTER)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        self.video_label.bind("<Configure>", self.on_video_label_resize)

        controls = ttk.Frame(right)
        controls.pack(fill=tk.X, pady=(0, 12))
        ttk.Button(controls, text="Start", command=self.start_worker).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(controls, text="Stop", command=self.stop_worker).pack(fill=tk.X)

        can_frame = ttk.LabelFrame(right, text="CAN")
        can_frame.pack(fill=tk.X, pady=(0, 12))
        self.channel_var = tk.StringVar(value=str(self.saved_config.get("channel", self.args.channel)))
        self.bitrate_var = tk.StringVar(value=str(self.saved_config.get("bitrate", self.args.bitrate)))
        self.auto_connect_var = tk.BooleanVar(
            value=str(self.saved_config.get("auto_connect_can", "true")).lower() in {"1", "true", "yes", "on"}
        )
        self._add_labeled_entry(can_frame, "Channel", self.channel_var)
        self._add_labeled_entry(can_frame, "Bitrate", self.bitrate_var)
        ttk.Checkbutton(can_frame, text="Auto Connect CAN", variable=self.auto_connect_var).pack(anchor=tk.W, padx=8, pady=4)
        ttk.Button(can_frame, text="Connect CAN", command=self.connect_can_from_gui).pack(fill=tk.X, padx=8, pady=(2, 4))
        can_status_row = ttk.Frame(can_frame)
        can_status_row.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Label(can_status_row, text="Status:", width=12).pack(side=tk.LEFT)
        ttk.Label(can_status_row, textvariable=self.can_status_var).pack(side=tk.RIGHT)

        config = ttk.LabelFrame(right, text="Camera")
        config.pack(fill=tk.X, pady=(0, 12))
        default_device = normalize_device_path(self.saved_config.get("source", self.args.source))
        if default_device not in self.camera_devices:
            self.camera_devices.insert(0, default_device)
        self.source_var = tk.StringVar(value=default_device)
        self.format_var = tk.StringVar(value=str(self.saved_config.get("camera_fourcc", self.args.camera_fourcc)))
        self.resolution_var = tk.StringVar(
            value=str(self.saved_config.get("resolution", f"{self.args.camera_width}x{self.args.camera_height}"))
        )
        self.camera_fps_var = tk.StringVar(value=str(self.saved_config.get("camera_fps", self.args.camera_fps)))
        self.infer_fps_var = tk.StringVar(value=str(self.saved_config.get("max_fps", self.args.max_fps)))
        self._add_labeled_combo(config, "Device", self.source_var, self.camera_devices, state="readonly")
        ttk.Button(config, text="Refresh Camera Modes", command=self.refresh_camera_caps).pack(fill=tk.X, padx=8, pady=(2, 6))
        self.format_combo = self._add_labeled_combo(config, "Format", self.format_var, [], state="readonly")
        self.resolution_combo = self._add_labeled_combo(config, "Resolution", self.resolution_var, [], state="readonly")
        self.fps_combo = self._add_labeled_combo(config, "Cam FPS", self.camera_fps_var, [], state="readonly")
        self._add_labeled_entry(config, "Infer FPS", self.infer_fps_var)
        self.source_var.trace_add("write", lambda *_: self.refresh_camera_caps())
        self.format_var.trace_add("write", lambda *_: self.on_format_changed())
        self.resolution_var.trace_add("write", lambda *_: self.on_resolution_changed())
        self.refresh_camera_caps(show_error=False)

        drive = ttk.LabelFrame(right, text="Drive")
        drive.pack(fill=tk.X, pady=(0, 12))
        saved_speed = self.saved_config.get("cruise_vx", f"{self.args.cruise_vx:.2f}")
        self.cruise_vx_var = tk.StringVar(value=str(saved_speed))
        self._add_labeled_entry(drive, "Speed", self.cruise_vx_var)
        saved_offset = self.saved_config.get(
            "forward_target_center_offset_px",
            self.saved_config.get("target_center_offset_px", f"{self.args.target_center_offset_px:.0f}"),
        )
        try:
            self.forward_target_center_offset_px = float(saved_offset)
        except Exception:
            self.forward_target_center_offset_px = float(self.args.target_center_offset_px)
        try:
            saved_reverse_offset = float(self.saved_config.get("reverse_target_center_offset_px", str(self.forward_target_center_offset_px)))
        except Exception:
            saved_reverse_offset = self.forward_target_center_offset_px
        self.reverse_target_center_offset_px = saved_reverse_offset
        if self.direction_mode == "reverse":
            saved_offset = f"{self.reverse_target_center_offset_px:.0f}"
        self.target_center_offset_var = tk.StringVar(value=str(saved_offset))
        self._add_labeled_entry(drive, "Line offset px", self.target_center_offset_var)
        saved_forward_angle = self.saved_config.get(
            "forward_vehicle_direction_angle_deg",
            self.saved_config.get("vehicle_direction_angle_deg", f"{self.args.vehicle_direction_angle_deg:.1f}"),
        )
        try:
            self.forward_vehicle_direction_angle_deg = float(saved_forward_angle)
        except Exception:
            self.forward_vehicle_direction_angle_deg = float(self.args.vehicle_direction_angle_deg)
        try:
            saved_reverse_angle = float(
                self.saved_config.get("reverse_vehicle_direction_angle_deg", str(self.forward_vehicle_direction_angle_deg))
            )
        except Exception:
            saved_reverse_angle = self.forward_vehicle_direction_angle_deg
        self.reverse_vehicle_direction_angle_deg = saved_reverse_angle
        if self.direction_mode == "reverse":
            saved_direction_angle = f"{self.reverse_vehicle_direction_angle_deg:.1f}"
        else:
            saved_direction_angle = f"{self.forward_vehicle_direction_angle_deg:.1f}"
        self.vehicle_direction_angle_var = tk.StringVar(value=str(saved_direction_angle))
        self._add_labeled_entry(drive, "Direction angle deg", self.vehicle_direction_angle_var)
        offset_buttons = ttk.Frame(drive)
        offset_buttons.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Button(offset_buttons, text="Left -10", command=lambda: self.adjust_target_center_offset(-10.0)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(offset_buttons, text="Center", command=lambda: self.set_target_center_offset(0.0)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        ttk.Button(offset_buttons, text="Right +10", command=lambda: self.adjust_target_center_offset(10.0)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        buttons_row = ttk.Frame(drive)
        buttons_row.pack(fill=tk.X, padx=8, pady=4)
        self.forward_button = ttk.Button(buttons_row, text="Forward", command=lambda: self.set_direction("forward"))
        self.forward_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.reverse_button = ttk.Button(buttons_row, text="Reverse", command=lambda: self.set_direction("reverse"))
        self.reverse_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.direction_status = ttk.Label(drive, text="")
        self.direction_status.pack(anchor=tk.W, padx=8, pady=(0, 4))
        self.update_direction_ui()

        info = ttk.LabelFrame(right, text="Status")
        info.pack(fill=tk.X, pady=(0, 12))

        self.info_labels: dict[str, ttk.Label] = {}
        diag_row = ttk.Frame(info)
        diag_row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(diag_row, text="Diag:", width=12).pack(side=tk.LEFT)
        diag_label = ttk.Label(diag_row, text=self.latest_status["diag"])
        diag_label.pack(side=tk.RIGHT)
        self.info_labels["diag"] = diag_label
        for key, title in [
            ("summary", "Summary"),
            ("state", "State"),
            ("cmd_vx", "Cmd vx"),
            ("cmd_wz", "Cmd wz"),
            ("sent_vx", "Sent vx"),
            ("sent_wz", "Sent wz"),
            ("fb_gear", "FB gear"),
            ("fb_steer_gear", "FB steer"),
            ("fb_vx", "FB vx"),
            ("fb_unlock", "FB unlock"),
            ("fb_charger", "Charger"),
            ("fb_estop", "FB estop"),
            ("fb_remote", "FB remote"),
            ("fps", "Infer FPS"),
            ("offset_px", "Offset px"),
            ("heading_deg", "Heading deg"),
        ]:
            row = ttk.Frame(info)
            row.pack(fill=tk.X, padx=8, pady=2)
            ttk.Label(row, text=f"{title}:", width=12).pack(side=tk.LEFT)
            label = ttk.Label(row, text=self.latest_status[key])
            label.pack(side=tk.RIGHT)
            self.info_labels[key] = label

        hint = ttk.LabelFrame(right, text="Legend")
        hint.pack(fill=tk.X)
        messages = [
            "Red line: centerline",
            "Cyan line: vehicle direction",
            "Green area: segmentation mask",
            "Set camera params before Start",
            "Use Forward or Reverse buttons",
            "Press Start to begin camera and inference",
        ]
        for text in messages:
            ttk.Label(hint, text=text).pack(anchor=tk.W, padx=8, pady=3)

    def _add_labeled_entry(self, parent: ttk.Widget, title: str, variable: tk.StringVar) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(row, text=f"{title}:", width=12).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=variable, width=14).pack(side=tk.RIGHT, fill=tk.X, expand=True)

    def _add_labeled_combo(
        self,
        parent: ttk.Widget,
        title: str,
        variable: tk.StringVar,
        values: list[str],
        state: str = "readonly",
    ) -> ttk.Combobox:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(row, text=f"{title}:", width=12).pack(side=tk.LEFT)
        combo = ttk.Combobox(row, textvariable=variable, values=values, state=state, width=14)
        combo.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        return combo

    def on_video_label_resize(self, event: tk.Event) -> None:
        self.video_target_width = max(320, int(event.width))
        self.video_target_height = max(240, int(event.height))

    def refresh_can_status(self) -> None:
        self.can_status_var.set(query_can_state(self.channel_var.get().strip() or self.args.channel))

    def connect_can(self, show_message: bool = True) -> None:
        channel = self.channel_var.get().strip() or self.args.channel
        bitrate = self.bitrate_var.get().strip() or str(self.args.bitrate)
        result = subprocess.run(
            [
                "python3",
                "/root/ugv/control/headless_control.py",
                "--channel",
                channel,
                "--bitrate",
                bitrate,
                "setup-can",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.refresh_can_status()
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Failed to connect CAN")
        if show_message:
            messagebox.showinfo("CAN", result.stdout.strip() or f"{channel} connected")

    def connect_can_from_gui(self) -> None:
        try:
            self.connect_can(show_message=True)
            self.persist_current_settings()
        except Exception as exc:
            messagebox.showerror("CAN Error", str(exc))

    def auto_connect_can_on_launch(self) -> None:
        if self.auto_connect_var.get():
            try:
                self.connect_can(show_message=False)
            except Exception:
                self.refresh_can_status()

    def set_direction(self, direction: str) -> None:
        current_offset = self.current_target_center_offset_px()
        current_angle = self.current_vehicle_direction_angle_deg()
        if self.direction_mode == "reverse":
            self.reverse_target_center_offset_px = current_offset
            self.reverse_vehicle_direction_angle_deg = current_angle
        else:
            self.forward_target_center_offset_px = current_offset
            self.forward_vehicle_direction_angle_deg = current_angle
        self.direction_mode = "reverse" if direction == "reverse" else "forward"
        if self.direction_mode == "reverse":
            next_offset = self.reverse_target_center_offset_px
            next_angle = self.reverse_vehicle_direction_angle_deg
        else:
            next_offset = self.forward_target_center_offset_px
            next_angle = self.forward_vehicle_direction_angle_deg
        self.target_center_offset_var.set(f"{next_offset:.0f}")
        self.vehicle_direction_angle_var.set(f"{next_angle:.1f}")
        self.update_direction_ui()
        if self.args.topic_control:
            self.publish_drive_mode()
        self.persist_current_settings()

    def update_direction_ui(self) -> None:
        if self.direction_mode == "reverse":
            self.direction_status.configure(text="Selected: Reverse")
        else:
            self.direction_status.configure(text="Selected: Forward")

    def current_cruise_vx(self) -> float:
        try:
            speed = abs(float(self.cruise_vx_var.get().strip()))
        except Exception:
            speed = abs(float(self.args.cruise_vx))
        return speed

    def current_target_center_offset_px(self) -> float:
        try:
            return float(self.target_center_offset_var.get().strip())
        except Exception:
            return float(self.args.target_center_offset_px)

    def current_vehicle_direction_angle_deg(self) -> float:
        try:
            return float(self.vehicle_direction_angle_var.get().strip())
        except Exception:
            return float(self.args.vehicle_direction_angle_deg)

    def sync_current_direction_angle(self) -> None:
        angle = self.current_vehicle_direction_angle_deg()
        if self.direction_mode == "reverse":
            self.reverse_vehicle_direction_angle_deg = angle
        else:
            self.forward_vehicle_direction_angle_deg = angle

    def set_target_center_offset(self, value: float) -> None:
        self.target_center_offset_var.set(f"{float(value):.0f}")
        if self.direction_mode == "reverse":
            self.reverse_target_center_offset_px = float(value)
        else:
            self.forward_target_center_offset_px = float(value)
        self.persist_current_settings()

    def adjust_target_center_offset(self, delta: float) -> None:
        self.set_target_center_offset(self.current_target_center_offset_px() + float(delta))

    def build_drive_mode_payload(self, enable: bool | None = None) -> dict[str, object]:
        self.sync_current_direction_angle()
        return {
            "enable": bool(enable) if enable is not None else True,
            "reverse": self.direction_mode == "reverse",
            "cruise_vx": self.current_cruise_vx(),
            "gear": self.args.gear,
            "low_beam": bool(self.args.low_beam),
            "vehicle_direction_angle_deg": self.current_vehicle_direction_angle_deg(),
        }

    def publish_drive_mode(self, enable: bool | None = None) -> None:
        try:
            self.mode_publisher.start()
        except Exception:
            return
        self.mode_publisher.publish(self.build_drive_mode_payload(enable=enable))
        self._last_drive_mode_publish_ts = time.monotonic()

    def refresh_camera_caps(self, show_error: bool = True) -> None:
        device = normalize_device_path(self.source_var.get())
        try:
            self.camera_caps = query_v4l2_capabilities(device)
        except Exception as exc:
            self.camera_caps = {}
            self.format_combo["values"] = []
            self.resolution_combo["values"] = []
            self.fps_combo["values"] = []
            if show_error:
                messagebox.showerror("Camera Query Error", str(exc))
            return

        format_values = list(self.camera_caps.keys())
        self.format_combo["values"] = format_values
        if self.format_var.get() not in format_values:
            self.format_var.set(format_values[0])
        self.on_format_changed()

    def on_format_changed(self) -> None:
        fmt = self.format_var.get().strip()
        resolutions = list(self.camera_caps.get(fmt, {}).keys())
        self.resolution_combo["values"] = resolutions
        if not resolutions:
            self.resolution_var.set("")
            self.fps_combo["values"] = []
            self.camera_fps_var.set("")
            return
        if self.resolution_var.get() not in resolutions:
            self.resolution_var.set(resolutions[0])
        self.on_resolution_changed()

    def on_resolution_changed(self) -> None:
        fmt = self.format_var.get().strip()
        resolution = self.resolution_var.get().strip()
        fps_values = self.camera_caps.get(fmt, {}).get(resolution, [])
        self.fps_combo["values"] = fps_values
        if not fps_values:
            self.camera_fps_var.set("")
            return
        if self.camera_fps_var.get() not in fps_values:
            self.camera_fps_var.set(fps_values[0])

    def build_runtime_args(self) -> argparse.Namespace:
        self.sync_current_direction_angle()
        args = copy.deepcopy(self.args)
        args.source = normalize_device_path(self.source_var.get().strip() or self.args.source)
        args.channel = self.channel_var.get().strip() or self.args.channel
        args.bitrate = int(self.bitrate_var.get().strip())
        args.camera_fourcc = self.format_var.get().strip() or self.args.camera_fourcc
        resolution = self.resolution_var.get().strip()
        width_text, height_text = resolution.lower().split("x", 1)
        args.camera_width = int(width_text)
        args.camera_height = int(height_text)
        args.camera_fps = int(round(float(self.camera_fps_var.get().strip())))
        args.max_fps = float(self.infer_fps_var.get().strip())
        args.cruise_vx = self.current_cruise_vx()
        args.target_center_offset_px = self.current_target_center_offset_px()
        args.vehicle_direction_angle_deg = self.current_vehicle_direction_angle_deg()
        return args

    def build_runner_command(self, args: argparse.Namespace) -> list[str]:
        runner_python = sys.executable
        command = [
            runner_python,
            str(Path(__file__).resolve().with_name("plant_row_runner.py")),
            "--model",
            str(args.model),
            "--source",
            str(args.source),
            "--classes",
            str(args.classes),
            "--target-class",
            str(args.target_class),
            "--conf-thres",
            str(args.conf_thres),
            "--iou-thres",
            str(args.iou_thres),
            "--mask-thres",
            str(args.mask_thres),
            "--center-width-ratio",
            str(args.center_width_ratio),
            "--bottom-ratio",
            str(args.bottom_ratio),
            "--max-fps",
            str(args.max_fps),
            "--cv-threads",
            str(args.cv_threads),
            "--npu-cores",
            str(args.npu_cores),
            "--camera-width",
            str(args.camera_width),
            "--camera-height",
            str(args.camera_height),
            "--camera-fps",
            str(args.camera_fps),
            "--camera-fourcc",
            str(args.camera_fourcc),
            "--flip",
            str(args.flip),
            "--period-ms",
            str(args.period_ms),
            "--interface",
            str(args.interface),
            "--channel",
            str(args.channel),
            "--bitrate",
            str(args.bitrate),
            "--gear",
            str(args.gear),
            "--cruise-vx",
            str(args.cruise_vx),
            "--max-vx",
            str(args.max_vx),
            "--max-wz",
            str(args.max_wz),
            "--steer-sign",
            str(args.steer_sign),
            "--kp-offset",
            str(args.kp_offset),
            "--kp-heading",
            str(args.kp_heading),
            "--heading-deadband-deg",
            str(args.heading_deadband_deg),
            "--max-offset-norm",
            str(args.max_offset_norm),
            "--target-center-offset-px",
            str(args.target_center_offset_px),
            "--vehicle-direction-angle-deg",
            str(args.vehicle_direction_angle_deg),
            "--control-lookahead-ratio",
            str(args.control_lookahead_ratio),
            "--control-point-near-y-ratio",
            str(args.control_point_near_y_ratio),
            "--control-point-far-y-ratio",
            str(args.control_point_far_y_ratio),
            "--control-point-angle-small-deg",
            str(args.control_point_angle_small_deg),
            "--control-point-angle-large-deg",
            str(args.control_point_angle_large_deg),
            "--crossing-reset-norm",
            str(args.crossing_reset_norm),
            "--low-pass",
            str(args.low_pass),
            "--offset-filter-alpha",
            str(args.offset_filter_alpha),
            "--heading-filter-alpha",
            str(args.heading_filter_alpha),
            "--centerline-stabilize-alpha",
            str(args.centerline_stabilize_alpha),
            "--centerline-max-jump-norm",
            str(args.centerline_max_jump_norm),
            "--forward-large-offset-norm",
            str(args.forward_large_offset_norm),
            "--forward-small-offset-norm",
            str(args.forward_small_offset_norm),
            "--forward-large-turn-boost",
            str(args.forward_large_turn_boost),
            "--forward-small-turn-scale",
            str(args.forward_small_turn_scale),
            "--forward-immediate-offset-start-norm",
            str(args.forward_immediate_offset_start_norm),
            "--forward-immediate-offset-full-norm",
            str(args.forward_immediate_offset_full_norm),
            "--forward-immediate-min-wz",
            str(args.forward_immediate_min_wz),
            "--forward-immediate-max-wz",
            str(args.forward_immediate_max_wz),
            "--forward-precenter-norm",
            str(args.forward_precenter_norm),
            "--forward-precenter-damping",
            str(args.forward_precenter_damping),
            "--forward-speed-turn-reference-vx",
            str(args.forward_speed_turn_reference_vx),
            "--forward-speed-turn-exponent",
            str(args.forward_speed_turn_exponent),
            "--forward-speed-turn-min-scale",
            str(args.forward_speed_turn_min_scale),
            "--forward-speed-turn-max-scale",
            str(args.forward_speed_turn_max_scale),
            "--forward-error-slow-vx",
            str(args.forward_error_slow_vx),
            "--forward-error-slow-offset-start-norm",
            str(args.forward_error_slow_offset_start_norm),
            "--forward-error-slow-offset-full-norm",
            str(args.forward_error_slow_offset_full_norm),
            "--forward-error-slow-heading-start-deg",
            str(args.forward_error_slow_heading_start_deg),
            "--forward-error-slow-heading-full-deg",
            str(args.forward_error_slow_heading_full_deg),
            "--forward-speed15-start-vx",
            str(args.forward_speed15_start_vx),
            "--forward-speed15-full-vx",
            str(args.forward_speed15_full_vx),
            "--forward-speed15-lookahead-y-ratio",
            str(args.forward_speed15_lookahead_y_ratio),
            "--forward-speed15-near-y-ratio",
            str(args.forward_speed15_near_y_ratio),
            "--forward-speed15-near-heading-start-deg",
            str(args.forward_speed15_near_heading_start_deg),
            "--forward-speed15-near-heading-full-deg",
            str(args.forward_speed15_near_heading_full_deg),
            "--forward-speed15-prediction-gain",
            str(args.forward_speed15_prediction_gain),
            "--forward-speed15-max-wz",
            str(args.forward_speed15_max_wz),
            "--forward-speed15-large-heading-max-wz",
            str(args.forward_speed15_large_heading_max_wz),
            "--forward-speed15-max-step",
            str(args.forward_speed15_max_step),
            "--forward-speed15-large-heading-max-step",
            str(args.forward_speed15_large_heading_max_step),
            "--forward-speed15-low-pass",
            str(args.forward_speed15_low_pass),
            "--forward-speed15-large-heading-low-pass",
            str(args.forward_speed15_large_heading_low_pass),
            "--forward-speed15-slow-scale",
            str(args.forward_speed15_slow_scale),
            "--forward-speed15-turn-start-norm",
            str(args.forward_speed15_turn_start_norm),
            "--forward-speed15-heading-start-deg",
            str(args.forward_speed15_heading_start_deg),
            "--forward-speed15-parallel-offset-start-norm",
            str(args.forward_speed15_parallel_offset_start_norm),
            "--forward-speed15-parallel-heading-max-deg",
            str(args.forward_speed15_parallel_heading_max_deg),
            "--forward-speed15-parallel-min-wz",
            str(args.forward_speed15_parallel_min_wz),
            "--forward-speed15-parallel-max-wz",
            str(args.forward_speed15_parallel_max_wz),
            "--forward-align-heading-start-deg",
            str(args.forward_align_heading_start_deg),
            "--forward-align-heading-full-deg",
            str(args.forward_align_heading_full_deg),
            "--forward-align-max-wz",
            str(args.forward_align_max_wz),
            "--forward-align-speed-scale",
            str(args.forward_align_speed_scale),
            "--forward-prediction-process-gain",
            str(args.forward_prediction_process_gain),
            "--forward-prediction-max-lead-s",
            str(args.forward_prediction_max_lead_s),
            "--forward-prediction-offset-gain",
            str(args.forward_prediction_offset_gain),
            "--forward-prediction-heading-gain",
            str(args.forward_prediction_heading_gain),
            "--forward-prediction-offset-limit-norm",
            str(args.forward_prediction_offset_limit_norm),
            "--forward-prediction-heading-limit-deg",
            str(args.forward_prediction_heading_limit_deg),
            "--forward-drift-rate-alpha",
            str(args.forward_drift_rate_alpha),
            "--forward-drift-rate-start-norm-s",
            str(args.forward_drift_rate_start_norm_s),
            "--forward-drift-lead-s",
            str(args.forward_drift_lead_s),
            "--forward-drift-offset-limit-norm",
            str(args.forward_drift_offset_limit_norm),
            "--forward-drift-counter-min-offset-norm",
            str(args.forward_drift_counter_min_offset_norm),
            "--forward-heading-drift-rate-alpha",
            str(args.forward_heading_drift_rate_alpha),
            "--forward-heading-drift-rate-start-deg-s",
            str(args.forward_heading_drift_rate_start_deg_s),
            "--forward-heading-drift-lead-s",
            str(args.forward_heading_drift_lead_s),
            "--forward-heading-drift-limit-deg",
            str(args.forward_heading_drift_limit_deg),
            "--forward-heading-counter-min-deg",
            str(args.forward_heading_counter_min_deg),
            "--forward-exit-offset-start-norm",
            str(args.forward_exit_offset_start_norm),
            "--forward-exit-heading-max-deg",
            str(args.forward_exit_heading_max_deg),
            "--forward-exit-min-wz",
            str(args.forward_exit_min_wz),
            "--forward-exit-max-wz",
            str(args.forward_exit_max_wz),
            "--forward-speed20-start-vx",
            str(args.forward_speed20_start_vx),
            "--forward-speed20-full-vx",
            str(args.forward_speed20_full_vx),
            "--forward-speed20-drift-scale",
            str(args.forward_speed20_drift_scale),
            "--forward-speed20-max-step",
            str(args.forward_speed20_max_step),
            "--forward-speed20-low-pass",
            str(args.forward_speed20_low_pass),
            "--forward-speed20-precenter-norm",
            str(args.forward_speed20_precenter_norm),
            "--forward-speed20-precenter-damping",
            str(args.forward_speed20_precenter_damping),
            "--forward-large-turn-counter-heading-start-deg",
            str(args.forward_large_turn_counter_heading_start_deg),
            "--forward-large-turn-counter-heading-scale",
            str(args.forward_large_turn_counter_heading_scale),
            "--forward-large-turn-counter-min-wz",
            str(args.forward_large_turn_counter_min_wz),
            "--forward-large-turn-counter-max-wz",
            str(args.forward_large_turn_counter_max_wz),
            "--forward-speed20-heading-start-deg",
            str(args.forward_speed20_heading_start_deg),
            "--forward-speed20-heading-full-deg",
            str(args.forward_speed20_heading_full_deg),
            "--forward-speed20-heading-wz-per-deg",
            str(args.forward_speed20_heading_wz_per_deg),
            "--forward-speed20-heading-min-wz",
            str(args.forward_speed20_heading_min_wz),
            "--forward-speed20-heading-max-wz",
            str(args.forward_speed20_heading_max_wz),
            "--forward-speed20-heading-offset-weight",
            str(args.forward_speed20_heading_offset_weight),
            "--forward-speed20-offset-start-norm",
            str(args.forward_speed20_offset_start_norm),
            "--forward-speed20-offset-full-norm",
            str(args.forward_speed20_offset_full_norm),
            "--forward-speed20-offset-max-weight",
            str(args.forward_speed20_offset_max_weight),
            "--obstacle-stop-y-start-ratio",
            str(args.obstacle_stop_y_start_ratio),
            "--obstacle-stop-y-end-ratio",
            str(args.obstacle_stop_y_end_ratio),
            "--obstacle-stop-center-width-scale",
            str(args.obstacle_stop_center_width_scale),
            "--obstacle-stop-min-fill-ratio",
            str(args.obstacle_stop_min_fill_ratio),
            "--obstacle-stop-row-hit-ratio",
            str(args.obstacle_stop_row_hit_ratio),
            "--obstacle-stop-min-samples",
            str(args.obstacle_stop_min_samples),
            "--lost-stop-frames",
            str(args.lost_stop_frames),
            "--command-timeout-s",
            str(args.command_timeout_s),
            "--max-process-s",
            str(args.max_process_s),
            "--safety-stop-offset-norm",
            str(args.safety_stop_offset_norm),
            "--safety-stop-heading-deg",
            str(args.safety_stop_heading_deg),
            "--forward-wz-sign",
            str(args.forward_wz_sign),
            "--reverse-wz-sign",
            str(args.reverse_wz_sign),
            "--reverse-turn-scale",
            str(args.reverse_turn_scale),
            "--reverse-kp-offset",
            str(args.reverse_kp_offset),
            "--reverse-kp-heading",
            str(args.reverse_kp_heading),
            "--reverse-max-wz",
            str(args.reverse_max_wz),
            "--reverse-force-turn-threshold-norm",
            str(args.reverse_force_turn_threshold_norm),
            "--reverse-force-turn-wz",
            str(args.reverse_force_turn_wz),
            "--reverse-control-lookahead-ratio",
            str(args.reverse_control_lookahead_ratio),
            "--reverse-crossing-reset-norm",
            str(args.reverse_crossing_reset_norm),
            "--reverse-side-avoid-gain",
            str(args.reverse_side_avoid_gain),
            "--reverse-side-avoid-deadband",
            str(args.reverse_side_avoid_deadband),
            "--reverse-side-avoid-max",
            str(args.reverse_side_avoid_max),
            "--reverse-near-gain",
            str(args.reverse_near_gain),
            "--reverse-near-ratio",
            str(args.reverse_near_ratio),
            "--reverse-near-max",
            str(args.reverse_near_max),
            "--reverse-heading-turn-gain",
            str(args.reverse_heading_turn_gain),
            "--startup-unlock-cycles",
            str(args.startup_unlock_cycles),
            "--ros-control",
            "--ros-publish",
            "--ros-image-topic",
            str(self.args.ros_image_topic),
            "--ros-status-topic",
            str(self.args.ros_status_topic),
            "--ros-cmd-vel-topic",
            str(self.args.ros_cmd_vel_topic),
            "--ros-drive-mode-topic",
            str(self.args.ros_drive_mode_topic),
            "--ros-preview-width",
            str(min(self.video_target_width, 800)),
            "--ros-preview-height",
            str(min(self.video_target_height, 450)),
        ]
        if args.reverse_force_turn_test:
            command.append("--reverse-force-turn-test")
        if args.require_npu:
            command.append("--require-npu")
        if args.low_beam:
            command.append("--low-beam")
        if args.no_control:
            command.append("--no-control")
        if args.forward_large_turn_counter_enable:
            command.append("--forward-large-turn-counter-enable")
        if args.no_forward_drift_correction:
            command.append("--no-forward-drift-correction")
        if args.no_obstacle_stop:
            command.append("--no-obstacle-stop")
        if args.no_latest_frame_reader:
            command.append("--no-latest-frame-reader")
        if args.debug:
            command.append("--debug")
        return command

    def build_bridge_command(self, args: argparse.Namespace) -> list[str]:
        command = [
            sys.executable,
            str(Path(__file__).resolve().with_name("fwmini_can_bridge_node.py")),
            "--interface",
            str(args.interface),
            "--channel",
            str(args.channel),
            "--bitrate",
            str(args.bitrate),
            "--period-ms",
            str(args.period_ms),
            "--gear",
            str(args.gear),
            "--startup-unlock-cycles",
            str(args.startup_unlock_cycles),
            "--cmd-timeout",
            str(args.command_timeout_s),
            "--ros-cmd-vel-topic",
            str(self.args.ros_cmd_vel_topic),
            "--ros-drive-mode-topic",
            str(self.args.ros_drive_mode_topic),
            "--ros-chassis-status-topic",
            str(self.args.ros_chassis_status_topic),
        ]
        if args.low_beam:
            command.append("--low-beam")
        return command

    def build_runner_env(self) -> dict[str, str]:
        env = os.environ.copy()
        ros_python = "/opt/ros/noetic/lib/python3/dist-packages"
        system_python = "/usr/lib/python3/dist-packages"
        conda_rknn = "/opt/miniconda3/envs/py310/lib/python3.10/site-packages"
        ros_home = "/tmp/linerun_ros_home"
        Path(ros_home).mkdir(parents=True, exist_ok=True)
        existing_pythonpath = env.get("PYTHONPATH", "")
        # Keep the current conda environment's packages first so cv2/numpy/rknnlite
        # stay version-matched under Python 3.10. ROS/system paths come after that.
        merged = [path for path in (conda_rknn, ros_python, system_python) if path]
        if existing_pythonpath:
            merged.append(existing_pythonpath)
        env["PYTHONPATH"] = ":".join(merged)
        env["ROS_HOME"] = ros_home
        return env

    def persist_current_settings(self) -> None:
        self.sync_current_direction_angle()
        config = {
            "source": normalize_device_path(self.source_var.get().strip() or self.args.source),
            "channel": self.channel_var.get().strip(),
            "bitrate": self.bitrate_var.get().strip(),
            "auto_connect_can": "true" if self.auto_connect_var.get() else "false",
            "camera_fourcc": self.format_var.get().strip(),
            "resolution": self.resolution_var.get().strip(),
            "camera_fps": self.camera_fps_var.get().strip(),
            "max_fps": self.infer_fps_var.get().strip(),
            "cruise_vx": self.cruise_vx_var.get().strip(),
            "target_center_offset_px": self.target_center_offset_var.get().strip(),
            "vehicle_direction_angle_deg": self.vehicle_direction_angle_var.get().strip(),
            "forward_target_center_offset_px": f"{float(self.forward_target_center_offset_px):.0f}",
            "reverse_target_center_offset_px": f"{float(self.reverse_target_center_offset_px):.0f}",
            "forward_vehicle_direction_angle_deg": f"{float(self.forward_vehicle_direction_angle_deg):.1f}",
            "reverse_vehicle_direction_angle_deg": f"{float(self.reverse_vehicle_direction_angle_deg):.1f}",
            "direction": self.direction_mode,
        }
        try:
            save_config(config)
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def start_worker(self) -> None:
        if not self.args.topic_control:
            if self.worker is not None and self.worker.is_alive():
                return
            try:
                self.runtime_args = self.build_runtime_args()
            except ValueError as exc:
                messagebox.showerror("Invalid Input", f"Please check camera, CAN, or speed values.\n{exc}")
                return
            if not self.runtime_args.no_control and self.auto_connect_var.get():
                try:
                    self.connect_can(show_message=False)
                except Exception as exc:
                    messagebox.showerror("CAN Error", str(exc))
                    return
            self.persist_current_settings()
            self.worker_error = None
            self.stop_event.clear()
            log_runtime("GUI local worker starting")
            with self.latest_lock:
                self.latest_status["state"] = "STARTING"
            self.clear_video_preview()
            self.worker = threading.Thread(target=self.run_loop, name="plant-row-local-runner", daemon=True)
            self.worker.start()
            return

        if self.runner_process is not None and self.runner_process.poll() is None:
            return
        if self.bridge_process is not None and self.bridge_process.poll() is None:
            return
        try:
            self.runtime_args = self.build_runtime_args()
        except ValueError as exc:
            messagebox.showerror("Invalid Input", f"Please check camera, CAN, or speed values.\n{exc}")
            return
        if not self.runtime_args.no_control and self.auto_connect_var.get():
            try:
                self.connect_can(show_message=False)
            except Exception as exc:
                messagebox.showerror("CAN Error", str(exc))
                return
        self.persist_current_settings()
        self.worker_error = None
        self.stop_event.clear()
        try:
            self.ensure_ros_master()
            self.ros_bridge.start()
            self.mode_publisher.start()
        except Exception as exc:
            messagebox.showerror("ROS Error", str(exc))
            return
        self.ros_bridge.reset()
        with self.latest_lock:
            self.latest_status["state"] = "STARTING"
        self.clear_video_preview()
        env = self.build_runner_env()
        try:
            if not self.runtime_args.no_control:
                self.bridge_process = subprocess.Popen(
                    self.build_bridge_command(self.runtime_args),
                    env=env,
                    start_new_session=True,
                )
            self.runner_process = subprocess.Popen(
                self.build_runner_command(self.runtime_args),
                env=env,
                start_new_session=True,
            )
            time.sleep(0.5)
            self.publish_drive_mode(enable=True)
        except Exception as exc:
            self._terminate_process(self.runner_process)
            self._terminate_process(self.bridge_process)
            self.runner_process = None
            self.bridge_process = None
            messagebox.showerror("Start Error", str(exc))

    def stop_worker(self) -> None:
        if self.args.topic_control:
            self.publish_drive_mode(enable=False)
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        self._terminate_process(self.runner_process)
        self._terminate_process(self.bridge_process)
        self.runner_process = None
        self.bridge_process = None
        self.worker = None
        self.ros_bridge.reset()
        with self.latest_lock:
            self.latest_status = {
                "state": "STOPPED",
                "backend": self.backend,
                "cmd_vx": "+0.000",
                "cmd_wz": "+0.00",
                "sent_vx": "+0.000",
                "sent_wz": "+0.00",
                "drive_enable": "False",
                "cmd_age": "-",
            }
        self.clear_video_preview()

    def handle_sigint(self, signum: int, frame) -> None:  # type: ignore[override]
        if self.closing:
            return
        self.closing = True
        try:
            self.on_close()
        finally:
            raise SystemExit(130)

    def clear_video_preview(self) -> None:
        self.last_frame_b64 = None
        self.last_photo = None
        self.video_label.configure(image="", text="Waiting to start video stream")

    def run_loop(self) -> None:
        args = self.runtime_args
        capture = None
        frame_reader = None
        sender = None
        try:
            with self.latest_lock:
                self.latest_status["state"] = "INIT"
            self.ensure_pipeline_ready()
            capture = runner.open_capture(args)
            self.capture = capture
            if runner.is_camera_source(str(args.source)) and not bool(getattr(args, "no_latest_frame_reader", False)):
                frame_reader = runner.LatestFrameReader(capture)
                frame_reader.start()

            body_cmd = runner.BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)
            steering_cmd = runner.SteeringCommand(gear=args.gear, speed=0.0, angle=0.0)
            io_cmd = runner.IOCommand(light_mode="free" if args.low_beam else "auto", low_beam=bool(args.low_beam))

            if not args.no_control:
                sender = runner.CommandSender(
                    interface=args.interface,
                    channel=args.channel,
                    bitrate=args.bitrate,
                    period_s=args.period_ms / 1000.0,
                    initial_state=runner.ControlState(body=body_cmd, steering=steering_cmd, io=io_cmd),
                    startup_unlock_cycles=args.startup_unlock_cycles,
                    command_timeout_s=args.command_timeout_s,
                )
                sender.start()
                sender.request_unlock()
                self.sender = sender

            min_interval = 0.0 if args.max_fps <= 0 else 1.0 / float(args.max_fps)
            next_deadline = 0.0
            last_loop_done = 0.0
            smoothed_wz = 0.0
            filtered_offset_norm = 0.0
            filtered_heading_deg = 0.0
            filtered_offset_rate_norm_s = 0.0
            filtered_heading_rate_deg_s = 0.0
            previous_heading_deg = 0.0
            stable_centerline = None
            lost_frames = 0
            previous_offset_norm = 0.0
            previous_reverse_error_norm = 0.0
            reverse_drift_streak = 0
            previous_control_ts = 0.0
            gui_preview_interval = 0.0 if args.gui_max_fps <= 0 else 1.0 / float(args.gui_max_fps)
            last_gui_preview_ts = 0.0
            last_timing_log_ts = 0.0

            while not self.stop_event.is_set():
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
                frame = runner.flip_frame(frame, args.flip)

                start_tick = time.perf_counter()
                assert self.pipeline is not None
                result = self.pipeline.process(frame)
                mask = runner.build_mask(result)
                centerline = runner.find_centerline_bottom_roi(mask, bottom_ratio=args.bottom_ratio)
                centerline = runner.stabilize_centerline(stable_centerline, centerline, mask.shape[:2], args)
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
                if process_done - last_timing_log_ts >= 1.0:
                    log_runtime(
                        "timing "
                        f"fps={1.0 / max(1e-6, process_s):.1f} "
                        f"total_ms={process_s * 1000.0:.0f} "
                        f"{timing_detail} "
                        f"age_ms={frame_age_s * 1000.0:.0f} "
                        f"cv_threads={cv2.getNumThreads()}"
                    )
                    last_timing_log_ts = process_done

                if last_loop_done > 0.0:
                    infer_fps = 1.0 / max(1e-6, process_done - last_loop_done)
                else:
                    infer_fps = 1.0 / max(1e-6, process_done - start_tick)
                if args.max_fps > 0:
                    infer_fps = min(infer_fps, float(args.max_fps))

                _, width = mask.shape[:2]
                offset_px = 0.0
                offset_norm = 0.0
                heading_deg = 0.0
                obstacle_blocked = False
                obstacle_zone = None
                target_vx = self.current_cruise_vx()
                if self.direction_mode == "reverse":
                    target_vx = -target_vx
                control_args = runner.control_args_for_direction(args, self.direction_mode == "reverse")

                control_point = runner.centerline_control_point(centerline, control_args, image_height=mask.shape[0])
                control_point = runner.adjust_control_point_for_speed15(
                    centerline,
                    control_point,
                    mask.shape[0],
                    target_vx,
                    self.direction_mode == "reverse",
                    control_args,
                )
                obstacle_blocked, obstacle_zone, _ = runner.detect_center_obstacle_stop(mask, centerline, control_args)
                if self.direction_mode == "reverse":
                    obstacle_blocked = False
                    obstacle_zone = None
                if (not process_too_slow) and control_point is not None:
                    lost_frames = 0
                    target_offset_px = self.current_target_center_offset_px()
                    target_x = runner.target_center_x(
                        width,
                        argparse.Namespace(target_center_offset_px=target_offset_px),
                    )
                    offset_px = float(control_point[0] - target_x)
                    offset_norm = offset_px / max(1.0, width * 0.5)
                    heading_deg = runner.compute_heading_deg(centerline)
                    filtered_offset_norm = runner.smooth_value(filtered_offset_norm, offset_norm, args.offset_filter_alpha)
                    filtered_heading_deg = runner.smooth_value(filtered_heading_deg, heading_deg, args.heading_filter_alpha)
                    predict_dt_s = process_done - previous_control_ts if previous_control_ts > 0.0 else max(process_s, 1e-3)
                    offset_rate_norm_s = (filtered_offset_norm - previous_offset_norm) / max(1e-3, predict_dt_s)
                    heading_rate_deg_s = (filtered_heading_deg - previous_heading_deg) / max(1e-3, predict_dt_s)
                    filtered_offset_rate_norm_s = runner.smooth_value(
                        filtered_offset_rate_norm_s,
                        offset_rate_norm_s,
                        getattr(args, "forward_drift_rate_alpha", 0.35),
                    )
                    filtered_heading_rate_deg_s = runner.smooth_value(
                        filtered_heading_rate_deg_s,
                        heading_rate_deg_s,
                        getattr(args, "forward_heading_drift_rate_alpha", 0.35),
                    )
                    crossing_reset = (
                        previous_offset_norm * filtered_offset_norm < 0.0
                        and abs(filtered_offset_norm) < float(getattr(control_args, "crossing_reset_norm", 0.10))
                    )
                    precenter_reset = (
                        self.direction_mode != "reverse"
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
                    control_args.cruise_vx = target_vx
                    control_offset_norm, control_heading_deg = runner.predict_track_state(
                        filtered_offset_norm,
                        filtered_heading_deg,
                        previous_offset_norm,
                        previous_heading_deg,
                        predict_dt_s,
                        frame_age_s,
                        process_s,
                        control_args,
                    )
                    control_offset_norm = runner.apply_centerline_drift_bias(
                        control_offset_norm,
                        filtered_offset_rate_norm_s,
                        target_vx,
                        self.direction_mode == "reverse",
                        control_args,
                    )
                    control_heading_deg = runner.apply_heading_drift_bias(
                        control_heading_deg,
                        filtered_heading_rate_deg_s,
                        target_vx,
                        self.direction_mode == "reverse",
                        control_args,
                    )
                    body_cmd, smoothed_wz = runner.compute_track_command(
                        offset_norm=control_offset_norm,
                        heading_deg=control_heading_deg,
                        cruise_vx=target_vx,
                        smoothed_wz=smoothed_wz,
                        args=control_args,
                        previous_offset_norm=previous_offset_norm,
                    )
                    if target_vx < 0.0:
                        body_cmd, smoothed_wz, previous_reverse_error_norm, reverse_drift_streak = runner.compute_simple_reverse_track_command(
                            centerline,
                            width,
                            mask.shape[0],
                            target_vx,
                            smoothed_wz,
                            previous_reverse_error_norm,
                            reverse_drift_streak,
                            argparse.Namespace(
                                target_center_offset_px=target_offset_px,
                                vehicle_direction_angle_deg=self.current_vehicle_direction_angle_deg(),
                            ),
                            control_args,
                        )
                        body_cmd.wz *= float(args.reverse_wz_sign)
                    else:
                        previous_reverse_error_norm = 0.0
                        reverse_drift_streak = 0
                    if obstacle_blocked:
                        smoothed_wz = runner.smooth_value(smoothed_wz, 0.0, 0.70)
                        body_cmd = runner.BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)
                    previous_offset_norm = filtered_offset_norm
                    previous_heading_deg = filtered_heading_deg
                    previous_control_ts = process_done
                else:
                    previous_reverse_error_norm = 0.0
                    reverse_drift_streak = 0
                    lost_frames += 1
                    smoothed_wz = runner.smooth_value(smoothed_wz, 0.0, args.low_pass)
                    filtered_offset_norm = runner.smooth_value(filtered_offset_norm, 0.0, min(args.offset_filter_alpha, 0.20))
                    filtered_heading_deg = runner.smooth_value(filtered_heading_deg, 0.0, min(args.heading_filter_alpha, 0.18))
                    filtered_offset_rate_norm_s = runner.smooth_value(filtered_offset_rate_norm_s, 0.0, 0.30)
                    filtered_heading_rate_deg_s = runner.smooth_value(filtered_heading_rate_deg_s, 0.0, 0.30)
                    if lost_frames >= args.lost_stop_frames:
                        body_cmd = runner.BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)
                    else:
                        body_cmd = runner.compute_search_command(
                            cruise_vx=target_vx,
                            smoothed_wz=smoothed_wz,
                            args=control_args,
                        )
                        if target_vx < 0.0:
                            body_cmd.wz *= float(args.reverse_wz_sign)
                if obstacle_blocked:
                    smoothed_wz = runner.smooth_value(smoothed_wz, 0.0, 0.70)
                    body_cmd = runner.BodyCommand(gear=args.gear, vx=0.0, wz=0.0, vy=0.0)

                effective_min_wz = max(
                    float(getattr(control_args, "min_effective_wz", getattr(args, "min_effective_wz", 1.20))),
                    float(getattr(args, "min_effective_wz", 1.20)),
                )
                body_cmd.wz = runner.enforce_min_effective_wz_value(body_cmd.wz, effective_min_wz)

                if sender is not None:
                    sender.update(body_cmd, steering_cmd, io_cmd)
                    feedback = sender.feedback_snapshot()
                else:
                    feedback = {}
                runtime_fb = feedback.get("_runtime", {})
                sent_wz = 0.0
                try:
                    sent_wz = runner.enforce_min_effective_wz_value(
                        float(runtime_fb.get("sent_body_wz", 0.0)),
                        effective_min_wz,
                    )
                except Exception:
                    sent_wz = 0.0

                frame_b64 = None
                now_preview = time.perf_counter()
                if gui_preview_interval <= 0.0 or (now_preview - last_gui_preview_ts) >= gui_preview_interval:
                    overlay = runner.make_overlay(
                        frame=frame,
                        mask=mask,
                        centerline=centerline,
                        offset_px=offset_px,
                        offset_norm=offset_norm,
                        heading_deg=heading_deg,
                        body_cmd=body_cmd,
                        found=centerline.found,
                        infer_fps=infer_fps,
                        target_center_offset_px=self.current_target_center_offset_px(),
                        vehicle_direction_angle_deg=self.current_vehicle_direction_angle_deg(),
                        process_ms=process_s * 1000.0,
                        frame_age_ms=frame_age_s * 1000.0,
                        timing_detail=timing_detail,
                        command_stale=process_too_slow or bool(runtime_fb.get("command_stale", False)),
                        sent_wz=sent_wz,
                        control_point=control_point,
                        obstacle_blocked=obstacle_blocked,
                        obstacle_zone=obstacle_zone,
                    )
                    preview = self.prepare_preview(
                        overlay,
                        target_width=min(self.video_target_width, int(args.gui_preview_width)),
                        target_height=min(self.video_target_height, int(args.gui_preview_height)),
                    )

                    ok, encoded = cv2.imencode(".png", preview, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise RuntimeError("failed to encode GUI frame")
                    frame_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
                    last_gui_preview_ts = now_preview

                with self.latest_lock:
                    ctrl_fb = feedback.get("ctrl_fb", {})
                    steering_fb = feedback.get("steering_ctrl_fb", {})
                    io_fb = feedback.get("io_fb", {})
                    runtime_fb = feedback.get("_runtime", {})
                    if frame_b64 is not None:
                        self.last_frame_b64 = frame_b64
                    command_stale = process_too_slow or bool(runtime_fb.get("command_stale", False))
                    self.latest_status = {
                        "state": "STALE" if command_stale else ("TRACK" if centerline.found else "LOST"),
                        "backend": self.backend,
                        "fps": f"{infer_fps:.1f}",
                        "offset_px": f"{offset_px:+.1f}",
                        "offset_norm": f"{offset_norm:+.3f}",
                        "heading_deg": f"{heading_deg:+.2f}",
                        "cmd_vx": f"{body_cmd.vx:+.3f}",
                        "cmd_wz": f"{body_cmd.wz:+.2f}",
                        "sent_vx": f"{float(runtime_fb.get('sent_body_vx', 0.0)):+.3f}",
                        "sent_wz": f"{float(runtime_fb.get('sent_body_wz', 0.0)):+.2f}",
                        "fb_gear": str(ctrl_fb.get("gear", "-")),
                        "fb_steer_gear": str(steering_fb.get("gear", "-")),
                        "fb_vx": str(ctrl_fb.get("vx_mps", "-")),
                        "fb_wz": str(ctrl_fb.get("wz_dps", "-")),
                        "fb_unlock": str(io_fb.get("unlock_ok", "-")),
                        "fb_charger": str(io_fb.get("manual_charger", "-")),
                        "waiting_unlock": str(runtime_fb.get("waiting_unlock", "-")),
                        "gear_sync_wait": str(runtime_fb.get("gear_sync_wait", "-")),
                        "gear_sync_count": str(runtime_fb.get("gear_sync_count", "-")),
                        "unlock_fallback": str(runtime_fb.get("unlock_fallback", "-")),
                        "unlock_wait_s": f"{float(runtime_fb.get('unlock_wait_s', 0.0)):.2f}",
                        "fb_estop": str(io_fb.get("estop", "-")),
                        "fb_remote": str(io_fb.get("remote_control", "-")),
                        "drive_enable": "True",
                        "cmd_age": f"{float(runtime_fb.get('command_age_s', 0.0)):.2f}",
                        "lost_frames": str(lost_frames),
                        "process_ms": f"{process_s * 1000.0:.0f}",
                        "frame_age_ms": f"{frame_age_s * 1000.0:.0f}",
                        "command_stale": str(command_stale),
                    }
                    self.latest_status["summary"] = self.build_summary_text(self.latest_status)
                last_loop_done = time.perf_counter()
                if min_interval > 0.0:
                    now = time.perf_counter()
                    if now - next_deadline > min_interval:
                        next_deadline = now
        except BaseException as exc:  # noqa: BLE001
            log_runtime(f"GUI run_loop error: {exc!r}")
            self.worker_error = str(exc)
        finally:
            if frame_reader is not None:
                frame_reader.stop()
            if capture is not None:
                capture.release()
            self.capture = None
            if sender is not None:
                try:
                    sender.stop()
                except Exception as exc:  # noqa: BLE001
                    self.worker_error = str(exc)
            self.sender = None
            log_runtime("GUI run_loop stopped")
            with self.latest_lock:
                if self.latest_status.get("state") != "ERROR":
                    self.latest_status["state"] = "STOPPED"
            self.last_frame_b64 = None

    def prepare_preview(self, frame: cv2.typing.MatLike, target_width: int, target_height: int) -> cv2.typing.MatLike:
        h, w = frame.shape[:2]
        scale = min(target_width / float(w), target_height / float(h))
        scale = max(scale, 1e-6)
        resized_w = max(1, int(w * scale))
        resized_h = max(1, int(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(frame, (resized_w, resized_h), interpolation=interpolation)

    def build_diag_text(self, status: dict[str, str]) -> str:
        if self.bridge_process is not None and self.bridge_process.poll() is not None:
            return "CAN bridge exited"
        if self.runner_process is not None and self.runner_process.poll() is not None:
            return "Runner exited"
        if status.get("fb_estop") == "True":
            return "E-stop active"
        if status.get("fb_remote") == "True":
            return "Remote control active"
        if status.get("fb_charger") == "True":
            return "Manual charger active"
        if status.get("drive_enable") == "False":
            return "Drive disabled"
        if status.get("gear_sync_wait") == "True":
            body = status.get("fb_gear", "-")
            steer = status.get("fb_steer_gear", "-")
            count = status.get("gear_sync_count", "0")
            return f"Sync gear b={body} s={steer} n={count}"
        if self.args.topic_control:
            cmd_age = status.get("cmd_age", "-")
            if cmd_age in {"-", "inf"}:
                return "No cmd_vel"
            try:
                if float(cmd_age) > 0.8:
                    return "cmd_vel timeout"
            except Exception:
                pass
        if status.get("unlock_fallback") == "True":
            return "Unlock fallback, sending"
        if status.get("waiting_unlock") == "True":
            wait_s = status.get("unlock_wait_s", "-")
            return f"Unlocking {wait_s}s"
        sent_vx = status.get("sent_vx", "+0.000")
        try:
            if abs(float(sent_vx)) > 0.005:
                return "Sending to chassis"
        except Exception:
            pass
        return "Tracking, zero output"

    def build_summary_text(self, status: dict[str, str]) -> str:
        return (
            f"b={status.get('fb_gear', '-')} s={status.get('fb_steer_gear', '-')} "
            f"sent={status.get('sent_vx', '+0.000')}/{status.get('sent_wz', '+0.00')} "
            f"fb={status.get('fb_vx', '-')} unlock={status.get('fb_unlock', '-')} "
            f"rmt={status.get('fb_remote', '-')} chg={status.get('fb_charger', '-')}"
        )

    def refresh_ui(self) -> None:
        if self.worker_error:
            with self.latest_lock:
                self.latest_status["state"] = "ERROR"
            messagebox.showerror("Runtime Error", self.worker_error)
            self.worker_error = None
            self.stop_worker()

        frame_b64_ros, status_ros, last_frame_ts = self.ros_bridge.snapshot()
        use_ros_frame = self.runner_process is not None and self.runner_process.poll() is None
        if use_ros_frame and frame_b64_ros is not None:
            self.last_frame_b64 = frame_b64_ros
        if use_ros_frame and status_ros:
            with self.latest_lock:
                self.latest_status.update(status_ros)
        elif self.runner_process is not None and self.runner_process.poll() is not None:
            with self.latest_lock:
                self.latest_status["state"] = "STOPPED"

        with self.latest_lock:
            frame_b64 = self.last_frame_b64
            status = dict(self.latest_status)

        if frame_b64 is not None:
            self.last_photo = tk.PhotoImage(data=frame_b64)
            self.video_label.configure(image=self.last_photo, text="")
        elif (self.runner_process is None or self.runner_process.poll() is not None) and (
            self.worker is None or not self.worker.is_alive()
        ):
            self.video_label.configure(image="", text="Waiting to start video stream")

        if (
            use_ros_frame
            and
            frame_b64 is None
            and not status_ros
            and last_frame_ts > 0.0
            and (time.monotonic() - last_frame_ts) > 3.0
            and self.runner_process is not None
        ):
            status["state"] = "WAITING"

        if self.runner_process is not None and self.runner_process.poll() is None:
            now = time.monotonic()
            if now - self._last_drive_mode_publish_ts > 0.5:
                self.publish_drive_mode(enable=True)

        status["summary"] = self.build_summary_text(status)
        status["diag"] = self.build_diag_text(status)

        for key, label in self.info_labels.items():
            label.configure(text=status.get(key, ""))

        self.root.after(40, self.refresh_ui)

    def on_close(self) -> None:
        if self.closing:
            pass
        else:
            self.closing = True
        try:
            self.persist_current_settings()
        except Exception:
            pass
        self.stop_worker()
        try:
            self.root.quit()
        except Exception:
            pass
        self._terminate_process(self.roscore_process)
        self.roscore_process = None
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    args = parse_args()
    app = PlantRowGUI(args)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
