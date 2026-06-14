"""Shared runtime settings for FaceLocking scripts."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

DEFAULT_CONFIG: Dict[str, Any] = {
    "camera_index": 0,
    "camera_backend": "dshow",
    "camera_name": "",
    "mqtt_broker_lan_ip": "127.0.0.1",
    "mqtt_network_interface": "Ethernet",
    "mqtt_port": 1883,
    "mqtt_websocket_port": 9001,
    "mqtt_movement_topic": "bankai/sambonzakura/movement",
    "mqtt_status_topic": "bankai/sambonzakura/status",
    "dashboard_host": "127.0.0.1",
    "dashboard_port": 8765,
}


def get_dashboard_host() -> str:
    return str(load_config().get("dashboard_host", DEFAULT_CONFIG["dashboard_host"]))


def get_dashboard_port() -> int:
    return int(load_config().get("dashboard_port", DEFAULT_CONFIG["dashboard_port"]))


_DEFAULT_PERFORMANCE: Dict[str, Any] = {
    "max_faces": 2,
    "detect_scale": 0.85,
    "embed_interval_frames": 2,
    "show_thumbnails": False,
    "onnx_provider": "auto",
    "haar_scale_factor": 1.15,
    "haar_min_neighbors": 4,
}


def get_performance_config() -> Dict[str, Any]:
    cfg = load_config()
    perf = cfg.get("performance", {})
    if not isinstance(perf, dict):
        perf = {}
    return {**_DEFAULT_PERFORMANCE, **perf}


def detect_interface_ipv4(interface_alias: str) -> Optional[str]:
    """Return DHCP IPv4 for a Windows adapter (skips APIPA 169.254.x.x)."""
    alias = str(interface_alias or "").strip()
    if not alias:
        return None
    ps = (
        f"$ip = Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias '{alias}' -ErrorAction SilentlyContinue | "
        "Where-Object { $_.IPAddress -notlike '169.254*' } | Select-Object -First 1 -ExpandProperty IPAddress; "
        "if ($ip) { Write-Output $ip }"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=8,
        ).strip()
        return out or None
    except Exception:
        return None


def get_mqtt_broker_lan_ip() -> str:
    cfg = load_config()
    prefer = str(cfg.get("mqtt_network_interface", "") or "").strip()
    if prefer:
        detected = detect_interface_ipv4(prefer)
        if detected:
            return detected
    return str(cfg.get("mqtt_broker_lan_ip", DEFAULT_CONFIG["mqtt_broker_lan_ip"]))


def get_ui_config() -> Dict[str, Any]:
    defaults = {
        "bbox_smooth_alpha": 0.18,
        "kps_smooth_alpha": 0.22,
        "display_smooth_alpha": 0.14,
        "embedding_smooth_window": 8,
        "label_smooth_window": 12,
        "track_match_max_px": 140,
        "track_max_missed_frames": 12,
        "track_persist_max_missed_frames": 36,
        "locked_reacquire_delay_frames": 4,
        "locked_roi_pad_x": 0.90,
        "locked_roi_pad_y": 0.55,
        "locked_roi_shift_factor": 0.35,
        "evidence_snapshot_frames": 10,
    }
    cfg = load_config()
    ui = cfg.get("ui", {})
    if not isinstance(ui, dict):
        ui = {}
    return {**defaults, **ui}


def get_mqtt_port() -> int:
    return int(load_config().get("mqtt_port", DEFAULT_CONFIG["mqtt_port"]))


def get_mqtt_websocket_port() -> int:
    return int(load_config().get("mqtt_websocket_port", DEFAULT_CONFIG["mqtt_websocket_port"]))


def get_mqtt_movement_topic() -> str:
    return str(load_config().get("mqtt_movement_topic", DEFAULT_CONFIG["mqtt_movement_topic"]))


def get_mqtt_status_topic() -> str:
    return str(load_config().get("mqtt_status_topic", DEFAULT_CONFIG["mqtt_status_topic"]))


_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "face_locking.json"

_DEFAULT_TRACKING: Dict[str, Any] = {
    "deadzone_px": 42.0,
    "center_exit_hysteresis_px": 28.0,
    "error_smooth_alpha": 0.32,
    "command_confirm_frames": 2,
    "loss_hold_sec": 0.08,
    "search_delay_sec": 0.08,
    "search_chase_sec": 0.0,
    "stop_hold_frames": 18,
    "centering_lock_frames": 12,
    "centering_error_alpha": 0.25,
    "centering_confirm_frames": 3,
    "centering_soft_zone_px": 55.0,
    "centering_slow_zone_px": 95.0,
    "tracking_soft_zone_px": 62.0,
    "slow_pulse_interval_frames": 3,
    "lock_timeout_sec": 0.0,
    "mqtt_keepalive_sec": 0.28,
    "mqtt_min_interval": 0.12,
    "mqtt_centering_min_interval": 0.15,
    "mqtt_search_keepalive_sec": 1.0,
    "mqtt_search_min_interval": 0.25,
}


def get_tracking_config() -> Dict[str, Any]:
    cfg = load_config()
    tracking = cfg.get("tracking", {})
    if not isinstance(tracking, dict):
        tracking = {}
    return {**_DEFAULT_TRACKING, **tracking}


def get_camera_size() -> Tuple[int, int]:
    cfg = load_config()
    return int(cfg.get("camera_width", 640)), int(cfg.get("camera_height", 480))


_BACKEND_MAP = {
    "default": None,
    "dshow": getattr(cv2, "CAP_DSHOW", None),
    "msmf": getattr(cv2, "CAP_MSMF", None),
}


def load_config() -> Dict[str, Any]:
    if not _CONFIG_PATH.exists():
        return dict(DEFAULT_CONFIG)
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return dict(DEFAULT_CONFIG)
        return {**DEFAULT_CONFIG, **data}
    except Exception:
        return dict(DEFAULT_CONFIG)


def get_camera_index() -> int:
    return int(load_config().get("camera_index", DEFAULT_CONFIG["camera_index"]))


def get_camera_name() -> str:
    return str(load_config().get("camera_name", "") or "").strip()


def _backend_candidates() -> List[Tuple[str, Optional[int]]]:
    cfg = load_config()
    preferred = str(cfg.get("camera_backend", "dshow")).lower()
    ordered_names = [preferred, "dshow", "msmf", "default"]
    seen = set()
    apis: List[Tuple[str, Optional[int]]] = []
    for name in ordered_names:
        if name in seen:
            continue
        seen.add(name)
        api = _BACKEND_MAP.get(name)
        if name != "default" and api is None:
            continue
        apis.append((name, api))
    return apis


def _name_open_candidates(camera_name: str) -> List[str]:
    if not camera_name:
        return []
    return [
        camera_name,
        f"video={camera_name}",
    ]


def _try_open_cap(source: Any, api: Optional[int], warmup_s: float = 0.35):
    cap = cv2.VideoCapture(source, api) if api is not None else cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    time.sleep(warmup_s)
    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None
    return cap


def _windows_camera_status() -> List[str]:
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-PnpDevice -Class Camera -ErrorAction SilentlyContinue | "
            "Select-Object Status,FriendlyName | Format-Table -HideTableHeaders",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=8)
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return lines
    except Exception:
        return []


def probe_cameras(max_index: int = 6) -> List[str]:
    """Return human-readable descriptions of working camera open methods."""
    working: List[str] = []
    camera_name = get_camera_name()
    for label in _name_open_candidates(camera_name):
        for backend_name, api in _backend_candidates():
            if backend_name != "dshow":
                continue
            cap = _try_open_cap(label, api, warmup_s=0.2)
            if cap is not None:
                working.append(f"name '{label}' ({backend_name})")
                cap.release()

    for idx in range(max_index):
        for backend_name, api in _backend_candidates():
            cap = _try_open_cap(idx, api, warmup_s=0.2)
            if cap is not None:
                working.append(f"index {idx} ({backend_name})")
                cap.release()
    return working


def open_camera(index: Optional[int] = None):
    """
    Open the configured camera.
    Tries camera_name first (useful after USB hub moves), then camera_index.
    """
    cfg = load_config()
    camera_index = int(index if index is not None else cfg.get("camera_index", 0))
    camera_name = str(cfg.get("camera_name", "") or "").strip()

    for label in _name_open_candidates(camera_name):
        for backend_name, api in _backend_candidates():
            if backend_name != "dshow":
                continue
            cap = _try_open_cap(label, api)
            if cap is not None:
                print(f"[camera] Opened by name '{label}' via {backend_name}")
                return cap

    for backend_name, api in _backend_candidates():
        cap = _try_open_cap(camera_index, api)
        if cap is not None:
            print(f"[camera] Opened index {camera_index} via {backend_name}")
            return cap

    return None


def camera_open_error_message(index: int) -> str:
    working = probe_cameras()
    pnp_lines = _windows_camera_status()
    lines = [
        f"Could not open camera index {index}.",
        f"Config file: {_CONFIG_PATH}",
        "Edit config/face_locking.json:",
        '  "camera_index": 0',
        '  "camera_name": "Wed Camera"',
        "",
        "USB dongle/hub troubleshooting:",
        "  1. Plug the camera directly into the PC first (not the dongle) and test again.",
        "  2. If you must use a dongle, use a POWERED USB 3.0 hub.",
        "  3. Close Teams/Zoom/browser tabs that may be using the camera.",
        "  4. Unplug camera + dongle, wait 10 seconds, plug dongle into PC, then camera into dongle.",
        "  5. In Windows Device Manager, check 'Cameras' -> Wed Camera is not yellow/warning.",
        "  6. Run: powershell -ExecutionPolicy Bypass -File scripts\\reset_camera_device.ps1",
    ]
    if pnp_lines:
        lines.append("")
        lines.append("Windows camera devices:")
        lines.extend(f"  {line}" for line in pnp_lines)
    if working:
        lines.append("")
        lines.append("Working cameras detected right now:")
        for item in working:
            lines.append(f"  - {item}")
    else:
        lines.append("")
        lines.append(
            "No working camera detected. This is usually a USB power/driver issue, "
            "not a Python config issue."
        )
    return "\n".join(lines)
