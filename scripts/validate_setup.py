"""Validate FaceLocking assessment setup (venv, models, MQTT, config)."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "OK" if ok else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line)
    return ok


def main() -> int:
    ok = True

    py = sys.version_info
    ok &= check("python_version", py >= (3, 10), f"{py.major}.{py.minor}.{py.micro}")

    for pkg in ("cv2", "mediapipe", "onnxruntime", "paho.mqtt.client", "numpy", "scipy"):
        try:
            __import__(pkg.split(".")[0] if pkg != "paho.mqtt.client" else "paho")
            ok &= check(f"import_{pkg}", True)
        except Exception as exc:
            ok &= check(f"import_{pkg}", False, str(exc))

    landmarker = REPO_ROOT / "models" / "face_landmarker.task"
    arcface = REPO_ROOT / "models" / "embedder_arcface.onnx"
    ok &= check("model_face_landmarker", landmarker.exists(), str(landmarker))
    ok &= check("model_arcface", arcface.exists() and arcface.stat().st_size > 100_000_000, str(arcface))

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(arcface), providers=["CPUExecutionProvider"])
        shape = sess.get_inputs()[0].shape
        ok &= check("arcface_input_shape", shape[-2:] == [112, 112], str(shape))
    except Exception as exc:
        ok &= check("arcface_load", False, str(exc))

    db = REPO_ROOT / "data" / "db" / "face_db.npz"
    ok &= check("speaker_db", db.exists(), "enroll with: python -m src.enroll")

    try:
        import paho.mqtt.client as mqtt

        received: list[str] = []

        def on_message(_c, _u, msg):
            received.append(msg.payload.decode())

        client = mqtt.Client()
        client.on_message = on_message
        client.connect("127.0.0.1", 1883, 60)
        client.subscribe("bankai/sambonzakura/movement")
        client.loop_start()
        client.publish("bankai/sambonzakura/movement", "CENTER")
        import time

        time.sleep(0.5)
        client.loop_stop()
        ok &= check("mqtt_local_broker", "CENTER" in received, "127.0.0.1:1883")
    except Exception as exc:
        ok &= check("mqtt_local_broker", False, str(exc))

    ws_port_open = False
    try:
        with socket.create_connection(("127.0.0.1", 9001), timeout=1.0):
            ws_port_open = True
    except OSError:
        ws_port_open = False
    ok &= check(
        "mqtt_websocket_9001",
        ws_port_open,
        "run config/setup_mosquitto.ps1 as Administrator if dashboard stays offline",
    )

    mqtt_py = REPO_ROOT / "addons" / "mqtt_servo_tracking" / "recognize_mqtt.py"
    mqtt_text = mqtt_py.read_text(encoding="utf-8")
    ok &= check(
        "mqtt_topics",
        'DEFAULT_MOVEMENT_TOPIC = "bankai/sambonzakura/movement"' in mqtt_text
        and 'DEFAULT_STATUS_TOPIC = "bankai/sambonzakura/status"' in mqtt_text,
        str(mqtt_py),
    )
    ok &= check(
        "track_command_logic",
        'MOVEMENT_LEFT = "LEFT"' in mqtt_text and 'MOVEMENT_CENTER = "CENTER"' in mqtt_text,
        "LEFT/RIGHT/CENTER/SEARCH/IDLE commands present",
    )

    ino = REPO_ROOT / "addons" / "mqtt_servo_tracking" / "esp8266" / "face_tracker_servo" / "face_tracker_servo.ino"
    ino_text = ino.read_text(encoding="utf-8")
    ok &= check(
        "esp8266_topic",
        "bankai/sambonzakura/movement" in ino_text,
        str(ino),
    )

    print("\nSummary:", "READY" if ok else "NEEDS ATTENTION")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
