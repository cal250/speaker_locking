"""Non-interactive integration checks (no camera required)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import importlib.util
import paho.mqtt.client as mqtt

_spec = importlib.util.spec_from_file_location(
    "recognize_mqtt",
    REPO_ROOT / "addons" / "mqtt_servo_tracking" / "recognize_mqtt.py",
)
_rmq = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
sys.modules[_spec.name] = _rmq
_spec.loader.exec_module(_rmq)

DEFAULT_MOVEMENT_TOPIC = _rmq.DEFAULT_MOVEMENT_TOPIC
DEFAULT_STATUS_TOPIC = _rmq.DEFAULT_STATUS_TOPIC
MqttMovementPublisher = _rmq.MqttMovementPublisher
MOVEMENT_CENTER = _rmq.MOVEMENT_CENTER
MOVEMENT_LEFT = _rmq.MOVEMENT_LEFT
MOVEMENT_SEARCH = _rmq.MOVEMENT_SEARCH
build_dashboard_status = _rmq.build_dashboard_status
command_from_error_with_hysteresis = _rmq.command_from_error_with_hysteresis


def main() -> int:
    ok = True
    received_movement: list[str] = []
    received_status: list[dict] = []

    def on_message(_c, _u, msg):
        payload = msg.payload.decode()
        if msg.topic == DEFAULT_MOVEMENT_TOPIC:
            received_movement.append(payload)
        elif msg.topic == DEFAULT_STATUS_TOPIC:
            received_status.append(json.loads(payload))

    sub = mqtt.Client()
    sub.on_message = on_message
    sub.connect("127.0.0.1", 1883, 60)
    sub.subscribe([(DEFAULT_MOVEMENT_TOPIC, 0), (DEFAULT_STATUS_TOPIC, 0)])
    sub.loop_start()
    time.sleep(0.2)

    pub = MqttMovementPublisher(
        broker_host="127.0.0.1",
        broker_port=1883,
        topic=DEFAULT_MOVEMENT_TOPIC,
        status_topic=DEFAULT_STATUS_TOPIC,
        client_id=f"integration-test-{int(time.time())}",
        min_publish_interval=0.0,
        status_min_publish_interval=0.0,
    )
    for _ in range(50):
        if pub.connected:
            break
        time.sleep(0.1)
    if not pub.connected:
        print("integration_test: FAIL - MQTT publisher did not connect")
        return 1

    pub.publish(MOVEMENT_LEFT, force=True)
    pub.publish_status(
        build_dashboard_status(
            movement_command=MOVEMENT_LEFT,
            movement_error_x=-95.0,
            face_lock=None,
            faces_count=2,
            locked_face_found=False,
            fps=20.0,
            threshold=0.4,
            provider_name="CPU",
        )
    )
    pub.publish(MOVEMENT_SEARCH, force=True)
    pub.publish(MOVEMENT_CENTER, force=True)
    pub.close()
    time.sleep(0.5)
    sub.loop_stop()

    ok &= "LEFT" in received_movement
    ok &= "SEARCH" in received_movement
    ok &= "CENTER" in received_movement
    ok &= any(s.get("movement") == "LEFT" for s in received_status)
    print("mqtt_movement_received:", received_movement)
    print("mqtt_status_received:", [s.get("movement") for s in received_status])

    left = command_from_error_with_hysteresis(-150, 80, 30, MOVEMENT_CENTER)
    search_path = command_from_error_with_hysteresis(0, 80, 30, MOVEMENT_SEARCH)
    print("track_left:", left, "track_search_hold:", search_path)
    ok &= left == "LEFT"

    print("integration_test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
