# Speaker Locking

Face recognition and pan-tilt tracking for a single locked speaker. The system recognizes enrolled faces, locks onto one person, keeps them centered in frame, and drives an ESP8266 pan servo over MQTT. When the locked face is lost, the motor sweeps continuously left–right until the speaker is found again.

## What it does

- **Enroll** speakers with ArcFace embeddings stored in a local database
- **Recognize** multiple faces in real time (Haar + MediaPipe 5-point + ONNX)
- **Lock** one speaker and track only that person (`l` key)
- **Center** the locked face smoothly with proportional pan commands
- **Search** with a full 0°↔180° servo sweep when the face leaves the frame
- **Dashboard** live status over MQTT WebSockets (movement, phase, FPS, alignment)

## Architecture

```mermaid
flowchart LR
    CAM[USB Camera] --> PY[recognize_mqtt.py]
    PY --> MQTT[(Mosquitto)]
    MQTT --> ESP[ESP8266 + Pan Servo]
    MQTT --> DASH[Dashboard HTTP]
    DB[(face_db.npz)] --> PY
```

| Component | Role |
|-----------|------|
| `recognize_mqtt.py` | Detect, recognize, lock, compute pan error, publish MQTT |
| Mosquitto (PC) | Broker on LAN `1883` (devices) + WebSocket `9001` (dashboard) |
| `face_tracker_servo.ino` | Subscribes to movement commands, drives servo |
| `dashboard/index.html` | Live tracking UI served over HTTP |

## Project structure

```text
speaker_locking/
├── addons/mqtt_servo_tracking/
│   ├── recognize_mqtt.py          # Main tracking + MQTT publisher
│   └── esp8266/
│       └── face_tracker_servo/    # ESP8266 firmware
├── config/
│   └── face_locking.json          # Camera, MQTT, tracking tuning
├── dashboard/
│   └── index.html                 # Live status dashboard
├── data/db/
│   └── face_db.npz                # Enrolled speaker embeddings (created by enroll)
├── models/
│   ├── embedder_arcface.onnx      # ArcFace ONNX model (required)
│   └── face_landmarker.task       # MediaPipe landmarker (required)
├── scripts/                       # PowerShell helpers (broker, tracking, flash, …)
└── src/                           # Core pipeline (enroll, embed, camera, config)
```

## Prerequisites

- **Windows 10/11** (scripts are PowerShell-based)
- **Python 3.10+**
- **USB webcam**
- **Mosquitto** installed at `C:\Program Files\mosquitto\`
- **ESP8266** (e.g. NodeMCU) + pan servo — optional for motor control, tracking still runs without it
- **Arduino CLI** — only needed to flash the ESP8266
- ONNX models in `models/` (see [Setup](#setup))

## Setup

### 1. Clone and create the virtual environment

```powershell
git clone https://github.com/cal250/speaker_locking.git
cd speaker_locking

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Add required models

Place these files in `models/`:

| File | Purpose |
|------|---------|
| `embedder_arcface.onnx` | Face embedding (~170 MB) |
| `face_landmarker.task` | MediaPipe 5-point landmarks |

Validate the install:

```powershell
python scripts\validate_setup.py
```

Fix any `FAIL` lines before continuing (missing models, broker, or database).

### 3. Enroll the speaker

Interactive enrollment from the webcam (capture 15+ samples, press `s` to save):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_enroll.ps1
```

Or enroll from a folder of photos:

```powershell
python scripts\enroll_from_folder.py --name SpeakerName --images path\to\photos
```

Embeddings are saved to `data/db/face_db.npz`.

### 4. Configure network and MQTT

The ESP8266 reaches the broker via your **PC LAN IP**, not `127.0.0.1`.

Sync Ethernet IP into config and firmware:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\sync_network_config.ps1
```

Edit `config/face_locking.json` if needed (`mqtt_broker_lan_ip`, `camera_index`, tracking tuning).

### 5. Configure and flash the ESP8266

1. Open `addons/mqtt_servo_tracking/esp8266/face_tracker_servo/face_tracker_servo.ino`
2. Set Wi-Fi credentials:

   ```cpp
   const char* WIFI_SSID = "your-wifi";
   const char* WIFI_PASSWORD = "your-password";
   ```

3. Confirm `MQTT_SERVER` matches your PC LAN IP (updated by `sync_network_config.ps1`)
4. Flash:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\flash_esp8266.ps1 -Port COM5
   ```

Replace `COM5` with your ESP serial port.

## Running (recommended order)

Open **three terminals** from the repo root.

### Terminal 1 — MQTT broker (LAN-accessible)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_broker.ps1
```

Confirm you see `0.0.0.0:1883 LISTENING`. If only `127.0.0.1:1883` appears, the ESP cannot connect — run as Administrator or use:

```powershell
powershell -ExecutionPolicy Bypass -File config\setup_mosquitto.ps1
```

### Terminal 2 — Dashboard

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1
```

Open in a browser: **http://127.0.0.1:8765/**

The dashboard connects to MQTT WebSocket `ws://<broker>:9001`.

### Terminal 3 — Face tracking

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_tracking.ps1
```

Optional camera index:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_tracking.ps1 -CameraIndex 1
```

## Using the tracker

1. Wait until faces appear in the camera window.
2. Use **← / →** (or `a` / `f`) to select a recognized face.
3. Press **`l`** to lock onto that speaker.
4. The pan servo follows and centers the locked face.
5. If the face leaves the frame, the servo **sweeps 0°↔180°** until reacquired.
6. Press **`l`** again to unlock.

### Keyboard controls

| Key | Action |
|-----|--------|
| `l` | Lock / unlock selected face |
| `←` `→` / `a` `f` | Select face (when not locked) |
| `+` / `-` | Raise / lower recognition threshold |
| `r` | Reload `face_db.npz` |
| `d` | Toggle debug overlay |
| `q` | Quit |

### Tracking phases

| Phase | Behavior |
|-------|----------|
| **CENTERING** | Gentle proportional pan toward screen center |
| **TRACKING** | Fine follow with soft deadzone |
| **LOCATING / SEARCH** | Face lost → brief pause → continuous corner-to-corner sweep |

## MQTT topics

| Topic | Payload | Used by |
|-------|---------|---------|
| `bankai/sambonzakura/movement` | `LEFT` `RIGHT` `CENTER` `SEARCH` `IDLE` | Python → ESP8266 |
| `bankai/sambonzakura/status` | JSON status | Python → Dashboard |

Movement commands:

- **`CENTER`** — stop panning, hold current angle (does not snap to 90°)
- **`SEARCH`** — autonomous full-range sweep until a new command arrives
- **`LEFT` / `RIGHT`** — step pan for tracking

## Configuration

Main config file: `config/face_locking.json`

| Section | Examples |
|---------|----------|
| `camera_index`, `camera_width` | Webcam selection and resolution |
| `mqtt_broker_lan_ip` | PC IP the ESP must reach |
| `tracking.deadzone_px` | Face considered centered within this pixel band |
| `tracking.stop_hold_frames` | Pause after search reacquire before centering |
| `tracking.loss_hold_sec` | Brief settle before search sweep starts |
| `performance.detect_scale` | Lower = faster detection, less precise |
| `performance.onnx_provider` | `auto`, `cpu`, `cuda`, `dml` |

After changing the LAN IP, run `scripts\sync_network_config.ps1` and re-flash the ESP.

## Recognition threshold

Matching uses **cosine distance** (`dist_thresh`, default `0.40`):

- **Lower** threshold (press `-`) → stricter, fewer false matches
- **Higher** threshold (press `+`) → more lenient, easier recognition

A face is accepted when `distance ≤ threshold` (equivalently `similarity ≥ 1 - threshold`).

## Troubleshooting

| Problem | Fix |
|---------|-----|
| ESP `MQTT Failed, rc=-2` | Broker is localhost-only. Run `scripts\start_broker.ps1`; confirm `0.0.0.0:1883` |
| Motor does not move on search | Re-flash ESP after firmware changes; confirm `SEARCH` on serial monitor |
| Motor snaps to 90° | Flash latest firmware (`CENTER` = hold, not home) |
| No faces recognized | Run enroll; lower threshold with `-`; add more enrollment samples |
| Dashboard offline | Start broker with WebSocket on port `9001`; check firewall |
| Wrong camera | Set `camera_index` in `config/face_locking.json` or `-CameraIndex N` |
| Slow FPS | Lower `performance.detect_scale`; use `onnx_provider: dml` or `cuda` if available |

Run diagnostics anytime:

```powershell
python scripts\validate_setup.py
```

## License

See repository for license details. Models and third-party dependencies (OpenCV, MediaPipe, ONNX Runtime, Mosquitto, PubSubClient) are subject to their own licenses.
