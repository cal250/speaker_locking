# src/recognize.py
"""
Multi-face recognition (CPU-friendly) using your now-stable pipeline:
Haar (multi-face) -> FaceMesh 5pt (per-face ROI) -> align_face_5pt (112x112)
-> ArcFace ONNX embedding -> cosine distance to DB -> label each face.
Run:
python addons/mqtt_servo_tracking/recognize_mqtt.py
Keys:
q : quit
r : reload DB from disk (data/db/face_db.npz)
+/- : adjust threshold (distance) live
d : toggle debug overlay
Notes:
- We run FaceMesh on EACH Haar face ROI (not the full frame). This avoids the
"FaceMesh points not consistent with Haar box" problem and enables multi-face.
- DB is expected from enroll: data/db/face_db.npz (name -> embedding vector)
- Distance definition: cosine_distance = 1 - cosine_similarity.
Since embeddings are L2-normalized, cosine_similarity = dot(a,b).
"""
from __future__ import annotations
import argparse
import json
import time
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except Exception as e:
    mp = None
    _MP_IMPORT_ERROR = e

# Reuse your known-good alignment method
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evidence_logger import EvidenceLogger
from src.recognize_ui import TEXT, draw_face_annotation, draw_mqtt_hud, draw_text_with_shadow
from src.config import (
    camera_open_error_message,
    detect_interface_ipv4,
    get_camera_index,
    get_camera_size,
    get_mqtt_broker_lan_ip,
    get_mqtt_movement_topic,
    get_mqtt_status_topic,
    get_performance_config,
    get_tracking_config,
    get_ui_config,
    load_config,
    open_camera,
)
from src.face_track import (
    FaceDet,
    FaceTrackStabilizer,
    StableFaceTrack,
    eye_center,
    face_det_from_kps,
    locked_roi_bounds,
    locked_roi_shift_px,
)
from src.haar_5pt import align_face_5pt
from src.onnx_providers import (
    get_provider_display_name,
    select_provider_interactive,
    select_providers_from_arg,
)

_eye_center = eye_center
_face_det_from_kps = face_det_from_kps


def _track_display_index(tracks: List[StableFaceTrack], track_id: int) -> Optional[int]:
    for i, track in enumerate(tracks):
        if track.track_id == track_id:
            return i + 1
    return None

@dataclass
class ActionType(Enum):
    FACE_LOCKED = auto()
    FACE_REACQUIRED = auto()
    FACE_LOST = auto()
    HEAD_LEFT = auto()
    HEAD_RIGHT = auto()
    EYE_BLINK = auto()
    SMILE = auto()
    PHASE_CHANGE = auto()
    MOVEMENT = auto()

@dataclass
class Action:
    type: ActionType
    timestamp: float
    details: str = ""

@dataclass
class FaceLock:
    target_name: str
    target_emb: np.ndarray
    last_seen: float = field(default_factory=time.time)
    last_position: Optional[Tuple[float, float]] = None
    last_eye_dist: Optional[float] = None
    last_mouth_size: Optional[float] = None
    history: List[Action] = field(default_factory=list)
    consecutive_frames: int = 0
    _smooth_eye_x: Optional[float] = None
    _ref_eye_x: Optional[float] = None
    _eye_span_ema: Optional[float] = None
    _vert_eye_nose_ema: Optional[float] = None
    _mouth_width_ema: Optional[float] = None
    _mouth_lift_ema: Optional[float] = None
    _blink_streak: int = 0
    _smile_streak: int = 0
    _head_streak: int = 0
    _head_streak_dir: int = 0
    _blink_cooldown_until: float = 0.0
    _smile_cooldown_until: float = 0.0
    _head_cooldown_until: float = 0.0
    _action_warmup_frames: int = 0

    def update_position(self, kps: np.ndarray) -> List[Action]:
        """
        Detect head turn, blink, and smile from 5-point landmarks.
        kps: Leye, Reye, Nose, Lmouth, Rmouth — metrics are scale-normalized by eye span.
        """
        actions: List[Action] = []
        current_time = time.time()
        k = kps.astype(np.float32)
        le, re, nose, lm, rm = k[0], k[1], k[2], k[3], k[4]

        eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
        eye_mid_y = 0.5 * (float(le[1]) + float(re[1]))
        eye_span = float(max(np.linalg.norm(re - le), 12.0))
        center_x = float(k[:, 0].mean())
        center_y = float(k[:, 1].mean())

        if self._smooth_eye_x is None:
            self._smooth_eye_x = eye_mid_x
            self._ref_eye_x = eye_mid_x
        else:
            self._smooth_eye_x = 0.72 * self._smooth_eye_x + 0.28 * eye_mid_x

        vert_eye_nose = abs(eye_mid_y - float(nose[1])) / eye_span
        mouth_width_norm = float(np.linalg.norm(rm - lm)) / eye_span
        mouth_lift_norm = (float(nose[1]) - 0.5 * (float(lm[1]) + float(rm[1]))) / eye_span

        if self._eye_span_ema is None:
            self._eye_span_ema = eye_span
            self._vert_eye_nose_ema = vert_eye_nose
            self._mouth_width_ema = mouth_width_norm
            self._mouth_lift_ema = mouth_lift_norm
        else:
            blend = 0.14 if self._action_warmup_frames < 12 else 0.06
            self._eye_span_ema = (1.0 - blend) * self._eye_span_ema + blend * eye_span
            self._vert_eye_nose_ema = (1.0 - blend) * self._vert_eye_nose_ema + blend * vert_eye_nose
            self._mouth_width_ema = (1.0 - blend) * self._mouth_width_ema + blend * mouth_width_norm
            self._mouth_lift_ema = (1.0 - blend) * self._mouth_lift_ema + blend * mouth_lift_norm

        self._action_warmup_frames += 1
        warmed_up = self._action_warmup_frames >= 12 and self._ref_eye_x is not None

        if warmed_up:
            ref = float(self._ref_eye_x)
            smooth_x = float(self._smooth_eye_x)
            yaw_delta = (smooth_x - ref) / eye_span

            if abs(yaw_delta) < 0.05:
                self._ref_eye_x = 0.96 * ref + 0.04 * smooth_x
            elif abs(yaw_delta) >= 0.11:
                turn_dir = 1 if yaw_delta > 0 else -1
                if turn_dir == self._head_streak_dir:
                    self._head_streak += 1
                else:
                    self._head_streak_dir = turn_dir
                    self._head_streak = 1
                if self._head_streak >= 2 and current_time >= self._head_cooldown_until:
                    if turn_dir > 0:
                        actions.append(
                            Action(
                                ActionType.HEAD_RIGHT,
                                current_time,
                                f"Looked right (yaw {yaw_delta * eye_span:.1f}px)",
                            )
                        )
                    else:
                        actions.append(
                            Action(
                                ActionType.HEAD_LEFT,
                                current_time,
                                f"Looked left (yaw {abs(yaw_delta) * eye_span:.1f}px)",
                            )
                        )
                    self._head_cooldown_until = current_time + 0.75
                    self._head_streak = 0
                    self._ref_eye_x = smooth_x
            else:
                self._head_streak = 0
                self._head_streak_dir = 0

            span_ratio = eye_span / max(float(self._eye_span_ema), 1.0)
            vert_ratio = vert_eye_nose / max(float(self._vert_eye_nose_ema), 1e-4)
            blink_like = span_ratio < 0.93 or vert_ratio < 0.86
            if blink_like:
                self._blink_streak += 1
            else:
                self._blink_streak = 0
            if self._blink_streak >= 2 and current_time >= self._blink_cooldown_until:
                actions.append(Action(ActionType.EYE_BLINK, current_time, "Blink detected"))
                self._blink_cooldown_until = current_time + 1.1
                self._blink_streak = 0

            mouth_wide = mouth_width_norm > float(self._mouth_width_ema) * 1.09
            mouth_up = mouth_lift_norm > float(self._mouth_lift_ema) + 0.035
            if mouth_wide and mouth_up:
                self._smile_streak += 1
            else:
                self._smile_streak = 0
            if self._smile_streak >= 3 and current_time >= self._smile_cooldown_until:
                actions.append(
                    Action(
                        ActionType.SMILE,
                        current_time,
                        f"Smile detected (width {mouth_width_norm:.2f}, lift {mouth_lift_norm:.2f})",
                    )
                )
                self._smile_cooldown_until = current_time + 1.5
                self._smile_streak = 0

        self.last_position = (center_x, center_y)
        self.last_eye_dist = vert_eye_nose * eye_span
        self.last_mouth_size = mouth_width_norm
        self.last_seen = current_time
        self.consecutive_frames += 1
        return actions

@dataclass
class MatchResult:
    name: Optional[str]
    distance: float
    similarity: float
    accepted: bool

# -------------------------
# Math helpers
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    return float(np.dot(a, b))

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - cosine_similarity(a, b)

def _clip_xyxy(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = int(max(0, min(W - 1, round(x1))))
    y1 = int(max(0, min(H - 1, round(y1))))
    x2 = int(max(0, min(W - 1, round(x2))))
    y2 = int(max(0, min(H - 1, round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2

def _kps_span_ok(kps: np.ndarray, min_eye_dist: float) -> bool:
    """
    Minimal geometry sanity:
    - eyes not collapsed
    - mouth generally below nose
    """
    k = kps.astype(np.float32)
    le, re, no, lm, rm = k
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < float(min_eye_dist):
        return False
    if not (lm[1] > no[1] and rm[1] > no[1]):
        return False
    if not (le[1] < no[1] and re[1] < no[1]):
        return False
    if not (le[0] < no[0] < re[0]):
        return False
    return True

# -------------------------
# DB helpers
# -------------------------
def load_db_npz(db_path: Path) -> Dict[str, np.ndarray]:
    if not db_path.exists():
        return {}
    try:
        data = np.load(str(db_path), allow_pickle=True)
        out: Dict[str, np.ndarray] = {}
        for k in data.files:
            out[k] = np.asarray(data[k], dtype=np.float32).reshape(-1)
        return out
    except Exception as e:
        print(f"Warning: Failed to load database {db_path}: {e}. Starting with empty DB.")
        return {}

# -------------------------
# Embedder
# -------------------------
class ArcFaceEmbedderONNX:
    """
    ArcFace-style ONNX embedder.
    Input: 112x112 BGR -> internally RGB + (x-127.5)/128, NHWC float32.
    Output: (1,D) or (D,)
    """
    def __init__(
        self,
        model_path: str = "models/embedder_arcface.onnx",
        input_size: Tuple[int, int] = (112, 112),
        debug: bool = False,
        providers: Optional[List[str]] = None,
    ):
        self.model_path = model_path
        self.in_w, self.in_h = int(input_size[0]), int(input_size[1])
        self.debug = bool(debug)
        if providers is None:
            providers = ["CPUExecutionProvider"]
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 0
        self.sess = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        if self.debug:
            print("[embed] model:", model_path)
            print("[embed] providers:", self.sess.get_providers())
            print("[embed] input:", self.sess.get_inputs()[0].name, self.sess.get_inputs()[0].shape, self.sess.get_inputs()[0].type)
            print("[embed] output:", self.sess.get_outputs()[0].name, self.sess.get_outputs()[0].shape, self.sess.get_outputs()[0].type)

    def _preprocess(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        img = aligned_bgr_112
        if img.shape[1] != self.in_w or img.shape[0] != self.in_h:
            img = cv2.resize(img, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb - 127.5) / 128.0
        x = np.transpose(rgb, (2, 0, 1))[None, ...]
        return x.astype(np.float32)

    @staticmethod
    def _l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        v = v.astype(np.float32).reshape(-1)
        n = float(np.linalg.norm(v) + eps)
        return (v / n).astype(np.float32)

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        x = self._preprocess(aligned_bgr_112)
        y = self.sess.run([self.out_name], {self.in_name: x})[0]
        emb = np.asarray(y, dtype=np.float32).reshape(-1)
        return self._l2_normalize(emb)

# -------------------------
# Multi-face Haar + FaceMesh(ROI) 5pt
# -------------------------
class HaarFaceMesh5pt:
    def __init__(
        self,
        haar_xml: Optional[str] = None,
        model_path: str = "models/face_landmarker.task",
        min_size: Tuple[int, int] = (70, 70),
        debug: bool = False,
        detect_scale: float = 1.0,
        haar_scale_factor: float = 1.1,
        haar_min_neighbors: int = 5,
    ):
        self.debug = bool(debug)
        self.min_size = tuple(map(int, min_size))
        self.detect_scale = float(max(0.35, min(1.0, detect_scale)))
        self.haar_scale_factor = float(max(1.05, haar_scale_factor))
        self.haar_min_neighbors = int(max(3, haar_min_neighbors))
        if haar_xml is None:
            haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(haar_xml)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {haar_xml}")
        
        if mp is None:
            raise RuntimeError(
                f"mediapipe import failed: {_MP_IMPORT_ERROR}\n"
                f"Install: pip install mediapipe"
            )
        
        if not os.path.exists(model_path):
            raise RuntimeError(f"Model not found: {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE, # Use IMAGE mode for ROI processing
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # 5pt indices
        self.IDX_LEFT_EYE = 33
        self.IDX_RIGHT_EYE = 263
        self.IDX_NOSE_TIP = 1
        self.IDX_MOUTH_LEFT = 61
        self.IDX_MOUTH_RIGHT = 291

    def _haar_faces(self, gray: np.ndarray) -> np.ndarray:
        min_size = self.min_size
        if self.detect_scale < 1.0:
            min_size = (
                max(20, int(round(self.min_size[0] * self.detect_scale))),
                max(20, int(round(self.min_size[1] * self.detect_scale))),
            )
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.haar_scale_factor,
            minNeighbors=self.haar_min_neighbors,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=min_size,
        )
        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.int32)
        return faces.astype(np.int32) # (x,y,w,h)

    def _roi_facemesh_5pt(self, roi_bgr: np.ndarray) -> Optional[np.ndarray]:
        H, W = roi_bgr.shape[:2]
        if H < 20 or W < 20:
            return None
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect(mp_image)
        
        if not res.face_landmarks:
            return None
        
        lm = res.face_landmarks[0]
        idxs = [self.IDX_LEFT_EYE, self.IDX_RIGHT_EYE, self.IDX_NOSE_TIP, self.IDX_MOUTH_LEFT, self.IDX_MOUTH_RIGHT]
        pts = []
        for i in idxs:
            p = lm[i]
            pts.append([p.x * W, p.y * H])
        kps = np.array(pts, dtype=np.float32)
        # enforce left/right ordering
        if kps[0, 0] > kps[1, 0]:
            kps[[0, 1]] = kps[[1, 0]]
        if kps[3, 0] > kps[4, 0]:
            kps[[3, 4]] = kps[[4, 3]]
        return kps

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 5) -> List[FaceDet]:
        H, W = frame_bgr.shape[:2]
        inv_scale = 1.0 / self.detect_scale
        if self.detect_scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                None,
                fx=self.detect_scale,
                fy=self.detect_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar_faces(gray)
        if faces.shape[0] == 0:
            return []
        
        # sort by area desc, keep top max_faces
        areas = faces[:, 2] * faces[:, 3]
        order = np.argsort(areas)[::-1]
        faces = faces[order][:max_faces]
        
        out: List[FaceDet] = []
        for (x, y, w, h) in faces:
            if inv_scale != 1.0:
                x = int(round(x * inv_scale))
                y = int(round(y * inv_scale))
                w = int(round(w * inv_scale))
                h = int(round(h * inv_scale))
            # Expand ROI upward — Haar often sits low (chin/mouth); FaceMesh needs full face.
            rx1, ry1, rx2, ry2 = _clip_xyxy(
                x - 0.30 * w,
                y - 0.55 * h,
                x + w + 0.30 * w,
                y + h + 0.22 * h,
                W,
                H,
            )
            roi = frame_bgr[ry1:ry2, rx1:rx2]
            kps_roi = self._roi_facemesh_5pt(roi)
            if kps_roi is None:
                if self.debug:
                    print("[recognize] FaceMesh none for ROI -> skip")
                continue
            
            # map ROI kps back to full-frame coords
            kps = kps_roi.copy()
            kps[:, 0] += float(rx1)
            kps[:, 1] += float(ry1)
            
            # sanity: eye distance relative to Haar width
            if not _kps_span_ok(kps, min_eye_dist=max(10.0, 0.18 * float(w))):
                if self.debug:
                    print("[recognize] 5pt geometry failed -> skip")
                continue
            
            out.append(_face_det_from_kps(kps, W, H, score=1.0))
        return out

    def detect_locked_roi(
        self,
        frame_bgr: np.ndarray,
        anchor_kps: np.ndarray,
        pad_x: float = 0.90,
        pad_y: float = 0.55,
        shift_x: float = 0.0,
    ) -> Optional[FaceDet]:
        """FaceMesh-only chase inside an expanded ROI around the last locked position."""
        H, W = frame_bgr.shape[:2]
        rx1, ry1, rx2, ry2 = locked_roi_bounds(
            anchor_kps, W, H, pad_x=pad_x, pad_y=pad_y, shift_x=shift_x
        )
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        kps_roi = self._roi_facemesh_5pt(roi)
        if kps_roi is None:
            return None
        kps = kps_roi.copy()
        kps[:, 0] += float(rx1)
        kps[:, 1] += float(ry1)
        eye_span = float(max(np.linalg.norm(kps[1] - kps[0]), 12.0))
        if not _kps_span_ok(kps, min_eye_dist=max(8.0, 0.12 * eye_span)):
            return None
        return _face_det_from_kps(kps, W, H, score=1.0)

    def close(self):
        if hasattr(self, 'detector'):
            self.detector.close()

# -------------------------
# Matcher
# -------------------------
class FaceDBMatcher:
    def __init__(self, db: Dict[str, np.ndarray], dist_thresh: float = 0.40):
        """
        Face database matcher with cosine similarity.
        
        Args:
            db: Dictionary mapping names to embedding vectors
            dist_thresh: Cosine distance threshold (default 0.40 for better recall).
                        Lower = stricter (fewer false positives, more false negatives).
                        Higher = more lenient (more false positives, fewer false negatives).
        """
        self.db = db
        self.dist_thresh = float(dist_thresh)
        # pre-stack for speed
        self._names: List[str] = []
        self._mat: Optional[np.ndarray] = None
        self._rebuild()

    def _rebuild(self):
        self._names = sorted(self.db.keys())
        if self._names:
            self._mat = np.stack([self.db[n].reshape(-1).astype(np.float32) for n in self._names], axis=0)
        else:
            self._mat = None

    def reload_from(self, path: Path):
        self.db = load_db_npz(path)
        self._rebuild()

    def match(self, emb: np.ndarray) -> MatchResult:
        if self._mat is None or len(self._names) == 0:
            return MatchResult(name=None, distance=1.0, similarity=0.0, accepted=False)
        e = emb.reshape(1, -1).astype(np.float32) # (1,D)
        # cosine similarity since both sides are normalized: sim = dot
        sims = (self._mat @ e.T).reshape(-1) # (K,)
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        best_dist = 1.0 - best_sim
        ok = best_dist <= self.dist_thresh
        return MatchResult(
            name=self._names[best_i] if ok else None,
            distance=float(best_dist),
            similarity=float(best_sim),
            accepted=bool(ok),
        )

# -------------------------
# MQTT movement control
# -------------------------
MOVEMENT_LEFT = "LEFT"
MOVEMENT_RIGHT = "RIGHT"
MOVEMENT_CENTER = "CENTER"
MOVEMENT_SEARCH = "SEARCH"
MOVEMENT_IDLE = "IDLE"
DEFAULT_MQTT_BROKER = get_mqtt_broker_lan_ip()
DEFAULT_MOVEMENT_TOPIC = get_mqtt_movement_topic()
DEFAULT_STATUS_TOPIC = get_mqtt_status_topic()


LOCK_PHASE_LOCATING = "LOCATING"
LOCK_PHASE_STOP_HOLD = "STOP_HOLD"
LOCK_PHASE_CENTERING = "CENTERING"
LOCK_PHASE_TRACKING = "TRACKING"


def compute_face_error_x(kps: np.ndarray, frame_width: int) -> float:
    """Pixels from screen centerline to face eye-midpoint (0 = perfectly centered)."""
    eye_x, _ = _eye_center(kps)
    return eye_x - (float(frame_width) * 0.5)


def _enter_stop_hold_phase(state: "TrackingMotionState", stop_hold_frames: int) -> None:
    state.lock_phase = LOCK_PHASE_STOP_HOLD
    state.stop_hold_remaining = int(max(1, stop_hold_frames))
    state.search_active = False
    state.search_started_at = None
    state.face_missing_since = None
    state.filtered_error_x = None
    state.stable_track_command = MOVEMENT_CENTER
    state.pending_track_command = None
    state.pending_track_count = 0
    state.centered_streak = 0


def _enter_centering_phase(state: "TrackingMotionState") -> None:
    state.lock_phase = LOCK_PHASE_CENTERING
    state.search_active = False
    state.search_started_at = None
    state.face_missing_since = None
    state.filtered_error_x = None
    state.stable_track_command = MOVEMENT_CENTER
    state.pending_track_command = None
    state.pending_track_count = 0
    state.centered_streak = 0
    state.stop_hold_remaining = 0


@dataclass
class TrackingMotionState:
    lock_phase: str = LOCK_PHASE_LOCATING
    stable_track_command: str = MOVEMENT_CENTER
    pending_track_command: Optional[str] = None
    pending_track_count: int = 0
    filtered_error_x: Optional[float] = None
    face_missing_since: Optional[float] = None
    search_active: bool = False
    search_started_at: Optional[float] = None
    search_primary_direction: str = MOVEMENT_LEFT
    last_known_error_x: float = 0.0
    center_latched: bool = False
    centered_streak: int = 0
    stop_hold_remaining: int = 0
    motion_frame_idx: int = 0
    search_sweep_announced: bool = False
    sweep_latched: bool = False


def _apply_command_confirm(
    state: TrackingMotionState,
    desired: str,
    confirm_frames: int,
) -> str:
    if desired == state.stable_track_command:
        state.pending_track_command = None
        state.pending_track_count = 0
        return state.stable_track_command

    if state.pending_track_command == desired:
        state.pending_track_count += 1
    else:
        state.pending_track_command = desired
        state.pending_track_count = 1

    if state.pending_track_count >= int(max(1, confirm_frames)):
        state.stable_track_command = desired
        state.pending_track_command = None
        state.pending_track_count = 0
    return state.stable_track_command


def proportional_desired_command(
    raw_error_x: float,
    movement_error_x: float,
    deadzone_px: float,
    soft_zone_px: float,
    slow_zone_px: float,
    motion_frame_idx: int,
    slow_pulse_interval: int,
) -> str:
    abs_raw = abs(float(raw_error_x))
    if abs_raw <= float(deadzone_px) or abs_raw <= float(soft_zone_px):
        return MOVEMENT_CENTER
    direction = MOVEMENT_LEFT if movement_error_x < 0.0 else MOVEMENT_RIGHT
    if abs_raw <= float(slow_zone_px):
        interval = int(max(2, slow_pulse_interval))
        if motion_frame_idx % interval != 0:
            return MOVEMENT_CENTER
    return direction


def command_from_error_with_hysteresis(
    error_x: float,
    deadzone_px: float,
    center_exit_hysteresis_px: float,
    previous_command: str,
) -> str:
    # Wider threshold when leaving CENTER prevents LEFT/RIGHT oscillation around center.
    if previous_command == MOVEMENT_CENTER:
        if abs(error_x) <= (float(deadzone_px) + float(center_exit_hysteresis_px)):
            return MOVEMENT_CENTER

    if abs(error_x) <= float(deadzone_px):
        return MOVEMENT_CENTER
    if error_x < 0:
        return MOVEMENT_LEFT
    return MOVEMENT_RIGHT


def resolve_locked_movement(
    *,
    face_lock: FaceLock,
    locked_face_found: bool,
    locked_face_kps: Optional[np.ndarray],
    frame_width: int,
    current_time: float,
    state: TrackingMotionState,
    deadzone_px: float,
    center_exit_hysteresis_px: float,
    error_smooth_alpha: float,
    command_confirm_frames: int,
    loss_hold_sec: float,
    search_delay_sec: float,
    search_chase_sec: float,
    stop_hold_frames: int = 18,
    centering_lock_frames: int = 12,
    centering_error_alpha: float = 0.25,
    centering_confirm_frames: int = 3,
    centering_soft_zone_px: float = 55.0,
    centering_slow_zone_px: float = 95.0,
    tracking_soft_zone_px: float = 62.0,
    slow_pulse_interval: int = 3,
) -> Tuple[str, float]:
    """
    LOCATING -> STOP_HOLD -> CENTERING -> TRACKING
    Proportional zones keep motor smooth; CENTER means hold pan angle on ESP.
    """
    state.motion_frame_idx += 1

    if locked_face_found and locked_face_kps is not None:
        raw_error_x = compute_face_error_x(locked_face_kps, frame_width)
        state.last_known_error_x = raw_error_x

        if state.lock_phase == LOCK_PHASE_LOCATING:
            _enter_stop_hold_phase(state, stop_hold_frames)

        state.face_missing_since = None
        state.search_active = False
        state.search_started_at = None
        state.search_sweep_announced = False
        state.sweep_latched = False

        if state.lock_phase == LOCK_PHASE_STOP_HOLD:
            state.stop_hold_remaining -= 1
            state.stable_track_command = MOVEMENT_CENTER
            if state.stop_hold_remaining <= 0:
                _enter_centering_phase(state)
            return MOVEMENT_CENTER, raw_error_x

        alpha = (
            centering_error_alpha
            if state.lock_phase == LOCK_PHASE_CENTERING
            else error_smooth_alpha
        )
        if state.filtered_error_x is None:
            state.filtered_error_x = raw_error_x
        else:
            state.filtered_error_x = (
                alpha * raw_error_x + (1.0 - alpha) * state.filtered_error_x
            )
        movement_error_x = float(state.filtered_error_x)

        if state.lock_phase == LOCK_PHASE_CENTERING:
            if abs(raw_error_x) <= float(deadzone_px):
                state.centered_streak += 1
            else:
                state.centered_streak = 0

            desired = proportional_desired_command(
                raw_error_x=raw_error_x,
                movement_error_x=movement_error_x,
                deadzone_px=deadzone_px,
                soft_zone_px=centering_soft_zone_px,
                slow_zone_px=centering_slow_zone_px,
                motion_frame_idx=state.motion_frame_idx,
                slow_pulse_interval=slow_pulse_interval,
            )
            _apply_command_confirm(state, desired, centering_confirm_frames)

            if state.centered_streak >= int(centering_lock_frames):
                state.lock_phase = LOCK_PHASE_TRACKING
                state.stable_track_command = MOVEMENT_CENTER
                state.centered_streak = 0

            return state.stable_track_command, movement_error_x

        desired_track_command = proportional_desired_command(
            raw_error_x=raw_error_x,
            movement_error_x=movement_error_x,
            deadzone_px=deadzone_px,
            soft_zone_px=tracking_soft_zone_px,
            slow_zone_px=centering_slow_zone_px,
            motion_frame_idx=state.motion_frame_idx,
            slow_pulse_interval=slow_pulse_interval,
        )
        if desired_track_command == MOVEMENT_CENTER:
            desired_track_command = command_from_error_with_hysteresis(
                error_x=movement_error_x,
                deadzone_px=deadzone_px,
                center_exit_hysteresis_px=center_exit_hysteresis_px,
                previous_command=state.stable_track_command,
            )

        _apply_command_confirm(state, desired_track_command, command_confirm_frames)
        state.center_latched = state.stable_track_command == MOVEMENT_CENTER
        return state.stable_track_command, movement_error_x

    state.lock_phase = LOCK_PHASE_LOCATING
    if state.face_missing_since is None:
        state.face_missing_since = current_time
        state.search_sweep_announced = False
        state.sweep_latched = False

    lost_for = current_time - state.face_missing_since
    settle_sec = float(max(0.0, max(loss_hold_sec, search_delay_sec)))
    if not state.sweep_latched and lost_for < settle_sec:
        return MOVEMENT_CENTER, state.last_known_error_x

    chase_sec = float(max(0.0, search_chase_sec))
    if not state.sweep_latched and chase_sec > 0.0:
        if not state.search_active:
            state.search_active = True
            state.search_started_at = current_time
            state.search_primary_direction = (
                MOVEMENT_LEFT if state.last_known_error_x < 0.0 else MOVEMENT_RIGHT
            )
        search_elapsed = current_time - float(state.search_started_at)
        if search_elapsed < chase_sec:
            return state.search_primary_direction, state.last_known_error_x

    state.sweep_latched = True
    if not state.search_sweep_announced:
        state.search_sweep_announced = True
        print("[FaceLock] Face lost — continuous SEARCH sweep (0°↔180°)")
    return MOVEMENT_SEARCH, state.last_known_error_x


@dataclass
class ReacquireMatch:
    track_id: int
    distance: float
    similarity: float


def find_locked_track_by_identity(
    stable_tracks: List[StableFaceTrack],
    frame: np.ndarray,
    face_lock: FaceLock,
    embedder: ArcFaceEmbedderONNX,
    matcher: FaceDBMatcher,
) -> Optional[ReacquireMatch]:
    """Re-attach the locked speaker after track-id loss (e.g. during SEARCH)."""
    best_tid: Optional[int] = None
    best_dist = float(matcher.dist_thresh) + 1.0
    for track in stable_tracks:
        if track.missed_frames > 0:
            continue
        aligned, _ = align_face_5pt(frame, track.det.kps, out_size=(112, 112))
        emb = embedder.embed(aligned)
        dist = cosine_distance(emb, face_lock.target_emb)
        if dist <= float(matcher.dist_thresh) and dist < best_dist:
            best_dist = dist
            best_tid = track.track_id
    if best_tid is None:
        return None
    return ReacquireMatch(
        track_id=best_tid,
        distance=float(best_dist),
        similarity=float(1.0 - best_dist),
    )


def build_dashboard_status(
    movement_command: str,
    movement_error_x: float,
    face_lock: Optional[FaceLock],
    faces_count: int,
    locked_face_found: bool,
    fps: Optional[float],
    threshold: float,
    provider_name: str,
    lock_phase: str = "",
) -> Dict[str, object]:
    return {
        "timestamp": time.time(),
        "movement": movement_command,
        "error_x": round(float(movement_error_x), 2),
        "locked": face_lock is not None,
        "target": face_lock.target_name if face_lock else None,
        "locked_face_found": bool(locked_face_found),
        "faces": int(faces_count),
        "fps": round(float(fps), 2) if fps is not None else None,
        "threshold": round(float(threshold), 3),
        "provider": provider_name,
        "phase": (
            LOCK_PHASE_CENTERING
            if lock_phase == LOCK_PHASE_STOP_HOLD
            else (lock_phase or (LOCK_PHASE_LOCATING if face_lock and not locked_face_found else ""))
        ),
        "searching": lock_phase == LOCK_PHASE_LOCATING,
        "centering": lock_phase in (LOCK_PHASE_CENTERING, LOCK_PHASE_STOP_HOLD),
    }


class MqttMovementPublisher:
    def __init__(
        self,
        broker_host: str,
        broker_port: int,
        topic: str,
        status_topic: str,
        client_id: str,
        min_publish_interval: float = 0.15,
        status_min_publish_interval: float = 0.25,
        keepalive_interval: float = 0.4,
    ):
        self.topic = topic
        self.status_topic = status_topic
        self.min_publish_interval = float(max(0.0, min_publish_interval))
        self.status_min_publish_interval = float(max(0.0, status_min_publish_interval))
        self.keepalive_interval = float(max(0.1, keepalive_interval))
        self.last_command: Optional[str] = None
        self.last_publish_at = 0.0
        self.last_status_publish_at = 0.0
        self.connected = False

        if mqtt is None:
            raise RuntimeError("paho-mqtt is not installed. Add it to requirements and run pip install -r requirements.txt")

        self.client = mqtt.Client(client_id=client_id, clean_session=True, protocol=mqtt.MQTTv311)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.reconnect_delay_set(min_delay=1, max_delay=5)
        self.client.connect_async(broker_host, int(broker_port), keepalive=30)
        self.client.loop_start()

    def _on_connect(self, _client, _userdata, _flags, rc, _properties=None):
        self.connected = (rc == 0)
        if self.connected:
            print(f"[MQTT] Connected to broker")
            print(f"[MQTT] Movement topic: {self.topic}")
            print(f"[MQTT] Status topic: {self.status_topic}")
        else:
            print(f"[MQTT] Connect failed with code {rc}")

    def _on_disconnect(self, _client, _userdata, *args):
        # paho-mqtt V1 passes: (rc)
        # paho-mqtt V2 passes: (disconnect_flags, reason_code, properties)
        rc = 0
        if len(args) == 1:
            rc = int(args[0])
        elif len(args) >= 2:
            rc = int(args[1])

        self.connected = False
        if rc != 0:
            print(f"[MQTT] Unexpected disconnect (rc={rc}), retrying...")

    def publish(self, command: str, force: bool = False) -> bool:
        now = time.time()
        active_motion = command in (MOVEMENT_LEFT, MOVEMENT_RIGHT, MOVEMENT_SEARCH)
        keepalive_due = (
            active_motion
            and self.last_command == command
            and (now - self.last_publish_at) >= self.keepalive_interval
        )
        if (
            not force
            and not keepalive_due
            and command == self.last_command
            and (now - self.last_publish_at) < self.min_publish_interval
        ):
            return False
        if not self.connected:
            if force or command in (MOVEMENT_LEFT, MOVEMENT_RIGHT, MOVEMENT_SEARCH):
                if now - getattr(self, "_last_connect_warn_at", 0.0) >= 5.0:
                    self._last_connect_warn_at = now
                    print("[MQTT] Not connected — movement commands are not reaching the ESP")
            return False

        info = self.client.publish(self.topic, payload=command, qos=0, retain=False)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self.last_command = command
            self.last_publish_at = now
            return True
        if command in (MOVEMENT_LEFT, MOVEMENT_RIGHT, MOVEMENT_SEARCH):
            print(f"[MQTT] Publish failed for {command} (rc={info.rc})")
        return False

    def publish_status(self, status: Dict[str, object], force: bool = False):
        now = time.time()
        if not force and (now - self.last_status_publish_at) < self.status_min_publish_interval:
            return
        if not self.connected:
            return

        payload = json.dumps(status, separators=(",", ":"))
        info = self.client.publish(self.status_topic, payload=payload, qos=0, retain=False)
        if info.rc == mqtt.MQTT_ERR_SUCCESS:
            self.last_status_publish_at = now

    def close(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    tracking = get_tracking_config()
    perf = get_performance_config()
    ui_cfg = get_ui_config()
    parser = argparse.ArgumentParser(
        description="Face lock tracking with MQTT direction publishing for ESP8266 servo control.",
    )
    parser.add_argument("--mqtt-broker", default=DEFAULT_MQTT_BROKER, help="MQTT broker host/IP.")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="MQTT broker port.")
    parser.add_argument(
        "--mqtt-topic",
        default=DEFAULT_MOVEMENT_TOPIC,
        help="MQTT topic to publish movement commands.",
    )
    parser.add_argument(
        "--mqtt-status-topic",
        default=DEFAULT_STATUS_TOPIC,
        help="MQTT topic to publish dashboard status JSON.",
    )
    parser.add_argument(
        "--mqtt-client-id",
        default=f"face-lock-{int(time.time())}",
        help="MQTT client id.",
    )
    parser.add_argument(
        "--deadzone-px",
        type=float,
        default=float(tracking["deadzone_px"]),
        help="Horizontal pixel deadzone around frame center for CENTER command.",
    )
    parser.add_argument(
        "--center-exit-hysteresis-px",
        type=float,
        default=float(tracking["center_exit_hysteresis_px"]),
        help="Extra pixels required to leave CENTER and start LEFT/RIGHT movement.",
    )
    parser.add_argument(
        "--error-smooth-alpha",
        type=float,
        default=float(tracking["error_smooth_alpha"]),
        help="EMA smoothing factor for horizontal error (0..1). Lower = smoother.",
    )
    parser.add_argument(
        "--command-confirm-frames",
        type=int,
        default=int(tracking["command_confirm_frames"]),
        help="How many consecutive frames are needed before changing LEFT/RIGHT/CENTER.",
    )
    parser.add_argument(
        "--loss-hold-sec",
        type=float,
        default=float(tracking["loss_hold_sec"]),
        help="Keep last track command briefly when the locked face drops out.",
    )
    parser.add_argument(
        "--search-delay-sec",
        type=float,
        default=float(tracking["search_delay_sec"]),
        help="Delay before sweep-search after the locked face is lost.",
    )
    parser.add_argument(
        "--search-chase-sec",
        type=float,
        default=float(tracking.get("search_chase_sec", 1.2)),
        help="Seconds to pan toward last known face direction before full sweep.",
    )
    parser.add_argument(
        "--stop-hold-frames",
        type=int,
        default=int(tracking.get("stop_hold_frames", 18)),
        help="Frames to hold CENTER after search reacquire before centering glide.",
    )
    parser.add_argument(
        "--centering-lock-frames",
        type=int,
        default=int(tracking.get("centering_lock_frames", 12)),
        help="Consecutive centered frames before TRACKING phase.",
    )
    parser.add_argument(
        "--centering-error-alpha",
        type=float,
        default=float(tracking.get("centering_error_alpha", 0.25)),
        help="Smoothing during CENTERING phase (0..1).",
    )
    parser.add_argument(
        "--centering-confirm-frames",
        type=int,
        default=int(tracking.get("centering_confirm_frames", 3)),
        help="Frames to confirm LEFT/RIGHT during CENTERING.",
    )
    parser.add_argument(
        "--centering-soft-zone-px",
        type=float,
        default=float(tracking.get("centering_soft_zone_px", 55.0)),
        help="Inside this error band, emit CENTER only (no micro-jitter).",
    )
    parser.add_argument(
        "--centering-slow-zone-px",
        type=float,
        default=float(tracking.get("centering_slow_zone_px", 95.0)),
        help="Between soft and slow zone, pulse LEFT/RIGHT every few frames.",
    )
    parser.add_argument(
        "--tracking-soft-zone-px",
        type=float,
        default=float(tracking.get("tracking_soft_zone_px", 62.0)),
        help="Wider soft zone during TRACKING for gentle follow.",
    )
    parser.add_argument(
        "--slow-pulse-interval-frames",
        type=int,
        default=int(tracking.get("slow_pulse_interval_frames", 3)),
        help="Frame interval for pulsed LEFT/RIGHT in the slow error zone.",
    )
    parser.add_argument(
        "--lock-timeout-sec",
        type=float,
        default=float(tracking.get("lock_timeout_sec", 0.0)),
        help="Auto-unlock after N seconds without seeing the locked face (0 = never).",
    )
    parser.add_argument(
        "--mqtt-min-interval",
        type=float,
        default=float(tracking["mqtt_min_interval"]),
        help="Minimum seconds between repeated identical MQTT commands during TRACKING.",
    )
    parser.add_argument(
        "--mqtt-centering-min-interval",
        type=float,
        default=float(tracking.get("mqtt_centering_min_interval", 0.15)),
        help="Slower MQTT pacing during STOP_HOLD and CENTERING.",
    )
    parser.add_argument(
        "--mqtt-keepalive-sec",
        type=float,
        default=float(tracking["mqtt_keepalive_sec"]),
        help="Republish active LEFT/RIGHT commands to keep the servo moving smoothly.",
    )
    parser.add_argument(
        "--mqtt-search-keepalive-sec",
        type=float,
        default=float(tracking.get("mqtt_search_keepalive_sec", 1.0)),
        help="Republish SEARCH while face is lost (ESP also sweeps autonomously).",
    )
    parser.add_argument(
        "--mqtt-search-min-interval",
        type=float,
        default=float(tracking.get("mqtt_search_min_interval", 0.25)),
        help="Minimum seconds between identical SEARCH publishes.",
    )
    parser.add_argument(
        "--mqtt-status-min-interval",
        type=float,
        default=0.25,
        help="Minimum seconds between dashboard status MQTT messages.",
    )
    parser.add_argument(
        "--disable-mqtt",
        action="store_true",
        help="Run face lock tracking without MQTT publishing.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=get_camera_index(),
        help="OpenCV camera index (default from config/face_locking.json).",
    )
    parser.add_argument(
        "--provider",
        default=str(perf.get("onnx_provider", "auto")),
        help="ONNX provider: auto, cpu, cuda, dml (default from config performance.onnx_provider).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=int(perf.get("max_faces", 2)),
        help="Maximum faces to detect per frame.",
    )
    parser.add_argument(
        "--detect-scale",
        type=float,
        default=float(perf.get("detect_scale", 0.75)),
        help="Haar detect downscale factor (0.35-1.0). Lower = faster.",
    )
    parser.add_argument(
        "--embed-interval",
        type=int,
        default=int(perf.get("embed_interval_frames", 2)),
        help="Run ArcFace every N frames on non-priority tracks.",
    )
    parser.add_argument(
        "--show-thumbnails",
        action="store_true",
        help="Draw aligned-face preview thumbnails (slower).",
    )
    parser.add_argument(
        "--evidence-snapshot-frames",
        type=int,
        default=int(ui_cfg.get("evidence_snapshot_frames", 10)),
        help="Write TRACK_SNAPSHOT evidence every N frames while running.",
    )
    return parser.parse_args()

# -------------------------
# Session / action logs
# -------------------------
LOGS_DIR = REPO_ROOT / "logs"


def _safe_log_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name).strip())
    return cleaned or "speaker"


def _parse_dist_sim(line2: str) -> Tuple[float, float]:
    dist = 1.0
    sim = 0.0
    for part in str(line2).split():
        if part.startswith("dist="):
            try:
                dist = float(part.split("=", 1)[1])
            except ValueError:
                pass
        elif part.startswith("sim="):
            try:
                sim = float(part.split("=", 1)[1])
            except ValueError:
                pass
    return dist, sim


def _format_action_line(action: Action) -> str:
    time_str = datetime.fromtimestamp(action.timestamp).strftime("%Y-%m-%d %H:%M:%S.%f")
    return f"{time_str} - {action.type.name}: {action.details}\n"


class FileSessionLogger:
    """Write session and per-lock history logs incrementally (not only on unlock)."""

    def __init__(self, logs_dir: Path = LOGS_DIR):
        self.logs_dir = logs_dir
        self.session_file: Optional[Path] = None
        self.lock_file: Optional[Path] = None
        self.lock_target: Optional[str] = None

    def start(self) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_file = self.logs_dir / f"session_{stamp}.txt"
        self._append(self.session_file, "SESSION", "recognize_mqtt started")

    def write(self, category: str, message: str) -> None:
        if self.session_file is not None:
            self._append(self.session_file, category, message)

    def on_lock(self, name: str, details: str) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = _safe_log_name(name)
        self.lock_file = self.logs_dir / f"{safe}_history_{stamp}.txt"
        self.lock_target = name
        self._append(self.lock_file, "FACE_LOCKED", details)
        self.write("LOCK", f"{name} — {details}")

    def on_action(self, action: Action) -> None:
        if self.lock_file is None:
            return
        with open(self.lock_file, "a", encoding="utf-8") as f:
            f.write(_format_action_line(action))

    def on_unlock(self, name: str) -> None:
        self.write("UNLOCK", name)
        self.lock_file = None
        self.lock_target = None

    def shutdown(self, face_lock: Optional[FaceLock] = None) -> None:
        if face_lock is not None and face_lock.history:
            save_action_history(face_lock.target_name, face_lock.history, session_logger=self)
        if self.session_file is not None:
            self._append(self.session_file, "SESSION", "recognize_mqtt stopped")

    @staticmethod
    def _append(path: Path, category: str, message: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')} [{category}] {message}\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def save_action_history(
    face_name: str,
    actions: List[Action],
    *,
    session_logger: Optional[FileSessionLogger] = None,
) -> Optional[Path]:
    if not actions:
        return None

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if session_logger is not None and session_logger.lock_file is not None:
        out_path = session_logger.lock_file
    else:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        out_path = LOGS_DIR / f"{_safe_log_name(face_name)}_history_{timestamp}.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        for action in actions:
            f.write(_format_action_line(action))
    return out_path


def record_face_lock_action(
    face_lock: FaceLock,
    action: Action,
    session_logger: FileSessionLogger,
) -> None:
    face_lock.history.append(action)
    session_logger.on_action(action)

def main():
    args = parse_args()
    args.error_smooth_alpha = float(max(0.01, min(1.0, args.error_smooth_alpha)))
    args.command_confirm_frames = int(max(1, args.command_confirm_frames))
    args.search_delay_sec = float(max(0.0, args.search_delay_sec))
    args.mqtt_min_interval = float(max(0.0, args.mqtt_min_interval))
    args.mqtt_centering_min_interval = float(max(0.0, args.mqtt_centering_min_interval))
    args.mqtt_status_min_interval = float(max(0.0, args.mqtt_status_min_interval))
    args.stop_hold_frames = int(max(1, args.stop_hold_frames))
    args.slow_pulse_interval_frames = int(max(2, args.slow_pulse_interval_frames))
    args.mqtt_keepalive_sec = float(max(0.1, args.mqtt_keepalive_sec))
    args.mqtt_search_keepalive_sec = float(max(0.5, args.mqtt_search_keepalive_sec))
    args.mqtt_search_min_interval = float(max(0.0, args.mqtt_search_min_interval))
    args.center_exit_hysteresis_px = float(max(0.0, args.center_exit_hysteresis_px))
    args.loss_hold_sec = float(max(0.0, args.loss_hold_sec))
    args.search_chase_sec = float(max(0.1, args.search_chase_sec))
    args.lock_timeout_sec = float(max(0.0, args.lock_timeout_sec))
    perf_cfg = get_performance_config()
    if "--show-thumbnails" not in sys.argv:
        args.show_thumbnails = bool(perf_cfg.get("show_thumbnails", False))
    db_path = Path("data/db/face_db.npz")
    os.makedirs("logs", exist_ok=True)
    
    provider_arg = str(args.provider or perf_cfg.get("onnx_provider", "auto")).strip().lower()
    if provider_arg == "interactive":
        providers = select_provider_interactive()
    else:
        providers = select_providers_from_arg(provider_arg)
    provider_name = get_provider_display_name(providers)
    print(f"\nUsing: {provider_name} (provider={provider_arg})")
    
    # Note about CUDA warnings
    if "CUDAExecutionProvider" in providers and providers[0] == "CUDAExecutionProvider":
        print("\nNote: CUDA is selected for maximum performance.")
        print("      If you see CUDA errors about missing DLLs, try DirectML instead.\n")
    
    print("=" * 60 + "\n")
    
    det = HaarFaceMesh5pt(
        min_size=(70, 70),
        debug=False,
        detect_scale=float(args.detect_scale),
        haar_scale_factor=float(perf_cfg.get("haar_scale_factor", 1.15)),
        haar_min_neighbors=int(perf_cfg.get("haar_min_neighbors", 4)),
    )
    print(
        f"Performance: max_faces={args.max_faces}, detect_scale={args.detect_scale:.2f}, "
        f"embed_interval={args.embed_interval}, thumbnails={args.show_thumbnails}"
    )
    embedder = ArcFaceEmbedderONNX(
        model_path="models/embedder_arcface.onnx",
        input_size=(112, 112),
        debug=False,
        providers=providers,
    )
    db = load_db_npz(db_path)
    if not db:
        print("Warning: Database is empty. Please enroll identities first.")
        det.close()
        return
    
    # Default threshold 0.40 for better recall (can be adjusted with +/-)
    matcher = FaceDBMatcher(db=db, dist_thresh=0.40)
    
    cap = open_camera(args.camera_index)
    if cap is None:
        print(camera_open_error_message(args.camera_index))
        det.close()
        return
    
    # Set camera resolution (higher = better face detection, GPU can handle it)
    # Common resolutions: 640x480, 1280x720, 1920x1080
    # With GPU acceleration, higher resolution improves detection quality
    # You can adjust these values based on your camera capabilities
    camera_width, camera_height = get_camera_size()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Verify actual resolution (camera may not support requested resolution)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {actual_width}x{actual_height}")
    if actual_width != camera_width or actual_height != camera_height:
        print(f"  (Requested {camera_width}x{camera_height}, camera using {actual_width}x{actual_height})")
    
    print(f"\nRecognize (multi-face) - Using {provider_name}")
    print("Controls: q=quit, v=fullscreen, r=reload DB, +/- threshold, d=debug")
    print("          LEFT/RIGHT arrows (or a/f keys) to select face, l=lock/unlock selected face")
    net_cfg = load_config()
    net_iface = str(net_cfg.get("mqtt_network_interface", "") or "").strip()
    detected_ip = detect_interface_ipv4(net_iface) if net_iface else None
    print(f"MQTT broker IP (for ESP8266): {args.mqtt_broker}:{args.mqtt_port}")
    if net_iface:
        print(f"Network interface: {net_iface}" + (f" -> {detected_ip}" if detected_ip else " (IP not detected)"))
    if detected_ip and args.mqtt_broker != detected_ip:
        print(f"[MQTT] Warning: broker arg {args.mqtt_broker} differs from {net_iface} IP {detected_ip}")
    print(
        f"MQTT movement topic: {args.mqtt_topic}"
        if not args.disable_mqtt
        else "MQTT movement publishing disabled"
    )
    if not args.disable_mqtt:
        print(f"MQTT dashboard status topic: {args.mqtt_status_topic}")
    t0 = time.time()
    frames = 0
    fps: Optional[float] = None
    show_debug = False
    movement_command = MOVEMENT_IDLE
    movement_error_x = 0.0
    motion_state = TrackingMotionState()
    mqtt_publisher: Optional[MqttMovementPublisher] = None

    if args.disable_mqtt:
        print("[MQTT] Disabled by flag (--disable-mqtt)")
    elif mqtt is None:
        print("[MQTT] paho-mqtt is not installed. Movement commands will not be published.")
    else:
        try:
            mqtt_publisher = MqttMovementPublisher(
                broker_host=args.mqtt_broker,
                broker_port=args.mqtt_port,
                topic=args.mqtt_topic,
                status_topic=args.mqtt_status_topic,
                client_id=args.mqtt_client_id,
                min_publish_interval=args.mqtt_min_interval,
                status_min_publish_interval=args.mqtt_status_min_interval,
                keepalive_interval=args.mqtt_keepalive_sec,
            )
            mqtt_publisher.publish(MOVEMENT_IDLE, force=True)
        except Exception as e:
            print(f"[MQTT] Failed to initialize publisher: {e}")
            mqtt_publisher = None
    
    # Face locking state
    face_lock: Optional[FaceLock] = None
    lock_timeout_sec = float(args.lock_timeout_sec)
    
    # Face selection for locking (stable track id, not frame index)
    selected_track_id: Optional[int] = None
    locked_track_id: Optional[int] = None
    potential_face_to_lock: Optional[Tuple[str, np.ndarray, np.ndarray, float, float]] = None

    ui_cfg = get_ui_config()
    face_stabilizer = FaceTrackStabilizer(
        bbox_alpha=float(ui_cfg["bbox_smooth_alpha"]),
        kps_alpha=float(ui_cfg["kps_smooth_alpha"]),
        display_alpha=float(ui_cfg.get("display_smooth_alpha", 0.14)),
        match_max_px=float(ui_cfg["track_match_max_px"]),
        max_missed_frames=int(ui_cfg.get("track_max_missed_frames", 10)),
        persist_max_missed_frames=int(ui_cfg.get("track_persist_max_missed_frames", 36)),
    )
    locked_reacquire_delay = int(ui_cfg.get("locked_reacquire_delay_frames", 4))
    locked_roi_pad_x = float(ui_cfg.get("locked_roi_pad_x", 0.90))
    locked_roi_pad_y = float(ui_cfg.get("locked_roi_pad_y", 0.55))
    locked_roi_shift_factor = float(ui_cfg.get("locked_roi_shift_factor", 0.35))
    locked_anchor_kps: Optional[np.ndarray] = None
    locked_track_missing_frames = 0
    smoothing_window = int(ui_cfg["embedding_smooth_window"])
    label_smoothing_window = int(ui_cfg["label_smooth_window"])
    frame_idx = 0
    prev_movement_command = MOVEMENT_IDLE
    prev_lock_phase = ""
    prev_locked_face_found = False
    session_logger = FileSessionLogger()
    session_logger.start()
    print(f"[Log] Session log: {session_logger.session_file}")

    evidence_logger = EvidenceLogger(LOGS_DIR)
    evidence_path = evidence_logger.start()
    print(f"[Evidence] JSONL log: {evidence_path}")

    prev_other_faces_count = 0
    last_lock_distance: Optional[float] = None
    last_lock_similarity: Optional[float] = None
    evidence_snapshot_frames = int(max(1, args.evidence_snapshot_frames))

    window_name = "Speaker Lock + MQTT Track"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    show_fullscreen = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            h, w = frame.shape[:2]
            
            raw_faces = det.detect(frame, max_faces=int(args.max_faces))
            persist_ids = {locked_track_id} if locked_track_id is not None else None
            stable_tracks = face_stabilizer.update(
                raw_faces, w, h, persist_track_ids=persist_ids
            )

            if face_lock and locked_track_id is not None:
                anchor_kps = locked_anchor_kps
                locked_track = face_stabilizer.get_track(locked_track_id)
                if locked_track is not None:
                    anchor_kps = locked_track.det.kps
                if anchor_kps is not None:
                    shift_x = locked_roi_shift_px(
                        anchor_kps,
                        prev_movement_command,
                        locked_roi_shift_factor,
                    )
                    chased = det.detect_locked_roi(
                        frame,
                        anchor_kps,
                        pad_x=locked_roi_pad_x,
                        pad_y=locked_roi_pad_y,
                        shift_x=shift_x,
                    )
                    if chased is not None:
                        face_stabilizer.force_update_track(locked_track_id, chased, w, h)
                        locked_anchor_kps = chased.kps.astype(np.float32)
                stable_tracks = face_stabilizer.active_tracks()

            vis = frame
            
            # compute fps
            frames += 1
            dt = time.time() - t0
            if dt >= 1.0:
                fps = frames / dt
                frames = 0
                t0 = time.time()
            
            thumb = 112
            pad = 8
            x0 = w - thumb - pad
            y0 = 80
            shown = 0
            
            # Check if we should unlock due to timeout
            current_time = time.time()
            if (
                lock_timeout_sec > 0.0
                and face_lock
                and (current_time - face_lock.last_seen) > lock_timeout_sec
            ):
                save_action_history(face_lock.target_name, face_lock.history, session_logger=session_logger)
                session_logger.on_unlock(face_lock.target_name)
                evidence_logger.log_speaker_unlocked(face_lock.target_name, timestamp=current_time)
                print(f"[FaceLock] Timeout - Unlocked {face_lock.target_name}")
                face_lock = None
                selected_track_id = None
                locked_track_id = None
                locked_anchor_kps = None
                locked_track_missing_frames = 0
                potential_face_to_lock = None
                motion_state = TrackingMotionState()
                if mqtt_publisher is not None:
                    mqtt_publisher.publish(MOVEMENT_IDLE, force=True)
            
            active_track_ids = {t.track_id for t in stable_tracks}
            if selected_track_id is not None and selected_track_id not in active_track_ids:
                selected_track_id = None
                potential_face_to_lock = None

            locked_face_found = False
            locked_face_kps: Optional[np.ndarray] = None

            if face_lock and locked_track_id is not None:
                if locked_track_id in active_track_ids:
                    locked_track_missing_frames = 0
                else:
                    locked_track_missing_frames += 1
            else:
                locked_track_missing_frames = 0

            if face_lock:
                need_reacquire = locked_track_id is None or (
                    locked_track_id not in active_track_ids
                    and locked_track_missing_frames >= locked_reacquire_delay
                )
                if need_reacquire and stable_tracks:
                    reacquired = find_locked_track_by_identity(
                        stable_tracks, frame, face_lock, embedder, matcher
                    )
                    if reacquired is not None:
                        print("[FaceLock] Located — STOP_HOLD then CENTERING")
                        locked_track_id = reacquired.track_id
                        last_lock_distance = reacquired.distance
                        last_lock_similarity = reacquired.similarity
                        _enter_stop_hold_phase(motion_state, int(args.stop_hold_frames))
                        locked_track_missing_frames = 0
                        if face_lock is not None:
                            details = (
                                f"Locked face reacquired during search "
                                f"(dist={reacquired.distance:.3f} sim={reacquired.similarity:.3f})"
                            )
                            record_face_lock_action(
                                face_lock,
                                Action(
                                    ActionType.FACE_REACQUIRED,
                                    current_time,
                                    details,
                                ),
                                session_logger,
                            )
                            evidence_logger.log_face_reacquired(
                                face_lock.target_name,
                                reacquired.distance,
                                reacquired.similarity,
                                matcher.dist_thresh,
                                timestamp=current_time,
                            )

            if face_lock and locked_track_id is not None:
                other_tracks = [t for t in stable_tracks if t.track_id != locked_track_id]
                other_count = len(other_tracks)
                if other_count > prev_other_faces_count:
                    for track in other_tracks:
                        evidence_logger.log_other_face_detected(
                            face_lock.target_name,
                            other_label=track.cached_label or "Unknown",
                            faces_count=len(stable_tracks),
                            other_faces_count=other_count,
                            timestamp=current_time,
                        )
                prev_other_faces_count = other_count
            else:
                prev_other_faces_count = 0
            
            for display_idx, track in enumerate(stable_tracks, start=1):
                f_draw = track.draw_det()
                f = track.det
                tid = track.track_id
                is_locked_face = False
                aligned: Optional[np.ndarray] = None
                emb: Optional[np.ndarray] = None

                # Locked mode: only track position for the locked face (skip ArcFace).
                if face_lock and locked_track_id is not None and tid == locked_track_id:
                    if track.missed_frames > 0:
                        continue
                    is_locked_face = True
                    label = face_lock.target_name
                    line1 = f"{label} (LOCKED)"
                    actions = face_lock.update_position(f.kps)
                    face_lock.history.extend(actions)
                    for action in actions:
                        session_logger.on_action(action)
                        print(f"[Action] {action.type.name}: {action.details}")
                    locked_face_found = True
                    locked_face_kps = f.kps.copy()
                    locked_anchor_kps = f.kps.astype(np.float32)
                    if frame_idx % evidence_snapshot_frames == 0:
                        aligned_lock, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
                        emb_lock = embedder.embed(aligned_lock)
                        last_lock_distance = float(cosine_distance(emb_lock, face_lock.target_emb))
                        last_lock_similarity = float(1.0 - last_lock_distance)
                    line2 = "tracking"
                    mr_accepted = True
                elif face_lock and locked_track_id is not None:
                    continue
                elif (
                    not face_lock
                    and selected_track_id is not None
                    and tid != selected_track_id
                ):
                    draw_face_annotation(
                        vis,
                        f_draw.x1,
                        f_draw.y1,
                        f_draw.x2,
                        f_draw.y2,
                        title=track.cached_label or "face",
                        subtitle="",
                        kind="other",
                    )
                    continue
                else:
                    priority_track = (
                        selected_track_id is None or tid == selected_track_id
                    )
                    use_cache = (
                        not priority_track
                        and track.cached_emb is not None
                        and (frame_idx % max(1, int(args.embed_interval))) != 0
                    )
                    if use_cache:
                        emb = track.cached_emb
                        stable_label = track.cached_label
                        line2 = track.cached_line2
                        mr_accepted = track.cached_accepted
                    else:
                        aligned, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
                        emb_raw = embedder.embed(aligned)
                        track.embedding_history.append(emb_raw)
                        if len(track.embedding_history) > smoothing_window:
                            track.embedding_history.pop(0)
                        if track.embedding_history:
                            emb_stack = np.stack(track.embedding_history, axis=0)
                            emb_smooth = emb_stack.mean(axis=0)
                            emb_smooth = emb_smooth / (np.linalg.norm(emb_smooth) + 1e-12)
                            emb = emb_smooth.astype(np.float32)
                        else:
                            emb = emb_raw
                        mr = matcher.match(emb)
                        raw_label = mr.name if mr.name is not None and mr.accepted else "Unknown"
                        track.label_history.append(raw_label)
                        if len(track.label_history) > label_smoothing_window:
                            track.label_history.pop(0)
                        hist = track.label_history
                        if hist:
                            uniq = set(hist)
                            majority_label = max(uniq, key=hist.count)
                            unknown_count = hist.count("Unknown")
                            unknown_ratio = unknown_count / len(hist)
                            if majority_label != "Unknown" and unknown_ratio < 0.5:
                                stable_label = majority_label
                            else:
                                stable_label = "Unknown"
                        else:
                            stable_label = raw_label
                        track.cached_label = stable_label
                        track.cached_line2 = f"dist={mr.distance:.3f} sim={mr.similarity:.3f}"
                        track.cached_accepted = mr.accepted
                        track.cached_emb = emb
                        line2 = track.cached_line2
                        mr_accepted = mr.accepted

                    label = track.cached_label if use_cache else stable_label
                    line1 = label
                    status = ""
                
                is_selected = (selected_track_id == tid) if selected_track_id is not None else False
                
                if (
                    selected_track_id is None
                    and not face_lock
                    and emb is not None
                    and mr_accepted
                    and label != "Unknown"
                ):
                    selected_track_id = tid
                    is_selected = True
                    lock_dist, lock_sim = (
                        (mr.distance, mr.similarity)
                        if not use_cache
                        else _parse_dist_sim(track.cached_line2)
                    )
                    potential_face_to_lock = (label, emb, f.kps, lock_dist, lock_sim)
                
                # Update potential lock target if this is the selected face
                if is_selected and not face_lock and emb is not None:
                    if mr_accepted and label != "Unknown":
                        lock_dist, lock_sim = (
                            (mr.distance, mr.similarity)
                            if not use_cache
                            else _parse_dist_sim(track.cached_line2)
                        )
                        potential_face_to_lock = (label, emb, f.kps, lock_dist, lock_sim)
                    else:
                        potential_face_to_lock = None
                
                if is_locked_face:
                    kind = "locked"
                elif is_selected:
                    kind = "selected"
                elif mr_accepted:
                    kind = "known"
                else:
                    kind = "unknown"
                hint = ""
                if is_selected and not face_lock and potential_face_to_lock:
                    hint = f"L to lock {potential_face_to_lock[0]}"
                draw_face_annotation(
                    vis,
                    f_draw.x1,
                    f_draw.y1,
                    f_draw.x2,
                    f_draw.y2,
                    title=line1,
                    subtitle=line2,
                    kind=kind,
                    hint=hint,
                )
                
                # aligned preview thumbnails (stack)
                if args.show_thumbnails and aligned is not None and y0 + thumb <= h and shown < 4:
                    vis[y0:y0 + thumb, x0:x0 + thumb] = aligned
                    draw_text_with_shadow(
                        vis,
                        f"{display_idx}:{label}",
                        (x0, y0 - 6),
                        0.6,
                        TEXT,
                        1,
                    )
                    y0 += thumb + pad
                    shown += 1
                
                if show_debug:
                    dbg = f"kpsLeye=({f.kps[0,0]:.0f},{f.kps[0,1]:.0f})"
                    draw_text_with_shadow(vis, dbg, (w - 210, 98 + display_idx * 18), 0.5, TEXT, 1)

            # Movement command for ESP servo (smooth track / hold / directed search)
            if face_lock:
                movement_command, movement_error_x = resolve_locked_movement(
                    face_lock=face_lock,
                    locked_face_found=locked_face_found,
                    locked_face_kps=locked_face_kps,
                    frame_width=w,
                    current_time=current_time,
                    state=motion_state,
                    deadzone_px=args.deadzone_px,
                    center_exit_hysteresis_px=args.center_exit_hysteresis_px,
                    error_smooth_alpha=args.error_smooth_alpha,
                    command_confirm_frames=args.command_confirm_frames,
                    loss_hold_sec=args.loss_hold_sec,
                    search_delay_sec=args.search_delay_sec,
                    search_chase_sec=args.search_chase_sec,
                    stop_hold_frames=int(args.stop_hold_frames),
                    centering_lock_frames=int(args.centering_lock_frames),
                    centering_error_alpha=float(args.centering_error_alpha),
                    centering_confirm_frames=int(args.centering_confirm_frames),
                    centering_soft_zone_px=float(args.centering_soft_zone_px),
                    centering_slow_zone_px=float(args.centering_slow_zone_px),
                    tracking_soft_zone_px=float(args.tracking_soft_zone_px),
                    slow_pulse_interval=int(args.slow_pulse_interval_frames),
                )
            else:
                motion_state = TrackingMotionState()
                movement_command = MOVEMENT_IDLE
                movement_error_x = 0.0

            if mqtt_publisher is not None:
                if motion_state.lock_phase in (LOCK_PHASE_STOP_HOLD, LOCK_PHASE_CENTERING):
                    mqtt_publisher.min_publish_interval = float(args.mqtt_centering_min_interval)
                    mqtt_publisher.keepalive_interval = float(args.mqtt_keepalive_sec)
                elif movement_command == MOVEMENT_SEARCH:
                    mqtt_publisher.min_publish_interval = float(args.mqtt_search_min_interval)
                    mqtt_publisher.keepalive_interval = float(args.mqtt_search_keepalive_sec)
                else:
                    mqtt_publisher.min_publish_interval = float(args.mqtt_min_interval)
                    mqtt_publisher.keepalive_interval = float(args.mqtt_keepalive_sec)

                entered_stop_hold = (
                    prev_lock_phase != LOCK_PHASE_STOP_HOLD
                    and motion_state.lock_phase == LOCK_PHASE_STOP_HOLD
                )
                entering_search_motion = (
                    movement_command in (MOVEMENT_LEFT, MOVEMENT_RIGHT, MOVEMENT_SEARCH)
                    and prev_movement_command not in (MOVEMENT_LEFT, MOVEMENT_RIGHT, MOVEMENT_SEARCH)
                    and motion_state.lock_phase == LOCK_PHASE_LOCATING
                )
                force_mqtt = (
                    (prev_movement_command == MOVEMENT_SEARCH
                     and movement_command != MOVEMENT_SEARCH)
                    or entered_stop_hold
                    or entering_search_motion
                    or (movement_command == MOVEMENT_SEARCH
                        and prev_movement_command != MOVEMENT_SEARCH)
                )
                mqtt_published = mqtt_publisher.publish(movement_command, force=force_mqtt)
                if mqtt_published:
                    evidence_logger.log_mqtt_published(
                        movement_command,
                        face_lock.target_name if face_lock else None,
                        motion_state.lock_phase,
                        movement_error_x,
                        locked_face_found,
                        timestamp=current_time,
                    )
                mqtt_publisher.publish_status(
                    build_dashboard_status(
                        movement_command=movement_command,
                        movement_error_x=movement_error_x,
                        face_lock=face_lock,
                        faces_count=len(stable_tracks),
                        locked_face_found=locked_face_found,
                        fps=fps,
                        threshold=matcher.dist_thresh,
                        provider_name=provider_name,
                        lock_phase=motion_state.lock_phase,
                    )
                )

            if movement_command != prev_movement_command:
                session_logger.write("MQTT", movement_command)
                if face_lock is not None and movement_command in (
                    MOVEMENT_SEARCH,
                    MOVEMENT_CENTER,
                    MOVEMENT_IDLE,
                ):
                    record_face_lock_action(
                        face_lock,
                        Action(
                            ActionType.MOVEMENT,
                            current_time,
                            f"MQTT command: {movement_command}",
                        ),
                        session_logger,
                    )
            if motion_state.lock_phase != prev_lock_phase:
                session_logger.write("PHASE", motion_state.lock_phase)
                if face_lock is not None:
                    record_face_lock_action(
                        face_lock,
                        Action(
                            ActionType.PHASE_CHANGE,
                            current_time,
                            f"Phase: {motion_state.lock_phase}",
                        ),
                        session_logger,
                    )
            if (
                face_lock is not None
                and prev_locked_face_found
                and not locked_face_found
            ):
                record_face_lock_action(
                    face_lock,
                    Action(
                        ActionType.FACE_LOST,
                        current_time,
                        "Locked face left frame — starting search",
                    ),
                    session_logger,
                )
                evidence_logger.log_occlusion_start(
                    face_lock.target_name,
                    motion_state.lock_phase,
                    timestamp=current_time,
                )
            if (
                face_lock is not None
                and not prev_locked_face_found
                and locked_face_found
            ):
                evidence_logger.log_occlusion_end(
                    face_lock.target_name,
                    distance=last_lock_distance,
                    similarity=last_lock_similarity,
                    timestamp=current_time,
                )

            if frame_idx % evidence_snapshot_frames == 0:
                other_count_snap = 0
                if face_lock and locked_track_id is not None:
                    other_count_snap = sum(
                        1 for t in stable_tracks if t.track_id != locked_track_id
                    )
                evidence_logger.log_track_snapshot(
                    frame_idx=frame_idx,
                    speaker_id=face_lock.target_name if face_lock else None,
                    faces_count=len(stable_tracks),
                    other_faces_count=other_count_snap,
                    locked_face_found=locked_face_found,
                    phase=motion_state.lock_phase,
                    mqtt_command=movement_command,
                    error_x=movement_error_x,
                    distance=last_lock_distance,
                    similarity=last_lock_similarity,
                    timestamp=current_time,
                )

            prev_movement_command = movement_command
            prev_lock_phase = motion_state.lock_phase
            prev_locked_face_found = locked_face_found

            last_action_text = None
            if face_lock and face_lock.history:
                act = face_lock.history[-1]
                last_action_text = f"{act.type.name}: {act.details}"
            sel_num = (
                _track_display_index(stable_tracks, selected_track_id)
                if selected_track_id is not None
                else None
            )
            draw_mqtt_hud(
                vis,
                num_ids=len(matcher._names),
                threshold=matcher.dist_thresh,
                fps=fps,
                face_lock_name=face_lock.target_name if face_lock else None,
                lock_phase=motion_state.lock_phase,
                movement_command=movement_command,
                movement_error_x=movement_error_x,
                locked_face_found=locked_face_found,
                n_faces=len(stable_tracks),
                selected_num=sel_num,
                last_action=last_action_text,
                frame_width=w,
                deadzone_px=float(args.deadzone_px),
            )

            # Handle key presses
            key_raw = cv2.waitKey(1)
            key = key_raw & 0xFF
            
            # Handle arrow keys and navigation
            # Arrow keys in OpenCV: when key==0 or 224, the next byte contains the arrow key code
            # Left=75, Right=77, Up=72, Down=80
            # Also support 'a' for left, 'f' for right (to avoid conflict with 'd' for debug)
            arrow_key = None
            if key == 0 or key == 224:  # Extended key indicator
                # Get the actual arrow key code from the next byte
                arrow_key = (key_raw >> 8) & 0xFF
            
            if arrow_key == 75 or key == ord('a'):  # Left arrow or 'a' - previous face
                if not face_lock and stable_tracks:
                    if selected_track_id is None:
                        selected_track_id = stable_tracks[-1].track_id
                    else:
                        idx = next(
                            (i for i, t in enumerate(stable_tracks) if t.track_id == selected_track_id),
                            0,
                        )
                        selected_track_id = stable_tracks[(idx - 1) % len(stable_tracks)].track_id
                    potential_face_to_lock = None
                    sel_num = _track_display_index(stable_tracks, selected_track_id)
                    print(f"[FaceSelect] Selected face {sel_num}/{len(stable_tracks)}")
            elif arrow_key == 77 or key == ord('f'):  # Right arrow or 'f' - next face
                if not face_lock and stable_tracks:
                    if selected_track_id is None:
                        selected_track_id = stable_tracks[0].track_id
                    else:
                        idx = next(
                            (i for i, t in enumerate(stable_tracks) if t.track_id == selected_track_id),
                            0,
                        )
                        selected_track_id = stable_tracks[(idx + 1) % len(stable_tracks)].track_id
                    potential_face_to_lock = None
                    sel_num = _track_display_index(stable_tracks, selected_track_id)
                    print(f"[FaceSelect] Selected face {sel_num}/{len(stable_tracks)}")
            
            if key == ord("q"):  # Quit
                break
            elif key == ord("r"):  # Reload DB
                matcher.reload_from(db_path)
                print(f"[recognize] reloaded DB: {len(matcher._names)} identities")
            elif key in (ord("+"), ord("=")):  # Increase threshold
                matcher.dist_thresh = float(min(1.20, matcher.dist_thresh + 0.01))
                print(f"[recognize] thr(dist)={matcher.dist_thresh:.2f} (sim~{1.0-matcher.dist_thresh:.2f})")
            elif key == ord("-"):  # Decrease threshold
                matcher.dist_thresh = float(max(0.05, matcher.dist_thresh - 0.01))
                print(f"[recognize] thr(dist)={matcher.dist_thresh:.2f} (sim~{1.0-matcher.dist_thresh:.2f})")
            elif key == ord("d"):  # Toggle debug
                show_debug = not show_debug
                print(f"[recognize] debug overlay: {'ON' if show_debug else 'OFF'}")
            elif key == ord("v"):  # Toggle fullscreen
                show_fullscreen = not show_fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if show_fullscreen else cv2.WINDOW_NORMAL,
                )
                print(f"[UI] Fullscreen: {'ON' if show_fullscreen else 'OFF'}")
            elif key == ord('l'):  # Lock/unlock face
                if face_lock:  # Unlock if already locked
                    save_action_history(face_lock.target_name, face_lock.history, session_logger=session_logger)
                    session_logger.on_unlock(face_lock.target_name)
                    evidence_logger.log_speaker_unlocked(face_lock.target_name, timestamp=current_time)
                    print(f"[FaceLock] Unlocked {face_lock.target_name}")
                    face_lock = None
                    selected_track_id = None
                    locked_track_id = None
                    locked_anchor_kps = None
                    locked_track_missing_frames = 0
                    potential_face_to_lock = None
                    last_lock_distance = None
                    last_lock_similarity = None
                    prev_other_faces_count = 0
                    motion_state = TrackingMotionState()
                    if mqtt_publisher is not None:
                        mqtt_publisher.publish(MOVEMENT_IDLE, force=True)
                # Only allow locking if we have a selected recognized face
                elif potential_face_to_lock and potential_face_to_lock[0] is not None:
                    name, emb, kps, lock_dist, lock_sim = potential_face_to_lock
                    face_lock = FaceLock(
                        target_name=name,
                        target_emb=emb,
                        last_seen=current_time
                    )
                    face_lock.update_position(kps)  # Initialize position tracking
                    lock_details = (
                        f"Face locked: {name} "
                        f"(dist={lock_dist:.3f} sim={lock_sim:.3f})"
                    )
                    lock_action = Action(
                        ActionType.FACE_LOCKED,
                        current_time,
                        lock_details,
                    )
                    face_lock.history.append(lock_action)
                    session_logger.on_lock(name, lock_details)
                    session_logger.on_action(lock_action)
                    last_lock_distance = float(lock_dist)
                    last_lock_similarity = float(lock_sim)
                    evidence_logger.log_speaker_locked(
                        name,
                        lock_dist,
                        lock_sim,
                        matcher.dist_thresh,
                        timestamp=current_time,
                    )
                    locked_track_id = selected_track_id
                    for track in stable_tracks:
                        if track.track_id == locked_track_id:
                            locked_anchor_kps = track.det.kps.astype(np.float32)
                            break
                    locked_track_missing_frames = 0
                    prev_locked_face_found = True
                    motion_state = TrackingMotionState(lock_phase=LOCK_PHASE_CENTERING)
                    _enter_centering_phase(motion_state)
                    sel_num = _track_display_index(stable_tracks, selected_track_id) if selected_track_id is not None else None
                    print(f"[FaceLock] Locked onto {name} — CENTERING (face {sel_num if sel_num is not None else '?'})")
                    # Keep selection for visual feedback, but locking is done
            
            cv2.imshow(window_name, vis)
    finally:
        evidence_logger.shutdown(face_lock.target_name if face_lock else None)
        print(f"[Evidence] JSONL log: {evidence_path}")
        session_logger.shutdown(face_lock)
        if face_lock is not None:
            print(f"[Log] Lock history saved under logs/")
        print(f"[Log] Session log: {session_logger.session_file}")
        if mqtt_publisher is not None:
            mqtt_publisher.publish(MOVEMENT_IDLE, force=True)
            mqtt_publisher.publish_status(
                {
                    "timestamp": time.time(),
                    "movement": MOVEMENT_IDLE,
                    "error_x": 0.0,
                    "locked": False,
                    "target": None,
                    "locked_face_found": False,
                    "faces": 0,
                    "fps": None,
                    "threshold": round(float(matcher.dist_thresh), 3),
                    "provider": provider_name,
                    "shutdown": True,
                },
                force=True,
            )
            mqtt_publisher.close()
        det.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
