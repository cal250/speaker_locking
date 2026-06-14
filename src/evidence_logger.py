"""Structured JSONL evidence log for speaker-lock validation and assessment."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def _utc_iso(ts: Optional[float] = None) -> str:
    t = time.time() if ts is None else float(ts)
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class EvidenceLogger:
    """Append-only JSONL evidence stream under logs/evidence_*.jsonl."""

    def __init__(self, logs_dir: Path):
        self.logs_dir = logs_dir
        self.file_path: Optional[Path] = None
        self._frame_idx = 0

    def start(self, session_name: str = "recognize_mqtt") -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = self.logs_dir / f"evidence_{stamp}.jsonl"
        self.log_event(
            "SESSION_START",
            session=session_name,
            message="Evidence logging started",
        )
        return self.file_path

    def log_event(self, event_type: str, timestamp: Optional[float] = None, **fields: Any) -> None:
        if self.file_path is None:
            return
        ts = time.time() if timestamp is None else float(timestamp)
        record: Dict[str, Any] = {
            "event": event_type,
            "timestamp": ts,
            "timestamp_iso": _utc_iso(ts),
        }
        for key, value in fields.items():
            if value is not None:
                record[key] = value
        with open(self.file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":"), default=_json_default))
            f.write("\n")

    def log_speaker_locked(
        self,
        speaker_id: str,
        distance: float,
        similarity: float,
        threshold: float,
        timestamp: Optional[float] = None,
    ) -> None:
        self.log_event(
            "SPEAKER_LOCKED",
            timestamp=timestamp,
            speaker_id=speaker_id,
            distance=round(float(distance), 4),
            similarity=round(float(similarity), 4),
            threshold=round(float(threshold), 4),
            accepted=bool(distance <= threshold),
        )

    def log_speaker_unlocked(self, speaker_id: str, timestamp: Optional[float] = None) -> None:
        self.log_event("SPEAKER_UNLOCKED", timestamp=timestamp, speaker_id=speaker_id)

    def log_face_reacquired(
        self,
        speaker_id: str,
        distance: float,
        similarity: float,
        threshold: float,
        timestamp: Optional[float] = None,
    ) -> None:
        self.log_event(
            "FACE_REACQUIRED",
            timestamp=timestamp,
            speaker_id=speaker_id,
            distance=round(float(distance), 4),
            similarity=round(float(similarity), 4),
            threshold=round(float(threshold), 4),
            accepted=bool(distance <= threshold),
        )

    def log_other_face_detected(
        self,
        speaker_id: str,
        other_label: str,
        faces_count: int,
        other_faces_count: int,
        timestamp: Optional[float] = None,
    ) -> None:
        self.log_event(
            "OTHER_FACE_DETECTED",
            timestamp=timestamp,
            speaker_id=speaker_id,
            other_label=other_label,
            faces_count=int(faces_count),
            other_faces_count=int(other_faces_count),
        )

    def log_occlusion_start(self, speaker_id: str, phase: str, timestamp: Optional[float] = None) -> None:
        self.log_event(
            "OCCLUSION_START",
            timestamp=timestamp,
            speaker_id=speaker_id,
            phase=phase,
        )

    def log_occlusion_end(
        self,
        speaker_id: str,
        distance: Optional[float] = None,
        similarity: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        fields: Dict[str, Any] = {"speaker_id": speaker_id}
        if distance is not None:
            fields["distance"] = round(float(distance), 4)
        if similarity is not None:
            fields["similarity"] = round(float(similarity), 4)
        self.log_event("OCCLUSION_END", timestamp=timestamp, **fields)

    def log_mqtt_published(
        self,
        command: str,
        speaker_id: Optional[str],
        phase: str,
        error_x: float,
        locked_face_found: bool,
        timestamp: Optional[float] = None,
    ) -> None:
        self.log_event(
            "MQTT_PUBLISHED",
            timestamp=timestamp,
            mqtt_command=command,
            speaker_id=speaker_id,
            phase=phase,
            error_x=round(float(error_x), 2),
            locked_face_found=bool(locked_face_found),
        )

    def log_track_snapshot(
        self,
        *,
        frame_idx: int,
        speaker_id: Optional[str],
        faces_count: int,
        other_faces_count: int,
        locked_face_found: bool,
        phase: str,
        mqtt_command: str,
        error_x: float,
        distance: Optional[float] = None,
        similarity: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        self.log_event(
            "TRACK_SNAPSHOT",
            timestamp=timestamp,
            frame_idx=int(frame_idx),
            speaker_id=speaker_id,
            faces_count=int(faces_count),
            other_faces_count=int(other_faces_count),
            locked_face_found=bool(locked_face_found),
            phase=phase,
            mqtt_command=mqtt_command,
            error_x=round(float(error_x), 2),
            distance=round(float(distance), 4) if distance is not None else None,
            similarity=round(float(similarity), 4) if similarity is not None else None,
        )

    def shutdown(self, speaker_id: Optional[str] = None) -> None:
        self.log_event("SESSION_END", speaker_id=speaker_id, message="Evidence logging stopped")


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_evidence_records(path: Path) -> list[Dict[str, Any]]:
    records: list[Dict[str, Any]] = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records
