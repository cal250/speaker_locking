"""Stable multi-face tracking with smoothed boxes and landmarks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


@dataclass
class FaceDet:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    kps: np.ndarray  # (5,2) float32


@dataclass
class StableFaceTrack:
    track_id: int
    det: FaceDet
    display_det: Optional[FaceDet] = None
    embedding_history: List[np.ndarray] = field(default_factory=list)
    label_history: List[str] = field(default_factory=list)
    missed_frames: int = 0
    cached_label: str = "Unknown"
    cached_line2: str = ""
    cached_accepted: bool = False
    cached_emb: Optional[np.ndarray] = None

    def draw_det(self) -> FaceDet:
        return self.display_det if self.display_det is not None else self.det


def eye_center(kps: np.ndarray) -> Tuple[float, float]:
    k = kps.astype(np.float32)
    return (0.5 * (float(k[0, 0]) + float(k[1, 0])), 0.5 * (float(k[0, 1]) + float(k[1, 1])))


def clip_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = int(max(0, min(w - 1, round(x1))))
    y1 = int(max(0, min(h - 1, round(y1))))
    x2 = int(max(0, min(w - 1, round(x2))))
    y2 = int(max(0, min(h - 1, round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def bbox_from_5pt(kps: np.ndarray) -> np.ndarray:
    k = kps.astype(np.float32)
    le, re = k[0], k[1]
    eye_mid_x = 0.5 * (le[0] + re[0])
    eye_mid_y = 0.5 * (le[1] + re[1])
    eye_dist = float(max(np.linalg.norm(re - le), 12.0))
    cx = eye_mid_x
    cy = eye_mid_y + 0.30 * eye_dist
    half_w = 0.78 * eye_dist
    y1 = cy - 1.05 * eye_dist
    y2 = cy + 0.82 * eye_dist
    x1 = cx - half_w
    x2 = cx + half_w
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def face_det_from_kps(kps: np.ndarray, frame_w: int, frame_h: int, score: float = 1.0) -> FaceDet:
    bb = bbox_from_5pt(kps)
    x1, y1, x2, y2 = clip_xyxy(bb[0], bb[1], bb[2], bb[3], frame_w, frame_h)
    return FaceDet(x1=x1, y1=y1, x2=x2, y2=y2, score=score, kps=kps.astype(np.float32))


def tracks_left_to_right(tracks: List[StableFaceTrack]) -> List[StableFaceTrack]:
    return sorted(tracks, key=lambda t: 0.5 * (t.det.x1 + t.det.x2))


def locked_roi_shift_px(
    anchor_kps: np.ndarray,
    pan_direction: str,
    shift_factor: float = 0.35,
) -> float:
    """Shift chase ROI as the camera pans so landmarks stay inside the search window."""
    eye_span = float(max(np.linalg.norm(anchor_kps[1] - anchor_kps[0]), 12.0))
    mag = eye_span * float(shift_factor)
    direction = str(pan_direction).upper()
    if direction in ("LEFT", "MOVEMENT_LEFT"):
        return mag
    if direction in ("RIGHT", "MOVEMENT_RIGHT"):
        return -mag
    return 0.0


def locked_roi_bounds(
    anchor_kps: np.ndarray,
    frame_w: int,
    frame_h: int,
    pad_x: float = 0.90,
    pad_y: float = 0.55,
    shift_x: float = 0.0,
) -> Tuple[int, int, int, int]:
    bb = bbox_from_5pt(anchor_kps)
    x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2) + shift_x
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * bw * (1.0 + 2.0 * pad_x)
    half_h = 0.5 * bh * (1.0 + 2.0 * pad_y)
    return clip_xyxy(cx - half_w, cy - half_h, cx + half_w, cy + half_h, frame_w, frame_h)


class FaceTrackStabilizer:
    """Keep stable track IDs; smooth landmarks, boxes, and on-screen display."""

    def __init__(
        self,
        bbox_alpha: float = 0.18,
        kps_alpha: float = 0.24,
        display_alpha: float = 0.14,
        match_max_px: float = 120.0,
        max_missed_frames: int = 10,
        persist_max_missed_frames: int = 36,
    ):
        self.bbox_alpha = float(max(0.05, min(1.0, bbox_alpha)))
        self.kps_alpha = float(max(0.05, min(1.0, kps_alpha)))
        self.display_alpha = float(max(0.05, min(1.0, display_alpha)))
        self.match_max_px = float(max(20.0, match_max_px))
        self.max_missed_frames = int(max(1, max_missed_frames))
        self.persist_max_missed_frames = int(max(max_missed_frames, persist_max_missed_frames))
        self._tracks: Dict[int, StableFaceTrack] = {}
        self._next_track_id = 1

    @staticmethod
    def _center(det: FaceDet) -> Tuple[float, float]:
        return eye_center(det.kps)

    def _blend_det(self, prev: FaceDet, new: FaceDet, kps_alpha: float, bbox_alpha: float) -> FaceDet:
        pk = prev.kps.astype(np.float32)
        nk = new.kps.astype(np.float32)
        kps = pk * (1.0 - kps_alpha) + nk * kps_alpha
        raw = face_det_from_kps(kps, 10_000, 10_000, score=max(prev.score, new.score))
        x1 = int(round((1.0 - bbox_alpha) * prev.x1 + bbox_alpha * raw.x1))
        y1 = int(round((1.0 - bbox_alpha) * prev.y1 + bbox_alpha * raw.y1))
        x2 = int(round((1.0 - bbox_alpha) * prev.x2 + bbox_alpha * raw.x2))
        y2 = int(round((1.0 - bbox_alpha) * prev.y2 + bbox_alpha * raw.y2))
        return FaceDet(x1=x1, y1=y1, x2=x2, y2=y2, score=raw.score, kps=kps)

    def _smooth_det(self, prev: FaceDet, new: FaceDet, frame_w: int, frame_h: int) -> FaceDet:
        ka = self.kps_alpha
        ba = self.bbox_alpha
        pk = prev.kps.astype(np.float32)
        nk = new.kps.astype(np.float32)
        eye_span = float(max(np.linalg.norm(pk[1] - pk[0]), 12.0))
        ecx_prev, ecy_prev = eye_center(pk)
        ecx_new, ecy_new = eye_center(nk)
        jump = float(np.hypot(ecx_new - ecx_prev, ecy_new - ecy_prev))
        if jump > 0.20 * eye_span:
            ka = min(ka, 0.10)
            ba = min(ba, 0.08)
        else:
            prev_eye = float(np.linalg.norm(pk[1] - pk[0]))
            new_eye = float(np.linalg.norm(nk[1] - nk[0]))
            if prev_eye > 1.0 and abs(new_eye - prev_eye) / prev_eye > 0.28:
                ka *= 0.45
                ba *= 0.45

        blended = self._blend_det(prev, new, ka, ba)
        x1, y1, x2, y2 = clip_xyxy(blended.x1, blended.y1, blended.x2, blended.y2, frame_w, frame_h)
        return FaceDet(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            score=blended.score,
            kps=blended.kps,
        )

    def _smooth_display(self, prev: FaceDet, new: FaceDet, frame_w: int, frame_h: int) -> FaceDet:
        da = self.display_alpha
        blended = self._blend_det(prev, new, da, da)
        x1, y1, x2, y2 = clip_xyxy(blended.x1, blended.y1, blended.x2, blended.y2, frame_w, frame_h)
        return FaceDet(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            score=blended.score,
            kps=blended.kps,
        )

    def update(
        self,
        detections: List[FaceDet],
        frame_w: int,
        frame_h: int,
        persist_track_ids: Optional[Set[int]] = None,
    ) -> List[StableFaceTrack]:
        persist = persist_track_ids or set()
        if not self._tracks:
            for det in detections:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = StableFaceTrack(track_id=tid, det=det, display_det=det)
            return tracks_left_to_right(list(self._tracks.values()))

        track_ids = list(self._tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(detections)))
        matches: List[Tuple[int, int]] = []

        pairs: List[Tuple[float, int, int]] = []
        for tid in track_ids:
            tcx, tcy = self._center(self._tracks[tid].det)
            for di, det in enumerate(detections):
                dcx, dcy = self._center(det)
                dist = float(np.hypot(dcx - tcx, dcy - tcy))
                if dist <= self.match_max_px:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda item: item[0])
        used_tracks = set()
        used_dets = set()
        for _, tid, di in pairs:
            if tid in used_tracks or di in used_dets:
                continue
            matches.append((tid, di))
            used_tracks.add(tid)
            used_dets.add(di)

        for tid, di in matches:
            track = self._tracks[tid]
            smoothed = self._smooth_det(track.det, detections[di], frame_w, frame_h)
            track.det = smoothed
            if track.display_det is None:
                track.display_det = smoothed
            else:
                track.display_det = self._smooth_display(track.display_det, smoothed, frame_w, frame_h)
            track.missed_frames = 0
            unmatched_tracks.discard(tid)
            unmatched_dets.discard(di)

        for tid in list(unmatched_tracks):
            track = self._tracks[tid]
            track.missed_frames += 1
            limit = (
                self.persist_max_missed_frames
                if tid in persist
                else self.max_missed_frames
            )
            if track.missed_frames > limit:
                del self._tracks[tid]

        for di in sorted(unmatched_dets):
            tid = self._next_track_id
            self._next_track_id += 1
            det = detections[di]
            self._tracks[tid] = StableFaceTrack(track_id=tid, det=det, display_det=det)

        return self.active_tracks()

    def active_tracks(self) -> List[StableFaceTrack]:
        return tracks_left_to_right(list(self._tracks.values()))

    def get_track(self, track_id: int) -> Optional[StableFaceTrack]:
        return self._tracks.get(track_id)

    def force_update_track(
        self,
        track_id: int,
        det: FaceDet,
        frame_w: int,
        frame_h: int,
    ) -> bool:
        track = self._tracks.get(track_id)
        if track is None:
            self._tracks[track_id] = StableFaceTrack(track_id=track_id, det=det, display_det=det)
            if track_id >= self._next_track_id:
                self._next_track_id = track_id + 1
            return True
        smoothed = self._smooth_det(track.det, det, frame_w, frame_h)
        track.det = smoothed
        if track.display_det is None:
            track.display_det = smoothed
        else:
            track.display_det = self._smooth_display(track.display_det, smoothed, frame_w, frame_h)
        track.missed_frames = 0
        return True
