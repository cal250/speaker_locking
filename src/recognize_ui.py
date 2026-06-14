"""Blended OpenCV overlay UI — light glass panels over the live camera feed."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Soft BGR palette (works on light and dark scenes)
GLASS = (22, 24, 28)
GLASS_EDGE = (90, 95, 105)
TEXT = (252, 252, 250)
TEXT_SOFT = (185, 190, 198)
LOCKED = (72, 168, 255)
SELECTED = (100, 220, 255)
KNOWN = (110, 210, 130)
UNKNOWN = (110, 115, 235)
OTHER = (140, 145, 150)
MOTOR = (170, 200, 255)
LOST = (130, 160, 255)
GUIDE = (70, 75, 82)

# Re-export for thumbnails / debug
TEXT_DIM = TEXT_SOFT


def draw_text_with_shadow(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = TEXT,
    thickness: int = 1,
    shadow_offset: int = 1,
    shadow_color: Tuple[int, int, int] = (12, 12, 14),
    font: int = FONT,
) -> None:
    x, y = pos
    cv2.putText(
        img, text, (x + shadow_offset, y + shadow_offset),
        font, font_scale, shadow_color, thickness, cv2.LINE_AA,
    )
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _fill_alpha(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    tint = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0, roi)


def _glass_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    alpha: float = 0.38,
) -> None:
    _fill_alpha(img, x1, y1, x2, y2, GLASS, alpha)
    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), GLASS_EDGE, 1, cv2.LINE_AA)


def draw_glass_card(
    img: np.ndarray,
    x: int,
    y: int,
    lines: List[Tuple[str, Tuple[int, int, int], float]],
    pad: int = 12,
) -> Tuple[int, int, int, int]:
    """Draw a compact floating card. Each line: (text, color, scale)."""
    if not lines:
        return x, y, x, y
    gap = 5
    scales = [ln[2] for ln in lines]
    texts = [ln[0] for ln in lines]
    max_w = 0
    total_h = 0
    for text, _, scale in lines:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        max_w = max(max_w, tw)
        total_h += th + base + gap
    total_h -= gap
    cw = max_w + pad * 2
    ch = total_h + pad * 2
    x2, y2 = x + cw, y + ch
    _glass_rect(img, x, y, x2, y2, alpha=0.42)
    ty = y + pad
    for text, color, scale in lines:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        ty += th
        draw_text_with_shadow(img, text, (x + pad, ty), scale, color, 1)
        ty += base + gap
    return x, y, x2, y2


def draw_badge(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    accent: Tuple[int, int, int],
    scale: float = 0.42,
) -> Tuple[int, int]:
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    pad_x, pad_y = 7, 4
    x1, y1 = x, y - th - pad_y * 2 - base
    x2, y2 = x + tw + pad_x * 2, y
    _fill_alpha(img, x1, y1, x2, y2, accent, 0.55)
    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), accent, 1, cv2.LINE_AA)
    draw_text_with_shadow(img, text, (x + pad_x, y - pad_y - base), scale, TEXT, 1)
    return x2 - x1, y2 - y1


def draw_soft_face_frame(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    _fill_alpha(img, x1, y1, x2, y2, color, 0.07)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    glow = tuple(int(0.55 * c + 0.45 * 255) for c in color)
    cv2.rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), glow, 1, cv2.LINE_AA)


def draw_face_label(
    img: np.ndarray,
    x: int,
    y: int,
    primary: str,
    secondary: str = "",
    accent: Tuple[int, int, int] = TEXT,
) -> None:
    scale_p, scale_s = 0.48, 0.40
    (pw, ph), pbase = cv2.getTextSize(primary, FONT, scale_p, 1)
    pad_x, pad_y = 6, 4
    if secondary:
        (sw, sh), sbase = cv2.getTextSize(secondary, FONT, scale_s, 1)
        bw = max(pw, sw) + pad_x * 2
        bh = ph + pbase + sh + sbase + pad_y * 2 + 2
    else:
        bw = pw + pad_x * 2
        bh = ph + pbase + pad_y * 2
    x1 = max(0, x)
    y1 = max(0, y - bh)
    x2, y2 = x1 + bw, y
    _glass_rect(img, x1, y1, x2, y2, alpha=0.50)
    cv2.line(img, (x1, y2 - 1), (x2, y2 - 1), accent, 2, cv2.LINE_AA)
    ty = y1 + pad_y + ph
    draw_text_with_shadow(img, primary, (x1 + pad_x, ty), scale_p, accent, 1)
    if secondary:
        draw_text_with_shadow(
            img, secondary, (x1 + pad_x, ty + pbase + sh + 2), scale_s, TEXT_SOFT, 1,
        )


def draw_face_annotation(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    title: str,
    subtitle: str = "",
    kind: str = "known",
    hint: str = "",
) -> None:
    styles = {
        "locked": (LOCKED, 2),
        "selected": (SELECTED, 2),
        "known": (KNOWN, 2),
        "unknown": (UNKNOWN, 2),
        "other": (OTHER, 1),
    }
    color, thick = styles.get(kind, (KNOWN, 2))
    draw_soft_face_frame(img, x1, y1, x2, y2, color, thick)
    if kind == "selected":
        cv2.circle(img, (x2 - 10, y1 + 10), 4, color, -1, cv2.LINE_AA)
    draw_face_label(img, x1, max(y1 - 4, 0), title, subtitle, accent=color)
    if hint:
        draw_text_with_shadow(img, hint, (x1, y2 + 16), 0.42, SELECTED, 1)


def draw_blend_guides(
    img: np.ndarray,
    frame_width: int,
    error_x: Optional[float] = None,
    deadzone_px: float = 42.0,
    active: bool = False,
) -> None:
    if not active:
        return
    h = img.shape[0]
    cx = frame_width // 2
    dz = int(round(deadzone_px))
    _fill_alpha(img, cx - dz, 0, cx + dz, h, (100, 180, 100), 0.04)
    cv2.line(img, (cx, 0), (cx, h), GUIDE, 1, cv2.LINE_AA)
    if error_x is not None:
        fx = int(round(cx + float(error_x)))
        fx = max(0, min(frame_width - 1, fx))
        cv2.line(img, (fx, h - 28), (fx, h - 8), LOCKED, 2, cv2.LINE_AA)
        cv2.circle(img, (fx, h - 6), 3, LOCKED, -1, cv2.LINE_AA)


def _footer(img: np.ndarray, text: str, action: Optional[str] = None) -> None:
    h, w = img.shape[:2]
    _fill_alpha(img, 0, h - 28, w, h, GLASS, 0.28)
    draw_text_with_shadow(img, text, (14, h - 9), 0.40, TEXT_SOFT, 1)
    if action:
        (tw, _), _ = cv2.getTextSize(action, FONT, 0.40, 1)
        draw_text_with_shadow(img, action, (w - tw - 14, h - 9), 0.40, MOTOR, 1)


def _selection_lines(n_faces: int, selected_num: Optional[int]) -> Tuple[str, str, Tuple[int, int, int]]:
    if n_faces == 0:
        return "Scanning for faces", "Press L when a speaker is recognized", TEXT_SOFT
    if n_faces == 1:
        return "Speaker ready", "Press L to lock", KNOWN
    if selected_num is not None:
        return f"Face {selected_num} of {n_faces}", "Arrows or A/F · then L to lock", SELECTED
    return f"{n_faces} faces in view", "Arrows or A/F to choose speaker", TEXT_SOFT


def draw_recognize_hud(
    img: np.ndarray,
    *,
    num_ids: int,
    threshold: float,
    fps: Optional[float],
    face_lock_name: Optional[str],
    lock_frames: int,
    n_faces: int,
    selected_num: Optional[int],
    last_action: Optional[str],
) -> None:
    fps_s = f"{fps:.0f}" if fps is not None else "--"
    meta = f"{num_ids} enrolled  ·  thr {threshold:.2f}  ·  {fps_s} fps"

    if face_lock_name:
        lines = [
            (f"Locked on {face_lock_name}", LOCKED, 0.52),
            (f"Tracking · {lock_frames} frames", TEXT_SOFT, 0.42),
            (meta, TEXT_SOFT, 0.38),
        ]
    else:
        t1, t2, accent = _selection_lines(n_faces, selected_num)
        lines = [(t1, accent, 0.52), (t2, TEXT_SOFT, 0.42), (meta, TEXT_SOFT, 0.38)]

    draw_glass_card(img, 12, 12, lines)
    draw_badge(img, img.shape[1] - 72, 28, fps_s, GLASS_EDGE, 0.40)
    _footer(img, "Q quit   L lock   ± threshold   A/F select   R reload   D debug", last_action)


def draw_mqtt_hud(
    img: np.ndarray,
    *,
    num_ids: int,
    threshold: float,
    fps: Optional[float],
    face_lock_name: Optional[str],
    lock_phase: str,
    movement_command: str,
    movement_error_x: float,
    locked_face_found: bool,
    n_faces: int,
    selected_num: Optional[int],
    last_action: Optional[str],
    frame_width: int,
    deadzone_px: float = 42.0,
) -> None:
    h, w = img.shape[:2]
    fps_s = f"{fps:.0f}" if fps is not None else "--"
    meta = f"{num_ids} enrolled  ·  thr {threshold:.2f}  ·  {fps_s} fps"

    if face_lock_name:
        state = "tracking" if locked_face_found else "searching"
        state_color = LOCKED if locked_face_found else LOST
        phase = (lock_phase or "idle").lower()
        lines = [
            (f"{face_lock_name}", state_color, 0.54),
            (f"{state}  ·  {phase}  ·  {movement_error_x:+.0f}px", TEXT_SOFT, 0.42),
            (meta, TEXT_SOFT, 0.38),
        ]
        draw_blend_guides(
            img, frame_width,
            error_x=movement_error_x if locked_face_found else None,
            deadzone_px=deadzone_px,
            active=True,
        )
        motor_color = MOTOR
        if movement_command == "SEARCH":
            motor_color = LOST
        elif movement_command in ("LEFT", "RIGHT"):
            motor_color = SELECTED
        draw_badge(img, w - 88, 30, movement_command, motor_color, 0.44)
    else:
        t1, t2, accent = _selection_lines(n_faces, selected_num)
        lines = [(t1, accent, 0.52), (t2, TEXT_SOFT, 0.42), (meta, TEXT_SOFT, 0.38)]

    draw_glass_card(img, 12, 12, lines)
    if not face_lock_name:
        draw_badge(img, w - 72, 28, fps_s, GLASS_EDGE, 0.40)
    _footer(img, "Q quit   V fullscreen   L lock   ± threshold   A/F select   D debug", last_action)
