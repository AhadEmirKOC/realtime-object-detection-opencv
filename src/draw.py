"""Tespit kutuları ve HUD çizimleri."""

from __future__ import annotations

import cv2
import numpy as np

from src.detector import Detection

# BGR renk paleti; sınıf id'sine göre deterministik seçilir.
_COLORS: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
)


def color_for(class_id: int) -> tuple[int, int, int]:
    return _COLORS[class_id % len(_COLORS)]


def label_for(detection: Detection) -> str:
    if detection.track_id is not None:
        return f"#{detection.track_id} {detection.class_name} {detection.confidence:.2f}"
    return f"{detection.class_name} {detection.confidence:.2f}"


def draw_detections(
    frame: np.ndarray, detections: list[Detection], thickness: int = 2
) -> np.ndarray:
    """Tespitleri kutu + etiket olarak çizer (girdiyi yerinde değiştirir)."""
    for detection in detections:
        x1, y1, x2, y2 = (int(v) for v in detection.bbox)
        color = color_for(detection.class_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = label_for(detection)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        top = max(0, y1 - text_h - baseline - 4)
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 3, max(text_h + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def draw_hud(
    frame: np.ndarray, fps: float, object_count: int, extra: str = ""
) -> np.ndarray:
    """Üstte yarı saydam bir şerit içinde FPS ve nesne sayısını gösterir."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 34), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    text = f"FPS: {fps:5.1f}   Nesne: {object_count}"
    if extra:
        text += f"   {extra}"
    cv2.putText(
        frame,
        text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 128),
        2,
        cv2.LINE_AA,
    )
    return frame
