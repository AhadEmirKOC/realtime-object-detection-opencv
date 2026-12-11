"""YOLO tabanlı nesne tespiti ve takip sarmalayıcısı."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Tek bir nesne tespitini temsil eder."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def to_row(self) -> dict[str, object]:
        """CSV'ye yazılacak düz sözlük."""
        x1, y1, x2, y2 = self.bbox
        cx, cy = self.center
        return {
            "track_id": self.track_id if self.track_id is not None else "",
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "center_x": round(cx, 1),
            "center_y": round(cy, 1),
        }


class ObjectDetector:
    """Ultralytics YOLO modelini tek bir arayüz arkasında toplar."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.35,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str | None = None,
        class_names: list[str] | None = None,
        track: bool = False,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        # Ultralytics ağır bir bağımlılık: yalnızca ihtiyaç duyulduğunda yükle.
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.track = track
        self.tracker = tracker
        self.class_ids = self._resolve_classes(class_names)

    def _resolve_classes(self, names: list[str] | None) -> list[int] | None:
        if not names:
            return None
        available = {str(label).lower(): idx for idx, label in self.model.names.items()}
        missing = [name for name in names if name.lower() not in available]
        if missing:
            raise ValueError(
                "Modelde bulunmayan sınıf(lar): " + ", ".join(missing)
            )
        return sorted({available[name.lower()] for name in names})

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        kwargs: dict[str, object] = {
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        if self.class_ids:
            kwargs["classes"] = self.class_ids

        if self.track:
            results = self.model.track(
                frame, persist=True, tracker=self.tracker, **kwargs
            )
        else:
            results = self.model.predict(frame, **kwargs)

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = (
            boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        )
        names = result.names

        detections: list[Detection] = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[i][:4])
            class_id = int(class_ids[i])
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=str(names[class_id]),
                    confidence=float(confidences[i]),
                    bbox=(x1, y1, x2, y2),
                    track_id=int(track_ids[i]) if track_ids is not None else None,
                )
            )
        return detections
