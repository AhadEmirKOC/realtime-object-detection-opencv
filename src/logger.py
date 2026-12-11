"""Tespitleri CSV dosyasına yazan yardımcı sınıf."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from src.detector import Detection

FIELDNAMES = [
    "timestamp",
    "frame",
    "fps",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "center_x",
    "center_y",
]


class DetectionLogger:
    """Her karedeki tespitleri satır satır CSV'ye ekler."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)
        self._writer.writeheader()
        self.rows_written = 0

    def log(
        self, frame_index: int, detections: list[Detection], fps: float
    ) -> None:
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        for detection in detections:
            row = {
                "timestamp": timestamp,
                "frame": frame_index,
                "fps": round(fps, 2),
                **detection.to_row(),
            }
            self._writer.writerow(row)
            self.rows_written += 1
        # Uzun videolarda veri kaybını önlemek için her karede boşalt.
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "DetectionLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
