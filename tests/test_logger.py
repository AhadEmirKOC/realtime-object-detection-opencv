from __future__ import annotations

import csv

from src.detector import Detection
from src.logger import DetectionLogger


def test_logger_writes_header_and_rows(tmp_path):
    detections = [
        Detection(
            class_id=0,
            class_name="person",
            confidence=0.9123,
            bbox=(10.0, 20.0, 110.0, 220.0),
            track_id=7,
        )
    ]

    output = tmp_path / "detections.csv"
    with DetectionLogger(output) as logger:
        logger.log(frame_index=1, detections=detections, fps=27.456)
        logger.log(frame_index=2, detections=[], fps=28.0)

    with output.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    row = rows[0]
    assert row["timestamp"]
    assert row["frame"] == "1"
    assert row["fps"] == "27.46"
    assert row["track_id"] == "7"
    assert row["class_name"] == "person"
    assert row["confidence"] == "0.9123"
    assert row["center_x"] == "60.0"
    assert row["center_y"] == "120.0"
