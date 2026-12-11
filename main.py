"""Gerçek zamanlı nesne tespiti — giriş noktası."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.detector import ObjectDetector
from src.draw import draw_detections, draw_hud
from src.logger import DetectionLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OpenCV + YOLO ile gerçek zamanlı nesne tespiti ve takibi."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Kamera indeksi (0, 1...), video yolu veya RTSP/HTTP adresi.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model ağırlığı.")
    parser.add_argument("--conf", type=float, default=0.35, help="Güven eşiği.")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU eşiği.")
    parser.add_argument("--imgsz", type=int, default=640, help="Çıkarım çözünürlüğü.")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Sadece bu sınıfları tespit et (ör. person 'cell phone').",
    )
    parser.add_argument(
        "--track", action="store_true", help="ByteTrack ile nesne takibini aç."
    )
    parser.add_argument(
        "--tracker", default="bytetrack.yaml", help="Ultralytics tracker yapılandırması."
    )
    parser.add_argument("--device", default=None, help="cpu, cuda:0, mps...")
    parser.add_argument("--save-video", default=None, help="Annotated video çıktısı.")
    parser.add_argument("--csv", default=None, help="Tespit CSV çıktısı.")
    parser.add_argument(
        "--no-show", action="store_true", help="Görüntü penceresini açma."
    )
    parser.add_argument(
        "--max-frames", type=int, default=0, help="İşlenecek maksimum kare (0 = sınırsız)."
    )
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    target: str | int = int(source) if source.isdigit() else source
    capture = cv2.VideoCapture(target)
    if not capture.isOpened():
        raise SystemExit(
            f"Kaynak açılamadı: {source!r}. Kamera bağlı mı veya dosya yolu doğru mu?"
        )
    return capture


def main() -> None:
    args = parse_args()
    detector = ObjectDetector(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        class_names=args.classes,
        track=args.track,
        tracker=args.tracker,
    )
    capture = open_source(args.source)

    fps_source = capture.get(cv2.CAP_PROP_FPS)
    if not fps_source or fps_source <= 0 or fps_source > 240:
        fps_source = 25.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer: cv2.VideoWriter | None = None
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, fps_source, (width, height))
        if not writer.isOpened():
            raise SystemExit(f"Video yazıcı açılamadı: {args.save_video}")

    logger = DetectionLogger(args.csv) if args.csv else None

    frame_index = 0
    started = time.perf_counter()
    fps = 0.0
    total_detections = 0

    print("Çalışıyor... Çıkmak için 'q' veya ESC.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame_index += 1
            detections = detector.detect(frame)
            total_detections += len(detections)

            elapsed = time.perf_counter() - started
            if elapsed > 0:
                fps = frame_index / elapsed

            annotated = draw_detections(frame, detections)
            draw_hud(annotated, fps, len(detections))

            if logger is not None:
                logger.log(frame_index, detections, fps)
            if writer is not None:
                writer.write(annotated)

            if not args.no_show:
                cv2.imshow("Nesne Tespiti - q ile cikis", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.max_frames and frame_index >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if logger is not None:
            logger.close()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    avg_fps = frame_index / elapsed if elapsed > 0 else 0.0
    print(
        f"Bitti: {frame_index} kare, {total_detections} tespit, "
        f"ortalama {avg_fps:.1f} FPS."
    )
    if args.csv:
        print(f"CSV: {args.csv}")
    if args.save_video:
        print(f"Video: {args.save_video}")


if __name__ == "__main__":
    main()
