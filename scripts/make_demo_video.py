"""Örnek fotoğraflardan, kamera hareketi taklit eden bir demo videosu üretir.

Web kamerası olmayan makinelerde arayüzü/tespit hattını hızlıca denemek için
kullanılır: iki fotoğraf üzerinde yavaş zoom/pan hareketi oluşturup MP4 yazar.
Böylece takip (tracking) ID'leri ve FPS ölçümü gerçek bir videodaki gibi davranır.

Kullanım:
    python scripts/make_demo_video.py --out demo/demo_input.mp4
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_IMAGES = ("demo_assets/bus.jpg", "demo_assets/zidane.jpg")


def ken_burns_frame(image: np.ndarray, t: float, width: int, height: int) -> np.ndarray:
    """t (0..1) ilerledikçe yavaşça yakınlaşan/uzaklaşan bir kare üretir."""
    h, w = image.shape[:2]
    zoom = 1.0 + 0.18 * t
    # hedef en-boy oranına göre kırpma penceresi
    target_ratio = width / height
    src_ratio = w / h
    if src_ratio > target_ratio:
        crop_h = h / zoom
        crop_w = crop_h * target_ratio
    else:
        crop_w = w / zoom
        crop_h = crop_w / target_ratio

    # pencereyi hafifçe kaydır (pan)
    max_x = w - crop_w
    max_y = h - crop_h
    cx = crop_w / 2 + max_x * 0.5 * (0.5 - 0.5 * math.cos(math.pi * t))
    cy = crop_h / 2 + max_y * 0.5 * t
    x1 = int(np.clip(cx - crop_w / 2, 0, max_x))
    y1 = int(np.clip(cy - crop_h / 2, 0, max_y))
    crop = image[y1 : y1 + int(crop_h), x1 : x1 + int(crop_w)]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fotoğraflardan demo videosu üret")
    parser.add_argument("--images", nargs="+", default=list(DEFAULT_IMAGES))
    parser.add_argument("--out", default="demo/demo_input.mp4")
    parser.add_argument("--seconds", type=float, default=3.5, help="Görsel başına süre")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", default="1280x720")
    args = parser.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height)
    )
    if not writer.isOpened():
        raise SystemExit(f"Video yazıcı açılamadı: {out_path}")

    frames_per_image = int(args.seconds * args.fps)
    for name in args.images:
        image = cv2.imread(str(name))
        if image is None:
            raise SystemExit(f"Görsel okunamadı: {name}")
        for i in range(frames_per_image):
            writer.write(ken_burns_frame(image, i / max(frames_per_image - 1, 1), width, height))

    writer.release()
    total = frames_per_image * len(args.images)
    print(f"Demo videosu hazır: {out_path} ({total} kare, {args.fps} FPS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
