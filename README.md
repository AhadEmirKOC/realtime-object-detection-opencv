# Gerçek Zamanlı Nesne Tespiti ve Takibi (OpenCV + YOLO)

Webcam, video dosyası veya RTSP akışı üzerinden **gerçek zamanlı nesne tespiti** yapan, isteğe bağlı olarak nesneleri **takip eden**, FPS ölçen ve sonuçları **CSV** olarak kaydeden bir Python uygulaması.

Bu proje; OpenCV ile görüntü/video işleme, YOLO ile nesne tespiti ve tespit sonuçlarının sonraki analizler için kayıt altına alınmasını tek bir boru hattında gösterir.

## Özellikler

- Ultralytics **YOLO** ile nesne tespiti (varsayılan: `yolov8n.pt`)
- **ByteTrack** ile nesne takibi (`--track`) → her nesneye kalıcı takip ID'si
- Webcam (`--source 0`), video dosyası (`--source yol/video.mp4`) ve RTSP/HTTP akışı desteği
- Sınıf filtresi (ör. sadece `person`, `car`)
- Güven eşiği ve IoU ayarı
- Canlı **FPS** ve nesne sayacı
- İşlenmiş videoyu diske kaydetme (`--save-video`)
- Her karedeki tespitleri **CSV**'ye yazma (`--csv`)
- `q` / `ESC` ile temiz çıkış, kamera ve dosya kaynaklarının düzgün serbest bırakılması

## Kurulum

```bash
git clone https://github.com/AhadEmirKOC/realtime-object-detection-opencv.git
cd realtime-object-detection-opencv

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

> İlk çalıştırmada `yolov8n.pt` modeli otomatik indirilir (~6 MB).
> Farklı bir model kullanmak için `--model yolov8s.pt` gibi bir yol verebilirsiniz.

## Kullanım

**Webcam ile canlı tespit:**

```bash
python main.py --source 0
```

**Video dosyası + takip + video ve CSV çıktısı:**

```bash
python main.py --source videos/traffic.mp4 --track --save-video outputs/annotated.mp4 --csv outputs/detections.csv
```

**Sadece belirli sınıfları tespit et (ör. insan ve telefon):**

```bash
python main.py --source 0 --classes person "cell phone"
```

**Kamera olmadan hızlı test (ilk 100 kare):**

```bash
python main.py --source videos/test.mp4 --max-frames 100 --no-show
```

### Argümanlar

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--source` | `0` | Kamera indeksi, video yolu veya RTSP/HTTP adresi |
| `--model` | `yolov8n.pt` | YOLO model ağırlığı |
| `--conf` | `0.35` | Minimum güven eşiği |
| `--iou` | `0.5` | NMS IoU eşiği |
| `--classes` | tümü | Tespit edilecek sınıf adları |
| `--track` | kapalı | ByteTrack ile takip |
| `--device` | otomatik | `cpu`, `cuda:0`, `mps` |
| `--save-video` | yok | İşlenmiş videonun kaydedileceği yol |
| `--csv` | yok | Tespit kayıtlarının yazılacağı CSV |
| `--no-show` | kapalı | Görüntü penceresini açma (sunucu/headless) |
| `--max-frames` | sınırsız | İşlenecek maksimum kare sayısı |

## Çıktı formatı

`--csv` verildiğinde aşağıdaki sütunlarla kayıt tutulur:

```csv
timestamp,frame,track_id,class_id,class_name,confidence,x1,y1,x2,y2,center_x,center_y,fps
2026-12-11T14:03:22.481,1,1,0,person,0.91,312,88,402,420,357.0,254.0,27.4
```

Bu CSV; bölgeye giren kişi sayısı, ortalama güven, nesne sayısının zaman içindeki değişimi gibi analizler için doğrudan kullanılabilir.

## Proje yapısı

```
.
├── main.py              # CLI, video döngüsü, çıktı yönetimi
├── src/
│   ├── detector.py      # YOLO sarmalayıcısı (tespit + takip)
│   ├── draw.py          # Kutu/etiket ve HUD çizimi
│   └── logger.py        # CSV kayıt modülü
├── tests/
│   └── test_logger.py
├── requirements.txt
└── outputs/             # üretilen video/CSV dosyaları (git'e girmez)
```

## Nasıl çalışır?

1. `ObjectDetector`, Ultralytics YOLO modelini yükler ve `--track` verildiğinde `model.track(..., persist=True)` ile ByteTrack'i devreye alır.
2. Her kare modelden geçirilir; kutular, sınıf adları, güven skorları ve takip ID'leri `Detection` nesnelerine dönüştürülür.
3. `draw_detections` kutuları ve etiketleri çizer, `draw_hud` FPS ve nesne sayısını gösterir.
4. `DetectionLogger` her kareyi CSV'ye ekler; `cv2.VideoWriter` seçildiyse annotated video yazılır.

## Testler

```bash
pip install pytest
pytest -q
```

## Yol haritası

- [ ] Bölge (ROI) tanımlayıp giriş/çıkış sayacı ekleme
- [ ] Çoklu kamera desteği
- [ ] Tespitleri MQTT/WebSocket ile yayınlama
- [ ] Docker imajı ve headless çalıştırma

## Lisans

MIT © 2026 Ahad Emir Koç
