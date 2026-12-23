# Real-Time Dual-Model Webcam Object Detection (`YOLO11s` + `YOLO-World v2`)

Real-time computer vision pipeline that runs a **custom fine-tuned `YOLO11s` detector (`best.pt`)** alongside an **open-vocabulary `YOLO-World v2` detector (`yolov8s-worldv2.pt`)** on a live webcam stream — **without retraining or catastrophic forgetting**.

- **Fine-tuned primary detector (`best.pt`):** Detects `mobile`, `normal watch`, and `smart watch` with **92.3% Test mAP@50** and **takes strict bounding-box priority** whenever predictions overlap.
- **Zero-shot open-vocabulary detector (`yolov8s-worldv2.pt`):** Detects everyday objects (`wallet`, `bottle`, `book`, `paper`, or any custom text prompts added in `.env` / CLI) and groups them cleanly under **`Others`**.

---

## Architecture & Overlap Priority

Fine-tuning `best.pt` directly on new everyday classes without the original dataset would cause catastrophic forgetting of `phone` and watch classes. Instead, `test_webcam_dual.py` runs both models side by side per frame and merges their bounding boxes:

```text
Live Webcam Frame (OpenCV DirectShow)
   │
   ├──► 1. Primary Model: best.pt (Fine-Tuned YOLO11s, imgsz=640)
   │         ├── phone         ──► "mobile"        (Orange)
   │         ├── regular-watch ──► "normal watch"  (Green)
   │         └── smart-watch   ──► "smart watch"   (Cyan-Blue)
   │
   └──► 2. Secondary Model: yolov8s-worldv2.pt (Open-Vocabulary YOLO-World v2)
             └── wallet, bottle, book, paper, ... ──► "Others" (Magenta)
   │
   ▼
Smart Cross-Model NMS & Priority Merge
   • Deduplicate overlapping "Others" prompts (e.g., book + paper on same item)
   • Priority Rule: If an "Others" box overlaps ANY best.pt box (IoU >= MERGE_IOU, default 0.50),
     the "Others" box is suppressed and best.pt ALWAYS wins.
   • Visual Layering: best.pt boxes & labels render on top of adjacent boxes.
   │
   ▼
Live Annotated Display + FPS / Object Counter HUD
```

---

## Fine-Tuned Model Details & Benchmark Metrics (`best.pt`)

Full training notebook is included in [`Notebook/Finetunning.ipynb`](Notebook/Finetunning.ipynb):

- **Base Model:** Ultralytics `YOLO11s` (`9,413,961` fused parameters, `21.4` GFLOPs)
- **Dataset:** `final_dataset_phone_watch` (Roboflow v1, CC BY 4.0) — `1,494` train / `418` val / `297` test images
- **Training Config:** `50` epochs, `imgsz=640`, `batch=16`, `AdamW (lr=0.001429)`, NVIDIA Tesla T4 GPU

### Validation Set Performance (`418` images, `508` instances)

| Class | Display Label | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **All Classes** | — | **0.879** | **0.888** | **0.921** | **0.676** |
| `phone` | `mobile` | 0.911 | 0.856 | 0.917 | 0.696 |
| `regular-watch` | `normal watch` | 0.866 | 0.976 | 0.953 | 0.687 |
| `smart-watch` | `smart watch` | 0.860 | 0.831 | 0.894 | 0.644 |

### Held-Out Test Set Performance (`297` images, `332` instances)

| Class | Display Label | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **All Classes** | — | **0.912** | **0.896** | **0.923** | **0.598** |
| `phone` | `mobile` | 0.929 | 0.864 | 0.942 | 0.714 |
| `regular-watch` | `normal watch` | 0.954 | 0.995 | 0.991 | 0.664 |
| `smart-watch` | `smart watch` | 0.854 | 0.828 | 0.834 | 0.414 |

---

## Repository Structure

```text
webcam-detection-computervision/
├── best.pt                  # Fine-tuned YOLO11s weights (mobile, normal watch, smart watch)
├── yolov8s-worldv2.pt       # Pretrained YOLO-World v2 weights (open-vocabulary "Others")
├── test_webcam_dual.py      # Main dual-model live webcam script (best.pt priority + .env loader)
├── test_webcam.py           # Single-model live webcam script (best.pt only)
├── .env                     # Default runtime configuration (camera, prompts, thresholds, FPS tuning)
├── requirements.txt         # Python dependencies (PyTorch CPU, Ultralytics, OpenCV, CLIP)
├── environment.yml          # Conda environment specification
├── setup_env.bat            # 1-click Windows virtual environment installer
├── run_dual.bat             # 1-click Windows launcher for test_webcam_dual.py
├── models/                  # Backup / alternate model checkpoints
├── Notebook/
│   └── Finetunning.ipynb    # End-to-end Google Colab fine-tuning & evaluation notebook
└── README.md
```

> **Note on first run:** Ultralytics CLIP automatically downloads its `ViT-B-32.pt` (~338 MB) text-encoder cache into `weights/clip/` the first time `YOLO-World` encodes text prompts, then reuses it offline on subsequent runs.

---

## Quick Start (Clone & Run)

### 1. Clone the Repository

```bash
git clone https://github.com/SaqlainShahid/webcam-detection-computervision.git
cd webcam-detection-computervision
```

### 2. Set Up the Python Environment (First Time Only)

> **Prerequisites:** Python **3.10 – 3.12** and **Git** installed.

#### Option A — 1-Click Windows Setup (Easiest)
Double-click **`setup_env.bat`** (or run `.\setup_env.bat` in terminal). It creates `.venv` and installs all required packages automatically.

#### Option B — Python `venv` + `pip` (PowerShell / CMD)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### Option C — Fast Install with `uv`
```powershell
uv venv .venv --python 3.12 --seed
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

#### Option D — Conda (`environment.yml`)
```bash
conda env create -f environment.yml
conda activate yolo-webcam-dual
```

---

### 3. Run Live Webcam Detection

#### Direct Command (PowerShell / CMD — No Activation Required)
```powershell
.\.venv\Scripts\python.exe test_webcam_dual.py
```

#### Activate Virtual Environment & Run

**PowerShell:**
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python test_webcam_dual.py
```

**Command Prompt (CMD):**
```bat
.venv\Scripts\activate.bat
python test_webcam_dual.py
```

#### 1-Click Windows Launcher
Double-click **`run_dual.bat`** in File Explorer.

#### Single-Model Mode (`best.pt` only)
```powershell
.\.venv\Scripts\python.exe test_webcam.py
```

---

## Configuration via `.env`

`test_webcam_dual.py` automatically loads settings from **`.env`** (any CLI flag overrides `.env`):

```ini
MODEL_PATH=best.pt
WORLD_MODEL_PATH=yolov8s-worldv2.pt
CAMERA_INDEX=0
DEVICE=auto
OTHERS_CLASSES=wallet, bottle, book, paper
CONF=0.25
OTHERS_CONF=0.15
NMS_IOU=0.65
MERGE_IOU=0.50
IMGSZ=640
WORLD_IMGSZ=480
WORLD_EVERY=1
MAX_DET=100
SHOW_SUBLABEL=false
```

| Variable | CLI Flag | Default | Description |
| :--- | :--- | :---: | :--- |
| `MODEL_PATH` | `--model` | `best.pt` | Path to fine-tuned primary YOLO11s weights |
| `WORLD_MODEL_PATH` | `--world-model` | `yolov8s-worldv2.pt` | Path or model name for YOLO-World v2 weights |
| `CAMERA_INDEX` | `--camera` | `0` | Webcam device index (`0` = default laptop camera) |
| `DEVICE` | `--device` | `auto` | `auto`, `cpu`, or `0` (NVIDIA CUDA GPU) |
| `OTHERS_CLASSES` | `--others-classes` | `wallet, bottle, book, paper` | Open-vocabulary prompts grouped as `Others` |
| `CONF` | `--conf` | `0.25` | Confidence threshold for `best.pt` |
| `OTHERS_CONF` | `--others-conf` | `0.15` | Confidence threshold for `YOLO-World` (`Others`) |
| `NMS_IOU` | `--iou` | `0.65` | Within-model Non-Maximum Suppression IoU |
| `MERGE_IOU` | `--merge-iou` | `0.50` | Overlap IoU where `Others` is dropped in favor of `best.pt` |
| `IMGSZ` | `--imgsz` | `640` | Input image size for `best.pt` |
| `WORLD_IMGSZ` | `--world-imgsz` | `480` | Input image size for `YOLO-World` |
| `WORLD_EVERY` | `--world-every` | `1` | Run `YOLO-World` every `N` frames (caches boxes in between) |
| `MAX_DET` | `--max-det` | `100` | Maximum detections per model per frame |
| `SHOW_SUBLABEL` | `--show-sublabel` | `false` | Display detected sub-class, e.g., `Others (wallet)` |

---

## Live Keyboard Controls & HUD

Top-left status bar overlay:
```text
FPS:1.4 | Main:0.25 | Others:0.15 | M:1 NW:0 SW:1 O:2
```
(`M` = `mobile`, `NW` = `normal watch`, `SW` = `smart watch`, `O` = `Others`)

Click the OpenCV camera window to use live hotkeys:

| Key | Action |
| :--- | :--- |
| `q` or `Esc` | Quit and close the webcam window |
| `+` / `=` | Increase `best.pt` confidence (`+0.05`) |
| `-` | Decrease `best.pt` confidence (`-0.05`) |
| `]` | Increase `Others` confidence (`+0.05`) |
| `[` | Decrease `Others` confidence (`-0.05`) |
| `o` | Toggle `Others` (`YOLO-World`) detection ON / OFF |
| `v` | Toggle specific sub-labels inside `Others` (e.g., `Others (wallet)`) |
| `s` | Save annotated frame snapshot (`capture_dual_YYYYMMDD_HHMMSS.jpg`) |

---

## Useful CLI Examples

```powershell
# Faster FPS on CPU-only laptops
.\.venv\Scripts\python.exe test_webcam_dual.py --imgsz 480 --world-imgsz 320 --world-every 2

# Add extra custom objects under "Others" with zero training
.\.venv\Scripts\python.exe test_webcam_dual.py --others-classes wallet bottle book paper pen cup glasses

# Show sub-label inside "Others" boxes
.\.venv\Scripts\python.exe test_webcam_dual.py --show-sublabel

# Stricter best.pt overlap priority (drop "Others" even on 35% box overlap)
.\.venv\Scripts\python.exe test_webcam_dual.py --merge-iou 0.35

# Use external USB webcam
.\.venv\Scripts\python.exe test_webcam_dual.py --camera 1
```

---

## Troubleshooting

- **Low FPS on CPU-only laptops:** Pass `--imgsz 480 --world-imgsz 320 --world-every 2` (or set those in `.env`), or press `o` to toggle `Others` off temporarily.
- **`Others` box appearing on a phone/watch:** Lower `MERGE_IOU` to `0.35` in `.env` (or `--merge-iou 0.35`).
- **Too many false `Others` boxes:** Press `]` in the live window or raise `OTHERS_CONF=0.25` in `.env`.
- **PowerShell `Activate.ps1` execution policy error:** Run `.\.venv\Scripts\python.exe test_webcam_dual.py` directly, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
- **Webcam fails to open:** Close any app using the camera (Zoom, Teams, browser tabs, Camera app) or try `--camera 1`.

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
