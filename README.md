# Construction Site Safety Monitoring System Using YOLO

> Real-time PPE (Personal Protective Equipment) compliance detection for construction sites using YOLO object detection and ByteTrack multi-object tracking.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## Overview

This system analyses construction-site video footage to:

- **Detect workers** and their PPE (hard hats, safety vests)
- **Identify violations** — workers with confirmed missing helmets or vests
- **Track workers** across frames with ByteTrack for consistent identity
- **Generate alerts** with temporal filtering to eliminate false alarms
- **Save annotated video** and CSV logs for review

### Detection Classes

| Class | Meaning |
|-------|---------|
| `person` | Detected worker |
| `hardhat` | Helmet is present |
| `no-hardhat` | Helmet is explicitly absent |
| `safety vest` | Vest is present |
| `no-safety vest` | Vest is explicitly absent |

> **Important:** The system never assumes that *failure to detect* a helmet means the helmet is absent. It relies on explicit `no-hardhat` / `no-safety vest` detections. If the head or torso region has insufficient evidence, the worker is marked **UNKNOWN** rather than triggering a false alarm.

---

## Project Structure

```
construction-site-safety-yolo/
├── Assets/                          # Input video(s), not included in the repo
│   └── 8965526-uhd_2160_3840_25fps.mp4
├── models/                          # YOLO model weights
│   └── buildvision-hazards-v0.3.pt
├── outputs/                         # Generated outputs
│   ├── annotated_video.mp4          # Annotated output video
│   ├── alerts.csv                   # Violation log
│   └── alerts/                      # Violation snapshots (JPEG)
├── src/
│   ├── __init__.py
│   ├── detector.py                  # YOLO model wrapper
│   ├── ppe_checker.py               # Worker ↔ PPE spatial association
│   ├── alert_manager.py             # Temporal filtering, CSV logging
│   └── video_processor.py           # Frame loop, annotation, I/O
├── tests/
│   ├── test_ppe_checker.py          # PPE association unit tests
│   └── test_alert_manager.py        # Alert cooldown & filtering tests
├── main.py                          # CLI entry point
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download model weights

The model weights should be placed at `models/buildvision-hazards-v0.3.pt`. You can download them from Hugging Face:

```bash
pip install huggingface-hub
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='constructelligence/construction-site-safety-hazards', filename='buildvision-hazards-v0.3.pt', local_dir='models')"
```

---

## Usage

> **Note:** Video files and model weights are not stored in this repository because of their size. Put any construction-site video in an `Assets/` folder (create it if needed) and pass its path with `--source`. The file name below is only an example.

### Process a video file (save annotated output)

```bash
python main.py --source "Assets/8965526-uhd_2160_3840_25fps.mp4" --save
```

### Process with live preview

```bash
python main.py --source "Assets/8965526-uhd_2160_3840_25fps.mp4" --save --preview
```

### Webcam input

```bash
python main.py --source 0 --preview
```

### All options

```
python main.py --help

options:
  --source SOURCE           Path to video or '0' for webcam (required)
  --output OUTPUT           Output directory (default: outputs)
  --save                    Save annotated video
  --preview                 Show live preview window
  --save-snapshots          Save violation snapshot images (default: True)
  --model MODEL             Path to YOLO weights (default: models/buildvision-hazards-v0.3.pt)
  --confidence FLOAT        Detection confidence threshold (default: 0.35)
  --imgsz INT               Inference image size (default: 640)
  --device DEVICE           Force cpu/cuda (auto-detected if omitted)
  --alert-window INT        Recent frames for temporal filter (default: 5)
  --alert-threshold INT     Detections needed to confirm (default: 3)
  --cooldown-frames INT     Cooldown before re-alerting same violation (default: 75)
```

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/annotated_video.mp4` | Video with bounding boxes, labels, stats overlay, and alert banners |
| `outputs/alerts.csv` | CSV log: `timestamp, frame, worker_id, violation_type, confidence` |
| `outputs/alerts/*.jpg` | Snapshot images of frames where violations were confirmed |

### Colour coding

| Colour | Meaning |
|--------|---------|
| 🟢 Green | COMPLIANT — helmet and vest confirmed |
| 🔴 Red | VIOLATION — missing helmet and/or vest |
| 🟡 Yellow | Partially detected — one PPE confirmed, other unknown |
| ⚪ Grey | UNKNOWN — insufficient detection evidence |

---

## Running Tests

```bash
python tests/test_ppe_checker.py
python tests/test_alert_manager.py
```

The tests cover:
- No detections (empty input)
- Compliant worker (helmet + vest present)
- Missing helmet only
- Missing vest only
- Both missing (NO HELMET + NO VEST)
- Unknown PPE status (no false alarms)
- Overlapping workers (correct spatial association)
- Temporal filtering threshold
- Cooldown enforcement
- Workers without track IDs
- CSV column validation
- Alert summary statistics

---

## Architecture

### Module Responsibilities

- **`detector.py`** — Loads the YOLO model, exposes `detect()` and `track()` methods, parses raw results into categorised detection lists. Class names are read from `model.names` at runtime.

- **`ppe_checker.py`** — Associates PPE detections with workers using spatial overlap. Helmet detections are matched against the upper 35% of the person box (head region). Vest detections are matched against the middle 60% (torso region). Uses intersection-over-smaller-area for robust small-to-large box matching.

- **`alert_manager.py`** — Implements per-worker temporal filtering (default: 3 detections in 5 recent frames) before confirming a violation. Configurable cooldown prevents repeated alerts. Logs to CSV and saves snapshots.

- **`video_processor.py`** — Orchestrates the pipeline: reads frames, runs detection + tracking, checks PPE, updates alerts, draws annotations (bounding boxes, labels, stats, alert banner), and writes the output video.

---

## Model Attribution

| | |
|---|---|
| **Model** | BuildVision Hazards v0.3 |
| **Repository** | [constructelligence/construction-site-safety-hazards](https://huggingface.co/constructelligence/construction-site-safety-hazards) |
| **Source** | Hugging Face Hub |
| **Architecture** | YOLO (Ultralytics) |
| **License** | Refer to the model repository for licensing terms |

This project uses the model weights as-is for academic/research purposes. The model and its weights are the intellectual property of their respective authors.

---

## System Requirements

- Python 3.11+
- Windows / Linux / macOS
- CPU operation supported (default); CUDA GPU used automatically when available
- ~4 GB RAM minimum for video processing
- ~200 MB disk space for model weights

---

## License

This project is for **academic and educational purposes only**. The YOLO model weights are subject to their own licensing terms as specified in the [model repository](https://huggingface.co/constructelligence/construction-site-safety-hazards).
