[Smart-Traffic-AI README (2).md](https://github.com/user-attachments/files/36599509/Smart-Traffic-AI.README.2.md)



## 🚀 L# Smart-Traffic-AI

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-CPU%20Optimized-111F68)
![SQLite](https://img.shields.io/badge/SQLite-Local%20DB-003B57?logo=sqlite&logoColor=white)
![Hardware](https://img.shields.io/badge/RAM-8GB%20Friendly-success)

A lightweight, CPU-friendly AI traffic monitoring and analytics web app built with **FastAPI**, **OpenCV**, **YOLOv8 Nano**, **ByteTrack**, **RapidOCR**, **SQLite**, and **Chart.js**. Runs smoothly on an **8GB RAM laptop**—no Docker or GPU required.

---

## Key Features

- **Vehicle Detection & Tracking:** Real-time CPU detection (`yolov8n.pt` + ByteTrack) classifying **Heavy Vehicles**, **Normal Vehicles**, **Bikes**, **Others**, and **Ambulances** with virtual line counting and live MJPEG streaming.
- **Emergency Priority (OCR):** Uses RapidOCR to detect `AMBULANCE` signage (including mirrored `ECNALUBMA` hood text), log alerts, and trigger signal preemption. Supports optional `models/emergency_vehicles.pt`.
- **Analytics & Reports:** SQLite persistence (`data/traffic_history.db`) with Chart.js dashboards, peak hour detection, daily/weekly trends, date filters, and **CSV / PDF** exports.
- **Congestion Intelligence:** Live composite congestion score (`0–100`) with zone status (upper vs. lower) and alert logging.
- **Adaptive Signal Simulation:** Conflict-free 4-way intersection simulation with class-weighted green timing and emergency preemption *(simulation only)*.
- **Road Accident Detection:** Kinematics-based detection for sudden stops and possible collisions with a review workflow *(advisory only)*.
- **Indian ANPR:** Detects and validates Indian plates (including HSRP, 2-line, and Bharat series). Marks unclear crops as `Unreadable` and upgrades them automatically if a clear frame appears later.
- **Traffic Violations & Coupled ANPR:** Advisory alerts for **Triple Riding**, **Red Light**, **Helmet** (`models/helmet.pt`), and **Wrong-Way** driving—linked to vehicle track IDs and plates with organized evidence previews (`data/evidence/YYYY-MM-DD/<type>/`).
- **Playback & Tracking History:** Start, Pause, Resume, and Stop controls for uploaded `.mp4` videos (up to 200 MB), downloadable annotated `.mp4` output, and searchable vehicle tracking history.

---

## Quick Start (Windows)

**Requirements:** Python 3.10–3.12 and at least 2 GB free disk space.

1. **Create & activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install CPU-only dependencies:**
   ```powershell
   pip install --no-cache-dir --default-timeout=180 --retries 10 -r requirements.txt
   ```

3. **Download the YOLOv8n model (if missing):**
   ```powershell
   python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"
   ```
   *(Optional weights `models/license_plate.pt` and `models/helmet.pt` can be added locally; the app runs safely without them.)*

4. **Run the server:**
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open **`http://127.0.0.1:8000/`**, upload an `.mp4` clip, and click **Upload & Start**.

---

## Project Structure

```text
Smart-Traffic-AI/
├── app/
│   ├── main.py          # FastAPI server & REST/MJPEG endpoints
│   ├── detector.py      # YOLO + ByteTrack + OCR + ANPR + Violations worker
│   ├── anpr.py          # Indian number plate detection & OCR
│   ├── violations.py    # Advisory violation detection & evidence manager
│   ├── wrong_way.py     # Configurable lane-direction detector
│   ├── emergency.py     # Ambulance signage OCR & priority
│   ├── congestion.py    # Congestion scoring engine
│   ├── signals.py       # 4-way signal simulation
│   ├── accidents.py     # Advisory accident detection
│   ├── database.py      # SQLite persistence & analytics
│   ├── reports.py       # PDF report generator
│   ├── config.py        # App settings
│   └── static/          # Dashboard UI (index.html, style.css)
├── models/              # Local YOLO weights (gitignored)
├── data/                # SQLite DB, plates, evidence & outputs (gitignored)
├── uploads/             # Uploaded .mp4 clips (gitignored)
├── tests/               # Unit tests
└── requirements.txt
```

---

## API Overview

| Category | Endpoints |
| :--- | :--- |
| **Core & Stream** | `GET /`, `GET /api/health`, `GET /video_feed`, `POST /api/upload`, `POST /api/reset` |
| **Playback** | `POST /api/video/start`, `pause`, `resume`, `stop`, `GET /api/video/output/{filename}` |
| **Stats & Tracks** | `GET /api/stats`, `GET /api/tracks`, `POST /api/tracks/clear` |
| **Analytics & Reports** | `GET /api/analytics`, `GET /api/analytics/advanced`, `GET /api/reports/csv`, `GET /api/reports/pdf` |
| **Intelligence** | `GET /api/congestion`, `/events`, `GET /api/emergency`, `/alerts`, `GET /api/signals`, `/history` |
| **Accidents** | `GET /api/accidents`, `GET /api/accidents/events`, `POST /api/accidents/{id}/review` |
| **ANPR** | `GET /api/anpr`, `GET /api/anpr/records`, `GET /api/anpr/snapshot/{file}`, `POST /api/anpr/clear` |
| **Violations** | `GET /api/violations`, `/history`, `/evidence/{file_path}`, `GET/POST /stop-line`, `/wrong-way-config`, `POST /{id}/review`, `/clear` |

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(Uses isolated temporary databases so `data/traffic_history.db` stays untouched.)*

---

## Deploying to Another Machine

Copy only the source files (`app/`, `tests/`, `requirements.txt`, `.gitignore`, `README.md`, and optionally `models/` and `data/traffic_history.db`). Do **not** copy `.venv/`. Create a fresh virtual environment, install `requirements.txt`, and start `uvicorn`.

---

## Safety & Privacy

- **Simulation & Advisory Only:** Traffic signals never connect to real hardware. Accident and violation alerts do not confirm incidents, dispatch services, or issue automated fines.
- **Privacy:** Intended for authorized local/sample videos only with no external database lookups. All data, uploads, and weights are excluded via `.gitignore`.ive Demo

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge)](https://smart-traffic-ai-production-a219453f.up.railway.app)

**Try the deployed project:**  
https://smart-traffic-ai-production-a219453f.up.railway.app
