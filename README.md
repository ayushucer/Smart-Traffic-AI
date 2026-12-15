# Smart-Traffic-AI

A lightweight, CPU-friendly AI traffic monitoring and analytics web application built with **FastAPI**, **OpenCV**, **Ultralytics YOLOv8 Nano**, **ByteTrack**, **RapidOCR**, **SQLite**, and **Chart.js**—designed to run smoothly on an **8GB RAM laptop** without Docker or a dedicated GPU.

---

## Core Capabilities

### 1. Real-Time Vehicle Detection, Classification & Tracking
* Detects and tracks vehicles on CPU with `yolov8n.pt` + **ByteTrack** persistent IDs (`#1`, `#2`, ...), counting each vehicle once when crossing the virtual counting line.
* Groups diverse road traffic reliably into clear categories suited for mixed/Indian road conditions:
  * **Heavy Vehicles** (buses, trucks, commercial heavy carriers)
  * **Normal Vehicles** (cars, SUVs, vans, taxis)
  * **Bikes** (motorcycles, scooters, two-wheelers)
  * **Others** (bicycles, three-wheelers/auto-rickshaws when mapped, rail/utility classes)
  * **Ambulances (Special Category)** (dedicated ambulance recognition via signage OCR or custom model weights)
* Preserves aspect ratio up to `640×640` with `FRAME_SKIP = 2` for smooth 8GB-RAM CPU performance, chunked `.mp4` upload (up to `200 MB`), and live MJPEG streaming (`/video_feed`).

### 2. Emergency Vehicle Priority & Ambulance Signage OCR
* Inspects candidate vehicles (`Normal Vehicles` / `Heavy Vehicles`) at full frame resolution using lightweight CPU **RapidOCR** (`rapidocr-onnxruntime`) to recognize visible **`AMBULANCE`** lettering—including **horizontally mirrored hood text** (`ECNALUBMA` seen head-on).
* Reclassifies verified vehicles into the **Ambulances** category, triggers deduplicated **Priority Alerts** persisted in `emergency_alerts`, and prioritizes the ambulance corridor in signal simulation.
* Supports custom emergency weights (`models/emergency_vehicles.pt`) for Fire Trucks and Police Vehicles when present locally.

### 3. Traffic Analytics & SQLite Persistence
* Stores timestamped traffic snapshots in `data/traffic_history.db` (`traffic_snapshots` table) using built-in `sqlite3` with non-destructive schema migration.
* Interactive **Chart.js** visualizations:
  * Total & active vehicles over time
  * Vehicle category breakdown (`Heavy Vehicles`, `Normal Vehicles`, `Bikes`, `Others`, `Ambulances`)
  * Congestion distribution (`Low`, `Moderate`, `Heavy`) and recent log table

### 4. Traffic Reports, Trends & Data Exports
* **Peak Traffic Hour Detection** (`HH:00 - HH:59` + Hourly Activity chart)
* **Daily & Weekly Traffic Reports**
* **Vehicle Count Comparison** (latest video vs. historical average + stacked video comparison chart)
* **Traffic Trend Analysis** (`Increasing`, `Decreasing`, `Steady`, and Heavy ratio `%`)
* **Date-Wise History Filter** (`YYYY-MM-DD`)
* **Downloadable Reports:** CSV (`Snapshots`, `Daily`, `Weekly`) and formatted PDF summary report (`/api/reports/pdf`)

### 5. Traffic Congestion Intelligence
* **Composite Congestion Score (`0–100`)** combining active vehicle count, road area occupancy `%`, and slow/stopped ratio (`Free Flow`, `Moderate`, `Heavy`, `Severe Jam`).
* **Upper vs. Lower Zone Status** split along the counting line, with sustained alert logging in `congestion_events`.

### 6. Adaptive Traffic Signal Control (Simulation Only)
* Simulates a 4-way intersection (**North-South** and **East-West** corridors; **Northbound**, **Southbound**, **Eastbound**, **Westbound** lanes) with Red/Yellow/Green states and live countdown timer.
* Computes dynamic green durations weighted by vehicle class, enforces a conflict-free interlock (intersecting corridors never turn green together), supports ambulance/emergency preemption, and logs cycles to `signal_history`.
* **Safety:** Simulation only; never connects to physical traffic signal hardware.

### 7. AI Road Accident Detection (Advisory Only)
* Analyzes vehicle kinematics (sudden deceleration, sharp heading reversals, and sustained bounding-box overlaps) to flag **possible collisions** or **sudden abnormal stops**.
* Generates deduplicated real-time alerts with Camera ID (`CAM-01 (Main Intersection)`), frame quadrant, timestamp, and confidence score.
* Stores recorded incidents in `accident_events` with an operator review workflow (`Pending Review`, `Reviewed`, `False Alarm`).
* **Safety:** Advisory only; never confirms accidents or dispatches emergency services automatically.

### 8. Indian Number Plate Recognition (ANPR) & Unreadable Marking
* Detects license plate regions from tracked vehicles via MIT-licensed YOLO plate weights (`models/license_plate.pt`) with morphological contour + lower-65%/full-box fallbacks, CPU upscaling (`>= 260×90`), replicated quiet-border padding, two-pass CLAHE/bilateral preprocessing, and horizontal/vertical multi-line OCR merging.
* Validates strict Indian registration formats (`SSDDLLDDDD` such as `UP63AB1234`, HSRP `IND` prefixes, 2-line commercial/bike plates, and Bharat series `22BH1234AB`) without inventing or modifying uncertain characters.
* Rejects low-sharpness (`Laplacian < 25.0`), low-confidence (`< 0.72`), and non-Indian formats; saves valid reads as `Recognized` and clearly marks blurry/distant/illegible crops as **`Unreadable`** (with `track_id`, timestamp, and cropped evidence JPEG under `data/plates/`). Late clear reads automatically upgrade the same track's `Unreadable` record.
* **Privacy:** Authorized local/sample video use only; no government/public vehicle database lookups; `data/` is excluded via `.gitignore`.

### 9. AI Traffic Violation Detection & Coupled ANPR (Advisory Only)
* **Coupled Violation + ANPR Integration:** Associates each violating vehicle's ByteTrack ID with its recognized Indian number plate via priority queue and on-demand OCR (`inspect_track_now`); if the plate cannot be legibly read, records `plate_number = "Unreadable"` (`plate_status = "Unreadable"`) rather than fabricating a registration number, and backfills automatically if a clear frame locks later.
* **Triple Riding Detection:** Associates standard COCO `person` detections to tracked `Bike` boxes cleanly (without counting pedestrians in vehicle totals) and raises sustained (`>= 3` frames) alerts when 3 or more riders occupy a single motorcycle.
* **Red Light & Configurable Stop-Line Violation:** Evaluates tracked vehicles crossing a per-camera virtual stop line against simulated traffic signal states, generating 0 alerts when the stop line is disabled/unconfigured and preserving emergency exemption for ambulances.
* **Helmet Violation (`models/helmet.pt`):** Uses Apache-2.0 licensed YOLOv8n helmet detector (`sharathhhhh/safetyHelmet-detection-yolov8`, `6.25 MB`) exclusively on motorcycle rider head crops meeting minimum clarity (`>= 24×24px`); skips tiny/unclear heads rather than guessing.
* **Wrong-Way Driving Detection (`app/wrong_way.py`):** Tracks ByteTrack vehicle anchor trajectories against configurable camera lane flow (`single_one_way` or `split_vertical` divided carriageways), disabled by default until configured (`0` false alerts on unconfigured roads), rejects parked/jitter noise (`< 28 px` displacement), requires sustained opposing motion, and exempts confirmed `Ambulances`.
* **Filters & Review Workflow:** Supports filtering violations by type, plate link status (`Recognized` / `Unreadable`), review status (`Pending Review` / `Reviewed` / `Dismissed`), date (`YYYY-MM-DD`), plate/track search query, and organized evidence previews (`data/evidence/YYYY-MM-DD/<type>/`). Advisory only; no automated challans/fines.

### 10. Real-Time Playback Controls, Vehicle Tracking History & Evidence Organization
* **Playback Controls:** Frame-by-frame analysis of uploaded `.mp4` videos with **Start**, **Pause**, **Resume**, and **Stop** controls, live processed-frame / CPU FPS progress readout, and non-overwriting annotated `.mp4` output saved in `data/outputs/` (`Download Processed MP4`).
* **Persistent Vehicle Tracking History (`vehicle_tracks`):** Saves unique ByteTrack session tracks (`UNIQUE(session_key, track_id)`), category labels, linked ANPR plates, frame counts, line-crossing status, and per-track violation counts to SQLite, searchable by category or text in the **Tracking History** section.
* **Organized Evidence & Session Deduplication:** Stores violation evidence crops in `data/evidence/YYYY-MM-DD/<violation_type>/viol_<type>_<hex>.jpg`, enforces DB-level deduplication per `(session_key, violation_type, track_id)`, and supports date, type, and review-status filtering.

---

## Project Structure

```text
Smart-Traffic-AI/
├── .gitignore
├── requirements.txt
├── README.md
├── TESTING_REPORT.md
├── PHASE_15_FINAL_REPORT.md
├── models/
│   ├── yolov8n.pt          # Lightweight YOLOv8 Nano vehicle weights (~6.25 MB, gitignored)
│   ├── license_plate.pt    # MIT-licensed YOLOv8n plate detector (~5.95 MB, optional, gitignored)
│   └── helmet.pt           # Apache-2.0 YOLOv8n helmet detector (~6.25 MB, optional, gitignored)
├── data/
│   ├── traffic_history.db  # Auto-created SQLite database (gitignored)
│   ├── plates/             # Local captured plate thumbnails (gitignored)
│   ├── evidence/           # Date/type-organized advisory violation JPEGs (gitignored)
│   └── outputs/            # Annotated processed MP4 video outputs (gitignored)
├── uploads/                # Uploaded .mp4 clips (gitignored)
├── tests/
│   └── test_smart_traffic_ai.py
└── app/
    ├── __init__.py
    ├── config.py           # 8GB RAM, CPU, classification, OCR, ANPR & violation settings
    ├── congestion.py       # Congestion intelligence engine
    ├── database.py         # SQLite persistence & analytics queries
    ├── detector.py         # OpenCV + YOLOv8n + ByteTrack + Ambulance OCR + ANPR + Violations worker
    ├── emergency.py        # Emergency priority & AMBULANCE text recognition
    ├── anpr.py             # Indian Number Plate detection, preprocessing & OCR
    ├── violations.py       # Advisory traffic violation detection & evidence manager
    ├── wrong_way.py        # Configurable lane-direction wrong-way trajectory detector
    ├── signals.py          # Adaptive traffic signal simulation controller
    ├── accidents.py        # Advisory road accident detection engine
    ├── main.py             # FastAPI server & REST/MJPEG endpoints
    ├── reports.py          # PDF report generator (Matplotlib Agg)
    └── static/
        ├── index.html      # Dashboard UI & Chart.js visualizations
        └── style.css       # Dark theme styles
```

---

## Installation & Running Locally (Windows)

### Prerequisites
* **Python 3.12** (or Python 3.10–3.12)
* At least **2 GB free disk space** on the drive where `.venv` lives

### Step 1: Create & Activate a Virtual Environment
Open PowerShell inside the `Smart-Traffic-AI` folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install CPU-Only Dependencies
```powershell
pip install --no-cache-dir --default-timeout=180 --retries 10 -r requirements.txt
```
*(Because `requirements.txt` pins CPU-only `torch`/`torchvision` and `rapidocr-onnxruntime`, installation avoids multi-GB GPU CUDA packages while enabling local `"AMBULANCE"` signage recognition.)*

### Step 3: Ensure `models\yolov8n.pt` Exists
Download once if not present yet:

```powershell
python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"
```
*(Optional ANPR `models/license_plate.pt` and helmet `models/helmet.pt` weights are excluded via `.gitignore`; if omitted, ANPR falls back to contour/vehicle-crop OCR and helmet violations remain safely inactive.)*

### Step 4: Start the Application
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/`** in your browser, select an `.mp4` clip, and click **Upload & Start**.

---

## Deploying to Another Computer

1. Copy only source files (`app/`, `tests/`, `requirements.txt`, `.gitignore`, `README.md`, and optionally `models/yolov8n.pt` and `data/traffic_history.db` to preserve history). Do **not** copy `.venv/`.
2. On the target machine, create a fresh virtual environment and install `requirements.txt`.
3. Run `uvicorn app.main:app --host 127.0.0.1 --port 8000` (or `--host 0.0.0.0` for trusted private LAN access).

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(Tests use isolated temporary SQLite databases and preserve `data/traffic_history.db`.)*

---

## Main API Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Main Traffic Monitoring & Intelligence Dashboard |
| `/api/health` | `GET` | Server health, capabilities, categories, and model/OCR check |
| `/video_feed` | `GET` | Live annotated MJPEG stream |
| `/api/upload` | `POST` | Chunked `.mp4` upload and analysis trigger |
| `/api/video/start` | `POST` | Start or restart frame-by-frame playback on the loaded video |
| `/api/video/pause` | `POST` | Pause active video processing on the current frame |
| `/api/video/resume` | `POST` | Resume paused video processing |
| `/api/video/stop` | `POST` | Stop active playback while retaining stats and processed MP4 |
| `/api/video/output/{filename}` | `GET` | Download annotated processed `.mp4` output from `data/outputs/` |
| `/api/tracks` | `GET` | Filterable SQLite ByteTrack vehicle tracking history (`vehicle_type`, `date`, `query`) |
| `/api/tracks/clear` | `POST` | Clear only SQLite `vehicle_tracks` records |
| `/api/stats` | `GET` | Live category counts, tracking count, playback state, congestion, emergency, signals, and accident state |
| `/api/reset` | `POST` | Stop playback and reset live counters |
| `/api/analytics` | `GET` | Timeline, category totals, and congestion distribution |
| `/api/analytics/advanced` | `GET` | Peak hour, daily/weekly reports, comparison, trend, and date history |
| `/api/reports/csv` | `GET` | Download CSV (`snapshots`, `daily`, or `weekly`) |
| `/api/reports/pdf` | `GET` | Download PDF summary report |
| `/api/congestion` | `GET` | Live congestion score, occupancy, stopped ratio, and zone status |
| `/api/congestion/events` | `GET` | Logged sustained congestion alert events |
| `/api/emergency` | `GET` | Live emergency vehicle count, priority status, and OCR readiness |
| `/api/emergency/alerts` | `GET` | Stored emergency detection alerts |
| `/api/signals` | `GET` | Live simulated corridor/lane signals and countdown |
| `/api/signals/history` | `GET` | Stored signal timing history |
| `/api/accidents` | `GET` | Live advisory possible-accident status and camera ID |
| `/api/accidents/events` | `GET` | Recorded possible-accident events & review summary |
| `/api/accidents/{id}/review` | `POST` | Update review status (`Reviewed`, `False Alarm`, `Pending Review`) |
| `/api/anpr` | `GET` | Live ANPR plate recognition count, readiness, and latest plate |
| `/api/anpr/records` | `GET` | Searchable SQLite ANPR history (`query`, `date`, `plate_status`: `Recognized`/`Unreadable`) |
| `/api/anpr/snapshot/{file}` | `GET` | Local captured JPEG plate snapshot |
| `/api/anpr/clear` | `POST` | Clear SQLite `number_plates` history and captured snapshots |
| `/api/violations` | `GET` | Live advisory violation summary, counts, and stop-line config |
| `/api/violations/history` | `GET` | Filterable SQLite violations (`violation_type`, `review_status`, `plate_status`, `date`, `query`) |
| `/api/violations/stop-line` | `GET`/`POST` | View or configure camera virtual stop line (`enabled`, `line_ratio`) |
| `/api/violations/wrong-way-config` | `GET`/`POST` | View or configure camera wrong-way lane directions (`single_one_way` / `split_vertical`) |
| `/api/violations/{id}/review` | `POST` | Update review status (`Pending Review`, `Reviewed`, `Dismissed`) |
| `/api/violations/wrong-way` | `POST` | Ingest external wrong-way event into unified violation history |
| `/api/violations/evidence/{file_path}` | `GET` | Local captured JPEG violation evidence image (root or `YYYY-MM-DD/type/`) |
| `/api/violations/clear` | `POST` | Clear SQLite `traffic_violations` history and local evidence images |
