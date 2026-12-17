# Smart-Traffic-AI — Live Cloud Deployment Guide

## 1. Deployment Requirements & Architecture Constraints

* **Web Server & Concurrency:** FastAPI + Uvicorn **must run with `--workers 1`**. `app/main.py` holds a single in-memory `TrafficDetector` instance (live MJPEG frame buffer, ByteTrack state, and video worker thread). Scaling horizontally (`> 1` worker/replica) breaks `/api/upload`, `/video_feed`, and `/api/stats` session continuity.
* **Measured Memory Footprint (CPU-only):**
  * Base Python + FastAPI/OpenCV/Ultralytics import: **`86.5 MB`**
  * After loading `yolov8n.pt`: **`327.1 MB`**
  * After loading RapidOCR + `license_plate.pt`: **`368.9 MB`**
  * After loading `helmet.pt` (all models warm idle): **`382.3 MB`**
  * Active video inference + ByteTrack + OpenCV `VideoWriter`: **`~650–950 MB`** peak RSS.
  * **Recommended Container Specs:** **`>= 1 GB RAM` minimum (`2 GB RAM` recommended)** and **`1–2 vCPUs`**.
* **Linux System Libraries (Included in `Dockerfile`):** `libgl1`, `libglib2.0-0`, `libgomp1`, `libsm6`, `libxext6`, `libxrender1`, `ffmpeg`, `curl`.
* **Persistent Storage (`/app/data`):** SQLite (`data/traffic_history.db`), ANPR snapshots (`data/plates/`), violation evidence (`data/evidence/`), processed `.mp4` exports (`data/outputs/`), and uploaded `.mp4` videos (`uploads` symlinked into `/app/data/uploads`) reside under `/app/data`. Mount a persistent volume at `/app/data` so both database records and uploaded clips survive container restarts.
* **Model Weights (`/app/models`):** Because `.gitignore` excludes `*.pt` binaries, `Dockerfile` fetches `models/yolov8n.pt` (Ultralytics), Apache-2.0 `models/helmet.pt` (`sharathhhhh/safetyHelmet-detection-yolov8`, verified via Ultralytics load), and MIT `models/license_plate.pt` (`Koushim/yolov8-license-plate-detection`, verified via Ultralytics load) at build time.
* **Environment Variables (No Secrets Required):** `PORT` (provided by host, defaults to `8000`), `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MPLCONFIGDIR=/tmp/matplotlib`, `YOLO_CONFIG_DIR=/tmp/Ultralytics`.

---

## 2. Hosting Platform Comparison

| Platform | Container RAM | Persistent SQLite Disk | Verdict for Smart-Traffic-AI |
| :--- | :--- | :--- | :--- |
| **Railway** *(Recommended)* | **Trial:** `1 GB` RAM / `2 vCPU` (`$5` free credit, 30 days, no card)<br>**Hobby:** up to `48 GB` RAM (`$5/mo` minimum usage) | Yes (Mount Volume at `/app/data`, `0.5 GB` Trial / `5 GB` Hobby) | **Best Fit.** Supports Docker, chunked `200 MB` `.mp4` uploads, long-lived MJPEG streams, `--workers 1`, and SQLite volumes (`railway.toml` included). |
| **Render** | **Free / Starter:** `512 MB` (❌ crashes/OOMs)<br>**Standard:** `2 GB` (`$25/mo`) | Yes (Persistent Disk at `/app/data` on paid plans) | **Production Paid Fit** (`render.yaml` configured for `plan: standard`). Free tier will OOM under PyTorch/YOLO inference. |
| **Google Cloud Run** | Up to `32 GiB` RAM (**Always-Free** monthly quota covers `240k vCPU-s` + `450k GiB-s`, deploy with `--memory 2Gi`) | ❌ Ephemeral container FS (lost on scale-to-zero / restart) | **Best Free Stateless Demo.** Enforce `<= 30 MB` `.mp4` clips due to Cloud Run's `32 MB` HTTP/1.1 request limit unless paired with Cloud Storage. |
| **Render Free / Koyeb Free / Fly Free / HF Spaces Free** | `256–512 MB` RAM (or Hugging Face Docker SDK requires `$9/mo` PRO plan) | Ephemeral | ❌ Not suitable for un-modified CPU PyTorch + YOLOv8 + RapidOCR on free personal tiers. |

---

## 3. Step-by-Step Deployment

### Option A: Deploy to Railway (Recommended)
1. Commit and push the added deployment config files (`Dockerfile`, `.dockerignore`, `start.sh`, `railway.toml`, `.env.example`, `DEPLOYMENT.md`) to `https://github.com/ayushucer/Smart-Traffic-AI`.
2. Sign in at [railway.app](https://railway.app/) with your GitHub account.
3. Click **New Project → Deploy from GitHub Repo → `ayushucer/Smart-Traffic-AI`**.
4. Railway automatically detects `railway.toml` and builds `Dockerfile` (installing CPU PyTorch + pre-caching `yolov8n.pt`, `helmet.pt`, `license_plate.pt`).
5. **Recommended:** Under service **Settings → Volumes**, add a Volume mounted at **`/app/data`** so SQLite and evidence images persist across redeploys.
6. Under **Settings → Networking**, click **Generate Domain** to get your HTTPS URL (e.g., `https://<app>.up.railway.app`).
7. Ensure memory limit is at least **`1 GB`** (or upgrade to Hobby `2 GB` for heavy traffic videos) and replicas stay at **`1`**.

### Option B: Deploy to Google Cloud Run (Stateless Demo on Always-Free Quota)
With `gcloud` CLI authenticated against a GCP billing project:
```bash
gcloud run deploy smart-traffic-ai \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 1 \
  --concurrency 80 \
  --timeout 900 \
  --set-env-vars "OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=2,MPLCONFIGDIR=/tmp/matplotlib,YOLO_CONFIG_DIR=/tmp/Ultralytics"
```
*(Keep uploaded `.mp4` clips under `30 MB` on Cloud Run due to the `32 MB` HTTP/1.1 request cap, and expect SQLite history to reset on new container cold starts.)*

### Option C: Local Docker Verification
```bash
docker build -t smart-traffic-ai .
docker run --rm -p 8000:8000 -v smart_traffic_data:/app/data smart-traffic-ai
```
Open `http://127.0.0.1:8000/` and inspect `http://127.0.0.1:8000/api/health`.

---

## 4. Post-Deployment Verification Checklist
Once the cloud service returns `Running`, verify every check on your live URL (`https://<your-live-domain>`):
1. `GET https://<your-live-domain>/api/health` → HTTP `200`, `model_ready: true`, `anpr_ocr_ready: true`.
2. Open `https://<your-live-domain>/` in your browser → header shows **`Server Connected`**, zero console errors.
3. Upload a short test `.mp4` (`< 25 MB` recommended on 1 GB instances) → verify live `/video_feed`, `/api/stats`, `/api/anpr/records`, `/api/violations/history`, and `/api/tracks`.
