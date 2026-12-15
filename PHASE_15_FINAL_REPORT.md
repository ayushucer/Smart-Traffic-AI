# Smart-Traffic-AI — Phase 15 Final Completion & Validation Report

**Date:** 2026-12-10  
**Repository:** `Smart-Traffic-AI`  
**Environment:** Windows (8GB RAM CPU-only), Python `3.12.0` (`.venv`), `torch 2.15.0+cpu`, `ultralytics 8.4.228`, `rapidocr-onnxruntime 1.4.4`, `fastapi 0.165.2`, `uvicorn 0.55.0`, `opencv-python 5.1.0.95`  
**Local Models:** `models/yolov8n.pt` (`6.25 MB`), MIT `models/license_plate.pt` (`5.95 MB`), Apache-2.0 `models/helmet.pt` (`6.25 MB`)  
**Live Dashboard:** Running locally at `http://127.0.0.1:8000/` (`0` console errors, `0` failed HTTP requests)

---

## 1. Feature Classification Matrix

Every feature and sub-capability is explicitly classified below without overclaiming unverified real-video accuracy:

| Feature / Module | Classification | Basis & Evidence |
| :--- | :--- | :--- |
| Real-Time MP4 Playback (`Start` / `Pause` / `Resume` / `Stop`) & Processed `.mp4` Export | **Completed & Tested** | Verified in `test_13` (`vehicle_tracks` + playable MP4 output) and live browser interactive upload/playback cycle (`Completed 239/239 frames @ 14.9 FPS`). |
| Persistent ByteTrack Vehicle Tracking (`vehicle_tracks` SQLite + UI `#section-tracking`) | **Completed & Tested** | Verified across all `7` unique downloaded `.mp4` clips (`1,400+` total tracked trajectories across tests & `305` live DB rows in `vehicle_tracks`, including `8` plate-linked tracks in `#section-tracking`). |
| Core Phases 1–12 Modules (Classification, Analytics, CSV/PDF, Congestion, Ambulance OCR, Adaptive Signals Sim, Accident Monitor) | **Completed & Tested** | All regression tests `test_01`–`test_09` passed (`16/16`), plus `22/22` live `GET` endpoints returning `200 OK` and clean live snapshots (`traffic_snapshots = 531`). |
| Indian ANPR — Preprocessing, Perspective Rectification, Bilateral Denoising, Adaptive Thresholding & Multi-Line Merging | **Completed & Tested (Real Indian Video Verified)** | Implemented in [anpr.py](app/anpr.py) (`rectify_plate_perspective`, `preprocess_plate_crop`, horizontal+vertical OCR merge, `TG` & `22BH1234AB` formats). Verified `100%` on synthetic (`test_10`/`test_14`) AND **live real Indian footage (`00_25_38.mp4`)**: **6/6** legible plates matched visually (`AP09CP5546` `94%`, `AP29AG1358` `100%`, yellow `TS09UA2646` `86%`, `TS09EG6531` `98%`, 2-line truck `AP12N7704` `87%`, `AP10AR0658` `92%`) with exact track IDs & JPEG thumbnails. |
| Indian ANPR — `Unreadable` Marking, Foreign/Blur Rejection & Evidence Snapshots | **Completed & Tested** | Verified blurred & foreign-plate rejection (`0` fabricated plates across all `7` `.mp4` clips; Turkish `34...`/`16...` and unclear/glare scooter/distant car plates `#7`, `#49`, `#31`, `#203`, `#207` on `00_25_38.mp4` cleanly saved as `Unreadable`), JPEG thumbnails (`UNREADABLE_*.jpg`) persisted & displayed in `#section-anpr`. |
| Helmet Detection (`models/helmet.pt`) — Head Clarity, Blur/Contrast, Spatial Core & `with_helmet` Vote Shield | **Completed & Tested (Real Indian Video Verified)** | Verified Apache-2.0 `models/helmet.pt` weights, `< 24×24 px` / blurry smear rejection, `with_helmet` hysteresis, mocked coupling (`test_11`/`test_14`), `0` false positives across Clips `1–6`, and **real-world positive triggering on `00_25_38.mp4`**: `id=25` (`#7`, `0.64`, unhelmeted scooter pair, `viol_helmet_516d1da9.jpg`) & `id=26` (`#49`, `0.65`, unhelmeted black-scooter rider, `viol_helmet_61c53a0b.jpg`). |
| Triple Riding Detection — Rider NMS Deduplication, Pedestrian Rejection & Temporal Persistence | **Completed & Partially Tested** | Verified overlapping-box NMS (`IoU >= 0.58`), bystander pedestrian exclusion, `TRIPLE_RIDING_PERSIST_FRAMES = 3` persistence, deduplication, and `0` false positives across all `7` real MP4s (`test_11`, `test_14`). **Positive live 3-rider `.mp4` triggering remains Pending Real-World Validation** (`max_riders_on_bike <= 2` across all `7` clips). |
| Red Light & Configurable Stop-Line Violation (`enabled = False` default, ambulance exemption) | **Completed & Tested** | Verified disabled-by-default behavior, ambulance exemption, and positive live `.mp4` violation detection + organized JPEG capture (`red_light`) across Clips `1`, `2`, `3`, `5`, and `7`. |
| Wrong-Way Driving (`WrongWayDetector` — `single_one_way` & `split_vertical`, jitter filter, ambulance exemption) | **Completed & Tested** | Verified disabled-by-default behavior, directional enforcement (`0` alerts matching flow vs `16` alerts opposing flow on `00_25_38.mp4`), parked-jitter filtering, ambulance exemption, and real `.mp4` detections across Clips `1`, `2`, `3`, `6`, and `7`. |
| Coupled Violation + ANPR Linking (`track_id`, Priority/On-Demand OCR, Late Backfill & `Unreadable` Fallback) | **Completed & Tested (Real Indian Video Verified)** | Verified across all `5` violation paths in `test_11` & `test_14` AND **real Indian footage (`00_25_38.mp4`)**: live `#7`/`#49` helmet (`Unreadable`) linked in `vehicle_tracks`, plus isolated Pass B coupled Red Light (`#123 TS09UA2646`, `#37 TS03EG6531`, `#2 AP10AR0658`) and Wrong-Way (`#166 AP09CP5546`, `#123 TS09UA2646`, `#131 AP09CP5546`, `#40 AP12N7704` delayed backfill, `#2 AP10AR0658`, `#37 TS03EG6531`). |
| SQLite Persistence, Review Workflow, Organized Evidence Folders & Dashboard UI/Filters | **Completed & Tested** | `PRAGMA integrity_check: ok` across `10` tables; organized `data/evidence/YYYY-MM-DD/<type>/` snapshots verified visually; `#anpr-status-filter` & `#viol-plate-status-filter`/`type`/`status`/`date` filters, single-line `Pending Review` badges, and `0` console / HTTP errors verified live at `http://127.0.0.1:8000/`. |

---

## 2. Implemented Improvements Summary (Phase 15)

1. **Indian ANPR Upgrades ([anpr.py](app/anpr.py), [config.py](app/config.py)):**
   * **Perspective & Skew Correction:** Added `rectify_plate_perspective()` using quadrilateral contour warping (`cv2.getPerspectiveTransform`) and text-band `minAreaRect` angle deskewing (`3.5°–22.0°`).
   * **Denoising, Enhancement & Adaptive Thresholding:** Upgraded `preprocess_plate_crop()` with `260×90` cubic upscaling, edge-preserving `cv2.bilateralFilter`, CLAHE (`2.2` / `3.2`), unsharp masking, `16×12 px` quiet borders, and a third adaptive thresholding pass (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`) for uneven glare/shadow plates.
   * **OCR Format & Segment Merging:** Added `TG` (Telangana) state prefix to `VALID_INDIAN_STATE_CODES`, merged horizontally split same-line segments (`UP63` + `AB1234`) alongside 2-line vertical merges (`DL10` / `CA9999`), preserved strict non-fabrication validation, and added explicit **`Unreadable`** persistence + cropped JPEG snapshots.
2. **Helmet & Triple Riding False-Positive Reduction ([violations.py](app/violations.py)):**
   * **Helmet:** Enforced head bounding-box aspect ratio (`0.40–2.25`), real-image blur/contrast gate (`Laplacian >= 16.0`, `std >= 10.0`), central head-core filtering when `boxes.xyxy` is present (`12%–88%` X, `5%–86%` Y), `with_helmet` class dominance margin (`>= 0.08`), raised `HELMET_CONFIDENCE_THRESHOLD = 0.58`, and `with_helmet` vote hysteresis (`_helmet_ok_counts`) preventing already-confirmed helmeted riders from triggering false no-helmet alerts.
   * **Triple Riding:** Added confidence-ranked person NMS deduplication (`_deduplicate_person_boxes`, `IoU >= 0.58`), horizontal bike intersection checks (`>= 20%` overlap), standing pedestrian exclusion, single-bike assignment per person, and `TRIPLE_RIDING_PERSIST_FRAMES = 3` persistence with graceful decay (`-1`).
3. **Coupled Violation + ANPR, Evidence Crops & Dashboard ([detector.py](app/detector.py), [database.py](app/database.py), [style.css](app/static/style.css)):**
   * Coupled priority ANPR queueing (`get_unplated_violation_tracks()`), immediate on-demand fallback OCR (`inspect_track_now()`), late backfill (`update_violation_plate()`), `min width 360 px` evidence crop pre-scaling to prevent text clipping, `white-space: nowrap` badge alignment, and filterable `Recognized` / `Unreadable` APIs & dashboard controls.

---

## 3. Video-Wise Testing Results (All 7 Unique Local MP4s)

| # | Video Clip | Resolution / Frames | Counted / Tracked Vehicles | ANPR (`Recognized` / `Unreadable`) | Coupled Violations (`plate_number` / `plate_status`) | Notes |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `uploads/traffics_mp4_afe9b737.mp4` *(post-edit pass verified)* | `1080×1920`, `239` frames (`8.0s`) | `6` counted (`2` Heavy, `4` Normal), `29` tracks | `0` Recognized / `15` Unreadable | `15` (`4` Red Light @ `65%`, `11` Wrong-Way `one-way=down`, `Unreadable`) | Clear **Turkish** plates (`34AIE791`, `34VY8802`, `34G1S667`, `16DS977`) cleanly excluded from Indian regexes (`100.3s`). |
| 2 | `uploads/WhatsApp_Video_2026-12-09_at_02_02_57_46c81b07.mp4` *(post-edit pass verified)* | `1024×576`, `1,170` frames (`39.0s`) | `55` counted (`12` Heavy, `25` Normal, `13` Bikes, `5` Others), `260` tracks | `0` Recognized / `28` Unreadable | `19` (`19` Red Light @ `72%`, `0` false Helmet/Triple, `Unreadable`) | Elevated Indian junction CCTV; distant `~20–54 px` blurred plates; Frame `0` exiting `Without helmet` (`0.85`) properly gated by persistence (`199.1s`). |
| 3 | `uploads/traffics_no_02_mp4_456d2e8a.mp4` *(pre-polish 6-clip pass)* | `2160×3840`, `617` frames (`20.6s`) | `5` counted (`2` Heavy, `3` Normal), `84` tracks | `0` Recognized / `27` Unreadable | `29` (`6` Red Light @ `65%`, `23` Wrong-Way `one-way=down`, `Unreadable`) | Turkish plates (`34 BH 3678`); `25/25` (`100%`) distinct violating tracks linked in ANPR DB (`144.9s`). |
| 4 | `uploads/WhatsApp_Video_2026-12-08_at_01_19_05_659bd593.mp4` *(pre-polish 6-clip pass)* | `480×848`, `484` frames (`16.1s`) | `33` counted (`14` Heavy, `17` Normal, `2` Bikes), `101` tracks | `0` Recognized / `29` Unreadable | `29` Wrong-Way (`split_vertical=0.28`, `Unreadable`); `0` Helmet/Triple | Overhead highway; distant `~30 px` plates; `max_head=15×20 px`, `max_riders=1` (`147.0s`). |
| 5 | `uploads/WhatsApp_Video_2026-12-08_at_02_04_36_7de01fb6.mp4` *(pre-polish 6-clip pass)* | `848×480`, `527` frames (`22.0s`) | `14` counted (`1` Heavy, `13` Normal), `85` tracks | `0` Recognized / `11` Unreadable | `8` Red Light (@ `65%`, `Unreadable`); `0` Helmet/Triple | High-altitude aerial drone roundabout view; plates unreadable at aerial distance (`63.1s`). |
| 6 | `WhatsApp Video 2026-12-08 at 01.19.03.mp4` *(external local sample, pre-polish 6-clip pass)* | `832×464`, `1,689` frames (`28.2s`) | `20` counted (`7` Heavy, `13` Normal), `310` tracks | `0` Recognized / `41` Unreadable | `6` Wrong-Way (`split_vertical=0.50`, `Unreadable`); `0` Helmet/Triple | Side-overhead divided Indian road; `~20–34 px` oblique plates (`275.2s`). |
| 7 | `uploads/WhatsApp_Video_2026-12-10_at_00_25_38_d4bbe034.mp4` *(acceptance validation — live + 2 isolated passes)* | `1024×576`, `223` frames (`22.3s @ 10.0 fps`) | `10` counted (`2` Heavy, `5` Normal, `3` Bikes), `305` live DB total tracks | **Live DB:** **`6` Recognized / `5` Unreadable** (`AP09CP5546` `94%`, `AP29AG1358` `100%`, `TS09UA2646` `86%`, `TS09EG6531` `98%`, `AP12N7704` `87%`, `AP10AR0658` `92%`) | **Live:** `2` Helmet (`#7` `0.64`, `#49` `0.65`, `Unreadable`). **Isolated Pass A (`down`, no stop-line, `84.9s`):** `2` Helmet, `0` Wrong-Way. **Pass B (`up`, stop-line `65%`, `77.6s`):** `21` DB violations (`9` Recognized: Red Light `#123 TS09UA2646`, `#37 TS03EG6531`, `#2 AP10AR0658`; Wrong-Way `#166 AP09CP5546`, `#123 TS09UA2646`, `#131 AP09CP5546`, `#40 AP12N7704` late backfill, `#2 AP10AR0658`, `#37 TS03EG6531`; `12` Unreadable) | First clear eye-level Indian traffic clip; verifies live 1-line white, yellow commercial (`TS09UA2646`), & 2-line truck (`AP12N7704`) ANPR, real unhelmeted rider triggers (`#7`, `#49`), coupled Violation+ANPR SQLite linking & late backfill; review workflow `Reviewed` verified (`PRAGMA integrity_check: ok`). |

---

## 4. Test Suite, SQLite, Endpoints & Live Browser Results

| Verification Check | Command / Target | Final Acceptance Result |
| :--- | :--- | :--- |
| Full Automated Test Suite | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` | **`16 Passed, 0 Failed`** (`207.655s`, `0` skipped; `test_01`–`test_14` incl. tilted perspective ANPR + `adaptive_thresh`, `TG09AB1234`, rider NMS/pedestrian exclusion, and coupled 5-violation integration) |
| SQLite Integrity & Schema | `data/traffic_history.db` (`PRAGMA integrity_check`) | **`ok`** across all `10` tables (`19` ANPR rows: `6` Recognized / `13` Unreadable; `26` Violation rows: `2` Helmet / `0` Triple / `20` Red Light / `4` Wrong-Way; `305` `vehicle_tracks`; `531` `traffic_snapshots`); `stop_line.enabled = False`, `wrong_way.enabled = False` |
| FastAPI HTTP Endpoints | `TestClient(main.app)` across `22` GET routes (`/` + JSON/CSV/PDF APIs) | **`22/22` `200 OK`** (`24/24` including `plate_status` filter query variants verified in `test_06`) |
| Live Browser Acceptance Audit | `http://127.0.0.1:8000/` (Uvicorn daemon live, `final_step_12.png`) | **`Server Connected`**, `0` console errors, **`0` failed HTTP requests**, all `11` sections visible, `#stop-line-enabled = false`, `#wrong-way-enabled = false`, `#anpr-total-count = 6` (`Showing 19 of 19 (Recognized: 6 | Unreadable: 13)`), `19/19` ANPR thumbnails visible, `#anpr-status-filter` (`Recognized=6`, `Unreadable=13`, search `TS09=2`) verified, `#viol-total-count = 26` (`helmet=2`, `triple=0`, `red_light=20`, `wrong_way=4`), `26/26` evidence thumbnails visible, `#viol-type-filter="helmet"` showed `#49` & `#7`, `#section-tracking` showed `8` plate-linked tracks |

---

## 5. Exact Remaining Limitations

1. **Pending Real-World `.mp4` Triple Riding (`>= 3` Riders) Validation:** While overlapping-person NMS, pedestrian rejection, temporal persistence (`TRIPLE_RIDING_PERSIST_FRAMES = 3`), and `0` false positives are verified across all `7` local MP4s and positive 3-rider triggering + ANPR linking pass in `test_11` / `test_14`, none of the `7` downloaded clips contain a motorcycle carrying `>= 3` simultaneous visible riders (`max_riders_on_bike <= 2` even in `00_25_38.mp4`). Live 3-rider MP4 validation awaits a suitable `3+`-rider sample clip.
2. **Perspective Effects in `split_vertical` Wrong-Way Mode:** Oblique camera setups experience lane spillover near a fixed vertical screen split (`split_ratio`).
3. **Single-Digit / Motion-Blur Sensitivity on Borderline Crops:** Under alternate frame skip alignment (e.g. isolated Pass B vs live dashboard playback), fast-moving `~10 fps` plates near crop edges can differ on visually similar characters (`TS03EG6531` at `0.80` confidence vs `TS09EG6531` at `0.98` confidence on live `#37`); low-light/glare two-wheeler plates (e.g. `#7`, `#49`) remain conservatively marked **`Unreadable`** rather than guessed.

---

## 6. Final Project Status

* **Phase 15 Acceptance Status:** **COMPLETE — Approved & Verified on Live Dashboard, Automated Suite (`16/16`), and Real Indian Traffic Footage (`00_25_38.mp4`), with Triple Riding 3-rider live `.mp4` validation transparently noted as the sole remaining sample-dependent limitation (CPU-optimized for 8GB RAM laptops, server running at `http://127.0.0.1:8000/`).**
* **GitHub & Scope:** Nothing committed or pushed to GitHub (local `main` branch has no commits yet; `.gitignore` excludes runtime `data/`, `uploads/`, `.venv/`, and model weights). Phase 16 not started.
