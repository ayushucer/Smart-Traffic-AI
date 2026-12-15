# Smart-Traffic-AI — Testing & Verification Report

**Date:** 2026-12-10  
**Phase 14 Status:** **Completed (Approved with Documented Limitations)**  
**Phase 15 Status:** **COMPLETE — Approved & Accepted on Real Indian Traffic Footage (`16/16` automated tests in `207.655s`, `7/7` local MP4s, `22/22` REST routes, `0` browser console/HTTP errors)** — Live Indian ANPR (`6/6` visually verified legible plates), positive Helmet violations (`#7`, `#49`), and coupled Red Light / Wrong-Way + ANPR linking verified on `WhatsApp_Video_2026-12-10_at_00_25_38_d4bbe034.mp4`; only Triple Riding (`>= 3` simultaneous riders) remains **Pending Real-World `.mp4` Validation** due to lack of a `3+`-rider clip across all `7` local MP4s.  
**Environment:** Windows, CPU-only Python `3.12.0` (`.venv`), `torch 2.15.0+cpu`, `ultralytics 8.4.228`, `rapidocr-onnxruntime 1.4.4`, `fastapi 0.165.2`, `uvicorn 0.55.0`, `opencv-python 5.1.0.95`  
**Models & OCR Engine:** `models/yolov8n.pt` (`6.25 MB`) + MIT-licensed `models/license_plate.pt` (`5.95 MB`) + Apache-2.0 `models/helmet.pt` (`6.25 MB`, `sharathhhhh/safetyHelmet-detection-yolov8`) + CPU `RapidOCR` (PaddleOCR ONNX for Ambulance signage OCR & Indian ANPR with perspective rectification, bilateral denoising & adaptive thresholding; OpenCV contour localization preserved as fallback).  
**Database:** `data/traffic_history.db` (`PRAGMA integrity_check: ok`, non-destructive SQLite persistence across `10` tables including `plate_status` on `number_plates` and `traffic_violations`, `session_key`, and `vehicle_tracks`)

---

## 1. Automated Test Suite (`tests/test_smart_traffic_ai.py`)

Command executed:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
**Summary:** **16 Passed, 0 Failed** (Runtime: `207.655s`)

| Test Case | Coverage | Result |
| :--- | :--- | :--- |
| `test_01_sqlite_persistence_and_analytics` | Unified 5-category (`heavy_vehicle`, `normal_vehicle`, `bike`, `other`, `ambulance`) SQLite snapshots & aggregation | **PASSED** |
| `test_01b_non_destructive_schema_migration` | Non-destructive migration from legacy schemas with zero data loss | **PASSED** |
| `test_01c_unified_class_mapping` | Mapping of COCO (`bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`) & custom labels (including `auto_rickshaw`) | **PASSED** |
| `test_02_advanced_reports_and_csv` | Peak hour, daily/weekly reports, comparison, trend analysis, date filtering, CSV export | **PASSED** |
| `test_03_pdf_report_export` | Formatted PDF summary report generation (`%PDF-` binary output) | **PASSED** |
| `test_04_congestion_intelligence_and_events` | Multi-signal congestion scoring (`0–100`), occupancy, slow/stopped ratio, zone status, SQLite `congestion_events` | **PASSED** |
| `test_05_real_videos_detection_tracking_and_reclassification` | Track upgrade to `ambulance`, real clips (`traffics_mp4_afe9b737.mp4` & `WhatsApp_Video_2026-12-08_at_01_19_05_659bd593.mp4`), zero false alerts | **PASSED** |
| `test_06_fastapi_routes_and_error_handling` | All REST/dashboard routes (`200 OK`), clean dashboard sections, `400`/`404` validation checks | **PASSED** |
| `test_07_emergency_ambulance_ocr_and_priority` | Normal `"AMBULANCE"` and mirrored `"ECNALUBMA"` hood OCR recognition, false-text rejection, SQLite alerts | **PASSED** |
| `test_08_signal_optimization_and_safety` | Adaptive green durations (`10s–45s`), conflict-free NS/EW interlock, emergency preemption, SQLite `signal_history` | **PASSED** |
| `test_09_accident_detection_and_review` | Normal traffic suppression (`0` alerts), collision + sudden stop deduplication (`1` alert), SQLite review workflow | **PASSED** |
| `test_10_indian_anpr_detection_ocr_and_storage` | Indian plate regexes (`SSDDLLDDDD`, `22BH1234AB`), 1-line & 2-line OCR, blur rejection, JPEG snapshot capture, deduplication & search | **PASSED** |
| `test_11_traffic_violations_and_evidence` | Triple Riding (`>= 3` riders), Red Light / Stop Line (disabled vs enabled vs ambulance exemption), Helmet model gating + min head clarity (`>= 24px`), Wrong-Way ingestion hook, ANPR linking & SQLite review | **PASSED** |
| `test_12_real_helmet_model_and_wrong_way_tracking` | Downloaded Apache-2.0 `models/helmet.pt` (`6.25 MB`, `With helmet`/`  Without helmet`), `WrongWayDetector` (`single_one_way` & `split_vertical`), parked jitter filter, ambulance exemption, evidence JPEGs & SQLite persistence | **PASSED** |
| `test_13_phase15_playback_outputs_tracking_and_dedup` | `Start`/`Pause`/`Resume`/`Stop`/replay playback states, playable annotated MP4 output without overwriting source clip, SQLite `vehicle_tracks`, organized `YYYY-MM-DD/wrong_way/` evidence path, and DB `(session_key, violation_type, track_id)` deduplication | **PASSED** |
| `test_14_coupled_anpr_and_all_violations` | End-to-end coupled Violation + ANPR integration across Helmet (`MH12DE1433`), Triple Riding (`Unreadable`), Red Light (`UP63AB1234`), and Wrong-Way (`Unreadable`), on-demand `inspect_track_now()`, zero duplication, and `plate_status` filtering | **PASSED** |

---

## 2. Indian ANPR Benchmark & Endpoint Verification

* **Synthetic Indian Plate Accuracy:** `6/6` (`100.0%`) exact reads across `UP63AB1234`, `MH12DE1433`, low-res `0.65x` `TN09AA0001`, Bharat series `22BH1234AB`, and 2-line yellow plates `DL10 / CA9999` & `KA01 / MJ2020`.
* **Blurry & Invalid Rejection Rate:** `4/4` (`100%`) cleanly rejected (`too_blurry` / `no_valid_indian_plate`) with `0` guessed plates.
* **FastAPI Endpoint Check (`TestClient`, 24/24 `200 OK`):** `GET /`, `/api/health`, `/api/stats`, `/api/analytics`, `/api/analytics/advanced`, `/api/reports/csv?report_type=snapshots`, `/api/reports/pdf`, `/api/congestion`, `/api/congestion/events`, `/api/emergency`, `/api/emergency/alerts`, `/api/signals`, `/api/signals/history`, `/api/accidents`, `/api/accidents/events`, `/api/anpr`, `/api/anpr/records`, `/api/anpr/records?plate_status=Unreadable`, `/api/violations`, `/api/violations/history`, `/api/violations/history?plate_status=Unreadable`, `/api/violations/stop-line`, `/api/violations/wrong-way-config`, `/api/tracks` all returned `200 OK`; invalid parameters (`plate_status=invalid`/`bad`, malformed dates), missing IDs, idle `/api/video/start`, and invalid/missing processed video/evidence paths returned structured `400`/`404` responses.
* **SQLite Live DB Verification:** `PRAGMA integrity_check` returned `ok` across all `10` tables (`accident_events`, `camera_stop_lines`, `camera_wrong_way_zones`, `congestion_events`, `emergency_alerts`, `number_plates`, `signal_history`, `traffic_snapshots`, `traffic_violations`, `vehicle_tracks`): `19` `number_plates` (`6` Recognized / `13` Unreadable), `26` `traffic_violations` (`2` Helmet, `0` Triple Riding, `20` Red Light, `4` Wrong-Way), `305` `vehicle_tracks`, and `531` `traffic_snapshots`; safety defaults verified disabled (`stop_line.enabled = False`, `wrong_way.enabled = False`).
* **Live Browser UI & Playback Audit (`http://127.0.0.1:8000/`):** Verified `"Server Connected"`, zero `"Phase "` strings in UI text, all `11` sections visible, `#stop-line-enabled = false`, `#wrong-way-enabled = false`, `#section-anpr` (`#anpr-total-count = 6`, `Showing 19 of 19 (Recognized: 6 | Unreadable: 13)`, `19/19` plate thumbnails loaded, `#anpr-status-filter` Recognized=`6`/Unreadable=`13`/search `TS09`=`2`), `#section-violations` (`#viol-total-count = 26`, `26/26` evidence thumbnails loaded, `#viol-type-filter="helmet"` showing `#49` & `#7`), `#section-tracking` (`8` plate-linked tracks), **`0` console errors**, and **`0` failed HTTP requests** (`final_step_12.png`).
* **Complete 7-Video Local Audit (`6` unique MP4s in `uploads/` + `WhatsApp Video 2026-12-08 at 01.19.03.mp4` external local sample) — Detailed Matrix in `PHASE_15_FINAL_REPORT.md`:**
  * Clips `1–6` ran end-to-end with `0` fabricated Indian plates (`recognized=0`), foreign Turkish plates (`34AIE791`, `34 BH 3678` etc.) and blurry distant plates (`18–54 px`) cleanly marked `Unreadable`, `25/25` (`100%`) track parity checked in SQLite, `0` false Helmet/Triple-Riding alarms, and clean organized evidence snapshots.
  * **Clip #7 (`uploads/WhatsApp_Video_2026-12-10_at_00_25_38_d4bbe034.mp4`, `1024×576`, `223 frames`, `10.0 fps`):** Confirmed **`6/6` visually verified live Indian plates** (`AP09CP5546` `94%`, `AP29AG1358` `100%`, yellow `TS09UA2646` `86%`, `TS09EG6531` `98%`, 2-line truck `AP12N7704` `87%`, `AP10AR0658` `92%`), honest `Unreadable` marking on glare/blurry bike & distant car plates (`#7`, `#49`, `#31`, `#203`, `#207`), **live Helmet violations** (`#7` `0.64` & `#49` `0.65`), and **isolated-DB coupled violations + Indian plates**: Pass A (`one_way=down`, `stop_line=False`, `84.9s`) produced `0` false Wrong-Way alerts; Pass B (`one_way=up`, `stop_line=True` @ `65%`, `77.6s`) produced `21` DB violations (`9` Recognized: Red Light `#123 TS09UA2646`, `#37 TS03EG6531` @ `0.80`, `#2 AP10AR0658`; Wrong-Way `#166 AP09CP5546`, `#123 TS09UA2646`, `#131 AP09CP5546`, `#40 AP12N7704` delayed backfill, `#2 AP10AR0658`, `#37 TS03EG6531`; `12` Unreadable) and passed review status (`Reviewed`) + DB integrity checks.

---

## 3. Known Limitations & Sample Video Requirements

1. **Pending Real-World `.mp4` Triple Riding (`>= 3` Riders) Validation:**
   * While overlapping-person NMS (`IoU >= 0.58`), bystander pedestrian exclusion, `TRIPLE_RIDING_PERSIST_FRAMES = 3` persistence, deduplication, and `0` false positives are verified across all `7` local MP4s, and positive 3-rider triggering + ANPR linking pass in `test_11` / `test_14`, none of the `7` downloaded clips contain a motorcycle carrying `>= 3` simultaneous visible riders (`max_riders_on_bike <= 2` even in `00_25_38.mp4`). Live 3-rider MP4 validation awaits a suitable `3+`-rider sample clip.
2. **Perspective Angle in Divided-Road Wrong-Way (`split_vertical`) & Borderline Character Confusion:** `split_vertical` divides frame width vertically at `split_ratio`, so strongly diagonal camera setups can experience lane spillover near the divider; additionally, fast-moving `~10 fps` plates under alternate frame-skip timing can vary slightly on visually similar characters (`TS03EG6531` @ `0.80` vs `TS09EG6531` @ `0.98`), while blurry/glare two-wheeler plates remain conservatively marked **`Unreadable`**.
3. **Configurable Safety Defaults & Privacy:** Stop-Line and Wrong-Way zones default to `enabled = False` until configured per camera intersection/flow; `data/` and `*.pt` are gitignored; advisory only (`Pending Review` / `Reviewed` / `Dismissed`), no automated challans or government lookups.
