"""FastAPI web server for Smart-Traffic-AI with live video feed and MP4 upload."""

from pathlib import Path
import re
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config, database, reports
from app.detector import TrafficDetector

app = FastAPI(title="Smart-Traffic-AI", version="1.0.0")
database.init_db()
_initial_stop_line = database.get_stop_line_config()
_initial_wrong_way = database.get_wrong_way_config()
detector = TrafficDetector(
    on_snapshot=database.record_snapshot,
    on_event_start=database.record_congestion_event,
    on_event_end=database.update_congestion_event_end,
    on_emergency_alert=database.record_emergency_alert,
    on_signal_cycle=database.record_signal_cycle,
    on_accident_alert=database.record_accident_event,
    on_plate_detected=database.record_plate_detection,
    on_violation=database.record_violation,
    on_violation_plate_link=database.update_violation_plate,
    on_tracks_flush=database.upsert_vehicle_tracks,
    stop_line_enabled=_initial_stop_line["enabled"],
    stop_line_ratio=_initial_stop_line["line_ratio"],
    wrong_way_config={
        k: _initial_wrong_way[k]
        for k in ("enabled", "layout_mode", "primary_direction", "secondary_direction", "split_ratio")
    },
)


class AccidentReviewRequest(BaseModel):
    """Payload for operator review of a possible accident record."""

    status: str
    notes: str = ""


class StopLineConfigRequest(BaseModel):
    """Payload for per-camera virtual stop-line configuration."""

    enabled: bool
    line_ratio: float | None = None


class ViolationReviewRequest(BaseModel):
    """Payload for operator review of an advisory traffic violation record."""

    review_status: str


class WrongWayEventRequest(BaseModel):
    """Optional external wrong-way event ingested into unified violation history."""

    video_name: str = "external"
    vehicle_type: str = "normal_vehicle"
    track_id: int = -1
    confidence: float = 0.85
    details: str = "Vehicle detected moving opposite to permitted lane direction."
    plate_number: str = ""


class WrongWayConfigRequest(BaseModel):
    """Payload for per-camera lane-direction wrong-way configuration."""

    enabled: bool
    layout_mode: str | None = None
    primary_direction: str | None = None
    secondary_direction: str | None = None
    split_ratio: float | None = None

config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
config.PLATES_DIR.mkdir(parents=True, exist_ok=True)
config.EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return user-friendly JSON errors for unexpected server failures."""
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Please try again."},
    )


def _safe_mp4_destination(original_name: str | None) -> Path:
    """Build a safe local destination path inside uploads/ for an MP4 upload."""
    base_name = Path(original_name or "traffic.mp4").name
    suffix = Path(base_name).suffix.lower()
    if suffix not in config.ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only .mp4 video files are supported.",
        )
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(base_name).stem).strip("_") or "traffic"
    unique_tag = uuid.uuid4().hex[:8]
    return config.UPLOADS_DIR / f"{stem}_{unique_tag}.mp4"


@app.get("/")
def serve_dashboard() -> FileResponse:
    """Serve the main traffic monitoring dashboard page."""
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Return empty 204 response to avoid 404 log noise for browser favicon requests."""
    return Response(status_code=204)


@app.get("/api/health")
def health_check() -> dict:
    """Confirm the web server is running and report active system capabilities."""
    stats = detector.get_stats()
    return {
        "status": "ok",
        "app": "Smart-Traffic-AI",
        "mode": "Real-Time Traffic Monitoring & Intelligence",
        "capabilities": [
            "Real-Time Vehicle Detection & Tracking",
            "Traffic Analytics, Trends & Comparison",
            "CSV & PDF Reporting",
            "Multi-Signal Congestion Intelligence",
            "Emergency Priority & Ambulance Signage OCR",
            "Adaptive Traffic Signal Simulation",
            "Advisory Road Accident Detection",
            "Indian Number Plate Recognition (ANPR)",
            "Traffic Violation Detection (Advisory)",
            "Real-Time Playback Controls & Processed Video Output",
            "Persistent Vehicle Tracking History",
        ],
        "vehicle_categories": list(config.VEHICLE_CATEGORY_LABELS.values()),
        "model_ready": stats["model_ready"],
        "active_model_name": stats["active_model_name"],
        "supports_ambulance_ocr": stats["supports_ambulance_ocr"],
        "supports_emergency_vehicles": stats["supports_emergency_vehicles"],
        "anpr_plate_model_ready": stats["anpr"]["plate_model_ready"],
        "anpr_plate_model_name": stats["anpr"]["plate_model_name"],
        "anpr_ocr_ready": stats["anpr"]["ocr_ready"],
        "violations_helmet_model_ready": stats["violations"]["helmet_model_ready"],
        "violations_wrong_way_ready": stats["violations"]["wrong_way_module_present"],
        "device": config.DEVICE,
    }


@app.get("/api/stats")
def get_stats() -> dict:
    """Return live vehicle counts, active count, and congestion metrics."""
    return detector.get_stats()


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    """Stream live annotated MJPEG video frames to the dashboard."""
    return StreamingResponse(
        detector.generate_mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> dict:
    """Stream an uploaded MP4 video to disk in chunks and start analyzing it."""
    dest_path = _safe_mp4_destination(file.filename)
    bytes_written = 0

    try:
        with dest_path.open("wb") as out_file:
            while chunk := await file.read(config.UPLOAD_CHUNK_SIZE):
                bytes_written += len(chunk)
                if bytes_written > config.MAX_UPLOAD_SIZE_BYTES:
                    out_file.close()
                    dest_path.unlink(missing_ok=True)
                    max_mb = config.MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {max_mb} MB limit for 8GB RAM laptops.",
                    )
                out_file.write(chunk)
    finally:
        await file.close()

    if bytes_written == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    cap = cv2.VideoCapture(str(dest_path))
    can_open = cap.isOpened()
    cap.release()
    if not can_open:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Could not read this MP4 video. Please try a standard H.264 MP4 file.",
        )

    detector.load_video(dest_path)
    return {
        "status": "ok",
        "filename": dest_path.name,
        "size_mb": round(bytes_written / (1024 * 1024), 2),
        "model_ready": detector.is_model_ready(),
        "message": detector.get_stats()["status_message"],
    }


@app.post("/api/reset")
def reset_monitor() -> dict:
    """Stop active video playback and reset all traffic counters."""
    detector.reset()
    return {"status": "ok", "message": "Traffic monitor reset."}


@app.post("/api/video/start")
def start_video_playback() -> dict:
    """Start or restart processing for the currently loaded MP4 video."""
    try:
        stats = detector.start()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "playback": stats["playback"], "stats": stats}


@app.post("/api/video/pause")
def pause_video_playback() -> dict:
    """Pause active video processing cleanly on current frame."""
    stats = detector.pause()
    return {"status": "ok", "playback": stats["playback"], "stats": stats}


@app.post("/api/video/resume")
def resume_video_playback() -> dict:
    """Resume paused video processing."""
    stats = detector.resume()
    return {"status": "ok", "playback": stats["playback"], "stats": stats}


@app.post("/api/video/stop")
def stop_video_playback() -> dict:
    """Stop active video playback while keeping collected stats and processed video."""
    stats = detector.stop()
    return {"status": "ok", "playback": stats["playback"], "stats": stats}


@app.get("/api/video/output/{filename}")
def get_processed_video_output(filename: str) -> FileResponse:
    """Serve processed annotated MP4 output saved inside data/outputs/ safely."""
    safe_name = Path(filename).name
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.mp4", safe_name):
        raise HTTPException(status_code=400, detail="Invalid processed video filename.")
    out_path = config.OUTPUTS_DIR / safe_name
    if not out_path.is_file():
        raise HTTPException(status_code=404, detail="Processed video not found.")
    return FileResponse(out_path, media_type="video/mp4", filename=safe_name)


@app.get("/api/tracks")
def get_vehicle_tracking_history(
    vehicle_type: str | None = Query(default=None),
    date: str | None = Query(default=None),
    query: str | None = Query(default=None),
) -> dict:
    """Return persistent SQLite vehicle tracking history with category totals."""
    try:
        return database.get_vehicle_tracks(
            vehicle_type=vehicle_type,
            date_filter=date,
            query=query,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tracks/clear")
def clear_vehicle_tracking_history() -> dict:
    """Clear only stored vehicle_tracks records without touching other tables."""
    database.clear_vehicle_tracks()
    return {"status": "ok", "message": "Vehicle tracking history cleared."}


@app.get("/api/analytics")
def get_analytics() -> dict:
    """Return SQLite traffic history, category breakdown, and congestion summary."""
    return database.get_analytics(limit=config.ANALYTICS_MAX_POINTS)


@app.post("/api/analytics/clear")
def clear_analytics() -> dict:
    """Clear stored SQLite traffic history."""
    database.clear_history()
    return {"status": "ok", "message": "Traffic analytics history cleared."}


@app.get("/api/analytics/advanced")
def get_advanced_analytics(date: str | None = Query(default=None)) -> dict:
    """Return peak hour, daily/weekly reports, comparison, trend, and date history."""
    try:
        return database.get_advanced_analytics(date_filter=date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.") from exc


@app.get("/api/reports/csv")
def download_csv_report(
    report_type: str = Query(default="snapshots"),
    date: str | None = Query(default=None),
) -> Response:
    """Download snapshots, daily, or weekly traffic reports as a CSV file."""
    try:
        filename, csv_content = database.export_csv(
            report_type=report_type, date_filter=date
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=csv_content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/reports/pdf")
def download_pdf_report(date: str | None = Query(default=None)) -> Response:
    """Download a formatted PDF traffic analytics and congestion summary report."""
    try:
        filename, pdf_bytes = reports.generate_pdf_report(date_filter=date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.") from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/congestion")
def get_congestion_intelligence() -> dict:
    """Return real-time congestion score, occupancy, stopped ratio, and zone status."""
    return detector.get_congestion_intelligence()


@app.get("/api/congestion/events")
def get_congestion_events(
    date: str | None = Query(default=None),
    severity: str | None = Query(default=None),
) -> dict:
    """Return logged congestion alert events and severity summary."""
    try:
        return database.get_congestion_events(date_filter=date, severity=severity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/congestion/clear")
def clear_congestion_events() -> dict:
    """Clear congestion alert events without touching snapshot history."""
    database.clear_congestion_events()
    return {"status": "ok", "message": "Congestion alert events cleared."}


@app.get("/api/emergency")
def get_emergency_status() -> dict:
    """Return live emergency vehicle count, priority status, and latest alert."""
    return detector.get_emergency_status()


@app.get("/api/emergency/alerts")
def get_emergency_alerts(
    date: str | None = Query(default=None),
    vehicle_type: str | None = Query(default=None),
) -> dict:
    """Return SQLite emergency detection history and counts per type."""
    try:
        return database.get_emergency_alerts(date_filter=date, vehicle_type=vehicle_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/emergency/clear")
def clear_emergency_alerts() -> dict:
    """Clear only emergency alerts without touching other SQLite tables."""
    database.clear_emergency_alerts()
    return {"status": "ok", "message": "Emergency vehicle alerts cleared."}


@app.get("/api/signals")
def get_signal_status() -> dict:
    """Return simulated adaptive signal state, countdown, and lane densities."""
    return detector.get_signal_status()


@app.get("/api/signals/history")
def get_signal_history(date: str | None = Query(default=None)) -> dict:
    """Return SQLite signal timing history and summary."""
    try:
        return database.get_signal_history(date_filter=date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.") from exc


@app.post("/api/signals/clear")
def clear_signal_history() -> dict:
    """Clear only signal_history without touching other SQLite tables."""
    database.clear_signal_history()
    return {"status": "ok", "message": "Signal timing history cleared."}


@app.get("/api/accidents")
def get_accident_status() -> dict:
    """Return live advisory possible-accident status and camera ID."""
    return detector.get_accident_status()


@app.get("/api/accidents/events")
def get_accident_events(
    date: str | None = Query(default=None),
    status: str | None = Query(default=None),
) -> dict:
    """Return recorded possible-accident events and review summary."""
    try:
        return database.get_accident_events(date_filter=date, status_filter=status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/accidents/{event_id}/review")
def review_accident_event(event_id: int, body: AccidentReviewRequest) -> dict:
    """Allow users to mark a recorded accident event as Reviewed or False Alarm."""
    try:
        updated = database.review_accident_event(
            event_id=event_id, status=body.status, notes=body.notes
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Accident event not found.")
    return {"status": "ok", "event": updated}


@app.post("/api/accidents/clear")
def clear_accident_events() -> dict:
    """Clear only accident_events without touching other SQLite tables."""
    database.clear_accident_events()
    return {"status": "ok", "message": "Recorded accident events cleared."}


@app.get("/api/anpr")
def get_anpr_status() -> dict:
    """Return live Indian ANPR status, recognized plate count, and latest detection."""
    return detector.get_anpr_status()


@app.get("/api/anpr/records")
def get_anpr_records(
    query: str | None = Query(default=None),
    date: str | None = Query(default=None),
    plate_status: str | None = Query(default=None),
) -> dict:
    """Return searchable Indian registration plate history and Recognized/Unreadable counts."""
    try:
        return database.get_plate_detections(
            query=query, date_filter=date, plate_status=plate_status
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/anpr/snapshot/{filename}")
def get_anpr_snapshot(filename: str) -> FileResponse:
    """Serve a locally captured JPEG number-plate snapshot safely."""
    safe_name = Path(filename).name
    if not re.fullmatch(r"[A-Za-z0-9_]+\.jpg", safe_name):
        raise HTTPException(status_code=400, detail="Invalid snapshot filename.")
    snap_path = config.PLATES_DIR / safe_name
    if not snap_path.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found.")
    return FileResponse(snap_path, media_type="image/jpeg")


@app.post("/api/anpr/clear")
def clear_anpr_records() -> dict:
    """Clear only stored number_plates history and snapshot thumbnails."""
    database.clear_plate_detections()
    return {"status": "ok", "message": "Recognized number plate history cleared."}


@app.get("/api/violations")
def get_violations_status() -> dict:
    """Return live advisory traffic violation metrics and stop-line configuration."""
    return detector.get_violation_status()


@app.get("/api/violations/history")
def get_violations_history(
    violation_type: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    date: str | None = Query(default=None),
    query: str | None = Query(default=None),
    plate_status: str | None = Query(default=None),
) -> dict:
    """Return filterable advisory violation history with per-type totals."""
    try:
        return database.get_violations(
            violation_type=violation_type,
            review_status=review_status,
            date_filter=date,
            query=query,
            plate_status=plate_status,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/violations/stop-line")
def get_stop_line_config() -> dict:
    """Return active per-camera stop-line configuration."""
    return database.get_stop_line_config()


@app.post("/api/violations/stop-line")
def update_stop_line_config(body: StopLineConfigRequest) -> dict:
    """Update per-camera stop-line configuration in SQLite and live detector."""
    try:
        saved = database.set_stop_line_config(
            enabled=body.enabled, line_ratio=body.line_ratio
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    detector.set_stop_line(saved["enabled"], saved["line_ratio"])
    return {"status": "ok", "stop_line": saved}


@app.post("/api/violations/{violation_id}/review")
def review_violation_record(violation_id: int, body: ViolationReviewRequest) -> dict:
    """Update advisory review status (Pending Review, Reviewed, Dismissed)."""
    try:
        updated = database.review_violation(violation_id, body.review_status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Violation record not found.")
    return {"status": "ok", "violation": updated}


@app.post("/api/violations/wrong-way")
def ingest_wrong_way_violation(body: WrongWayEventRequest) -> dict:
    """Ingest external wrong-way detections cleanly into unified violations."""
    vtype = body.vehicle_type.strip().lower()
    if vtype not in config.VEHICLE_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"vehicle_type must be one of {config.VEHICLE_CATEGORIES}",
        )
    if body.confidence < 0.0 or body.confidence > 1.0:
        raise HTTPException(
            status_code=400,
            detail="confidence must be between 0.0 and 1.0.",
        )
    result = detector.ingest_wrong_way_violation(
        video_name=body.video_name,
        vehicle_type=vtype,
        track_id=body.track_id,
        confidence=body.confidence,
        details=body.details,
        plate_number=body.plate_number,
    )
    return {"status": "ok", **result}


@app.get("/api/violations/wrong-way-config")
def get_wrong_way_config() -> dict:
    """Return active per-camera wrong-way lane-direction configuration."""
    return database.get_wrong_way_config()


@app.post("/api/violations/wrong-way-config")
def update_wrong_way_config(body: WrongWayConfigRequest) -> dict:
    """Update per-camera wrong-way lane directions in SQLite and live detector."""
    try:
        saved = database.set_wrong_way_config(
            enabled=body.enabled,
            layout_mode=body.layout_mode,
            primary_direction=body.primary_direction,
            secondary_direction=body.secondary_direction,
            split_ratio=body.split_ratio,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    detector.set_wrong_way_config(
        enabled=saved["enabled"],
        layout_mode=saved["layout_mode"],
        primary_direction=saved["primary_direction"],
        secondary_direction=saved["secondary_direction"],
        split_ratio=saved["split_ratio"],
    )
    return {"status": "ok", "wrong_way": saved}


@app.get("/api/violations/evidence/{file_path:path}")
def get_violation_evidence(file_path: str) -> FileResponse:
    """Serve locally captured JPEG evidence from root or organized YYYY-MM-DD/type subfolders."""
    parts = [p for p in Path(file_path).parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or len(parts) > 3:
        raise HTTPException(status_code=400, detail="Invalid evidence path.")
    if not re.fullmatch(r"[A-Za-z0-9_]+\.jpg", parts[-1]):
        raise HTTPException(status_code=400, detail="Invalid evidence filename.")
    for seg in parts[:-1]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", seg):
            raise HTTPException(status_code=400, detail="Invalid evidence folder segment.")
    base_dir = config.EVIDENCE_DIR.resolve()
    img_path = (base_dir / Path(*parts)).resolve()
    if not img_path.is_relative_to(base_dir):
        raise HTTPException(status_code=400, detail="Invalid evidence path.")
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail="Evidence image not found.")
    return FileResponse(img_path, media_type="image/jpeg")


@app.post("/api/violations/clear")
def clear_violation_records() -> dict:
    """Clear only stored traffic_violations rows and evidence JPEG files."""
    database.clear_violations()
    detector.clear_violations_state()
    return {"status": "ok", "message": "Traffic violation records cleared."}
