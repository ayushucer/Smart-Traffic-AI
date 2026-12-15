"""Lightweight vehicle detection, tracking, counting, and ambulance OCR engine."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import importlib.util
from pathlib import Path
import threading
import time
from typing import Callable, Iterator
import uuid

import cv2
import numpy as np

from app import config
from app.accidents import AccidentDetector
from app.anpr import ANPRProcessor
from app.congestion import CongestionAnalyzer
from app.emergency import (
    AmbulanceTextRecognizer,
    EmergencyDetection,
    EmergencyMonitor,
    map_emergency_classes,
)
from app.signals import SignalOptimizer
from app.violations import ViolationDetector


def classify_congestion(active_vehicles: float) -> tuple[str, str]:
    """Map active vehicle count to (level_label, badge_color)."""
    if active_vehicles <= config.CONGESTION_LOW_MAX:
        return "Low", "green"
    if active_vehicles <= config.CONGESTION_MODERATE_MAX:
        return "Moderate", "yellow"
    return "Heavy", "red"


def _empty_counts() -> dict[str, int]:
    return {name: 0 for name in config.VEHICLE_CATEGORIES}


def map_model_classes(names: dict[int, str] | list[str]) -> dict[int, str]:
    """Map YOLO model class IDs strictly into Heavy, Normal, Bike, Other, or Ambulance."""
    items = enumerate(names) if isinstance(names, list) else names.items()
    mapped: dict[int, str] = {}
    for cls_id, raw_name in items:
        normalized = str(raw_name).strip().lower()
        category = config.MODEL_LABEL_ALIASES.get(normalized)
        if category:
            mapped[int(cls_id)] = category
    return mapped


def _resize_keep_aspect(
    frame: np.ndarray,
    max_w: int = config.MAX_INFER_WIDTH,
    max_h: int = config.MAX_INFER_HEIGHT,
) -> np.ndarray:
    """Resize frame preserving aspect ratio so portrait and landscape videos keep small-vehicle detail."""
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    new_w = max(2, int(w * scale) & ~1)
    new_h = max(2, int(h * scale) & ~1)
    if new_w == w and new_h == h:
        return frame
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _scale_box_to_source(
    box: tuple[int, int, int, int],
    src_shape: tuple[int, ...],
    dst_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    """Map bounding box coordinates from resized inference frame back to source frame."""
    dst_h, dst_w = dst_shape[:2]
    src_h, src_w = src_shape[:2]
    if src_w == dst_w and src_h == dst_h:
        return box
    sx = src_w / float(max(1, dst_w))
    sy = src_h / float(max(1, dst_h))
    x1, y1, x2, y2 = box
    return (
        max(0, int(round(x1 * sx))),
        max(0, int(round(y1 * sy))),
        min(src_w, int(round(x2 * sx))),
        min(src_h, int(round(y2 * sy))),
    )


class TrafficDetector:
    """Thread-safe single-worker video processor using CPU YOLOv8n + ByteTrack."""

    def __init__(
        self,
        model_path: Path | None = None,
        on_snapshot: Callable[[str, int, int, dict[str, int], str], None] | None = None,
        on_event_start: Callable[[dict], int] | None = None,
        on_event_end: Callable[[int, dict], None] | None = None,
        on_emergency_alert: Callable[[dict], int] | None = None,
        on_signal_cycle: Callable[[dict], int] | None = None,
        on_accident_alert: Callable[[dict], int] | None = None,
        on_plate_detected: Callable[[dict], int] | None = None,
        on_violation: Callable[[dict], int] | None = None,
        on_violation_plate_link: Callable[[str, int, str], None] | None = None,
        on_tracks_flush: Callable[[str, list[dict]], None] | None = None,
        outputs_dir: Path | None = None,
        stop_line_enabled: bool | None = None,
        stop_line_ratio: float | None = None,
        wrong_way_config: dict | None = None,
    ) -> None:
        self._explicit_model_path = model_path
        self._on_snapshot = on_snapshot
        self._on_tracks_flush = on_tracks_flush
        self._outputs_dir = outputs_dir or config.OUTPUTS_DIR
        self._user_on_plate_detected = on_plate_detected
        self._on_violation_plate_link = on_violation_plate_link
        self._congestion_analyzer = CongestionAnalyzer(
            on_event_start=on_event_start,
            on_event_end=on_event_end,
        )
        self._emergency_monitor = EmergencyMonitor(on_alert=on_emergency_alert)
        self._signal_optimizer = SignalOptimizer(on_signal_cycle=on_signal_cycle)
        self._accident_detector = AccidentDetector(on_accident_alert=on_accident_alert)
        self._anpr_processor = ANPRProcessor(on_plate_detected=self._handle_plate_detected)
        self._violation_detector = ViolationDetector(
            on_violation=on_violation,
            anpr_plate_lookup=self._anpr_processor.get_plate_for_track,
            anpr_inspect_fn=self._inspect_track_for_anpr,
        )
        if stop_line_enabled is not None or stop_line_ratio is not None:
            self._violation_detector.set_stop_line(
                config.DEFAULT_STOP_LINE_ENABLED if stop_line_enabled is None else stop_line_enabled,
                stop_line_ratio,
            )
        if wrong_way_config:
            self._violation_detector.set_wrong_way_config(
                enabled=bool(wrong_way_config.get("enabled", config.DEFAULT_WRONG_WAY_ENABLED)),
                layout_mode=wrong_way_config.get("layout_mode"),
                primary_direction=wrong_way_config.get("primary_direction"),
                secondary_direction=wrong_way_config.get("secondary_direction"),
                split_ratio=wrong_way_config.get("split_ratio"),
            )
        self._ambulance_ocr = AmbulanceTextRecognizer()
        self._lock = threading.Lock()
        self._model = None
        self._loaded_model_path: Path | None = None
        self._class_id_to_category: dict[int, str] = {}
        self._active_class_ids: list[int] = []
        self._person_class_id: int | None = None
        self._primary_emergency_classes: dict[int, str] = {}
        self._emergency_model = None
        self._loaded_emergency_model_path: Path | None = None
        self._separate_emergency_classes: dict[int, str] = {}
        self._supports_ambulance_ocr = (
            importlib.util.find_spec("rapidocr_onnxruntime") is not None
        )
        self._supports_emergency_vehicles = self._supports_ambulance_ocr
        self._video_path: Path | None = None
        self._stream_version = 0
        self._worker: threading.Thread | None = None
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._latest_jpeg: bytes = b""
        self._last_annotated_frame: np.ndarray | None = None
        self._reset_metrics_locked()
        self._set_idle_frame_locked()

    def resolve_model_path(self) -> Path:
        """Prefer custom weights if present locally; otherwise use yolov8n.pt."""
        if self._explicit_model_path is not None:
            return self._explicit_model_path
        if config.CUSTOM_MODEL_PATH.is_file():
            return config.CUSTOM_MODEL_PATH
        return config.MODEL_PATH

    def _reset_metrics_locked(self) -> None:
        self._total_vehicles = 0
        self._active_vehicles = 0
        self._counts = _empty_counts()
        self._counted_ids: set[int] = set()
        self._counted_track_category: dict[int, str] = {}
        self._track_prev_y: dict[int, float] = {}
        self._track_last_seen: dict[int, int] = {}
        self._track_history: dict[int, dict] = {}
        self._ocr_ambulance_tracks: dict[int, float] = {}
        self._ocr_last_step: dict[int, int] = {}
        self._ocr_attempt_counts: dict[int, int] = {}
        self._tracking_step_count = 0
        self._active_history: deque[int] = deque(
            maxlen=config.CONGESTION_SMOOTHING_WINDOW
        )
        self._congestion_level = "Waiting for Video"
        self._congestion_color = "neutral"
        self._video_finished = False
        self._playback_state = "idle"
        self._session_key = ""
        self._frames_processed = 0
        self._total_frames = 0
        self._processing_fps = 0.0
        self._output_filename = ""
        self._error_message = ""
        self._last_annotated_frame = None
        self._pause_event.set()
        self._status_message = self._build_idle_message_locked()

    def _build_idle_message_locked(self) -> str:
        if not self.is_model_ready():
            return (
                "No video loaded. Also, models/yolov8n.pt is not present yet "
                "(auto-download is disabled)."
            )
        return "Ready. Upload an MP4 traffic video to start detection."

    def _set_idle_frame_locked(self) -> None:
        title = "Waiting for Traffic MP4 Video"
        sub = (
            "Upload an MP4 file below to begin."
            if self.is_model_ready()
            else "Upload an MP4 file (add models/yolov8n.pt for AI)."
        )
        self._latest_jpeg = self._encode_jpeg(self._render_status_frame(title, sub))

    def is_model_ready(self) -> bool:
        """Check strictly on disk so Ultralytics never auto-downloads weights."""
        return self.resolve_model_path().is_file()

    def _ensure_model_loaded(self) -> bool:
        """Load YOLO weights only if already present locally on disk and inspect classes."""
        target_path = self.resolve_model_path()
        if not target_path.is_file():
            return False
        if self._model is None or self._loaded_model_path != target_path:
            from ultralytics import YOLO

            self._model = YOLO(str(target_path))
            self._loaded_model_path = target_path
            self._class_id_to_category = map_model_classes(self._model.names)
            self._active_class_ids = sorted(self._class_id_to_category.keys())
            names_items = (
                enumerate(self._model.names)
                if isinstance(self._model.names, list)
                else self._model.names.items()
            )
            self._person_class_id = next(
                (
                    int(cid)
                    for cid, cname in names_items
                    if str(cname).strip().lower() == "person"
                ),
                None,
            )
            self._primary_emergency_classes = map_emergency_classes(self._model.names)

        if (
            not self._primary_emergency_classes
            and config.EMERGENCY_MODEL_PATH.is_file()
        ):
            if (
                self._emergency_model is None
                or self._loaded_emergency_model_path != config.EMERGENCY_MODEL_PATH
            ):
                from ultralytics import YOLO

                self._emergency_model = YOLO(str(config.EMERGENCY_MODEL_PATH))
                self._loaded_emergency_model_path = config.EMERGENCY_MODEL_PATH
                self._separate_emergency_classes = map_emergency_classes(
                    self._emergency_model.names
                )
        else:
            self._separate_emergency_classes = {}

        self._supports_ambulance_ocr = self._ambulance_ocr.is_available()
        self._supports_emergency_vehicles = bool(
            self._primary_emergency_classes
            or self._separate_emergency_classes
            or self._supports_ambulance_ocr
        )
        return True

    def _reset_tracker_state(self) -> None:
        """Clear ByteTrack state when switching videos without reloading weights."""
        if self._model is not None and hasattr(self._model, "predictor"):
            self._model.predictor = None
        if self._emergency_model is not None and hasattr(self._emergency_model, "predictor"):
            self._emergency_model.predictor = None

    def _flush_tracks_locked(self) -> None:
        """Persist current vehicle tracking ledger via on_tracks_flush callback."""
        if self._on_tracks_flush and self._session_key and self._track_history:
            self._on_tracks_flush(self._session_key, list(self._track_history.values()))

    def load_video(self, video_path: Path) -> None:
        """Switch active traffic video, reset counters, and start single worker."""
        with self._lock:
            self._flush_tracks_locked()
            self._congestion_analyzer.finalize_active_event()
            self._congestion_analyzer.reset()
            self._emergency_monitor.start_video(
                bool(self._primary_emergency_classes or self._separate_emergency_classes),
                supports_ambulance_ocr=self._supports_ambulance_ocr,
            )
            self._signal_optimizer.start_video(video_path.name)
            self._accident_detector.start_video()
            self._anpr_processor.start_video()
            self._video_path = video_path
            self._stream_version += 1
            version = self._stream_version
            self._reset_metrics_locked()
            self._session_key = f"run_{uuid.uuid4().hex[:10]}"
            self._violation_detector.start_video(session_key=self._session_key)
            self._playback_state = "playing"
            self._pause_event.set()
            self._reset_tracker_state()
            if self.is_model_ready():
                self._congestion_level = "Low"
                self._congestion_color = "green"
                self._status_message = f"Analyzing {video_path.name} on CPU."
            else:
                self._congestion_level = "Preview Only"
                self._congestion_color = "neutral"
                self._status_message = (
                    f"Playing {video_path.name} in preview mode "
                    "(place yolov8n.pt in models/ to enable AI detection)."
                )
            self._latest_jpeg = self._encode_jpeg(
                self._render_status_frame("Starting Analysis...", video_path.name)
            )
            self._worker = threading.Thread(
                target=self._process_video_worker,
                args=(video_path, version),
                daemon=True,
            )
            self._worker.start()

    def start(self) -> dict:
        """Start or restart processing the currently loaded MP4 video."""
        with self._lock:
            target = self._video_path
        if target is None or not target.is_file():
            raise ValueError("No MP4 video is currently loaded.")
        self.load_video(target)
        return self.get_stats()

    def pause(self) -> dict:
        """Pause active video processing cleanly without resetting accumulated stats."""
        with self._lock:
            if self._playback_state != "playing" or self._video_path is None:
                return self._get_stats_locked()
            self._pause_event.clear()
            self._playback_state = "paused"
            self._status_message = f"Paused: {self._video_path.name}"
            if self._last_annotated_frame is not None:
                paused_frame = self._last_annotated_frame.copy()
                h, w = paused_frame.shape[:2]
                cv2.rectangle(paused_frame, (max(0, w - 120), 38), (w - 8, 66), (30, 41, 59), -1)
                cv2.putText(
                    paused_frame, "PAUSED", (max(8, w - 110), 57),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2,
                )
                self._latest_jpeg = self._encode_jpeg(paused_frame)
            return self._get_stats_locked()

    def resume(self) -> dict:
        """Resume paused video processing from exact current frame."""
        with self._lock:
            if self._playback_state != "paused" or self._video_path is None:
                return self._get_stats_locked()
            self._playback_state = "playing"
            self._status_message = f"Resumed analyzing {self._video_path.name} on CPU."
            self._pause_event.set()
            return self._get_stats_locked()

    def stop(self) -> dict:
        """Stop active playback immediately while preserving analyzed summary and outputs."""
        with self._lock:
            if self._video_path is None or self._playback_state in ("idle", "stopped", "completed"):
                return self._get_stats_locked()
            vname = self._video_path.name
            self._flush_tracks_locked()
            self._congestion_analyzer.finalize_active_event()
            self._congestion_analyzer.mark_finished()
            self._emergency_monitor.mark_finished()
            self._signal_optimizer.mark_finished()
            self._accident_detector.mark_finished()
            self._anpr_processor.mark_finished()
            self._violation_detector.mark_finished()
            self._stream_version += 1
            self._pause_event.set()
            self._playback_state = "stopped"
            self._video_finished = True
            self._active_vehicles = 0
            self._congestion_level = "Stopped"
            self._congestion_color = "neutral"
            self._status_message = f"Stopped analyzing {vname}."
            stopped_frame = self._render_status_frame(
                f"Stopped: {vname}",
                f"Counted vehicles: {self._total_vehicles} | Unique tracks: {len(self._track_history)}",
            )
            self._latest_jpeg = self._encode_jpeg(stopped_frame)
            snap = self._get_stats_locked()
            worker = self._worker
        self._join_worker(worker)
        return snap

    def reset(self) -> None:
        """Stop active video playback and reset all traffic counters."""
        with self._lock:
            self._flush_tracks_locked()
            self._congestion_analyzer.finalize_active_event()
            self._congestion_analyzer.reset()
            self._emergency_monitor.reset()
            self._signal_optimizer.reset()
            self._accident_detector.reset()
            self._anpr_processor.reset()
            self._violation_detector.reset()
            self._video_path = None
            self._stream_version += 1
            self._pause_event.set()
            self._reset_metrics_locked()
            self._reset_tracker_state()
            self._set_idle_frame_locked()
            worker = self._worker
        self._join_worker(worker)

    @staticmethod
    def _join_worker(worker: threading.Thread | None, timeout: float = 10.0) -> None:
        """Wait for a cancelled worker thread to release OpenCV capture/writer handles."""
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=timeout)

    def get_congestion_intelligence(self) -> dict:
        """Return real-time congestion score, occupancy, stopped ratio, and zone status."""
        with self._lock:
            return self._congestion_analyzer.get_snapshot()

    def get_emergency_status(self) -> dict:
        """Return emergency vehicle counts, priority status, and latest alert."""
        with self._lock:
            has_model_em = bool(
                self._primary_emergency_classes or self._separate_emergency_classes
            )
            return {
                **self._emergency_monitor.get_snapshot(),
                "supports_emergency_vehicles": self._supports_emergency_vehicles,
                "supports_ambulance_ocr": self._supports_ambulance_ocr,
                "emergency_model_name": (
                    config.EMERGENCY_MODEL_PATH.name
                    if config.EMERGENCY_MODEL_PATH.is_file()
                    else (
                        self.resolve_model_path().name
                        if has_model_em
                        else ("RapidOCR (AMBULANCE Signage)" if self._supports_ambulance_ocr else None)
                    )
                ),
            }

    def get_signal_status(self) -> dict:
        """Return simulated adaptive traffic signal state and lane densities."""
        with self._lock:
            return self._signal_optimizer.get_snapshot()

    def get_accident_status(self) -> dict:
        """Return advisory possible-accident detection status."""
        with self._lock:
            return self._accident_detector.get_snapshot()

    def _inspect_track_for_anpr(
        self,
        track_id: int,
        vehicle_type: str,
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray | None,
        video_name: str,
    ) -> str:
        """Immediate ANPR OCR fallback invoked right as a violation fires for a track."""
        return self._anpr_processor.inspect_track_now(
            track_id=track_id,
            vehicle_type=vehicle_type,
            box=box,
            frame_shape=frame_shape,
            source_frame=source_frame,
            video_name=video_name,
        )

    def _handle_plate_detected(self, payload: dict) -> int:
        row_id = 0
        if self._user_on_plate_detected is not None:
            row_id = self._user_on_plate_detected(payload)
        tid = int(payload.get("track_id", -1))
        plate = str(payload.get("plate_number", ""))
        plate_status = str(payload.get("plate_status", "Recognized"))
        vname = str(payload.get("video_name", ""))
        if tid >= 0 and tid in self._track_history:
            if plate_status == "Recognized" and plate and plate != config.ANPR_UNREADABLE_LABEL:
                self._track_history[tid]["plate_number"] = plate
            elif plate_status == "Unreadable" and not self._track_history[tid].get("plate_number"):
                self._track_history[tid]["plate_number"] = config.ANPR_UNREADABLE_LABEL
        if tid >= 0 and plate_status == "Recognized" and plate and plate != config.ANPR_UNREADABLE_LABEL:
            self._violation_detector.notify_plate_confirmed(tid, plate)
            if self._on_violation_plate_link is not None:
                self._on_violation_plate_link(vname, tid, plate)
        return row_id

    def get_anpr_status(self) -> dict:
        """Return live Indian ANPR plate recognition status and counts."""
        with self._lock:
            return self._anpr_processor.get_snapshot()

    def get_violation_status(self) -> dict:
        """Return live advisory traffic violation counts and stop-line state."""
        with self._lock:
            return self._violation_detector.get_snapshot()

    def set_stop_line(self, enabled: bool, line_ratio: float | None = None) -> dict:
        """Configure virtual stop line for Red Light / Stop Line violation detection."""
        with self._lock:
            return self._violation_detector.set_stop_line(enabled, line_ratio)

    def set_wrong_way_config(
        self,
        enabled: bool,
        layout_mode: str | None = None,
        primary_direction: str | None = None,
        secondary_direction: str | None = None,
        split_ratio: float | None = None,
    ) -> dict:
        """Configure camera lane-direction wrong-way detection settings."""
        with self._lock:
            return self._violation_detector.set_wrong_way_config(
                enabled=enabled,
                layout_mode=layout_mode,
                primary_direction=primary_direction,
                secondary_direction=secondary_direction,
                split_ratio=split_ratio,
            )

    def get_wrong_way_config(self) -> dict:
        """Return live camera lane-direction wrong-way settings."""
        with self._lock:
            return self._violation_detector.get_wrong_way_config()

    def clear_violations_state(self) -> None:
        """Sync live violation counters after clearing SQLite history."""
        with self._lock:
            self._violation_detector.clear_recorded_state()

    def ingest_wrong_way_violation(
        self,
        video_name: str,
        vehicle_type: str,
        track_id: int,
        confidence: float,
        details: str = "Vehicle moving opposite to lane direction.",
        plate_number: str = "",
    ) -> dict:
        """Accept external Wrong-Way detections into the unified violation workflow."""
        with self._lock:
            recorded = self._violation_detector.ingest_wrong_way_event(
                video_name=video_name,
                vehicle_type=vehicle_type,
                track_id=track_id,
                confidence=confidence,
                details=details,
                plate_number=plate_number,
            )
            return {
                "recorded": recorded,
                "snapshot": self._violation_detector.get_snapshot(),
            }

    def _get_stats_locked(self) -> dict:
        """Build thread-safe live snapshot (caller must hold self._lock)."""
        active_model = self.resolve_model_path()
        progress_pct = (
            round(min(100.0, (self._frames_processed / float(self._total_frames)) * 100.0), 1)
            if self._total_frames > 0
            else (100.0 if self._video_finished and self._playback_state == "completed" else 0.0)
        )
        recent_tracks = list(self._track_history.values())[-20:][::-1]
        return {
            "total_vehicles": self._total_vehicles,
            "active_vehicles": self._active_vehicles,
            "congestion_level": self._congestion_level,
            "congestion_color": self._congestion_color,
            "counts": dict(self._counts),
            "vehicle_categories": list(config.VEHICLE_CATEGORIES),
            "category_labels": dict(config.VEHICLE_CATEGORY_LABELS),
            "model_ready": self.is_model_ready(),
            "active_model_name": active_model.name if active_model.is_file() else None,
            "supports_ambulance_ocr": self._supports_ambulance_ocr,
            "supports_emergency_vehicles": self._supports_emergency_vehicles,
            "video_loaded": self._video_path is not None,
            "video_name": self._video_path.name if self._video_path else None,
            "video_finished": self._video_finished,
            "status_message": self._status_message,
            "playback": {
                "state": self._playback_state,
                "session_key": self._session_key,
                "frames_processed": self._frames_processed,
                "total_frames": self._total_frames,
                "progress_pct": progress_pct,
                "processing_fps": round(self._processing_fps, 1),
                "output_filename": self._output_filename,
                "error_message": self._error_message,
                "can_start": self._video_path is not None and self._playback_state in ("stopped", "completed", "error"),
                "can_pause": self._playback_state == "playing",
                "can_resume": self._playback_state == "paused",
                "can_stop": self._playback_state in ("playing", "paused"),
            },
            "tracking": {
                "unique_tracks": len(self._track_history),
                "active_tracks": self._active_vehicles,
                "tracks": recent_tracks,
            },
            "intelligence": self._congestion_analyzer.get_snapshot(),
            "emergency": self._emergency_monitor.get_snapshot(),
            "signals": self._signal_optimizer.get_snapshot(),
            "accidents": self._accident_detector.get_snapshot(),
            "anpr": self._anpr_processor.get_snapshot(),
            "violations": self._violation_detector.get_snapshot(),
        }

    def get_stats(self) -> dict:
        """Return a thread-safe snapshot of live traffic metrics."""
        with self._lock:
            return self._get_stats_locked()

    @staticmethod
    def _encode_jpeg(frame: np.ndarray) -> bytes:
        ok, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY]
        )
        return buffer.tobytes() if ok else b""

    @staticmethod
    def _render_status_frame(title: str, subtitle: str) -> np.ndarray:
        frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
        frame[:] = (32, 24, 15)
        cv2.putText(
            frame, title, (36, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 250, 252), 2
        )
        cv2.putText(
            frame, subtitle, (36, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 205), 1
        )
        return frame

    def _extract_emergency_from_results(
        self, results: list, class_map: dict[int, str]
    ) -> list[EmergencyDetection]:
        """Extract high-confidence tracked emergency detections from YOLO results."""
        if not class_map or not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.int().cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = (
            boxes.id.int().cpu().tolist()
            if boxes.id is not None
            else [-1] * len(xyxy_list)
        )
        extracted: list[EmergencyDetection] = []
        for coords, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
            em_type = class_map.get(cls_id)
            if not em_type or conf < config.EMERGENCY_CONFIDENCE_THRESHOLD:
                continue
            x1, y1, x2, y2 = (int(v) for v in coords)
            extracted.append((track_id, em_type, float(conf), (x1, y1, x2, y2)))
        return extracted

    def _inspect_ambulance_signage(
        self,
        detections: list[tuple[int, str, tuple[int, int, int, int]]],
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray,
    ) -> None:
        """Inspect one due candidate vehicle per step for legible AMBULANCE text."""
        if not self._ambulance_ocr.is_available():
            return

        self._tracking_step_count += 1
        if self._tracking_step_count % config.AMBULANCE_OCR_STEP_INTERVAL != 0:
            return

        candidates: list[tuple[int, int, tuple[int, int, int, int]]] = []
        for track_id, category, box in detections:
            if track_id < 0 or track_id in self._ocr_ambulance_tracks:
                continue
            if category not in ("normal_vehicle", "heavy_vehicle"):
                continue
            if self._ocr_attempt_counts.get(track_id, 0) >= config.AMBULANCE_OCR_MAX_ATTEMPTS_PER_TRACK:
                continue
            last_step = self._ocr_last_step.get(track_id, -999)
            if (self._tracking_step_count - last_step) < config.AMBULANCE_OCR_COOLDOWN_STEPS:
                continue
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            if bw < config.AMBULANCE_OCR_MIN_BOX_WIDTH or bh < config.AMBULANCE_OCR_MIN_BOX_HEIGHT:
                continue
            candidates.append((bw * bh, track_id, box))

        if not candidates:
            return

        # Prioritize the closest / largest unconfirmed vehicle in frame
        candidates.sort(reverse=True)
        _, target_id, box = candidates[0]
        self._ocr_last_step[target_id] = self._tracking_step_count
        self._ocr_attempt_counts[target_id] = self._ocr_attempt_counts.get(target_id, 0) + 1

        src_box = _scale_box_to_source(box, source_frame.shape, frame_shape)
        matched, amb_conf, _ = self._ambulance_ocr.recognize_ambulance(source_frame, src_box)
        if matched:
            self._ocr_ambulance_tracks[target_id] = amb_conf

    def _run_tracking_step(
        self,
        frame: np.ndarray,
        frame_idx: int,
        line_y: int,
        raw_frame: np.ndarray | None = None,
    ) -> tuple[
        list[tuple[int, str, tuple[int, int, int, int]]],
        list[EmergencyDetection],
    ]:
        """Run CPU YOLO + ByteTrack on one resized frame and ambulance signage OCR."""
        extra_classes = (
            {self._person_class_id} if self._person_class_id is not None else set()
        )
        combined_classes = sorted(
            set(self._active_class_ids)
            | set(self._primary_emergency_classes.keys())
            | extra_classes
        )
        if not combined_classes:
            self._update_metrics_after_frame([], frame_idx, line_y)
            return [], []

        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=combined_classes,
            conf=config.YOLO_TRACK_CONFIDENCE,
            device=config.DEVICE,
            verbose=False,
        )

        detections: list[tuple[int, str, tuple[int, int, int, int]]] = []
        person_detections: list[tuple[int, float, tuple[int, int, int, int]]] = []
        boxes = results[0].boxes if results else None
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.int().cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            id_list = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [-1] * len(xyxy_list)
            )
            for coords, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
                if self._person_class_id is not None and cls_id == self._person_class_id:
                    if float(conf) >= 0.30:
                        x1, y1, x2, y2 = (int(v) for v in coords)
                        person_detections.append((track_id, float(conf), (x1, y1, x2, y2)))
                    continue
                vehicle_type = self._class_id_to_category.get(cls_id)
                if not vehicle_type:
                    continue
                min_conf = config.CATEGORY_CONFIDENCE_THRESHOLDS.get(
                    vehicle_type, config.CONFIDENCE_THRESHOLD
                )
                if float(conf) < min_conf:
                    continue
                x1, y1, x2, y2 = (int(v) for v in coords)
                detections.append((track_id, vehicle_type, (x1, y1, x2, y2)))

        source_for_ocr = raw_frame if raw_frame is not None else frame
        self._inspect_ambulance_signage(detections, frame.shape, source_for_ocr)

        # Upgrade any OCR-confirmed tracks from regular vehicle to Special Category: ambulance
        upgraded_detections: list[tuple[int, str, tuple[int, int, int, int]]] = []
        ocr_emergencies: list[EmergencyDetection] = []
        for track_id, vehicle_type, box in detections:
            amb_conf = self._ocr_ambulance_tracks.get(track_id)
            if amb_conf is not None:
                upgraded_detections.append((track_id, "ambulance", box))
                ocr_emergencies.append((track_id, "ambulance", amb_conf, box))
            else:
                upgraded_detections.append((track_id, vehicle_type, box))

        emergency_detections = self._extract_emergency_from_results(
            results, self._primary_emergency_classes
        )
        if (
            not self._primary_emergency_classes
            and self._emergency_model is not None
            and self._separate_emergency_classes
        ):
            em_res = self._emergency_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=sorted(self._separate_emergency_classes.keys()),
                conf=config.EMERGENCY_CONFIDENCE_THRESHOLD,
                device=config.DEVICE,
                verbose=False,
            )
            emergency_detections = self._extract_emergency_from_results(
                em_res, self._separate_emergency_classes
            )

        # Merge custom-model emergency detections with OCR-confirmed ambulances cleanly
        seen_em_ids = {tid for tid, _, _, _ in emergency_detections if tid >= 0}
        for em_item in ocr_emergencies:
            if em_item[0] not in seen_em_ids:
                emergency_detections.append(em_item)
                seen_em_ids.add(em_item[0])

        self._update_metrics_after_frame(upgraded_detections, frame_idx, line_y)
        with self._lock:
            vname = self._video_path.name if self._video_path else "live"
            has_model_em = bool(
                self._primary_emergency_classes or self._separate_emergency_classes
            )
            self._congestion_analyzer.update(upgraded_detections, frame.shape, vname)
            self._emergency_monitor.process_frame(
                emergency_detections,
                vname,
                has_model_em,
                supports_ambulance_ocr=self._supports_ambulance_ocr,
            )
            self._signal_optimizer.update(
                upgraded_detections, emergency_detections, frame.shape, vname
            )
            signal_snap = self._signal_optimizer.get_snapshot()
            self._accident_detector.update(upgraded_detections, frame.shape, vname)
            self._anpr_processor.process_frame(
                upgraded_detections,
                frame.shape,
                source_for_ocr,
                vname,
                prioritize_track_ids=self._violation_detector.get_unplated_violation_tracks(),
            )
            self._violation_detector.update(
                upgraded_detections,
                person_detections,
                signal_snap,
                frame.shape,
                source_for_ocr,
                vname,
            )
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            viol_alerts = self._violation_detector._alerted_keys
            for track_id, vehicle_type, _ in upgraded_detections:
                if track_id < 0:
                    continue
                plate = self._anpr_processor.get_plate_for_track(track_id)
                if not plate and self._anpr_processor.is_track_unreadable(track_id):
                    plate = config.ANPR_UNREADABLE_LABEL
                v_cnt = sum(1 for _, tid_v in viol_alerts if tid_v == track_id)
                rec = self._track_history.get(track_id)
                vlabel = config.VEHICLE_CATEGORY_LABELS.get(vehicle_type, vehicle_type)
                if rec is None:
                    self._track_history[track_id] = {
                        "session_key": self._session_key,
                        "video_name": vname,
                        "track_id": track_id,
                        "vehicle_type": vehicle_type,
                        "vehicle_label": vlabel,
                        "plate_number": plate,
                        "first_seen_at": now_str,
                        "last_seen_at": now_str,
                        "frames_seen": 1,
                        "crossed_line": 1 if track_id in self._counted_ids else 0,
                        "violation_count": v_cnt,
                    }
                else:
                    rec["vehicle_type"] = vehicle_type
                    rec["vehicle_label"] = vlabel
                    if plate and (plate != config.ANPR_UNREADABLE_LABEL or not rec.get("plate_number")):
                        rec["plate_number"] = plate
                    rec["last_seen_at"] = now_str
                    rec["frames_seen"] += 1
                    if track_id in self._counted_ids:
                        rec["crossed_line"] = 1
                    rec["violation_count"] = max(rec["violation_count"], v_cnt)
        return upgraded_detections, emergency_detections

    def _update_metrics_after_frame(
        self,
        detections: list[tuple[int, str, tuple[int, int, int, int]]],
        frame_idx: int,
        line_y: int,
    ) -> dict:
        """Update counts & active vehicles atomically and return the exact frame snapshot."""
        with self._lock:
            for track_id, vehicle_type, (_, y1, _, y2) in detections:
                if track_id < 0:
                    continue
                center_y = (y1 + y2) / 2.0
                prev_y = self._track_prev_y.get(track_id)
                if prev_y is not None and track_id not in self._counted_ids:
                    crossed = (prev_y < line_y <= center_y) or (
                        prev_y > line_y >= center_y
                    )
                    if crossed:
                        self._counted_ids.add(track_id)
                        self._total_vehicles += 1
                        self._counts[vehicle_type] = self._counts.get(vehicle_type, 0) + 1
                        self._counted_track_category[track_id] = vehicle_type
                elif track_id in self._counted_ids:
                    prev_cat = self._counted_track_category.get(track_id)
                    if prev_cat and prev_cat != vehicle_type:
                        if self._counts.get(prev_cat, 0) > 0:
                            self._counts[prev_cat] -= 1
                        self._counts[vehicle_type] = self._counts.get(vehicle_type, 0) + 1
                        self._counted_track_category[track_id] = vehicle_type

                self._track_prev_y[track_id] = center_y
                self._track_last_seen[track_id] = frame_idx

            stale_ids = [
                tid
                for tid, seen_at in self._track_last_seen.items()
                if frame_idx - seen_at > config.STALE_TRACK_MAX_FRAMES
            ]
            for tid in stale_ids:
                self._track_last_seen.pop(tid, None)
                self._track_prev_y.pop(tid, None)

            self._active_vehicles = len(detections)
            self._active_history.append(self._active_vehicles)
            avg_active = sum(self._active_history) / len(self._active_history)
            self._congestion_level, self._congestion_color = classify_congestion(
                avg_active
            )
            return {
                "total_vehicles": self._total_vehicles,
                "active_vehicles": self._active_vehicles,
                "congestion_level": self._congestion_level,
                "congestion_color": self._congestion_color,
            }

    @staticmethod
    def _draw_overlay(
        frame: np.ndarray,
        detections: list[tuple[int, str, tuple[int, int, int, int]]],
        line_y: int,
        ai_enabled: bool,
        frame_stats: dict,
        emergency_detections: list[EmergencyDetection] | None = None,
        accident_boxes: list[tuple[str, tuple[int, int, int, int]]] | None = None,
        plate_boxes: list[tuple[str, tuple[int, int, int, int]]] | None = None,
        violation_boxes: list[tuple[str, tuple[int, int, int, int]]] | None = None,
        stop_line_cfg: dict | None = None,
        wrong_way_cfg: dict | None = None,
    ) -> np.ndarray:
        frame_h, frame_w = frame.shape[:2]
        if not ai_enabled:
            cv2.rectangle(frame, (0, 0), (frame_w, 34), (20, 20, 20), -1)
            cv2.putText(
                frame,
                "Preview Mode: Add models/yolov8n.pt for AI",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 215, 255),
                1,
            )
            return frame

        # Draw virtual counting line
        cv2.line(frame, (0, line_y), (frame_w, line_y), (255, 220, 0), 2)
        cv2.putText(
            frame,
            "COUNTING LINE",
            (10, max(20, line_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 0),
            1,
        )
        if stop_line_cfg and stop_line_cfg.get("enabled"):
            stop_ratio = float(stop_line_cfg.get("line_ratio", config.DEFAULT_STOP_LINE_RATIO))
            stop_y = max(38, min(frame_h - 6, int(round(frame_h * stop_ratio))))
            cv2.line(frame, (0, stop_y), (frame_w, stop_y), (0, 95, 255), 2)
            cv2.putText(
                frame,
                f"STOP LINE ({int(round(stop_ratio * 100))}%)",
                (max(10, frame_w - 175), max(20, stop_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 120, 255),
                1,
            )

        if wrong_way_cfg and wrong_way_cfg.get("enabled"):
            def _draw_dir_arrow(cx: int, cy: int, dir_name: str, lbl: str) -> None:
                vecs = {
                    "up": (0, -24),
                    "down": (0, 24),
                    "left": (-28, 0),
                    "right": (28, 0),
                }
                dx, dy = vecs.get(dir_name, (0, 24))
                p1 = (cx - dx // 2, cy - dy // 2)
                p2 = (cx + dx // 2, cy + dy // 2)
                cv2.arrowedLine(frame, p1, p2, (235, 210, 60), 2, tipLength=0.35)
                cv2.putText(
                    frame,
                    lbl,
                    (max(6, cx - 34), max(46, cy - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (235, 210, 60),
                    1,
                )

            if wrong_way_cfg.get("layout_mode") == "split_vertical":
                s_ratio = float(wrong_way_cfg.get("split_ratio", 0.5))
                sx = int(round(frame_w * s_ratio))
                cv2.line(frame, (sx, 36), (sx, frame_h), (200, 180, 60), 1)
                _draw_dir_arrow(sx // 2, 72, wrong_way_cfg.get("primary_direction", "down"), f"L:{wrong_way_cfg.get('primary_direction', 'down').upper()}")
                _draw_dir_arrow((sx + frame_w) // 2, 72, wrong_way_cfg.get("secondary_direction", "up"), f"R:{wrong_way_cfg.get('secondary_direction', 'up').upper()}")
            else:
                _draw_dir_arrow(frame_w // 2, 72, wrong_way_cfg.get("primary_direction", "down"), f"FLOW:{wrong_way_cfg.get('primary_direction', 'down').upper()}")

        # Draw tracked vehicle boxes with unified category colors & tracking IDs
        box_colors = {
            "heavy_vehicle": (0, 215, 255),
            "normal_vehicle": (248, 189, 56),
            "bike": (240, 130, 210),
            "other": (180, 230, 0),
            "ambulance": (0, 0, 255),
        }
        emergency_ids = {tid for tid, _, _, _ in (emergency_detections or []) if tid >= 0}
        for track_id, vehicle_type, (x1, y1, x2, y2) in detections:
            if track_id in emergency_ids:
                continue
            pretty_name = config.VEHICLE_BOX_LABELS.get(vehicle_type, vehicle_type)
            label = f"{pretty_name} #{track_id}" if track_id >= 0 else pretty_name
            box_bgr = box_colors.get(vehicle_type, (56, 189, 248))
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_bgr, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                box_bgr,
                2,
            )

        # Draw high-priority bounding boxes for detected emergency vehicles / ambulances
        for track_id, em_type, conf, (x1, y1, x2, y2) in emergency_detections or []:
            em_name = config.EMERGENCY_CATEGORY_LABELS.get(em_type, em_type)
            em_label = f"PRIORITY {em_name} #{track_id} ({conf:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                frame,
                em_label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )

        # Draw advisory warning boxes for possible accidents/collisions
        for acc_label, (x1, y1, x2, y2) in accident_boxes or []:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 3)
            cv2.putText(
                frame,
                acc_label,
                (x1, min(frame_h - 8, y2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 165, 255),
                2,
            )

        # Draw recognized Indian number plate bounding boxes
        for plate_label, (px1, py1, px2, py2) in plate_boxes or []:
            cv2.rectangle(frame, (px1, py1), (px2, py2), (80, 240, 130), 2)
            cv2.putText(
                frame,
                plate_label,
                (px1, min(frame_h - 8, py2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (80, 240, 130),
                2,
            )

        # Draw advisory possible traffic violation overlays
        for viol_label, (vx1, vy1, vx2, vy2) in violation_boxes or []:
            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (45, 55, 255), 2)
            cv2.putText(
                frame,
                viol_label,
                (vx1, max(50, vy1 - 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (60, 95, 255),
                2,
            )

        # Top HUD summary synchronized with exact frame_stats
        color_map = {
            "green": (80, 200, 120),
            "yellow": (0, 215, 255),
            "red": (80, 80, 240),
        }
        badge_bgr = color_map.get(frame_stats["congestion_color"], (200, 200, 200))
        cv2.rectangle(frame, (0, 0), (frame_w, 34), (15, 23, 42), -1)
        hud_text = (
            f"Counted: {frame_stats['total_vehicles']} | "
            f"Active: {frame_stats['active_vehicles']} | "
            f"{frame_stats['congestion_level']}"
        )
        font_scale = 0.45 if frame_w < 480 else 0.52
        cv2.putText(
            frame, hud_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, font_scale, badge_bgr, 2
        )
        return frame

    def _process_video_worker(self, video_path: Path, stream_version: int) -> None:
        """Background single-producer loop so multiple tabs share one CPU workload."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            with self._lock:
                if self._stream_version == stream_version:
                    self._active_vehicles = 0
                    self._video_finished = True
                    self._playback_state = "error"
                    self._error_message = f"Could not open video file: {video_path.name}"
                    self._status_message = self._error_message
                    self._latest_jpeg = self._encode_jpeg(
                        self._render_status_frame("Invalid Video File", video_path.name)
                    )
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        local_session_key = f"run_{stream_version}"
        with self._lock:
            if self._stream_version == stream_version:
                self._total_frames = total_frames
                if self._session_key:
                    local_session_key = self._session_key
        frame_delay = max(0.01, min(1.0 / fps, 0.08))
        cached_detections: list[tuple[int, str, tuple[int, int, int, int]]] = []
        cached_emergency: list[EmergencyDetection] = []
        frame_idx = 0
        last_log_time = time.monotonic()
        last_congestion = "Low"
        writer = None
        output_name = ""

        try:
            while True:
                while not self._pause_event.is_set():
                    with self._lock:
                        if self._stream_version != stream_version:
                            return
                    time.sleep(0.12)

                loop_start = time.monotonic()
                with self._lock:
                    if self._stream_version != stream_version:
                        break

                ok, raw_frame = cap.read()
                if not ok:
                    final_snap = self.get_stats()
                    with self._lock:
                        if self._stream_version == stream_version:
                            self._flush_tracks_locked()
                            self._congestion_analyzer.mark_finished()
                            self._emergency_monitor.mark_finished()
                            self._signal_optimizer.mark_finished()
                            self._accident_detector.mark_finished()
                            self._anpr_processor.mark_finished()
                            self._violation_detector.mark_finished()
                            self._video_finished = True
                            self._playback_state = "completed"
                            self._active_vehicles = 0
                            self._congestion_level = "Completed"
                            self._congestion_color = "neutral"
                            self._status_message = f"Finished analyzing {video_path.name}."
                            if output_name:
                                self._output_filename = output_name
                            done_frame = self._render_status_frame(
                                f"Completed: {video_path.name}",
                                f"Total counted vehicles: {self._total_vehicles} | Tracked: {len(self._track_history)}",
                            )
                            self._latest_jpeg = self._encode_jpeg(done_frame)
                    if self._on_snapshot is not None and self.is_model_ready():
                        self._on_snapshot(
                            video_path.name,
                            final_snap["total_vehicles"],
                            0,
                            final_snap["counts"],
                            last_congestion,
                        )
                    break

                frame = _resize_keep_aspect(raw_frame)
                line_y = int(frame.shape[0] * config.COUNT_LINE_RATIO)
                ai_enabled = self._ensure_model_loaded()

                if ai_enabled and (frame_idx % config.FRAME_SKIP == 0):
                    cached_detections, cached_emergency = self._run_tracking_step(
                        frame, frame_idx, line_y, raw_frame=raw_frame
                    )

                snap = self.get_stats()
                active_now = len(cached_detections) if ai_enabled else 0
                if ai_enabled and snap["congestion_level"] in ("Low", "Moderate", "Heavy"):
                    last_congestion = snap["congestion_level"]
                frame_stats = {
                    "total_vehicles": snap["total_vehicles"],
                    "active_vehicles": active_now,
                    "congestion_level": snap["congestion_level"],
                    "congestion_color": snap["congestion_color"],
                }
                with self._lock:
                    acc_boxes = self._accident_detector.get_active_boxes() if ai_enabled else []
                    plate_boxes = self._anpr_processor.get_active_boxes() if ai_enabled else []
                    viol_boxes = self._violation_detector.get_active_boxes() if ai_enabled else []
                    stop_cfg = self._violation_detector.get_stop_line_config() if ai_enabled else None
                    ww_cfg = self._violation_detector.get_wrong_way_config() if ai_enabled else None
                annotated = self._draw_overlay(
                    frame,
                    cached_detections,
                    line_y,
                    ai_enabled,
                    frame_stats,
                    emergency_detections=cached_emergency,
                    accident_boxes=acc_boxes,
                    plate_boxes=plate_boxes,
                    violation_boxes=viol_boxes,
                    stop_line_cfg=stop_cfg,
                    wrong_way_cfg=ww_cfg,
                )

                if writer is None:
                    self._outputs_dir.mkdir(parents=True, exist_ok=True)
                    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in video_path.stem)[:28]
                    out_fname = f"processed_{local_session_key}_{safe_stem}.mp4"
                    out_path = self._outputs_dir / out_fname
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    ah, aw = annotated.shape[:2]
                    cand_writer = cv2.VideoWriter(str(out_path), fourcc, min(30.0, max(5.0, fps)), (aw, ah))
                    if cand_writer.isOpened():
                        writer = cand_writer
                        output_name = out_fname
                        with self._lock:
                            if self._stream_version == stream_version:
                                self._output_filename = out_fname
                    else:
                        cand_writer.release()

                if writer is not None:
                    writer.write(annotated)

                jpeg_bytes = self._encode_jpeg(annotated)
                step_dt = max(0.001, time.monotonic() - loop_start)
                inst_fps = 1.0 / step_dt
                with self._lock:
                    if self._stream_version == stream_version:
                        if ai_enabled:
                            self._active_vehicles = active_now
                        self._frames_processed = frame_idx + 1
                        self._processing_fps = (
                            inst_fps if self._processing_fps == 0.0 else (0.8 * self._processing_fps + 0.2 * inst_fps)
                        )
                        self._last_annotated_frame = annotated
                        self._latest_jpeg = jpeg_bytes

                now = time.monotonic()
                if (
                    ai_enabled
                    and self._on_snapshot is not None
                    and (now - last_log_time >= config.ANALYTICS_LOG_INTERVAL_SECONDS)
                ):
                    with self._lock:
                        self._flush_tracks_locked()
                    self._on_snapshot(
                        video_path.name,
                        snap["total_vehicles"],
                        active_now,
                        snap["counts"],
                        last_congestion,
                    )
                    last_log_time = now

                frame_idx += 1
                remaining = frame_delay - (time.monotonic() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            if writer is not None:
                writer.release()
            cap.release()

    def generate_mjpeg_frames(self) -> Iterator[bytes]:
        """Yield the latest annotated JPEG frame to connected dashboard viewers."""
        while True:
            with self._lock:
                jpeg_bytes = self._latest_jpeg
                is_playing = self._video_path is not None and not self._video_finished

            if jpeg_bytes:
                yield self._wrap_mjpeg(jpeg_bytes)

            time.sleep(0.05 if is_playing else 0.5)

    @staticmethod
    def _wrap_mjpeg(jpeg_bytes: bytes) -> bytes:
        return (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
        )
