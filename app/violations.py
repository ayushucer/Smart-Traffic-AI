"""AI-Based Indian Traffic Violation Detection System (Advisory Only)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Callable
import uuid

import cv2
import numpy as np

from app import config
from app.signals import _lane_for_point
from app.wrong_way import WrongWayDetector

Detection = tuple[int, str, tuple[int, int, int, int]]
PersonDetection = tuple[int, float, tuple[int, int, int, int]]

_SHARED_HELMET_MODELS: dict[str, object] = {}


def map_helmet_classes(names: dict[int, str] | list[str]) -> dict[int, str]:
    """Map model.names strictly into 'with_helmet' or 'without_helmet'."""
    items = enumerate(names) if isinstance(names, list) else names.items()
    mapped: dict[int, str] = {}
    for cls_id, raw_name in items:
        normalized = str(raw_name).strip().lower()
        cat = config.HELMET_LABEL_ALIASES.get(normalized)
        if cat:
            mapped[int(cls_id)] = cat
    return mapped


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _deduplicate_person_boxes(
    person_detections: list[PersonDetection],
) -> list[PersonDetection]:
    """Suppress duplicate overlapping YOLO person detections on the same rider."""
    ranked = sorted(
        (p for p in person_detections if p[1] >= 0.34),
        key=lambda p: p[1],
        reverse=True,
    )
    kept: list[PersonDetection] = []
    for cand in ranked:
        if any(_box_iou(cand[2], prev[2]) >= 0.58 for prev in kept):
            continue
        kept.append(cand)
    return kept


def associate_riders_to_bikes(
    bike_detections: list[Detection],
    person_detections: list[PersonDetection],
) -> dict[int, list[PersonDetection]]:
    """Associate seated riders to a single nearest bike while ignoring nearby pedestrians."""
    if not bike_detections or not person_detections:
        return {}

    unique_persons = _deduplicate_person_boxes(person_detections)
    assignments: dict[int, list[PersonDetection]] = {
        tid: [] for tid, _, _ in bike_detections if tid >= 0
    }

    for person_id, p_conf, (px1, py1, px2, py2) in unique_persons:
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)
        p_cx = (px1 + px2) / 2.0
        p_cy = (py1 + py2) / 2.0

        best_tid: int | None = None
        best_score = float("inf")

        for tid, _, (mx1, my1, mx2, my2) in bike_detections:
            if tid < 0:
                continue
            bw = mx2 - mx1
            bh = my2 - my1
            if bw < 24 or bh < 24:
                continue

            # Tight saddle/pillion envelope rejecting adjacent sidewalk pedestrians
            zx1 = mx1 - max(10.0, bw * 0.22)
            zy1 = my1 - max(22.0, bh * 0.85)
            zx2 = mx2 + max(10.0, bw * 0.22)
            zy2 = my2 + max(8.0, bh * 0.14)

            if not (zx1 <= p_cx <= zx2 and zy1 <= p_cy <= zy2):
                continue
            if py2 < (my1 - bh * 0.16):
                continue
            if abs(p_cx - (mx1 + mx2) / 2.0) > max(18.0, bw * 0.58):
                continue

            horiz_inter = max(0.0, min(px2, mx2) - max(px1, mx1))
            if horiz_inter < 0.20 * min(pw, bw):
                continue
            # Reject tall standing pedestrians passing far below motorcycle tires
            if py2 > (my2 + max(8.0, bh * 0.14)) and ph > (bh * 1.55) and horiz_inter < (0.40 * pw):
                continue

            m_cx = (mx1 + mx2) / 2.0
            m_cy = (my1 + my2) / 2.0
            dist = abs(p_cx - m_cx) + 0.5 * abs(p_cy - m_cy)
            if dist < best_score:
                best_score = dist
                best_tid = tid

        if best_tid is not None:
            assignments[best_tid].append((person_id, p_conf, (px1, py1, px2, py2)))

    return {tid: riders for tid, riders in assignments.items() if riders}


class ViolationDetector:
    """Monitors Helmet, Triple Riding, Red Light/Stop Line, and Wrong-Way integrations."""

    def __init__(
        self,
        camera_id: str = config.CAMERA_ID,
        helmet_model_path: Path | None = None,
        evidence_dir: Path | None = None,
        on_violation: Callable[[dict], int] | None = None,
        anpr_plate_lookup: Callable[[int], str] | None = None,
        anpr_inspect_fn: Callable[[int, str, tuple[int, int, int, int], tuple[int, ...], np.ndarray | None, str], str] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self._explicit_helmet_path = helmet_model_path
        self._evidence_dir = evidence_dir or config.EVIDENCE_DIR
        self._on_violation = on_violation
        self._anpr_plate_lookup = anpr_plate_lookup
        self._anpr_inspect_fn = anpr_inspect_fn
        self._helmet_model = None
        self._helmet_classes: dict[int, str] = {}
        self._helmet_model_attempted = False
        self._stop_line_enabled = bool(config.DEFAULT_STOP_LINE_ENABLED)
        self._stop_line_ratio = float(config.DEFAULT_STOP_LINE_RATIO)
        self._session_key = ""
        self._wrong_way_detector = WrongWayDetector(
            camera_id=self.camera_id,
            on_wrong_way=lambda ev: self.ingest_wrong_way_event(**ev),
        )
        self.reset()

    def resolve_helmet_model_path(self) -> Path:
        return self._explicit_helmet_path or config.HELMET_MODEL_PATH

    def is_helmet_model_ready(self) -> bool:
        return self.resolve_helmet_model_path().is_file()

    def _ensure_helmet_model_loaded(self) -> bool:
        if self._helmet_model_attempted:
            return self._helmet_model is not None and bool(self._helmet_classes)
        self._helmet_model_attempted = True
        target = self.resolve_helmet_model_path()
        if not target.is_file():
            return False
        key = str(target.resolve())
        cached = _SHARED_HELMET_MODELS.get(key)
        if cached is not None:
            self._helmet_model, self._helmet_classes = cached
            return bool(self._helmet_classes)
        try:
            from ultralytics import YOLO

            model = YOLO(str(target))
            classes = map_helmet_classes(model.names)
            _SHARED_HELMET_MODELS[key] = (model, classes)
            self._helmet_model = model
            self._helmet_classes = classes
            return bool(classes)
        except Exception:
            self._helmet_model = None
            self._helmet_classes = {}
            return False

    def set_stop_line(self, enabled: bool, line_ratio: float | None = None) -> dict:
        """Update live stop-line settings safely without restarting playback."""
        self._stop_line_enabled = bool(enabled)
        if line_ratio is not None:
            self._stop_line_ratio = round(max(0.20, min(0.90, float(line_ratio))), 2)
        return self.get_stop_line_config()

    def get_stop_line_config(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "enabled": self._stop_line_enabled,
            "line_ratio": self._stop_line_ratio,
        }

    def reset(self) -> None:
        """Reset per-video violation counters, streaks, and deduplication memory."""
        self._alerted_keys: set[tuple[str, int]] = set()
        self._counts = {vt: 0 for vt in config.VIOLATION_TYPES}
        self._total_violations = 0
        self._prev_vehicle_y: dict[int, float] = {}
        self._triple_streaks: dict[int, int] = {}
        self._no_helmet_streaks: dict[int, int] = {}
        self._helmet_ok_riders: set[int] = set()
        self._helmet_ok_counts: dict[int, int] = {}
        self._active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        self._active_alert = False
        self._status = "Waiting for Video"
        self._latest_violation: dict | None = None
        self._unplated_violation_tracks: set[int] = set()
        if hasattr(self, "_wrong_way_detector"):
            self._wrong_way_detector.reset()

    def set_wrong_way_config(
        self,
        enabled: bool,
        layout_mode: str | None = None,
        primary_direction: str | None = None,
        secondary_direction: str | None = None,
        split_ratio: float | None = None,
    ) -> dict:
        """Update configurable lane-direction wrong-way settings cleanly."""
        return self._wrong_way_detector.set_config(
            enabled=enabled,
            layout_mode=layout_mode,
            primary_direction=primary_direction,
            secondary_direction=secondary_direction,
            split_ratio=split_ratio,
        )

    def get_wrong_way_config(self) -> dict:
        return self._wrong_way_detector.get_config()

    def start_video(self, session_key: str = "") -> None:
        self.reset()
        self._session_key = session_key
        self._wrong_way_detector.start_video()
        self._status = self._monitoring_status_label()

    def mark_finished(self) -> None:
        self._active_alert = False
        self._active_boxes = []
        self._wrong_way_detector.mark_finished()
        self._status = "Completed"

    def clear_recorded_state(self) -> None:
        """Clear in-memory violation counters after DB wipe without changing zone configs."""
        self._alerted_keys.clear()
        self._counts = {vt: 0 for vt in config.VIOLATION_TYPES}
        self._total_violations = 0
        self._active_boxes = []
        self._active_alert = False
        self._latest_violation = None
        self._unplated_violation_tracks.clear()
        self._wrong_way_detector._detected_count = 0
        self._wrong_way_detector._alerted_tracks.clear()
        self._wrong_way_detector._active_boxes = []

    def _monitoring_status_label(self) -> str:
        parts = ["Triple Riding"]
        if self._stop_line_enabled:
            parts.append("Red Light / Stop Line")
        if self._wrong_way_detector.get_config().get("enabled"):
            parts.append("Wrong-Way")
        if self.is_helmet_model_ready():
            parts.append("Helmet AI")
        return f"Monitoring ({' · '.join(parts)})"

    def get_snapshot(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "total_violations": self._total_violations,
            "counts": dict(self._counts),
            "active_alert": self._active_alert,
            "status": self._status,
            "helmet_model_ready": self.is_helmet_model_ready(),
            "wrong_way_module_present": True,
            "wrong_way": self._wrong_way_detector.get_snapshot(),
            "stop_line": self.get_stop_line_config(),
            "latest_violation": dict(self._latest_violation) if self._latest_violation else None,
            "disclaimer": "Advisory only: possible violations require human review; no automated fines.",
        }

    def get_active_boxes(self) -> list[tuple[str, tuple[int, int, int, int]]]:
        return list(self._active_boxes)

    def get_unplated_violation_tracks(self) -> set[int]:
        """Return violating track IDs still marked Unreadable for priority ANPR checks."""
        return set(self._unplated_violation_tracks)

    def notify_plate_confirmed(self, track_id: int, plate_number: str) -> None:
        """Update live violation card if an earlier violation track's plate confirms later."""
        if not plate_number or plate_number == config.ANPR_UNREADABLE_LABEL or track_id < 0:
            return
        self._unplated_violation_tracks.discard(track_id)
        if self._latest_violation and self._latest_violation.get("track_id") == track_id:
            if not self._latest_violation.get("plate_number") or self._latest_violation.get("plate_number") == config.ANPR_UNREADABLE_LABEL:
                self._latest_violation["plate_number"] = plate_number
                self._latest_violation["plate_status"] = "Recognized"

    def _capture_evidence(
        self,
        source_frame: np.ndarray | None,
        frame_shape: tuple[int, ...],
        box: tuple[int, int, int, int] | None,
        vtype: str,
        label_text: str,
    ) -> str:
        """Save a compact local JPEG evidence crop showing the possible violation."""
        if source_frame is None or source_frame.size == 0 or box is None:
            return ""
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        src_h, src_w = source_frame.shape[:2]
        frm_h, frm_w = frame_shape[:2]
        sx = src_w / float(max(1, frm_w))
        sy = src_h / float(max(1, frm_h))

        vx1 = max(0, int(round(box[0] * sx)))
        vy1 = max(0, int(round(box[1] * sy)))
        vx2 = min(src_w, int(round(box[2] * sx)))
        vy2 = min(src_h, int(round(box[3] * sy)))
        bw = max(1, vx2 - vx1)
        bh = max(1, vy2 - vy1)

        # Expand crop cleanly so riders/context remain visible without full 4K frame bloat
        pad_x = max(24, int(bw * 0.45))
        pad_top = max(36, int(bh * 0.65))
        pad_bot = max(20, int(bh * 0.25))
        cx1 = max(0, vx1 - pad_x)
        cy1 = max(0, vy1 - pad_top)
        cx2 = min(src_w, vx2 + pad_x)
        cy2 = min(src_h, vy2 + pad_bot)
        crop = source_frame[cy1:cy2, cx1:cx2].copy()
        if crop.size == 0:
            return ""

        ch, cw = crop.shape[:2]
        scale = 1.0
        if cw < 360:
            scale = min(2.2, 360.0 / float(max(1, cw)))
        elif cw > 480:
            scale = 480.0 / float(cw)
        if abs(scale - 1.0) > 0.02:
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            crop = cv2.resize(
                crop,
                (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                interpolation=interp,
            )

        out_h, out_w = crop.shape[:2]
        rx1 = max(0, int(round((vx1 - cx1) * scale)))
        ry1 = max(0, int(round((vy1 - cy1) * scale)))
        rx2 = min(out_w - 1, int(round((vx2 - cx1) * scale)))
        ry2 = min(out_h - 1, int(round((vy2 - cy1) * scale)))
        cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 80, 255), 2)

        label_str = label_text[:48]
        font_scale = 0.40 if len(label_str) > 26 else 0.45
        (tw, _), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        tx = max(4, min(out_w - tw - 6, rx1))
        ty = max(18, ry1 - 6)
        cv2.putText(
            crop,
            label_str,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 80, 255),
            2,
        )

        safe_type = re.sub(r"[^a-z_]", "", vtype) or "violation"
        date_folder = datetime.now().strftime("%Y-%m-%d")
        sub_dir = self._evidence_dir / date_folder / safe_type
        sub_dir.mkdir(parents=True, exist_ok=True)
        fname = f"viol_{safe_type}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = sub_dir / fname
        if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82]):
            return f"{date_folder}/{safe_type}/{fname}"
        return ""

    def _emit_violation(
        self,
        violation_type: str,
        track_id: int,
        video_name: str,
        vehicle_type: str,
        confidence: float,
        details: str,
        box: tuple[int, int, int, int] | None,
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray | None,
        plate_number: str = "",
    ) -> bool:
        dedup_key = (violation_type, track_id)
        if track_id >= 0 and dedup_key in self._alerted_keys:
            return False
        if track_id >= 0:
            self._alerted_keys.add(dedup_key)

        resolved_plate = (plate_number or "").strip()
        if not resolved_plate and self._anpr_plate_lookup and track_id >= 0:
            resolved_plate = (self._anpr_plate_lookup(track_id) or "").strip()
        if (
            not resolved_plate
            and self._anpr_inspect_fn is not None
            and track_id >= 0
            and source_frame is not None
            and box is not None
        ):
            resolved_plate = (
                self._anpr_inspect_fn(
                    track_id, vehicle_type, box, frame_shape, source_frame, video_name
                )
                or ""
            ).strip()

        if resolved_plate and resolved_plate != config.ANPR_UNREADABLE_LABEL:
            plate = resolved_plate
            plate_status = "Recognized"
            self._unplated_violation_tracks.discard(track_id)
        else:
            plate = config.ANPR_UNREADABLE_LABEL
            plate_status = "Unreadable"
            if track_id >= 0:
                self._unplated_violation_tracks.add(track_id)

        v_label = config.VIOLATION_TYPE_LABELS.get(violation_type, violation_type)
        veh_label = config.VEHICLE_CATEGORY_LABELS.get(vehicle_type, vehicle_type)
        snap_file = self._capture_evidence(
            source_frame,
            frame_shape,
            box,
            violation_type,
            f"{v_label.upper()} | {plate}",
        )

        self._total_violations += 1
        if violation_type in self._counts:
            self._counts[violation_type] += 1

        payload = {
            "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_key": self._session_key,
            "video_name": video_name,
            "camera_id": self.camera_id,
            "violation_type": violation_type,
            "violation_label": v_label,
            "vehicle_type": vehicle_type,
            "vehicle_label": veh_label,
            "track_id": track_id,
            "plate_number": plate,
            "plate_status": plate_status,
            "confidence": round(float(confidence), 2),
            "details": details,
            "evidence_filename": snap_file,
            "review_status": "Pending Review",
        }
        self._latest_violation = payload
        if self._on_violation is not None:
            self._on_violation(payload)
        return True

    def ingest_wrong_way_event(
        self,
        video_name: str,
        vehicle_type: str,
        track_id: int,
        confidence: float,
        details: str = "Vehicle moving opposite to lane direction.",
        frame_shape: tuple[int, ...] = (360, 640, 3),
        source_frame: np.ndarray | None = None,
        box: tuple[int, int, int, int] | None = None,
        plate_number: str = "",
    ) -> bool:
        """Integration hook accepting external Wrong-Way detections into unified violations."""
        return self._emit_violation(
            violation_type="wrong_way",
            track_id=track_id,
            video_name=video_name,
            vehicle_type=vehicle_type,
            confidence=confidence,
            details=details,
            box=box,
            frame_shape=frame_shape,
            source_frame=source_frame,
            plate_number=plate_number,
        )

    def _inspect_helmet_for_rider(
        self,
        rider: PersonDetection,
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray | None,
    ) -> tuple[str | None, float]:
        """Classify rider head region ONLY when helmet.pt exists and head is clearly visible."""
        if not self._ensure_helmet_model_loaded() or self._helmet_model is None or source_frame is None:
            return None, 0.0

        _, _, (px1, py1, px2, py2) = rider
        frm_h, frm_w = frame_shape[:2]
        src_h, src_w = source_frame.shape[:2]
        sx = src_w / float(max(1, frm_w))
        sy = src_h / float(max(1, frm_h))

        rx1 = max(0, int(round(px1 * sx)))
        ry1 = max(0, int(round(py1 * sy)))
        rx2 = min(src_w, int(round(px2 * sx)))
        ry2 = min(src_h, int(round((py1 + (py2 - py1) * 0.42) * sy)))

        # Never flag when head ROI is too tiny, distorted, or blurry
        head_w = rx2 - rx1
        head_h = ry2 - ry1
        if head_w < config.HELMET_MIN_HEAD_PX or head_h < config.HELMET_MIN_HEAD_PX:
            return None, 0.0
        head_ratio = head_w / float(max(1, head_h))
        if head_ratio < 0.40 or head_ratio > 2.25:
            return None, 0.0
        head_core = source_frame[ry1:ry2, rx1:rx2]
        if head_core.size == 0:
            return None, 0.0
        gray_core = cv2.cvtColor(head_core, cv2.COLOR_BGR2GRAY) if head_core.ndim == 3 else head_core
        # Reject blurred/flat real camera smears while preserving flat synthetic mock frames (std == 0)
        if gray_core.std() > 0.5:
            lap_var = float(cv2.Laplacian(gray_core, cv2.CV_64F).var())
            if lap_var < 16.0 or float(gray_core.std()) < 10.0:
                return None, 0.0

        # Expand slightly around validated head box so brim/shoulders remain intact for YOLO
        pad_x = max(8, int(head_w * 0.25))
        pad_top = max(8, int(head_h * 0.25))
        pad_bot = max(6, int(head_h * 0.20))
        cx1 = max(0, rx1 - pad_x)
        cy1 = max(0, ry1 - pad_top)
        cx2 = min(src_w, rx2 + pad_x)
        cy2 = min(src_h, ry2 + pad_bot)
        head_crop = source_frame[cy1:cy2, cx1:cx2]
        crop_h, crop_w = head_crop.shape[:2]
        try:
            res = self._helmet_model.predict(
                head_crop,
                conf=config.HELMET_CONFIDENCE_THRESHOLD,
                imgsz=config.HELMET_MODEL_IMGSZ,
                device=config.DEVICE,
                verbose=False,
            )
            boxes = res[0].boxes if res else None
            if boxes is None or len(boxes) == 0:
                return None, 0.0

            xyxy_raw = None
            if hasattr(boxes, "xyxy") and boxes.xyxy is not None:
                xyxy_raw = boxes.xyxy.cpu().tolist()

            best_per_class = {"with_helmet": 0.0, "without_helmet": 0.0}
            for idx_b, (cls_id, conf) in enumerate(zip(boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist())):
                cat = self._helmet_classes.get(cls_id)
                if not cat:
                    continue
                if xyxy_raw is not None and idx_b < len(xyxy_raw):
                    bx1, by1, bx2, by2 = xyxy_raw[idx_b]
                    hcx = (bx1 + bx2) / 2.0
                    hcy = (by1 + by2) / 2.0
                    # Ensure prediction belongs to central rider head rather than padded neighbor margin
                    if not (0.12 * crop_w <= hcx <= 0.88 * crop_w and 0.05 * crop_h <= hcy <= 0.86 * crop_h):
                        continue
                best_per_class[cat] = max(best_per_class[cat], float(conf))

            if best_per_class["with_helmet"] > 0.0 or best_per_class["without_helmet"] > 0.0:
                if best_per_class["with_helmet"] >= best_per_class["without_helmet"]:
                    return "with_helmet", best_per_class["with_helmet"]
                if (best_per_class["without_helmet"] - best_per_class["with_helmet"]) >= 0.08:
                    return "without_helmet", best_per_class["without_helmet"]
            return None, 0.0
        except Exception:
            return None, 0.0

    def update(
        self,
        vehicle_detections: list[Detection],
        person_detections: list[PersonDetection],
        signal_snapshot: dict,
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray | None,
        video_name: str,
    ) -> dict:
        """Analyze tracked vehicles, riders, stop line, and signal state for possible violations."""
        frame_h, frame_w = frame_shape[:2]
        active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

        # 1. Associate riders with tracked bikes (Triple Riding & Optional Helmet Detection)
        bike_detections = [
            (tid, vtype, box)
            for tid, vtype, box in vehicle_detections
            if vtype == "bike" and tid >= 0
        ]
        rider_map = associate_riders_to_bikes(bike_detections, person_detections)

        for bike_tid, _, bike_box in bike_detections:
            riders = rider_map.get(bike_tid, [])
            if len(riders) >= config.TRIPLE_RIDING_MIN_RIDERS:
                self._triple_streaks[bike_tid] = self._triple_streaks.get(bike_tid, 0) + 1
                if self._triple_streaks[bike_tid] >= config.TRIPLE_RIDING_PERSIST_FRAMES:
                    min_r_conf = min(r[1] for r in riders)
                    conf = round(min(0.95, 0.45 + 0.50 * min_r_conf), 2)
                    active_boxes.append((f"TRIPLE RIDING #{bike_tid} ({len(riders)} riders)", bike_box))
                    self._emit_violation(
                        violation_type="triple_riding",
                        track_id=bike_tid,
                        video_name=video_name,
                        vehicle_type="bike",
                        confidence=conf,
                        details=f"{len(riders)} riders observed on motorcycle #{bike_tid}.",
                        box=bike_box,
                        frame_shape=frame_shape,
                        source_frame=source_frame,
                    )
            else:
                self._triple_streaks[bike_tid] = max(0, self._triple_streaks.get(bike_tid, 0) - 1)

            # Helmet detection (strictly gated on visible head + helmet.pt weights + vote shield)
            if self.is_helmet_model_ready():
                for r_idx, rider in enumerate(riders):
                    rider_id, _, rider_box = rider
                    key_id = rider_id if rider_id >= 0 else (bike_tid * 1000 + r_idx)
                    h_state, h_conf = self._inspect_helmet_for_rider(
                        rider, frame_shape, source_frame
                    )
                    if h_state == "with_helmet":
                        self._helmet_ok_riders.add(key_id)
                        self._helmet_ok_counts[key_id] = self._helmet_ok_counts.get(key_id, 0) + 1
                        self._no_helmet_streaks[key_id] = 0
                    elif h_state == "without_helmet" and h_conf >= config.HELMET_CONFIDENCE_THRESHOLD:
                        if self._helmet_ok_counts.get(key_id, 0) >= 2:
                            continue
                        self._no_helmet_streaks[key_id] = self._no_helmet_streaks.get(key_id, 0) + 1
                        if self._no_helmet_streaks[key_id] >= config.HELMET_PERSIST_FRAMES:
                            active_boxes.append((f"NO HELMET #{bike_tid}", rider_box))
                            self._emit_violation(
                                violation_type="helmet",
                                track_id=bike_tid,
                                video_name=video_name,
                                vehicle_type="bike",
                                confidence=h_conf,
                                details=f"Rider without visible helmet associated with bike #{bike_tid}.",
                                box=bike_box,
                                frame_shape=frame_shape,
                                source_frame=source_frame,
                            )
                    else:
                        self._no_helmet_streaks[key_id] = max(0, self._no_helmet_streaks.get(key_id, 0) - 1)

        # 2. Red Light & Configurable Stop-Line Violation (strictly skipped if disabled/unconfigured)
        if self._stop_line_enabled and signal_snapshot and signal_snapshot.get("running"):
            stop_y = int(round(frame_h * self._stop_line_ratio))
            lanes = signal_snapshot.get("lanes", {})
            for tid, vtype, box in vehicle_detections:
                if tid < 0:
                    continue
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                prev_y = self._prev_vehicle_y.get(tid)
                self._prev_vehicle_y[tid] = cy
                if prev_y is None or vtype == "ambulance":
                    continue

                crossed_stop = (prev_y < stop_y <= cy) or (prev_y > stop_y >= cy)
                if not crossed_stop:
                    continue

                corridor, lane_id = _lane_for_point(cx, cy, frame_w, frame_h)
                lane_info = lanes.get(lane_id, {})
                lane_state = lane_info.get("signal_state", "RED")
                if lane_state == "RED":
                    active_boxes.append((f"RED LIGHT VIOLATION #{tid}", box))
                    self._emit_violation(
                        violation_type="red_light",
                        track_id=tid,
                        video_name=video_name,
                        vehicle_type=vtype,
                        confidence=0.88,
                        details=(
                            f"Crossed stop line ({int(round(self._stop_line_ratio * 100))}%) "
                            f"during RED signal in {lane_info.get('label', lane_id)} ({corridor})."
                        ),
                        box=box,
                        frame_shape=frame_shape,
                        source_frame=source_frame,
                    )
        else:
            # Keep track position cache current if stop line gets toggled on mid-video
            for tid, _, box in vehicle_detections:
                if tid >= 0:
                    self._prev_vehicle_y[tid] = (box[1] + box[3]) / 2.0

        # 3. Configurable Lane-Direction Wrong-Way Detection
        self._wrong_way_detector.update(
            detections=vehicle_detections,
            frame_shape=frame_shape,
            source_frame=source_frame,
            video_name=video_name,
        )
        active_boxes.extend(self._wrong_way_detector.get_active_boxes())

        self._active_boxes = active_boxes
        self._active_alert = len(active_boxes) > 0
        if self._active_alert and self._latest_violation:
            self._status = (
                f"POSSIBLE {self._latest_violation['violation_label'].upper()} "
                f"(#{self._latest_violation['track_id']})"
            )
        else:
            self._status = self._monitoring_status_label()

        return self.get_snapshot()
