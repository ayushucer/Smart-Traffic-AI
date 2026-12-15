"""Emergency Vehicle Priority, Ambulance Signage Recognition & Alert System."""

from __future__ import annotations

from datetime import datetime
import difflib
import re
from typing import Callable

import cv2
import numpy as np

from app import config

EmergencyDetection = tuple[int, str, float, tuple[int, int, int, int]]

_OCR_DIGIT_TRANS = str.maketrans({"0": "O", "1": "I", "4": "A", "5": "S", "8": "B"})
_SHARED_RAPID_OCR = None
_SHARED_ANPR_OCR = None


def _get_shared_rapidocr():
    """Return a cached CPU RapidOCR instance so models load only once per process."""
    global _SHARED_RAPID_OCR
    if _SHARED_RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _SHARED_RAPID_OCR = RapidOCR(
            det_limit_side_len=256,
            det_limit_type="max",
            use_cls=False,
            intra_op_num_threads=2,
        )
    return _SHARED_RAPID_OCR


def _get_shared_anpr_ocr():
    """Return a higher-resolution cached CPU RapidOCR instance for ANPR bumper ROIs."""
    global _SHARED_ANPR_OCR
    if _SHARED_ANPR_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _SHARED_ANPR_OCR = RapidOCR(
            det_limit_side_len=640,
            det_limit_type="max",
            use_cls=False,
            intra_op_num_threads=2,
        )
    return _SHARED_ANPR_OCR


def map_emergency_classes(names: dict[int, str] | list[str]) -> dict[int, str]:
    """Map model.names strictly to emergency vehicle categories without guessing."""
    items = enumerate(names) if isinstance(names, list) else names.items()
    mapped: dict[int, str] = {}
    for cls_id, raw_name in items:
        normalized = str(raw_name).strip().lower()
        category = config.EMERGENCY_LABEL_ALIASES.get(normalized)
        if category:
            mapped[int(cls_id)] = category
    return mapped


def matches_ambulance_text(text: str) -> tuple[bool, float]:
    """Return (matched, ratio) if text is AMBULANCE (normal or mirrored)."""
    upper = str(text or "").upper().strip()
    if sum(1 for ch in upper if ch.isalpha()) < 4:
        return False, 0.0

    mapped = upper.translate(_OCR_DIGIT_TRANS)
    clean = re.sub(r"[^A-Z]", "", mapped)
    if len(clean) < 6:
        return False, 0.0

    if "AMBULANCE" in clean or "ECNALUBMA" in clean:
        return True, 1.0

    target = "AMBULANCE"
    best = 0.0
    for candidate in (clean, clean[::-1]):
        if len(candidate) <= 11:
            best = max(best, difflib.SequenceMatcher(None, candidate, target).ratio())
        else:
            for win in range(8, 11):
                for idx in range(0, len(candidate) - win + 1):
                    ratio = difflib.SequenceMatcher(
                        None, candidate[idx : idx + win], target
                    ).ratio()
                    if ratio > best:
                        best = ratio
    return best >= config.AMBULANCE_OCR_MATCH_RATIO, round(best, 3)


class AmbulanceTextRecognizer:
    """CPU-friendly OCR inspector that recognizes AMBULANCE / mirrored signage."""

    def __init__(self) -> None:
        self._ocr = None
        self._init_attempted = False
        self._available = False

    def is_available(self) -> bool:
        """Lazily initialize cached RapidOCR once and report availability."""
        if not self._init_attempted:
            self._init_attempted = True
            try:
                self._ocr = _get_shared_rapidocr()
                self._available = True
            except Exception:
                self._ocr = None
                self._available = False
        return self._available

    def _prepare_combined_crop(
        self, frame: np.ndarray, box: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = max(2, int(bw * 0.04))
        pad_y = max(2, int(bh * 0.04))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(frame_w, x2 + pad_x)
        cy2 = min(frame_h, y2 + pad_y)
        if cx2 - cx1 < 24 or cy2 - cy1 < 20:
            return None

        crop = frame[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]

        # Keep crop compact (<= 140px max side) so stacked normal+mirrored OCR stays fast on CPU
        min_dim = min(cw, ch)
        max_dim = max(cw, ch)
        if min_dim < 96:
            scale = min(130.0 / min_dim, 150.0 / max_dim)
            if scale > 1.05:
                crop = cv2.resize(
                    crop,
                    (max(1, int(cw * scale)), max(1, int(ch * scale))),
                    interpolation=cv2.INTER_CUBIC,
                )
        elif max_dim > 150:
            scale = 150.0 / max_dim
            crop = cv2.resize(
                crop,
                (max(1, int(cw * scale)), max(1, int(ch * scale))),
                interpolation=cv2.INTER_AREA,
            )

        gap = np.full((6, crop.shape[1], 3), 32, dtype=np.uint8)
        flipped = cv2.flip(crop, 1)
        return np.vstack([crop, gap, flipped])

    def recognize_ambulance(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> tuple[bool, float, str]:
        """Inspect vehicle crop (normal & mirrored) for legible AMBULANCE text."""
        if frame is None or not self.is_available() or self._ocr is None:
            return False, 0.0, ""

        stacked = self._prepare_combined_crop(frame, box)
        if stacked is None:
            return False, 0.0, ""

        try:
            results, _ = self._ocr(stacked, use_cls=False)
        except Exception:
            return False, 0.0, ""

        best_conf = 0.0
        best_text = ""
        for entry in results or []:
            if not entry or len(entry) < 3:
                continue
            raw_text = str(entry[1])
            ocr_score = float(entry[2])
            if ocr_score < config.AMBULANCE_OCR_MIN_SCORE:
                continue
            matched, ratio = matches_ambulance_text(raw_text)
            if matched:
                combined_conf = round(min(0.98, 0.50 + 0.45 * min(ocr_score, ratio)), 2)
                if combined_conf > best_conf:
                    best_conf = combined_conf
                    best_text = raw_text.strip()

        if best_conf >= config.EMERGENCY_CONFIDENCE_THRESHOLD:
            return True, best_conf, best_text
        return False, 0.0, ""


class EmergencyMonitor:
    """Tracks unique emergency vehicles per video and prevents duplicate alerts."""

    def __init__(
        self,
        on_alert: Callable[[dict], int] | None = None,
    ) -> None:
        self._on_alert = on_alert
        self.reset()

    def reset(self) -> None:
        """Reset per-video emergency tracking and deduplication state."""
        self._alerted_ids: set[int] = set()
        self._total_emergency = 0
        self._counts = {cat: 0 for cat in config.EMERGENCY_CATEGORIES}
        self._active_emergency = False
        self._active_types: list[str] = []
        self._priority_status = "Waiting for Video"
        self._latest_alert: dict | None = None

    @staticmethod
    def _idle_monitor_label(supports_emergency: bool, supports_ambulance_ocr: bool) -> str:
        if supports_emergency and supports_ambulance_ocr:
            return "Monitoring (AI + Ambulance Signage OCR)"
        if supports_ambulance_ocr:
            return "Monitoring (Ambulance Signage OCR)"
        if supports_emergency:
            return "Monitoring (Normal Flow)"
        return "Standby"

    def start_video(
        self,
        supports_emergency: bool,
        supports_ambulance_ocr: bool = False,
    ) -> None:
        """Initialize emergency status when a new video begins."""
        self.reset()
        self._priority_status = self._idle_monitor_label(
            supports_emergency, supports_ambulance_ocr
        )

    def mark_finished(self) -> None:
        """Clear active emergency banner when video playback ends."""
        self._active_emergency = False
        self._active_types = []
        self._priority_status = "Completed"

    def process_frame(
        self,
        detections: list[EmergencyDetection],
        video_name: str,
        supports_emergency: bool,
        supports_ambulance_ocr: bool = False,
    ) -> dict:
        """Evaluate emergency detections for one frame and emit deduplicated alerts."""
        if not detections:
            self._active_emergency = False
            self._active_types = []
            self._priority_status = self._idle_monitor_label(
                supports_emergency, supports_ambulance_ocr
            )
            return self.get_snapshot()

        active_labels: list[str] = []
        for track_id, category, confidence, _ in detections:
            if confidence < config.EMERGENCY_CONFIDENCE_THRESHOLD:
                continue
            label = config.EMERGENCY_CATEGORY_LABELS.get(category, category)
            if label not in active_labels:
                active_labels.append(label)

            # Deduplicate alerts strictly by persistent ByteTrack ID
            if track_id >= 0 and track_id not in self._alerted_ids:
                self._alerted_ids.add(track_id)
                self._total_emergency += 1
                if category in self._counts:
                    self._counts[category] += 1

                alert_payload = {
                    "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "video_name": video_name,
                    "vehicle_type": category,
                    "vehicle_label": label,
                    "track_id": track_id,
                    "confidence": round(float(confidence), 2),
                    "status": "Priority Alert",
                }
                self._latest_alert = alert_payload
                if self._on_alert is not None:
                    self._on_alert(alert_payload)

        if active_labels:
            self._active_emergency = True
            self._active_types = active_labels
            self._priority_status = f"PRIORITY ALERT: {', '.join(active_labels)}"
        else:
            self._active_emergency = False
            self._active_types = []

        return self.get_snapshot()

    def get_snapshot(self) -> dict:
        """Return a safe copy of current emergency status and counts."""
        return {
            "emergency_count": self._total_emergency,
            "counts": dict(self._counts),
            "active_emergency": self._active_emergency,
            "active_types": list(self._active_types),
            "priority_status": self._priority_status,
            "latest_alert": dict(self._latest_alert) if self._latest_alert else None,
        }
