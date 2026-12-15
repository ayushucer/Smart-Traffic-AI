"""AI-Based Indian Automatic Number Plate Recognition (ANPR) module."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Callable
import uuid

import cv2
import numpy as np

from app import config
from app.emergency import _get_shared_anpr_ocr

_STD_PLATE_RE = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$")
_BH_PLATE_RE = re.compile(r"^(\d{2})BH(\d{4})([A-Z]{1,2})$")
_SHARED_PLATE_MODELS: dict[str, object] = {}


def parse_indian_plate(raw_text: str) -> str | None:
    """Strictly validate Indian registration formats without inventing characters."""
    if not raw_text:
        return None
    upper = str(raw_text).upper().strip()

    # Drop standalone leading 'IND' marker seen on HSRP plates only if followed by more text
    tokens = [re.sub(r"[^A-Z0-9]", "", tok) for tok in re.split(r"[\s\-._/]+", upper)]
    tokens = [tok for tok in tokens if tok]
    if len(tokens) > 1 and tokens[0] == "IND":
        tokens = tokens[1:]

    candidate = "".join(tokens)
    if candidate.startswith("IND") and len(candidate) >= 12:
        maybe_rest = candidate[3:]
        if maybe_rest[:2] in config.VALID_INDIAN_STATE_CODES:
            candidate = maybe_rest

    if len(candidate) < 8 or len(candidate) > 11:
        return None

    m_std = _STD_PLATE_RE.match(candidate)
    if m_std:
        state_code = m_std.group(1)
        if state_code in config.VALID_INDIAN_STATE_CODES:
            return candidate
        return None

    if _BH_PLATE_RE.match(candidate):
        return candidate

    return None


def measure_sharpness(image: np.ndarray) -> float:
    """Compute Laplacian variance so blurry smeared crops are rejected cleanly."""
    if image is None or image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_plate_perspective(crop: np.ndarray) -> np.ndarray:
    """Correct skew and mild camera perspective tilt on localized plate patches."""
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    if h < 14 or w < 32:
        return crop

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 60, 180)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_quad = None
    best_area = 0.0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(cnt)
        if area < 0.25 * (w * h):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
            best_quad = approx.reshape(4, 2).astype("float32")
            best_area = area

    if best_quad is not None:
        ordered = _order_quad_points(best_quad)
        tl, tr, br, bl = ordered
        dst_w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
        dst_h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
        if dst_w >= 32 and dst_h >= 12 and 1.2 <= (dst_w / float(max(1, dst_h))) <= 6.8:
            dst = np.array(
                [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                dtype="float32",
            )
            mat = cv2.getPerspectiveTransform(ordered, dst)
            warped = cv2.warpPerspective(
                crop, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            if warped.size > 0:
                return warped

    # Fallback deskew if text band is noticeably tilted (3.5..22 deg)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5)))
    _, bw = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pts = cv2.findNonZero(bw)
    if pts is not None and len(pts) >= 25:
        (_, (rw, rh), angle) = cv2.minAreaRect(pts)
        if rw < rh:
            angle += 90.0
        if 3.5 <= abs(angle) <= 22.0:
            center = (w / 2.0, h / 2.0)
            rot = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(
                crop, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
    return crop


def preprocess_plate_crop(
    crop: np.ndarray,
    high_contrast: bool = False,
    adaptive_thresh: bool = False,
) -> np.ndarray:
    """Upscale, denoise, enhance contrast/threshold, and pad quiet borders cleanly."""
    h, w = crop.shape[:2]
    min_w = float(config.ANPR_MIN_CROP_UPSCALE_W)
    min_h = float(config.ANPR_MIN_CROP_UPSCALE_H)
    if w < min_w or h < min_h:
        scale = min(3.2, max(min_w / max(1, w), min_h / max(1, h)))
        if scale > 1.05:
            crop = cv2.resize(
                crop,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if high_contrast or adaptive_thresh:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=42, sigmaSpace=42)
        clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(enhanced, 1.55, blurred, -0.55, 0)
    else:
        gray = cv2.bilateralFilter(gray, d=3, sigmaColor=24, sigmaSpace=24)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)

    if adaptive_thresh:
        sharpened = cv2.adaptiveThreshold(
            sharpened,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            7,
        )
        border_mode = cv2.BORDER_CONSTANT
        padded = cv2.copyMakeBorder(sharpened, 12, 12, 16, 16, border_mode, value=255)
    else:
        # Replicated quiet border prevents DB detector from clipping leading/trailing characters
        padded = cv2.copyMakeBorder(
            sharpened, 12, 12, 16, 16, borderType=cv2.BORDER_REPLICATE
        )
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def _merge_boxes(boxes: list[list[list[float]]]) -> list[list[float]]:
    xs = [float(p[0]) for b in boxes for p in b]
    ys = [float(p[1]) for b in boxes for p in b]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _merge_multiline_ocr(results: list) -> list[tuple[str, float, list[list[float]]]]:
    """Generate single-line, horizontally adjacent same-line, and 2-line OCR candidates."""
    parsed_items: list[tuple[str, float, list[list[float]], float, float, float, float]] = []
    for entry in results or []:
        if not entry or len(entry) < 3:
            continue
        dt_box, raw_text, score = entry[0], str(entry[1]), float(entry[2])
        xs = [float(p[0]) for p in dt_box]
        ys = [float(p[1]) for p in dt_box]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        parsed_items.append((raw_text, score, dt_box, x1, y1, x2, y2))

    candidates: list[tuple[str, float, list[list[float]]]] = [
        (txt, sc, box) for txt, sc, box, *_ in parsed_items
    ]

    # Merge horizontally adjacent tokens on the same line (e.g. 'UP63' + 'AB1234')
    horiz_items: list[tuple[str, float, list[list[float]], float, float, float, float]] = list(parsed_items)
    by_x = sorted(parsed_items, key=lambda item: (item[3], item[4]))
    for idx, left in enumerate(by_x):
        l_txt, l_sc, l_box, lx1, ly1, lx2, ly2 = left
        l_h = max(1.0, ly2 - ly1)
        for right in by_x[idx + 1 :]:
            r_txt, r_sc, r_box, rx1, ry1, rx2, ry2 = right
            r_h = max(1.0, ry2 - ry1)
            vert_ov = min(ly2, ry2) - max(ly1, ry1)
            if vert_ov < 0.40 * min(l_h, r_h):
                continue
            h_gap = rx1 - lx2
            if h_gap < -0.25 * max(l_h, r_h) or h_gap > 2.2 * max(l_h, r_h):
                continue
            mbox = _merge_boxes([l_box, r_box])
            candidates.append((f"{l_txt} {r_txt}", min(l_sc, r_sc), mbox))
            horiz_items.append(
                (f"{l_txt} {r_txt}", min(l_sc, r_sc), mbox, min(lx1, rx1), min(ly1, ry1), max(lx2, rx2), max(ly2, ry2))
            )

    # Merge vertically stacked 2-line Indian commercial/two-wheeler plate pairs
    ordered = sorted(horiz_items, key=lambda item: (item[4], item[3]))
    for idx, top in enumerate(ordered):
        t_txt, t_sc, t_box, tx1, ty1, tx2, ty2 = top
        t_h = max(1.0, ty2 - ty1)
        for bot in ordered[idx + 1 :]:
            b_txt, b_sc, b_box, bx1, by1, bx2, by2 = bot
            v_gap = by1 - ty2
            if v_gap < -t_h * 0.4 or v_gap > t_h * 1.6:
                continue
            horiz_overlap = min(tx2, bx2) - max(tx1, bx1)
            min_w = max(1.0, min(tx2 - tx1, bx2 - bx1))
            if horiz_overlap < -min_w * 0.4:
                continue
            candidates.append((f"{t_txt} {b_txt}", min(t_sc, b_sc), _merge_boxes([t_box, b_box])))

    return candidates


def _extract_contour_plate_boxes(crop: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
    """Locate high-contrast rectangular plate candidate patches inside a vehicle ROI."""
    h, w = crop.shape[:2]
    if h < 20 or w < 40:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)))
    grad_x = cv2.Sobel(bh, cv2.CV_32F, 1, 0, ksize=-1)
    grad_x = cv2.convertScaleAbs(grad_x)
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    found: list[tuple[int, np.ndarray, int, int]] = []
    roi_area = h * w
    for cnt in contours:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        if rw < 32 or rh < 10:
            continue
        aspect = rw / float(max(1, rh))
        area = rw * rh
        if 1.4 <= aspect <= 7.0 and (0.015 * roi_area) <= area <= (0.65 * roi_area):
            px1 = max(0, rx - 8)
            py1 = max(0, ry - 6)
            px2 = min(w, rx + rw + 8)
            py2 = min(h, ry + rh + 6)
            found.append((area, crop[py1:py2, px1:px2], px1, py1))
    found.sort(key=lambda item: item[0], reverse=True)
    return [(patch, ox, oy) for _, patch, ox, oy in found[:3]]


class ANPRProcessor:
    """CPU-friendly Indian Number Plate detector, OCR recognizer, and deduplicator."""

    def __init__(
        self,
        plate_model_path: Path | None = None,
        plates_dir: Path | None = None,
        on_plate_detected: Callable[[dict], int] | None = None,
    ) -> None:
        self._explicit_plate_model_path = plate_model_path
        self._plates_dir = plates_dir or config.PLATES_DIR
        self._on_plate_detected = on_plate_detected
        self._ocr = None
        self._ocr_init_attempted = False
        self._ocr_available = False
        self._plate_model = None
        self._plate_model_attempted = False
        self.reset()

    def resolve_plate_model_path(self) -> Path:
        return self._explicit_plate_model_path or config.ANPR_MODEL_PATH

    def is_plate_model_ready(self) -> bool:
        return self.resolve_plate_model_path().is_file()

    def is_ocr_ready(self) -> bool:
        if not self._ocr_init_attempted:
            self._ocr_init_attempted = True
            try:
                self._ocr = _get_shared_anpr_ocr()
                self._ocr_available = True
            except Exception:
                self._ocr = None
                self._ocr_available = False
        return self._ocr_available

    def _ensure_plate_model_loaded(self) -> bool:
        if self._plate_model_attempted:
            return self._plate_model is not None
        self._plate_model_attempted = True
        target = self.resolve_plate_model_path()
        if not target.is_file():
            return False
        key = str(target.resolve())
        cached = _SHARED_PLATE_MODELS.get(key)
        if cached is not None:
            self._plate_model = cached
            return True
        try:
            from ultralytics import YOLO

            model = YOLO(str(target))
            _SHARED_PLATE_MODELS[key] = model
            self._plate_model = model
            return True
        except Exception:
            self._plate_model = None
            return False

    def reset(self) -> None:
        """Reset per-video ANPR state and duplicate guards cleanly."""
        self._confirmed_tracks: dict[int, dict] = {}
        self._unreadable_tracks: set[int] = set()
        self._seen_plates: set[str] = set()
        self._last_step: dict[int, int] = {}
        self._last_area: dict[int, int] = {}
        self._attempts: dict[int, int] = {}
        self._step_counter = 0
        self._recognized_count = 0
        self._unreadable_count = 0
        self._status = "Waiting for Video"
        self._latest_plate: dict | None = None
        self._active_plate_boxes: list[tuple[str, float, int, tuple[int, int, int, int]]] = []
        self._last_localized_box: tuple[int, int, int, int] | None = None

    def start_video(self) -> None:
        self.reset()
        self._status = (
            "Monitoring (YOLO Plate + PaddleOCR ONNX)"
            if self.is_plate_model_ready()
            else "Monitoring (PaddleOCR ONNX Plate Locator)"
        )

    def mark_finished(self) -> None:
        self._active_plate_boxes = []
        self._status = "Completed"

    def get_snapshot(self) -> dict:
        return {
            "recognized_count": self._recognized_count,
            "unreadable_count": self._unreadable_count,
            "status": self._status,
            "plate_model_ready": self.is_plate_model_ready(),
            "plate_model_name": (
                self.resolve_plate_model_path().name if self.is_plate_model_ready() else None
            ),
            "ocr_ready": self._ocr_available or self.is_ocr_ready(),
            "active_plates": [
                {
                    "plate_number": txt,
                    "confidence": conf,
                    "track_id": tid,
                    "box": list(box),
                }
                for txt, conf, tid, box in self._active_plate_boxes
            ],
            "latest_plate": dict(self._latest_plate) if self._latest_plate else None,
        }

    def get_active_boxes(self) -> list[tuple[str, tuple[int, int, int, int]]]:
        return [
            (f"{plate_txt} ({conf:.2f})", box)
            for plate_txt, conf, _, box in self._active_plate_boxes
        ]

    def get_plate_for_track(self, track_id: int) -> str:
        """Return confirmed Indian plate string for a track ID, or empty string."""
        if track_id < 0:
            return ""
        rec = self._confirmed_tracks.get(track_id)
        return str(rec["plate_number"]) if rec else ""

    def is_track_unreadable(self, track_id: int) -> bool:
        """Return True if track_id was inspected and confirmed Unreadable."""
        return track_id >= 0 and track_id in self._unreadable_tracks

    def recognize_plate_from_crop(
        self,
        crop: np.ndarray,
    ) -> tuple[str | None, float, tuple[int, int, int, int] | None, str]:
        """Run sharpness check, localization, two-pass preprocessing, and OCR on a crop.

        Returns `(plate_number, confidence, local_plate_box, reason)`.
        Never guesses or invents uncertain characters.
        """
        self._last_localized_box = None
        if crop is None or crop.size == 0 or not self.is_ocr_ready() or self._ocr is None:
            return None, 0.0, None, "ocr_unavailable"

        sharpness = measure_sharpness(crop)
        if sharpness < config.ANPR_MIN_SHARPNESS_VAR:
            return None, 0.0, None, "too_blurry"

        # If configurable YOLO plate model exists, localize tight plate boxes first (320px CPU-friendly)
        sub_regions: list[tuple[np.ndarray, int, int, bool]] = []
        if self._ensure_plate_model_loaded() and self._plate_model is not None:
            try:
                p_res = self._plate_model.predict(
                    crop,
                    conf=config.ANPR_PLATE_MODEL_CONF,
                    imgsz=config.ANPR_PLATE_MODEL_IMGSZ,
                    device=config.DEVICE,
                    verbose=False,
                )
                if p_res and p_res[0].boxes is not None:
                    crop_h, crop_w = crop.shape[:2]
                    ranked = sorted(
                        zip(
                            p_res[0].boxes.conf.cpu().tolist(),
                            p_res[0].boxes.xyxy.cpu().tolist(),
                        ),
                        reverse=True,
                    )
                    for _, b in ranked[:2]:
                        bx1, by1, bx2, by2 = (int(v) for v in b)
                        pw = bx2 - bx1
                        ph = by2 - by1
                        if pw >= 16 and ph >= 8:
                            pad_x = max(5, int(pw * 0.10))
                            pad_y = max(4, int(ph * 0.14))
                            px1 = max(0, bx1 - pad_x)
                            py1 = max(0, by1 - pad_y)
                            px2 = min(crop_w, bx2 + pad_x)
                            py2 = min(crop_h, by2 + pad_y)
                            if self._last_localized_box is None:
                                self._last_localized_box = (px1, py1, px2, py2)
                            sub_regions.append((crop[py1:py2, px1:px2], px1, py1, True))
            except Exception:
                pass

        # Preserve morphological contour + full bumper fallback when YOLO plate model misses/is absent
        if not sub_regions:
            sub_regions = [
                (patch, ox, oy, False)
                for patch, ox, oy in _extract_contour_plate_boxes(crop)
            ]
            sub_regions.append((crop, 0, 0, False))

        best_plate: str | None = None
        best_conf = 0.0
        best_box: tuple[int, int, int, int] | None = None
        rejection_reason = "no_valid_indian_plate"

        for region, off_x, off_y, from_model in sub_regions:
            work_region = rectify_plate_perspective(region) if from_model else region
            reg_h, reg_w = region.shape[:2]
            if from_model:
                modes = ((False, False), (True, False), (True, True))
            elif reg_w < 240:
                modes = ((False, False), (True, False))
            else:
                modes = ((False, False),)

            for high_contrast, adaptive_thresh in modes:
                proc = preprocess_plate_crop(
                    work_region,
                    high_contrast=high_contrast,
                    adaptive_thresh=adaptive_thresh,
                )
                proc_h, proc_w = proc.shape[:2]
                # Map coordinates accounting for 16px X / 12px Y quiet border
                pad_x_px, pad_y_px = 16.0, 12.0
                inner_w = max(1.0, proc_w - 2 * pad_x_px)
                inner_h = max(1.0, proc_h - 2 * pad_y_px)
                sx = reg_w / inner_w
                sy = reg_h / inner_h

                try:
                    ocr_res, _ = self._ocr(proc, use_cls=False)
                except Exception:
                    continue

                for candidate_text, score, dt_box in _merge_multiline_ocr(ocr_res or []):
                    parsed = parse_indian_plate(candidate_text)
                    if not parsed:
                        continue
                    if score < config.ANPR_OCR_MIN_SCORE:
                        rejection_reason = "low_confidence"
                        continue

                    xs = [max(0.0, float(p[0]) - pad_x_px) for p in dt_box]
                    ys = [max(0.0, float(p[1]) - pad_y_px) for p in dt_box]
                    lx1 = off_x + max(0, int(round(min(xs) * sx)))
                    ly1 = off_y + max(0, int(round(min(ys) * sy)))
                    lx2 = off_x + min(reg_w, max(lx1 - off_x + 4, int(round(max(xs) * sx))))
                    ly2 = off_y + min(reg_h, max(ly1 - off_y + 4, int(round(max(ys) * sy))))

                    # Verify plate sub-patch itself is not smeared noise
                    patch = region[
                        max(0, ly1 - off_y) : max(1, ly2 - off_y),
                        max(0, lx1 - off_x) : max(1, lx2 - off_x),
                    ]
                    if patch.size > 0 and measure_sharpness(patch) < config.ANPR_MIN_SHARPNESS_VAR:
                        rejection_reason = "too_blurry"
                        continue

                    if score > best_conf:
                        best_plate = parsed
                        best_conf = round(float(score), 2)
                        best_box = (lx1, ly1, lx2, ly2)

                if best_plate is not None:
                    break

            if best_plate is not None and best_conf >= 0.85:
                break

        if best_plate is not None:
            return best_plate, best_conf, best_box, "ok"
        return None, 0.0, None, rejection_reason

    def _save_plate_snapshot(
        self,
        source_frame: np.ndarray,
        src_box: tuple[int, int, int, int],
        plate_box_in_crop: tuple[int, int, int, int] | None,
        plate_number: str,
    ) -> str:
        """Save a compact local JPEG snapshot of the detected plate / vehicle."""
        self._plates_dir.mkdir(parents=True, exist_ok=True)
        vx1, vy1, vx2, vy2 = src_box
        fh, fw = source_frame.shape[:2]

        # Prefer tight plate-focused context if plate box is large enough, else lower vehicle crop
        if plate_box_in_crop is not None:
            lx1, ly1, lx2, ly2 = plate_box_in_crop
            pw = max(1, lx2 - lx1)
            ph = max(1, ly2 - ly1)
            pad_x = max(18, int(pw * 0.45))
            pad_y = max(12, int(ph * 0.65))
            ax1 = max(0, vx1 + lx1 - pad_x)
            ay1 = max(0, vy1 + ly1 - pad_y)
            ax2 = min(fw, vx1 + lx2 + pad_x)
            ay2 = min(fh, vy1 + ly2 + pad_y)
            snap = source_frame[ay1:ay2, ax1:ax2]
        else:
            snap = source_frame[max(0, vy1) : min(fh, vy2), max(0, vx1) : min(fw, vx2)]

        if snap is None or snap.size == 0:
            return ""

        sh, sw = snap.shape[:2]
        if sw < 220:
            scale = min(2.5, 220.0 / max(1, sw))
            snap = cv2.resize(
                snap,
                (max(1, int(sw * scale)), max(1, int(sh * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        safe_plate = re.sub(r"[^A-Z0-9]", "", plate_number)[:12] or "PLATE"
        fname = f"{safe_plate}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = self._plates_dir / fname
        if cv2.imwrite(str(out_path), snap, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
            return fname
        return ""

    def _record_unreadable_track(
        self,
        tid: int,
        vtype: str,
        svx1: int,
        svy1: int,
        svx2: int,
        svy2: int,
        off_y: int,
        source_frame: np.ndarray,
        video_name: str,
        reason: str,
    ) -> None:
        """Persist one deduplicated 'Unreadable' ANPR record with evidence crop (no fabrication)."""
        if tid < 0 or tid in self._confirmed_tracks or tid in self._unreadable_tracks:
            return
        self._unreadable_tracks.add(tid)
        self._unreadable_count += 1
        loc_box = None
        if self._last_localized_box is not None:
            bx1, by1, bx2, by2 = self._last_localized_box
            loc_box = (bx1, by1 + off_y, bx2, by2 + off_y)
        snap_name = self._save_plate_snapshot(
            source_frame,
            (svx1, svy1, svx2, svy2),
            loc_box,
            config.ANPR_UNREADABLE_LABEL.upper(),
        )
        vlabel = config.VEHICLE_CATEGORY_LABELS.get(vtype, vtype)
        payload = {
            "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_name": video_name,
            "plate_number": config.ANPR_UNREADABLE_LABEL,
            "plate_status": "Unreadable",
            "vehicle_type": vtype,
            "vehicle_label": vlabel,
            "track_id": tid,
            "confidence": 0.0,
            "snapshot_filename": snap_name,
            "reason": reason,
        }
        if self._on_plate_detected is not None:
            self._on_plate_detected(payload)

    def _inspect_single_candidate(
        self,
        tid: int,
        vtype: str,
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray,
        video_name: str,
        allow_unreadable_emit: bool = False,
    ) -> tuple[str, float, tuple[int, int, int, int]] | None:
        """Inspect one tracked vehicle ROI for an Indian number plate cleanly."""
        frame_h, frame_w = frame_shape[:2]
        src_h, src_w = source_frame.shape[:2]
        sx = src_w / float(max(1, frame_w))
        sy = src_h / float(max(1, frame_h))
        inv_x = frame_w / float(max(1, src_w))
        inv_y = frame_h / float(max(1, src_h))

        x1, y1, x2, y2 = box
        area = max(1, (x2 - x1) * (y2 - y1))
        self._last_step[tid] = self._step_counter
        self._last_area[tid] = area
        self._attempts[tid] = self._attempts.get(tid, 0) + 1

        svx1 = max(0, int(round(x1 * sx)))
        svy1 = max(0, int(round(y1 * sy)))
        svx2 = min(src_w, int(round(x2 * sx)))
        svy2 = min(src_h, int(round(y2 * sy)))

        # Focus on lower 65% bumper/plate region for larger 4-wheelers/heavy, full box for bikes/others
        if vtype in ("normal_vehicle", "heavy_vehicle", "ambulance") and (svy2 - svy1) >= 80:
            crop_y1 = svy1 + int((svy2 - svy1) * 0.35)
        else:
            crop_y1 = svy1
        roi = source_frame[crop_y1:svy2, svx1:svx2]

        plate_num, conf, local_box, reason = self.recognize_plate_from_crop(roi)
        off_y = crop_y1 - svy1
        # Fallback to full vehicle crop when tight lower bumper missed plate localization
        if plate_num is None and off_y > 0 and self._last_localized_box is None:
            full_roi = source_frame[svy1:svy2, svx1:svx2]
            plate_num, conf, local_box, reason = self.recognize_plate_from_crop(full_roi)
            if plate_num is not None or self._last_localized_box is not None:
                off_y = 0

        if plate_num is not None and local_box is not None:
            lx1, ly1, lx2, ly2 = local_box
            plate_in_vehicle = (lx1, ly1 + off_y, lx2, ly2 + off_y)
            vw = max(1, svx2 - svx1)
            vh = max(1, svy2 - svy1)
            rel_box = (
                plate_in_vehicle[0] / vw,
                plate_in_vehicle[1] / vh,
                plate_in_vehicle[2] / vw,
                plate_in_vehicle[3] / vh,
            )
            frame_plate_box = (
                max(0, int(round((svx1 + plate_in_vehicle[0]) * inv_x))),
                max(0, int(round((svy1 + plate_in_vehicle[1]) * inv_y))),
                min(frame_w, int(round((svx1 + plate_in_vehicle[2]) * inv_x))),
                min(frame_h, int(round((svy1 + plate_in_vehicle[3]) * inv_y))),
            )

            was_unreadable = tid in self._unreadable_tracks
            if was_unreadable:
                self._unreadable_tracks.discard(tid)
                self._unreadable_count = max(0, self._unreadable_count - 1)

            vlabel = config.VEHICLE_CATEGORY_LABELS.get(vtype, vtype)
            snap_name = self._save_plate_snapshot(
                source_frame, (svx1, svy1, svx2, svy2), plate_in_vehicle, plate_num
            )
            payload = {
                "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "video_name": video_name,
                "plate_number": plate_num,
                "plate_status": "Recognized",
                "vehicle_type": vtype,
                "vehicle_label": vlabel,
                "track_id": tid,
                "confidence": conf,
                "snapshot_filename": snap_name,
            }
            self._confirmed_tracks[tid] = {**payload, "rel_box": rel_box}

            # Deduplicate SQLite records per video by track_id AND plate_number
            if plate_num not in self._seen_plates:
                self._seen_plates.add(plate_num)
                self._recognized_count += 1
                self._latest_plate = payload
                if self._on_plate_detected is not None:
                    self._on_plate_detected(payload)
            return plate_num, conf, frame_plate_box

        # Mark Unreadable once localized plate / violation / attempt budget confirms illegibility
        attempts_done = self._attempts.get(tid, 0)
        localized_failed = self._last_localized_box is not None and attempts_done >= 2
        if allow_unreadable_emit or localized_failed or attempts_done >= config.ANPR_MAX_ATTEMPTS_PER_TRACK:
            self._record_unreadable_track(
                tid, vtype, svx1, svy1, svx2, svy2, off_y, source_frame, video_name, reason
            )
        return None

    def inspect_track_now(
        self,
        track_id: int,
        vehicle_type: str,
        box: tuple[int, int, int, int],
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray | None,
        video_name: str,
    ) -> str:
        """Immediate ANPR lookup/OCR for a violating vehicle; returns plate string or ''."""
        if track_id < 0 or source_frame is None or source_frame.size == 0:
            return ""
        existing = self.get_plate_for_track(track_id)
        if existing:
            return existing
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        if bw < 28 or bh < 24:
            svx1 = max(0, int(box[0]))
            svy1 = max(0, int(box[1]))
            svx2 = min(source_frame.shape[1], max(svx1 + 2, int(box[2])))
            svy2 = min(source_frame.shape[0], max(svy1 + 2, int(box[3])))
            self._record_unreadable_track(
                track_id, vehicle_type, svx1, svy1, svx2, svy2, 0, source_frame, video_name, "too_small"
            )
            return ""
        res = self._inspect_single_candidate(
            track_id,
            vehicle_type,
            box,
            frame_shape,
            source_frame,
            video_name,
            allow_unreadable_emit=True,
        )
        return res[0] if res else ""

    def process_frame(
        self,
        detections: list[tuple[int, str, tuple[int, int, int, int]]],
        frame_shape: tuple[int, ...],
        source_frame: np.ndarray,
        video_name: str,
        prioritize_track_ids: set[int] | None = None,
    ) -> dict:
        """Inspect prioritized & due tracked vehicles and return live ANPR status."""
        self._step_counter += 1
        priority_ids = prioritize_track_ids or set()
        active_boxes: list[tuple[str, float, int, tuple[int, int, int, int]]] = []
        candidates: list[tuple[int, int, int, str, tuple[int, int, int, int]]] = []

        for track_id, vehicle_type, box in detections:
            if track_id < 0:
                continue
            if track_id in self._confirmed_tracks:
                rec = self._confirmed_tracks[track_id]
                # Keep associated vehicle type synced (e.g. if upgraded to Ambulance)
                rec["vehicle_type"] = vehicle_type
                rec["vehicle_label"] = config.VEHICLE_CATEGORY_LABELS.get(vehicle_type, vehicle_type)
                x1, y1, x2, y2 = box
                bw = x2 - x1
                bh = y2 - y1
                rx1, ry1, rx2, ry2 = rec.get("rel_box", (0.2, 0.65, 0.8, 0.9))
                px1 = max(x1, min(x2, int(round(x1 + bw * rx1))))
                py1 = max(y1, min(y2, int(round(y1 + bh * ry1))))
                px2 = max(px1 + 8, min(x2, int(round(x1 + bw * rx2))))
                py2 = max(py1 + 6, min(y2, int(round(y1 + bh * ry2))))
                active_boxes.append((rec["plate_number"], rec["confidence"], track_id, (px1, py1, px2, py2)))
                continue

            is_priority = track_id in priority_ids
            if not is_priority and config.ANPR_STEP_INTERVAL > 1 and (self._step_counter % config.ANPR_STEP_INTERVAL) != 1:
                continue
            if self._attempts.get(track_id, 0) >= config.ANPR_MAX_ATTEMPTS_PER_TRACK:
                continue
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            if bw < config.ANPR_MIN_BOX_WIDTH or bh < config.ANPR_MIN_BOX_HEIGHT:
                continue
            area = bw * bh
            prev_area = self._last_area.get(track_id, 0)
            steps_since = self._step_counter - self._last_step.get(track_id, -999)
            grew_closer = prev_area > 0 and area >= int(prev_area * 1.35)
            if steps_since < config.ANPR_COOLDOWN_STEPS and not grew_closer and not is_priority:
                continue
            candidates.append((1 if is_priority else 0, area, track_id, vehicle_type, box))

        if candidates:
            candidates.sort(reverse=True)
            max_cands = config.ANPR_MAX_CANDIDATES_PER_STEP if any(c[0] == 1 for c in candidates) else 1
            for _, _, tid, vtype, box in candidates[:max_cands]:
                hit = self._inspect_single_candidate(
                    tid, vtype, box, frame_shape, source_frame, video_name, allow_unreadable_emit=False
                )
                if hit is not None:
                    plate_num, conf, frame_plate_box = hit
                    active_boxes.append((plate_num, conf, tid, frame_plate_box))

        self._active_plate_boxes = active_boxes
        if active_boxes:
            top_plate, top_conf, top_tid, _ = active_boxes[0]
            self._status = f"Plate Recognized: {top_plate} (#{top_tid}, {int(round(top_conf * 100))}%)"
        elif self.is_plate_model_ready():
            self._status = "Monitoring (YOLO Plate + PaddleOCR ONNX)"
        else:
            self._status = "Monitoring (PaddleOCR ONNX Plate Locator)"

        return self.get_snapshot()
