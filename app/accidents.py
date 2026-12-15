"""Advisory Road Accident & Collision Detection (Possible Incidents Only)."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import math
import time
from typing import Callable

from app import config

Detection = tuple[int, str, tuple[int, int, int, int]]


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute 2D Intersection-over-Union between two bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _location_label(cx: float, cy: float, frame_w: int, frame_h: int) -> str:
    split_x = frame_w / 2.0
    split_y = frame_h * config.COUNT_LINE_RATIO
    if cx < split_x and cy < split_y:
        return "Northbound (Upper-Left)"
    if cx >= split_x and cy >= split_y:
        return "Southbound (Lower-Right)"
    if cx >= split_x and cy < split_y:
        return "Eastbound (Upper-Right)"
    return "Westbound (Lower-Left)"


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    diff = abs(math.degrees(a_rad - b_rad)) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


class AccidentDetector:
    """Detects possible collisions, sudden stops, and abnormal trajectories with low false alarms."""

    def __init__(
        self,
        camera_id: str = config.CAMERA_ID,
        on_accident_alert: Callable[[dict], int] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self._on_accident_alert = on_accident_alert
        self.reset()

    def reset(self) -> None:
        """Reset per-video kinematic history and deduplication state."""
        self._tracks: dict[int, dict] = {}
        self._pair_overlap_since: dict[tuple[int, int], float] = {}
        self._alerted_incidents: set[str] = set()
        self._possible_accidents_count = 0
        self._active_alert = False
        self._active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        self._status = "Waiting for Video"
        self._latest_alert: dict | None = None

    def start_video(self) -> None:
        self.reset()
        self._status = "Monitoring (No Accident Detected)"

    def mark_finished(self) -> None:
        self._active_alert = False
        self._active_boxes = []
        self._status = "Completed"

    def get_snapshot(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "possible_accidents_count": self._possible_accidents_count,
            "active_alert": self._active_alert,
            "status": self._status,
            "latest_alert": dict(self._latest_alert) if self._latest_alert else None,
            "disclaimer": "Advisory only: detections indicate possible incidents, not confirmed accidents.",
        }

    def get_active_boxes(self) -> list[tuple[str, tuple[int, int, int, int]]]:
        return list(self._active_boxes)

    def update(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, ...],
        video_name: str,
        now: float | None = None,
    ) -> dict:
        """Analyze tracked vehicle kinematics and overlaps for possible accident signals."""
        ts = time.monotonic() if now is None else now
        frame_h, frame_w = frame_shape[0], frame_shape[1]

        tracked_boxes: dict[int, tuple[str, tuple[int, int, int, int], float, float]] = {}
        for track_id, vehicle_type, box in detections:
            if track_id < 0:
                continue
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            tracked_boxes[track_id] = (vehicle_type, box, cx, cy)

            state = self._tracks.get(track_id)
            if state is None:
                self._tracks[track_id] = {
                    "cx": cx,
                    "cy": cy,
                    "ts": ts,
                    "updates": 1,
                    "speed": 0.0,
                    "recent_speeds": deque([0.0], maxlen=6),
                    "heading": None,
                    "stopped_since": None,
                    "sudden_stop_until": None,
                    "abnormal_until": None,
                }
                continue

            dt = ts - state["ts"]
            if dt <= 0.001:
                continue

            dx = cx - state["cx"]
            dy = cy - state["cy"]
            dist = math.hypot(dx, dy)
            speed = dist / dt
            prev_speed = state["speed"]
            prior_peak = max(state["recent_speeds"]) if state["recent_speeds"] else 0.0
            updates = state["updates"] + 1
            large_enough = bw >= 24 and bh >= 20

            if speed <= config.ACCIDENT_STOPPED_SPEED_PX_SEC:
                if state["stopped_since"] is None:
                    state["stopped_since"] = ts
            else:
                state["stopped_since"] = None

            # Signal A: Sudden stop (sharp drop from clear motion to near-zero)
            if (
                large_enough
                and updates >= 3
                and prior_peak >= config.ACCIDENT_MIN_PRIOR_SPEED_PX_SEC
                and speed <= config.ACCIDENT_STOPPED_SPEED_PX_SEC
                and ((prior_peak - speed) / prior_peak) >= 0.75
            ):
                state["sudden_stop_until"] = ts + 2.5

            # Signal B: Abnormal movement / sharp heading reversal requiring real pixel displacement
            new_heading = (
                math.atan2(dy, dx)
                if (large_enough and dist >= 8.0 and speed >= 25.0)
                else state["heading"]
            )
            if (
                large_enough
                and updates >= 3
                and state["heading"] is not None
                and new_heading is not None
                and dist >= 8.0
                and prev_speed >= 35.0
                and speed >= 30.0
                and _angle_diff_deg(state["heading"], new_heading)
                >= config.ACCIDENT_HEADING_CHANGE_DEG
            ):
                state["abnormal_until"] = ts + 2.5

            state["cx"] = cx
            state["cy"] = cy
            state["ts"] = ts
            state["updates"] = updates
            state["speed"] = speed
            state["recent_speeds"].append(speed)
            if new_heading is not None:
                state["heading"] = new_heading

        # Prune stale tracks (>5s unseen)
        stale_ids = [tid for tid, st in self._tracks.items() if ts - st["ts"] > 5.0]
        for tid in stale_ids:
            self._tracks.pop(tid, None)

        active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        seen_pairs: set[tuple[int, int]] = set()
        tids = sorted(tracked_boxes.keys())

        # Evaluate pairwise potential collisions
        for idx, tid_a in enumerate(tids):
            _, box_a, cx_a, cy_a = tracked_boxes[tid_a]
            st_a = self._tracks[tid_a]
            for tid_b in tids[idx + 1 :]:
                _, box_b, cx_b, cy_b = tracked_boxes[tid_b]
                st_b = self._tracks[tid_b]
                iou = _box_iou(box_a, box_b)
                if iou < config.ACCIDENT_COLLISION_IOU_THRESHOLD:
                    continue

                pair_key = (tid_a, tid_b)
                seen_pairs.add(pair_key)
                if pair_key not in self._pair_overlap_since:
                    self._pair_overlap_since[pair_key] = ts
                overlap_sec = ts - self._pair_overlap_since[pair_key]

                sudden_stop = (
                    st_a["sudden_stop_until"] is not None and st_a["sudden_stop_until"] >= ts
                ) or (
                    st_b["sudden_stop_until"] is not None and st_b["sudden_stop_until"] >= ts
                )
                abnormal = (
                    st_a["abnormal_until"] is not None and st_a["abnormal_until"] >= ts
                ) or (
                    st_b["abnormal_until"] is not None and st_b["abnormal_until"] >= ts
                )
                both_slow = st_a["speed"] <= 14.0 and st_b["speed"] <= 14.0

                # Corroboration required: persistent overlap + both vehicles slowed/stopped
                if not (sudden_stop or abnormal):
                    continue
                if overlap_sec < config.ACCIDENT_PERSIST_SECONDS or not both_slow:
                    continue

                conf = 0.35 + min(iou, 0.45) * 0.35
                if sudden_stop:
                    conf += 0.25
                if abnormal:
                    conf += 0.20
                if both_slow and overlap_sec >= 1.0:
                    conf += 0.10
                conf = round(min(conf, 0.95), 2)

                if conf >= config.ACCIDENT_CONFIDENCE_THRESHOLD:
                    mid_x = (cx_a + cx_b) / 2.0
                    mid_y = (cy_a + cy_b) / 2.0
                    loc = _location_label(mid_x, mid_y, frame_w, frame_h)
                    incident_key = f"pair:{tid_a}-{tid_b}"
                    active_boxes.append((f"POSSIBLE COLLISION ({conf:.2f})", box_a))
                    active_boxes.append((f"POSSIBLE COLLISION ({conf:.2f})", box_b))
                    self._emit_incident(
                        incident_key=incident_key,
                        video_name=video_name,
                        location=loc,
                        incident_type="Possible Collision",
                        track_ids=f"#{tid_a}, #{tid_b}",
                        confidence=conf,
                    )

        # Clean up pairs no longer overlapping
        for old_pair in list(self._pair_overlap_since.keys()):
            if old_pair not in seen_pairs:
                self._pair_overlap_since.pop(old_pair, None)

        # Single-vehicle severe anomaly: requires sustained stop + abnormal heading + mature track
        for tid in tids:
            st = self._tracks[tid]
            sustained_stop = (
                st["stopped_since"] is not None
                and (ts - st["stopped_since"]) >= config.ACCIDENT_PERSIST_SECONDS
            )
            if (
                st["updates"] >= 5
                and sustained_stop
                and st["sudden_stop_until"] is not None
                and st["sudden_stop_until"] >= ts
                and st["abnormal_until"] is not None
                and st["abnormal_until"] >= ts
            ):
                _, box, cx, cy = tracked_boxes[tid]
                loc = _location_label(cx, cy, frame_w, frame_h)
                conf = 0.65
                incident_key = f"single:{tid}"
                active_boxes.append((f"ABNORMAL STOP #{tid} ({conf:.2f})", box))
                self._emit_incident(
                    incident_key=incident_key,
                    video_name=video_name,
                    location=loc,
                    incident_type="Sudden Stop & Abnormal Movement",
                    track_ids=f"#{tid}",
                    confidence=conf,
                )

        self._active_boxes = active_boxes
        self._active_alert = len(active_boxes) > 0
        if self._active_alert and self._latest_alert:
            self._status = (
                f"POSSIBLE ACCIDENT: {self._latest_alert['incident_type']} "
                f"at {self._latest_alert['location']}"
            )
        else:
            self._status = "Monitoring (No Accident Detected)"

        return self.get_snapshot()

    def _emit_incident(
        self,
        incident_key: str,
        video_name: str,
        location: str,
        incident_type: str,
        track_ids: str,
        confidence: float,
    ) -> None:
        if incident_key in self._alerted_incidents:
            return
        self._alerted_incidents.add(incident_key)
        self._possible_accidents_count += 1
        payload = {
            "detected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_name": video_name,
            "camera_id": self.camera_id,
            "location": location,
            "incident_type": incident_type,
            "track_ids": track_ids,
            "confidence": confidence,
            "status": "Pending Review",
            "notes": "",
        }
        self._latest_alert = payload
        if self._on_accident_alert is not None:
            self._on_accident_alert(payload)
