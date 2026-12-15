"""Multi-signal Traffic Congestion Detection & Event Intelligence."""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Callable

from app import config

Detection = tuple[int, str, tuple[int, int, int, int]]


def classify_congestion_score(score: int) -> tuple[str, str]:
    """Map composite congestion score (0-100) to (state_label, badge_color)."""
    if score < 30:
        return "Free Flow", "green"
    if score < 60:
        return "Moderate", "yellow"
    if score < 80:
        return "Heavy", "red"
    return "Severe Jam", "red"


def _classify_zone(count: int, stopped: int) -> str:
    if count == 0:
        return "Clear"
    stopped_ratio = stopped / count
    if count >= 8 or (count >= 4 and stopped_ratio >= 0.6):
        return "Heavy"
    if count >= 4 or (count >= 2 and stopped_ratio >= 0.5):
        return "Moderate"
    return "Free Flow"


class CongestionAnalyzer:
    """Computes road occupancy, slow/stopped ratios, zone status, and alert events."""

    def __init__(
        self,
        on_event_start: Callable[[dict], int] | None = None,
        on_event_end: Callable[[int, dict], None] | None = None,
    ) -> None:
        self._on_event_start = on_event_start
        self._on_event_end = on_event_end
        self.reset()

    def reset(self) -> None:
        """Reset per-video motion tracking and active event state."""
        self._prev_positions: dict[int, tuple[float, float, float]] = {}
        self._score_window: deque[int] = deque(
            maxlen=config.CONGESTION_SCORE_SMOOTHING_WINDOW
        )
        self._high_since: float | None = None
        self._low_since: float | None = None
        self._active_event_id: int | None = None
        self._active_event_peak: dict | None = None
        self._latest = self._idle_state()

    @staticmethod
    def _idle_state() -> dict:
        return {
            "score": 0,
            "state": "Waiting for Video",
            "color": "neutral",
            "alert_active": False,
            "active_vehicles": 0,
            "occupancy_pct": 0.0,
            "stopped_vehicles": 0,
            "stopped_ratio_pct": 0.0,
            "upper_zone": {"count": 0, "stopped": 0, "status": "Clear"},
            "lower_zone": {"count": 0, "stopped": 0, "status": "Clear"},
            "affected_zone": "None",
            "reason": "Waiting for traffic video analysis.",
        }

    def get_snapshot(self) -> dict:
        """Return a shallow copy of the latest computed congestion intelligence."""
        return {
            **self._latest,
            "upper_zone": dict(self._latest["upper_zone"]),
            "lower_zone": dict(self._latest["lower_zone"]),
        }

    def update(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, ...],
        video_name: str,
        now: float | None = None,
    ) -> dict:
        """Analyze detections for one frame and update congestion score & events."""
        ts = time.monotonic() if now is None else now
        frame_h, frame_w = frame_shape[0], frame_shape[1]
        frame_area = max(1, frame_w * frame_h)
        split_y = frame_h * config.COUNT_LINE_RATIO

        box_area_sum = 0
        stopped_count = 0
        tracked_count = 0
        upper_count = 0
        upper_stopped = 0
        lower_count = 0
        lower_stopped = 0

        for track_id, _, (x1, y1, x2, y2) in detections:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            clamped_w = max(0, min(x2, frame_w) - max(0, x1))
            clamped_h = max(0, min(y2, frame_h) - max(0, y1))
            box_area_sum += clamped_w * clamped_h

            is_stopped = False
            if track_id >= 0:
                tracked_count += 1
                prev = self._prev_positions.get(track_id)
                if prev is not None:
                    prev_cx, prev_cy, prev_ts = prev
                    dt = ts - prev_ts
                    if dt > 0.001:
                        speed = math.hypot(cx - prev_cx, cy - prev_cy) / dt
                        is_stopped = speed < config.CONGESTION_STOPPED_SPEED_PX_SEC
                self._prev_positions[track_id] = (cx, cy, ts)

            if is_stopped:
                stopped_count += 1

            if cy < split_y:
                upper_count += 1
                if is_stopped:
                    upper_stopped += 1
            else:
                lower_count += 1
                if is_stopped:
                    lower_stopped += 1

        # Prune stale motion history (>5s unseen) to keep memory minimal
        stale = [tid for tid, (_, _, p_ts) in self._prev_positions.items() if ts - p_ts > 5.0]
        for tid in stale:
            self._prev_positions.pop(tid, None)

        active_count = len(detections)
        occupancy_pct = round(min((box_area_sum / frame_area) * 100.0, 100.0), 1)
        denom = tracked_count if tracked_count > 0 else active_count
        stopped_ratio_pct = round((stopped_count / denom) * 100.0, 1) if denom > 0 else 0.0

        count_norm = min(active_count / 14.0, 1.0)
        occ_norm = min(occupancy_pct / 45.0, 1.0)
        stop_norm = (stopped_count / denom) if denom > 0 else 0.0
        raw_score = round((0.40 * count_norm + 0.35 * occ_norm + 0.25 * stop_norm) * 100)

        self._score_window.append(raw_score)
        smoothed_score = round(sum(self._score_window) / len(self._score_window))
        state, color = classify_congestion_score(smoothed_score)

        upper_status = _classify_zone(upper_count, upper_stopped)
        lower_status = _classify_zone(lower_count, lower_stopped)
        upper_busy = upper_status in ("Moderate", "Heavy")
        lower_busy = lower_status in ("Moderate", "Heavy")
        if upper_busy and lower_busy:
            affected_zone = "Both Zones"
        elif upper_busy:
            affected_zone = "Upper Zone"
        elif lower_busy:
            affected_zone = "Lower Zone"
        elif active_count > 0:
            affected_zone = "Upper Zone" if upper_count >= lower_count else "Lower Zone"
        else:
            affected_zone = "None"

        if active_count == 0:
            reason = "No vehicles currently detected in frame."
        elif state == "Free Flow":
            reason = f"{active_count} vehicles moving smoothly ({occupancy_pct}% road occupancy)."
        else:
            reason = (
                f"{active_count} active vehicles, {occupancy_pct}% road occupancy, "
                f"{stopped_count} slow/stopped ({stopped_ratio_pct}%)."
            )

        self._update_event_lifecycle(
            ts=ts,
            video_name=video_name,
            score=smoothed_score,
            state=state,
            active_count=active_count,
            occupancy_pct=occupancy_pct,
            stopped_count=stopped_count,
            affected_zone=affected_zone,
            reason=reason,
        )

        self._latest = {
            "score": smoothed_score,
            "state": state,
            "color": color,
            "alert_active": self._active_event_id is not None,
            "active_vehicles": active_count,
            "occupancy_pct": occupancy_pct,
            "stopped_vehicles": stopped_count,
            "stopped_ratio_pct": stopped_ratio_pct,
            "upper_zone": {"count": upper_count, "stopped": upper_stopped, "status": upper_status},
            "lower_zone": {"count": lower_count, "stopped": lower_stopped, "status": lower_status},
            "affected_zone": affected_zone,
            "reason": reason,
        }
        return self.get_snapshot()

    def _update_event_lifecycle(
        self,
        ts: float,
        video_name: str,
        score: int,
        state: str,
        active_count: int,
        occupancy_pct: float,
        stopped_count: int,
        affected_zone: str,
        reason: str,
    ) -> None:
        severity = state if state in ("Moderate", "Heavy", "Severe Jam") else "Moderate"

        if score >= config.CONGESTION_ALERT_SCORE_THRESHOLD:
            self._low_since = None
            if self._high_since is None:
                self._high_since = ts

            if (
                self._active_event_id is None
                and (ts - self._high_since >= config.CONGESTION_EVENT_MIN_SECONDS)
            ):
                payload = {
                    "video_name": video_name,
                    "severity": severity,
                    "peak_score": score,
                    "peak_active_vehicles": active_count,
                    "max_occupancy_pct": occupancy_pct,
                    "stopped_vehicles": stopped_count,
                    "affected_zone": affected_zone,
                    "reason": reason,
                }
                self._active_event_peak = dict(payload)
                self._active_event_id = (
                    self._on_event_start(payload) if self._on_event_start else -1
                )
            elif self._active_event_id is not None and self._active_event_peak is not None:
                peak = self._active_event_peak
                if score >= peak["peak_score"]:
                    peak["severity"] = severity
                    peak["peak_score"] = score
                    peak["reason"] = reason
                    peak["affected_zone"] = affected_zone
                peak["peak_active_vehicles"] = max(peak["peak_active_vehicles"], active_count)
                peak["max_occupancy_pct"] = max(peak["max_occupancy_pct"], occupancy_pct)
                peak["stopped_vehicles"] = max(peak["stopped_vehicles"], stopped_count)
        else:
            self._high_since = None
            if self._active_event_id is not None and score <= config.CONGESTION_RECOVERY_SCORE_THRESHOLD:
                if self._low_since is None:
                    self._low_since = ts
                elif ts - self._low_since >= 2.0:
                    self.finalize_active_event()

    def finalize_active_event(self) -> None:
        """Close any open congestion alert event when traffic clears or video ends."""
        if self._active_event_id is not None and self._active_event_peak is not None:
            if self._on_event_end and self._active_event_id >= 0:
                self._on_event_end(self._active_event_id, self._active_event_peak)
        self._active_event_id = None
        self._active_event_peak = None
        self._high_since = None
        self._low_since = None

    def mark_finished(self) -> None:
        """Close open events and reset active metrics when video finishes."""
        self.finalize_active_event()
        self._prev_positions.clear()
        self._score_window.clear()
        self._latest = {
            **self._idle_state(),
            "state": "Completed",
            "reason": "Video analysis completed.",
        }
