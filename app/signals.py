"""Adaptive Traffic Signal Optimization (Simulation Only)."""

from __future__ import annotations

import time
from typing import Callable

from app import config
from app.emergency import EmergencyDetection

Detection = tuple[int, str, tuple[int, int, int, int]]


def calculate_green_duration(priority_score: float) -> int:
    """Compute adaptive Green signal duration (10s - 45s) from PCU priority score."""
    raw = round(config.SIGNAL_MIN_GREEN_SEC + priority_score * 2.5)
    return int(max(config.SIGNAL_MIN_GREEN_SEC, min(config.SIGNAL_MAX_GREEN_SEC, raw)))


def classify_density_level(priority_score: float) -> str:
    """Classify lane or corridor density into Low, Medium, or High."""
    if priority_score < 4.0:
        return "Low"
    if priority_score < 10.0:
        return "Medium"
    return "High"


def _lane_for_point(cx: float, cy: float, frame_w: int, frame_h: int) -> tuple[str, str]:
    """Map vehicle center point to (corridor, lane_id) for 4-way simulation."""
    split_x = frame_w / 2.0
    split_y = frame_h * config.COUNT_LINE_RATIO
    if cx < split_x and cy < split_y:
        return "NS", "north"
    if cx >= split_x and cy >= split_y:
        return "NS", "south"
    if cx >= split_x and cy < split_y:
        return "EW", "east"
    return "EW", "west"


class SignalOptimizer:
    """Conflict-free simulated 2-corridor / 4-lane adaptive signal controller."""

    def __init__(
        self,
        on_signal_cycle: Callable[[dict], int] | None = None,
    ) -> None:
        self._on_signal_cycle = on_signal_cycle
        self.reset()

    def reset(self) -> None:
        """Reset signal simulation to idle state."""
        self._running = False
        self._video_name = ""
        self._active_corridor = "NS"
        self._phase_state = "RED"  # Idle until video starts
        self._phase_started_at = time.monotonic()
        self._phase_duration_sec = 0
        self._assigned_green_sec = config.SIGNAL_MIN_GREEN_SEC
        self._emergency_override = False
        self._emergency_corridor: str | None = None
        self._pending_corridor: str | None = None
        self._reason = "Simulation idle. Upload an MP4 video to start signal optimization."
        self._lanes = self._empty_lanes()
        self._corridor_scores = {"NS": 0.0, "EW": 0.0}
        self._corridor_counts = {"NS": 0, "EW": 0}

    @staticmethod
    def _empty_lanes() -> dict[str, dict]:
        labels = {
            "north": ("Northbound", "NS"),
            "south": ("Southbound", "NS"),
            "east": ("Eastbound", "EW"),
            "west": ("Westbound", "EW"),
        }
        return {
            lid: {
                "lane_id": lid,
                "label": label,
                "corridor": corridor,
                "vehicle_count": 0,
                "priority_score": 0.0,
                "density_level": "Low",
                "signal_state": "RED",
            }
            for lid, (label, corridor) in labels.items()
        }

    def start_video(self, video_name: str, now: float | None = None) -> dict:
        """Initialize adaptive signal cycle when a video starts."""
        ts = time.monotonic() if now is None else now
        self.reset()
        self._running = True
        self._video_name = video_name
        self._enter_green("NS", config.SIGNAL_MIN_GREEN_SEC, "Initial adaptive cycle started.", ts, False)
        return self.get_snapshot(now=ts)

    def mark_finished(self) -> None:
        """Stop live countdown cleanly when video analysis ends."""
        self._running = False
        self._phase_state = "RED"
        self._phase_duration_sec = 0
        self._emergency_override = False
        self._emergency_corridor = None
        self._reason = "Simulation completed for current video."
        for lane in self._lanes.values():
            lane["signal_state"] = "RED"

    def _enter_green(
        self,
        corridor: str,
        green_sec: int,
        reason: str,
        ts: float,
        emergency_override: bool,
    ) -> None:
        # Safety invariant: opposite corridor is always forced RED before entering GREEN
        self._active_corridor = corridor
        self._phase_state = "GREEN"
        self._phase_started_at = ts
        self._phase_duration_sec = green_sec
        self._assigned_green_sec = green_sec
        self._emergency_override = emergency_override
        self._pending_corridor = None
        self._reason = reason
        self._sync_lane_states()
        self._emit_history()

    def _enter_yellow(self, reason: str, ts: float, pending_corridor: str | None = None) -> None:
        self._phase_state = "YELLOW"
        self._phase_started_at = ts
        self._phase_duration_sec = config.SIGNAL_YELLOW_SEC
        self._pending_corridor = pending_corridor
        self._reason = reason
        self._sync_lane_states()

    def _sync_lane_states(self) -> None:
        for lane in self._lanes.values():
            if not self._running:
                lane["signal_state"] = "RED"
            elif lane["corridor"] == self._active_corridor:
                lane["signal_state"] = self._phase_state
            else:
                lane["signal_state"] = "RED"

    def _emit_history(self) -> None:
        if self._on_signal_cycle is None or not self._video_name:
            return
        self._on_signal_cycle(
            {
                "video_name": self._video_name,
                "active_corridor": self._active_corridor,
                "signal_state": self._phase_state,
                "green_duration_sec": self._assigned_green_sec,
                "ns_density_score": round(self._corridor_scores["NS"], 1),
                "ew_density_score": round(self._corridor_scores["EW"], 1),
                "ns_vehicles": self._corridor_counts["NS"],
                "ew_vehicles": self._corridor_counts["EW"],
                "emergency_override": 1 if self._emergency_override else 0,
                "reason": self._reason,
            }
        )

    def update(
        self,
        detections: list[Detection],
        emergency_detections: list[EmergencyDetection],
        frame_shape: tuple[int, ...],
        video_name: str,
        now: float | None = None,
    ) -> dict:
        """Analyze multi-lane densities, handle emergency preemption, and advance timer."""
        ts = time.monotonic() if now is None else now
        if not self._running:
            self.start_video(video_name, now=ts)

        frame_h, frame_w = frame_shape[0], frame_shape[1]
        lanes = self._empty_lanes()

        for _, vehicle_type, (x1, y1, x2, y2) in detections:
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            _, lane_id = _lane_for_point(cx, cy, frame_w, frame_h)
            weight = config.SIGNAL_VEHICLE_WEIGHTS.get(vehicle_type, 1.0)
            lanes[lane_id]["vehicle_count"] += 1
            lanes[lane_id]["priority_score"] = round(
                lanes[lane_id]["priority_score"] + weight, 1
            )

        for lane in lanes.values():
            lane["density_level"] = classify_density_level(lane["priority_score"])

        self._lanes = lanes
        self._corridor_scores = {
            "NS": round(lanes["north"]["priority_score"] + lanes["south"]["priority_score"], 1),
            "EW": round(lanes["east"]["priority_score"] + lanes["west"]["priority_score"], 1),
        }
        self._corridor_counts = {
            "NS": lanes["north"]["vehicle_count"] + lanes["south"]["vehicle_count"],
            "EW": lanes["east"]["vehicle_count"] + lanes["west"]["vehicle_count"],
        }

        # Check emergency vehicle detections mapped to intersecting corridors
        em_corridor: str | None = None
        em_label: str | None = None
        for _, em_type, conf, (x1, y1, x2, y2) in emergency_detections:
            if conf >= config.EMERGENCY_CONFIDENCE_THRESHOLD:
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                em_corridor, _ = _lane_for_point(cx, cy, frame_w, frame_h)
                em_label = config.EMERGENCY_CATEGORY_LABELS.get(em_type, em_type)
                break

        self._emergency_corridor = em_corridor
        elapsed = ts - self._phase_started_at
        remaining = self._phase_duration_sec - elapsed

        if em_corridor is not None:
            if em_corridor == self._active_corridor:
                if self._phase_state == "YELLOW":
                    self._enter_green(
                        em_corridor,
                        config.SIGNAL_EMERGENCY_HOLD_SEC,
                        f"Emergency priority hold for {em_label} in {em_corridor}.",
                        ts,
                        True,
                    )
                else:
                    if not self._emergency_override:
                        self._emergency_override = True
                        self._phase_started_at = ts
                        self._phase_duration_sec = max(
                            self._phase_duration_sec, config.SIGNAL_EMERGENCY_HOLD_SEC
                        )
                        self._assigned_green_sec = self._phase_duration_sec
                        self._reason = f"Emergency priority hold for {em_label} in {em_corridor}."
                        self._emit_history()
                    elif remaining < 5.0:
                        self._phase_started_at = ts
                        self._phase_duration_sec = config.SIGNAL_EMERGENCY_HOLD_SEC
            else:
                if self._phase_state == "GREEN":
                    self._enter_yellow(
                        f"Clearing {self._active_corridor} (3s Yellow) for {em_label} in {em_corridor}.",
                        ts,
                        pending_corridor=em_corridor,
                    )
                elif self._phase_state == "YELLOW" and remaining <= 0:
                    self._enter_green(
                        em_corridor,
                        config.SIGNAL_EMERGENCY_HOLD_SEC,
                        f"Emergency priority GREEN for {em_label} in {em_corridor}.",
                        ts,
                        True,
                    )
        else:
            if self._phase_state == "GREEN":
                if self._emergency_override:
                    self._emergency_override = False
                if remaining <= 0:
                    next_corridor = "EW" if self._active_corridor == "NS" else "NS"
                    self._enter_yellow(
                        f"{self._active_corridor} Green finished; clearing intersection (Yellow).",
                        ts,
                        pending_corridor=next_corridor,
                    )
            elif self._phase_state == "YELLOW" and remaining <= 0:
                target = self._pending_corridor or (
                    "EW" if self._active_corridor == "NS" else "NS"
                )
                target_score = self._corridor_scores[target]
                green_sec = calculate_green_duration(target_score)
                density = classify_density_level(target_score)
                self._enter_green(
                    target,
                    green_sec,
                    f"Adaptive GREEN ({green_sec}s) for {target} ({density} density, score {target_score}).",
                    ts,
                    False,
                )

        self._sync_lane_states()
        return self.get_snapshot(now=ts)

    def get_snapshot(self, now: float | None = None) -> dict:
        """Return conflict-checked live simulation state with countdown timer."""
        ts = time.monotonic() if now is None else now
        if self._running and self._phase_duration_sec > 0:
            remaining = max(0, int(round(self._phase_duration_sec - (ts - self._phase_started_at))))
        else:
            remaining = 0

        ns_state = self._phase_state if (self._running and self._active_corridor == "NS") else "RED"
        ew_state = self._phase_state if (self._running and self._active_corridor == "EW") else "RED"

        # Explicit conflict check: intersecting corridors can never both be GREEN/YELLOW
        conflict_safe = not (
            ns_state in ("GREEN", "YELLOW") and ew_state in ("GREEN", "YELLOW")
        )

        return {
            "simulation_only": True,
            "running": self._running,
            "active_corridor": self._active_corridor if self._running else "None",
            "signal_state": self._phase_state if self._running else "RED",
            "countdown_seconds": remaining,
            "assigned_green_sec": self._assigned_green_sec,
            "emergency_override": self._emergency_override,
            "emergency_corridor": self._emergency_corridor,
            "conflict_safe": conflict_safe,
            "reason": self._reason,
            "corridors": {
                "NS": {
                    "label": "North-South Corridor",
                    "state": ns_state,
                    "vehicle_count": self._corridor_counts["NS"],
                    "priority_score": self._corridor_scores["NS"],
                    "density_level": classify_density_level(self._corridor_scores["NS"]),
                    "recommended_green_sec": calculate_green_duration(self._corridor_scores["NS"]),
                },
                "EW": {
                    "label": "East-West Corridor",
                    "state": ew_state,
                    "vehicle_count": self._corridor_counts["EW"],
                    "priority_score": self._corridor_scores["EW"],
                    "density_level": classify_density_level(self._corridor_scores["EW"]),
                    "recommended_green_sec": calculate_green_duration(self._corridor_scores["EW"]),
                },
            },
            "lanes": {k: dict(v) for k, v in self._lanes.items()},
        }
