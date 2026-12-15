"""Configurable AI Lane-Direction Wrong-Way Detection (Advisory Only)."""

from __future__ import annotations

from collections import deque
import math
from typing import Callable

from app import config

Detection = tuple[int, str, tuple[int, int, int, int]]

DIRECTION_VECTORS: dict[str, tuple[float, float]] = {
    "up": (0.0, -1.0),
    "down": (0.0, 1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}


def permitted_direction_for_point(
    cx: float,
    frame_w: int,
    layout_mode: str,
    primary_direction: str,
    secondary_direction: str,
    split_ratio: float,
) -> tuple[str, str, tuple[float, float]]:
    """Return `(zone_label, direction_name, unit_vector)` for a vehicle coordinate."""
    if layout_mode == "split_vertical":
        split_x = frame_w * split_ratio
        if cx < split_x:
            vec = DIRECTION_VECTORS.get(primary_direction, (0.0, 1.0))
            return "Left Lane", primary_direction, vec
        vec = DIRECTION_VECTORS.get(secondary_direction, (0.0, -1.0))
        return "Right Lane", secondary_direction, vec

    vec = DIRECTION_VECTORS.get(primary_direction, (0.0, 1.0))
    return "Main Carriageway", primary_direction, vec


class WrongWayDetector:
    """Tracks ByteTrack vehicle trajectories against configured camera lane flow."""

    def __init__(
        self,
        camera_id: str = config.CAMERA_ID,
        on_wrong_way: Callable[[dict], bool] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self._on_wrong_way = on_wrong_way
        self._enabled = bool(config.DEFAULT_WRONG_WAY_ENABLED)
        self._layout_mode = config.DEFAULT_WRONG_WAY_LAYOUT
        self._primary_direction = config.DEFAULT_WRONG_WAY_PRIMARY_DIR
        self._secondary_direction = config.DEFAULT_WRONG_WAY_SECONDARY_DIR
        self._split_ratio = float(config.DEFAULT_WRONG_WAY_SPLIT_RATIO)
        self.reset()

    def set_config(
        self,
        enabled: bool,
        layout_mode: str | None = None,
        primary_direction: str | None = None,
        secondary_direction: str | None = None,
        split_ratio: float | None = None,
    ) -> dict:
        """Update live wrong-way zone rules safely and clear pending streaks."""
        if layout_mode is not None:
            norm_layout = layout_mode.strip().lower()
            if norm_layout not in config.WRONG_WAY_LAYOUTS:
                raise ValueError(
                    f"layout_mode must be one of {config.WRONG_WAY_LAYOUTS}"
                )
            self._layout_mode = norm_layout
        if primary_direction is not None:
            pdir = primary_direction.strip().lower()
            if pdir not in config.WRONG_WAY_DIRECTIONS:
                raise ValueError(
                    f"primary_direction must be one of {config.WRONG_WAY_DIRECTIONS}"
                )
            self._primary_direction = pdir
        if secondary_direction is not None:
            sdir = secondary_direction.strip().lower()
            if sdir not in config.WRONG_WAY_DIRECTIONS:
                raise ValueError(
                    f"secondary_direction must be one of {config.WRONG_WAY_DIRECTIONS}"
                )
            self._secondary_direction = sdir
        if split_ratio is not None:
            ratio_val = float(split_ratio)
            if ratio_val < 0.20 or ratio_val > 0.80:
                raise ValueError("split_ratio must be between 0.20 and 0.80.")
            self._split_ratio = round(ratio_val, 2)

        self._enabled = bool(enabled)
        self._opposite_streaks.clear()
        self._active_boxes = []
        return self.get_config()

    def get_config(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "enabled": self._enabled,
            "layout_mode": self._layout_mode,
            "primary_direction": self._primary_direction,
            "secondary_direction": self._secondary_direction,
            "split_ratio": self._split_ratio,
        }

    def reset(self) -> None:
        """Reset per-video trajectory buffers, streaks, and deduplication memory."""
        self._anchors: dict[int, deque[tuple[float, float]]] = {}
        self._last_seen_step: dict[int, int] = {}
        self._opposite_streaks: dict[int, int] = {}
        self._alerted_tracks: set[int] = set()
        self._active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        self._detected_count = 0
        self._step_counter = 0

    def start_video(self) -> None:
        self.reset()

    def mark_finished(self) -> None:
        self._active_boxes = []

    def get_snapshot(self) -> dict:
        return {
            "enabled": self._enabled,
            "detected_count": self._detected_count,
            "config": self.get_config(),
            "active_wrong_way_count": len(self._active_boxes),
        }

    def get_active_boxes(self) -> list[tuple[str, tuple[int, int, int, int]]]:
        return list(self._active_boxes)

    def update(
        self,
        detections: list[Detection],
        frame_shape: tuple[int, ...],
        source_frame,
        video_name: str,
    ) -> dict:
        """Analyze tracked vehicle displacement against permitted lane direction."""
        self._step_counter += 1
        frame_h, frame_w = frame_shape[:2]
        if not self._enabled:
            self._active_boxes = []
            self._opposite_streaks.clear()
            return self.get_snapshot()

        active_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        seen_now: set[int] = set()

        for track_id, vehicle_type, box in detections:
            if track_id < 0:
                continue
            # Always exempt confirmed emergency ambulances
            if vehicle_type == "ambulance":
                continue

            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            if bw < 18 or bh < 18:
                continue

            seen_now.add(track_id)
            cx = (x1 + x2) / 2.0
            anchor = (cx, float(y2))  # bottom-center road patch resists box-height jitter
            hist = self._anchors.setdefault(track_id, deque(maxlen=12))
            hist.append(anchor)
            self._last_seen_step[track_id] = self._step_counter

            if len(hist) < config.WRONG_WAY_MIN_TRACK_UPDATES:
                continue

            ndx = anchor[0] - hist[0][0]
            ndy = anchor[1] - hist[0][1]
            net_dist = math.hypot(ndx, ndy)

            prev_idx = max(0, len(hist) - 4)
            rdx = anchor[0] - hist[prev_idx][0]
            rdy = anchor[1] - hist[prev_idx][1]
            rec_dist = math.hypot(rdx, rdy)

            # Reject parked/stationary cars and minor bounding-box oscillation
            if (
                net_dist < config.WRONG_WAY_MIN_DISPLACEMENT_PX
                or rec_dist < config.WRONG_WAY_MIN_STEP_DISPLACEMENT_PX
            ):
                self._opposite_streaks[track_id] = 0
                continue

            zone_label, expected_dir, (ux, uy) = permitted_direction_for_point(
                cx=cx,
                frame_w=frame_w,
                layout_mode=self._layout_mode,
                primary_direction=self._primary_direction,
                secondary_direction=self._secondary_direction,
                split_ratio=self._split_ratio,
            )

            net_cos = (ndx / net_dist) * ux + (ndy / net_dist) * uy
            rec_cos = (rdx / rec_dist) * ux + (rdy / rec_dist) * uy

            if net_cos <= config.WRONG_WAY_OPPOSITE_COS_MAX and rec_cos <= -0.50:
                self._opposite_streaks[track_id] = self._opposite_streaks.get(track_id, 0) + 1
            else:
                self._opposite_streaks[track_id] = 0

            if self._opposite_streaks.get(track_id, 0) >= config.WRONG_WAY_PERSIST_FRAMES:
                active_boxes.append((f"WRONG-WAY #{track_id}", box))
                if track_id not in self._alerted_tracks:
                    self._alerted_tracks.add(track_id)
                    self._detected_count += 1
                    align_strength = min(1.0, abs(net_cos))
                    dist_factor = min(1.0, net_dist / 90.0)
                    confidence = round(min(0.95, 0.62 + 0.22 * align_strength + 0.11 * dist_factor), 2)
                    details = (
                        f"Sustained movement opposite permitted '{expected_dir}' flow "
                        f"in {zone_label} ({self._layout_mode}, displacement {int(round(net_dist))} px)."
                    )
                    if self._on_wrong_way is not None:
                        self._on_wrong_way(
                            {
                                "video_name": video_name,
                                "vehicle_type": vehicle_type,
                                "track_id": track_id,
                                "confidence": confidence,
                                "details": details,
                                "frame_shape": frame_shape,
                                "source_frame": source_frame,
                                "box": box,
                            }
                        )

        stale = [
            tid
            for tid, seen_step in self._last_seen_step.items()
            if (self._step_counter - seen_step) > 25 and tid not in seen_now
        ]
        for tid in stale:
            self._last_seen_step.pop(tid, None)
            self._anchors.pop(tid, None)
            self._opposite_streaks.pop(tid, None)

        self._active_boxes = active_boxes
        return self.get_snapshot()
