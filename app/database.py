"""Lightweight SQLite storage for Smart-Traffic-AI traffic and congestion history."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime
import io
from pathlib import Path
import sqlite3
import threading

from app import config

_db_lock = threading.Lock()


def _connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create data directory and traffic_snapshots table if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traffic_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    total_vehicles INTEGER NOT NULL,
                    active_vehicles INTEGER NOT NULL,
                    auto_rickshaw_count INTEGER NOT NULL DEFAULT 0,
                    car_count INTEGER NOT NULL,
                    motorcycle_count INTEGER NOT NULL,
                    bus_count INTEGER NOT NULL,
                    truck_count INTEGER NOT NULL,
                    congestion_level TEXT NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(traffic_snapshots)").fetchall()
            }
            if "auto_rickshaw_count" not in cols:
                conn.execute(
                    "ALTER TABLE traffic_snapshots ADD COLUMN auto_rickshaw_count INTEGER NOT NULL DEFAULT 0"
                )
            for col_name in (
                "heavy_vehicle_count",
                "normal_vehicle_count",
                "bike_count",
                "other_count",
                "ambulance_count",
                "classification_v",
            ):
                if col_name not in cols:
                    conn.execute(
                        f"ALTER TABLE traffic_snapshots ADD COLUMN {col_name} INTEGER NOT NULL DEFAULT 0"
                    )
            # Migrate legacy 4/5-category rows non-destructively into unified categories
            conn.execute(
                """
                UPDATE traffic_snapshots
                SET
                    heavy_vehicle_count = COALESCE(bus_count, 0) + COALESCE(truck_count, 0),
                    normal_vehicle_count = COALESCE(car_count, 0),
                    bike_count = COALESCE(motorcycle_count, 0),
                    other_count = COALESCE(auto_rickshaw_count, 0),
                    ambulance_count = 0,
                    classification_v = 1
                WHERE classification_v = 0
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS congestion_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    video_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    peak_score INTEGER NOT NULL,
                    peak_active_vehicles INTEGER NOT NULL,
                    max_occupancy_pct REAL NOT NULL,
                    stopped_vehicles INTEGER NOT NULL,
                    affected_zone TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emergency_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    vehicle_label TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    active_corridor TEXT NOT NULL,
                    signal_state TEXT NOT NULL,
                    green_duration_sec INTEGER NOT NULL,
                    ns_density_score REAL NOT NULL,
                    ew_density_score REAL NOT NULL,
                    ns_vehicles INTEGER NOT NULL,
                    ew_vehicles INTEGER NOT NULL,
                    emergency_override INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS accident_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    location TEXT NOT NULL,
                    incident_type TEXT NOT NULL,
                    track_ids TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Pending Review',
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS number_plates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    plate_number TEXT NOT NULL,
                    plate_status TEXT NOT NULL DEFAULT 'Recognized',
                    vehicle_type TEXT NOT NULL,
                    vehicle_label TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_filename TEXT NOT NULL DEFAULT ''
                )
                """
            )
            plate_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(number_plates)").fetchall()
            }
            if "plate_status" not in plate_cols:
                conn.execute(
                    "ALTER TABLE number_plates ADD COLUMN plate_status TEXT NOT NULL DEFAULT 'Recognized'"
                )
            conn.execute(
                "UPDATE number_plates SET plate_status = 'Unreadable' WHERE UPPER(plate_number) = 'UNREADABLE'"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS camera_stop_lines (
                    camera_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    line_ratio REAL NOT NULL DEFAULT 0.65,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO camera_stop_lines (
                    camera_id, enabled, line_ratio, updated_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    config.CAMERA_ID,
                    1 if config.DEFAULT_STOP_LINE_ENABLED else 0,
                    float(config.DEFAULT_STOP_LINE_RATIO),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS camera_wrong_way_zones (
                    camera_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    layout_mode TEXT NOT NULL DEFAULT 'split_vertical',
                    primary_direction TEXT NOT NULL DEFAULT 'down',
                    secondary_direction TEXT NOT NULL DEFAULT 'up',
                    split_ratio REAL NOT NULL DEFAULT 0.50,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO camera_wrong_way_zones (
                    camera_id, enabled, layout_mode, primary_direction, secondary_direction, split_ratio, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config.CAMERA_ID,
                    1 if config.DEFAULT_WRONG_WAY_ENABLED else 0,
                    config.DEFAULT_WRONG_WAY_LAYOUT,
                    config.DEFAULT_WRONG_WAY_PRIMARY_DIR,
                    config.DEFAULT_WRONG_WAY_SECONDARY_DIR,
                    float(config.DEFAULT_WRONG_WAY_SPLIT_RATIO),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traffic_violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TEXT NOT NULL,
                    session_key TEXT NOT NULL DEFAULT '',
                    video_name TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    violation_type TEXT NOT NULL,
                    violation_label TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    vehicle_label TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    plate_number TEXT NOT NULL DEFAULT 'Unreadable',
                    plate_status TEXT NOT NULL DEFAULT 'Unreadable',
                    confidence REAL NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    evidence_filename TEXT NOT NULL DEFAULT '',
                    review_status TEXT NOT NULL DEFAULT 'Pending Review'
                )
                """
            )
            viol_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(traffic_violations)").fetchall()
            }
            if "session_key" not in viol_cols:
                conn.execute(
                    "ALTER TABLE traffic_violations ADD COLUMN session_key TEXT NOT NULL DEFAULT ''"
                )
            if "plate_status" not in viol_cols:
                conn.execute(
                    "ALTER TABLE traffic_violations ADD COLUMN plate_status TEXT NOT NULL DEFAULT 'Unreadable'"
                )
            conn.execute(
                """
                UPDATE traffic_violations
                SET plate_number = 'Unreadable', plate_status = 'Unreadable'
                WHERE plate_number = '' OR UPPER(plate_number) = 'UNREADABLE'
                """
            )
            conn.execute(
                """
                UPDATE traffic_violations
                SET plate_status = 'Recognized'
                WHERE plate_number != '' AND plate_number != 'Unreadable'
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    vehicle_label TEXT NOT NULL,
                    plate_number TEXT NOT NULL DEFAULT '',
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    frames_seen INTEGER NOT NULL DEFAULT 1,
                    crossed_line INTEGER NOT NULL DEFAULT 0,
                    violation_count INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(session_key, track_id)
                )
                """
            )
            conn.commit()


def record_snapshot(
    video_name: str,
    total_vehicles: int,
    active_vehicles: int,
    counts: dict[str, int],
    congestion_level: str,
    db_path: Path = config.DB_PATH,
) -> None:
    """Insert one timestamped traffic snapshot into SQLite."""
    init_db(db_path)
    recorded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    heavy = counts.get("heavy_vehicle", counts.get("bus", 0) + counts.get("truck", 0))
    normal = counts.get("normal_vehicle", counts.get("car", 0))
    bike = counts.get("bike", counts.get("motorcycle", 0))
    other = counts.get("other", counts.get("auto_rickshaw", 0))
    ambulance = counts.get("ambulance", 0)

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO traffic_snapshots (
                    recorded_at,
                    video_name,
                    total_vehicles,
                    active_vehicles,
                    auto_rickshaw_count,
                    car_count,
                    motorcycle_count,
                    bus_count,
                    truck_count,
                    heavy_vehicle_count,
                    normal_vehicle_count,
                    bike_count,
                    other_count,
                    ambulance_count,
                    classification_v,
                    congestion_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recorded_at,
                    video_name,
                    total_vehicles,
                    active_vehicles,
                    other,
                    normal,
                    bike,
                    heavy,
                    0,
                    heavy,
                    normal,
                    bike,
                    other,
                    ambulance,
                    1,
                    congestion_level,
                ),
            )
            conn.commit()


def get_analytics(
    limit: int = config.ANALYTICS_MAX_POINTS,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return timeline points, category totals, and congestion history from SQLite."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    recorded_at,
                    video_name,
                    total_vehicles,
                    active_vehicles,
                    heavy_vehicle_count,
                    normal_vehicle_count,
                    bike_count,
                    other_count,
                    ambulance_count,
                    congestion_level
                FROM traffic_snapshots
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            cat_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(max_heavy), 0) AS heavy_vehicle,
                    COALESCE(SUM(max_normal), 0) AS normal_vehicle,
                    COALESCE(SUM(max_bike), 0) AS bike,
                    COALESCE(SUM(max_other), 0) AS other,
                    COALESCE(SUM(max_amb), 0) AS ambulance
                FROM (
                    SELECT
                        video_name,
                        MAX(heavy_vehicle_count) AS max_heavy,
                        MAX(normal_vehicle_count) AS max_normal,
                        MAX(bike_count) AS max_bike,
                        MAX(other_count) AS max_other,
                        MAX(ambulance_count) AS max_amb
                    FROM traffic_snapshots
                    GROUP BY video_name
                )
                """
            ).fetchone()

            congestion_rows = conn.execute(
                """
                SELECT congestion_level, COUNT(*) AS cnt
                FROM traffic_snapshots
                GROUP BY congestion_level
                """
            ).fetchall()

    timeline = []
    for row in reversed(rows):
        time_label = row["recorded_at"].split(" ")[-1]
        timeline.append(
            {
                "id": row["id"],
                "recorded_at": row["recorded_at"],
                "time_label": time_label,
                "video_name": row["video_name"],
                "total_vehicles": row["total_vehicles"],
                "active_vehicles": row["active_vehicles"],
                "congestion_level": row["congestion_level"],
            }
        )

    congestion_counts = {"Low": 0, "Moderate": 0, "Heavy": 0}
    for crow in congestion_rows:
        level = crow["congestion_level"]
        if level in congestion_counts:
            congestion_counts[level] = crow["cnt"]

    recent_history = [
        {
            "recorded_at": row["recorded_at"],
            "video_name": row["video_name"],
            "total_vehicles": row["total_vehicles"],
            "active_vehicles": row["active_vehicles"],
            "congestion_level": row["congestion_level"],
        }
        for row in rows[:12]
    ]

    return {
        "timeline": timeline,
        "category_breakdown": {
            "heavy_vehicle": cat_row["heavy_vehicle"] if cat_row else 0,
            "normal_vehicle": cat_row["normal_vehicle"] if cat_row else 0,
            "bike": cat_row["bike"] if cat_row else 0,
            "other": cat_row["other"] if cat_row else 0,
            "ambulance": cat_row["ambulance"] if cat_row else 0,
        },
        "congestion_summary": congestion_counts,
        "recent_history": recent_history,
        "total_snapshots": sum(congestion_counts.values()),
    }


def clear_history(db_path: Path = config.DB_PATH) -> None:
    """Delete all stored traffic snapshots from SQLite."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM traffic_snapshots")
            conn.commit()


def normalize_date_filter(date_filter: str | None) -> str | None:
    """Validate optional YYYY-MM-DD filter; return None for empty or 'all'."""
    if not date_filter or date_filter.strip().lower() == "all":
        return None
    cleaned = date_filter.strip()
    datetime.strptime(cleaned, "%Y-%m-%d")
    return cleaned


def _dominant_congestion(levels: list[str]) -> str:
    if not levels:
        return "Low"
    counts = Counter(lvl for lvl in levels if lvl in ("Low", "Moderate", "Heavy"))
    if not counts:
        return "Low"
    return counts.most_common(1)[0][0]


def _summarize_period(period_rows: list[sqlite3.Row]) -> dict:
    """Aggregate snapshots into vehicle totals (deduped per video) and active stats."""
    per_video_max: dict[str, dict[str, int]] = {}
    actives: list[int] = []
    levels: list[str] = []

    for row in period_rows:
        actives.append(row["active_vehicles"])
        levels.append(row["congestion_level"])
        run_key = f"{row['recorded_at'][:10]}::{row['video_name']}"
        entry = per_video_max.setdefault(
            run_key,
            {
                "total": 0,
                "heavy_vehicle": 0,
                "normal_vehicle": 0,
                "bike": 0,
                "other": 0,
                "ambulance": 0,
            },
        )
        entry["total"] = max(entry["total"], row["total_vehicles"])
        entry["heavy_vehicle"] = max(entry["heavy_vehicle"], row["heavy_vehicle_count"])
        entry["normal_vehicle"] = max(entry["normal_vehicle"], row["normal_vehicle_count"])
        entry["bike"] = max(entry["bike"], row["bike_count"])
        entry["other"] = max(entry["other"], row["other_count"])
        entry["ambulance"] = max(entry["ambulance"], row["ambulance_count"])

    total_vehicles = sum(v["total"] for v in per_video_max.values())
    return {
        "videos_analyzed": len(per_video_max),
        "total_vehicles": total_vehicles,
        "heavy_vehicle": sum(v["heavy_vehicle"] for v in per_video_max.values()),
        "normal_vehicle": sum(v["normal_vehicle"] for v in per_video_max.values()),
        "bike": sum(v["bike"] for v in per_video_max.values()),
        "other": sum(v["other"] for v in per_video_max.values()),
        "ambulance": sum(v["ambulance"] for v in per_video_max.values()),
        "avg_active": round(sum(actives) / len(actives), 1) if actives else 0.0,
        "peak_active": max(actives) if actives else 0,
        "dominant_congestion": _dominant_congestion(levels),
        "snapshots": len(period_rows),
    }


def _compute_hourly_and_peak(rows: list[sqlite3.Row]) -> tuple[list[dict], dict | None]:
    by_hour: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        hour = row["recorded_at"][11:13]
        by_hour[hour].append(row)

    hourly_breakdown = []
    for hour in sorted(by_hour.keys()):
        summary = _summarize_period(by_hour[hour])
        hourly_breakdown.append(
            {
                "hour": hour,
                "hour_label": f"{hour}:00 - {hour}:59",
                "avg_active": summary["avg_active"],
                "peak_active": summary["peak_active"],
                "vehicles_counted": summary["total_vehicles"],
                "snapshots": summary["snapshots"],
                "dominant_congestion": summary["dominant_congestion"],
            }
        )

    peak_hour = None
    if hourly_breakdown:
        peak_hour = max(
            hourly_breakdown,
            key=lambda h: (h["avg_active"], h["peak_active"], h["vehicles_counted"]),
        )
    return hourly_breakdown, peak_hour


def _compute_daily_and_weekly(all_rows: list[sqlite3.Row]) -> tuple[list[dict], list[dict]]:
    by_day: dict[str, list[sqlite3.Row]] = defaultdict(list)
    by_week: dict[str, list[sqlite3.Row]] = defaultdict(list)

    for row in all_rows:
        date_str = row["recorded_at"][:10]
        by_day[date_str].append(row)
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        week_key = dt.strftime("%G-W%V")
        by_week[week_key].append(row)

    daily_report = []
    for date_str in sorted(by_day.keys(), reverse=True):
        summary = _summarize_period(by_day[date_str])
        daily_report.append({"date": date_str, **summary})

    weekly_report = []
    for week_key in sorted(by_week.keys(), reverse=True):
        w_rows = by_week[week_key]
        dates = [r["recorded_at"][:10] for r in w_rows]
        summary = _summarize_period(w_rows)
        weekly_report.append(
            {
                "week": week_key,
                "start_date": min(dates),
                "end_date": max(dates),
                **summary,
            }
        )

    return daily_report, weekly_report


def _compute_comparison(rows: list[sqlite3.Row]) -> dict:
    by_video: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        by_video[row["video_name"]].append(row)

    videos = []
    for vname, vrows in by_video.items():
        summary = _summarize_period(vrows)
        videos.append(
            {
                "video_name": vname,
                "last_recorded_at": vrows[-1]["recorded_at"],
                **summary,
            }
        )
    videos.sort(key=lambda v: v["last_recorded_at"], reverse=True)

    if not videos:
        return {
            "videos": [],
            "latest_total": 0,
            "avg_per_video": 0.0,
            "delta_vs_avg": 0.0,
            "pct_vs_avg": 0.0,
            "category_shares": {k: 0.0 for k in config.VEHICLE_CATEGORIES},
        }

    latest_total = videos[0]["total_vehicles"]
    avg_per_video = round(sum(v["total_vehicles"] for v in videos) / len(videos), 1)
    delta = round(latest_total - avg_per_video, 1)
    pct = round((delta / avg_per_video) * 100, 1) if avg_per_video > 0 else 0.0

    totals = _summarize_period(rows)
    cat_sum = sum(totals[k] for k in config.VEHICLE_CATEGORIES)
    if cat_sum > 0:
        shares = {
            k: round((totals[k] / cat_sum) * 100, 1)
            for k in config.VEHICLE_CATEGORIES
        }
    else:
        shares = {k: 0.0 for k in config.VEHICLE_CATEGORIES}

    return {
        "videos": videos,
        "latest_total": latest_total,
        "avg_per_video": avg_per_video,
        "delta_vs_avg": delta,
        "pct_vs_avg": pct,
        "category_shares": shares,
    }


def _compute_trend(rows: list[sqlite3.Row]) -> dict:
    if len(rows) < 2:
        return {
            "direction": "Insufficient Data",
            "first_half_avg": 0.0,
            "second_half_avg": 0.0,
            "change_pct": 0.0,
            "heavy_ratio_pct": 0.0,
            "summary": "Need at least 2 recorded snapshots to analyze traffic trend.",
        }

    mid = len(rows) // 2
    first_avg = sum(r["active_vehicles"] for r in rows[:mid]) / mid
    second_avg = sum(r["active_vehicles"] for r in rows[mid:]) / (len(rows) - mid)
    diff = second_avg - first_avg
    change_pct = round((diff / first_avg) * 100, 1) if first_avg > 0 else (100.0 if diff > 0 else 0.0)
    heavy_count = sum(1 for r in rows if r["congestion_level"] == "Heavy")
    heavy_ratio_pct = round((heavy_count / len(rows)) * 100, 1)

    if change_pct >= 15.0 or (first_avg < 2.0 and diff >= 1.0):
        direction = "Increasing"
        summary = f"Active traffic rose by {change_pct:+.1f}% compared to the earlier half."
    elif change_pct <= -15.0 or (first_avg < 2.0 and diff <= -1.0):
        direction = "Decreasing"
        summary = f"Active traffic dropped by {change_pct:.1f}% compared to the earlier half."
    else:
        direction = "Steady"
        summary = f"Active traffic stayed fairly steady ({change_pct:+.1f}% change)."

    return {
        "direction": direction,
        "first_half_avg": round(first_avg, 1),
        "second_half_avg": round(second_avg, 1),
        "change_pct": change_pct,
        "heavy_ratio_pct": heavy_ratio_pct,
        "summary": summary,
    }


def get_advanced_analytics(
    date_filter: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Compute peak hour, daily/weekly reports, comparison, trend, and date history."""
    init_db(db_path)
    selected = normalize_date_filter(date_filter)

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            all_rows = conn.execute(
                """
                SELECT
                    id,
                    recorded_at,
                    video_name,
                    total_vehicles,
                    active_vehicles,
                    heavy_vehicle_count,
                    normal_vehicle_count,
                    bike_count,
                    other_count,
                    ambulance_count,
                    congestion_level
                FROM traffic_snapshots
                ORDER BY id ASC
                """
            ).fetchall()

    available_dates = sorted({r["recorded_at"][:10] for r in all_rows}, reverse=True)
    filtered_rows = (
        [r for r in all_rows if r["recorded_at"][:10] == selected]
        if selected
        else all_rows
    )

    hourly_breakdown, peak_hour = _compute_hourly_and_peak(filtered_rows)
    daily_report, weekly_report = _compute_daily_and_weekly(all_rows)
    comparison = _compute_comparison(filtered_rows)
    trend = _compute_trend(filtered_rows)

    date_history = [
        {
            "recorded_at": r["recorded_at"],
            "video_name": r["video_name"],
            "total_vehicles": r["total_vehicles"],
            "active_vehicles": r["active_vehicles"],
            "heavy_vehicle_count": r["heavy_vehicle_count"],
            "normal_vehicle_count": r["normal_vehicle_count"],
            "bike_count": r["bike_count"],
            "other_count": r["other_count"],
            "ambulance_count": r["ambulance_count"],
            "congestion_level": r["congestion_level"],
        }
        for r in reversed(filtered_rows[-100:])
    ]

    return {
        "selected_date": selected or "all",
        "available_dates": available_dates,
        "peak_hour": peak_hour,
        "hourly_breakdown": hourly_breakdown,
        "daily_report": daily_report,
        "weekly_report": weekly_report,
        "comparison": comparison,
        "trend": trend,
        "date_history": date_history,
    }


def export_csv(
    report_type: str = "snapshots",
    date_filter: str | None = None,
    db_path: Path = config.DB_PATH,
) -> tuple[str, str]:
    """Generate downloadable CSV content for snapshots, daily, or weekly reports."""
    if report_type not in ("snapshots", "daily", "weekly"):
        raise ValueError("report_type must be 'snapshots', 'daily', or 'weekly'")

    init_db(db_path)
    selected = normalize_date_filter(date_filter)
    adv = get_advanced_analytics(date_filter=selected, db_path=db_path)

    buf = io.StringIO()
    writer = csv.writer(buf)
    date_tag = selected or "all_dates"

    if report_type == "daily":
        writer.writerow(
            [
                "date",
                "videos_analyzed",
                "total_vehicles",
                "heavy_vehicles",
                "normal_vehicles",
                "bikes",
                "others",
                "ambulances",
                "avg_active",
                "peak_active",
                "dominant_congestion",
                "snapshots",
            ]
        )
        for row in adv["daily_report"]:
            writer.writerow(
                [
                    row["date"],
                    row["videos_analyzed"],
                    row["total_vehicles"],
                    row["heavy_vehicle"],
                    row["normal_vehicle"],
                    row["bike"],
                    row["other"],
                    row["ambulance"],
                    row["avg_active"],
                    row["peak_active"],
                    row["dominant_congestion"],
                    row["snapshots"],
                ]
            )
        return f"smart_traffic_daily_{date_tag}.csv", buf.getvalue()

    if report_type == "weekly":
        writer.writerow(
            [
                "week",
                "start_date",
                "end_date",
                "videos_analyzed",
                "total_vehicles",
                "heavy_vehicles",
                "normal_vehicles",
                "bikes",
                "others",
                "ambulances",
                "avg_active",
                "peak_active",
                "dominant_congestion",
                "snapshots",
            ]
        )
        for row in adv["weekly_report"]:
            writer.writerow(
                [
                    row["week"],
                    row["start_date"],
                    row["end_date"],
                    row["videos_analyzed"],
                    row["total_vehicles"],
                    row["heavy_vehicle"],
                    row["normal_vehicle"],
                    row["bike"],
                    row["other"],
                    row["ambulance"],
                    row["avg_active"],
                    row["peak_active"],
                    row["dominant_congestion"],
                    row["snapshots"],
                ]
            )
        return f"smart_traffic_weekly_{date_tag}.csv", buf.getvalue()

    writer.writerow(
        [
            "recorded_at",
            "video_name",
            "total_vehicles",
            "active_vehicles",
            "heavy_vehicle_count",
            "normal_vehicle_count",
            "bike_count",
            "other_count",
            "ambulance_count",
            "congestion_level",
        ]
    )
    where_sql = "WHERE substr(recorded_at, 1, 10) = ?" if selected else ""
    params = (selected,) if selected else ()
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            snap_rows = conn.execute(
                f"""
                SELECT
                    recorded_at,
                    video_name,
                    total_vehicles,
                    active_vehicles,
                    heavy_vehicle_count,
                    normal_vehicle_count,
                    bike_count,
                    other_count,
                    ambulance_count,
                    congestion_level
                FROM traffic_snapshots
                {where_sql}
                ORDER BY id DESC
                LIMIT 10000
                """,
                params,
            ).fetchall()

    for row in snap_rows:
        writer.writerow(
            [
                row["recorded_at"],
                row["video_name"],
                row["total_vehicles"],
                row["active_vehicles"],
                row["heavy_vehicle_count"],
                row["normal_vehicle_count"],
                row["bike_count"],
                row["other_count"],
                row["ambulance_count"],
                row["congestion_level"],
            ]
        )
    return f"smart_traffic_snapshots_{date_tag}.csv", buf.getvalue()


def record_congestion_event(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Insert a new congestion event and return its row ID."""
    init_db(db_path)
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO congestion_events (
                    started_at,
                    ended_at,
                    video_name,
                    severity,
                    peak_score,
                    peak_active_vehicles,
                    max_occupancy_pct,
                    stopped_vehicles,
                    affected_zone,
                    reason
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_at,
                    payload["video_name"],
                    payload["severity"],
                    int(payload["peak_score"]),
                    int(payload["peak_active_vehicles"]),
                    float(payload["max_occupancy_pct"]),
                    int(payload["stopped_vehicles"]),
                    payload["affected_zone"],
                    payload["reason"],
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def update_congestion_event_end(
    event_id: int,
    peak_payload: dict,
    db_path: Path = config.DB_PATH,
) -> None:
    """Finalize an active congestion event with peak stats and end timestamp."""
    ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute(
                """
                UPDATE congestion_events
                SET
                    ended_at = ?,
                    severity = ?,
                    peak_score = ?,
                    peak_active_vehicles = ?,
                    max_occupancy_pct = ?,
                    stopped_vehicles = ?,
                    affected_zone = ?,
                    reason = ?
                WHERE id = ?
                """,
                (
                    ended_at,
                    peak_payload["severity"],
                    int(peak_payload["peak_score"]),
                    int(peak_payload["peak_active_vehicles"]),
                    float(peak_payload["max_occupancy_pct"]),
                    int(peak_payload["stopped_vehicles"]),
                    peak_payload["affected_zone"],
                    peak_payload["reason"],
                    event_id,
                ),
            )
            conn.commit()


def get_congestion_events(
    limit: int = config.CONGESTION_EVENTS_MAX_ROWS,
    date_filter: str | None = None,
    severity: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return congestion alert events and severity summary."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_sev = severity.strip() if severity and severity.strip().lower() != "all" else None
    if cleaned_sev and cleaned_sev not in ("Moderate", "Heavy", "Severe Jam"):
        raise ValueError("severity must be Moderate, Heavy, Severe Jam, or all")

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(started_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_sev:
        where_clauses.append("severity = ?")
        params.append(cleaned_sev)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    started_at,
                    ended_at,
                    video_name,
                    severity,
                    peak_score,
                    peak_active_vehicles,
                    max_occupancy_pct,
                    stopped_vehicles,
                    affected_zone,
                    reason
                FROM congestion_events
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            summary_rows = conn.execute(
                """
                SELECT severity, COUNT(*) AS cnt
                FROM congestion_events
                GROUP BY severity
                """
            ).fetchall()

    summary = {"Moderate": 0, "Heavy": 0, "Severe Jam": 0}
    for srow in summary_rows:
        if srow["severity"] in summary:
            summary[srow["severity"]] = srow["cnt"]

    events = [dict(r) for r in rows]
    return {
        "events": events,
        "summary": summary,
        "total_events": sum(summary.values()),
    }


def clear_congestion_events(db_path: Path = config.DB_PATH) -> None:
    """Clear only congestion_events while preserving traffic_snapshots."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM congestion_events")
            conn.commit()


def record_emergency_alert(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Store one deduplicated emergency vehicle alert in SQLite."""
    init_db(db_path)
    detected_at = payload.get("detected_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO emergency_alerts (
                    detected_at,
                    video_name,
                    vehicle_type,
                    vehicle_label,
                    track_id,
                    confidence,
                    status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detected_at,
                    payload["video_name"],
                    payload["vehicle_type"],
                    payload["vehicle_label"],
                    int(payload["track_id"]),
                    float(payload["confidence"]),
                    payload.get("status", "Priority Alert"),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def get_emergency_alerts(
    limit: int = config.EMERGENCY_ALERTS_MAX_ROWS,
    date_filter: str | None = None,
    vehicle_type: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return emergency vehicle detection history and counts per type."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_type = (
        vehicle_type.strip().lower()
        if vehicle_type and vehicle_type.strip().lower() != "all"
        else None
    )
    if cleaned_type and cleaned_type not in config.EMERGENCY_CATEGORIES:
        raise ValueError(
            "vehicle_type must be ambulance, fire_truck, police_vehicle, or all"
        )

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(detected_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_type:
        where_clauses.append("vehicle_type = ?")
        params.append(cleaned_type)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    detected_at,
                    video_name,
                    vehicle_type,
                    vehicle_label,
                    track_id,
                    confidence,
                    status
                FROM emergency_alerts
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            summary_rows = conn.execute(
                """
                SELECT vehicle_type, COUNT(*) AS cnt
                FROM emergency_alerts
                GROUP BY vehicle_type
                """
            ).fetchall()

    summary = {cat: 0 for cat in config.EMERGENCY_CATEGORIES}
    for srow in summary_rows:
        if srow["vehicle_type"] in summary:
            summary[srow["vehicle_type"]] = srow["cnt"]

    return {
        "alerts": [dict(r) for r in rows],
        "summary": summary,
        "total_alerts": sum(summary.values()),
    }


def clear_emergency_alerts(db_path: Path = config.DB_PATH) -> None:
    """Clear only emergency_alerts while preserving traffic & congestion tables."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM emergency_alerts")
            conn.commit()


def record_signal_cycle(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Save one adaptive signal cycle record into SQLite."""
    init_db(db_path)
    recorded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO signal_history (
                    recorded_at,
                    video_name,
                    active_corridor,
                    signal_state,
                    green_duration_sec,
                    ns_density_score,
                    ew_density_score,
                    ns_vehicles,
                    ew_vehicles,
                    emergency_override,
                    reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recorded_at,
                    payload["video_name"],
                    payload["active_corridor"],
                    payload["signal_state"],
                    int(payload["green_duration_sec"]),
                    float(payload["ns_density_score"]),
                    float(payload["ew_density_score"]),
                    int(payload["ns_vehicles"]),
                    int(payload["ew_vehicles"]),
                    int(payload.get("emergency_override", 0)),
                    payload["reason"],
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def get_signal_history(
    limit: int = config.SIGNAL_HISTORY_MAX_ROWS,
    date_filter: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return signal timing history from SQLite."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    where_sql = "WHERE substr(recorded_at, 1, 10) = ?" if selected_date else ""
    params: tuple = (selected_date, limit) if selected_date else (limit,)

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    recorded_at,
                    video_name,
                    active_corridor,
                    signal_state,
                    green_duration_sec,
                    ns_density_score,
                    ew_density_score,
                    ns_vehicles,
                    ew_vehicles,
                    emergency_override,
                    reason
                FROM signal_history
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

    history = [dict(r) for r in rows]
    avg_green = (
        round(sum(h["green_duration_sec"] for h in history) / len(history), 1)
        if history
        else 0.0
    )
    overrides = sum(1 for h in history if h["emergency_override"])
    return {
        "history": history,
        "total_cycles": len(history),
        "avg_green_sec": avg_green,
        "emergency_overrides": overrides,
    }


def clear_signal_history(db_path: Path = config.DB_PATH) -> None:
    """Clear only signal_history while preserving all other SQLite tables."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM signal_history")
            conn.commit()


def record_accident_event(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Save one deduplicated possible-accident event in SQLite."""
    init_db(db_path)
    detected_at = payload.get("detected_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO accident_events (
                    detected_at,
                    video_name,
                    camera_id,
                    location,
                    incident_type,
                    track_ids,
                    confidence,
                    status,
                    notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detected_at,
                    payload["video_name"],
                    payload["camera_id"],
                    payload["location"],
                    payload["incident_type"],
                    payload["track_ids"],
                    float(payload["confidence"]),
                    payload.get("status", "Pending Review"),
                    payload.get("notes", ""),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def get_accident_events(
    limit: int = config.ACCIDENT_EVENTS_MAX_ROWS,
    date_filter: str | None = None,
    status_filter: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return recorded possible-accident events and review summary."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_status = (
        status_filter.strip()
        if status_filter and status_filter.strip().lower() != "all"
        else None
    )
    allowed_statuses = ("Pending Review", "Reviewed", "False Alarm")
    if cleaned_status and cleaned_status not in allowed_statuses:
        raise ValueError(
            "status must be 'Pending Review', 'Reviewed', 'False Alarm', or 'all'"
        )

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(detected_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_status:
        where_clauses.append("status = ?")
        params.append(cleaned_status)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    detected_at,
                    video_name,
                    camera_id,
                    location,
                    incident_type,
                    track_ids,
                    confidence,
                    status,
                    notes
                FROM accident_events
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            summary_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM accident_events
                GROUP BY status
                """
            ).fetchall()

    summary = {"Pending Review": 0, "Reviewed": 0, "False Alarm": 0}
    for srow in summary_rows:
        if srow["status"] in summary:
            summary[srow["status"]] = srow["cnt"]

    return {
        "events": [dict(r) for r in rows],
        "summary": summary,
        "total_events": sum(summary.values()),
    }


def review_accident_event(
    event_id: int,
    status: str,
    notes: str = "",
    db_path: Path = config.DB_PATH,
) -> dict | None:
    """Update review status and optional operator notes on an accident event."""
    if status not in ("Pending Review", "Reviewed", "False Alarm"):
        raise ValueError("status must be 'Pending Review', 'Reviewed', or 'False Alarm'")
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                """
                UPDATE accident_events
                SET status = ?, notes = ?
                WHERE id = ?
                """,
                (status, notes.strip()[:250], event_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    id, detected_at, video_name, camera_id, location,
                    incident_type, track_ids, confidence, status, notes
                FROM accident_events
                WHERE id = ?
                """,
                (event_id,),
            ).fetchone()
            return dict(row) if row else None


def clear_accident_events(db_path: Path = config.DB_PATH) -> None:
    """Clear only accident_events while preserving all other SQLite tables."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM accident_events")
            conn.commit()


def record_plate_detection(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Save or upgrade an ANPR plate detection (Recognized or Unreadable) in SQLite."""
    init_db(db_path)
    detected_at = payload.get("detected_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    plate_num = (payload.get("plate_number") or "").strip() or config.ANPR_UNREADABLE_LABEL
    plate_status = payload.get("plate_status") or (
        "Unreadable" if plate_num == config.ANPR_UNREADABLE_LABEL else "Recognized"
    )
    track_id = int(payload["track_id"])
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            if track_id >= 0:
                existing = conn.execute(
                    """
                    SELECT id, plate_status FROM number_plates
                    WHERE video_name = ? AND track_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (payload["video_name"], track_id),
                ).fetchone()
                if existing is not None:
                    if plate_status == "Unreadable":
                        return int(existing["id"])
                    if existing["plate_status"] == "Unreadable":
                        conn.execute(
                            """
                            UPDATE number_plates
                            SET detected_at = ?, plate_number = ?, plate_status = 'Recognized',
                                vehicle_type = ?, vehicle_label = ?, confidence = ?, snapshot_filename = ?
                            WHERE id = ?
                            """,
                            (
                                detected_at,
                                plate_num,
                                payload["vehicle_type"],
                                payload["vehicle_label"],
                                float(payload["confidence"]),
                                payload.get("snapshot_filename", ""),
                                int(existing["id"]),
                            ),
                        )
                        conn.commit()
                        return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO number_plates (
                    detected_at,
                    video_name,
                    plate_number,
                    plate_status,
                    vehicle_type,
                    vehicle_label,
                    track_id,
                    confidence,
                    snapshot_filename
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detected_at,
                    payload["video_name"],
                    plate_num,
                    plate_status,
                    payload["vehicle_type"],
                    payload["vehicle_label"],
                    track_id,
                    float(payload["confidence"]),
                    payload.get("snapshot_filename", ""),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def get_plate_detections(
    limit: int = config.ANPR_RECORDS_MAX_ROWS,
    query: str | None = None,
    date_filter: str | None = None,
    plate_status: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return searchable Indian ANPR history with Recognized vs Unreadable totals."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_status = (
        plate_status.strip()
        if plate_status and plate_status.strip().lower() != "all"
        else None
    )
    if cleaned_status and cleaned_status not in config.ANPR_STATUSES:
        raise ValueError(f"plate_status must be one of {config.ANPR_STATUSES} or 'all'")
    cleaned_query = query.strip() if query else ""

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(detected_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_status:
        where_clauses.append("plate_status = ?")
        params.append(cleaned_status)
    if cleaned_query:
        like_pat = f"%{cleaned_query.upper()}%"
        where_clauses.append(
            "(UPPER(plate_number) LIKE ? OR UPPER(vehicle_label) LIKE ? "
            "OR UPPER(plate_status) LIKE ? OR CAST(track_id AS TEXT) LIKE ?)"
        )
        params.extend([like_pat, like_pat, like_pat, like_pat])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id,
                    detected_at,
                    video_name,
                    plate_number,
                    plate_status,
                    vehicle_type,
                    vehicle_label,
                    track_id,
                    confidence,
                    snapshot_filename
                FROM number_plates
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            sum_rows = conn.execute(
                "SELECT plate_status, COUNT(*) AS cnt FROM number_plates GROUP BY plate_status"
            ).fetchall()
            filtered_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM number_plates {where_sql}",
                tuple(params),
            ).fetchone()

    status_counts = {s: 0 for s in config.ANPR_STATUSES}
    for srow in sum_rows:
        if srow["plate_status"] in status_counts:
            status_counts[srow["plate_status"]] = int(srow["cnt"])
    total_all = sum(status_counts.values())

    return {
        "plates": [dict(r) for r in rows],
        "total_plates": total_all,
        "recognized_total": status_counts["Recognized"],
        "unreadable_total": status_counts["Unreadable"],
        "filtered_count": int(filtered_row["cnt"]) if filtered_row else len(rows),
    }


def clear_plate_detections(
    db_path: Path = config.DB_PATH,
    plates_dir: Path | None = config.PLATES_DIR,
) -> None:
    """Clear stored ANPR number_plates records and captured snapshot images cleanly."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM number_plates")
            conn.commit()
    if plates_dir is not None and plates_dir.is_dir():
        for jpg in plates_dir.glob("*.jpg"):
            jpg.unlink(missing_ok=True)


def get_stop_line_config(
    camera_id: str = config.CAMERA_ID,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return configured stop-line status and Y-ratio for a camera."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            row = conn.execute(
                "SELECT camera_id, enabled, line_ratio, updated_at FROM camera_stop_lines WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
    if not row:
        return {
            "camera_id": camera_id,
            "enabled": bool(config.DEFAULT_STOP_LINE_ENABLED),
            "line_ratio": float(config.DEFAULT_STOP_LINE_RATIO),
            "updated_at": "",
        }
    return {
        "camera_id": row["camera_id"],
        "enabled": bool(row["enabled"]),
        "line_ratio": round(float(row["line_ratio"]), 2),
        "updated_at": row["updated_at"],
    }


def set_stop_line_config(
    enabled: bool,
    line_ratio: float | None = None,
    camera_id: str = config.CAMERA_ID,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Save configurable camera stop-line state and normalized ratio (0.20..0.90)."""
    init_db(db_path)
    current = get_stop_line_config(camera_id=camera_id, db_path=db_path)
    ratio_val = float(current["line_ratio"]) if line_ratio is None else float(line_ratio)
    if ratio_val < 0.20 or ratio_val > 0.90:
        raise ValueError("Stop line ratio must be between 0.20 and 0.90.")

    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO camera_stop_lines (camera_id, enabled, line_ratio, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    enabled = excluded.enabled,
                    line_ratio = excluded.line_ratio,
                    updated_at = excluded.updated_at
                """,
                (camera_id, 1 if enabled else 0, round(ratio_val, 2), updated_at),
            )
            conn.commit()
    return {
        "camera_id": camera_id,
        "enabled": bool(enabled),
        "line_ratio": round(ratio_val, 2),
        "updated_at": updated_at,
    }


def record_violation(
    payload: dict,
    db_path: Path = config.DB_PATH,
) -> int:
    """Persist one deduplicated possible traffic violation event in SQLite."""
    init_db(db_path)
    detected_at = payload.get("detected_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    session_key = str(payload.get("session_key", "") or "")
    track_id = int(payload["track_id"])
    raw_plate = (payload.get("plate_number") or "").strip()
    plate_num = raw_plate or config.ANPR_UNREADABLE_LABEL
    plate_status = payload.get("plate_status") or (
        "Unreadable" if plate_num == config.ANPR_UNREADABLE_LABEL else "Recognized"
    )
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            if session_key and track_id >= 0:
                existing = conn.execute(
                    """
                    SELECT id FROM traffic_violations
                    WHERE session_key = ? AND violation_type = ? AND track_id = ?
                    LIMIT 1
                    """,
                    (session_key, payload["violation_type"], track_id),
                ).fetchone()
                if existing:
                    return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO traffic_violations (
                    detected_at,
                    session_key,
                    video_name,
                    camera_id,
                    violation_type,
                    violation_label,
                    vehicle_type,
                    vehicle_label,
                    track_id,
                    plate_number,
                    plate_status,
                    confidence,
                    details,
                    evidence_filename,
                    review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detected_at,
                    session_key,
                    payload["video_name"],
                    payload["camera_id"],
                    payload["violation_type"],
                    payload["violation_label"],
                    payload["vehicle_type"],
                    payload["vehicle_label"],
                    track_id,
                    plate_num,
                    plate_status,
                    float(payload["confidence"]),
                    payload.get("details", ""),
                    payload.get("evidence_filename", ""),
                    payload.get("review_status", "Pending Review"),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)


def update_violation_plate(
    video_name: str,
    track_id: int,
    plate_number: str,
    db_path: Path = config.DB_PATH,
    session_key: str = "",
) -> None:
    """Attach a newly confirmed ANPR plate number to earlier violations of the same track."""
    if not plate_number or plate_number == config.ANPR_UNREADABLE_LABEL or track_id < 0:
        return
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            if session_key:
                conn.execute(
                    """
                    UPDATE traffic_violations
                    SET plate_number = ?, plate_status = 'Recognized'
                    WHERE session_key = ? AND track_id = ?
                      AND (plate_number = '' OR plate_number = 'Unreadable')
                    """,
                    (plate_number, session_key, int(track_id)),
                )
            else:
                conn.execute(
                    """
                    UPDATE traffic_violations
                    SET plate_number = ?, plate_status = 'Recognized'
                    WHERE video_name = ? AND track_id = ?
                      AND (plate_number = '' OR plate_number = 'Unreadable')
                    """,
                    (plate_number, video_name, int(track_id)),
                )
            conn.commit()


def get_violations(
    limit: int = config.VIOLATIONS_MAX_ROWS,
    violation_type: str | None = None,
    review_status: str | None = None,
    date_filter: str | None = None,
    query: str | None = None,
    plate_status: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return filtered SQLite possible traffic violations and per-type summary counts."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_vtype = (
        violation_type.strip().lower()
        if violation_type and violation_type.strip().lower() != "all"
        else None
    )
    if cleaned_vtype and cleaned_vtype not in config.VIOLATION_TYPES:
        raise ValueError(
            "violation_type must be helmet, triple_riding, red_light, wrong_way, or all"
        )
    cleaned_status = (
        review_status.strip()
        if review_status and review_status.strip().lower() != "all"
        else None
    )
    if cleaned_status and cleaned_status not in ("Pending Review", "Reviewed", "Dismissed"):
        raise ValueError("review_status must be 'Pending Review', 'Reviewed', 'Dismissed', or 'all'")
    cleaned_plate_status = (
        plate_status.strip()
        if plate_status and plate_status.strip().lower() != "all"
        else None
    )
    if cleaned_plate_status and cleaned_plate_status not in config.ANPR_STATUSES:
        raise ValueError(f"plate_status must be one of {config.ANPR_STATUSES} or 'all'")
    cleaned_query = query.strip() if query else ""

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(detected_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_vtype:
        where_clauses.append("violation_type = ?")
        params.append(cleaned_vtype)
    if cleaned_status:
        where_clauses.append("review_status = ?")
        params.append(cleaned_status)
    if cleaned_plate_status:
        where_clauses.append("plate_status = ?")
        params.append(cleaned_plate_status)
    if cleaned_query:
        like_pat = f"%{cleaned_query.upper()}%"
        where_clauses.append(
            "(UPPER(plate_number) LIKE ? OR UPPER(plate_status) LIKE ? OR UPPER(details) LIKE ? "
            "OR UPPER(vehicle_label) LIKE ? OR CAST(track_id AS TEXT) LIKE ?)"
        )
        params.extend([like_pat, like_pat, like_pat, like_pat, like_pat])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id, detected_at, video_name, camera_id, violation_type,
                    violation_label, vehicle_type, vehicle_label, track_id,
                    plate_number, plate_status, confidence, details, evidence_filename, review_status
                FROM traffic_violations
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            sum_rows = conn.execute(
                """
                SELECT violation_type, COUNT(*) AS cnt
                FROM traffic_violations
                GROUP BY violation_type
                """
            ).fetchall()

    summary = {vt: 0 for vt in config.VIOLATION_TYPES}
    for srow in sum_rows:
        if srow["violation_type"] in summary:
            summary[srow["violation_type"]] = int(srow["cnt"])

    return {
        "violations": [dict(r) for r in rows],
        "summary": summary,
        "type_counts": summary,
        "filtered_count": len(rows),
        "total_violations": sum(summary.values()),
    }


def review_violation(
    violation_id: int,
    review_status: str,
    db_path: Path = config.DB_PATH,
) -> dict | None:
    """Update operator review status on a possible traffic violation record."""
    if review_status not in ("Pending Review", "Reviewed", "Dismissed"):
        raise ValueError("review_status must be 'Pending Review', 'Reviewed', or 'Dismissed'")
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            cur = conn.execute(
                "UPDATE traffic_violations SET review_status = ? WHERE id = ?",
                (review_status, violation_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    id, detected_at, video_name, camera_id, violation_type,
                    violation_label, vehicle_type, vehicle_label, track_id,
                    plate_number, plate_status, confidence, details, evidence_filename, review_status
                FROM traffic_violations
                WHERE id = ?
                """,
                (violation_id,),
            ).fetchone()
            return dict(row) if row else None


def clear_violations(
    db_path: Path = config.DB_PATH,
    evidence_dir: Path | None = config.EVIDENCE_DIR,
) -> None:
    """Clear stored traffic_violations and evidence JPEGs while preserving all other tables."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM traffic_violations")
            conn.commit()
    if evidence_dir is not None and evidence_dir.is_dir():
        for jpg in evidence_dir.rglob("*.jpg"):
            jpg.unlink(missing_ok=True)
        for sub in sorted(evidence_dir.rglob("*"), reverse=True):
            if sub.is_dir():
                try:
                    sub.rmdir()
                except OSError:
                    pass


def get_wrong_way_config(
    camera_id: str = config.CAMERA_ID,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return configured camera wrong-way lane-direction settings."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            row = conn.execute(
                """
                SELECT
                    camera_id, enabled, layout_mode, primary_direction,
                    secondary_direction, split_ratio, updated_at
                FROM camera_wrong_way_zones
                WHERE camera_id = ?
                """,
                (camera_id,),
            ).fetchone()
    if not row:
        return {
            "camera_id": camera_id,
            "enabled": bool(config.DEFAULT_WRONG_WAY_ENABLED),
            "layout_mode": config.DEFAULT_WRONG_WAY_LAYOUT,
            "primary_direction": config.DEFAULT_WRONG_WAY_PRIMARY_DIR,
            "secondary_direction": config.DEFAULT_WRONG_WAY_SECONDARY_DIR,
            "split_ratio": float(config.DEFAULT_WRONG_WAY_SPLIT_RATIO),
            "updated_at": "",
        }
    return {
        "camera_id": row["camera_id"],
        "enabled": bool(row["enabled"]),
        "layout_mode": row["layout_mode"],
        "primary_direction": row["primary_direction"],
        "secondary_direction": row["secondary_direction"],
        "split_ratio": round(float(row["split_ratio"]), 2),
        "updated_at": row["updated_at"],
    }


def set_wrong_way_config(
    enabled: bool,
    layout_mode: str | None = None,
    primary_direction: str | None = None,
    secondary_direction: str | None = None,
    split_ratio: float | None = None,
    camera_id: str = config.CAMERA_ID,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Persist per-camera lane-direction wrong-way configuration in SQLite."""
    init_db(db_path)
    current = get_wrong_way_config(camera_id=camera_id, db_path=db_path)
    layout_val = (
        current["layout_mode"]
        if layout_mode is None
        else layout_mode.strip().lower()
    )
    if layout_val not in config.WRONG_WAY_LAYOUTS:
        raise ValueError(f"layout_mode must be one of {config.WRONG_WAY_LAYOUTS}")

    pdir_val = (
        current["primary_direction"]
        if primary_direction is None
        else primary_direction.strip().lower()
    )
    if pdir_val not in config.WRONG_WAY_DIRECTIONS:
        raise ValueError(
            f"primary_direction must be one of {config.WRONG_WAY_DIRECTIONS}"
        )

    sdir_val = (
        current["secondary_direction"]
        if secondary_direction is None
        else secondary_direction.strip().lower()
    )
    if sdir_val not in config.WRONG_WAY_DIRECTIONS:
        raise ValueError(
            f"secondary_direction must be one of {config.WRONG_WAY_DIRECTIONS}"
        )

    ratio_val = (
        float(current["split_ratio"])
        if split_ratio is None
        else float(split_ratio)
    )
    if ratio_val < 0.20 or ratio_val > 0.80:
        raise ValueError("split_ratio must be between 0.20 and 0.80.")

    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO camera_wrong_way_zones (
                    camera_id, enabled, layout_mode, primary_direction,
                    secondary_direction, split_ratio, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    enabled = excluded.enabled,
                    layout_mode = excluded.layout_mode,
                    primary_direction = excluded.primary_direction,
                    secondary_direction = excluded.secondary_direction,
                    split_ratio = excluded.split_ratio,
                    updated_at = excluded.updated_at
                """,
                (
                    camera_id,
                    1 if enabled else 0,
                    layout_val,
                    pdir_val,
                    sdir_val,
                    round(ratio_val, 2),
                    updated_at,
                ),
            )
            conn.commit()

    return {
        "camera_id": camera_id,
        "enabled": bool(enabled),
        "layout_mode": layout_val,
        "primary_direction": pdir_val,
        "secondary_direction": sdir_val,
        "split_ratio": round(ratio_val, 2),
        "updated_at": updated_at,
    }


def upsert_vehicle_tracks(
    session_key: str,
    records: list[dict],
    db_path: Path = config.DB_PATH,
) -> None:
    """Persist or update unique tracked vehicles for a playback session in SQLite."""
    if not session_key or not records:
        return
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.executemany(
                """
                INSERT INTO vehicle_tracks (
                    session_key,
                    video_name,
                    track_id,
                    vehicle_type,
                    vehicle_label,
                    plate_number,
                    first_seen_at,
                    last_seen_at,
                    frames_seen,
                    crossed_line,
                    violation_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_key, track_id) DO UPDATE SET
                    vehicle_type = excluded.vehicle_type,
                    vehicle_label = excluded.vehicle_label,
                    plate_number = CASE
                        WHEN excluded.plate_number != '' THEN excluded.plate_number
                        ELSE vehicle_tracks.plate_number
                    END,
                    last_seen_at = excluded.last_seen_at,
                    frames_seen = excluded.frames_seen,
                    crossed_line = MAX(vehicle_tracks.crossed_line, excluded.crossed_line),
                    violation_count = MAX(vehicle_tracks.violation_count, excluded.violation_count)
                """,
                [
                    (
                        session_key,
                        rec["video_name"],
                        int(rec["track_id"]),
                        rec["vehicle_type"],
                        rec["vehicle_label"],
                        rec.get("plate_number", ""),
                        rec["first_seen_at"],
                        rec["last_seen_at"],
                        int(rec.get("frames_seen", 1)),
                        1 if rec.get("crossed_line") else 0,
                        int(rec.get("violation_count", 0)),
                    )
                    for rec in records
                ],
            )
            conn.commit()


def get_vehicle_tracks(
    limit: int = config.VEHICLE_TRACKS_MAX_ROWS,
    date_filter: str | None = None,
    vehicle_type: str | None = None,
    query: str | None = None,
    db_path: Path = config.DB_PATH,
) -> dict:
    """Return persistent SQLite vehicle tracking history with category summary."""
    init_db(db_path)
    selected_date = normalize_date_filter(date_filter)
    cleaned_vtype = (
        vehicle_type.strip().lower()
        if vehicle_type and vehicle_type.strip().lower() != "all"
        else None
    )
    if cleaned_vtype and cleaned_vtype not in config.VEHICLE_CATEGORIES:
        raise ValueError(
            f"vehicle_type must be one of {config.VEHICLE_CATEGORIES} or 'all'"
        )
    cleaned_query = query.strip() if query else ""

    where_clauses: list[str] = []
    params: list = []
    if selected_date:
        where_clauses.append("substr(last_seen_at, 1, 10) = ?")
        params.append(selected_date)
    if cleaned_vtype:
        where_clauses.append("vehicle_type = ?")
        params.append(cleaned_vtype)
    if cleaned_query:
        like_pat = f"%{cleaned_query.upper()}%"
        where_clauses.append(
            "(UPPER(plate_number) LIKE ? OR UPPER(vehicle_label) LIKE ? "
            "OR UPPER(video_name) LIKE ? OR CAST(track_id AS TEXT) LIKE ?)"
        )
        params.extend([like_pat, like_pat, like_pat, like_pat])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            rows = conn.execute(
                f"""
                SELECT
                    id, session_key, video_name, track_id, vehicle_type,
                    vehicle_label, plate_number, first_seen_at, last_seen_at,
                    frames_seen, crossed_line, violation_count
                FROM vehicle_tracks
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

            sum_rows = conn.execute(
                """
                SELECT vehicle_type, COUNT(*) AS cnt
                FROM vehicle_tracks
                GROUP BY vehicle_type
                """
            ).fetchall()

    summary = {vt: 0 for vt in config.VEHICLE_CATEGORIES}
    for srow in sum_rows:
        if srow["vehicle_type"] in summary:
            summary[srow["vehicle_type"]] = int(srow["cnt"])

    return {
        "tracks": [dict(r) for r in rows],
        "summary": summary,
        "filtered_count": len(rows),
        "total_tracks": sum(summary.values()),
    }


def clear_vehicle_tracks(db_path: Path = config.DB_PATH) -> None:
    """Clear only vehicle_tracks history without touching other SQLite tables."""
    init_db(db_path)
    with _db_lock:
        with closing(_connect(db_path)) as conn, conn:
            conn.execute("DELETE FROM vehicle_tracks")
            conn.commit()
