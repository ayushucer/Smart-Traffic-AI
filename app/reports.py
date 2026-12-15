"""Lightweight PDF report generator using Matplotlib Agg backend (zero extra installs)."""

from __future__ import annotations

from datetime import datetime
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

from app import config, database


def generate_pdf_report(
    date_filter: str | None = None,
    db_path: Path = config.DB_PATH,
) -> tuple[str, bytes]:
    """Build a clean summary PDF report from SQLite traffic and congestion history."""
    selected = database.normalize_date_filter(date_filter)
    analytics = database.get_analytics(limit=config.ANALYTICS_MAX_POINTS, db_path=db_path)
    adv = database.get_advanced_analytics(date_filter=selected, db_path=db_path)
    events = database.get_congestion_events(
        limit=10, date_filter=selected, db_path=db_path
    )

    date_tag = selected or "all_dates"
    filename = f"smart_traffic_report_{date_tag}.pdf"

    fig = Figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
    ax.axis("off")

    lines: list[tuple[str, float, str, str]] = []
    # (text, font_size, weight, color)
    lines.append(("Smart-Traffic-AI — Traffic Analytics & Intelligence Report", 14, "bold", "#0f172a"))
    lines.append((
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   Date Filter: {adv['selected_date']}",
        9,
        "normal",
        "#475569",
    ))
    lines.append(("", 6, "normal", "#0f172a"))

    cats = analytics["category_breakdown"]
    peak = adv["peak_hour"]
    peak_txt = (
        f"{peak['hour_label']} (Avg Active: {peak['avg_active']}, Peak: {peak['peak_active']}, Counted: {peak['vehicles_counted']})"
        if peak
        else "No traffic data recorded yet"
    )
    trend = adv["trend"]
    comp = adv["comparison"]

    lines.append(("1. Executive Summary", 11, "bold", "#0369a1"))
    lines.append((f"  • Stored Snapshots: {analytics['total_snapshots']}   |   Analyzed Videos (filtered): {len(comp['videos'])}", 9.5, "normal", "#1e293b"))
    lines.append((f"  • Category Totals: Heavy={cats['heavy_vehicle']}, Normal={cats['normal_vehicle']}, Bikes={cats['bike']}, Others={cats['other']}, Ambulances={cats['ambulance']}", 9.5, "normal", "#1e293b"))
    lines.append((f"  • Peak Traffic Hour: {peak_txt}", 9.5, "normal", "#1e293b"))
    lines.append((f"  • Trend Analysis: {trend['direction']} — {trend['summary']} (Heavy: {trend['heavy_ratio_pct']}%)", 9.5, "normal", "#1e293b"))
    lines.append((f"  • Vehicle Comparison: Latest={comp['latest_total']} vs Avg={comp['avg_per_video']} per video", 9.5, "normal", "#1e293b"))
    lines.append(("", 6, "normal", "#0f172a"))

    lines.append(("2. Daily Traffic Report (Recent Days)", 11, "bold", "#0369a1"))
    if not adv["daily_report"]:
        lines.append(("  No daily report entries recorded yet.", 9.5, "normal", "#64748b"))
    else:
        lines.append(("  Date         | Vid | Total | H/N/B/O/A        | Avg  | Peak | Congestion", 8.5, "bold", "#334155"))
        for row in adv["daily_report"][:8]:
            cat_mix = f"{row['heavy_vehicle']}/{row['normal_vehicle']}/{row['bike']}/{row['other']}/{row['ambulance']}"
            lines.append((
                f"  {row['date']}  |  {row['videos_analyzed']:>2} |  {row['total_vehicles']:>3}  | {cat_mix:<16} | {row['avg_active']:>4} |  {row['peak_active']:>3} | {row['dominant_congestion']}",
                8.5,
                "normal",
                "#1e293b",
            ))
    lines.append(("", 6, "normal", "#0f172a"))

    lines.append(("3. Congestion Alert Events", 11, "bold", "#0369a1"))
    ev_sum = events["summary"]
    lines.append((
        f"  Summary: Total={events['total_events']} (Moderate={ev_sum['Moderate']}, Heavy={ev_sum['Heavy']}, Severe Jam={ev_sum['Severe Jam']})",
        9.2,
        "normal",
        "#1e293b",
    ))
    if not events["events"]:
        lines.append(("  No sustained congestion alert events logged for this filter.", 9.2, "normal", "#64748b"))
    else:
        for ev in events["events"][:8]:
            ended = ev["ended_at"] or "Active"
            lines.append((
                f"  • [{ev['severity']}] {ev['started_at']} -> {ended} | Score: {ev['peak_score']}/100 | {ev['affected_zone']} | {ev['video_name']}",
                8.5,
                "normal",
                "#1e293b",
            ))

    y = 0.97
    for text, size, weight, color in lines:
        if not text:
            y -= 0.015
            continue
        fontfamily = "monospace" if "|" in text and "Date" in text or "202" in text[:15] else "sans-serif"
        ax.text(
            0.0,
            y,
            text,
            fontsize=size,
            fontweight=weight,
            color=color,
            fontfamily=fontfamily,
            verticalalignment="top",
            transform=ax.transAxes,
        )
        y -= 0.029 if size >= 11 else 0.023
        if y < 0.04:
            break

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    buf.seek(0)
    return filename, buf.getvalue()
