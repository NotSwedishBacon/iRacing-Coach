"""Deterministic Telemetry Overlay Trace Extraction & Chart Visualization (`telemetry/visualizer.py`).

Extracts spatially-aligned "Your Lap vs. Benchmark Lap" telemetry traces across
all available and derived physics channels on an identical distance axis, and
renders both:
1. Pure-Python multi-panel SVG overlay charts (zero external plotting dependencies).
2. A self-contained, theme-aware interactive HTML Telemetry Overlay Dashboard
   compatible with Antigravity Generative UI and standalone browsers.
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Mapping

import numpy as np

# Complete catalog of all telemetry overlay graph possibilities (You vs. Benchmark)
GRAPH_CATALOG: tuple[dict[str, str], ...] = (
    {
        "key": "time_delta",
        "title": "Cumulative Time Delta",
        "group": "pace",
        "y_label": "Delta (s)",
        "plot_type": "delta_line",
        "description": "Cumulative time lost (+) or gained (-) vs. benchmark along distance.",
    },
    {
        "key": "speed",
        "title": "Speed Trace",
        "group": "pace",
        "y_label": "Speed (km/h)",
        "plot_type": "overlay_line",
        "description": "Entry, apex minimum, and exit speed overlaid on the benchmark lap.",
    },
    {
        "key": "speed_delta",
        "title": "Speed Difference (You − Benchmark)",
        "group": "pace",
        "y_label": "Diff (km/h)",
        "plot_type": "delta_line",
        "description": "Instantaneous speed advantage (+) or deficit (-) vs. benchmark.",
    },
    {
        "key": "pedals_combined",
        "title": "Pedal Inputs (Throttle & Brake)",
        "group": "pedals",
        "y_label": "Pedal (%)",
        "plot_type": "pedals_combined",
        "description": "Throttle and brake overlaid with coasting and ABS active zone shading.",
    },
    {
        "key": "brake",
        "title": "Brake Pressure & Trail-Braking",
        "group": "pedals",
        "y_label": "Brake (%)",
        "plot_type": "overlay_line",
        "description": "Braking marker, initial hit slope, peak pressure, trail-off curve, and ABS zones.",
    },
    {
        "key": "throttle",
        "title": "Throttle Application",
        "group": "pedals",
        "y_label": "Throttle (%)",
        "plot_type": "overlay_line",
        "description": "Lift point, maintenance throttle, exit hesitation/pumping, and full-throttle commit.",
    },
    {
        "key": "steering",
        "title": "Steering Wheel Angle",
        "group": "steering",
        "y_label": "Angle (°)",
        "plot_type": "overlay_line",
        "description": "Turn-in point, mid-corner lock/scrub, sawing, counter-steer snaps, and unwind.",
    },
    {
        "key": "steering_rate",
        "title": "Steering Rate (Smoothness)",
        "group": "steering",
        "y_label": "Rate (°/s)",
        "plot_type": "overlay_line",
        "description": "Turn-in speed and mid-corner steering corrections.",
    },
    {
        "key": "combined_g",
        "title": "Combined Grip (Total G)",
        "group": "grip",
        "y_label": "Total G",
        "plot_type": "overlay_line",
        "description": "Total tire acceleration showing grip sag during brake-to-turn-in transition.",
    },
    {
        "key": "friction_circle",
        "title": "Friction Circle (G-G Diagram)",
        "group": "grip",
        "y_label": "Lon G vs Lat G",
        "plot_type": "gg_diagram",
        "description": "2D Lateral vs. Longitudinal G path overlaid against the tire grip ellipse.",
    },
    {
        "key": "lat_g",
        "title": "Lateral Acceleration",
        "group": "steering",
        "y_label": "Lat G",
        "plot_type": "overlay_line",
        "description": "Cornering load buildup, peak mid-corner lateral grip, and washout.",
    },
    {
        "key": "lon_g",
        "title": "Longitudinal Acceleration",
        "group": "pedals",
        "y_label": "Lon G",
        "plot_type": "overlay_line",
        "description": "Peak braking deceleration (-G) and corner-exit acceleration (+G).",
    },
    {
        "key": "grip_utilization",
        "title": "Tire Grip Utilization",
        "group": "grip",
        "y_label": "Grip (%)",
        "plot_type": "overlay_line",
        "description": "Percentage of the car's available friction ellipse utilized through the corner.",
    },
    {
        "key": "understeer_balance",
        "title": "Understeer / Oversteer Balance",
        "group": "steering",
        "y_label": "Balance Ratio",
        "plot_type": "overlay_line",
        "description": "Steering demand relative to path curvature (higher = push/understeer, lower = rotation).",
    },
    {
        "key": "gear",
        "title": "Gear Selection",
        "group": "drivetrain",
        "y_label": "Gear",
        "plot_type": "step_line",
        "description": "Downshift timing, minimum apex gear, and exit upshifts.",
    },
    {
        "key": "rpm",
        "title": "Engine RPM",
        "group": "drivetrain",
        "y_label": "RPM",
        "plot_type": "overlay_line",
        "description": "Shift points, exit engine pull, and downshift rev matching.",
    },
    {
        "key": "abs_active",
        "title": "ABS Intervention",
        "group": "drivetrain",
        "y_label": "ABS (0/1)",
        "plot_type": "step_line",
        "description": "Exact distance spans where ABS intervened during braking.",
    },
    {
        "key": "yaw_rate",
        "title": "Yaw Rate (Car Rotation)",
        "group": "steering",
        "y_label": "Yaw (°/s)",
        "plot_type": "overlay_line",
        "description": "Car rotation rate on entry, mid-corner stability, and exit snap oversteer.",
    },
    {
        "key": "clutch",
        "title": "Clutch Pedal",
        "group": "pedals",
        "y_label": "Clutch (%)",
        "plot_type": "overlay_line",
        "description": "Clutch actuation during downshifts and starts.",
    },
    {
        "key": "racing_line",
        "title": "2D Racing Line / Corner Path",
        "group": "grip",
        "y_label": "Local Y (m)",
        "plot_type": "racing_line",
        "description": "Top-down GPS racing line comparing entry width, apex clip, and track-out.",
    },
)

GRAPH_CATALOG_BY_KEY: dict[str, dict[str, str]] = {g["key"]: g for g in GRAPH_CATALOG}


def _find_boolean_ranges(s: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    """Return contiguous `[start_m, end_m]` ranges where `mask` is True."""
    if s.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1
    step = float(np.median(np.diff(s))) if s.size > 1 else 1.0
    ranges: list[list[float]] = []
    for st, en in zip(starts, ends):
        s_start = round(float(s[st]), 1)
        s_end = round(float(s[en]) + step, 1)
        if s_end > s_start:
            ranges.append([s_start, s_end])
    return ranges


def _safe_gradient(values: np.ndarray, axis_vals: np.ndarray) -> np.ndarray:
    """Compute finite numerical derivative dv/dx safely with clamping against zero steps."""
    if values.size < 2:
        return np.zeros_like(values, dtype=float)
    dx = np.diff(axis_vals)
    dv = np.diff(values)
    safe_dx = np.where(np.abs(dx) > 1e-4, dx, np.nan)
    raw = np.where(np.isfinite(safe_dx), dv / safe_dx, 0.0)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate(([raw[0]], raw))


def _compute_balance_series(
    speed: np.ndarray,
    steering_deg: np.ndarray,
    lat_accel_g: np.ndarray,
    yaw_rate_rad_s: np.ndarray | None = None,
    wheelbase_m: float = 2.75,
) -> np.ndarray:
    """Compute spatially-resolved steering-to-curvature balance ratio (clamped for clean plotting)."""
    v_safe = np.maximum(speed, 5.0)
    if yaw_rate_rad_s is not None and yaw_rate_rad_s.size == speed.size:
        kappa = np.abs(yaw_rate_rad_s) / v_safe
    else:
        kappa = (np.abs(lat_accel_g) * 9.80665) / np.square(v_safe)

    active = (np.abs(lat_accel_g) >= 0.35) & (kappa > 1e-4)
    ratio = np.zeros_like(speed, dtype=float)
    if np.any(active):
        steer_rad = np.radians(np.abs(steering_deg[active]))
        vals = steer_rad / (wheelbase_m * kappa[active])
        ratio[active] = np.clip(vals, 0.0, 25.0)
    return ratio


def _decimate_indices(n: int, max_points: int) -> np.ndarray:
    """Select up to `max_points` evenly-spaced indices including both endpoints."""
    if n <= max_points or max_points < 2:
        return np.arange(n, dtype=int)
    idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    return idx


def _round_list(arr: np.ndarray, decimals: int) -> list[float]:
    if decimals <= 0:
        return [float(round(float(x))) for x in arr]
    return [round(float(x), decimals) for x in arr]


def _int_list(arr: np.ndarray) -> list[int]:
    return [int(round(float(x))) for x in arr]


def extract_overlay_traces(
    user_aligned: Mapping[str, np.ndarray],
    ref_aligned: Mapping[str, np.ndarray],
    start_m: float | None = None,
    end_m: float | None = None,
    corner_name: str = "Full Lap",
    corner_number: int | None = None,
    corner_metrics: Mapping[str, Any] | None = None,
    gx_max: float | None = None,
    gy_max: float | None = None,
    max_points: int = 160,
    requested_channels: list[str] | None = None,
) -> dict[str, Any]:
    """Extract spatially-aligned You-vs-Benchmark trace arrays across all available channels.

    Returns a compact, JSON-serializable dictionary containing:
    - `corner_name`, `corner_number`, `start_m`, `end_m`, `sample_count`
    - `distance_m`: common spatial distance axis (meters)
    - `series`: dict of aligned You vs. Benchmark trace arrays for every available channel
    - `markers`: braking onset, turn-in, apex, and full-throttle distances (You vs. Benchmark)
    - `zones`: coasting, ABS, and counter-steer spatial intervals (meters)
    - `envelope`: reference friction ellipse axes (`gx_max`, `gy_max`)
    - `available_graphs`: metadata list describing every graph supported by these traces
    """
    s_full = np.asarray(user_aligned["distance_m"], dtype=float)
    if gx_max is None:
        gx_max = float(max(np.percentile(np.abs(ref_aligned["lon_accel_g"]), 98), 1.0))
    if gy_max is None:
        gy_max = float(max(np.percentile(np.abs(ref_aligned["lat_accel_g"]), 98), 1.0))

    if start_m is not None and end_m is not None:
        mask = (s_full >= float(start_m)) & (s_full <= float(end_m))
        if int(np.sum(mask)) < 3:
            mask = np.ones_like(s_full, dtype=bool)
    else:
        mask = np.ones_like(s_full, dtype=bool)

    s = s_full[mask]
    u_t = np.asarray(user_aligned["time_s"], dtype=float)[mask]
    r_t = np.asarray(ref_aligned["time_s"], dtype=float)[mask]
    u_v = np.asarray(user_aligned["speed"], dtype=float)[mask]
    r_v = np.asarray(ref_aligned["speed"], dtype=float)[mask]
    u_b = np.asarray(user_aligned["brake"], dtype=float)[mask]
    r_b = np.asarray(ref_aligned["brake"], dtype=float)[mask]
    u_th = np.asarray(user_aligned["throttle"], dtype=float)[mask]
    r_th = np.asarray(ref_aligned["throttle"], dtype=float)[mask]
    u_st = np.asarray(user_aligned["steering_deg"], dtype=float)[mask]
    r_st = np.asarray(ref_aligned["steering_deg"], dtype=float)[mask]
    u_ay = np.asarray(user_aligned["lat_accel_g"], dtype=float)[mask]
    r_ay = np.asarray(ref_aligned["lat_accel_g"], dtype=float)[mask]
    u_ax = np.asarray(user_aligned["lon_accel_g"], dtype=float)[mask]
    r_ax = np.asarray(ref_aligned["lon_accel_g"], dtype=float)[mask]

    # Cumulative spatial time delta along segment (positive = losing time to benchmark)
    ds = np.diff(s, prepend=s[0])
    slowness_diff = (1.0 / np.maximum(u_v, 1.0)) - (1.0 / np.maximum(r_v, 1.0))
    dt_step = np.zeros_like(s)
    if s.size > 1:
        dt_step[1:] = 0.5 * (slowness_diff[:-1] + slowness_diff[1:]) * ds[1:]
    time_delta_s = np.cumsum(dt_step)

    # Derived physics channels
    u_speed_kmh = u_v * 3.6
    r_speed_kmh = r_v * 3.6
    speed_delta_kmh = u_speed_kmh - r_speed_kmh

    u_steer_rate = np.clip(_safe_gradient(u_st, u_t), -900.0, 900.0)
    r_steer_rate = np.clip(_safe_gradient(r_st, r_t), -900.0, 900.0)

    u_comb_g = np.sqrt(np.square(u_ax) + np.square(u_ay))
    r_comb_g = np.sqrt(np.square(r_ax) + np.square(r_ay))

    u_grip_pct = np.sqrt(np.square(u_ax / max(gx_max, 0.5)) + np.square(u_ay / max(gy_max, 0.5))) * 100.0
    r_grip_pct = np.sqrt(np.square(r_ax / max(gx_max, 0.5)) + np.square(r_ay / max(gy_max, 0.5))) * 100.0

    u_yaw = np.asarray(user_aligned["yaw_rate_rad_s"], dtype=float)[mask] if "yaw_rate_rad_s" in user_aligned else None
    r_yaw = np.asarray(ref_aligned["yaw_rate_rad_s"], dtype=float)[mask] if "yaw_rate_rad_s" in ref_aligned else None

    u_balance = _compute_balance_series(u_v, u_st, u_ay, yaw_rate_rad_s=u_yaw)
    r_balance = _compute_balance_series(r_v, r_st, r_ay, yaw_rate_rad_s=r_yaw)

    # Zones computed on full 1m resolution before decimation
    u_coast_mask = (u_b < 0.05) & (u_th < 0.05)
    u_cs_mask = (np.abs(u_ay) >= 0.40) & (np.abs(u_st) >= 5.0) & ((np.sign(u_st) * np.sign(u_ay)) < 0.0)
    zones: dict[str, list[list[float]]] = {
        "user_coasting_ranges_m": _find_boolean_ranges(s, u_coast_mask),
        "user_countersteer_ranges_m": _find_boolean_ranges(s, u_cs_mask),
    }

    if "abs_active" in user_aligned and "abs_active" in ref_aligned:
        u_abs_full = np.asarray(user_aligned["abs_active"], dtype=float)[mask]
        r_abs_full = np.asarray(ref_aligned["abs_active"], dtype=float)[mask]
        zones["user_abs_ranges_m"] = _find_boolean_ranges(s, (u_b >= 0.10) & (u_abs_full >= 0.5))
        zones["ref_abs_ranges_m"] = _find_boolean_ranges(s, (r_b >= 0.10) & (r_abs_full >= 0.5))

    # Decimate cleanly for compact JSON transport & fast plotting
    idx = _decimate_indices(s.size, max_points=max_points)
    s_out = s[idx]

    series: dict[str, Any] = {
        "time_delta_s": _round_list(time_delta_s[idx], 3),
        "user_speed_kmh": _round_list(u_speed_kmh[idx], 1),
        "ref_speed_kmh": _round_list(r_speed_kmh[idx], 1),
        "speed_delta_kmh": _round_list(speed_delta_kmh[idx], 1),
        "user_brake_pct": _round_list(np.clip(u_b[idx] * 100.0, 0.0, 100.0), 1),
        "ref_brake_pct": _round_list(np.clip(r_b[idx] * 100.0, 0.0, 100.0), 1),
        "user_throttle_pct": _round_list(np.clip(u_th[idx] * 100.0, 0.0, 100.0), 1),
        "ref_throttle_pct": _round_list(np.clip(r_th[idx] * 100.0, 0.0, 100.0), 1),
        "user_steering_deg": _round_list(u_st[idx], 1),
        "ref_steering_deg": _round_list(r_st[idx], 1),
        "user_steering_rate_deg_s": _round_list(u_steer_rate[idx], 1),
        "ref_steering_rate_deg_s": _round_list(r_steer_rate[idx], 1),
        "user_lat_g": _round_list(u_ay[idx], 2),
        "ref_lat_g": _round_list(r_ay[idx], 2),
        "user_lon_g": _round_list(u_ax[idx], 2),
        "ref_lon_g": _round_list(r_ax[idx], 2),
        "user_combined_g": _round_list(u_comb_g[idx], 2),
        "ref_combined_g": _round_list(r_comb_g[idx], 2),
        "user_grip_utilization_pct": _round_list(u_grip_pct[idx], 1),
        "ref_grip_utilization_pct": _round_list(r_grip_pct[idx], 1),
        "user_understeer_balance": _round_list(u_balance[idx], 2),
        "ref_understeer_balance": _round_list(r_balance[idx], 2),
    }

    available_keys = [
        "time_delta",
        "speed",
        "speed_delta",
        "pedals_combined",
        "brake",
        "throttle",
        "steering",
        "steering_rate",
        "combined_g",
        "friction_circle",
        "lat_g",
        "lon_g",
        "grip_utilization",
        "understeer_balance",
    ]

    # Optional channels
    if "gear" in user_aligned and "gear" in ref_aligned:
        series["user_gear"] = _int_list(np.asarray(user_aligned["gear"], dtype=float)[mask][idx])
        series["ref_gear"] = _int_list(np.asarray(ref_aligned["gear"], dtype=float)[mask][idx])
        available_keys.append("gear")

    if "rpm" in user_aligned and "rpm" in ref_aligned:
        series["user_rpm"] = _round_list(np.asarray(user_aligned["rpm"], dtype=float)[mask][idx], 0)
        series["ref_rpm"] = _round_list(np.asarray(ref_aligned["rpm"], dtype=float)[mask][idx], 0)
        available_keys.append("rpm")

    if "abs_active" in user_aligned and "abs_active" in ref_aligned:
        u_abs_d = (np.asarray(user_aligned["abs_active"], dtype=float)[mask][idx] >= 0.5).astype(int)
        r_abs_d = (np.asarray(ref_aligned["abs_active"], dtype=float)[mask][idx] >= 0.5).astype(int)
        series["user_abs_active"] = _int_list(u_abs_d)
        series["ref_abs_active"] = _int_list(r_abs_d)
        available_keys.append("abs_active")

    if u_yaw is not None and r_yaw is not None:
        series["user_yaw_rate_deg_s"] = _round_list(np.degrees(u_yaw[idx]), 1)
        series["ref_yaw_rate_deg_s"] = _round_list(np.degrees(r_yaw[idx]), 1)
        available_keys.append("yaw_rate")

    if "clutch" in user_aligned and "clutch" in ref_aligned:
        u_cl = np.asarray(user_aligned["clutch"], dtype=float)[mask][idx]
        r_cl = np.asarray(ref_aligned["clutch"], dtype=float)[mask][idx]
        series["user_clutch_pct"] = _round_list(np.clip(u_cl * 100.0, 0.0, 100.0), 1)
        series["ref_clutch_pct"] = _round_list(np.clip(r_cl * 100.0, 0.0, 100.0), 1)
        available_keys.append("clutch")

    if (
        "gps_lat" in user_aligned
        and "gps_lon" in user_aligned
        and "gps_lat" in ref_aligned
        and "gps_lon" in ref_aligned
    ):
        u_lat = np.asarray(user_aligned["gps_lat"], dtype=float)[mask][idx]
        u_lon = np.asarray(user_aligned["gps_lon"], dtype=float)[mask][idx]
        r_lat = np.asarray(ref_aligned["gps_lat"], dtype=float)[mask][idx]
        r_lon = np.asarray(ref_aligned["gps_lon"], dtype=float)[mask][idx]
        if np.any(np.abs(u_lat) > 1e-6) and np.any(np.abs(r_lat) > 1e-6):
            lat0 = float(r_lat[0])
            lon0 = float(r_lon[0])
            m_per_deg_lat = 111320.0
            m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
            series["user_line_x_m"] = _round_list((u_lon - lon0) * m_per_deg_lon, 2)
            series["user_line_y_m"] = _round_list((u_lat - lat0) * m_per_deg_lat, 2)
            series["ref_line_x_m"] = _round_list((r_lon - lon0) * m_per_deg_lon, 2)
            series["ref_line_y_m"] = _round_list((r_lat - lat0) * m_per_deg_lat, 2)
            available_keys.append("racing_line")

    # Apply optional channel filter if requested
    if requested_channels:
        req_set = {c.strip().lower() for c in requested_channels if c.strip()}
        if "all" not in req_set:
            available_keys = [k for k in available_keys if k in req_set]

    available_graphs = [dict(GRAPH_CATALOG_BY_KEY[k]) for k in available_keys if k in GRAPH_CATALOG_BY_KEY]

    # Key event markers for vertical reference lines
    markers: dict[str, float] = {}
    if corner_metrics:
        for mk in (
            "user_brake_onset_s_m",
            "ref_brake_onset_s_m",
            "user_turn_in_s_m",
            "ref_turn_in_s_m",
            "user_apex_s_m",
            "ref_apex_s_m",
            "user_full_throttle_s_m",
            "ref_full_throttle_s_m",
        ):
            if mk in corner_metrics and float(corner_metrics[mk]) > 0.0:
                markers[mk] = round(float(corner_metrics[mk]), 1)
    else:
        markers["user_apex_s_m"] = round(float(s[int(np.argmin(u_v))]), 1)
        markers["ref_apex_s_m"] = round(float(s[int(np.argmin(r_v))]), 1)

    return {
        "corner_name": corner_name,
        "corner_number": corner_number,
        "start_m": round(float(s[0]), 1),
        "end_m": round(float(s[-1]), 1),
        "sample_count": int(s_out.size),
        "distance_m": _round_list(s_out, 1),
        "series": series,
        "markers": markers,
        "zones": zones,
        "envelope": {
            "gx_max": round(float(gx_max), 2),
            "gy_max": round(float(gy_max), 2),
        },
        "available_graphs": available_graphs,
    }


def _svg_polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def render_multi_panel_svg(
    trace_data: Mapping[str, Any],
    graphs: list[str] | None = None,
    width: int = 860,
    panel_height: int = 135,
) -> str:
    """Render a crisp, pure-Python multi-panel SVG overlaying Your Lap (solid) on Benchmark (dashed)."""
    dist = trace_data.get("distance_m") or []
    series = trace_data.get("series") or {}
    markers = trace_data.get("markers") or {}
    zones = trace_data.get("zones") or {}
    avail = [g["key"] for g in (trace_data.get("available_graphs") or [])]

    if not dist:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="80"><text x="16" y="42">No telemetry trace samples</text></svg>'

    default_order = ["time_delta", "speed", "pedals_combined", "steering", "combined_g"]
    selected = [g for g in (graphs or default_order) if g in avail and g not in ("friction_circle", "racing_line")]
    if not selected:
        selected = [g for g in avail if g not in ("friction_circle", "racing_line")][:5]

    include_gg = (graphs is None or "friction_circle" in graphs) and "friction_circle" in avail
    gg_height = 240 if include_gg else 0

    margin_l, margin_r, margin_t = 62, 24, 48
    plot_w = width - margin_l - margin_r
    panel_gap = 18
    total_h = margin_t + len(selected) * (panel_height + panel_gap) + gg_height + 28

    s_min, s_max = float(dist[0]), float(dist[-1])
    s_span = max(s_max - s_min, 1.0)

    def sx(s_val: float) -> float:
        return margin_l + ((s_val - s_min) / s_span) * plot_w

    corner_label = html.escape(str(trace_data.get("corner_name", "Corner Telemetry Overlay")))
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="{width}" height="{total_h}" style="font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;">',
        f'<rect width="{width}" height="{total_h}" fill="#0f172a" rx="8"/>',
        f'<text x="{margin_l}" y="24" fill="#f8fafc" font-size="14" font-weight="600">{corner_label} — Your Lap vs. Benchmark</text>',
        # Legend
        f'<line x1="{width - 265}" y1="20" x2="{width - 241}" y2="20" stroke="#38bdf8" stroke-width="2.5"/>',
        f'<text x="{width - 235}" y="24" fill="#e2e8f0" font-size="12">Your Lap</text>',
        f'<line x1="{width - 155}" y1="20" x2="{width - 131}" y2="20" stroke="#fb923c" stroke-width="2.2" stroke-dasharray="6,4"/>',
        f'<text x="{width - 125}" y="24" fill="#e2e8f0" font-size="12">Benchmark</text>',
    ]

    channel_map: dict[str, tuple[str | None, str | None]] = {
        "time_delta": ("time_delta_s", None),
        "speed": ("user_speed_kmh", "ref_speed_kmh"),
        "speed_delta": ("speed_delta_kmh", None),
        "brake": ("user_brake_pct", "ref_brake_pct"),
        "throttle": ("user_throttle_pct", "ref_throttle_pct"),
        "steering": ("user_steering_deg", "ref_steering_deg"),
        "steering_rate": ("user_steering_rate_deg_s", "ref_steering_rate_deg_s"),
        "combined_g": ("user_combined_g", "ref_combined_g"),
        "lat_g": ("user_lat_g", "ref_lat_g"),
        "lon_g": ("user_lon_g", "ref_lon_g"),
        "grip_utilization": ("user_grip_utilization_pct", "ref_grip_utilization_pct"),
        "understeer_balance": ("user_understeer_balance", "ref_understeer_balance"),
        "gear": ("user_gear", "ref_gear"),
        "rpm": ("user_rpm", "ref_rpm"),
        "abs_active": ("user_abs_active", "ref_abs_active"),
        "yaw_rate": ("user_yaw_rate_deg_s", "ref_yaw_rate_deg_s"),
        "clutch": ("user_clutch_pct", "ref_clutch_pct"),
    }

    y_cursor = margin_t
    for idx_panel, gkey in enumerate(selected):
        meta = GRAPH_CATALOG_BY_KEY.get(gkey, {"title": gkey, "y_label": ""})
        p_top = y_cursor
        p_bot = y_cursor + panel_height - 20
        p_h = p_bot - p_top

        parts.append(f'<rect x="{margin_l}" y="{p_top}" width="{plot_w}" height="{p_h}" fill="#1e293b" stroke="#334155" stroke-width="1" rx="4"/>')
        parts.append(f'<text x="{margin_l + 8}" y="{p_top + 14}" fill="#cbd5e1" font-size="11.5" font-weight="600">{html.escape(meta["title"])}</text>')

        # Shade coasting and ABS zones on pedal panels
        if gkey in ("pedals_combined", "brake"):
            for r_st, r_en in zones.get("user_abs_ranges_m") or []:
                x1, x2 = sx(r_st), sx(r_en)
                parts.append(f'<rect x="{x1:.1f}" y="{p_top}" width="{max(1.5, x2 - x1):.1f}" height="{p_h}" fill="#ef4444" fill-opacity="0.18"/>')
        if gkey == "pedals_combined":
            for r_st, r_en in zones.get("user_coasting_ranges_m") or []:
                x1, x2 = sx(r_st), sx(r_en)
                parts.append(f'<rect x="{x1:.1f}" y="{p_top}" width="{max(1.5, x2 - x1):.1f}" height="{p_h}" fill="#eab308" fill-opacity="0.16"/>')

        # Event markers (apex & brake onset)
        for mk_key, mk_color, mk_lbl in (
            ("ref_brake_onset_s_m", "#fb923c", "Ref Brk"),
            ("user_brake_onset_s_m", "#38bdf8", "Brk"),
            ("ref_apex_s_m", "#fb923c", "Ref Apex"),
            ("user_apex_s_m", "#38bdf8", "Apex"),
        ):
            if mk_key in markers:
                mx = sx(float(markers[mk_key]))
                parts.append(f'<line x1="{mx:.1f}" y1="{p_top}" x2="{mx:.1f}" y2="{p_bot}" stroke="{mk_color}" stroke-opacity="0.35" stroke-dasharray="3,3"/>')
                if idx_panel == 0:
                    parts.append(f'<text x="{mx + 2:.1f}" y="{p_top + 26}" fill="{mk_color}" font-size="9.5">{mk_lbl}</text>')

        if gkey == "pedals_combined":
            u_th = series.get("user_throttle_pct") or []
            r_th = series.get("ref_throttle_pct") or []
            u_br = series.get("user_brake_pct") or []
            r_br = series.get("ref_brake_pct") or []
            ymin, ymax = 0.0, 105.0

            def py(v: float) -> float:
                return p_bot - ((v - ymin) / (ymax - ymin)) * (p_h - 18)

            if r_th:
                parts.append(f'<polyline fill="none" stroke="#4ade80" stroke-opacity="0.6" stroke-width="1.6" stroke-dasharray="5,4" points="{_svg_polyline([(sx(d), py(v)) for d, v in zip(dist, r_th)])}"/>')
            if u_th:
                parts.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.0" points="{_svg_polyline([(sx(d), py(v)) for d, v in zip(dist, u_th)])}"/>')
            if r_br:
                parts.append(f'<polyline fill="none" stroke="#fb923c" stroke-opacity="0.7" stroke-width="1.6" stroke-dasharray="5,4" points="{_svg_polyline([(sx(d), py(v)) for d, v in zip(dist, r_br)])}"/>')
            if u_br:
                parts.append(f'<polyline fill="none" stroke="#f43f5e" stroke-width="2.0" points="{_svg_polyline([(sx(d), py(v)) for d, v in zip(dist, u_br)])}"/>')
            parts.append(f'<text x="{margin_l - 6}" y="{p_top + 22}" text-anchor="end" fill="#94a3b8" font-size="10">100%</text>')
            parts.append(f'<text x="{margin_l - 6}" y="{p_bot - 2}" text-anchor="end" fill="#94a3b8" font-size="10">0%</text>')
        else:
            u_key, r_key = channel_map.get(gkey, (None, None))
            u_vals = series.get(u_key) if u_key else None
            r_vals = series.get(r_key) if r_key else None
            all_v = [float(v) for v in (u_vals or [])] + [float(v) for v in (r_vals or [])]
            if not all_v:
                all_v = [0.0, 1.0]
            ymin, ymax = min(all_v), max(all_v)
            if gkey in ("time_delta", "speed_delta"):
                bound = max(abs(ymin), abs(ymax), 0.05)
                ymin, ymax = -bound * 1.1, bound * 1.1
            elif abs(ymax - ymin) < 1e-6:
                ymin, ymax = ymin - 1.0, ymax + 1.0
            else:
                pad = (ymax - ymin) * 0.1
                ymin, ymax = ymin - pad, ymax + pad

            def py_val(v: float) -> float:
                return p_bot - ((v - ymin) / (ymax - ymin)) * (p_h - 18)

            # Zero line if range crosses zero
            if ymin < 0.0 < ymax:
                zy = py_val(0.0)
                parts.append(f'<line x1="{margin_l}" y1="{zy:.1f}" x2="{margin_l + plot_w}" y2="{zy:.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="3,3"/>')

            if r_vals:
                parts.append(f'<polyline fill="none" stroke="#fb923c" stroke-width="1.8" stroke-dasharray="6,4" points="{_svg_polyline([(sx(d), py_val(v)) for d, v in zip(dist, r_vals)])}"/>')
            if u_vals:
                parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{_svg_polyline([(sx(d), py_val(v)) for d, v in zip(dist, u_vals)])}"/>')

            parts.append(f'<text x="{margin_l - 6}" y="{p_top + 22}" text-anchor="end" fill="#94a3b8" font-size="10">{ymax:.1f}</text>')
            parts.append(f'<text x="{margin_l - 6}" y="{p_bot - 2}" text-anchor="end" fill="#94a3b8" font-size="10">{ymin:.1f}</text>')

        y_cursor += panel_height + panel_gap

    # Distance axis labels at bottom of stacked traces
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        s_tick = s_min + frac * s_span
        tx = sx(s_tick)
        parts.append(f'<text x="{tx:.1f}" y="{y_cursor - 6}" text-anchor="middle" fill="#94a3b8" font-size="11">{s_tick:.0f}m</text>')

    # Optional 2D Friction Circle (G-G Diagram)
    if include_gg:
        gg_top = y_cursor + 10
        cx = margin_l + plot_w / 2.0
        cy = gg_top + 115.0
        radius = 86.0
        env = trace_data.get("envelope") or {}
        gx_max = float(env.get("gx_max", 1.5))
        gy_max = float(env.get("gy_max", 1.6))
        g_scale = max(gx_max, gy_max, 1.5) * 1.15

        parts.append(f'<rect x="{margin_l}" y="{gg_top}" width="{plot_w}" height="220" fill="#1e293b" stroke="#334155" rx="4"/>')
        parts.append(f'<text x="{margin_l + 10}" y="{gg_top + 18}" fill="#cbd5e1" font-size="12" font-weight="600">Friction Circle (G-G Diagram) — Lateral G vs. Longitudinal G</text>')
        # Outer grip ellipse & crosshairs
        rx = (gy_max / g_scale) * radius
        ry = (gx_max / g_scale) * radius
        parts.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="none" stroke="#475569" stroke-dasharray="4,4"/>')
        parts.append(f'<line x1="{cx - radius:.1f}" y1="{cy:.1f}" x2="{cx + radius:.1f}" y2="{cy:.1f}" stroke="#475569"/>')
        parts.append(f'<line x1="{cx:.1f}" y1="{cy - radius:.1f}" x2="{cx:.1f}" y2="{cy + radius:.1f}" stroke="#475569"/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy - radius - 4:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">Accel (+G)</text>')
        parts.append(f'<text x="{cx:.1f}" y="{cy + radius + 12:.1f}" text-anchor="middle" fill="#94a3b8" font-size="10">Braking (-G)</text>')

        r_lat = series.get("ref_lat_g") or []
        r_lon = series.get("ref_lon_g") or []
        u_lat = series.get("user_lat_g") or []
        u_lon = series.get("user_lon_g") or []
        if r_lat and r_lon:
            r_pts = [(cx + (lat / g_scale) * radius, cy - (lon / g_scale) * radius) for lat, lon in zip(r_lat, r_lon)]
            parts.append(f'<polyline fill="none" stroke="#fb923c" stroke-width="1.8" stroke-dasharray="5,3" points="{_svg_polyline(r_pts)}"/>')
        if u_lat and u_lon:
            u_pts = [(cx + (lat / g_scale) * radius, cy - (lon / g_scale) * radius) for lat, lon in zip(u_lat, u_lon)]
            parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{_svg_polyline(u_pts)}"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_telemetry_dashboard_html(
    overlay_payload: Mapping[str, Any],
    title: str | None = None,
) -> str:
    """Render a self-contained, theme-aware interactive HTML Telemetry Overlay Dashboard.

    Designed for both Antigravity Generative UI (supports Tailwind via gstatic +
    semantic CSS tokens + `themechange` live sync) and standalone browser viewing.
    Overlays Your Lap (solid) on Benchmark Lap (dashed) across ALL available channels
    with synchronized hover crosshair, preset view tabs, corner selector, Friction
    Circle G-G diagram, and 2D Racing Line (when GPS data is present).
    """
    car = html.escape(str(overlay_payload.get("car", "Car")))
    track = html.escape(str(overlay_payload.get("track", "Track")))
    user_lap_id = html.escape(str(overlay_payload.get("user_lap_id", "Your Lap")))
    ref_lap_id = html.escape(str(overlay_payload.get("reference_lap_id", "Benchmark")))
    page_title = html.escape(title or f"{track} — {car} Telemetry Overlay (You vs. Benchmark)")

    corners_data = overlay_payload.get("corners_traces")
    if not corners_data:
        # Single trace payload directly passed
        corners_data = [overlay_payload]

    embedded_json = json.dumps(
        {
            "car": str(overlay_payload.get("car", "")),
            "track": str(overlay_payload.get("track", "")),
            "user_lap_id": str(overlay_payload.get("user_lap_id", "")),
            "reference_lap_id": str(overlay_payload.get("reference_lap_id", "")),
            "corners": corners_data,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{page_title}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    body {{
      background: var(--background, #0f172a);
      color: var(--foreground, #e2e8f0);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .surface-card {{
      background: var(--card, #1e293b);
      border: 1px solid var(--border, #334155);
    }}
    .muted-text {{
      color: var(--muted-foreground, #94a3b8);
    }}
    .tab-btn {{
      border: 1px solid var(--border, #334155);
      color: var(--muted-foreground, #94a3b8);
      transition: all 0.15s ease;
    }}
    .tab-btn.active {{
      background: var(--primary, #2563eb);
      color: var(--primary-foreground, #ffffff);
      border-color: var(--primary, #2563eb);
    }}
    .pill-btn {{
      border: 1px solid var(--border, #334155);
      color: var(--muted-foreground, #94a3b8);
    }}
    .pill-btn.active {{
      border-color: var(--chart-1, #38bdf8);
      color: var(--foreground, #f8fafc);
      background: rgba(56, 189, 248, 0.14);
    }}
  </style>
</head>
<body class="p-3 sm:p-4 m-0 antialiased">
  <div class="max-w-6xl mx-auto space-y-3 min-w-0">
    <!-- Top Header & Legend -->
    <div class="surface-card rounded-lg p-3 sm:p-4 flex flex-wrap items-center justify-between gap-3">
      <div class="min-w-0">
        <h1 class="text-base sm:text-lg font-semibold leading-tight">{page_title}</h1>
        <p class="text-xs muted-text mt-0.5">Lap <span class="font-mono">{user_lap_id}</span> overlaid on Benchmark <span class="font-mono">{ref_lap_id}</span></p>
      </div>
      <div class="flex flex-wrap items-center gap-4 text-xs">
        <span class="inline-flex items-center gap-1.5 font-medium">
          <span class="inline-block w-5 h-0.5 rounded" style="background: var(--chart-1, #38bdf8);"></span>
          Your Lap
        </span>
        <span class="inline-flex items-center gap-1.5 font-medium">
          <span class="inline-block w-5 border-t-2 border-dashed" style="border-color: var(--chart-2, #fb923c);"></span>
          Benchmark
        </span>
        <label class="inline-flex items-center gap-1.5 cursor-pointer select-none muted-text">
          <input id="toggleMarkers" type="checkbox" checked class="accent-[var(--primary)]" />
          Markers
        </label>
      </div>
    </div>

    <!-- Corner Selector & View Tabs -->
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div id="cornerSelector" class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap pb-1"></div>
      <div id="viewTabs" class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap pb-1">
        <button data-tab="overview" class="tab-btn active px-2.5 py-1 rounded text-xs font-medium">Core Traces</button>
        <button data-tab="pedals" class="tab-btn px-2.5 py-1 rounded text-xs font-medium">Pedals &amp; Braking</button>
        <button data-tab="steering" class="tab-btn px-2.5 py-1 rounded text-xs font-medium">Steering &amp; Balance</button>
        <button data-tab="grip" class="tab-btn px-2.5 py-1 rounded text-xs font-medium">Grip &amp; Friction Circle</button>
        <button data-tab="all" class="tab-btn px-2.5 py-1 rounded text-xs font-medium">All Channels</button>
      </div>
    </div>

    <!-- Custom Channel Toggles (shown on All Channels tab) -->
    <div id="channelToggles" class="hidden surface-card rounded-lg p-2.5 flex flex-wrap gap-1.5"></div>

    <!-- Live Hover Readout Strip -->
    <div id="hudStrip" class="surface-card rounded-lg px-3 py-2 text-xs font-mono tabular-nums flex flex-wrap items-center gap-x-4 gap-y-1">
      <span class="muted-text">Hover over any graph to compare Your Lap vs. Benchmark meter-by-meter.</span>
    </div>

    <!-- 2D Panels Container (Friction Circle + Racing Line when active) -->
    <div id="twoDPanels" class="hidden grid grid-cols-1 md:grid-cols-2 gap-3"></div>

    <!-- Stacked Distance-Aligned Overlay Traces -->
    <div id="chartsContainer" class="space-y-2.5"></div>
  </div>

  <script>
    const DATA = {embedded_json};

    const PRESETS = {{
      overview: ['time_delta', 'speed', 'pedals_combined', 'steering', 'combined_g'],
      pedals: ['brake', 'throttle', 'lon_g', 'gear', 'rpm', 'abs_active', 'clutch'],
      steering: ['steering', 'steering_rate', 'lat_g', 'yaw_rate', 'understeer_balance'],
      grip: ['combined_g', 'grip_utilization', 'speed_delta', 'lat_g', 'lon_g'],
    }};

    const SERIES_MAP = {{
      time_delta: {{ u: 'time_delta_s', r: null, unit: 's', dec: 3, zeroLine: true }},
      speed: {{ u: 'user_speed_kmh', r: 'ref_speed_kmh', unit: 'km/h', dec: 1 }},
      speed_delta: {{ u: 'speed_delta_kmh', r: null, unit: 'km/h', dec: 1, zeroLine: true }},
      pedals_combined: {{ combinedPedals: true, unit: '%', dec: 0 }},
      brake: {{ u: 'user_brake_pct', r: 'ref_brake_pct', unit: '%', dec: 0, minY: 0, maxY: 105 }},
      throttle: {{ u: 'user_throttle_pct', r: 'ref_throttle_pct', unit: '%', dec: 0, minY: 0, maxY: 105 }},
      steering: {{ u: 'user_steering_deg', r: 'ref_steering_deg', unit: '°', dec: 1, zeroLine: true }},
      steering_rate: {{ u: 'user_steering_rate_deg_s', r: 'ref_steering_rate_deg_s', unit: '°/s', dec: 0, zeroLine: true }},
      combined_g: {{ u: 'user_combined_g', r: 'ref_combined_g', unit: 'G', dec: 2, minY: 0 }},
      lat_g: {{ u: 'user_lat_g', r: 'ref_lat_g', unit: 'G', dec: 2, zeroLine: true }},
      lon_g: {{ u: 'user_lon_g', r: 'ref_lon_g', unit: 'G', dec: 2, zeroLine: true }},
      grip_utilization: {{ u: 'user_grip_utilization_pct', r: 'ref_grip_utilization_pct', unit: '%', dec: 0, minY: 0 }},
      understeer_balance: {{ u: 'user_understeer_balance', r: 'ref_understeer_balance', unit: '', dec: 2, minY: 0 }},
      gear: {{ u: 'user_gear', r: 'ref_gear', unit: '', dec: 0, step: true }},
      rpm: {{ u: 'user_rpm', r: 'ref_rpm', unit: 'rpm', dec: 0 }},
      abs_active: {{ u: 'user_abs_active', r: 'ref_abs_active', unit: '', dec: 0, step: true, minY: -0.1, maxY: 1.2 }},
      yaw_rate: {{ u: 'user_yaw_rate_deg_s', r: 'ref_yaw_rate_deg_s', unit: '°/s', dec: 1, zeroLine: true }},
      clutch: {{ u: 'user_clutch_pct', r: 'ref_clutch_pct', unit: '%', dec: 0, minY: 0, maxY: 105 }},
    }};

    let activeCornerIdx = 0;
    let activeTab = 'overview';
    let showMarkers = true;
    let customEnabled = new Set();
    let hoverIdx = null;
    let renderedCanvases = [];

    function getThemeColors() {{
      const cs = getComputedStyle(document.documentElement);
      const get = (name, fb) => (cs.getPropertyValue(name) || '').trim() || fb;
      const isLight = document.documentElement.classList.contains('light');
      return {{
        user: get('--chart-1', '#38bdf8'),
        ref: get('--chart-2', '#fb923c'),
        throttleUser: get('--success', '#22c55e'),
        throttleRef: '#86efac',
        brakeUser: get('--error', '#f43f5e'),
        brakeRef: '#fdba74',
        text: get('--foreground', isLight ? '#0f172a' : '#e2e8f0'),
        muted: get('--muted-foreground', isLight ? '#475569' : '#94a3b8'),
        grid: get('--border', isLight ? '#cbd5e1' : '#334155'),
        card: get('--card', isLight ? '#ffffff' : '#1e293b'),
      }};
    }}

    function currentCorner() {{
      return DATA.corners[activeCornerIdx] || DATA.corners[0];
    }}

    function initCustomSet() {{
      const c = currentCorner();
      customEnabled = new Set((c.available_graphs || []).map(g => g.key));
    }}

    function buildCornerSelector() {{
      const el = document.getElementById('cornerSelector');
      el.innerHTML = '';
      if (DATA.corners.length <= 1) {{
        const c = DATA.corners[0];
        el.innerHTML = `<span class="text-xs font-semibold px-2 py-1 surface-card rounded">${{c.corner_name}} (${{c.start_m}}m–${{c.end_m}}m)</span>`;
        return;
      }}
      DATA.corners.forEach((c, idx) => {{
        const btn = document.createElement('button');
        btn.className = `pill-btn px-2.5 py-1 rounded text-xs font-medium ${{idx === activeCornerIdx ? 'active' : ''}}`;
        btn.textContent = c.corner_name;
        btn.onclick = () => {{
          activeCornerIdx = idx;
          hoverIdx = null;
          initCustomSet();
          buildCornerSelector();
          renderAll();
        }};
        el.appendChild(btn);
      }});
    }}

    function getVisibleKeys() {{
      const c = currentCorner();
      const avail = (c.available_graphs || []).map(g => g.key);
      if (activeTab === 'all') {{
        return avail.filter(k => customEnabled.has(k));
      }}
      const preset = PRESETS[activeTab] || PRESETS.overview;
      const list = preset.filter(k => avail.includes(k));
      if (activeTab === 'grip') {{
        if (avail.includes('friction_circle')) list.unshift('friction_circle');
        if (avail.includes('racing_line')) list.push('racing_line');
      }}
      return list;
    }}

    function buildChannelToggles() {{
      const wrap = document.getElementById('channelToggles');
      if (activeTab !== 'all') {{
        wrap.classList.add('hidden');
        return;
      }}
      wrap.classList.remove('hidden');
      wrap.innerHTML = '';
      const c = currentCorner();
      (c.available_graphs || []).forEach(g => {{
        const btn = document.createElement('button');
        btn.className = `pill-btn px-2 py-1 rounded text-xs ${{customEnabled.has(g.key) ? 'active' : ''}}`;
        btn.textContent = g.title;
        btn.onclick = () => {{
          if (customEnabled.has(g.key)) customEnabled.delete(g.key);
          else customEnabled.add(g.key);
          buildChannelToggles();
          renderAll();
        }};
        wrap.appendChild(btn);
      }});
    }}

    function drawTracePanel(canvas, meta, corner) {{
      const ctx = canvas.getContext('2d');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(300, rect.width);
      const H = rect.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.scale(dpr, dpr);

      const colors = getThemeColors();
      const dist = corner.distance_m || [];
      const series = corner.series || {{}};
      const zones = corner.zones || {{}};
      const markers = corner.markers || {{}};
      const cfg = SERIES_MAP[meta.key] || {{}};

      const padL = 54, padR = 14, padT = 24, padB = 22;
      const pW = W - padL - padR;
      const pH = H - padT - padB;
      const sMin = dist[0] ?? 0, sMax = dist[dist.length - 1] ?? 1;
      const sSpan = Math.max(sMax - sMin, 1);
      const xOf = (s) => padL + ((s - sMin) / sSpan) * pW;

      ctx.clearRect(0, 0, W, H);
      ctx.strokeStyle = colors.grid;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, pW, pH);

      // Panel title
      ctx.fillStyle = colors.text;
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.fillText(meta.title, padL + 6, 15);

      // Zone shading
      if (meta.key === 'pedals_combined' || meta.key === 'brake') {{
        (zones.user_abs_ranges_m || []).forEach(([a, b]) => {{
          ctx.fillStyle = 'rgba(239, 68, 68, 0.18)';
          ctx.fillRect(xOf(a), padT, Math.max(2, xOf(b) - xOf(a)), pH);
        }});
      }}
      if (meta.key === 'pedals_combined') {{
        (zones.user_coasting_ranges_m || []).forEach(([a, b]) => {{
          ctx.fillStyle = 'rgba(234, 179, 8, 0.16)';
          ctx.fillRect(xOf(a), padT, Math.max(2, xOf(b) - xOf(a)), pH);
        }});
      }}
      if (meta.key === 'steering') {{
        (zones.user_countersteer_ranges_m || []).forEach(([a, b]) => {{
          ctx.fillStyle = 'rgba(244, 63, 94, 0.18)';
          ctx.fillRect(xOf(a), padT, Math.max(2, xOf(b) - xOf(a)), pH);
        }});
      }}

      // Determine Y bounds
      let yMin = cfg.minY ?? Infinity;
      let yMax = cfg.maxY ?? -Infinity;
      if (cfg.combinedPedals) {{
        yMin = 0; yMax = 105;
      }} else {{
        const arrU = series[cfg.u] || [];
        const arrR = cfg.r ? (series[cfg.r] || []) : [];
        for (const v of arrU) {{ if (v < yMin) yMin = v; if (v > yMax) yMax = v; }}
        for (const v of arrR) {{ if (v < yMin) yMin = v; if (v > yMax) yMax = v; }}
        if (!isFinite(yMin) || !isFinite(yMax)) {{ yMin = 0; yMax = 1; }}
        if (meta.key === 'time_delta' || meta.key === 'speed_delta') {{
          const b = Math.max(Math.abs(yMin), Math.abs(yMax), 0.05) * 1.12;
          yMin = -b; yMax = b;
        }} else if (Math.abs(yMax - yMin) < 1e-6) {{
          yMin -= 1; yMax += 1;
        }} else {{
          const pad = (yMax - yMin) * 0.1;
          if (cfg.minY === undefined) yMin -= pad;
          if (cfg.maxY === undefined) yMax += pad;
        }}
      }}
      const yOf = (v) => padT + pH - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * pH;

      // Grid lines & Y labels
      ctx.fillStyle = colors.muted;
      ctx.font = '11px ui-monospace, monospace';
      ctx.textAlign = 'right';
      [0, 0.5, 1].forEach(f => {{
        const val = yMin + f * (yMax - yMin);
        const yy = yOf(val);
        ctx.strokeStyle = colors.grid;
        ctx.globalAlpha = 0.45;
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + pW, yy); ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.fillText(val.toFixed(cfg.dec ?? 1), padL - 6, yy + 4);
      }});

      if (cfg.zeroLine && yMin < 0 && yMax > 0) {{
        const zy = yOf(0);
        ctx.save();
        ctx.strokeStyle = colors.muted;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(padL + pW, zy); ctx.stroke();
        ctx.restore();
      }}

      // Event markers
      if (showMarkers) {{
        const mkDefs = [
          ['ref_brake_onset_s_m', colors.ref, 'Ref Brk'],
          ['user_brake_onset_s_m', colors.user, 'Brk'],
          ['ref_apex_s_m', colors.ref, 'Ref Apex'],
          ['user_apex_s_m', colors.user, 'Apex'],
          ['ref_full_throttle_s_m', colors.ref, 'Ref WOT'],
          ['user_full_throttle_s_m', colors.user, 'WOT'],
        ];
        ctx.textAlign = 'left';
        ctx.font = '10px system-ui, sans-serif';
        mkDefs.forEach(([k, col, lbl]) => {{
          if (markers[k] !== undefined) {{
            const mx = xOf(markers[k]);
            ctx.save();
            ctx.strokeStyle = col;
            ctx.globalAlpha = 0.35;
            ctx.setLineDash([3, 3]);
            ctx.beginPath(); ctx.moveTo(mx, padT); ctx.lineTo(mx, padT + pH); ctx.stroke();
            ctx.restore();
            ctx.fillStyle = col;
            ctx.fillText(lbl, mx + 2, padT + 11);
          }}
        }});
      }}

      function plotLine(arr, strokeStyle, dashed, widthPx, step) {{
        if (!arr || !arr.length) return;
        ctx.save();
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = widthPx;
        if (dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        for (let i = 0; i < dist.length; i++) {{
          const xx = xOf(dist[i]);
          const yy = yOf(arr[i]);
          if (i === 0) ctx.moveTo(xx, yy);
          else {{
            if (step) ctx.lineTo(xx, yOf(arr[i - 1]));
            ctx.lineTo(xx, yy);
          }}
        }}
        ctx.stroke();
        ctx.restore();
      }}

      if (cfg.combinedPedals) {{
        plotLine(series.ref_throttle_pct, colors.throttleRef, true, 1.8, false);
        plotLine(series.user_throttle_pct, colors.throttleUser, false, 2.2, false);
        plotLine(series.ref_brake_pct, colors.brakeRef, true, 1.8, false);
        plotLine(series.user_brake_pct, colors.brakeUser, false, 2.2, false);
      }} else {{
        if (cfg.r) plotLine(series[cfg.r], colors.ref, true, 1.9, !!cfg.step);
        plotLine(series[cfg.u], colors.user, false, 2.3, !!cfg.step);
      }}

      // X axis distance ticks
      ctx.fillStyle = colors.muted;
      ctx.textAlign = 'center';
      ctx.font = '11px ui-monospace, monospace';
      [0, 0.25, 0.5, 0.75, 1].forEach(f => {{
        const sv = sMin + f * sSpan;
        ctx.fillText(`${{sv.toFixed(0)}}m`, xOf(sv), H - 5);
      }});

      // Synchronized hover crosshair
      if (hoverIdx !== null && hoverIdx >= 0 && hoverIdx < dist.length) {{
        const hx = xOf(dist[hoverIdx]);
        ctx.save();
        ctx.strokeStyle = colors.text;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + pH); ctx.stroke();
        ctx.restore();
      }}
    }}

    function drawFrictionCircle(canvas, corner) {{
      const ctx = canvas.getContext('2d');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(260, rect.width);
      const H = rect.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.scale(dpr, dpr);

      const colors = getThemeColors();
      const s = corner.series || {{}};
      const env = corner.envelope || {{ gx_max: 1.5, gy_max: 1.6 }};
      const gScale = Math.max(env.gx_max || 1.5, env.gy_max || 1.6, 1.5) * 1.18;
      const cx = W / 2, cy = H / 2 + 8;
      const rad = Math.min(W, H - 34) * 0.41;

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = colors.text;
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.fillText('Friction Circle (G-G Diagram)', 12, 18);

      // Reference ellipse & axes
      ctx.save();
      ctx.strokeStyle = colors.grid;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, ((env.gy_max || 1.6) / gScale) * rad, ((env.gx_max || 1.5) / gScale) * rad, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(cx - rad, cy); ctx.lineTo(cx + rad, cy);
      ctx.moveTo(cx, cy - rad); ctx.lineTo(cx, cy + rad);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = colors.muted;
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Accel (+G)', cx, cy - rad - 4);
      ctx.fillText('Braking (-G)', cx, cy + rad + 13);

      function drawPath(lat, lon, col, dashed, widthPx) {{
        if (!lat || !lon || !lat.length) return;
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = widthPx;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        for (let i = 0; i < lat.length; i++) {{
          const px = cx + (lat[i] / gScale) * rad;
          const py = cy - (lon[i] / gScale) * rad;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }}
        ctx.stroke();
        ctx.restore();
      }}
      drawPath(s.ref_lat_g, s.ref_lon_g, colors.ref, true, 1.9);
      drawPath(s.user_lat_g, s.user_lon_g, colors.user, false, 2.3);

      if (hoverIdx !== null && s.user_lat_g && s.user_lat_g[hoverIdx] !== undefined) {{
        const ux = cx + (s.user_lat_g[hoverIdx] / gScale) * rad;
        const uy = cy - (s.user_lon_g[hoverIdx] / gScale) * rad;
        ctx.fillStyle = colors.user;
        ctx.beginPath(); ctx.arc(ux, uy, 4.5, 0, Math.PI * 2); ctx.fill();
        if (s.ref_lat_g && s.ref_lat_g[hoverIdx] !== undefined) {{
          const rx = cx + (s.ref_lat_g[hoverIdx] / gScale) * rad;
          const ry = cy - (s.ref_lon_g[hoverIdx] / gScale) * rad;
          ctx.fillStyle = colors.ref;
          ctx.beginPath(); ctx.arc(rx, ry, 4.5, 0, Math.PI * 2); ctx.fill();
        }}
      }}
    }}

    function drawRacingLine(canvas, corner) {{
      const ctx = canvas.getContext('2d');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(260, rect.width);
      const H = rect.height;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.scale(dpr, dpr);

      const colors = getThemeColors();
      const s = corner.series || {{}};
      const ux = s.user_line_x_m || [], uy = s.user_line_y_m || [];
      const rx = s.ref_line_x_m || [], ry = s.ref_line_y_m || [];
      const allX = [...ux, ...rx], allY = [...uy, ...ry];
      if (!allX.length) return;
      const minX = Math.min(...allX), maxX = Math.max(...allX);
      const minY = Math.min(...allY), maxY = Math.max(...allY);
      const span = Math.max(maxX - minX, maxY - minY, 1);
      const pad = 28;
      const scale = Math.min(W - pad * 2, H - pad * 2 - 14) / span;
      const ox = (W - (maxX - minX) * scale) / 2;
      const oy = (H + 14 + (maxY - minY) * scale) / 2;
      const tx = (x) => ox + (x - minX) * scale;
      const ty = (y) => oy - (y - minY) * scale;

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = colors.text;
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.fillText('2D Racing Line Overlay (GPS)', 12, 18);

      function strokeLine(xs, ys, col, dashed, widthPx) {{
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = widthPx;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        for (let i = 0; i < xs.length; i++) {{
          if (i === 0) ctx.moveTo(tx(xs[i]), ty(ys[i]));
          else ctx.lineTo(tx(xs[i]), ty(ys[i]));
        }}
        ctx.stroke();
        ctx.restore();
      }}
      strokeLine(rx, ry, colors.ref, true, 2.0);
      strokeLine(ux, uy, colors.user, false, 2.4);
    }}

    function updateHud() {{
      const hud = document.getElementById('hudStrip');
      const c = currentCorner();
      const dist = c.distance_m || [];
      const s = c.series || {{}};
      if (hoverIdx === null || hoverIdx < 0 || hoverIdx >= dist.length) {{
        hud.innerHTML = '<span class="muted-text">Hover over any graph to inspect meter-by-meter Your Lap vs. Benchmark values.</span>';
        return;
      }}
      const i = hoverIdx;
      const parts = [
        `<span><strong>Dist:</strong> ${{dist[i].toFixed(0)}}m</span>`,
        `<span><strong>Time Δ:</strong> ${{s.time_delta_s[i] >= 0 ? '+' : ''}}${{s.time_delta_s[i].toFixed(3)}}s</span>`,
        `<span><strong>Speed:</strong> ${{s.user_speed_kmh[i].toFixed(1)}} vs ${{s.ref_speed_kmh[i].toFixed(1)}} km/h</span>`,
        `<span><strong>Brake:</strong> ${{s.user_brake_pct[i].toFixed(0)}}% vs ${{s.ref_brake_pct[i].toFixed(0)}}%</span>`,
        `<span><strong>Throttle:</strong> ${{s.user_throttle_pct[i].toFixed(0)}}% vs ${{s.ref_throttle_pct[i].toFixed(0)}}%</span>`,
        `<span><strong>Steer:</strong> ${{s.user_steering_deg[i].toFixed(1)}}° vs ${{s.ref_steering_deg[i].toFixed(1)}}°</span>`,
        `<span><strong>Grip:</strong> ${{s.user_combined_g[i].toFixed(2)}}G vs ${{s.ref_combined_g[i].toFixed(2)}}G</span>`,
      ];
      if (s.user_gear) {{
        parts.push(`<span><strong>Gear:</strong> ${{s.user_gear[i]}} vs ${{s.ref_gear[i]}}</span>`);
      }}
      hud.innerHTML = parts.join('');
    }}

    function redrawAllCanvases() {{
      const c = currentCorner();
      renderedCanvases.forEach(item => {{
        if (item.kind === 'trace') drawTracePanel(item.canvas, item.meta, c);
        else if (item.kind === 'gg') drawFrictionCircle(item.canvas, c);
        else if (item.kind === 'line') drawRacingLine(item.canvas, c);
      }});
      updateHud();
    }}

    function renderAll() {{
      const c = currentCorner();
      const visibleKeys = getVisibleKeys();
      const metaByKey = Object.fromEntries((c.available_graphs || []).map(g => [g.key, g]));
      const twoD = document.getElementById('twoDPanels');
      const container = document.getElementById('chartsContainer');
      twoD.innerHTML = '';
      container.innerHTML = '';
      renderedCanvases = [];

      const hasGG = visibleKeys.includes('friction_circle');
      const hasLine = visibleKeys.includes('racing_line');
      if (hasGG || hasLine) {{
        twoD.classList.remove('hidden');
        if (hasGG) {{
          const box = document.createElement('div');
          box.className = 'surface-card rounded-lg p-2';
          const cv = document.createElement('canvas');
          cv.className = 'w-full h-64 block';
          box.appendChild(cv);
          twoD.appendChild(box);
          renderedCanvases.push({{ kind: 'gg', canvas: cv }});
        }}
        if (hasLine) {{
          const box = document.createElement('div');
          box.className = 'surface-card rounded-lg p-2';
          const cv = document.createElement('canvas');
          cv.className = 'w-full h-64 block';
          box.appendChild(cv);
          twoD.appendChild(box);
          renderedCanvases.push({{ kind: 'line', canvas: cv }});
        }}
      }} else {{
        twoD.classList.add('hidden');
      }}

      visibleKeys.filter(k => k !== 'friction_circle' && k !== 'racing_line').forEach(k => {{
        const meta = metaByKey[k];
        if (!meta) return;
        const box = document.createElement('div');
        box.className = 'surface-card rounded-lg p-2';
        const cv = document.createElement('canvas');
        cv.className = 'w-full h-36 block cursor-crosshair';
        cv.onmousemove = (ev) => {{
          const r = cv.getBoundingClientRect();
          const padL = 54, padR = 14;
          const frac = Math.max(0, Math.min(1, (ev.clientX - r.left - padL) / Math.max(r.width - padL - padR, 1)));
          const dist = c.distance_m || [];
          hoverIdx = Math.round(frac * (dist.length - 1));
          redrawAllCanvases();
        }};
        cv.onmouseleave = () => {{
          hoverIdx = null;
          redrawAllCanvases();
        }};
        box.appendChild(cv);
        container.appendChild(box);
        renderedCanvases.push({{ kind: 'trace', canvas: cv, meta }});
      }});

      redrawAllCanvases();
    }}

    document.querySelectorAll('#viewTabs button').forEach(btn => {{
      btn.onclick = () => {{
        activeTab = btn.dataset.tab;
        document.querySelectorAll('#viewTabs button').forEach(b => b.classList.toggle('active', b === btn));
        buildChannelToggles();
        renderAll();
      }};
    }});

    document.getElementById('toggleMarkers').onchange = (ev) => {{
      showMarkers = ev.target.checked;
      redrawAllCanvases();
    }};

    window.addEventListener('resize', redrawAllCanvases);
    window.addEventListener('themechange', redrawAllCanvases);

    initCustomSet();
    buildCornerSelector();
    buildChannelToggles();
    renderAll();
  </script>
</body>
</html>
"""
