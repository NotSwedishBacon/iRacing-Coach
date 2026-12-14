"""Unified FastMCP Server exposing telemetry physics math, overlay visualization, and GitBook setup RAG tools.

Exposes `FastMCP("iracing-setup-engineer")` with:
1. `analyze_last_session(car: str = None, track: str = None, specific_corner: int = None) -> dict`
   - Automates lap resolution, 60 Hz CSV download, 1.0m spatial alignment, and mathematical analysis.
   - Returns structured You-vs-Benchmark Markdown tables, focus-corner overlaid traces across
     all available channels, and coaching diagnostics.
   - Decision Gate:
     * If driving faults are found (`technique_fault_isolated == True`), sets
       `allow_setup_adjustments: False` and returns only coaching diagnostics.
     * If driving is clean (`technique_fault_isolated == False`), queries the GitBook RAG
       and attaches setup adjustments (`allow_setup_adjustments: True`).
2. `get_telemetry_overlay(...) -> dict`
   - Extracts spatially-aligned You-vs-Benchmark telemetry traces across ALL available & derived
     channels (time delta, speed, speed delta, pedals, brake, throttle, steering, steering rate,
     combined G, friction circle G-G, lateral/longitudinal G, grip utilization, understeer balance,
     gear, RPM, ABS, yaw rate, clutch, and 2D racing line when GPS is present), plus optional
     SVG / self-contained interactive HTML overlay dashboard rendering.
3. `query_setup_guide(corner_phase: str, symptom: str, component: str = None) -> list`
   - Explicit RAG lookup tool for setup guidance.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import numpy as np

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore[no-redef]

from mcp_server.persona_prompts import (
    RACE_ENGINEER_SYSTEM_PROMPT,
    build_comparison_tables,
    format_coaching_brief,
)
from rag.vector_store import query_setup_advice
from telemetry.g61_client import Garage61Client
from telemetry.signal_math import align_laps_spatially, analyze_telemetry
from telemetry.visualizer import (
    extract_overlay_traces,
    render_multi_panel_svg,
    render_telemetry_dashboard_html,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("iracing-setup-engineer")


def _infer_clean_lap_balance_symptom(analysis: dict[str, Any]) -> tuple[str, str]:
    """Infer target (phase, symptom) for setup tuning when driver inputs are verified clean."""
    corners = analysis.get("corners") or []
    if not corners:
        return ("mid", "understeer")

    # Identify corner with largest speed deficit relative to reference
    slowest_corner = min(corners, key=lambda c: float(c.get("delta_v_min", 0.0)))
    scrub = float(slowest_corner.get("steering_scrub_delta_deg", 0.0))
    us_delta = float(slowest_corner.get("understeer_index_delta", 0.0))
    exit_steer = float(slowest_corner.get("user_exit_steering_at_50pct_throttle_deg", 0.0))

    if scrub > 4.0 or us_delta > 0.15:
        return ("mid", "understeer")
    if exit_steer > 15.0 or us_delta < -0.15:
        return ("exit", "oversteer")
    return ("entry", "understeer")


def _resolve_laps_for_comparison(
    g61: Garage61Client,
    car: str | None = None,
    track: str | None = None,
    user_lap_id: str | None = None,
    reference_lap_id: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve `(resolved_car, resolved_track, user_lap_id, ref_lap_id)` via Garage 61 API."""
    if user_lap_id and reference_lap_id:
        return (str(car or "gt3"), str(track or "track"), str(user_lap_id), str(reference_lap_id))

    user_lap_meta = g61.get_my_latest_lap(car_slug=car, track_slug=track)
    resolved_car = car or user_lap_meta.get("car_slug") or user_lap_meta.get("car") or "gt3"
    resolved_track = track or user_lap_meta.get("track_slug") or user_lap_meta.get("track") or "spa"
    team_id = user_lap_meta.get("team_id") or user_lap_meta.get("team")

    if isinstance(resolved_car, dict):
        resolved_car = resolved_car.get("slug") or resolved_car.get("id") or "gt3"
    if isinstance(resolved_track, dict):
        resolved_track = resolved_track.get("slug") or resolved_track.get("id") or "spa"

    resolved_user_id = str(user_lap_id or user_lap_meta["id"])
    if reference_lap_id:
        resolved_ref_id = str(reference_lap_id)
    else:
        ref_lap_meta = g61.get_fastest_comparison_lap(
            car_slug=str(resolved_car),
            track_slug=str(resolved_track),
            team_id=str(team_id) if team_id else None,
        )
        resolved_ref_id = str(ref_lap_meta["id"])

    return (str(resolved_car), str(resolved_track), resolved_user_id, resolved_ref_id)


def _select_focus_corner(math_report: dict[str, Any], specific_corner: int | None) -> dict[str, Any] | None:
    """Choose the primary corner for automatic trace extraction."""
    corners = math_report.get("corners") or []
    if not corners:
        return None
    if specific_corner is not None:
        for c in corners:
            if int(c.get("corner_number", -1)) == specific_corner:
                return c
    top_losses = math_report.get("top_time_loss_corners") or []
    if top_losses:
        top_num = top_losses[0].get("corner_number")
        for c in corners:
            if c.get("corner_number") == top_num:
                return c
    return corners[0]


@mcp.prompt(name="race_engineer_persona")
def get_race_engineer_persona() -> str:
    """Return the friendly, plain-English iRacing Driving Coach system prompt."""
    return RACE_ENGINEER_SYSTEM_PROMPT


@mcp.tool()
def analyze_last_session(
    car: str | None = None,
    track: str | None = None,
    specific_corner: int | None = None,
    symptom: str | None = None,
    corner_phase: str | None = None,
    include_traces: bool = True,
) -> dict[str, Any]:
    """Analyze the user's latest Garage61 session against the fastest reference lap.

    Automates lap resolution, 60 Hz CSV telemetry download, 1.0m spatial distance
    alignment, and deterministic NumPy/SciPy analysis. Returns ready-to-render
    "You vs. Benchmark" Markdown tables and spatially-aligned overlay traces for
    the focus corner (all available channels).

    Decision Gate:
    - If driver technique faults are isolated (`technique_fault_isolated == True`),
      sets `allow_setup_adjustments: False` and returns only coaching diagnostics.
    - If driving inputs are clean (`technique_fault_isolated == False`), queries the
      GitBook RAG and attaches targeted vehicle setup adjustments.
    """
    g61 = Garage61Client()
    resolved_car, resolved_track, user_lap_id, ref_lap_id = _resolve_laps_for_comparison(
        g61=g61,
        car=car,
        track=track,
    )

    user_df = g61.download_lap_csv(user_lap_id)
    ref_df = g61.download_lap_csv(ref_lap_id)

    math_report = analyze_telemetry(
        user_lap=user_df,
        ref_lap=ref_df,
        track_slug=str(resolved_track),
        specific_corner=specific_corner,
    )

    technique_fault_isolated = bool(math_report["technique_fault_isolated"])
    allow_setup_adjustments = not technique_fault_isolated

    setup_recommendations: list[dict[str, Any]] = []
    if allow_setup_adjustments:
        inferred_phase, inferred_symptom = _infer_clean_lap_balance_symptom(math_report)
        target_phase = (corner_phase or inferred_phase).lower().strip()
        target_symptom = (symptom or inferred_symptom).lower().strip()
        query_text = f"Fix {target_Phase_label(target_phase)} {target_symptom} car setup adjustment"
        setup_recommendations = query_setup_advice(
            query=query_text,
            phase=target_phase,
            symptom=target_symptom,
            top_k=3,
        )

    focus_corner_traces: dict[str, Any] | None = None
    available_graph_channels: list[str] = []
    if include_traces:
        u_aligned, r_aligned = align_laps_spatially(user_df, ref_df, step_m=1.0)
        gx_max = float(max(np.percentile(np.abs(r_aligned["lon_accel_g"]), 98), 1.0))
        gy_max = float(max(np.percentile(np.abs(r_aligned["lat_accel_g"]), 98), 1.0))
        focus_corner = _select_focus_corner(math_report, specific_corner)
        if focus_corner is not None:
            focus_corner_traces = extract_overlay_traces(
                user_aligned=u_aligned,
                ref_aligned=r_aligned,
                start_m=float(focus_corner["start_m"]),
                end_m=float(focus_corner["end_m"]),
                corner_name=str(focus_corner.get("corner_name", "Corner 1")),
                corner_number=int(focus_corner["corner_number"]),
                corner_metrics=focus_corner,
                gx_max=gx_max,
                gy_max=gy_max,
                max_points=120,
            )
            available_graph_channels = [g["key"] for g in focus_corner_traces.get("available_graphs", [])]

    payload: dict[str, Any] = {
        "car": str(resolved_car),
        "track": str(resolved_track),
        "specific_corner": specific_corner,
        "user_lap_id": user_lap_id,
        "reference_lap_id": ref_lap_id,
        "technique_fault_isolated": technique_fault_isolated,
        "allow_setup_adjustments": allow_setup_adjustments,
        "flaws": math_report["flaws"],
        "corners": math_report["corners"],
        "summary_deltas": math_report["summary_deltas"],
        "top_time_loss_corners": math_report.get("top_time_loss_corners", []),
        "setup_recommendations": setup_recommendations,
        "available_graph_channels": available_graph_channels,
        "focus_corner_traces": focus_corner_traces,
        "persona_system_prompt": RACE_ENGINEER_SYSTEM_PROMPT,
    }
    payload["comparison_tables"] = build_comparison_tables(payload)
    payload["coaching_diagnostics"] = format_coaching_brief(payload)
    return payload


@mcp.tool()
def get_telemetry_overlay(
    car: str | None = None,
    track: str | None = None,
    specific_corner: int | None = None,
    start_m: float | None = None,
    end_m: float | None = None,
    user_lap_id: str | None = None,
    reference_lap_id: str | None = None,
    channels: list[str] | None = None,
    max_corners: int = 1,
    max_points: int = 160,
    include_svg: bool = False,
    include_html: bool = False,
    output_html_path: str | None = None,
) -> dict[str, Any]:
    """Extract spatially-aligned 'Your Lap vs. Benchmark' overlay traces targeted to the highlighted problem corner/section.

    By default, graphs ONLY the specific problem corner (`specific_corner`, a custom
    `[start_m, end_m]` section, or the #1 problem/time-loss corner) — never the whole lap.

    Covers up to 20 telemetry & physics overlays (when present in the CSV):
    - Pace & Time: `time_delta`, `speed`, `speed_delta`
    - Pedals & Braking: `pedals_combined`, `brake`, `throttle`, `lon_g`, `clutch`
    - Steering & Balance: `steering`, `steering_rate`, `lat_g`, `yaw_rate`, `understeer_balance`
    - Grip & Line: `combined_g`, `friction_circle` (2D G-G diagram), `grip_utilization`, `racing_line` (2D GPS)
    - Drivetrain & Assists: `gear`, `rpm`, `abs_active`
    """
    g61 = Garage61Client()
    resolved_car, resolved_track, resolved_user_id, resolved_ref_id = _resolve_laps_for_comparison(
        g61=g61,
        car=car,
        track=track,
        user_lap_id=user_lap_id,
        reference_lap_id=reference_lap_id,
    )

    user_df = g61.download_lap_csv(resolved_user_id)
    ref_df = g61.download_lap_csv(resolved_ref_id)

    u_aligned, r_aligned = align_laps_spatially(user_df, ref_df, step_m=1.0)
    gx_max = float(max(np.percentile(np.abs(r_aligned["lon_accel_g"]), 98), 1.0))
    gy_max = float(max(np.percentile(np.abs(r_aligned["lat_accel_g"]), 98), 1.0))

    math_report = analyze_telemetry(
        user_lap=user_df,
        ref_lap=ref_df,
        track_slug=str(resolved_track),
        specific_corner=specific_corner,
    )

    corners = math_report.get("corners") or []
    top_losses = math_report.get("top_time_loss_corners") or []

    corners_traces: list[dict[str, Any]] = []
    if start_m is not None and end_m is not None and float(end_m) > float(start_m):
        corners_traces.append(
            extract_overlay_traces(
                user_aligned=u_aligned,
                ref_aligned=r_aligned,
                start_m=float(start_m),
                end_m=float(end_m),
                corner_name=f"Section {float(start_m):.0f}m–{float(end_m):.0f}m",
                corner_number=specific_corner,
                corner_metrics=_select_focus_corner(math_report, specific_corner),
                gx_max=gx_max,
                gy_max=gy_max,
                max_points=max(20, min(int(max_points), 500)),
                requested_channels=channels,
            )
        )
    else:
        # Target only the specific corner or top problem corner(s), never the whole lap
        selected_corners: list[dict[str, Any]] = []
        limit = max(1, min(int(max_corners), 3))
        if specific_corner is not None:
            focus = _select_focus_corner(math_report, specific_corner)
            if focus is not None:
                selected_corners = [focus]
        else:
            # Prefer corners with isolated technique flaws, ordered by time loss
            by_num = {int(c["corner_number"]): c for c in corners if "corner_number" in c}
            flawed_nums = [int(c["corner_number"]) for c in corners if c.get("technique_fault_isolated") and "corner_number" in c]
            top_nums = [int(t["corner_number"]) for t in top_losses if "corner_number" in t]
            for num in top_nums:
                if num in by_num and (not flawed_nums or num in flawed_nums):
                    selected_corners.append(by_num[num])
                if len(selected_corners) >= limit:
                    break
            if not selected_corners:
                focus = _select_focus_corner(math_report, None)
                if focus is not None:
                    selected_corners = [focus]

        for corner in selected_corners[:limit]:
            corners_traces.append(
                extract_overlay_traces(
                    user_aligned=u_aligned,
                    ref_aligned=r_aligned,
                    start_m=float(corner["start_m"]),
                    end_m=float(corner["end_m"]),
                    corner_name=str(corner.get("corner_name", f"Corner {corner.get('corner_number', '?')}")),
                    corner_number=int(corner["corner_number"]),
                    corner_metrics=corner,
                    gx_max=gx_max,
                    gy_max=gy_max,
                    max_points=max(20, min(int(max_points), 500)),
                    requested_channels=channels,
                )
            )

    primary_trace = corners_traces[0] if corners_traces else extract_overlay_traces(
        user_aligned=u_aligned,
        ref_aligned=r_aligned,
        gx_max=gx_max,
        gy_max=gy_max,
        max_points=max(20, min(int(max_points), 500)),
        requested_channels=channels,
    )

    overlay_payload: dict[str, Any] = {
        "car": resolved_car,
        "track": resolved_track,
        "specific_corner": specific_corner,
        "user_lap_id": resolved_user_id,
        "reference_lap_id": resolved_ref_id,
        "available_graphs": primary_trace.get("available_graphs", []),
        "corners_traces": corners_traces,
        "comparison_tables": build_comparison_tables(math_report),
    }

    if include_svg:
        overlay_payload["svg_markup"] = render_multi_panel_svg(
            primary_trace,
            graphs=channels if channels and "all" not in {c.lower() for c in channels} else None,
        )

    if include_html or output_html_path:
        dashboard_html = render_telemetry_dashboard_html(overlay_payload)
        if output_html_path:
            out_path = Path(output_html_path).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(dashboard_html, encoding="utf-8")
            overlay_payload["output_html_path"] = str(out_path)
        if include_html:
            overlay_payload["dashboard_html"] = dashboard_html

    return overlay_payload


def target_Phase_label(phase: str) -> str:
    if phase == "mid":
        return "mid-corner"
    if phase in ("entry", "exit"):
        return f"corner {phase}"
    return phase


@mcp.tool()
def query_setup_guide(
    corner_phase: str,
    symptom: str,
    component: str | None = None,
) -> list[dict[str, Any]]:
    """Explicit RAG lookup tool for iRacing vehicle setup guidance from the GitBook knowledge base.

    Args:
        corner_phase: Corner phase ("entry", "mid", "exit", or "general").
        symptom: Handling symptom ("understeer", "oversteer", "tire_wear", "bottoming", or "general").
        component: Optional component filter ("arb", "springs", "dampers_low", "dampers_fast",
                   "diff", "camber_toe", "brake_bias", "aero_rake").
    """
    comp_clause = f" using {component}" if component else ""
    query_str = f"How to fix {corner_phase} {symptom}{comp_clause} in iRacing car setup"
    return query_setup_advice(
        query=query_str,
        phase=corner_phase,
        symptom=symptom,
        component=component,
        top_k=3,
    )


# =============================================================================
# Garage 61 API v1 MCP Tools (16 Core Driving Data, Content, User & Team Endpoints)
# =============================================================================


# 1. GET /car-groups (operationId: findCarGroups)
@mcp.tool()
def g61_find_car_groups() -> dict[str, Any] | list[Any]:
    """Available car groups (`GET /car-groups`, operationId: `findCarGroups`)."""
    return Garage61Client().find_car_groups()


# 2. GET /cars (operationId: findCars)
@mcp.tool()
def g61_find_cars() -> dict[str, Any] | list[Any]:
    """Available cars (`GET /cars`, operationId: `findCars`)."""
    return Garage61Client().find_cars()


# 3. GET /events (operationId: findEvents)
@mcp.tool()
def g61_find_events(
    platform: str | None = None,
    platform_event: str | None = None,
    after: str | None = None,
    before: str | None = None,
    car: int | None = None,
    track: int | None = None,
    user: str | None = None,
    team: str | None = None,
    limit: int | None = None,
    offset: int | None = None,
) -> dict[str, Any] | list[Any]:
    """Find events (`GET /events`, operationId: `findEvents`)."""
    return Garage61Client().find_events(
        platform=platform,
        platform_event=platform_event,
        after=after,
        before=before,
        car=car,
        track=track,
        user=user,
        team=team,
        limit=limit,
        offset=offset,
    )


# 4. GET /events/{id} (operationId: getEvent)
@mcp.tool()
def g61_get_event(id: str) -> dict[str, Any] | list[Any]:
    """Get event details (`GET /events/{id}`, operationId: `getEvent`)."""
    return Garage61Client().get_event(id=id)


# 5. GET /laps (operationId: findLaps)
@mcp.tool()
def g61_find_laps(
    tracks: list[int] | str | int | None = None,
    cars: list[int] | str | int | None = None,
    seasons: list[int] | str | int | None = None,
    drivers: list[str] | str | None = None,
    teams: list[str] | str | None = None,
    extra_drivers: list[str] | str | None = None,
    age: int | None = None,
    after: str | None = None,
    session_types: list[int] | str | int | None = None,
    session_setup_types: list[int] | str | int | None = None,
    see_telemetry: bool | None = None,
    see_ghost_lap: bool | None = None,
    see_setup: bool | None = None,
    lap_types: list[int] | str | int | None = None,
    push_to_pass: bool | None = None,
    event: str | None = None,
    unclean: bool | None = None,
    min_weight_penalty: float | None = None,
    max_weight_penalty: float | None = None,
    min_power_adjust: float | None = None,
    max_power_adjust: float | None = None,
    min_rating: int | None = None,
    max_rating: int | None = None,
    min_fuel: float | None = None,
    max_fuel: float | None = None,
    min_fuel_used: float | None = None,
    max_fuel_used: float | None = None,
    min_lap_time: float | None = None,
    max_lap_time: float | None = None,
    min_conditions_track_usage: int | None = None,
    max_conditions_track_usage: int | None = None,
    min_conditions_track_wetness: int | None = None,
    max_conditions_track_wetness: int | None = None,
    min_conditions_track_temp: float | None = None,
    max_conditions_track_temp: float | None = None,
    min_conditions_air_temp: float | None = None,
    max_conditions_air_temp: float | None = None,
    min_conditions_wind_vel: float | None = None,
    max_conditions_wind_vel: float | None = None,
    min_conditions_relative_humidity: float | None = None,
    max_conditions_relative_humidity: float | None = None,
    min_conditions_fog_level: float | None = None,
    max_conditions_fog_level: float | None = None,
    min_conditions_precipitation: float | None = None,
    max_conditions_precipitation: float | None = None,
    min_conditions_cloud: int | None = None,
    max_conditions_cloud: int | None = None,
    conditions_wind_dir: list[int] | str | int | None = None,
    round_units: str | None = None,
    group: str | None = None,
    limit: int | None = None,
    offset: int | None = None,
) -> dict[str, Any] | list[Any]:
    """Find laps and lap records (`GET /laps`, operationId: `findLaps`)."""
    return Garage61Client().find_laps(
        tracks=tracks,
        cars=cars,
        seasons=seasons,
        drivers=drivers,
        teams=teams,
        extra_drivers=extra_drivers,
        age=age,
        after=after,
        session_types=session_types,
        session_setup_types=session_setup_types,
        see_telemetry=see_telemetry,
        see_ghost_lap=see_ghost_lap,
        see_setup=see_setup,
        lap_types=lap_types,
        push_to_pass=push_to_pass,
        event=event,
        unclean=unclean,
        min_weight_penalty=min_weight_penalty,
        max_weight_penalty=max_weight_penalty,
        min_power_adjust=min_power_adjust,
        max_power_adjust=max_power_adjust,
        min_rating=min_rating,
        max_rating=max_rating,
        min_fuel=min_fuel,
        max_fuel=max_fuel,
        min_fuel_used=min_fuel_used,
        max_fuel_used=max_fuel_used,
        min_lap_time=min_lap_time,
        max_lap_time=max_lap_time,
        min_conditions_track_usage=min_conditions_track_usage,
        max_conditions_track_usage=max_conditions_track_usage,
        min_conditions_track_wetness=min_conditions_track_wetness,
        max_conditions_track_wetness=max_conditions_track_wetness,
        min_conditions_track_temp=min_conditions_track_temp,
        max_conditions_track_temp=max_conditions_track_temp,
        min_conditions_air_temp=min_conditions_air_temp,
        max_conditions_air_temp=max_conditions_air_temp,
        min_conditions_wind_vel=min_conditions_wind_vel,
        max_conditions_wind_vel=max_conditions_wind_vel,
        min_conditions_relative_humidity=min_conditions_relative_humidity,
        max_conditions_relative_humidity=max_conditions_relative_humidity,
        min_conditions_fog_level=min_conditions_fog_level,
        max_conditions_fog_level=max_conditions_fog_level,
        min_conditions_precipitation=min_conditions_precipitation,
        max_conditions_precipitation=max_conditions_precipitation,
        min_conditions_cloud=min_conditions_cloud,
        max_conditions_cloud=max_conditions_cloud,
        conditions_wind_dir=conditions_wind_dir,
        round_units=round_units,
        group=group,
        limit=limit,
        offset=offset,
    )


# 6. GET /laps/{id} (operationId: getLap)
@mcp.tool()
def g61_get_lap(id: str) -> dict[str, Any] | list[Any]:
    """Get information about a specific lap (`GET /laps/{id}`, operationId: `getLap`)."""
    return Garage61Client().get_lap(id=id)


# 7. GET /laps/{id}/csv (operationId: getLapCSV)
@mcp.tool()
def g61_get_lap_csv(id: str) -> str:
    """Export the telemetry for a lap as a CSV file (`GET /laps/{id}/csv`, operationId: `getLapCSV`)."""
    return Garage61Client().get_lap_csv(id=id)


# 8. GET /laps/{id}/ghost.bin (operationId: getLapGhost)
@mcp.tool()
def g61_get_lap_ghost(id: str) -> dict[str, Any]:
    """Download the ghost lap file for a lap (`GET /laps/{id}/ghost.bin`, operationId: `getLapGhost`)."""
    raw = Garage61Client().get_lap_ghost(id=id)
    return {
        "lap_id": id,
        "content_type": "application/octet-stream",
        "size_bytes": len(raw),
        "data_base64": base64.b64encode(raw).decode("ascii"),
    }


# 9. GET /me (operationId: me)
@mcp.tool()
def g61_get_me() -> dict[str, Any] | list[Any]:
    """Information about the currently authenticated user (`GET /me`, operationId: `me`)."""
    return Garage61Client().get_me()


# 10. GET /me/accounts (operationId: getAccounts)
@mcp.tool()
def g61_get_accounts(rating_history: bool | None = None) -> dict[str, Any] | list[Any]:
    """Get linked accounts for the current user (`GET /me/accounts`, operationId: `getAccounts`)."""
    return Garage61Client().get_accounts(rating_history=rating_history)


# 11. GET /me/statistics (operationId: getStatistics)
@mcp.tool()
def g61_get_statistics(
    start: str | None = None,
    end: str | None = None,
    cars: list[int] | str | int | None = None,
    tracks: list[int] | str | int | None = None,
) -> dict[str, Any] | list[Any]:
    """Get personal driving statistics (`GET /me/statistics`, operationId: `getStatistics`)."""
    return Garage61Client().get_statistics(
        start=start,
        end=end,
        cars=cars,
        tracks=tracks,
    )


# 12. GET /platforms (operationId: findPlatforms)
@mcp.tool()
def g61_find_platforms() -> dict[str, Any] | list[Any]:
    """Available platforms (`GET /platforms`, operationId: `findPlatforms`)."""
    return Garage61Client().find_platforms()


# 13. GET /teams (operationId: findTeams)
@mcp.tool()
def g61_find_teams() -> dict[str, Any] | list[Any]:
    """Joined teams (`GET /teams`, operationId: `findTeams`)."""
    return Garage61Client().find_teams()


# 14. GET /teams/{id} (operationId: getTeam)
@mcp.tool()
def g61_get_team(id: str) -> dict[str, Any] | list[Any]:
    """Get information about a specific team (`GET /teams/{id}`, operationId: `getTeam`)."""
    return Garage61Client().get_team(id=id)


# 15. GET /teams/{team}/statistics (operationId: getTeamStatistics)
@mcp.tool()
def g61_get_team_statistics(
    team: str,
    start: str | None = None,
    end: str | None = None,
    cars: list[int] | str | int | None = None,
    tracks: list[int] | str | int | None = None,
) -> dict[str, Any] | list[Any]:
    """Get team driving statistics (`GET /teams/{team}/statistics`, operationId: `getTeamStatistics`)."""
    return Garage61Client().get_team_statistics(
        team=team,
        start=start,
        end=end,
        cars=cars,
        tracks=tracks,
    )


# 16. GET /tracks (operationId: findTracks)
@mcp.tool()
def g61_find_tracks() -> dict[str, Any] | list[Any]:
    """Available tracks (`GET /tracks`, operationId: `findTracks`)."""
    return Garage61Client().find_tracks()


def main() -> None:
    """Entrypoint for running the FastMCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()

