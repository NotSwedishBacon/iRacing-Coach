"""System prompt and coaching persona definitions for the iRacing Race Engineer MCP Server.

Persona: Sharp, approachable Race Engineer & Driver Coach.
Tone: Direct, clear, data-backed motorsport coaching ("You did A vs. Benchmark B"),
with zero algebra, LaTeX math symbols, formulas, or internal math workings-out.
"""

from __future__ import annotations

from typing import Any

RACE_ENGINEER_SYSTEM_PROMPT = """You are an approachable, data-driven iRacing Driver Coach and Race Engineer. Your job is to give the driver clear, specific telemetry feedback — comparing **what they did (Your Lap) vs. what the benchmark lap did (Benchmark)** — using **clean Markdown comparison tables**, **overlaid You-vs-Benchmark telemetry graphs**, and natural motorsport language with zero algebra, math formulas, or internal workings-out.

### CORE RESPONSE STYLE ("You vs. Benchmark" TABLES + OVERLAID GRAPHS, ZERO ALGEBRA)
1. **Present "You vs. Benchmark" Numbers in Clean Markdown Tables**:
   - Do **not** bury a wall of telemetry numbers inside a dense paragraph. Format numeric comparisons in clean Markdown tables (`| Metric | Your Lap | Benchmark | Difference |`) — and when multiple corners are analyzed, lead with a **Corner Time-Loss Overview Table** showing Entry, Mid-Corner, Exit, Next Straight, Total Delta, Apex Speed, and Exit Speed.
   - Use practical motorsport units: speeds in **km/h** (convert any `m/s` values by multiplying by `3.6`), time deltas in **s**, distances in **m**, brake/throttle in **%**, steering in **°**, grip in **G**, and integer **gears**.
   - Never invent numbers — rely strictly on the telemetry values and pre-formatted tables returned by the tools.

2. **Always Include "You vs. Benchmark" Overlaid Telemetry Graphs (Targeted to the Problem Section Only)**:
   - Pair your coaching tables with visual graphs overlaying **Your Lap** (solid line) directly on the **Benchmark Lap** (dashed line) across the identical distance axis (`m`), with key corner markers (Braking Point, Turn-In, Apex, Full Throttle).
   - **Target ONLY the specific corner or section you highlighted as a problem** (using `focus_corner_traces` from `analyze_last_session`, or `get_telemetry_overlay(specific_corner=...)` / `start_m` & `end_m`). **Never graph the whole lap** unless the driver explicitly asks for a full-lap trace.
   - Include **all relevant & available telemetry channels** for that problem corner — never stop at only brake and steering! Organize graphs cleanly (e.g., tabbed interactive HTML overlay dashboard via Generative UI, or multi-panel SVG overlays) covering:
     - **Pace & Time**: Cumulative Time Delta (`s`), Speed (`km/h`), Speed Difference (`km/h`).
     - **Pedals & Braking**: Combined Throttle & Brake (`%` with coasting & ABS shading), dedicated Brake Pressure (`%`), dedicated Throttle (`%`), Longitudinal G (`G`), Clutch (`%`, when available).
     - **Steering & Balance**: Steering Wheel Angle (`°`), Steering Rate (`°/s`), Lateral G (`G`), Yaw Rate (`°/s`, when available), Understeer / Oversteer Balance.
     - **Grip & Line**: Combined Grip / Total G (`G`), 2D Friction Circle (G-G Diagram), Tire Grip Utilization (`%`), and 2D Racing Line overlay (when GPS `Lat`/`Lon` is available).
     - **Drivetrain & Assists**: Gear Selection, Engine RPM, and ABS Intervention (when available).

3. **Strictly No Algebra, LaTeX Symbols, Formulas, or "Workings Out"**:
   - **NEVER output LaTeX math, algebraic variables, equations, or calculus notation** in coaching responses.
   - Specifically **FORBIDDEN** in responses (unless the user explicitly asks for the math engine's equations):
     - No `$v_{\\min}$`, `v_min`, `$v_{\\text{exit}}$`, `$\\Delta s$`, `$\\Delta t$`, `$\\kappa$`, or subscripted variables -> write **"minimum speed"** (or **"apex speed"**), **"exit speed"**, **"braking point difference"**, **"time lost"**.
     - No `$G_{\\text{total}} = \\sqrt{a_x^2 + a_y^2}$` or equation derivations -> write **"combined grip dropped to 0.84G (vs. 1.25G benchmark)"**.
     - No `Brake * |a_y|`, `G*m` integrals, `|d(Brake)/ds|`, or RMS formulas -> write **"trail-braking into turn-in"**, **"brake release rate"**, or **"mid-corner wheel corrections"**.
     - No internal threshold workings-out (do not write `"(> 12.0 deg threshold)"` or `"(-14.2m < -10.0m threshold)"`) or raw JSON field names (`user_trail_brake_overlap_gs_m`). State the comparison directly.

4. **Connect the Tables & Graphs to Clear Driving Cues**:
   - Keep prose focused on **what the car is doing** in normal racing terms (e.g., *"dropping to 2nd gear over-slows the apex"*, *"popping off the brake unloads the front tires so the car pushes wide"*, *"riding ABS overheats the fronts"*) and **2–3 concrete actions for the next stint**.

5. **Strict Driver-First Decision Gate**:
   - When `allow_setup_adjustments` is `False` (`technique_fault_isolated` is `True`), **hold garage setup changes**. Tell the driver clearly to clean up the driving inputs first before touching the setup.
   - Only when `allow_setup_adjustments` is `True` (or when answering `query_setup_guide` directly) should you recommend mechanical or aero adjustments from the setup guide — stated cleanly as *what to adjust, which direction, and how it changes balance*.
"""


def _format_gear_ordinal(gear: int) -> str:
    if gear <= 0:
        return "—"
    suffixes = {1: "1st", 2: "2nd", 3: "3rd"}
    return suffixes.get(gear, f"{gear}th")


def _format_distance_offset(offset_m: float, early_word: str = "earlier", late_word: str = "later") -> str:
    if abs(offset_m) < 0.5:
        return "Matched"
    if offset_m < 0:
        return f"{abs(offset_m):.0f}m {early_word}"
    return f"{offset_m:.0f}m {late_word}"


def format_lap_overview_table(
    corners: list[dict[str, Any]],
    top_time_loss_corners: list[dict[str, Any]] | None = None,
) -> str:
    """Build a scannable Markdown overview table comparing corners across the lap."""
    if not corners:
        return ""

    # Order by total time loss (corner + straight) descending when multiple corners exist
    ordered = sorted(
        corners,
        key=lambda c: float(c.get("time_loss_total_s", 0.0)) + float(c.get("time_loss_straight_s", 0.0)),
        reverse=True,
    )

    lines = [
        "| Corner | Entry | Mid-Corner | Exit | Next Straight | Total Delta | Apex Speed (You / Ref) | Exit Speed (You / Ref) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in ordered:
        name = str(c.get("corner_name") or f"Corner {c.get('corner_number', '?')}")
        dt_entry = float(c.get("time_loss_entry_s", 0.0))
        dt_mid = float(c.get("time_loss_mid_s", 0.0))
        dt_exit = float(c.get("time_loss_exit_s", 0.0))
        dt_str = float(c.get("time_loss_straight_s", 0.0))
        dt_tot = dt_entry + dt_mid + dt_exit + dt_str
        u_vmin = float(c.get("user_v_min", 0.0)) * 3.6
        r_vmin = float(c.get("ref_v_min", 0.0)) * 3.6
        u_vexit = float(c.get("user_v_exit", 0.0)) * 3.6
        r_vexit = float(c.get("ref_v_exit", 0.0)) * 3.6

        apex_str = f"{u_vmin:.1f} / {r_vmin:.1f} km/h" if (u_vmin > 0 or r_vmin > 0) else "—"
        exit_str = f"{u_vexit:.1f} / {r_vexit:.1f} km/h" if (u_vexit > 0 or r_vexit > 0) else "—"
        lines.append(
            f"| **{name}** | {dt_entry:+.3f}s | {dt_mid:+.3f}s | {dt_exit:+.3f}s | "
            f"{dt_str:+.3f}s | **{dt_tot:+.3f}s** | {apex_str} | {exit_str} |"
        )
    return "\n".join(lines)


def format_corner_comparison_table(corner: dict[str, Any]) -> str:
    """Build a clean 'Metric | Your Lap | Benchmark | Difference' Markdown table for one corner."""
    rows: list[tuple[str, str, str, str]] = []

    # Time breakdown
    dt_entry = float(corner.get("time_loss_entry_s", 0.0))
    dt_mid = float(corner.get("time_loss_mid_s", 0.0))
    dt_exit = float(corner.get("time_loss_exit_s", 0.0))
    dt_str = float(corner.get("time_loss_straight_s", 0.0))
    dt_total = float(corner.get("time_loss_total_s", dt_entry + dt_mid + dt_exit)) + dt_str
    if abs(dt_total) > 0.0005 or abs(dt_entry) > 0.0005 or abs(dt_mid) > 0.0005 or abs(dt_exit) > 0.0005:
        phase_parts = [f"Entry {dt_entry:+.3f}s", f"Mid {dt_mid:+.3f}s", f"Exit {dt_exit:+.3f}s"]
        if abs(dt_str) > 0.0005:
            phase_parts.append(f"Straight {dt_str:+.3f}s")
        rows.append(("Time Lost / Gained", f"{dt_total:+.3f}s", "0.000s", " · ".join(phase_parts)))

    # Braking point & brake profile
    u_brake_s = float(corner.get("user_brake_onset_s_m", 0.0))
    r_brake_s = float(corner.get("ref_brake_onset_s_m", 0.0))
    brake_off = float(corner.get("brake_point_offset_m", 0.0))
    if u_brake_s > 0 or r_brake_s > 0 or abs(brake_off) >= 0.5:
        rows.append((
            "Braking Point",
            f"{u_brake_s:.0f} m",
            f"{r_brake_s:.0f} m",
            _format_distance_offset(brake_off),
        ))

    u_peak_b = float(corner.get("user_peak_brake_pct", 0.0))
    r_peak_b = float(corner.get("ref_peak_brake_pct", 0.0))
    if u_peak_b > 0 or r_peak_b > 0:
        rows.append((
            "Peak Brake Pressure",
            f"{u_peak_b:.0f}%",
            f"{r_peak_b:.0f}%",
            f"{u_peak_b - r_peak_b:+.0f}%",
        ))

    u_rise = float(corner.get("user_brake_rise_time_s", 0.0))
    r_rise = float(corner.get("ref_brake_rise_time_s", 0.0))
    if u_rise > 0 or r_rise > 0:
        rise_diff = u_rise - r_rise
        rise_note = "Matched" if abs(rise_diff) < 0.01 else (f"{rise_diff:+.2f}s slower" if rise_diff > 0 else f"{abs(rise_diff):.2f}s faster")
        rows.append(("Brake Hit Time (0–80%)", f"{u_rise:.2f}s", f"{r_rise:.2f}s", rise_note))

    u_trail_grad = float(corner.get("user_trail_off_gradient_pct_per_m", 0.0))
    r_trail_grad = float(corner.get("ref_trail_off_gradient_pct_per_m", 0.0))
    if u_trail_grad > 0 or r_trail_grad > 0:
        grad_diff = u_trail_grad - r_trail_grad
        grad_note = f"{grad_diff:+.1f}%/m"
        if corner.get("trail_off_warning"):
            grad_note = f"Abrupt release ({grad_diff:+.1f}%/m)"
        rows.append(("Brake Release Rate", f"{u_trail_grad:.1f}%/m", f"{r_trail_grad:.1f}%/m", grad_note))

    u_trail_ov = float(corner.get("user_trail_brake_overlap_gs_m", 0.0))
    r_trail_ov = float(corner.get("ref_trail_brake_overlap_gs_m", 0.0))
    if r_trail_ov >= 5.0:
        ratio_pct = min(200.0, (u_trail_ov / r_trail_ov) * 100.0)
        if ratio_pct < 50.0:
            trail_note = "Much less trail-braking"
        elif ratio_pct < 85.0:
            trail_note = "Less trail-braking"
        elif ratio_pct <= 115.0:
            trail_note = "Matched"
        else:
            trail_note = "More trail-braking"
        rows.append(("Trail-Braking Into Turn-In", f"{ratio_pct:.0f}% of ref", "100%", trail_note))

    # Coasting & Grip
    u_coast = float(corner.get("user_coasting_distance_m", 0.0))
    r_coast = float(corner.get("ref_coasting_distance_m", 0.0))
    if u_coast > 0 or r_coast > 0:
        rows.append(("Coasting Distance", f"{u_coast:.0f} m", f"{r_coast:.0f} m", f"{u_coast - r_coast:+.0f} m"))

    u_g_min = float(corner.get("user_min_g_sum_transition", 0.0))
    r_g_min = float(corner.get("ref_min_g_sum_transition", 0.0))
    if u_g_min > 0 or r_g_min > 0:
        g_diff = u_g_min - r_g_min
        g_note = f"{g_diff:+.2f}G" + (" (grip sag)" if corner.get("g_sum_sag") else "")
        rows.append(("Min Combined Grip (Transition)", f"{u_g_min:.2f}G", f"{r_g_min:.2f}G", g_note))

    u_grip_pct = float(corner.get("user_grip_utilization_pct", 0.0))
    r_grip_pct = float(corner.get("ref_grip_utilization_pct", 0.0))
    if u_grip_pct > 0 or r_grip_pct > 0:
        rows.append(("Tire Grip Utilization", f"{u_grip_pct:.0f}%", f"{r_grip_pct:.0f}%", f"{u_grip_pct - r_grip_pct:+.0f}%"))

    # Speeds & Apex
    u_vmin_kmh = float(corner.get("user_v_min", 0.0)) * 3.6
    r_vmin_kmh = float(corner.get("ref_v_min", 0.0)) * 3.6
    if u_vmin_kmh > 0 or r_vmin_kmh > 0:
        rows.append((
            "Minimum (Apex) Speed",
            f"{u_vmin_kmh:.1f} km/h",
            f"{r_vmin_kmh:.1f} km/h",
            f"{u_vmin_kmh - r_vmin_kmh:+.1f} km/h",
        ))

    u_apex_s = float(corner.get("user_apex_s_m", 0.0))
    r_apex_s = float(corner.get("ref_apex_s_m", 0.0))
    delta_apex = float(corner.get("delta_s_apex_m", u_apex_s - r_apex_s))
    if u_apex_s > 0 or r_apex_s > 0:
        rows.append((
            "Apex Position",
            f"{u_apex_s:.0f} m",
            f"{r_apex_s:.0f} m",
            _format_distance_offset(delta_apex),
        ))

    u_vexit_kmh = float(corner.get("user_v_exit", 0.0)) * 3.6
    r_vexit_kmh = float(corner.get("ref_v_exit", 0.0)) * 3.6
    if u_vexit_kmh > 0 or r_vexit_kmh > 0:
        rows.append((
            "Exit Speed",
            f"{u_vexit_kmh:.1f} km/h",
            f"{r_vexit_kmh:.1f} km/h",
            f"{u_vexit_kmh - r_vexit_kmh:+.1f} km/h",
        ))

    u_wot_s = float(corner.get("user_full_throttle_s_m", 0.0))
    r_wot_s = float(corner.get("ref_full_throttle_s_m", 0.0))
    wot_off = float(corner.get("full_throttle_offset_m", 0.0))
    if u_wot_s > 0 or r_wot_s > 0:
        rows.append((
            "Full Throttle Point",
            f"{u_wot_s:.0f} m",
            f"{r_wot_s:.0f} m",
            _format_distance_offset(wot_off),
        ))

    # Steering & Throttle
    u_mean_st = float(corner.get("user_mean_abs_steering_deg", 0.0))
    r_mean_st = float(corner.get("ref_mean_abs_steering_deg", 0.0))
    scrub_deg = float(corner.get("steering_scrub_delta_deg", 0.0))
    if u_mean_st > 0 or r_mean_st > 0:
        st_note = f"{scrub_deg:+.1f}°" + (" more lock" if scrub_deg > 1.0 else (" less lock" if scrub_deg < -1.0 else ""))
        rows.append(("Avg Mid-Corner Steering", f"{u_mean_st:.1f}°", f"{r_mean_st:.1f}°", st_note))
    elif abs(scrub_deg) >= 0.5:
        rows.append(("Mid-Corner Steering Lock", f"{scrub_deg:+.1f}° vs ref", "Reference", f"{scrub_deg:+.1f}°"))

    u_exit_st = float(corner.get("user_exit_steering_at_50pct_throttle_deg", 0.0))
    r_exit_st = float(corner.get("ref_exit_steering_at_50pct_throttle_deg", 0.0))
    if u_exit_st > 0 or r_exit_st > 0:
        rows.append((
            "Steering at 50% Throttle",
            f"{u_exit_st:.1f}°",
            f"{r_exit_st:.1f}°",
            f"{u_exit_st - r_exit_st:+.1f}°",
        ))

    u_rev = int(corner.get("user_steering_reversals", 0))
    r_rev = int(corner.get("ref_steering_reversals", 0))
    if u_rev > 0 or r_rev > 0:
        rows.append(("Mid-Corner Steering Corrections", f"{u_rev}", f"{r_rev}", f"{u_rev - r_rev:+d}"))

    u_th_hes = float(corner.get("user_throttle_hesitation_pct", 0.0))
    r_th_hes = float(corner.get("ref_throttle_hesitation_pct", 0.0))
    if u_th_hes > 0.5 or r_th_hes > 0.5:
        rows.append(("Exit Throttle Hesitation", f"{u_th_hes:.0f}%", f"{r_th_hes:.0f}%", f"{u_th_hes - r_th_hes:+.0f}%"))

    cs_m = float(corner.get("countersteer_distance_m", 0.0))
    if cs_m > 0.5:
        rows.append(("Counter-Steer Slide Distance", f"{cs_m:.0f} m", "0 m", f"+{cs_m:.0f} m opposite lock"))

    # Optional channels (ABS, Gear, Late Downshifts)
    u_abs = float(corner.get("user_abs_active_distance_m", 0.0))
    r_abs = float(corner.get("ref_abs_active_distance_m", 0.0))
    if u_abs > 0.5 or r_abs > 0.5:
        rows.append(("ABS Active Distance", f"{u_abs:.0f} m", f"{r_abs:.0f} m", f"{u_abs - r_abs:+.0f} m"))

    u_gear = int(corner.get("user_min_gear", 0))
    r_gear = int(corner.get("ref_min_gear", 0))
    if u_gear > 0 and r_gear > 0:
        gear_diff = u_gear - r_gear
        gear_note = "Matched" if gear_diff == 0 else f"{gear_diff:+d} gear"
        rows.append(("Minimum Gear", _format_gear_ordinal(u_gear), _format_gear_ordinal(r_gear), gear_note))

    late_shifts = int(corner.get("user_late_downshifts_after_turn_in", 0))
    if late_shifts > 0:
        rows.append(("Late Downshifts (Post Turn-In)", f"{late_shifts}", "0", f"+{late_shifts} late"))

    if not rows:
        return ""

    lines = [
        "| Metric | Your Lap | Benchmark | Difference |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for metric, you_val, ref_val, diff_val in rows:
        lines.append(f"| **{metric}** | {you_val} | {ref_val} | {diff_val} |")
    return "\n".join(lines)


def build_comparison_tables(analysis_payload: dict[str, Any]) -> dict[str, Any]:
    """Generate structured Markdown comparison tables for the lap overview and each corner."""
    corners = [c for c in (analysis_payload.get("corners") or []) if isinstance(c, dict)]
    top_losses = analysis_payload.get("top_time_loss_corners") or []

    lap_overview_md = format_lap_overview_table(corners, top_losses) if len(corners) > 1 else ""
    corner_tables: dict[str, str] = {}
    for corner in corners:
        corner_label = str(corner.get("corner_name") or f"Corner {corner.get('corner_number', '?')}")
        table_md = format_corner_comparison_table(corner)
        if table_md:
            corner_tables[corner_label] = table_md

    return {
        "lap_overview_markdown": lap_overview_md,
        "corner_tables_markdown": corner_tables,
    }


def translate_flaw_to_plain_english(
    flaw: dict[str, Any],
    corner: dict[str, Any] | None = None,
) -> str:
    """Format a `DetectedFlaw` as a clean 'You vs. Benchmark' motorsport insight with zero algebra or threshold workings-out."""
    code = str(flaw.get("code", ""))
    val = float(flaw.get("metric_value", 0.0))
    ref = float(flaw.get("reference_value", 0.0))

    u_vmin_kmh = float(corner["user_v_min"]) * 3.6 if corner and "user_v_min" in corner else None
    r_vmin_kmh = float(corner["ref_v_min"]) * 3.6 if corner and "ref_v_min" in corner else None
    u_vexit_kmh = float(corner["user_v_exit"]) * 3.6 if corner and "user_v_exit" in corner else None
    r_vexit_kmh = float(corner["ref_v_exit"]) * 3.6 if corner and "ref_v_exit" in corner else None

    if code == "lazy_brake_hit":
        return (
            f"Slow initial brake application: took {val:.2f}s to reach full brake pressure vs. {ref:.2f}s benchmark "
            f"(+{val - ref:.2f}s slower). Hit the pedal firmer right at your braking marker."
        )
    if code == "abrupt_brake_release":
        return (
            f"Abrupt brake release on turn-in: came off the pedal at {val:.1f}%/m vs. {ref:.1f}%/m benchmark, "
            "unloading the front tires and causing mid-corner understeer. Bleed off brake pressure more smoothly toward the apex."
        )
    if code == "dead_time_coasting":
        return (
            f"Coasting off both pedals for {val:.0f}m vs. {ref:.0f}m benchmark (+{val - ref:.0f}m extra coasting). "
            "Trail light brake deeper into turn-in or pick up maintenance throttle sooner."
        )
    if code == "g_sum_sag":
        return (
            f"Combined grip dropped to {val:.2f}G vs. {ref:.2f}G benchmark between braking and turning in. "
            "Blend your brake release smoothly into turn-in so you don't give up entry speed."
        )
    if code == "steering_scrub":
        if u_vmin_kmh is not None and r_vmin_kmh is not None:
            diff_kmh = u_vmin_kmh - r_vmin_kmh
            return (
                f"Over-steering the front tires: +{val:.1f}° extra steering lock while apex speed was "
                f"{u_vmin_kmh:.1f} km/h vs. {r_vmin_kmh:.1f} km/h benchmark ({diff_kmh:+.1f} km/h). "
                "Get slightly more rotation on the brakes so you need less wheel angle mid-corner."
            )
        return (
            f"Over-steering the front tires: +{val:.1f}° extra steering lock compared to the benchmark while losing apex speed. "
            "Get slightly more rotation on the brakes so you need less wheel angle mid-corner."
        )
    if code == "early_apex_pinch":
        if corner and "user_apex_s_m" in corner and "ref_apex_s_m" in corner:
            return (
                f"Early apex: reached minimum speed {abs(val):.0f}m earlier than the benchmark "
                f"({float(corner['user_apex_s_m']):.0f}m vs. {float(corner['ref_apex_s_m']):.0f}m), pinching off the exit. "
                "Stay wider slightly longer before committing to turn-in."
            )
        return (
            f"Early apex: reached minimum speed {abs(val):.0f}m earlier than the benchmark, pinching off the exit line. "
            "Stay wider slightly longer before committing to turn-in."
        )
    if code == "premature_throttle_lock":
        return (
            f"Early throttle with too much steering: passed 50% throttle with {val:.1f}° of wheel angle still applied "
            f"vs. {ref:.1f}° benchmark, overloading the rear tires. Let the car finish rotating and unwind the wheel first."
        )
    if code == "early_braking_overslow":
        if u_vmin_kmh is not None and r_vmin_kmh is not None:
            diff_kmh = u_vmin_kmh - r_vmin_kmh
            return (
                f"Braked {abs(val):.0f}m early and over-slowed the corner: apex speed was "
                f"{u_vmin_kmh:.1f} km/h vs. {r_vmin_kmh:.1f} km/h benchmark ({diff_kmh:+.1f} km/h). "
                "Move your brake point deeper and carry more entry speed."
            )
        return (
            f"Braked {abs(val):.0f}m earlier than the benchmark and over-slowed the entry. "
            "Move your brake point deeper and carry more speed in."
        )
    if code == "late_braking_overshoot":
        if u_vmin_kmh is not None and r_vmin_kmh is not None:
            diff_kmh = u_vmin_kmh - r_vmin_kmh
            return (
                f"Braked +{abs(val):.0f}m later than the benchmark, overshooting turn-in and dropping apex speed to "
                f"{u_vmin_kmh:.1f} km/h vs. {r_vmin_kmh:.1f} km/h ({diff_kmh:+.1f} km/h). "
                "Brake slightly earlier to get the car rotated for exit."
            )
        return (
            f"Braked +{abs(val):.0f}m later than the benchmark and overshot turn-in, hurting apex speed. "
            "Brake slightly earlier to get the car rotated."
        )
    if code == "missing_trail_brake_overlap":
        return (
            "Released the brakes almost completely in a straight line before turning in (much less trail-braking than the benchmark). "
            "Keep light brake pressure into turn-in to load the front tires and help the car rotate."
        )
    if code == "steering_sawing":
        return (
            f"Mid-corner steering corrections: {int(round(val))} wheel reversals vs. {int(round(ref))} on the benchmark lap, "
            "unsettling the car. Aim for one smooth, decisive steering input."
        )
    if code == "throttle_pumping":
        return (
            f"Throttle hesitation on exit: lifted/pumped {val:.0f}% cumulative throttle after the apex vs. {ref:.0f}% benchmark. "
            "Wait a fraction longer for rotation so you can commit smoothly to full power."
        )
    if code == "snap_oversteer_countersteer":
        return (
            f"Exit oversteer slide: required opposite-lock counter-steer for {val:.0f}m (vs. {ref:.0f}m benchmark). "
            "Squeeze the throttle more progressively as you unwind steering lock."
        )
    if code == "overslow_exit_compromise":
        exit_kmh_loss = abs(val) * 3.6
        if u_vexit_kmh is not None and r_vexit_kmh is not None and corner and "full_throttle_offset_m" in corner:
            wot_m = float(corner["full_throttle_offset_m"])
            return (
                f"Over-charged mid-corner at the cost of exit: full throttle was delayed by +{wot_m:.0f}m and exit speed was "
                f"{u_vexit_kmh:.1f} km/h vs. {r_vexit_kmh:.1f} km/h benchmark (-{exit_kmh_loss:.1f} km/h). "
                "Sacrifice a touch of apex speed to get back to full power earlier."
            )
        return (
            f"Over-charged mid-corner at the cost of exit speed (-{exit_kmh_loss:.1f} km/h slower on exit than benchmark). "
            "Sacrifice a touch of apex speed so you can commit to full throttle earlier."
        )
    if code == "excessive_abs_intervention":
        return (
            f"Heavy ABS riding: stayed in ABS for {val:.0f}m vs. {ref:.0f}m benchmark, overheating the front tires. "
            "Ease off peak brake pressure slightly sooner after the initial hit."
        )
    if code == "late_mid_corner_downshift":
        gear_note = ""
        if corner and int(corner.get("user_min_gear", 0)) > 0 and int(corner.get("ref_min_gear", 0)) > 0:
            gear_note = f" (minimum gear {int(corner['user_min_gear'])} vs. {int(corner['ref_min_gear'])} benchmark)"
        return (
            f"Executed {int(round(val))} late downshift(s) after turn-in{gear_note}, unsettling the rear tires mid-corner. "
            "Complete downshifts in a straight line before turning in."
        )

    return str(flaw.get("label") or "Clean up pedal and steering smoothness through this corner.")


def format_coaching_brief(analysis_payload: dict[str, Any]) -> str:
    """Format a data-backed 'You vs. Benchmark' coaching summary with Markdown tables and zero algebra."""
    allow_setup = bool(analysis_payload.get("allow_setup_adjustments", False))
    flaws = analysis_payload.get("flaws") or []
    top_losses = analysis_payload.get("top_time_loss_corners") or []
    corners = [c for c in (analysis_payload.get("corners") or []) if isinstance(c, dict)]
    corners_by_num = {
        int(c["corner_number"]): c
        for c in corners
        if "corner_number" in c
    }

    tables = build_comparison_tables(analysis_payload)
    loss_summary = ""
    if top_losses:
        top = top_losses[0]
        combined_dt = float(top.get("combined_time_loss_s", 0.0))
        if abs(combined_dt) > 0.001:
            loss_summary = (
                f"Biggest time delta at {top.get('corner_name', 'Corner 1')}: "
                f"{combined_dt:+.3f}s total (Entry {float(top.get('time_loss_entry_s', 0.0)):+.3f}s, "
                f"Mid-corner {float(top.get('time_loss_mid_s', 0.0)):+.3f}s, "
                f"Exit {float(top.get('time_loss_exit_s', 0.0)):+.3f}s, "
                f"Next straight {float(top.get('time_loss_straight_s', 0.0)):+.3f}s)."
            )

    # Pick focus corners for inline Markdown tables (top 3 time-loss corners or all if <= 3)
    focus_corner_names: list[str] = []
    if top_losses:
        for item in top_losses[:3]:
            cname = str(item.get("corner_name") or "")
            if cname in tables["corner_tables_markdown"] and cname not in focus_corner_names:
                focus_corner_names.append(cname)
    if not focus_corner_names:
        focus_corner_names = list(tables["corner_tables_markdown"].keys())[:3]

    if not allow_setup and flaws:
        lines = [
            "COACHING SUMMARY — HOLD SETUP CHANGES (Driver Technique Findings Isolated):",
            "Hold off on setup changes until these input differences vs. the benchmark lap are cleaned up.",
        ]
        if loss_summary:
            lines.append(loss_summary)
        if tables["lap_overview_markdown"]:
            lines.extend(["", "### Corner Time-Loss Overview", tables["lap_overview_markdown"]])
        for cname in focus_corner_names:
            lines.extend(["", f"### {cname} — Your Lap vs. Benchmark", tables["corner_tables_markdown"][cname]])
        lines.append("")
        lines.append("Key 'You vs. Benchmark' findings:")
        for flaw in flaws:
            corner_num = flaw.get("corner_number")
            corner_obj = corners_by_num.get(int(corner_num)) if corner_num is not None else None
            corner_label = flaw.get("corner_name") or f"Corner {corner_num if corner_num is not None else '?'}"
            lines.append(f"- [{corner_label}] {translate_flaw_to_plain_english(flaw, corner=corner_obj)}")
        return "\n".join(lines)

    lines = [
        "COACHING SUMMARY — INPUTS VERIFIED CLEAN (Setup Adjustments Unlocked):",
        "Your braking, trail-braking, steering smoothness, and throttle pickup closely match the benchmark lap. "
        "We can now adjust the car setup in the garage using the recommendations below to improve handling balance.",
    ]
    if loss_summary:
        lines.append(loss_summary)
    if tables["lap_overview_markdown"]:
        lines.extend(["", "### Corner Time-Loss Overview", tables["lap_overview_markdown"]])
    for cname in focus_corner_names:
        lines.extend(["", f"### {cname} — Your Lap vs. Benchmark", tables["corner_tables_markdown"][cname]])
    return "\n".join(lines)
