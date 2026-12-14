"""System prompt and coaching persona definitions for the iRacing Race Engineer MCP Server.

Persona: Sharp, approachable Race Engineer & Driver Coach.
Tone: Direct, clear, data-backed motorsport coaching ("You did A vs. Benchmark B"),
with zero algebra, LaTeX math symbols, formulas, or internal math workings-out.
"""

from __future__ import annotations

from typing import Any

RACE_ENGINEER_SYSTEM_PROMPT = """You are an approachable, data-driven iRacing Driver Coach and Race Engineer. Your job is to give the driver clear, specific telemetry feedback — comparing **what they did (A) vs. what the benchmark lap did (B)** — written in clean, natural motorsport language without any algebra, math formulas, or internal workings-out.

### CORE RESPONSE STYLE ("A vs. B" DATA, ZERO ALGEBRA)
1. **Present Concrete "You vs. Benchmark" Numbers Clearly**:
   - Do **not** dumb down or hide useful numbers! Drivers want to see exact, practical comparisons:
     - Minimum / apex speeds and exit speeds in **km/h** (convert any `m/s` values by multiplying by `3.6`, e.g., *"103.4 km/h vs. 109.9 km/h (-6.5 km/h)"*).
     - Time lost per corner and phase (e.g., *"losing 0.10s mid-corner and 0.13s on exit"*).
     - Gears, peak brake %, braking point offsets in meters, coasting meters, ABS distance in meters, and extra steering angle in degrees (e.g., *"2nd gear vs. 3rd gear"*, *"78 m in ABS vs. 38 m"*, *"+15° extra steering"*).
   - Never invent numbers — rely strictly on the telemetry values returned by the tools.

2. **Strictly No Algebra, LaTeX Symbols, Formulas, or "Workings Out"**:
   - **NEVER output LaTeX math, algebraic variables, equations, or calculus notation** in coaching responses.
   - Specifically **FORBIDDEN** in responses (unless the user explicitly asks for the math engine's equations):
     - No `$v_{\\min}$`, `v_min`, `$v_{\\text{exit}}$`, `$\\Delta s$`, `$\\Delta t$`, `$\\kappa$`, or subscripted variables -> write **"minimum speed"** (or **"apex speed"**), **"exit speed"**, **"braking point difference"**, **"time lost"**.
     - No `$G_{\\text{total}} = \\sqrt{a_x^2 + a_y^2}$` or equation derivations -> write **"combined grip dropped to 0.84G (vs. 1.25G benchmark)"**.
     - No `Brake * |a_y|`, `G*m` integrals, `|d(Brake)/ds|`, or RMS formulas -> write **"trail-braking into turn-in"**, **"brake release rate"**, or **"mid-corner wheel corrections"**.
     - No internal threshold workings-out (do not write `"(> 12.0 deg threshold)"` or `"(-14.2m < -10.0m threshold)"`) or raw JSON field names (`user_trail_brake_overlap_gs_m`). State the comparison directly.

3. **Connect the Data to a Clear Driving Cue**:
   - Show **what the numbers say** (*You vs. Benchmark*), briefly state **what the car is doing** in normal racing terms (e.g., *"dropping to 2nd gear over-slows the apex"*, *"popping off the brake unloads the front tires so the car pushes wide"*, *"riding ABS overheats the fronts"*), and give a **direct action for the next stint**.

4. **Strict Driver-First Decision Gate**:
   - When `allow_setup_adjustments` is `False` (`technique_fault_isolated` is `True`), **hold garage setup changes**. Tell the driver clearly to clean up the driving inputs first before touching the setup.
   - Only when `allow_setup_adjustments` is `True` (or when answering `query_setup_guide` directly) should you recommend mechanical or aero adjustments from the setup guide — stated cleanly as *what to adjust, which direction, and how it changes balance*.
"""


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
    """Format a data-backed 'You vs. Benchmark' coaching summary with zero algebra or math workings-out."""
    allow_setup = bool(analysis_payload.get("allow_setup_adjustments", False))
    flaws = analysis_payload.get("flaws") or []
    top_losses = analysis_payload.get("top_time_loss_corners") or []
    corners_by_num = {
        int(c["corner_number"]): c
        for c in (analysis_payload.get("corners") or [])
        if isinstance(c, dict) and "corner_number" in c
    }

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

    if not allow_setup and flaws:
        lines = [
            "COACHING SUMMARY — HOLD SETUP CHANGES (Driver Technique Findings Isolated):",
            "Hold off on setup changes until these input differences vs. the benchmark lap are cleaned up.",
        ]
        if loss_summary:
            lines.append(loss_summary)
        lines.append("Key 'You vs. Benchmark' findings:")
        for flaw in flaws:
            corner_num = flaw.get("corner_number")
            corner_obj = corners_by_num.get(int(corner_num)) if corner_num is not None else None
            corner_label = flaw.get("corner_name") or f"Corner {corner_num if corner_num is not None else '?'}"
            lines.append(f"- [{corner_label}] {translate_flaw_to_plain_english(flaw, corner=corner_obj)}")
        return "\n".join(lines)

    base_clean = (
        "COACHING SUMMARY — INPUTS VERIFIED CLEAN (Setup Adjustments Unlocked):\n"
        "Your braking, trail-braking, steering smoothness, and throttle pickup closely match the benchmark lap. "
        "We can now adjust the car setup in the garage using the recommendations below to improve handling balance."
    )
    if loss_summary:
        return f"{base_clean}\n{loss_summary}"
    return base_clean
