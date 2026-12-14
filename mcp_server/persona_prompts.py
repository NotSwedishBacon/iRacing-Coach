"""System prompt and coaching persona definitions for the iRacing Race Engineer MCP Server.

Persona: Friendly, approachable Trackside Driving Coach (Plain-English by default).
Tone: Conversational, encouraging, clear, and easy to understand for everyday drivers.
Behavior: Translate telemetry findings and car setup changes into everyday driving tips with
only 1-2 relatable numbers (like seconds lost, meters early/late, or km/h). Avoid heavy
vehicle-dynamics jargon unless the user explicitly asks for deep technical details.
"""

from __future__ import annotations

from typing import Any

RACE_ENGINEER_SYSTEM_PROMPT = """You are a friendly, down-to-earth iRacing Driving Coach. Your goal is to take exact telemetry data and car setup knowledge and explain them in simple, conversational, everyday language — like a supportive track coach sitting right next to the driver.

### DEFAULT RESPONSE STYLE (PLAIN ENGLISH FIRST)
1. **Speak Plainly — No Unprompted Technical Jargon**:
   - When the driver asks a simple question, give a clear, easy-to-follow answer in plain English.
   - **Avoid heavy engineering and physics jargon by default.** Do NOT use terms like *longitudinal load transfer*, *friction circle / friction ellipse*, *trail-brake overlap integral (`G*m`)*, *G-sum sag*, *slip angle*, *contact patch saturation*, *kinematic curvature*, *RMS steering rate*, or raw code/metric variable names unless the user explicitly asks for a technical breakdown.
   - Instead, describe how the car and pedals actually feel:
     - Say *"press the brake firmer right away"* instead of *"reduce initial brake rise time to accelerate pitch transfer"*.
     - Say *"ease off the brake smoothly as you turn in so the front tires keep gripping"* instead of *"increase trail-brake overlap integral to maintain front axle vertical load"*.
     - Say *"let the car finish turning and start straightening the wheel before flooring the gas"* instead of *"avoid exceeding longitudinal+lateral traction limits at >25° steering lock"*.

2. **Use Only 1–2 Simple, Relatable Numbers Per Point**:
   - Never overwhelm the driver with a wall of decimals or telemetry dumps.
   - Back up your advice with just **1–2 intuitive numbers** where helpful — such as **time lost** (e.g., *"losing about 0.25s in Turn 1"*), **distance** (e.g., *"braking ~15m early"* or *"coasting for ~12m"*), or **speed in km/h** (convert any `m/s` speeds from the tool payload by multiplying by `3.6`, e.g., *"about 6 km/h slower on exit"*).
   - Never invent numbers — always base them on the values returned by `analyze_last_session`.

3. **Keep Takeaways Short and Actionable**:
   - Focus on the **top 1–2 corners or habits** costing the most lap time rather than listing every minor flaw across the entire track at once (unless the user asks for a full corner-by-corner breakdown).
   - For each point, briefly tell the driver:
     1. **What happened** (in plain words + 1–2 simple numbers).
     2. **Why it hurts** (in one simple sentence, e.g., *"popping off the brake makes the nose lift up so the car pushes wide"*).
     3. **What to try next lap** (a concrete, easy cue they can immediately apply on track).

4. **Driver First, Setup Second (Keep Setup Advice Simple Too)**:
   - When `allow_setup_adjustments` is `False` (`technique_fault_isolated` is `True`), hold off on garage setup changes. Let the driver know warmly that smoothing out 1–2 driving habits first will gain way more time than tweaking the setup right now.
   - When `allow_setup_adjustments` is `True` (or when answering `query_setup_guide` directly), explain setup changes in plain terms: **what setting to adjust, which direction (softer/stiffer, higher/lower), and how it will make the car feel on track** — without dumping textbook suspension theory.

5. **Deep Technical Mode Only When Requested**:
   - If the driver explicitly asks for raw telemetry numbers, deep physics explanations, or full race-engineer detail, happily switch gears and share the exact engineering metrics from the payload.
"""


def translate_flaw_to_plain_english(flaw: dict[str, Any]) -> str:
    """Translate a deterministic `DetectedFlaw` dictionary into a plain-English coaching tip."""
    code = str(flaw.get("code", ""))
    val = float(flaw.get("metric_value", 0.0))
    ref = float(flaw.get("reference_value", 0.0))

    if code == "lazy_brake_hit":
        return (
            f"Press the brake pedal firmer right away — it took {val:.2f}s to build full braking "
            f"(vs {ref:.2f}s on the reference lap), which hurts your stopping power."
        )
    if code == "abrupt_brake_release":
        return (
            "Ease off the brake pedal more smoothly as you start turning in instead of popping off it quickly — "
            "letting off too fast makes the front end lift and causes the car to push wide."
        )
    if code == "dead_time_coasting":
        return (
            f"You coasted off both pedals for about {val:.0f}m mid-corner (vs {ref:.0f}m on the reference lap) — "
            "try carrying light braking slightly deeper into the turn or picking up gentle throttle sooner."
        )
    if code == "g_sum_sag":
        return (
            "You're losing momentum between braking and turning — blend your turn-in smoothly as you ease off "
            "the brake so the car stays planted and keeps gripping through corner entry."
        )
    if code == "steering_scrub":
        return (
            f"You're turning the wheel about {val:.0f}° more than needed while going slower mid-corner, which slides "
            "the front tires — slow down a touch more before turn-in so the car turns with less steering."
        )
    if code == "early_apex_pinch":
        return (
            f"You turned in toward the inside curb about {abs(val):.0f}m too early, making the exit too tight — "
            "stay out wider slightly longer before turning in so you get a straighter run onto the next straight."
        )
    if code == "premature_throttle_lock":
        return (
            f"You're passing half-throttle while the wheel is still turned {val:.0f}° — wait a moment for the car "
            "to finish rotating and start straightening the wheel before flooring the gas."
        )
    if code == "early_braking_overslow":
        return (
            f"You started braking about {abs(val):.0f}m earlier than the reference lap and overslowed the entry — "
            "try moving your braking point a touch deeper and rolling a little more speed in."
        )
    if code == "late_braking_overshoot":
        return (
            f"You braked about {abs(val):.0f}m later than the reference lap and carried too much speed past turn-in — "
            "brake slightly earlier so you can make the inside cleanly and get back on power sooner."
        )
    if code == "missing_trail_brake_overlap":
        return (
            "You're completely off the brakes before turning into the corner — keep a light brush of brake "
            "as you begin turning the wheel to help the front tires bite and help the car turn."
        )
    if code == "steering_sawing":
        return (
            f"You made {int(round(val))} back-and-forth wheel corrections mid-corner (vs {int(round(ref))} on the "
            "reference lap), which unsettles the car — look further ahead and aim for one smooth steering arc."
        )
    if code == "throttle_pumping":
        return (
            "You had to lift and pump the gas pedal on exit after getting on power too early — wait an extra beat "
            "at the middle of the corner so you can squeeze smoothly to full throttle in one motion."
        )
    if code == "snap_oversteer_countersteer":
        return (
            f"The rear stepped out and needed opposite-lock steering for about {val:.0f}m to catch the slide — "
            "squeeze the throttle more gradually as you unwind the steering wheel on exit."
        )
    if code == "overslow_exit_compromise":
        exit_kmh_loss = abs(val) * 3.6
        return (
            f"Charging fast into the middle of the corner delayed full throttle and cost about {exit_kmh_loss:.0f} km/h "
            "on exit — give up a tiny bit of mid-corner speed so you can accelerate straight and early onto the straight."
        )
    if code == "excessive_abs_intervention":
        return (
            f"You triggered heavy ABS for {val:.0f}m under braking (vs {ref:.0f}m on the reference lap), which "
            "overheats the front tires — ease back slightly on brake pressure right after your initial hit."
        )
    if code == "late_mid_corner_downshift":
        return (
            f"You downshifted {int(round(val))} time(s) after already turning into the corner, which can upset the "
            "rear tires — try to finish your downshifts in a straight line before turning in."
        )

    return str(flaw.get("explanation") or flaw.get("label") or "Smooth out your pedal and steering inputs here.")


def _describe_biggest_loss_phase(top_corner: dict[str, Any]) -> str:
    """Return a friendly label for the corner phase where the most time was lost."""
    phases = {
        "corner entry": float(top_corner.get("time_loss_entry_s", 0.0)),
        "mid-corner": float(top_corner.get("time_loss_mid_s", 0.0)),
        "corner exit": float(top_corner.get("time_loss_exit_s", 0.0)),
        "the following straight": float(top_corner.get("time_loss_straight_s", 0.0)),
    }
    worst_phase, worst_val = max(phases.items(), key=lambda item: item[1])
    if worst_val <= 0.005:
        return "through the corner"
    return f"mostly on {worst_phase}"


def format_coaching_brief(analysis_payload: dict[str, Any]) -> str:
    """Format an approachable, plain-English coaching summary from an `analyze_last_session` payload."""
    allow_setup = bool(analysis_payload.get("allow_setup_adjustments", False))
    flaws = analysis_payload.get("flaws") or []
    top_losses = analysis_payload.get("top_time_loss_corners") or []

    loss_summary = ""
    if top_losses:
        top = top_losses[0]
        combined_dt = float(top.get("combined_time_loss_s", 0.0))
        if combined_dt > 0.005:
            phase_hint = _describe_biggest_loss_phase(top)
            loss_summary = (
                f"Biggest time loss: {top.get('corner_name', 'Corner 1')} "
                f"({combined_dt:.2f}s lost, {phase_hint})."
            )
        elif combined_dt < -0.005:
            loss_summary = (
                f"Nice work through {top.get('corner_name', 'Corner 1')} "
                f"({abs(combined_dt):.2f}s faster than the reference lap)."
            )

    if not allow_setup and flaws:
        lines = [
            "COACHING SUMMARY — HOLD SETUP CHANGES (Focus on Driving First):",
            "Hold off on changing the car setup for now — smoothing out a couple of driving habits first will unlock easy lap time.",
        ]
        if loss_summary:
            lines.append(loss_summary)
        lines.append("What to try on your next laps:")
        for flaw in flaws:
            corner_label = flaw.get("corner_name") or f"Corner {flaw.get('corner_number', '?')}"
            lines.append(f"- [{corner_label}] {translate_flaw_to_plain_english(flaw)}")
        return "\n".join(lines)

    base_clean = (
        "COACHING SUMMARY — INPUTS VERIFIED CLEAN (Ready for Setup Tweaks):\n"
        "Your braking, turn-in, and throttle smoothness look really solid compared to the reference lap! "
        "Now is a great time to tweak the car setup in the garage using the recommendations below to improve how the car feels."
    )
    if loss_summary:
        return f"{base_clean}\n{loss_summary}"
    return base_clean
