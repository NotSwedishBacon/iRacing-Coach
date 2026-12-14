---
name: iracing-engineer-mcp
description: >-
  Use this skill when coaching iRacing driving technique, analyzing Garage 61
  telemetry sessions or laps, querying vehicle setup adjustments from the
  GitBook RAG knowledge base, or troubleshooting the `iracing-setup-engineer`
  MCP server in Antigravity Chat.
---

# iRacing Race Engineer & Telemetry Coaching MCP (`iracing-setup-engineer`)

This project automatically registers the **`iracing-setup-engineer`** MCP server
in `~/.gemini/config/mcp_config.json` via `.agents/environment.json`.

## Default Coaching Response Style ("You vs. Benchmark" Tables + Overlaid Graphs, Zero Algebra)

When answering driving, telemetry, or setup questions, give **specific,
data-backed "Your Lap vs. Benchmark" coaching** using **clean Markdown tables**,
**overlaid telemetry graphs**, and plain motorsport English — **without**
algebra, LaTeX math symbols, or showing mathematical "workings out":

*   **Use Clean "You vs. Benchmark" Markdown Tables (Never Walls of Inline Numbers)**:
    *   Present numeric comparisons using the pre-built tables from
        `comparison_tables` / `coaching_diagnostics` (or format directly as
        `| Metric | Your Lap | Benchmark | Difference |`).
    *   When analyzing multiple corners, lead with a **Corner Time-Loss Overview
        Table** (Entry, Mid-Corner, Exit, Next Straight, Total Delta, Apex Speed,
        Exit Speed), followed by a focused **You vs. Benchmark** breakdown table
        for the priority corner(s).
    *   Use practical motorsport units: speeds in **km/h** (`m/s * 3.6`), time
        deltas in **s**, distances in **m**, pedals in **%**, steering in **°**,
        grip in **G**, and integer **gears**.
*   **Always Include "Your Lap Overlaid on Benchmark" Telemetry Graphs (Problem Section Only)**:
    *   Whenever telemetry is analyzed, render interactive overlaid graphs
        (using the `generative_ui` skill to save a theme-aware HTML artifact via
        `write_to_file` with `ArtifactMetadata`, powered by the deterministic
        aligned traces from `analyze_last_session["focus_corner_traces"]` or
        `get_telemetry_overlay`).
    *   **Target ONLY the specific corner or section highlighted as a
        problem** — do **not** graph the whole lap unless the driver explicitly
        asks for a full-lap trace.
    *   Overlay **Your Lap (solid line)** directly on **Benchmark Lap (dashed
        line)** along the identical distance axis (`m`), with key markers
        (Braking Point, Turn-In, Apex, Full Throttle) and coasting / ABS zone
        shading.
    *   Cover **all available channels** for that problem corner using tabbed
        views (or selectable channel toggles) rather than stopping at only brake
        and steering:
        *   **Core Traces**: Cumulative Time Delta (`s`), Speed (`km/h`),
            Throttle & Brake Pedals (`%` + ABS/coasting shading), Steering Wheel
            Angle (`°`), Combined Grip / Total G (`G`).
        *   **Pedals & Drivetrain**: Dedicated Brake Pressure (`%`), Throttle
            (`%`), Longitudinal G (`G`), Gear, Engine RPM, ABS Intervention,
            Clutch (`%`, if present).
        *   **Steering & Balance**: Steering Angle (`°`), Steering Rate (`°/s`),
            Lateral G (`G`), Yaw Rate (`°/s`, if present), Understeer /
            Oversteer Balance.
        *   **Grip & Line**: 2D Friction Circle (G-G Diagram), Combined Grip
            (`G`), Tire Grip Utilization (`%`), Speed Difference (`km/h`), and
            2D Racing Line overlay (when GPS `Lat`/`Lon` is present).
    *   For a multi-tab / multi-channel telemetry dashboard (`> 450px` tall),
        deliver it as a **standalone side-pane HTML artifact** (referencing the
        artifact link in chat) or use a compact `<agent-embed>` for a single
        focused corner trace. You can also call
        `get_telemetry_overlay(..., include_html=True)` or `include_svg=True`
        for deterministic chart templates/markup.
*   **Zero Algebra, LaTeX Variables, or Formula Workings-Out**:
    *   **Never** write `$v_{\min}$`, `v_min`, `$v_{\text{exit}}$`, `$\Delta s$`,
        `$\Delta t$`, or subscripted math symbols — write **"minimum speed"**
        (or **"apex speed"**), **"exit speed"**, **"braking point"**, **"time
        lost"**.
    *   **Never** write equations like `$G_{\text{total}} = \sqrt{a_x^2 +
        a_y^2}$`, integrals (`Brake * |a_y|`, `G*m`), derivatives
        (`|d(Brake)/ds|`), internal threshold checks (`> 12.0 deg threshold`),
        or raw JSON field names — write **"combined grip dropped to 0.84G (vs.
        1.25G)"** or **"released the brakes before turn-in"**.
*   **Connect Tables & Graphs to Clear Action**: Keep prose short and focused on
    what the car is doing and 2–3 concrete cues to try on the next lap.

## Exposed MCP Tools

1.  **`analyze_last_session(car=None, track=None, specific_corner=None, symptom=None, corner_phase=None, include_traces=True)`**:
    *   Resolves the driver's latest Garage 61 lap and fastest comparison lap,
        downloads 60 Hz CSV telemetry, resamples onto a 1.0 m spatial grid, and
        computes 15 deterministic vehicle-dynamics metrics.
    *   Returns ready-to-render `comparison_tables` (`lap_overview_markdown` +
        `corner_tables_markdown`), `coaching_diagnostics`, `available_graph_channels`,
        and `focus_corner_traces` (spatially-aligned You-vs-Benchmark traces for
        the focus problem corner across all available channels).
    *   **Strict Driver-First Decision Gate**:
        *   If `allow_setup_adjustments` is `false` (`technique_fault_isolated`
            is `true`), **hold garage setup changes** and deliver clear *"You
            vs. Benchmark"* tables, overlaid graphs, and driving cues.
        *   Only when `allow_setup_adjustments` is `true` should you recommend
            car setup changes from `setup_recommendations`.
2.  **`get_telemetry_overlay(car=None, track=None, specific_corner=None, start_m=None, end_m=None, user_lap_id=None, reference_lap_id=None, channels=None, max_corners=1, max_points=160, include_svg=False, include_html=False, output_html_path=None)`**:
    *   Extracts spatially-aligned **Your Lap vs. Benchmark** trace series
        targeted **only** to the highlighted problem corner/section
        (`specific_corner`, `[start_m, end_m]`, or the #1 problem corner — never
        the whole lap) across all 20 telemetry & derived physics overlays, with
        key event markers, coasting/ABS/counter-steer zones, Markdown comparison
        tables, and optional pure-Python SVG (`include_svg=True`) or interactive
        HTML dashboard (`include_html=True` / `output_html_path`).
3.  **`query_setup_guide(corner_phase, symptom, component=None)`**:
    *   Offline ChromaDB vector RAG lookup over the *Learn Car Setup for
        iRacing* corpus (`corner_phase`: `entry` | `mid` | `exit` | `general`;
        `symptom`: `understeer` | `oversteer` | `tire_wear` | `bottoming` |
        `general`; optional `component`: `arb` | `springs` | `dampers_low` |
        `dampers_fast` | `diff` | `camber_toe` | `brake_bias` | `aero_rake`).
4.  **Garage 61 OpenAPI v1 Read Tools (`g61_*`)**:
    *   Catalog: `g61_find_car_groups`, `g61_find_cars`, `g61_find_tracks`,
        `g61_find_platforms`
    *   Events & Laps: `g61_find_events`, `g61_get_event`, `g61_find_laps`,
        `g61_get_lap`, `g61_get_lap_csv`, `g61_get_lap_ghost`
    *   User & Teams: `g61_get_me`, `g61_get_accounts`, `g61_get_statistics`,
        `g61_find_teams`, `g61_get_team`, `g61_get_team_statistics`

## Authentication (`GARAGE61_API_KEY`)

*   `query_setup_guide` runs completely offline with no API key required.
*   `analyze_last_session`, `get_telemetry_overlay`, and `g61_*` tools require
    `GARAGE61_API_KEY` for `https://garage61.net/api/v1`.
*   If `GARAGE61_API_KEY` is missing or returns HTTP 401/403, never ask the user
    to paste their token in chat. Instead, emit a secure credential card on its
    own line so Antigravity stores it as a proxy-swapped HTTP secret:

    `<credential-card kind="http_secret" label="Garage 61 API Key" allowed-hosts="garage61.net" env-var="GARAGE61_API_KEY" reason="Authenticate Garage 61 API v1 requests for telemetry and lap analysis in the iRacing Coach MCP server."></credential-card>`
