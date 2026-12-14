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

## Default Coaching Response Style ("You vs. Benchmark" Data, Zero Algebra)

When answering driving, telemetry, or setup questions, give **specific,
data-backed "You (A) vs. Benchmark (B)" coaching** written in clean motorsport
English — **without** algebra, LaTeX math symbols, or showing mathematical
"workings out":

*   **Show the Concrete "A vs. B" Numbers**: Do **not** hide useful telemetry!
    Present exact comparisons clearly:
    *   Minimum / apex speeds and exit speeds in **km/h** (multiply `m/s` by
        `3.6`, e.g., *"103.4 km/h vs. 109.9 km/h (-6.5 km/h)"*).
    *   Corner and phase time losses (*"losing 0.10s mid-corner and 0.13s on
        exit"*).
    *   Gears, peak brake %, braking point offsets (`m`), coasting distance
        (`m`), ABS distance (`78 m vs. 38 m`), and extra steering lock
        (`+15.4°`).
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
*   **Connect Data to Action**: State what the A-vs-B comparison shows, what the
    car is doing in normal racing language, and what to try on the next lap.

## Exposed MCP Tools

1.  **`analyze_last_session(car=None, track=None, specific_corner=None, symptom=None, corner_phase=None)`**:
    *   Resolves the driver's latest Garage 61 lap and fastest comparison lap,
        downloads 60 Hz CSV telemetry, resamples onto a 1.0 m spatial grid, and
        computes 15 deterministic vehicle-dynamics metrics.
    *   **Strict Driver-First Decision Gate**:
        *   If `allow_setup_adjustments` is `false` (`technique_fault_isolated`
            is `true`), **hold garage setup changes** and deliver clear *"You
            vs. Benchmark"* driving cues using clean motorsport terms (no
            algebra or formulas).
        *   Only when `allow_setup_adjustments` is `true` should you recommend
            car setup changes from `setup_recommendations`.
2.  **`query_setup_guide(corner_phase, symptom, component=None)`**:
    *   Offline ChromaDB vector RAG lookup over the *Learn Car Setup for
        iRacing* corpus (`corner_phase`: `entry` | `mid` | `exit` | `general`;
        `symptom`: `understeer` | `oversteer` | `tire_wear` | `bottoming` |
        `general`; optional `component`: `arb` | `springs` | `dampers_low` |
        `dampers_fast` | `diff` | `camber_toe` | `brake_bias` | `aero_rake`).
3.  **Garage 61 OpenAPI v1 Read Tools (`g61_*`)**:
    *   Catalog: `g61_find_car_groups`, `g61_find_cars`, `g61_find_tracks`,
        `g61_find_platforms`
    *   Events & Laps: `g61_find_events`, `g61_get_event`, `g61_find_laps`,
        `g61_get_lap`, `g61_get_lap_csv`, `g61_get_lap_ghost`
    *   User & Teams: `g61_get_me`, `g61_get_accounts`, `g61_get_statistics`,
        `g61_find_teams`, `g61_get_team`, `g61_get_team_statistics`

## Authentication (`GARAGE61_API_KEY`)

*   `query_setup_guide` runs completely offline with no API key required.
*   `analyze_last_session` and `g61_*` tools require `GARAGE61_API_KEY` for
    `https://garage61.net/api/v1`.
*   If `GARAGE61_API_KEY` is missing or returns HTTP 401/403, never ask the user
    to paste their token in chat. Instead, emit a secure credential card on its
    own line so Antigravity stores it as a proxy-swapped HTTP secret:

    `<credential-card kind="http_secret" label="Garage 61 API Key" allowed-hosts="garage61.net" env-var="GARAGE61_API_KEY" reason="Authenticate Garage 61 API v1 requests for telemetry and lap analysis in the iRacing Coach MCP server."></credential-card>`
