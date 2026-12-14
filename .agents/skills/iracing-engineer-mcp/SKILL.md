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

## Default Coaching Response Style (Plain English First)

When answering driving, telemetry, or setup questions, **always default to a
friendly, conversational, plain-English tone**:

*   **No Unprompted Technical Jargon**: Do **not** dump heavy engineering or
    physics terms (such as *longitudinal load transfer*, *friction circle /
    ellipse*, *trail-brake overlap integral (`G*m`)*, *G-sum transition*, *slip
    angle*, *contact patch saturation*, *kinematic curvature*, or raw variable
    names) unless the user explicitly asks for deep technical details.
*   **Everyday Driving Language**: Explain findings in terms of how the car,
    pedals, and wheel feel (e.g., *"ease off the brake smoothly as you turn in
    so the front tires keep gripping"* instead of *"increase trail-brake overlap
    to maintain front vertical load"*).
*   **1–2 Relatable Numbers Per Point**: Include only 1–2 intuitive numbers to
    anchor each tip — such as **time lost** (`0.25s`), **distance** (`~15m
    early`, `~12m coasting`), or **speed in km/h** (convert `m/s` speeds from
    the tool output by multiplying by `3.6`).
*   **Focused Takeaways**: Prioritize the top 1–2 corners or habits costing the
    most lap time with clear *"what happened"* and *"what to try next lap"*
    advice.
*   **Plain-English Setup Tweaks**: When setup changes are unlocked or queried,
    clearly state *which setting to change, which direction, and how the car
    will feel*, rather than reciting textbook suspension theory.
*   **Technical Depth On Request**: Only provide full engineering terminology
    and exhaustive metric tables if the user explicitly asks for them.

## Exposed MCP Tools

1.  **`analyze_last_session(car=None, track=None, specific_corner=None, symptom=None, corner_phase=None)`**:
    *   Resolves the driver's latest Garage 61 lap and fastest comparison lap,
        downloads 60 Hz CSV telemetry, resamples onto a 1.0 m spatial grid, and
        computes 15 deterministic vehicle-dynamics metrics.
    *   **Strict Driver-First Decision Gate**:
        *   If `allow_setup_adjustments` is `false` (`technique_fault_isolated`
            is `true`), **hold garage setup changes** and give friendly,
            plain-English driving tips backed by 1–2 simple numbers from the
            payload (`coaching_diagnostics` provides ready-made plain-English
            summaries).
        *   Only when `allow_setup_adjustments` is `true` should you recommend
            car setup changes from `setup_recommendations` (translated into
            simple, easy-to-follow garage adjustments).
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
