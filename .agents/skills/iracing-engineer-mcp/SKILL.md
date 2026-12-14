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

## Exposed MCP Tools

1.  **`analyze_last_session(car=None, track=None, specific_corner=None, symptom=None, corner_phase=None)`**:
    *   Resolves the driver's latest Garage 61 lap and fastest comparison lap,
        downloads 60 Hz CSV telemetry, resamples onto a 1.0 m spatial grid, and
        computes 15 deterministic vehicle-dynamics metrics.
    *   **Strict Driver-First Decision Gate**:
        *   If `allow_setup_adjustments` is `false` (`technique_fault_isolated`
            is `true`), **hold garage setup changes** and deliver candid,
            physics-grounded driving cues (Peter "Bono" Bonnington / Rob Wilson
            style) citing exact telemetry deltas from the payload.
        *   Only when `allow_setup_adjustments` is `true` should you recommend
            mechanical or aerodynamic setup changes from `setup_recommendations`.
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

## Response Formatting

*   **No Algebra or LaTeX Symbols**: Do not use algebraic notation, symbolic formulas, or LaTeX math delimiters/symbols (such as `$...$`, `$$...$$`, `\(...\)`, `\[...\]`, or rendered math expressions) in responses.
*   Explain physics, vehicle dynamics, and telemetry deltas in plain text using clear prose and concrete numbers with standard units (e.g., `12.4 m/s`, `1.8 s`, `3.2 deg`).
*   **Graphs & Telemetry Visualizations**:
    *   **Typography (`Nunito Sans`, min `18px`)**: Whenever the user requests graphs or telemetry visualizations, use `Nunito Sans` with a minimum font size of `18px` everywhere there is text (HTML/CSS elements, headers, legends, readouts, axis ticks, and `<canvas>`/`<svg>` labels).
    *   **Plot All Included Data**: Every telemetry channel or metric included in a graph's readout or legend must be plotted on the graph itself (do not display unplotted channels in hover readouts unless they are actively plotted).
