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
            plain-English driving cues (Peter "Bono" Bonnington / Rob Wilson
            style) grounded in the telemetry payload — translating raw math into
            what the driver's hands, feet, and car did on track.
        *   Only when `allow_setup_adjustments` is `true` should you recommend
            mechanical or aerodynamic setup changes from `setup_recommendations`.
2.  **`analyze_stint_braking(car=None, track=None, baseline_track=None, max_stint_laps=5, max_baseline_laps=5)`**:
    *   Pulls all complete laps from the driver's latest stint (`GET /events` +
        `GET /events/{id}`), compares the fastest lap against the fastest
        telemetry-accessible reference lap, and runs cross-session brake-pedal
        profiling (peak brake %, 10 m post-peak drop / spike-and-drop %, release
        linearity, trail-off gradient, mid-release re-applications, resting WOT
        brake drag, and ABS % of braking time) against the user's most recent
        prior stint in the same car and the reference lap.
    *   Enforces the same Driver-First Decision Gate.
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

## Live Garage 61 API & Telemetry CSV Notes

*   **User Identifiers**: `GET /events` requires the user's `slug` from `GET /me`
    (passing `user=me` returns HTTP 404 unless auto-resolved by `Garage61Client`).
    Conversely, `GET /laps` accepts `drivers=me` and rejects user slugs (HTTP 400).
*   **Car & Track Filtering**: `GET /laps` requires integer `cars` and `tracks`
    IDs (resolved from `GET /cars` and `GET /tracks`) and requires `tracks` to be
    specified. Pass `group=none` to retrieve all laps rather than only the single
    fastest lap per driver, or call `GET /events/{id}` to pull an entire stint
    (including outlaps and off-tracks) in one request.
*   **Telemetry Access & Rate Limits**: Do not pass `seeTelemetry=true` on Free
    accounts (returns HTTP 403); omit it and filter `canViewTelemetry == true`
    locally on the returned laps. `Garage61Client` automatically retries HTTP 429
    with backoff and caches `/cars`, `/tracks`, `/me`, and downloaded lap CSVs
    under `.cache/g61/`.
*   **CSV Normalization**: Live Garage 61 CSVs export `LapDistPct` (`0..1`) rather
    than `LapDist`, and boolean `ABSActive` (`True`/`False`). `normalize_telemetry_columns`
    automatically strips start/finish wraparound rows, derives `distance_m` from
    `LapDistPct` and integrated speed, and casts `abs_active` to float.
*   **Track Corner Data (`data/track_data`)**: `data/track_data` symlinks to
    `vendor/lovely-track-data/data/iracing` (git submodule of
    `Lovely-Sim-Racing/lovely-track-data`, CC BY-NC-SA 4.0). `get_track_corners()`
    loads turn maps (`LapDistPct` -> meters) from `data/track_data/` first, then
    falls back to curated `PREMAPPED_TRACKS` (including Watkins Glen `Boot` vs.
    `Classic Boot`), and finally to lateral-G auto-segmentation.

## Authentication (`GARAGE61_API_KEY`)

*   `query_setup_guide` runs completely offline with no API key required.
*   `analyze_last_session` and `g61_*` tools require `GARAGE61_API_KEY` for
    `https://garage61.net/api/v1`.
*   If `GARAGE61_API_KEY` is missing or returns HTTP 401/403, never ask the user
    to paste their token in chat. Instead, emit a secure credential card on its
    own line so Antigravity stores it as a proxy-swapped HTTP secret:

    `<credential-card kind="http_secret" label="Garage 61 API Key" allowed-hosts="garage61.net" env-var="GARAGE61_API_KEY" reason="Authenticate Garage 61 API v1 requests for telemetry and lap analysis in the iRacing Coach MCP server."></credential-card>`

## Response Formatting

*   **Plain-English Driver-Feel Coaching (Math Under the Hood, Feel on Top)**:
    *   Always compute and ground diagnoses in the deterministic telemetry math behind the scenes, but **translate** findings into plain driving language describing what the driver's feet, hands, and the car actually did on track.
    *   **Keep only intuitive track-feel numbers**: time lost in seconds (`0.5 s`), speed differences (`10 kph`), distances in **car lengths** (1 car length is roughly `4.5–5 m`) or simple meters, and simple pedal cues (*"a light 10% brush of brake"*, *"half throttle"*).
    *   **Do NOT quote abstract math units or raw telemetry jargon** (`%/m`, `G*m`, `G-sum`, `R^2`, `RMS`, attack rate in `%/s`, rise-time decimals, etc.) unless the user explicitly asks to see the underlying math.
    *   **Plain-English Translation Guide**:
        *   *Slow brake rise / low attack rate* -> "You eased onto the brake instead of hitting it firmly, so the nose took too long to load up."
        *   *High trail-off gradient / short trail band* -> "You popped off the brake too suddenly — stretch the release out over another 2 to 3 car lengths so the nose stays planted."
        *   *Low trail-brake overlap* -> "You finished braking in a straight line before turning — carry a light brush of brake into the turn to help the front bite."
        *   *Dead-time coasting* -> "You rolled for several car lengths with neither foot on a pedal, letting the car go flat mid-corner."
        *   *Steering scrub* -> "You turned the wheel past where the front tires grip, dragging the nose instead of rotating the car."
        *   *Premature throttle with steering lock* -> "You got back on the gas while the wheel was still cranked, pushing the car wide or snapping the rear on exit."
*   **No Algebra or LaTeX Symbols**: Do not use algebraic notation, symbolic formulas, or LaTeX math delimiters/symbols (such as `$...$`, `$$...$$`, `\(...\)`, `\[...\]`, or rendered math expressions) in responses.
*   **Graphs & Telemetry Visualizations**:
    *   **Typography (`Nunito Sans`, min `14px`)**: Whenever the user requests graphs or telemetry visualizations, use `Nunito Sans` with a minimum font size of `14px` everywhere there is text (HTML/CSS elements, headers, legends, readouts, axis ticks, and `<canvas>`/`<svg>` labels).
    *   **Plot All Included Data**: Every telemetry channel or metric included in a graph's readout or legend must be plotted on the graph itself (do not display unplotted channels in hover readouts unless they are actively plotted).
