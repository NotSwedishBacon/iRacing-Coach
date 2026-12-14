# iRacing Setup RAG & Telemetry Engineering MCP Server (`iracing-engineer-mcp`)

A production-ready **Model Context Protocol (MCP)** server that combines **Garage61 60 Hz telemetry ingestion**, a **deterministic NumPy/SciPy vehicle dynamics engine**, and a **ChromaDB Vector RAG** built from the [Learn Car Setup for iRacing GitBook](https://learnsetup.gitbook.io/learn-car-setup-for-iracing).

Designed around an approachable, data-driven **Race Engineer & Driver Coach** persona, the server enforces a strict **Driver-First Engineering Decision Gate**: it mathematically isolates driver input flaws from mechanical balance limitations, presents clear **"You vs. Benchmark"** telemetry numbers in plain motorsport language (without algebra, LaTeX variables, or formula workings-out), and holds garage setup adjustments until driving inputs are verified clean.

---

## 1. Repository Structure

```text
iracing-engineer-mcp/
├── README.md
├── pyproject.toml
├── .env.example
├── config.py
├── data/
│   ├── gitbook_docs/         # Complete 18-page Markdown corpus from learnsetup.gitbook.io
│   ├── gitbook_chunks.json   # Pre-chunked & metadata-tagged corpus (139 chunks)
│   └── chroma_db/            # Pre-ingested ChromaDB vector store (`all-MiniLM-L6-v2`)
├── scraper/
│   └── ingest_rag.py         # Markdown ## / ### / #### chunker & metadata classifier
├── telemetry/
│   ├── g61_client.py         # Authenticated Garage61 API v1 client & 60 Hz CSV parser
│   ├── signal_math.py        # 1.0m SciPy spatial resampling & 15 deterministic physics checks
│   ├── track_sectors.py      # Pre-mapped corners (Spa, Nürburgring GP, Watkins Glen, Road America) + |a_y| > 0.5G auto-segmentation
│   └── visualizer.py         # Full-channel You-vs-Benchmark overlay trace extractor, SVG & interactive HTML dashboard renderer
├── rag/
│   └── vector_store.py       # Persistent ChromaDB vector store (`all-MiniLM-L6-v2`) & query interface
├── mcp_server/
│   ├── server.py             # FastMCP("iracing-setup-engineer") tools & decision gate orchestration
│   └── persona_prompts.py    # Plain-English coaching prompt, You-vs-Benchmark Markdown tables & diagnostics translator
└── tests/
    ├── test_math.py          # Synthetic telemetry unit tests for deterministic physics checks
    └── test_server.py        # RAG ingestion, Garage61 API client, visualizer, and MCP decision gate tests
```

---

## 2. Installation & Configuration

### Prerequisites
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A [Garage61](https://garage61.net) Personal Access / Bearer Token

### Setup

```bash
# 1. Create and activate a virtual environment
uv venv .venv
source .venv/bin/activate

# 2. Install dependencies
uv pip install -e .

# 3. Configure environment variables
cp .env.example .env
```

Edit `.env` and set your Garage61 bearer token:

```ini
GARAGE61_API_KEY=your_garage61_bearer_token_here
CHROMA_DB_PATH=./data/chroma_db
GITBOOK_CACHE_DIR=./data/gitbook_docs
```

---

## 3. Vector RAG Ingestion (`data/gitbook_docs/` -> ChromaDB)

All 18 pages from `https://learnsetup.gitbook.io/learn-car-setup-for-iracing` are pre-scraped and committed directly under `./data/gitbook_docs/`.

`scraper/ingest_rag.py` splits the Markdown files on `##`, `###`, and `####` headers (producing 139 setup chunks), tags every chunk with structured metadata (`phase`, `symptom`, `component`), embeds them with `all-MiniLM-L6-v2`, and persists them to `./data/chroma_db` (which also auto-populates on first query if empty):

```bash
python -m scraper.ingest_rag
```

Each chunk is tagged with:
- **`phase`**: `"entry"`, `"mid"`, `"exit"`, or `"general"`
- **`symptom`**: `"understeer"`, `"oversteer"`, `"tire_wear"`, `"bottoming"`, or `"general"`
- **`component`**: `"arb"`, `"springs"`, `"dampers_low"`, `"dampers_fast"`, `"diff"`, `"camber_toe"`, `"brake_bias"`, `"aero_rake"`

---

## 4. Deterministic Telemetry Physics Engine (`telemetry/signal_math.py`)

Both the user's latest lap and the fastest comparison lap (team lap first, falling back to fastest clean public lap) are interpolated onto a common **1.0-meter spatial distance axis** $s \in [0, \text{TrackLength}]$ using `scipy.interpolate.interp1d`.

For every corner sector, the engine computes **15 deterministic physics checks & metrics**:

| Check / Metric | Mathematical Definition | Fault Threshold / Output | Flagged Diagnosis |
| :--- | :--- | :--- | :--- |
| **1. Braking Rate** | Initial rise time $\Delta t_{\text{rise}}$ to reach $\ge 80\%$ brake pressure | `user_rise > ref_rise + 0.10s` | `lazy brake hit` (`lazy_brake_hit`) |
| **2. Trail-Off Gradient** | Peak release rate $\left|\frac{d\,\text{Brake}}{ds}\right|$ between turn-in and apex | `> 10%/m` release rate vs smooth bleed | `abrupt brake release unweighting front axle` (`trail_off_warning`) |
| **3. Coasting / Hesitation** | Contiguous meters where `Brake < 0.05` and `Throttle < 0.05` | `user_coast > ref_coast + 8.0m` | `dead-time coasting` (`dead_time_coasting`) |
| **4. Friction Circle (G-Sum)** | Combined acceleration $G_{\text{total}} = \sqrt{a_x^2 + a_y^2}$ in transition | $G_{\text{total}} < 1.0\text{G}$ during pedal transition | `G-sum sag during pedal transition` (`g_sum_sag`) |
| **5. Steering Scrub Index** | Excess lock $\Delta \delta = |\delta_{\text{user}}| - |\delta_{\text{ref}}|$ from turn-in to apex | $\Delta \delta > 12^\circ$ and $v_{\text{min, user}} < v_{\text{min, ref}}$ | `steering scrub / thermal understeer` (`steering_scrub`) |
| **6. Apex Delta** | Minimum speed delta $\Delta v_{\text{min}}$ and spatial offset $\Delta s_{\text{apex}}$ | $\Delta s_{\text{apex}} < -10.0\text{m}$ | `early apex pinch choking exit` (`early_apex_pinch`) |
| **7. Exit Traction** | Steering wheel angle $|\delta|$ when throttle crosses $50\%$ | $|\delta| > 25^\circ$ | `premature throttle application with excessive lock` (`premature_throttle_lock`) |
| **8. Phase Time Loss ($\Delta t$)** | Spatial integral $\int_{s_1}^{s_2} \left(\frac{1}{v_{\text{user}}(s)} - \frac{1}{v_{\text{ref}}(s)}\right) ds$ | Entry, Mid, Exit, and Straight Carry $\Delta t$, plus top 3 time-loss corners | `time_loss_entry_s`, `time_loss_mid_s`, `time_loss_exit_s`, `time_loss_straight_s` |
| **9. Braking Point & Trail Overlap** | Onset offset $\Delta s_{\text{brake}}$ and overlap integral $I_{\text{trail}} = \int \text{Brake}(s)\cdot |a_y(s)|\,ds$ | $\Delta s_{\text{brake}} < -12\text{m}$ (early), $> +10\text{m}$ (late), or $I_{\text{trail}} < 0.35\,I_{\text{ref}}$ | `early_braking_overslow`, `late_braking_overshoot`, `missing_trail_brake_overlap` |
| **10. Steering Smoothness / Sawing** | RMS steering rate $\sqrt{\frac{1}{N}\sum (d\delta/dt)^2}$ and direction reversals | $\ge 4$ reversals and $\ge \text{ref} + 3$ | `mid-corner steering sawing / micro-corrections` (`steering_sawing`) |
| **11. Throttle Progression / Pumping** | Cumulative negative drops $\sum \max(0, -d\,\text{Throttle}/ds)$ post-apex | $> 15\%$ cumulative drop before WOT | `post-apex throttle pumping / hesitation` (`throttle_pumping`) |
| **12. Kinematic Curvature & Counter-Steer** | Curvature $\kappa = a_y / v^2$, ratio $K_{\text{us}} = |\delta|/(L|\kappa|)$, and $\text{sign}(\delta)\neq\text{sign}(a_y)$ | $\ge 6\text{m}$ opposite lock at $|a_y| \ge 0.4\text{G}$ | `snap oversteer requiring counter-steer correction` (`snap_oversteer_countersteer`) |
| **13. Friction Ellipse Utilization %** | $\eta_{\text{grip}} = \sqrt{(a_x/G_{x,\max})^2 + (a_y/G_{y,\max})^2} \times 100\%$ | Normalized against 98th-percentile reference lap envelope | `user_grip_utilization_pct`, `ref_grip_utilization_pct` |
| **14. V-Style vs. U-Style Exit Trade-Off** | Apex $\Delta v_{\text{min}}$ vs track-out $\Delta v_{\text{exit}}$ and full-throttle offset $\Delta s_{\text{WOT}}$ | $\Delta v_{\text{min}} > +1.0\text{ m/s}$, $\Delta v_{\text{exit}} < -1.5\text{ m/s}$, $\Delta s_{\text{WOT}} > +10\text{m}$ | `over-charged apex speed compromising exit acceleration` (`overslow_exit_compromise`) |
| **15. ABS & Mid-Corner Downshifts** | ABS active distance and downshifts executed after turn-in (`Gear`, `ABSActive`) | ABS $> 15\text{m}$ or $\ge 1$ late downshift after turn-in | `excessive_abs_intervention`, `late_mid_corner_downshift` |

---

## 5. Registering the MCP Server in Antigravity, Claude Desktop & Cursor

### Exposed MCP Tools
1. **`analyze_last_session(car: str = None, track: str = None, specific_corner: int = None, include_traces: bool = True)`**
   - Resolves the user's latest lap and the fastest reference lap from Garage61, downloads 60 Hz CSV streams, aligns them onto a 1.0m distance grid, and runs all 15 deterministic physics checks.
   - Returns ready-to-render **You vs. Benchmark Markdown comparison tables** (`comparison_tables` & `coaching_diagnostics`) plus spatially-aligned **focus-corner overlay traces** (`focus_corner_traces`) across all available telemetry channels.
   - **Decision Gate**:
     - If driving faults are detected (`technique_fault_isolated: true`), sets `allow_setup_adjustments: false` and returns only driver coaching diagnostics.
     - If driving inputs are clean (`technique_fault_isolated: false`), sets `allow_setup_adjustments: true` and attaches targeted setup adjustments from the GitBook RAG.
2. **`get_telemetry_overlay(car=None, track=None, specific_corner=None, start_m=None, end_m=None, user_lap_id=None, reference_lap_id=None, channels=None, max_corners=1, max_points=160, include_svg=False, include_html=False, output_html_path=None)`**
   - Extracts spatially-aligned **Your Lap overlaid on Benchmark Lap** traces targeted **only** to the highlighted problem corner or `[start_m, end_m]` section (never the whole lap) across up to 20 telemetry & physics channels (Cumulative Time Delta, Speed, Speed Delta, Combined Pedals, Brake, Throttle, Steering Angle, Steering Rate, Combined Grip / Total G, 2D Friction Circle G-G Diagram, Lateral & Longitudinal G, Tire Grip Utilization %, Understeer/Oversteer Balance, Gear, RPM, ABS Intervention, Yaw Rate, Clutch, and 2D GPS Racing Line).
   - Supports deterministic pure-Python multi-panel SVG rendering (`include_svg=True`) and a theme-aware interactive HTML Telemetry Overlay Dashboard (`include_html=True` / `output_html_path`).
3. **`query_setup_guide(corner_phase: str, symptom: str, component: str = None)`**
   - Direct vector store RAG lookup for mechanical or aerodynamic setup adjustments.
4. **Garage 61 OpenAPI v1 Coverage (16 Core Driving, Content & Team Read Endpoints)**:
   - Core driving, catalog, user, and team read operations in the [Garage 61 OpenAPI v1 specification](https://garage61.net/api/openapi/v1.json) are exposed as dedicated MCP tools (`g61_*`) and `Garage61Client` methods:
     - **Catalog (`cars`, `car-groups`, `tracks`, `platforms`)**: `g61_find_car_groups`, `g61_find_cars`, `g61_find_tracks`, `g61_find_platforms`
     - **Events & Laps**: `g61_find_events`, `g61_get_event`, `g61_find_laps`, `g61_get_lap`, `g61_get_lap_csv`, `g61_get_lap_ghost`
     - **Current User (`/me`)**: `g61_get_me`, `g61_get_accounts`, `g61_get_statistics`
     - **Teams & Statistics**: `g61_find_teams`, `g61_get_team`, `g61_get_team_statistics`

### Google Antigravity Chat (`.agents/environment.json` & `~/.gemini/config/mcp_config.json`)

This repository ships with `.agents/environment.json` (`bash .agents/scripts/setup-mcp-env.sh`) and `.agents/skills/iracing-engineer-mcp/SKILL.md`:
- In **Antigravity Cloud / Projects**, every new session automatically creates `.venv`, warms the ChromaDB ONNX embedding cache, and registers `iracing-setup-engineer` in `~/.gemini/config/mcp_config.json`.
- On **Antigravity Desktop / CLI**, run `bash .agents/scripts/setup-mcp-env.sh` once from the repository root to install dependencies and register the MCP server in `~/.gemini/config/mcp_config.json`.
- Store `GARAGE61_API_KEY` securely via Antigravity's credential prompt (`allowed-hosts="garage61.net"`) or `.env`.

### Claude Desktop Configuration (`claude_desktop_config.json`)

Add the following entry to your `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`, Windows: `%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "iracing-setup-engineer": {
      "command": "/absolute/path/to/iRacing-Coach/.venv/bin/python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/iRacing-Coach",
      "env": {
        "GARAGE61_API_KEY": "your_garage61_bearer_token_here",
        "CHROMA_DB_PATH": "/absolute/path/to/iRacing-Coach/data/chroma_db",
        "GITBOOK_CACHE_DIR": "/absolute/path/to/iRacing-Coach/data/gitbook_docs"
      }
    }
  }
}
```

### Cursor Configuration (`.cursor/mcp.json`)

Create or update `.cursor/mcp.json` in your workspace (or `~/.cursor/mcp.json` globally):

```json
{
  "mcpServers": {
    "iracing-setup-engineer": {
      "command": "/absolute/path/to/iRacing-Coach/.venv/bin/python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/absolute/path/to/iRacing-Coach",
      "env": {
        "GARAGE61_API_KEY": "your_garage61_bearer_token_here",
        "CHROMA_DB_PATH": "./data/chroma_db",
        "GITBOOK_CACHE_DIR": "./data/gitbook_docs"
      }
    }
  }
}
```

---

## 6. Running Unit Tests

Run the synthetic telemetry math and MCP server test suite with `pytest`:

```bash
.venv/bin/pytest -v
```

---

## ❤️ Acknowledgments & Special Thanks — Martin Crisp

> **This project would not be possible without the extensive and tireless research and work by [Martin Crisp](https://learnsetup.gitbook.io/learn-car-setup-for-iracing).**
>
> All vehicle setup theory, weight-transfer fundamentals, and handling cheat-sheet recommendations powering this server's RAG knowledge base are drawn from his comprehensive guide, **[Learn Car Setup for iRacing](https://learnsetup.gitbook.io/learn-car-setup-for-iracing)**. We thank him enormously for his generosity and lasting contributions to the sim racing community.

