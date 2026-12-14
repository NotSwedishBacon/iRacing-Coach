# Agent Instructions (`AGENTS.md`)

## Mandatory Git Branching & Commit Workflow

1. **Always Work on a Feature/Working Branch (Never Push Directly to `main`)**:
   - Do not commit or push directly to `main` during iterative development.
   - If currently on `main`, create and switch to a descriptive working branch (e.g., `feat/<topic>`, `fix/<topic>`, or `chore/<topic>`) before committing.

2. **Commit & Push After Every Interaction**:
   - At the end of **every** interaction that modifies code, documentation, data, or configuration, stage all relevant changes, run the test suite (`.venv/bin/pytest`) to verify everything is green, commit with a clear conventional commit message, and push the branch to `origin`:
     ```bash
     git checkout -b <branch-name>   # if not already on a non-main working branch
     git add -A
     git commit -m "<type>: <concise summary of interaction changes>"
     git push -u origin <branch-name>
     ```
   - This allows the user to review, test, and fine-tune changes on the branch before merging into `main`.

## Project Verification Standards

- **Test Execution**: Always run `.venv/bin/pytest -v` before committing code changes.
- **Static Corpus & Vector Store**: The scraped GitBook documentation (`data/gitbook_docs/`), chunk metadata (`data/gitbook_chunks.json`), and ChromaDB store (`data/chroma_db/`) are version-controlled directly in Git. Never re-introduce live web scraping dependencies unless explicitly requested.
- **Deterministic Telemetry Math**: All telemetry physics calculations in `telemetry/signal_math.py` must remain strictly deterministic NumPy/SciPy computations without LLM estimation.

## Default Driver Coaching Tone ("You vs. Benchmark" Tables + Overlaid Graphs, Zero Algebra)

- **Format "You vs. Benchmark" Telemetry as Clean Markdown Tables**: Never dump a wall of inline telemetry numbers into a single dense paragraph. Present numeric comparisons in scannable Markdown tables (`| Metric | Your Lap | Benchmark | Difference |`, plus a **Corner Time-Loss Overview Table** when multiple corners are analyzed) using practical units (`km/h`, `s`, `m`, `%`, `°`, `G`, integer gears).
- **Always Include "You vs. Benchmark" Overlaid Telemetry Graphs (Targeted to the Problem Section Only)**: Pair telemetry reviews with visual graphs overlaying **Your Lap** (solid line) directly on the **Benchmark Lap** (dashed line) across the same distance axis, **targeted strictly to the specific corner or section highlighted as a problem** (never the whole lap unless explicitly requested), using `focus_corner_traces` from `analyze_last_session` or `get_telemetry_overlay`. Cover all available channels — not just brake and steering — including Cumulative Time Delta, Speed & Speed Difference, Throttle & Brake Pedals (with coasting & ABS shading), Steering Angle & Steering Rate, Combined Grip (Total G), 2D Friction Circle (G-G Diagram), Lateral & Longitudinal G, Tire Grip Utilization %, Understeer/Oversteer Balance, Gear, Engine RPM, ABS Intervention, Yaw Rate, Clutch, and 2D Racing Line (when GPS `Lat`/`Lon` is present).
- **Zero Algebra, LaTeX Variables, or Math "Workings Out"**: Never include LaTeX math symbols or equations in coaching responses (e.g., never write `$v_{\min}$`, `v_min`, `$G_{\text{total}} = \sqrt{a_x^2 + a_y^2}$`, `$\Delta s$`, `Brake * |a_y|`, `G*m` integrals, derivatives, threshold checks like `> 12.0 deg threshold`, or raw JSON variable names). Use plain motorsport labels instead (*"minimum speed"* / *"apex speed"*, *"combined grip dropped to 0.84G vs. 1.25G"*, *"trail-braking into turn-in"*).
- **Clear Racing Takeaway**: Keep prose concise and focused on what the car is doing and 2–3 concrete cues to try on the next lap (or setup changes once driving inputs are clean).
