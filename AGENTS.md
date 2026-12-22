# Agent Instructions (`AGENTS.md`)

## Mandatory Git Branching & Commit Workflow

1. **Always Work on a Feature/Working Branch (Never Push Directly to `main`)**:
   - Do not commit or push directly to `main` during iterative development.
   - If currently on `main`, create and switch to a descriptive working branch (e.g., `feat/<topic>`, `fix/<topic>`, or `chore/<topic>`) before committing.

2. **Sync `lovely-track-data` Submodule Before Every Commit**:
   - Before staging and committing changes, always check for upstream updates to the `Lovely-Sim-Racing/lovely-track-data` submodule (`vendor/lovely-track-data`, symlinked at `data/track_data`):
     ```bash
     git submodule update --remote vendor/lovely-track-data
     ```
   - Include any resulting submodule pointer update in the commit (and re-run `.venv/bin/pytest -v` after updating to verify track corner loading stays green).

3. **Commit & Push After Every Interaction**:
   - At the end of **every** interaction that modifies code, documentation, data, or configuration, check for submodule updates, stage all relevant changes, run the test suite (`.venv/bin/pytest -v`) to verify everything is green, commit with a clear conventional commit message, and push the branch to `origin`:
     ```bash
     git checkout -b <branch-name>   # if not already on a non-main working branch
     git submodule update --remote vendor/lovely-track-data
     .venv/bin/pytest -v
     git add -A
     git commit -m "<type>: <concise summary of interaction changes>"
     git push -u origin <branch-name>
     ```
   - This allows the user to review, test, and fine-tune changes on the branch before merging into `main`.

## Project Verification Standards

- **Test Execution**: Always run `.venv/bin/pytest -v` before committing code changes.
- **Static Corpus & Vector Store**: The scraped GitBook documentation (`data/gitbook_docs/`), chunk metadata (`data/gitbook_chunks.json`), and ChromaDB store (`data/chroma_db/`) are version-controlled directly in Git. Never re-introduce live web scraping dependencies unless explicitly requested.
- **Deterministic Telemetry Math**: All telemetry physics calculations in `telemetry/signal_math.py` must remain strictly deterministic NumPy/SciPy computations without LLM estimation.

## Coaching Communication Standards

- **Plain-English Driver Feel (Math Under the Hood, Feel on Top)**: Keep deterministic telemetry math strictly behind the scenes. Always translate telemetry diagnoses into plain driving language describing what the driver's feet, hands, and the car actually did on track.
- **Intuitive Numbers Only**: Use concrete, immediately understandable numbers — time lost in seconds (`0.5 s`), speed differences (`10 kph`), distances in **car lengths** (1 car length ≈ `4.5–5 m`) or simple meters, and simple pedal feel (*"a light 10% brush of brake"*, *"half throttle"*).
- **No Raw Telemetry Math Jargon or LaTeX**: Do not quote abstract telemetry math units (`%/m`, `G*m`, `G-sum`, `R^2`, `RMS`, `%/s`, rise-time decimals) or LaTeX/algebraic formulas unless the user explicitly asks to see the raw math.

## Graph & Visualization Standards

- **Font**: Whenever the user requests graphs or telemetry visualizations, use `Nunito Sans` everywhere there is text (HTML/CSS, legends, readouts, axis labels, and `<canvas>`/`<svg>` text), with a minimum font size of `14px`.
- **Plot All Included Data**: If a telemetry channel or metric is included in a graph's readout or summary, it must also be plotted on the graph itself.
