#!/usr/bin/env bash
# Idempotent, non-interactive Antigravity environment setup for iracing-engineer-mcp.
# Installs Python dependencies, warms up the ChromaDB ONNX embedding cache, and
# registers the `iracing-setup-engineer` stdio MCP server in ~/.gemini/config/mcp_config.json.

set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# 0. Initialize git submodules (e.g. vendor/lovely-track-data for data/track_data symlink)
if [[ -f ".gitmodules" ]] && command -v git >/dev/null 2>&1; then
  git submodule update --init --recursive || true
fi

# 1. Ensure non-interactive bash shells source PATH updates cleanly
if [[ -f "${HOME}/.bashrc" ]]; then
  sed -i '/case \$- in/,/esac/d' "${HOME}/.bashrc" 2>/dev/null || true
fi
touch "${HOME}/.bashrc"
PATH_LINE="export PATH=\"${REPO_ROOT}/.venv/bin:\$PATH\""
grep -qxF "${PATH_LINE}" "${HOME}/.bashrc" || echo "${PATH_LINE}" >> "${HOME}/.bashrc"

# 2. Create virtual environment and install dependencies idempotently
if command -v uv >/dev/null 2>&1; then
  uv venv --allow-existing .venv
  # On Linux CPU-only hosts, pre-install CPU PyTorch so we skip 2.5GB+ CUDA wheels
  if [[ "$(uname -s)" == "Linux" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
    if ! .venv/bin/python -c "import torch" >/dev/null 2>&1; then
      uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu || true
    fi
  fi
  uv pip install --python .venv/bin/python -e .
else
  if [[ ! -x ".venv/bin/python" ]]; then
    python3 -m venv .venv
  fi
  .venv/bin/pip install --no-input -e .
fi

# 3. Pre-warm ChromaDB ONNX `all-MiniLM-L6-v2` weights so RAG queries match committed vectors immediately
.venv/bin/python - <<'PY'
try:
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    onnx_ef = ONNXMiniLM_L6_V2()
    if not onnx_ef.DOWNLOAD_PATH.exists():
        onnx_ef(["warmup"])
except Exception as exc:
    print(f"Warning: ONNX warmup skipped ({exc}); deterministic fallback remains available.")
PY

# 4. Idempotently register `iracing-setup-engineer` in ~/.gemini/config/mcp_config.json
MCP_CONFIG_DIR="${HOME}/.gemini/config"
MCP_CONFIG_FILE="${MCP_CONFIG_DIR}/mcp_config.json"
mkdir -p "${MCP_CONFIG_DIR}"

.venv/bin/python - "${MCP_CONFIG_FILE}" "${REPO_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
repo_root = Path(sys.argv[2]).resolve()

data: dict = {}
if config_path.exists():
    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}

mcp_servers = data.get("mcpServers")
if not isinstance(mcp_servers, dict):
    mcp_servers = {}
    data["mcpServers"] = mcp_servers

mcp_servers["iracing-setup-engineer"] = {
    "command": "/bin/bash",
    "args": [
        "-c",
        f'cd "{repo_root}" && exec "{repo_root}/.venv/bin/python" -m mcp_server.server',
    ],
    "env": {
        "CHROMA_DB_PATH": str(repo_root / "data" / "chroma_db"),
        "GITBOOK_CACHE_DIR": str(repo_root / "data" / "gitbook_docs"),
        "ANONYMIZED_TELEMETRY": "False",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    },
}

config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
