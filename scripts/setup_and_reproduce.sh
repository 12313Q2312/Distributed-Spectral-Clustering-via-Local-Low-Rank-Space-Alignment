#!/usr/bin/env bash
# Fail-fast, global-Python-safe Linux/macOS setup and reproduction script for LLFA V7.
set -euo pipefail

STAGE="${1:-check}"
VENV_DIR="${VENV_DIR:-.venv}"
DATA_DIR="${DATA_DIR:-../llfa-data}"
OFFLINE_FLAG="${OFFLINE_FLAG:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

resolve_python() {
  if [[ -n "${PYTHON_EXE:-}" ]]; then
    echo "$PYTHON_EXE"
    return
  fi
  for cand in python3.12 python3.13 python3.11 python3.14 python3.10 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; v=sys.version_info; sys.exit(0 if (v.major==3 and 10<=v.minor<15) else 1)' 2>/dev/null; then
        command -v "$cand"
        return
      fi
    fi
  done
  if command -v uv >/dev/null 2>&1; then
    if uv_py="$(uv python find 3.12 2>/dev/null)"; then
      echo "$uv_py"
      return
    fi
  fi
  echo "ERROR: No compatible Python (>=3.10,<3.15) found. Install Python 3.12 or set PYTHON_EXE=/path/to/python." >&2
  exit 1
}

BASE_PY="$(resolve_python)"
echo "[1/4] Selected base Python: $BASE_PY ($("$BASE_PY" -V))"

VENV_PY="$VENV_DIR/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "[2/4] Creating isolated virtual environment at: $VENV_DIR"
  "$BASE_PY" -m venv "$VENV_DIR"
fi

if [[ ! -x "$VENV_PY" ]]; then
  echo "ERROR: Virtual environment creation failed ($VENV_PY missing). Global Python was NOT modified." >&2
  exit 1
fi

# Hard isolation guard before touching pip
"$VENV_PY" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 99)'

echo "[3/4] Installing locked V7 dependencies into isolated .venv and running pip check..."
PIP_EXTRA=()
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  PIP_EXTRA+=(--index-url "$PIP_INDEX_URL")
fi
"$VENV_PY" -m pip install --timeout 60 --retries 5 "${PIP_EXTRA[@]}" -r requirements-v7.txt
"$VENV_PY" -m pip check

if [[ "$STAGE" == "setup-only" ]]; then
  echo "[DONE] Isolated environment ready at $VENV_PY"
  exit 0
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_ROOT="${OUTPUT_ROOT:-$(dirname "$REPO_ROOT")/llfa-repro-$STAMP}"

echo "[4/4] Running stage '$STAGE' (outputs -> $OUT_ROOT)..."
if [[ "$STAGE" == "check" || "$STAGE" == "paper" || "$STAGE" == "all" ]]; then
  "$VENV_PY" -m unittest discover -s tests -v
  "$VENV_PY" -O -m unittest discover -s tests -v
  "$VENV_PY" reproduce.py --mode check-v7 --offline
  "$VENV_PY" reproduce.py --mode smoke-v7 --offline --output "$OUT_ROOT/llfa-smoke"
fi

if [[ "$STAGE" == "paper" || "$STAGE" == "all" ]]; then
  "$VENV_PY" reproduce.py --mode paper-v7 --offline --output "$OUT_ROOT/llfa-paper"
  "$VENV_PY" reproduce.py --mode figures-v7 --input "$OUT_ROOT/llfa-paper" --output "$OUT_ROOT/llfa-figures"
fi

if [[ "$STAGE" == "large" || "$STAGE" == "all" ]]; then
  if [[ -n "$OFFLINE_FLAG" ]]; then
    "$VENV_PY" reproduce.py --mode large-v7 --offline --data-dir "$DATA_DIR" --output "$OUT_ROOT/llfa-large"
  else
    "$VENV_PY" reproduce.py --mode large-v7 --data-dir "$DATA_DIR" --output "$OUT_ROOT/llfa-large"
  fi
fi

echo "[SUCCESS] Stage '$STAGE' completed cleanly."
