#!/usr/bin/env bash
# Creates the venv, installs deps, and prints a readiness table. Safe to re-run.
# A failed install does not abort: the table is the whole point of running this,
# and it is most useful precisely when something is missing.
set -uo pipefail

cd "$(dirname "$0")"

GREEN=$'\033[32m'
RED=$'\033[31m'
YELLOW=$'\033[33m'
RESET=$'\033[0m'

rows=()
ready=0

check() {
  local name=$1 status=$2 detail=$3
  local colour=$GREEN
  case $status in
    MISSING) colour=$RED; ready=1 ;;
    WARN) colour=$YELLOW ;;
  esac
  rows+=("$(printf '%-10s %s%-8s%s %s' "$name" "$colour" "$status" "$RESET" "$detail")")
}

PY=${PYTHON:-python3}
venv_note=""
if ! command -v "$PY" >/dev/null; then
  venv_note="no $PY on PATH"
else
  # A failed `python3 -m venv` still leaves a working interpreter behind with no
  # pip in it, so probe pip rather than the directory or the interpreter.
  if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    rm -rf .venv
    "$PY" -m venv .venv >/dev/null 2>&1 || venv_note="venv creation failed; on ubuntu: sudo apt install python3-venv"
  fi
fi

if [[ -z $venv_note ]]; then
  . .venv/bin/activate
  python -m pip install --upgrade pip --quiet
  python -m pip install -r requirements.txt --quiet
  python -m pip install -e . --quiet --no-deps

  # torch is not in requirements.txt: the wheel has to match the local CUDA, and
  # torch-geometric refuses to build until torch is already importable.
  if ! python -c "import torch" 2>/dev/null; then
    echo "installing torch (cu121 wheels)"
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu121 --quiet
  fi
  if ! python -c "import torch_geometric" 2>/dev/null; then
    echo "installing torch-geometric"
    python -m pip install torch_geometric --quiet
  fi
fi

if [[ -n $venv_note ]]; then
  check python MISSING "$venv_note"
else
  pyver=$(python -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
  if python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    check python OK "$pyver"
  else
    check python MISSING "$pyver, need 3.10+"
  fi
fi

if command -v java >/dev/null; then
  jver=$(java -version 2>&1 | head -1 | sed 's/.*version "\([^"]*\)".*/\1/')
  major=${jver%%.*}
  if ((major >= 17)); then
    check jdk OK "$jver"
  else
    check jdk WARN "$jver, joern wants 17+"
  fi
else
  check jdk MISSING "install openjdk-21-jdk"
fi

if command -v joern-parse >/dev/null && command -v joern-export >/dev/null; then
  check joern OK "$(command -v joern-parse)"
else
  check joern MISSING "joern-parse/joern-export not on PATH, see https://docs.joern.io/installation"
fi

if python -c "import torch" 2>/dev/null; then
  tver=$(python -c "import torch; print(torch.__version__)")
  if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    gpu=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    vram=$(python -c "import torch; print(round(torch.cuda.get_device_properties(0).total_memory / 2**30))")
    check cuda OK "$gpu, ${vram} GiB, torch $tver"
  else
    check cuda WARN "no gpu visible, torch $tver, cpu-only training will be slow"
  fi
else
  check cuda MISSING "torch not importable"
fi

if python -c "import torch_geometric" 2>/dev/null; then
  check pyg OK "$(python -c 'import torch_geometric; print(torch_geometric.__version__)')"
else
  check pyg MISSING "torch-geometric not importable"
fi

echo
printf '%s\n' "${rows[@]}"
echo
if ((ready)); then
  echo "not ready: resolve the MISSING rows above"
else
  echo "ready. activate with: . .venv/bin/activate"
fi
exit $ready
