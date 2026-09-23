#!/usr/bin/env bash
# Creates the venv, installs deps, and prints a readiness table.
# Stop dependent installs on failure, but still print the diagnostic table.
set -uo pipefail

cd -- "$(dirname -- "$0")" || exit 1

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
VENV_PYTHON="$PWD/.venv/bin/python"

# The version constraints.txt pins for a package.
pin() {
  sed -n "s/^$1==//p" constraints.txt
}

# True if module $1 imports at the version pinned for package $2. The CUDA
# build's local label (+cu121) is not part of the pin.
pinned_installed() {
  local got
  got=$("$VENV_PYTHON" -c "import $1; print($1.__version__.split('+')[0])" 2>/dev/null) || return 1
  [[ $got == "$(pin "$2")" ]]
}

pip_install() {
  local description=$1
  shift
  printf '\n==> %s\n' "$description"
  "$VENV_PYTHON" -m pip install "$@"
}

echo "==> Preparing virtual environment (.venv)"
venv_note=""
if [[ -L .venv ]]; then
  venv_note=".venv is a symlink; use a virtual environment inside this project"
elif [[ ! -e .venv ]]; then
  if ! command -v "$PY" >/dev/null; then
    venv_note="no $PY on PATH"
  elif ! "$PY" -c 'import os, sys; sys.exit(0 if os.name == "posix" and sys.version_info >= (3, 10) else 1)'; then
    venv_note="need Linux/WSL Python 3.10+; Windows Python is not supported"
  elif ! "$PY" -m venv .venv; then
    venv_note="venv creation failed; on ubuntu: install python3-venv, then repair .venv or move it aside and rerun"
  fi
fi

# A directory or executable alone does not establish isolation. Never fall back
# to PATH's Python, and preserve an existing environment if validation fails.
if [[ -z $venv_note ]]; then
  echo "==> Validating virtual environment"
  if [[ ! -x $VENV_PYTHON ]] || ! "$VENV_PYTHON" -c '
import os
import sys
from pathlib import Path
sys.exit(0 if (
    os.name == "posix"
    and sys.version_info >= (3, 10)
    and sys.prefix != sys.base_prefix
    and Path(sys.prefix).resolve() == Path(".venv").resolve()
) else 1)
'; then
    venv_note=".venv is not a valid Linux/WSL Python 3.10+ environment; repair it or move it aside and rerun"
  elif ! "$VENV_PYTHON" -m pip --version >/dev/null 2>&1; then
    venv_note=".venv has no working pip; repair it or move it aside and rerun"
  fi
fi

if [[ -z $venv_note ]]; then
  install_note=""
  if ! pip_install "Upgrading pip" --upgrade pip; then
    install_note="pip upgrade failed"
  elif ! pip_install "Installing requirements" -r requirements.txt; then
    install_note="requirements installation failed"
  elif ! pip_install "Installing project" -e . --no-deps; then
    install_note="project installation failed"
  fi

  # Keep torch separate for its CUDA wheel index; install torch-geometric only
  # after torch is in place. Both are held to constraints.txt, which CI also
  # installs from, and an importable build at another version is replaced:
  # "importable" alone let a venv drift from what CI tests.
  if [[ -z $install_note ]]; then
    echo "==> Checking PyTorch and torch-geometric versions"
  fi
  if [[ -z $install_note ]] && ! pinned_installed torch torch; then
    if ! pip_install "Installing PyTorch $(pin torch) (cu121 wheels)" torch -c constraints.txt --index-url https://download.pytorch.org/whl/cu121; then
      install_note="torch installation failed"
    elif ! pinned_installed torch torch; then
      install_note="torch $(pin torch) not importable after installation"
    fi
  fi
  if [[ -z $install_note ]] && ! pinned_installed torch_geometric torch_geometric; then
    if ! pip_install "Installing torch-geometric $(pin torch_geometric)" torch_geometric -c constraints.txt; then
      install_note="torch-geometric installation failed"
    elif ! pinned_installed torch_geometric torch_geometric; then
      install_note="torch-geometric $(pin torch_geometric) not importable after installation"
    fi
  fi

  if [[ -n $install_note ]]; then
    check deps MISSING "$install_note; see pip output above"
  else
    check deps OK "dependencies installed"
  fi
fi

printf '\n==> Checking Python, Java, Joern, and GPU readiness\n'
if [[ -n $venv_note ]]; then
  check python MISSING "$venv_note"
else
  if pyver=$("$VENV_PYTHON" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])'); then
    check python OK "$pyver"
  else
    check python MISSING ".venv Python stopped working"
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

# Resolved the way `af graphs export` resolves it -- graphs.joern_bin, else
# `joern` on PATH -- by asking the same function. Probing joern-parse and
# joern-export instead reported ready on installs the pipeline could not use.
joern_path=""
if [[ -z $venv_note ]]; then
  joern_path=$("$VENV_PYTHON" -c 'from agentic_filter.config import load_config
from agentic_filter.graphs.joern_export import resolve_joern
print(resolve_joern(load_config("configs/default.yaml")))' 2>/dev/null) || joern_path=""
else
  joern_path=$(command -v joern || true)
fi
if [[ -n $joern_path && -x $joern_path ]]; then
  check joern OK "$joern_path"
else
  check joern MISSING "joern not found via graphs.joern_bin or PATH, see https://docs.joern.io/installation"
fi

if [[ -z $venv_note ]] && "$VENV_PYTHON" -c "import torch" 2>/dev/null; then
  tver=$("$VENV_PYTHON" -c "import torch; print(torch.__version__)")
  if "$VENV_PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    gpu=$("$VENV_PYTHON" -c "import torch; print(torch.cuda.get_device_name(0))")
    vram=$("$VENV_PYTHON" -c "import torch; print(round(torch.cuda.get_device_properties(0).total_memory / 2**30))")
    check cuda OK "$gpu, ${vram} GiB, torch $tver"
  else
    check cuda WARN "no gpu visible, torch $tver, cpu-only training will be slow"
  fi
else
  check cuda MISSING "torch not importable"
fi

if [[ -z $venv_note ]] && "$VENV_PYTHON" -c "import torch_geometric" 2>/dev/null; then
  check pyg OK "$("$VENV_PYTHON" -c 'import torch_geometric; print(torch_geometric.__version__)')"
else
  check pyg MISSING "torch-geometric not importable"
fi

echo
printf '%s\n' "${rows[@]}"
echo
if ((ready)); then
  echo "not ready: resolve the MISSING rows above"
else
  echo "ready. run commands with .venv/bin/python or .venv/bin/af"
fi
exit $ready
