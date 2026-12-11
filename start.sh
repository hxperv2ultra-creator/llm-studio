#!/usr/bin/env bash
# One-command start for macOS and Linux:  ./start.sh
# First run creates a private Python environment (.venv) and installs everything.
set -e
cd "$(dirname "$0")"

PY=""
for c in python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.9+ was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "==> Creating Python environment with $PY ..."
  "$PY" -m venv .venv
fi
VPY=.venv/bin/python

if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "==> Installing app dependencies (first run only, may take a few minutes) ..."
  "$VPY" -m pip install --upgrade pip >/dev/null
  "$VPY" -m pip install fastapi uvicorn psutil certifi

  WHEELS=https://abetlen.github.io/llama-cpp-python/whl
  installed=0
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    echo "==> Apple Silicon detected: installing llama-cpp-python with Metal GPU support ..."
    "$VPY" -m pip install --prefer-binary llama-cpp-python --extra-index-url "$WHEELS/metal" && installed=1
  elif command -v nvidia-smi >/dev/null 2>&1 && [ "${LLM_APP_CPU_ONLY:-0}" != "1" ]; then
    echo "==> NVIDIA GPU detected: trying the CUDA build of llama-cpp-python ..."
    for cu in cu124 cu125 cu122 cu121; do
      if "$VPY" -m pip install --only-binary=:all: llama-cpp-python --extra-index-url "$WHEELS/$cu" \
         && "$VPY" -c "import llama_cpp" 2>/dev/null; then installed=1; break; fi
      "$VPY" -m pip uninstall -y llama-cpp-python >/dev/null 2>&1 || true
    done
    [ $installed = 1 ] || echo "   CUDA build not available for this setup, falling back to CPU build."
  fi
  if [ $installed = 0 ]; then
    echo "==> Installing llama-cpp-python (CPU build) ..."
    "$VPY" -m pip install --prefer-binary llama-cpp-python --extra-index-url "$WHEELS/cpu"
  fi
  if ! "$VPY" -c "import llama_cpp" 2>/dev/null; then
    echo "!! llama-cpp-python failed to load. Reinstalling the CPU build ..."
    "$VPY" -m pip install --force-reinstall --no-cache-dir --prefer-binary llama-cpp-python --extra-index-url "$WHEELS/cpu"
  fi
  touch .venv/.installed
fi

exec "$VPY" run.py "$@"
