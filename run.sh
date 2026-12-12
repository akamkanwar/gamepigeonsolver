#!/bin/bash
# First run sets up a private Python environment, later runs start right away.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Setting up (one time)..."
  python3 -m venv .venv || { echo "Python 3 is needed: run  xcode-select --install"; exit 1; }
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q numpy pillow scipy pyobjc-framework-Quartz pyobjc-framework-Vision || exit 1
fi
exec .venv/bin/python wordhunt.py "$@"
