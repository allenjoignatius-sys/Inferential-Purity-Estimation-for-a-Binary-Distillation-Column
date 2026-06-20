#!/usr/bin/env bash
# Setup and launch (macOS / Linux). Targets Python 3.11/3.12.
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo ">> Using $($PY --version)"

if [ ! -d ".venv" ]; then
  echo ">> Creating virtual environment (.venv)"
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">> Installing dependencies"
pip install -q --upgrade pip
pip install -q -r requirements.txt

if [ ! -f "models/soft_sensor.pkl" ]; then
  echo ">> Generating data + training soft-sensor model"
  ( cd src && python generate_data.py && python train_model.py )
fi

echo ">> Launching dashboard at http://127.0.0.1:8000"
uvicorn app.main:app --host 127.0.0.1 --port 8000
