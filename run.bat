@echo off
REM Setup and launch (Windows). Targets Python 3.11/3.12.
cd /d "%~dp0"

if not exist ".venv\" (
  echo ^>^> Creating virtual environment (.venv)
  py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || python -m venv .venv
)
call .venv\Scripts\activate.bat

echo ^>^> Installing dependencies
python -m pip install -q --upgrade pip
pip install -q -r requirements.txt

if not exist "models\soft_sensor.pkl" (
  echo ^>^> Generating data + training soft-sensor model
  pushd src
  python generate_data.py
  python train_model.py
  popd
)

echo ^>^> Launching dashboard at http://127.0.0.1:8000
uvicorn app.main:app --host 127.0.0.1 --port 8000
