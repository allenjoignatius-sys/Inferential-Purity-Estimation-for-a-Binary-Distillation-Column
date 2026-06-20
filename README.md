# Distillation Soft Sensor

A locally hosted soft sensor for a binary ethanol/water distillation column. It
predicts real-time distillate purity (X_d) from cheap, fast measurements (three
tray temperatures, column pressure, and reflux ratio), bypassing the slow lab GC
assay.

The model is trained on synthetic data from a physics-based column model
(Antoine vapour pressures plus van Laar activity coefficients reproducing the
~89.4 mol% ethanol/water azeotrope), then served through a FastAPI backend with
a live SCADA-style dashboard.

## Why a soft sensor?

Distillate composition is normally measured by lab analysis with minutes to hours
of delay. Tray temperatures respond instantly and are essentially free to measure.
Because each tray temperature is the bubble point of its local liquid composition,
temperature encodes composition, so a regressor can infer purity continuously.

## Architecture

```
src/column_model.py   VLE physics + reduced column model (the "real plant")
src/generate_data.py  Synthetic sensor dataset with Gaussian measurement noise
src/train_model.py    StandardScaler -> SVR(RBF); Ridge baseline; saves artifacts
src/evaluate.py       Parity plot + metrics  -> reports/parity_plot.png
app/main.py           FastAPI service (steady-state truth + ML soft-sensor endpoints)
app/static/index.html Animated column-tower dashboard (sliders, live gauges, trend)
models/               soft_sensor.pkl + metadata.json (trained artifacts)
data/                 distillation_data.csv
```

## Model

- Inputs: `T_top` (tray 1), `T_mid` (tray 15), `T_bot` (tray 30), `pressure`, `reflux_ratio`
- Output: distillate ethanol mole fraction `X_d`
- Model: Support Vector Regression (RBF kernel) inside a `StandardScaler` pipeline,
  selected over a Ridge baseline.
- Held-out performance: R2 around 0.97, MAE around 0.019 (about 1.9 mol% purity).

## Quick start

### macOS / Linux
```bash
./run.sh
```

### Windows
```bat
run.bat
```

The script creates `.venv` (Python 3.11/3.12), installs dependencies, generates
data and trains the model on first run, then serves the dashboard at
http://127.0.0.1:8000.

### Manual steps
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src && python generate_data.py && python train_model.py && python evaluate.py && cd ..
uvicorn app.main:app --reload --port 8000
```

## Using the dashboard

Drag the Feed Flow, Reboiler Duty, Reflux Ratio, Feed Composition or Pressure
sliders. The tower recolours as the temperature wave propagates up the column;
the soft sensor re-estimates purity every 0.4 s while the simulated lab assay
lags behind, which is exactly why the soft sensor is useful. The trend chart
overlays the soft-sensor estimate, the delayed lab assay, and the true X_d.

## API

| Method | Path               | Body / Returns                                            |
|--------|--------------------|-----------------------------------------------------------|
| GET    | `/api/health`      | service + model status                                    |
| GET    | `/api/metadata`    | model name, features, accuracy metrics                    |
| POST   | `/api/steady`      | operating point -> true X_d, 30-tray temperature profile  |
| POST   | `/api/soft_sensor` | sensor reading -> ML purity estimate                      |

## Notes

- Purity is physically capped at the ethanol/water azeotrope (0.894 mol fraction);
  no simple binary column can exceed it, and the model respects that ceiling.
- All artifacts (`data/`, `models/`, `reports/`) are regenerable from the scripts.
