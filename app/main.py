# FastAPI soft-sensor service.
# Serves the trained SVR model and the column physics so the dashboard can get
# the steady-state truth, run the live ML soft sensor, and read model metadata.
# Run: uvicorn app.main:app --reload --port 8000

from __future__ import annotations
import os
import sys
import json
import numpy as np
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
MODEL_DIR = os.path.join(ROOT, "models")
STATIC = os.path.join(HERE, "static")

# make the physics module importable
sys.path.insert(0, SRC)
import column_model as cm  # noqa: E402

app = FastAPI(title="Distillation Soft Sensor", version="1.0.0")

# load trained artifacts
MODEL = joblib.load(os.path.join(MODEL_DIR, "soft_sensor.pkl"))
with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
    METADATA = json.load(f)
FEATURES = METADATA["features"]


class OperatingPoint(BaseModel):
    feed_flow: float = Field(100.0, ge=40, le=160)
    reboiler_duty: float = Field(1.0, ge=0.4, le=2.0)
    reflux_ratio: float = Field(3.0, ge=0.8, le=8.0)
    feed_x: float = Field(0.40, ge=0.1, le=0.6)
    pressure: float = Field(760.0, ge=680, le=840)


class SensorReading(BaseModel):
    T_top: float
    T_mid: float
    T_bot: float
    pressure: float
    reflux_ratio: float


@app.get("/api/metadata")
def metadata():
    return METADATA


@app.post("/api/steady")
def steady(op: OperatingPoint):
    """Full steady-state solution: the truth the lab would eventually report."""
    s = cm.simulate(
        feed_flow=op.feed_flow,
        reboiler_duty=op.reboiler_duty,
        reflux_ratio=op.reflux_ratio,
        feed_x=op.feed_x,
        pressure=op.pressure,
    )
    return dict(
        xd_true=s["xd"],
        xb=s["xb"],
        T_profile=[round(float(t), 3) for t in s["T_profile"]],
        x_profile=[round(float(x), 4) for x in s["x_profile"]],
        T_top=s["T_top"], T_mid=s["T_mid"], T_bot=s["T_bot"],
        n_trays=cm.N_TRAYS,
        sensor_trays=[1, 15, 30],
    )


@app.post("/api/soft_sensor")
def soft_sensor(r: SensorReading):
    """Run the ML soft sensor on live tray temperatures to estimate purity."""
    x = np.array([[getattr(r, f) for f in FEATURES]], dtype=float)
    xd_hat = float(MODEL.predict(x)[0])
    xd_hat = float(np.clip(xd_hat, 0.0, cm.AZEOTROPE_X))
    return dict(
        xd_estimate=xd_hat,
        xd_estimate_pct=round(xd_hat * 100, 2),
        model=METADATA["model"],
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "model": METADATA["model"]}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


# mount static assets
if os.path.isdir(STATIC):
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
