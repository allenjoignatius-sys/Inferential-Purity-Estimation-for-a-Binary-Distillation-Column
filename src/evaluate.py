# Evaluate the trained soft sensor and save a parity plot to reports/.

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "distillation_data.csv")
MODEL = os.path.join(ROOT, "models", "soft_sensor.pkl")
REPORTS = os.path.join(ROOT, "reports")
FEATURES = ["T_top", "T_mid", "T_bot", "pressure", "reflux_ratio"]


def main():
    df = pd.read_csv(DATA)
    model = joblib.load(MODEL)
    y = df["Xd"].values
    yhat = model.predict(df[FEATURES].values)
    mae, r2 = mean_absolute_error(y, yhat), r2_score(y, yhat)
    print(f"Full-set MAE={mae:.4f}  R2={r2:.4f}")

    os.makedirs(REPORTS, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y * 100, yhat * 100, s=8, alpha=0.35, color="#34d3ff", edgecolors="none")
    lim = [min(y.min(), yhat.min()) * 100 - 2, max(y.max(), yhat.max()) * 100 + 2]
    ax.plot(lim, lim, "--", color="#888", lw=1)
    ax.set_xlabel("True distillate purity  (mol% EtOH)")
    ax.set_ylabel("Soft-sensor estimate  (mol% EtOH)")
    ax.set_title(f"Soft Sensor Parity  |  R2={r2:.3f}  MAE={mae*100:.2f} mol%")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(REPORTS, "parity_plot.png")
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
