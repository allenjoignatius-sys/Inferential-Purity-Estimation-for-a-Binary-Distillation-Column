# Train the soft-sensor regressor mapping sensor readings (tray temperatures,
# pressure, reflux) to distillate purity X_d. Pipeline is StandardScaler + SVR
# (RBF), with a Ridge baseline for comparison. Best model and metadata are
# saved to models/.

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")

FEATURES = ["T_top", "T_mid", "T_bot", "pressure", "reflux_ratio"]
TARGET = "Xd"


def main():
    csv = os.path.join(DATA_DIR, "distillation_data.csv")
    if not os.path.exists(csv):
        raise SystemExit("data/distillation_data.csv missing - run generate_data.py first")

    df = pd.read_csv(csv)
    X = df[FEATURES].values
    y = df[TARGET].values

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=7)

    # primary model: SVR with RBF kernel
    svr = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=20.0, gamma="scale", epsilon=0.002)),
    ])
    svr.fit(Xtr, ytr)
    svr_pred = svr.predict(Xte)
    svr_mae = mean_absolute_error(yte, svr_pred)
    svr_r2 = r2_score(yte, svr_pred)

    # baseline: Ridge linear model
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    ridge.fit(Xtr, ytr)
    ridge_pred = ridge.predict(Xte)
    ridge_mae = mean_absolute_error(yte, ridge_pred)
    ridge_r2 = r2_score(yte, ridge_pred)

    print("Model performance on held-out test set:")
    print(f"  SVR  (RBF): MAE={svr_mae:.4f}  R2={svr_r2:.4f}")
    print(f"  Ridge     : MAE={ridge_mae:.4f}  R2={ridge_r2:.4f}")

    # pick the better model by MAE
    if svr_mae <= ridge_mae:
        best, best_name = svr, "SVR(rbf)"
        best_mae, best_r2 = svr_mae, svr_r2
    else:
        best, best_name = ridge, "Ridge"
        best_mae, best_r2 = ridge_mae, ridge_r2

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "soft_sensor.pkl")
    joblib.dump(best, model_path)

    meta = dict(
        model=best_name,
        features=FEATURES,
        target=TARGET,
        n_samples=int(len(df)),
        metrics=dict(
            svr=dict(mae=round(float(svr_mae), 5), r2=round(float(svr_r2), 5)),
            ridge=dict(mae=round(float(ridge_mae), 5), r2=round(float(ridge_r2), 5)),
            selected=dict(name=best_name, mae=round(float(best_mae), 5),
                          r2=round(float(best_r2), 5)),
        ),
        azeotrope_cap=cm_azeotrope(),
    )
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved best model ({best_name}) -> {model_path}")
    print(f"Saved metadata -> {os.path.join(MODEL_DIR, 'metadata.json')}")


def cm_azeotrope():
    import sys
    sys.path.insert(0, HERE)
    import column_model as cm
    return cm.AZEOTROPE_X


if __name__ == "__main__":
    main()
