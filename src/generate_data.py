# Build a synthetic dataset for the soft sensor.
# For each random operating point we solve the column model to get the true
# distillate purity and tray temperatures, then add Gaussian sensor noise.
# Features: T_top, T_mid, T_bot, pressure, reflux_ratio. Target: X_d.

from __future__ import annotations
import os
import numpy as np
import pandas as pd

import column_model as cm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "data")

# Measurement-noise standard deviations (1-sigma)
TEMP_NOISE_C = 0.25      # thermocouple noise, degC
PRESS_NOISE_MMHG = 3.0   # pressure transmitter noise, mmHg


def sample_operating_point(rng):
    """Draw one operating point across a realistic envelope."""
    return dict(
        feed_flow=rng.uniform(60.0, 140.0),       # kmol/h
        reboiler_duty=rng.uniform(0.6, 1.6),      # normalised duty
        reflux_ratio=rng.uniform(1.2, 7.0),       # L/D
        feed_x=rng.uniform(0.20, 0.55),           # feed ethanol mole fraction
        pressure=rng.uniform(700.0, 820.0),       # mmHg
    )


def generate(n_samples=4000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        op = sample_operating_point(rng)
        s = cm.simulate(**op)

        # add Gaussian sensor noise to the measured channels
        T_top = s["T_top"] + rng.normal(0, TEMP_NOISE_C)
        T_mid = s["T_mid"] + rng.normal(0, TEMP_NOISE_C)
        T_bot = s["T_bot"] + rng.normal(0, TEMP_NOISE_C)
        P_meas = op["pressure"] + rng.normal(0, PRESS_NOISE_MMHG)

        rows.append(dict(
            T_top=T_top,
            T_mid=T_mid,
            T_bot=T_bot,
            pressure=P_meas,
            reflux_ratio=op["reflux_ratio"],
            # bookkeeping (not used as features)
            feed_flow=op["feed_flow"],
            reboiler_duty=op["reboiler_duty"],
            feed_x=op["feed_x"],
            # target
            Xd=s["xd"],
        ))

    df = pd.DataFrame(rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, "distillation_data.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")
    print(df.describe().round(3).to_string())
    return out


if __name__ == "__main__":
    generate()
