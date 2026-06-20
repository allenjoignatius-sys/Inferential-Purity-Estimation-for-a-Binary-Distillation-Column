# Binary ethanol(1)/water(2) distillation column model.
# Antoine vapour pressures + van Laar activity coefficients (captures the
# ~0.894 azeotrope), a bubble-point solver, and a reduced column model that
# maps operating variables to a steady-state temperature/composition profile.
# Units: temperature in degC, pressure in mmHg, mole fractions.

from __future__ import annotations
import numpy as np

# Antoine: log10(Psat[mmHg]) = A - B / (C + T[degC])
ANTOINE = {
    "ethanol": dict(A=8.20417, B=1642.89, C=230.300),
    "water":   dict(A=8.07131, B=1730.63, C=233.426),
}

# van Laar binary interaction parameters for ethanol(1)/water(2)
VAN_LAAR_A12 = 1.6798
VAN_LAAR_A21 = 0.9227

# Ethanol/water minimum-boiling azeotrope (mole fraction ethanol)
AZEOTROPE_X = 0.894

# Pure-component normal boiling points (degC at 760 mmHg)
TB_ETHANOL = 78.37
TB_WATER = 100.0


def psat(component: str, T: float) -> float:
    """Saturation pressure [mmHg] of a pure component at temperature T [degC]."""
    c = ANTOINE[component]
    return 10.0 ** (c["A"] - c["B"] / (c["C"] + T))


def activity_coeffs(x1: float) -> tuple[float, float]:
    """van Laar activity coefficients (gamma1 ethanol, gamma2 water)."""
    x1 = min(max(x1, 1e-9), 1.0 - 1e-9)
    x2 = 1.0 - x1
    A12, A21 = VAN_LAAR_A12, VAN_LAAR_A21
    ln_g1 = A12 * (A21 * x2 / (A12 * x1 + A21 * x2)) ** 2
    ln_g2 = A21 * (A12 * x1 / (A12 * x1 + A21 * x2)) ** 2
    return np.exp(ln_g1), np.exp(ln_g2)


def bubble_temperature(x1: float, P: float = 760.0) -> float:
    """Bubble-point temperature [degC] for liquid ethanol fraction x1 at P [mmHg]."""
    x1 = min(max(x1, 0.0), 1.0)
    x2 = 1.0 - x1
    g1, g2 = activity_coeffs(x1)

    def total_pressure(T):
        return x1 * g1 * psat("ethanol", T) + x2 * g2 * psat("water", T)

    lo, hi = 40.0, 130.0
    f_lo = total_pressure(lo) - P
    f_hi = total_pressure(hi) - P
    if f_lo * f_hi > 0:
        # root not bracketed, clamp to nearest pure boiling point
        return TB_ETHANOL if x1 > 0.5 else TB_WATER
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = total_pressure(mid) - P
        if abs(f_mid) < 1e-6:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def vapor_composition(x1: float, P: float = 760.0) -> float:
    """Equilibrium vapour ethanol fraction y1 for liquid x1 at bubble point."""
    T = bubble_temperature(x1, P)
    g1, _ = activity_coeffs(x1)
    y1 = x1 * g1 * psat("ethanol", T) / P
    return min(max(y1, 0.0), 1.0)


N_TRAYS = 30  # total theoretical stages (tray 1 = top)

# Nominal operating envelope used by the data generator and the live demo
NOMINAL = dict(
    feed_flow=100.0,      # kmol/h
    reboiler_duty=1.0,    # normalised duty (1.0 = design)
    reflux_ratio=3.0,     # L/D
    pressure=760.0,       # mmHg
    feed_x=0.40,          # feed ethanol mole fraction
)


def distillate_purity(feed_flow, reboiler_duty, reflux_ratio, feed_x, pressure=760.0):
    """Steady-state distillate ethanol fraction X_d, azeotrope-capped."""
    f_norm = feed_flow / NOMINAL["feed_flow"]
    sep = (0.95 * reflux_ratio
           + 1.8 * reboiler_duty
           - 1.1 * f_norm
           + 3.0 * feed_x)          # richer feed lifts attainable top purity
    xd = AZEOTROPE_X * (1.0 / (1.0 + np.exp(-(sep - 3.2))))
    xd *= (760.0 / pressure) ** 0.03
    return float(np.clip(xd, feed_x, AZEOTROPE_X))


def bottoms_purity(feed_x, xd, feed_flow, reflux_ratio):
    """Bottoms ethanol fraction X_b from an overall mass balance proxy."""
    leanness = 0.18 * np.exp(-(reflux_ratio) / 2.5)
    xb = feed_x * leanness
    return float(np.clip(xb, 0.0005, feed_x))


def composition_profile(xd, xb, reflux_ratio, n=N_TRAYS):
    """Liquid ethanol fraction on each tray, tray 1 (top) to tray n (bottom)."""
    stages = np.linspace(0.0, 1.0, n)            # 0 = top, 1 = bottom
    sharp = 4.0 + 1.5 * reflux_ratio             # reflux sharpens the transition
    mid = 0.5
    s = 1.0 / (1.0 + np.exp(sharp * (stages - mid)))
    s_norm = (s - s.min()) / (s.max() - s.min() + 1e-12)
    return xb + (xd - xb) * s_norm


def temperature_profile(xd, xb, reflux_ratio, pressure=760.0, n=N_TRAYS):
    """Bubble-point temperature on each tray (degC), top to bottom."""
    x = composition_profile(xd, xb, reflux_ratio, n)
    return np.array([bubble_temperature(xi, pressure) for xi in x])


def simulate(feed_flow, reboiler_duty, reflux_ratio, feed_x, pressure=760.0):
    """Full steady-state solution for one operating point."""
    xd = distillate_purity(feed_flow, reboiler_duty, reflux_ratio, feed_x, pressure)
    xb = bottoms_purity(feed_x, xd, feed_flow, reflux_ratio)
    Tprof = temperature_profile(xd, xb, reflux_ratio, pressure)
    xprof = composition_profile(xd, xb, reflux_ratio)
    return dict(
        xd=xd,
        xb=xb,
        T_profile=Tprof,
        x_profile=xprof,
        T_top=float(Tprof[0]),       # tray 1
        T_mid=float(Tprof[14]),      # tray 15
        T_bot=float(Tprof[29]),      # tray 30
        pressure=pressure,
        reflux_ratio=reflux_ratio,
    )


if __name__ == "__main__":
    print("Pure boiling points (760 mmHg):")
    print(f"  ethanol bubble T(x=1.0) = {bubble_temperature(1.0):.2f} C  (lit. 78.37)")
    print(f"  water   bubble T(x=0.0) = {bubble_temperature(0.0):.2f} C  (lit. 100.0)")
    print(f"  azeotrope y(x=0.894)    = {vapor_composition(0.894):.4f} (should ~ x)")
    print()
    s = simulate(**NOMINAL)
    print("Nominal operating point:")
    print(f"  X_d = {s['xd']:.4f}   X_b = {s['xb']:.4f}")
    print(f"  T_top={s['T_top']:.2f}  T_mid={s['T_mid']:.2f}  T_bot={s['T_bot']:.2f}")
