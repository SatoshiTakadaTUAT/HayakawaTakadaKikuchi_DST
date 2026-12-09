"""Compute and plot Fig. 5 of the thermal DST manuscript.

Run: python Fig5_kappa_scan.py
Requires NumPy, SciPy, and Matplotlib. Run with --replot to use the saved data.
Outputs Fig5.eps and kappa_scan_data.npz in the working directory.
"""

import argparse
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.optimize import brentq, root
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import exprel

TEMPERATURE = 0.05
DELTA_A = 0.001
FIXED_RATE = 1.65
COUPLINGS = [7.4, 8, 9, 10, 12, 6, 5, 4, 3, 2.5, 2, 1.7, 1.5,
             1.35, 1.25, 1.18, 1.13, 1.10, 1.085, 1.078]
DATA_FILE = "kappa_scan_data.npz"


def drift(x, y, rate, amplitude):
    radius = np.hypot(x, y)
    safe_radius = np.maximum(radius, 1e-60)
    radial_force = np.select(
        [radius < np.sqrt(0.6), radius < np.sqrt(2.94 / 2.5)],
        [-radius, 1.5 * radius - 1.5 / safe_radius],
        default=-radius + 1.44 / safe_radius,
    )
    cosine, sine = x / safe_radius, y / safe_radius
    z = np.clip((radius - 0.7) / 0.5, 0, 1)
    profile = z**3 * (10 - 15 * z + 6 * z**2)
    slope = 60 * z**2 * (1 - z)**2
    radial_force += 2 * amplitude * slope * cosine * sine
    angular_force = 2 * amplitude * profile * (cosine**2 - sine**2) / safe_radius
    bx = rate * y + radial_force * cosine - angular_force * sine
    by = radial_force * sine + angular_force * cosine
    return bx, by


@lru_cache(maxsize=32)
def viscosity(rate, amplitude, spacing):
    """Return the stationary symmetric viscosity on the fixed reflecting box."""
    half_x, half_y = 5.6, 3.0
    nx = 2 * int(half_x / spacing) + 1
    ny = 2 * int(half_y / spacing) + 1
    x = ((np.arange(nx) - nx // 2) * spacing)[:, None]
    y = ((np.arange(ny) - ny // 2) * spacing)[None, :]
    cells = np.arange(nx * ny).reshape(nx, ny)
    left = np.r_[cells[:-1].ravel(), cells[:, :-1].ravel()]
    right = np.r_[cells[1:].ravel(), cells[:, 1:].ravel()]
    bx = drift(x[:-1] + spacing / 2, y, rate, amplitude)[0]
    by = drift(x, y[:, :-1] + spacing / 2, rate, amplitude)[1]
    bias = np.r_[bx.ravel(), by.ravel()] * spacing / TEMPERATURE
    forward = TEMPERATURE / spacing**2 / exprel(-bias)
    reverse = TEMPERATURE / spacing**2 / exprel(bias)
    generator = coo_matrix(
        (np.r_[-forward, forward, reverse, -reverse],
         (np.r_[left, right, left, right], np.r_[left, left, right, right])),
        shape=(nx * ny, nx * ny),
    ).tocsc()
    reference = nx * ny // 2
    free = np.arange(nx * ny) != reference
    probability = np.ones(nx * ny)
    probability[free] = spsolve(
        generator[free, :][:, free], -generator[free, reference].toarray().ravel()
    )
    probability = probability.reshape(nx, ny) / probability.sum()
    return np.sum(probability * y**2) / 2


def response(rate, amplitude, spacing):
    """Evaluate E and its first two amplitude derivatives at fixed rate."""
    below = viscosity(rate, amplitude - DELTA_A, spacing)
    center = viscosity(rate, amplitude, spacing)
    above = viscosity(rate, amplitude + DELTA_A, spacing)
    slope = (above - below) / (2 * DELTA_A)
    curvature = (above - 2 * center + below) / DELTA_A**2
    return center, slope, curvature


def solve_conditions(conditions, guess):
    result = root(conditions, guess, tol=1e-7, options={"eps": 1e-7})
    error = np.max(np.abs(conditions(result.x)))
    if not np.isfinite(error) or error > 1e-6:
        raise RuntimeError(f"No converged solution near {guess}: {result.x}")
    return result.x

def fold_scan(spacing):
    def cusp_conditions(pair):
        rate, amplitude = pair
        value, slope, curvature = response(rate, amplitude, spacing)
        return amplitude * slope - value, curvature

    rate, amplitude = solve_conditions(cusp_conditions, (1.88, 0.221))
    cusp = np.array([amplitude / (rate * viscosity(rate, amplitude, spacing)),
                     rate, amplitude])

    def trace(couplings, guesses):
        for coupling in couplings:
            def fold_conditions(pair):
                rate, amplitude = pair
                value, slope, _ = response(rate, amplitude, spacing)
                return coupling * rate * value - amplitude, coupling * rate * slope - 1

            guesses = [solve_conditions(fold_conditions, guess) for guess in guesses]
            upper, lower = guesses
            if upper[0] <= lower[0] or upper[1] >= lower[1]:
                raise RuntimeError(f"Fold branches crossed at kappa={coupling}")
            yield coupling, upper[0], lower[0]

    start = [(0.3555, 0.13), (0.1643, 0.42)]
    above = sorted(k for k in COUPLINGS if k >= 7.4)
    below = sorted((k for k in COUPLINGS if cusp[0] < k < 7.4), reverse=True)
    # Both continuations start at 7.4; retain that row only once.
    upward_scan = list(trace(above, start))
    downward_scan = list(trace([7.4, *below], start))
    rows = np.array(sorted(upward_scan + downward_scan[1:]))
    return rows, cusp


def fixed_rate_section(spacing):
    @lru_cache(maxsize=None)
    def coupling_at(amplitude):
        return amplitude / (FIXED_RATE * viscosity(FIXED_RATE, amplitude, spacing))

    def slope_numerator(amplitude):
        value, slope, _ = response(FIXED_RATE, amplitude, spacing)
        return value - amplitude * slope

    fold_low = brentq(slope_numerator, 0.10, 0.22)
    fold_high = brentq(slope_numerator, 0.22, 0.32)
    boundaries = (0.05, fold_low, fold_high, 0.37)
    curves, markers = [], []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        amplitudes = np.linspace(start, stop, 42)
        curves.append([(coupling_at(a), a) for a in amplitudes])
        for coupling in (0.95, 1.15):
            if (coupling_at(start) - coupling) * (coupling_at(stop) - coupling) < 0:
                amplitude = brentq(lambda a: coupling_at(a) - coupling, start, stop)
                markers.append((coupling, amplitude))
    return np.asarray(curves), np.asarray(markers)


def plot(folds, cusp, curves, markers):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "ps.fonttype": 42,
        "axes.labelsize": 24,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    fig, (ax_folds, ax_section) = plt.subplots(
        2, 1, figsize=(5.45, 8.8), layout="constrained"
    )
    fig.get_layout_engine().set(hspace=0.07)
    coupling = np.r_[cusp[0], folds[:, 0]]
    upper = np.r_[cusp[1], folds[:, 1]]
    lower = np.r_[cusp[1], folds[:, 2]]
    ax_folds.fill_between(coupling, lower, upper, color="#e6ecf2")
    ax_folds.plot(coupling, upper, "o-", ms=3, color="#18678b", label="Upward fold")
    ax_folds.plot(coupling, lower, "s--", ms=3, color="#a34428", label="Downward fold")
    ax_folds.plot(cusp[0], cusp[1], "*", ms=11, color="black", label="Cusp")
    ax_folds.axvline(7.4, color="0.45", ls=":", lw=1)
    ax_folds.set_xscale("log")
    ax_folds.set_xticks([1, 2, 4, 7.4, 12], labels=["1", "2", "4", "7.4", "12"])
    ax_folds.xaxis.set_minor_locator(NullLocator())
    ax_folds.set(xlim=(0.93, 12.8), ylim=(0, 2.05), ylabel=r"$\dot{\gamma}$")
    ax_folds.legend(frameon=False, fontsize=14, loc="upper right")

    for index, curve in enumerate(curves):
        x, y = curve.T
        ax_section.plot(x, y, "--" if index == 1 else "-", color="#18678b", lw=1.7)
    for coupling in (0.95, 1.15):
        ax_section.axvline(coupling, color="0.5", ls=":", lw=1)
    ax_section.plot(*markers.T, "o", mfc="white", mec="black", ms=6)
    ax_section.set(xlim=(0.91, 1.25), ylim=(0.045, 0.37),
              ylabel=r"$A$")
    ax_section.set_xticks([0.95, 1.05, 1.15, 1.25])
    for ax, letter in zip((ax_folds, ax_section), ("a", "b")):
        ax.set_xlabel(r"$\kappa$" + f"\n({letter})")
    fig.savefig("Fig5.eps", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=float, default=0.035)
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args()
    if args.replot:
        with np.load(DATA_FILE) as data:
            folds, cusp, curves, markers = (data[key] for key in
                                            ("folds", "cusp", "curves", "markers"))
    else:
        folds, cusp = fold_scan(args.spacing)
        curves, markers = fixed_rate_section(args.spacing)
        np.savez(DATA_FILE, folds=folds, cusp=cusp, curves=curves, markers=markers,
                 spacing=args.spacing)
    print("Cusp (kappa, shear rate, A):", cusp)
    print("Fold row at kappa=7.4 (kappa, upward, downward):", folds[folds[:, 0] == 7.4])
    print("Fixed-rate roots (kappa, A):\n", markers)
    plot(folds, cusp, curves, markers)


if __name__ == "__main__":
    main()
