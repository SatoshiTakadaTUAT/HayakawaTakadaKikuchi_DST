"""Plot the exact harmonic-model branches in Fig. 4 (NumPy, SciPy, Matplotlib)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

K = 1.0
T = 1.0
KAPPA = 0.2
A_MAX = 0.45
Q = KAPPA * T / (2 * K)
BLUE, RED, GRAY = "#175585", "#9c3d24", "#59525c"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "pdf.fonttype": 42,
})


def linear_rate(a):
    return a * (K**2 - a**2) / ((1 + Q) * a**2 + Q * K**2)


def stress(a):
    return A_MAX / KAPPA * np.arctanh(a / A_MAX)


def saturating_rate(a):
    s = stress(a)
    return 2 * K * s * (K**2 - a**2) / (T * (K**2 + a**2) + 2 * K * s * a)


def saturating_slope(a):
    """Derivative of the saturating rate with respect to a."""
    s = stress(a)
    ds = 1 / (KAPPA * (1 - (a / A_MAX)**2))
    numerator = 2 * K * s * (K**2 - a**2)
    denominator = T * (K**2 + a**2) + 2 * K * s * a
    dn = 2 * K * (ds * (K**2 - a**2) - 2 * a * s)
    dd = 2 * T * a + 2 * K * (ds * a + s)
    return (dn * denominator - numerator * dd) / denominator**2


def viscosity(a):
    return stress(a) / saturating_rate(a)


def main():
    low_fold = brentq(saturating_slope, 0.20, 0.34)
    high_fold = brentq(saturating_slope, 0.40, 0.449)
    upper_limit = np.nextafter(A_MAX, 0)
    up_rate = saturating_rate(low_fold)
    down_rate = saturating_rate(high_fold)
    up_landing = brentq(
        lambda a: saturating_rate(a) - up_rate, high_fold, upper_limit, xtol=1e-15
    )
    down_landing = brentq(
        lambda a: saturating_rate(a) - down_rate, 0, low_fold, xtol=1e-15
    )

    fig, axes = plt.subplots(3, 1, figsize=(5.2, 10.0), layout="constrained")
    linear_fold = K * np.sqrt(
        2 * Q / (1 + 4 * Q + np.sqrt((1 + 4 * Q)**2 + 4 * Q * (1 + Q)))
    )
    for start, end, style, color, label in (
        (0, linear_fold, "-", BLUE, "Attracting (slow)"),
        (linear_fold, K, "--", RED, "Repelling (slow)"),
    ):
        a = np.linspace(start, end, 500)
        axes[0].plot(linear_rate(a), a / KAPPA, style, color=color, lw=1.8, label=label)
    axes[0].plot(linear_rate(linear_fold), linear_fold / KAPPA, "o", color=GRAY, ms=4)
    axes[0].legend(frameon=False, fontsize=14)

    for ax, observable, ymax in zip(axes[1:], (stress, viscosity), (9, 6)):
        for start, end, style, color in (
            (1e-5, low_fold, "-", BLUE),
            (low_fold, high_fold, "--", RED),
            (high_fold, upper_limit, "-", BLUE),
        ):
            a = np.linspace(start, end, 1800)
            if end == upper_limit:
                near_limit = A_MAX * (
                    1 - np.geomspace(1 - start / A_MAX, 1e-15, 500)
                )
                a = np.unique(np.concatenate((a, near_limit)))
            ax.plot(saturating_rate(a), observable(a), style, color=color, lw=1.8)
        for rate, departure, landing in (
            (up_rate, low_fold, up_landing),
            (down_rate, high_fold, down_landing),
        ):
            ax.plot(rate, observable(departure), "o", color=GRAY, ms=4, zorder=5)
            ax.annotate(
                "", xy=(rate, observable(landing)), xytext=(rate, observable(departure)),
                arrowprops=dict(arrowstyle="->", linestyle=":", color=GRAY, lw=1.3),
            )
        ax.set(xlim=(1.355, 1.59), ylim=(0, ymax), xticks=[1.36, 1.42, 1.48, 1.54])

    for ax, ylabel, panel in zip(axes, (r"$S$", r"$S$", r"$\eta_{\mathrm{drag}}$"), "abc"):
        ax.set_box_aspect(0.68)
        ax.set_xlabel(r"$\dot\gamma$" + f"\n({panel})")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.19)

    fig.savefig("Fig5.eps", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


if __name__ == "__main__":
    main()
