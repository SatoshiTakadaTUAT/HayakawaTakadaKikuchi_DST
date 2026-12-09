"""Recompute and plot the uniform-mobility comparison in Fig. 4.

Dependencies: NumPy, SciPy, Matplotlib.
Example: OPENBLAS_NUM_THREADS=1 python Fig4_uniform.py --workers 3
The CSV is a cache. Omit --replot to recompute it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq, root
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import exprel

TEMPERATURE = 0.05
KAPPA = 7.4
DELTA_A = 0.001
CASES = [
    (2, 0, (0.105, 0.176), (0.094, 0.439)),
    (0, 0, (0.288, 0.10), (0.085, 0.40)),
    (2, 1, (0.1645, 0.1985), (0.1588, 0.3752)),
    (0, 1, (0.3556, 0.13), (0.1643, 0.42)),
]


def drift(x, y, rate, amplitude, threshold):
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
    if threshold:
        speed = np.maximum(np.hypot(bx, by), 1e-99)
        factor = np.where(radius > 1, np.maximum(0, 1 - threshold / speed), 1)
        bx, by = factor * bx, factor * by
    return bx, by


def stationary_stresses(rate, amplitude, threshold, spacing):
    """Return (drag stress, symmetric stress), using reflecting grid faces."""
    padding = 1.6 if spacing <= 0.04 else 1.3
    if threshold:
        half_x = 3.8 + 0.9 * rate + threshold + padding
        half_y = max(3.2, threshold + 1.75) + padding
    else:
        half_x, half_y = 3.45 + 0.9 * rate, 2.85
    nx = 2 * int(half_x / spacing) + 1
    ny = 2 * int(half_y / spacing) + 1
    x = ((np.arange(nx) - nx // 2) * spacing)[:, None]
    y = ((np.arange(ny) - ny // 2) * spacing)[None, :]
    cells = np.arange(nx * ny).reshape(nx, ny)
    left = np.r_[cells[:-1].ravel(), cells[:, :-1].ravel()]
    right = np.r_[cells[1:].ravel(), cells[:, 1:].ravel()]
    bx = drift(x[:-1] + spacing / 2, y, rate, amplitude, threshold)[0]
    by = drift(x, y[:, :-1] + spacing / 2, rate, amplitude, threshold)[1]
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
    bx = drift(x, y, rate, amplitude, threshold)[0]
    return np.sum(probability * y * (rate * y - bx)), rate * np.sum(probability * y**2) / 2


def trace_branch(job):
    threshold, closure, upper_guess, lower_guess, dry_spacing, points = job
    spacing = dry_spacing if threshold else 0.040

    def residual(rate, amplitude):
        stresses = stationary_stresses(rate, amplitude, threshold, spacing)
        return KAPPA * stresses[closure] - amplitude

    def fold_conditions(pair):
        rate, amplitude = pair
        slope = (residual(rate, amplitude + DELTA_A)
                 - residual(rate, amplitude - DELTA_A)) / (2 * DELTA_A)
        return residual(rate, amplitude), slope

    folds = []
    for guess in (upper_guess, lower_guess):
        result = root(fold_conditions, guess, options={"eps": 1e-7}, tol=1e-7)
        if np.max(np.abs(fold_conditions(result.x))) > 1e-5:
            raise RuntimeError(f"Fold search failed for {threshold=}, {closure=}: {result.x}")
        folds.append(result.x)
    (upper_rate, low_a), (lower_rate, high_a) = folds
    if not (0 < lower_rate < upper_rate and 0 < low_a < high_a):
        raise RuntimeError(f"Unexpected fold order: {folds}")

    def rate_at(amplitude):
        return brentq(lambda rate: residual(rate, amplitude), 0, 0.65, xtol=1e-8)

    upper_amplitude = high_a + 0.8 if threshold else (2.30 if closure == 0 else 1.40)
    rows = []
    for segment, amplitudes in enumerate((
        np.linspace(0.004, low_a, points),
        np.linspace(low_a, high_a, points),
        np.linspace(high_a, upper_amplitude, points * 2),
    )):
        for amplitude in amplitudes:
            if amplitude == low_a:
                rate = upper_rate
            elif amplitude == high_a:
                rate = lower_rate
            else:
                rate = rate_at(amplitude)
            rows.append((threshold, closure, segment, amplitude, rate, amplitude / (KAPPA * rate)))
    print(f"threshold={threshold}, closure={closure}, folds={folds}", flush=True)
    return rows


def plot(data):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "axes.labelsize": 24,
        "xtick.labelsize": 16, "ytick.labelsize": 16,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 8.2), layout="constrained")
    colors = {2: "#ba562c", 0: "#355c87"}
    # Each pair gives the outer-branch and negative-slope styles.
    branch_styles = {2: ("-", "--"), 0: ("-.", ":")}
    for closure, (ax, label) in enumerate(zip(axes, (r"$\eta_{\mathrm{drag}}$", r"$\eta_{\mathrm{sym}}$"))):
        for threshold in (2, 0):
            for segment in range(3):
                rows = data[(data[:, 0] == threshold) & (data[:, 1] == closure)
                            & (data[:, 2] == segment)]
                linestyle = branch_styles[threshold][int(segment == 1)]
                ax.plot(
                    rows[:, 4], rows[:, 5], linestyle=linestyle,
                    color=colors[threshold], lw=1.8,
                )
                if segment == 1:
                    ax.plot(rows[[0, -1], 4], rows[[0, -1], 5], "o",
                            color=colors[threshold], ms=5)
        ax.set_xlabel(r"$\dot{\gamma}$" + f"\n({chr(97 + closure)})")
        ax.set_ylabel(label)
        ax.set_box_aspect(0.64)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(xlim=(0.02, 0.34), ylim=(0, 1.1))
    axes[1].set(xlim=(0.025, 0.42), ylim=(0, 0.65))
    axes[1].axvline(0.20, color="0.5", ls=":", lw=1, zorder=0)
    axes[0].legend(
        handles=[Line2D([], [], color=colors[2], linestyle=branch_styles[2][0], label=r"Dry friction ($v_c=2$)"),
                 Line2D([], [], color=colors[0], linestyle=branch_styles[0][0], label=r"Uniform mobility ($s=1$)")],
        loc="upper right", bbox_to_anchor=(1.0, 0.72),
        fontsize=14, frameon=False,
    )
    fig.savefig(f"Fig4.eps", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacing", type=float, default=0.032)
    parser.add_argument("--points", type=int, default=18, help="Samples per segment (twice as many on the upper branch).")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args()
    csv_path = "uniform_mobility.csv"
    if args.replot:
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    else:
        jobs = [(*case, args.spacing, args.points) for case in CASES]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            data = np.concatenate(list(pool.map(trace_branch, jobs)))
        np.savetxt(csv_path, data, delimiter=",",
                   header="threshold,closure,segment,A,gamma,eta", comments="")
    plot(data)


if __name__ == "__main__":
    main()
