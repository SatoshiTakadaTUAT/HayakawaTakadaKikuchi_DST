import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm",
    "ps.fonttype": 42,
    "font.size": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

r = np.linspace(0.0001, 1.75, 500)
r_minus = np.sqrt(0.6)
r_plus = np.sqrt(2.94 / 2.5)
c_middle = 0.75 - 1.5 * np.log(r_minus)
c_outer = c_middle - 1.25 * r_plus**2 + 2.94 * np.log(r_plus)
v0 = np.select(
    [r < r_minus, r < r_plus],
    [r**2 / 2, -0.75 * r**2 + 1.5 * np.log(r) + c_middle],
    default=r**2 / 2 - 1.44 * np.log(r) + c_outer,
)
z = np.clip((r - 0.7) / 0.5, 0, 1)
profile = z**3 * (10 - 15 * z + 6 * z**2)

fig, (ax_config, ax_potential) = plt.subplots(
    2, 1, figsize=(4.2, 7.2), layout="constrained"
)

fig.get_layout_engine().set(hspace=0.12)

ax_config.add_patch(Circle((0, 0), 1, fc="#deedf4", ec="#365c73", ls="--"))
arrow_x = -1.32
arrow_heights = (-1.2, -0.6, 0.6, 1.2)
ax_config.plot(
    [arrow_x, arrow_x], [arrow_heights[0], arrow_heights[-1]],
    color="0.35", lw=1,
)
arrow_tips = [arrow_x + 0.35 * y for y in arrow_heights]
ax_config.plot(arrow_tips, arrow_heights, color="0.35", ls=":", lw=1)
for tip_x, y in zip(arrow_tips, arrow_heights):
    ax_config.annotate(
        "", xy=(tip_x, y), xytext=(arrow_x, y),
        arrowprops={"arrowstyle": "->", "color": "0.35", "shrinkA": 0, "shrinkB": 0},
    )
for theta, color in [(np.pi / 4, "#18678b"), (-np.pi / 4, "#a34428")]:
    ax_config.plot(
        [0, 1.4 * np.cos(theta)], [0, 1.4 * np.sin(theta)], color=color
    )
ax_config.text(-0.67, 0, "inner")
ax_config.text(0.08, 1.1, "outer")
ax_config.set(
    xlim=(-1.9, 1.45), ylim=(-1.45, 1.45), aspect="equal",
    xlabel=r"flow direction $x$" + "\n(a)",
    ylabel=r"gradient direction $y$",
)

for values, label, color, linestyle in [
    (v0, "undistorted", "0.35", "-"),
    (v0 - 0.1 * profile, "extension", "#18678b", "--"),
    (v0 + 0.1 * profile, "compression", "#a34428", ":"),
]:
    ax_potential.plot(r, values, label=label, color=color, linestyle=linestyle)
ax_potential.axvline(1, color="0.5", ls=":", lw=1)
ax_potential.set(xlabel=r"$r$" + "\n(b)", ylabel=r"$U_A$")
ax_potential.legend(fontsize=14, frameon=False)
fig.savefig("Fig1.eps", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)
