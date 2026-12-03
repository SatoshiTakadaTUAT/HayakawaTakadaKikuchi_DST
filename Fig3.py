from mpl_toolkits.mplot3d import Axes3D
from matplotlib.projections import register_projection
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

register_projection(Axes3D)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "font.size": 16,
})

SHEAR_RATE = 0.100
BRANCHES = [("Lower", 0.1211, "(a)"), ("Upper", 0.6534, "(b)")]
ENERGY_LIMITS = (-0.35, 1.45)
COLOR_MAP = "jet"#"viridis"


def radial_potential(r):
    r_minus = np.sqrt(0.6)
    r_plus = np.sqrt(2.94 / 2.5)
    c_middle = 0.75 - 1.5 * np.log(r_minus)
    c_outer = c_middle - 1.25 * r_plus**2 + 2.94 * np.log(r_plus)

    value = 0.5 * r**2
    middle = (r >= r_minus) & (r < r_plus)
    outer = r >= r_plus
    value[middle] = -0.75 * r[middle]**2 + 1.5 * np.log(r[middle]) + c_middle
    value[outer] = 0.5 * r[outer]**2 - 1.44 * np.log(r[outer]) + c_outer
    return value


def potential(r, theta, amplitude):
    z = np.clip((r - 0.7) / 0.5, 0.0, 1.0)
    profile = z**3 * (10 - 15*z + 6*z**2)
    return radial_potential(r) - amplitude * profile * np.sin(2 * theta)


def main():
    radii = np.linspace(0, 1.85, 110)
    angles = np.linspace(-np.pi, np.pi, 220)
    r, theta = np.meshgrid(radii, angles)
    x, y = r * np.cos(theta), r * np.sin(theta)
    norm = Normalize(*ENERGY_LIMITS)

    fig = plt.figure(figsize=(6.2, 9.2))
    grid = fig.add_gridspec(
        2, 2, width_ratios=(1, 0.045),
        left=0.04, right=0.83, bottom=0.07, top=0.98,
        hspace=0.24, wspace=0.45,
    )

    energy_label = r"$U_{\mathrm{A}}$"
    
    for index, (name, amplitude, label) in enumerate(BRANCHES):
        ax = fig.add_subplot(grid[index, 0], projection="3d")
        ax.plot_surface(x, y, potential(r, theta, amplitude),
                        cmap=COLOR_MAP, norm=norm, rcount=len(angles),
                        ccount=len(radii), linewidth=0, antialiased=True)
        ax.set_zlim(*ENERGY_LIMITS)
        ax.set_xlabel("$x$", fontsize=20, labelpad=8)
        ax.set_ylabel("$y$", fontsize=20, labelpad=8)
        ax.zaxis.set_rotate_label(False)
        ax.set_zlabel(
            energy_label, fontsize=20, rotation=90, labelpad=8
        )
        ax.tick_params(axis="both", which="major", labelsize=16, pad=2)
        ax.zaxis.set_tick_params(labelsize=18, pad=2)
        ax.set_box_aspect((1, 1, 0.72))
        ax.view_init(elev=29, azim=-67)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.96, 0.96, 0.96, 1))
        ax.text2D(0.5, -0.15, label, transform=ax.transAxes, ha="center",
                  va="top", fontsize=18)

        color_axis = fig.add_subplot(grid[index, 1])
        color_axis.set_box_aspect(13)
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=COLOR_MAP),
            cax=color_axis,
        )
        cbar.set_label(energy_label, fontsize=20, rotation=90, labelpad=10)
        cbar.ax.tick_params(labelsize=16, length=5, width=1)

    fig.savefig("Fig3.png", format="png", dpi=450, bbox_inches="tight")
    fig.savefig("Fig3.eps", format="eps", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()



