import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm",
    "ps.fonttype": 42,
    "font.size": 12,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

z=np.genfromtxt('branches.csv',delimiter=',',names=True)

amplitude = z["A"]
shear_rate = z["gamma"]
viscosity = z["eta_drag"]
outer_population = z["p_out"]

first_fold = np.argmin(abs(amplitude - 0.17626126))
second_fold = np.argmin(abs(amplitude - 0.43884269))

fig, axes = plt.subplots(3, 1, figsize=(4.8, 9.0), layout="constrained")
panels = [
    (amplitude, r"$A$", "(a)"),
    (viscosity, r"$\eta_{\mathrm{drag}}$", "(b)"),
    (outer_population, r"$p_{\mathrm{out}}$", "(c)"),
]
segments = [
    (slice(0, first_fold + 1), "#20659d", "-"),
    (slice(first_fold, second_fold + 1), "#848484", "--"),
    (slice(second_fold, None), "#a34325", "-"),
]

for ax, (values, ylabel, panel_label) in zip(axes, panels):
    for segment, color, linestyle in segments:
        ax.plot(
            shear_rate[segment], values[segment],
            color=color, linestyle=linestyle, lw=1.8, marker="o", ms=2.2,
        )
    ax.set_box_aspect(0.68)  # 描画領域の高さ / 幅
    ax.set_xlabel(r"$\dot\gamma$" + "\n" + panel_label, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_xlim(0.084, 0.116)
    ax.set_xticks([0.085, 0.095, 0.105, 0.115])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22)

ax=axes[1]

for xx,ya,yb,col in [(.10498282,.2269,.9637,'#a34325'),(.09377469,.6324,.1437,'#20659d')]:
    ax.annotate('',xy=(xx,yb),xytext=(xx,ya),arrowprops=dict(arrowstyle='-|>',color=col,lw=1.05,linestyle=':'))
fig.savefig("Fig2.eps", format="eps", bbox_inches="tight", pad_inches=0.20)
plt.close(fig)
