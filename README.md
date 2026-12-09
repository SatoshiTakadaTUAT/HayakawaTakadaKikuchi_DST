# Stress feedback and population transfer in an overdamped model of discontinuous shear thickening

This repository contains Python scripts for generating Figs. 1–6 of the manuscript by **Hisao Hayakawa, Satoshi Takada, and Makoto R. Kikuchi**.

The figures illustrate how feedback between particle stress and an effective potential can produce hysteretic discontinuous shear thickening in the slow-feedback limit. They cover the two-well model with and without outer dry friction, the critical point at which two folds merge, and an exactly solvable harmonic comparison.

## Installation

Install NumPy, SciPy, and Matplotlib in a Python 3 environment.

```bash
python -m pip install numpy scipy matplotlib
```

Run the scripts from the repository root. The scripts read and write their data and figures in the current working directory.

## Reproducing the figures

The commands below assume the scripts are saved under the names in the **Script** column. If your copies have version suffixes such as `Fig1(7).py`, rename them to the corresponding names before running the commands.

| Figure | Script | Calculation or plot | Output |
| --- | --- | --- | --- |
| 1 | `Fig1.py` | Model schematic and radial cuts of the two-well potential | `Fig1.eps` |
| 2 | `Fig2_1.py` | Compute stationary branches with outer dry friction and drag-stress feedback | `branches.csv` |
| 2 | `Fig2_2.py` | Plot the distortion, drag viscosity, and outer-region occupation from `branches.csv` | `Fig2.eps` |
| 3 | `Fig3.py` | Plot the potential surfaces of the low- and high-viscosity states at an imposed shear rate of 0.100 using the amplitudes specified in the script | `Fig3.png`, `Fig3.eps` |
| 4 | `Fig4.py` | Compare the stationary branches for drag and symmetric stress feedback, with and without outer dry friction | `uniform_mobility.csv`, `Fig4.eps` |
| 5 | `Fig5.py` | Compute the folds and cusp for symmetric feedback at uniform mobility, and plot a fixed-rate section | `kappa_scan_data.npz`, `Fig5.eps` |
| 6 | `Fig6.py` | Plot the exact harmonic stationary responses for linear and saturating feedback | `Fig6.eps` |

To compute the required data and generate all figures, run

```bash
python Fig1.py
python Fig2_1.py
python Fig2_2.py
python Fig3.py
python Fig4.py
python Fig5.py
python Fig6.py
```

The stationary solves and fold searches for Figs. 2, 4, and 5 can take considerably longer than plotting. Figure 3 uses amplitudes specified in its script and can be generated independently.

### Redrawing from saved numerical data

If the data files are already available in the working directory, use these commands to regenerate the plots without repeating the stationary solves.

```bash
python Fig2_2.py                 # reads branches.csv
python Fig4.py --replot          # reads uniform_mobility.csv
python Fig5.py --replot          # reads kappa_scan_data.npz
```

For Fig. 4, `--workers` controls the number of worker processes, `--points` controls branch sampling, and `--spacing` sets the dry-friction grid spacing. For Fig. 5, `--spacing` sets the grid spacing for the uniform-mobility scan. Omit `--replot` to recompute the data after changing numerical settings. For Fig. 3, install Times New Roman if you want the typeface requested by the script.

## Citation

If you use these scripts, please cite the associated manuscript.

> H. Hayakawa, S. Takada, and M. R. Kikuchi, “Stress feedback and population transfer in an overdamped model of discontinuous shear thickening.”
