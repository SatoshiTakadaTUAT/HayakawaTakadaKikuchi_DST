# Stress feedback and population transfer in an overdamped model of discontinuous shear thickening

This repository contains the Python scripts used to generate Figs. 1–5 of the manuscript. The model couples the stationary particle distribution in a two-well potential to a distortion amplitude driven by the particle stress. The figures show the potential geometry, the resulting stationary branches, the effect of removing outer dry friction, and a comparison with an exactly solvable harmonic model.

## Requirements

Install NumPy, SciPy, and Matplotlib in a Python 3 environment:

```sh
python3 -m pip install numpy scipy matplotlib
```

Fig. 3 uses Matplotlib's bundled `mpl_toolkits.mplot3d` and requests Times New Roman. Install that font in the plotting environment to reproduce the intended typography. Run all commands from the directory containing the scripts. Quotes around filenames with parentheses are required in Bash.

## Reproduce the figures

| Figure | Script | Output |
| --- | --- | --- |
| 1 | [Fig1.py](Fig1.py) | `Fig1.eps` |
| 2 | [Fig2_1.py](Fig2_1.py) computes the stationary branches, then [Fig2_2.py](Fig2_2.py) plots them | `branches.csv`, `Fig2.eps` |
| 3 | [Fig3.py](Fig3.py) | `Fig3.png`, `Fig3.eps` |
| 4 | [Fig4.py](Fig4.py) | `uniform_mobility.csv`, `Fig4.eps` |
| 5 | [Fig5.py](Fig5.py) | `Fig5.eps` |

```sh
python3 'Fig1.py'
OPENBLAS_NUM_THREADS=1 python3 Fig2_1.py
python3 'Fig2_2.py'
python3 'Fig3.py'
OPENBLAS_NUM_THREADS=1 python3 'Fig4.py' --workers 2
python3 Fig5.py
```

- **Fig. 1** shows the configuration space and radial cuts through the distorted potential.
- **Fig. 2** plots the distortion amplitude, drag viscosity, and outer occupation along the self-consistent stationary branches with outer dry friction. `branches.csv` contains the amplitude, imposed shear rate, drag stress, drag viscosity, and outer occupation. Rerun only the plotting script if this CSV already exists and the calculation settings are unchanged.
- **Fig. 3** compares the potentials on the low- and high-viscosity branches at the same imposed shear rate, 0.100. The script contains the two distortion amplitudes and can be run independently of Fig. 2.
- **Fig. 4** compares dry friction with uniform mobility, using drag and symmetric stresses in separate panels. To redraw the figure using the existing data, run `python3 'Fig4(3).py' --replot`. Regenerate the CSV after changing any parameter that affects the calculation or its sampling range.
- **Fig. 5** plots the harmonic-model comparison for linear and saturating feedback. The script evaluates the analytical branch relations and locates folds and landing states by scalar root finding.

The Fig. 2 and Fig. 4 calculations require repeated sparse linear solves and may take significantly longer than plotting. `OPENBLAS_NUM_THREADS=1` limits thread use when several worker processes are active. For Fig. 4, `--points` controls branch sampling, and `--spacing` sets the dry-friction grid spacing. The uniform-mobility grid spacing is set in the script.

## Citation

If you use these scripts, please cite the accompanying manuscript, *Stress feedback and population transfer in an overdamped model of discontinuous shear thickening*.
