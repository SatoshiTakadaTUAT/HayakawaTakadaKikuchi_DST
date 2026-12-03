import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import exprel


TEMPERATURE = 0.05
KAPPA = 7.4

OUTER_MINIMUM = 1.2


INNER_JOIN = np.sqrt(0.6)

OUTER_JOIN = np.sqrt(2.94 / 2.5)


def build_generator(left_cells, right_cells, face_bias, spacing, cell_count):
    
    rate_scale = TEMPERATURE / spacing**2
    forward = rate_scale / exprel(-face_bias)
    reverse = rate_scale / exprel(face_bias)
    rates = np.r_[-forward, forward, reverse, -reverse]
    rows = np.r_[left_cells, right_cells, left_cells, right_cells]
    columns = np.r_[left_cells, left_cells, right_cells, right_cells]
    return coo_matrix(
        (rates, (rows, columns)), shape=(cell_count, cell_count)
    ).tocsc()


def radial_potential_gradient(radius):
    
    radius = np.asarray(radius)
    safe_radius = np.maximum(radius, 1e-60)
    return np.where(radius < INNER_JOIN, radius, np.where(radius < OUTER_JOIN, -1.5 * radius + 1.5 / safe_radius, radius - OUTER_MINIMUM * OUTER_MINIMUM / safe_radius))


def solve_dry_stress(case):
    
    shear_rate, amplitude, spacing, padding = case
    threshold = 2.0
    nx = 2 * int((3.8 + 0.9 * shear_rate + threshold + padding) / spacing) + 1
    ny = 2 * int((max(3.2, threshold + 1.75) + padding) / spacing) + 1
    x_grid = ((np.arange(nx) - nx // 2) * spacing)[:, None]
    y_grid = ((np.arange(ny) - ny // 2) * spacing)[None, :]
    x_faces = x_grid[:-1] + spacing / 2
    y_faces = y_grid[:, :-1] + spacing / 2

    def drift(x, y):
        radius = np.hypot(x, y)
        radial_stiffness = np.divide(radial_potential_gradient(radius), radius, out=np.ones_like(radius), where=radius > 0)
        safe_radius = np.maximum(radius, 1e-80)
        cos_theta = x / safe_radius
        sin_theta = y / safe_radius
        z = np.clip((radius - 0.7) / 0.5, 0, 1)
        profile = z ** 3 * (10 - 15 * z + 6 * z * z)
        slope = 60 * z * z * (1 - z) ** 2
        radial_gradient = -2 * amplitude * slope * cos_theta * sin_theta
        tangential_gradient = -2 * amplitude * profile * (cos_theta * cos_theta - sin_theta * sin_theta) / safe_radius
        bx = -radial_stiffness * x + shear_rate * y - radial_gradient * cos_theta + tangential_gradient * sin_theta
        by = -radial_stiffness * y - radial_gradient * sin_theta - tangential_gradient * cos_theta
        speed = np.hypot(bx, by)
        slip_factor = np.where(radius > 1, np.maximum(0, 1 - threshold / np.maximum(speed, 1e-99)), 1)
        return (bx * slip_factor, by * slip_factor)
    cell_ids = np.arange(nx * ny).reshape(nx, ny)
    left_cells = np.r_[cell_ids[:-1].ravel(), cell_ids[:, :-1].ravel()]
    right_cells = np.r_[cell_ids[1:].ravel(), cell_ids[:, 1:].ravel()]
    face_bias = np.r_[drift(x_faces, y_grid)[0].ravel(), drift(x_grid, y_faces)[1].ravel()] * spacing / TEMPERATURE
    generator = build_generator(left_cells, right_cells, face_bias, spacing, nx * ny)
    reference_cell = nx * ny // 2
    free_cells = np.arange(nx * ny) != reference_cell
    probability = np.ones(nx * ny)
    probability[free_cells] = spsolve(generator[free_cells, :][:, free_cells], -generator[free_cells, reference_cell].toarray().ravel())
    
    density_grid = probability.reshape(nx, ny) / probability.sum()
    radius = np.hypot(x_grid, y_grid)
    baseline_stress_observable = x_grid * y_grid * radial_potential_gradient(radius) / np.maximum(radius, 1e-60)
    drag_stress = (density_grid * y_grid * (shear_rate * y_grid - drift(x_grid, y_grid)[0])).sum()
    return (*case, density_grid[radius > 1].sum(), (density_grid * baseline_stress_observable).sum(), drag_stress, density_grid[:2, :].sum() + density_grid[-2:, :].sum() + density_grid[:, :2].sum() + density_grid[:, -2:].sum(), np.max(abs(generator @ density_grid.ravel())))


def solve_branch(amplitude):
    
    def objective(shear_rate):
        _, _, _, _, _, _, drag_stress, _, _ = solve_dry_stress(
            (shear_rate, amplitude, 0.032, 1.6)
        )
        return KAPPA * drag_stress - amplitude
    shear_rate = brentq(objective, 0.0, 0.15, xtol=1e-08)
    _, _, _, _, outer_probability, _, drag_stress, _, _ = solve_dry_stress((shear_rate, amplitude, 0.032, 1.6))
    return (amplitude, shear_rate, drag_stress, drag_stress / shear_rate, outer_probability)


def scan_branches():
    amplitudes = [0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.155, 0.17, 0.17626126, 0.19, 0.21, 0.235, 0.27, 0.31, 0.35, 0.39, 0.42, 0.43884269, 0.46, 0.49, 0.54, 0.59, 0.65, 0.7, 0.74866179, 0.8, 0.86]
    with ProcessPoolExecutor(4) as pool, open('branches.csv', 'w', newline='', buffering=1) as f:
        out = csv.writer(f)
        out.writerow(['A', 'gamma', 'S_drag', 'eta_drag', 'p_out'])
        out.writerows(pool.map(solve_branch, amplitudes))


if __name__ == "__main__":
    scan_branches()
