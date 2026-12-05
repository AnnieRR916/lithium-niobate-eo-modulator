"""
electro_optics.py
-----------------
Computes the perturbed optical impermeability tensor eta(E) = eta_0 + r @ E,
diagonalizes the 3D index ellipsoid, and slices it perpendicular to wavevector k_hat
to find the exact ordinary/extraordinary (slow/fast) transverse eigenmodes.
"""

from dataclasses import dataclass
import numpy as np
from src.materials import LithiumNiobate


@dataclass
class PerturbedCrystalState:
    eta_0: np.ndarray                   # 3x3 unperturbed impermeability diag(1/no^2, 1/no^2, 1/ne^2)
    delta_eta: np.ndarray               # 3x3 linear electro-optic perturbation
    eta_total: np.ndarray               # 3x3 total impermeability tensor
    principal_indices: np.ndarray       # (n1, n2, n3) perturbed 3D principal indices
    principal_axes: np.ndarray          # 3x3 columns = 3D principal axes eigenvectors
    slice_indices: tuple[float, float]  # (n_slow, n_fast) seen by light propagating along k_hat
    slice_axes: np.ndarray              # 3x2 columns = slow & fast unit polarization vectors


def voigt_to_tensor3x3(v: np.ndarray) -> np.ndarray:
    return np.array([
        [v[0], v[5], v[4]],
        [v[5], v[1], v[3]],
        [v[4], v[3], v[2]],
    ], dtype=np.float64)


def solve_electro_optic_state(
    crystal: LithiumNiobate,
    wavelength_m: float,
    e_field_vec: np.ndarray,
    k_hat: np.ndarray = np.array([0.0, 1.0, 0.0]),
) -> PerturbedCrystalState:
    e_vec = np.asarray(e_field_vec, dtype=np.float64)
    k_unit = np.asarray(k_hat, dtype=np.float64)
    k_unit /= np.linalg.norm(k_unit)

    n_o, n_e = crystal.refractive_indices(wavelength_m)
    eta_0 = np.diag([1.0 / n_o**2, 1.0 / n_o**2, 1.0 / n_e**2])

    r_voigt = crystal.electro_optic_tensor_voigt()
    delta_eta = voigt_to_tensor3x3(r_voigt @ e_vec)
    eta_total = eta_0 + delta_eta

    eigvals_3d, eigvecs_3d = np.linalg.eigh(eta_total)
    principal_indices = 1.0 / np.sqrt(eigvals_3d)

    # Slice 3D index ellipsoid with plane perpendicular to propagation k_hat
    ref = np.array([1.0, 0.0, 0.0]) if abs(k_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(k_unit, ref)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(k_unit, u1)
    basis_2d = np.column_stack([u1, u2])

    eta_2d = basis_2d.T @ eta_total @ basis_2d
    eigvals_2d, eigvecs_2d = np.linalg.eigh(eta_2d)

    # Sort ascending in eta -> descending in refractive index (slow axis first)
    order = np.argsort(eigvals_2d)
    eigvals_2d = eigvals_2d[order]
    eigvecs_2d = eigvecs_2d[:, order]

    n_slow, n_fast = 1.0 / np.sqrt(eigvals_2d)
    slice_axes_3d = basis_2d @ eigvecs_2d

    return PerturbedCrystalState(
        eta_0=eta_0,
        delta_eta=delta_eta,
        eta_total=eta_total,
        principal_indices=principal_indices,
        principal_axes=eigvecs_3d,
        slice_indices=(float(n_slow), float(n_fast)),
        slice_axes=slice_axes_3d,
    )


def analytical_v_pi(
    crystal: LithiumNiobate,
    wavelength_m: float,
    length_m: float,
    gap_m: float,
) -> float:
    n_o, n_e = crystal.refractive_indices(wavelength_m)
    eff_r = abs(n_e**3 * crystal.r33 - n_o**3 * crystal.r13)
    return (wavelength_m * gap_m) / (eff_r * length_m)