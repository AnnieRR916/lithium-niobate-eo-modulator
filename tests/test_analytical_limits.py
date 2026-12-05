"""
test_analytical_limits.py
-------------------------
Verifies:
1. Neumann's Principle: exact 3m point-group invariance (mirror m_x & 120-deg C3 rotation)
   of the rank-3 Pockels tensor r_{ijk}.
2. Zero-field recovery of n_o (X, Y) and n_e (Z), plus angular extraordinary index n_e(theta).
3. First-order Taylor agreement for Z-field perturbation.
4. Half-wave voltage V_pi phase shift (pi) and 100% modulator transmittance.
5. Principal-axis rotation under transverse X-field via r51.
"""

import numpy as np
from src.materials import LithiumNiobate
from src.electro_optics import solve_electro_optic_state, analytical_v_pi
from src.propagation import propagate_field_3d


def test_3m_point_group_symmetry_invariance():
    """Verifies R_ai R_bj R_ck r_ijk == r_abc for 3m generators (mirror m_x and 120-deg C3)."""
    crystal = LithiumNiobate()
    r3 = crystal.electro_optic_tensor_rank3()

    # Generator 1: Mirror plane perpendicular to X (x -> -x)
    R_mirror = np.diag([-1.0, 1.0, 1.0])
    r3_mirror = np.einsum("ai,bj,ck,ijk->abc", R_mirror, R_mirror, R_mirror, r3)
    assert np.allclose(r3_mirror, r3, atol=1e-24)

    # Generator 2: 3-fold rotation (120 deg) around optic axis Z
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    R_c3 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    r3_c3 = np.einsum("ai,bj,ck,ijk->abc", R_c3, R_c3, R_c3, r3)
    assert np.allclose(r3_c3, r3, atol=1e-24)


def test_uniaxial_birefringence_and_angular_extraordinary_index():
    """
    Verifies n_o along X/Y, n_e along Z, and the index ellipsoid angular law
    1/n_e(theta)^2 = cos^2(theta)/n_o^2 + sin^2(theta)/n_e^2 for propagation at angle theta to Z.
    """
    crystal = LithiumNiobate()
    lam = 1550e-9
    n_o, n_e = crystal.refractive_indices(lam)

    # Propagation at theta = 35 deg from Z in the YZ plane
    theta = np.deg2rad(35.0)
    k_hat = np.array([0.0, np.sin(theta), np.cos(theta)])
    state = solve_electro_optic_state(crystal, lam, np.zeros(3), k_hat)

    n_e_theta_expected = 1.0 / np.sqrt((np.cos(theta) / n_o) ** 2 + (np.sin(theta) / n_e) ** 2)
    assert np.isclose(state.slice_indices[0], n_o, rtol=1e-12)
    assert np.isclose(state.slice_indices[1], n_e_theta_expected, rtol=1e-12)


def test_z_field_matches_first_order_taylor():
    crystal = LithiumNiobate()
    lam = 632.8e-9
    n_o, n_e = crystal.refractive_indices(lam)
    ez = 5e5
    state = solve_electro_optic_state(crystal, lam, np.array([0.0, 0.0, ez]))
    assert np.isclose(state.slice_indices[0], n_o - 0.5 * n_o**3 * crystal.r13 * ez, rtol=1e-9)
    assert np.isclose(state.slice_indices[1], n_e - 0.5 * n_e**3 * crystal.r33 * ez, rtol=1e-9)


def test_v_pi_gives_pi_retardation_and_unity_transmission():
    crystal = LithiumNiobate()
    lam, length, gap = 1550e-9, 20e-3, 1e-3
    v_pi = analytical_v_pi(crystal, lam, length, gap)
    zero_state = solve_electro_optic_state(crystal, lam, np.zeros(3))
    vpi_state = solve_electro_optic_state(crystal, lam, np.array([0.0, 0.0, v_pi / gap]))
    traj = propagate_field_3d(vpi_state, zero_state, lam, length, compensate_static=True)
    assert np.isclose(abs(traj.gamma_eo), np.pi, rtol=1e-4)
    assert np.isclose(traj.transmittance_pol, 1.0, atol=1e-10)


def test_x_field_rotates_principal_axes():
    crystal = LithiumNiobate()
    state = solve_electro_optic_state(crystal, 1550e-9, np.array([1e6, 0.0, 0.0]))
    assert not np.isclose(state.delta_eta[0, 2], 0.0)
    assert np.any(np.max(np.abs(state.principal_axes), axis=0) < 0.9999)