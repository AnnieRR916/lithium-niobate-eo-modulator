"""
propagation.py
--------------
Simulates 3D optical electric field propagation inside the LiNbO3 crystal,
Jones calculus polarization transmission, MZI interference, and RF modulation.
"""

from dataclasses import dataclass
import numpy as np
from src.materials import LithiumNiobate
from src.electro_optics import PerturbedCrystalState, solve_electro_optic_state


@dataclass
class WaveTrajectory3D:
    """Spatial evolution of the optical E-field vector E(s) through the crystal."""
    z_coords: np.ndarray         # Propagation distance [0, L] (m)
    e_field_3d: np.ndarray       # (N, 3) 3D electric field vector along crystal
    e_slow_comp: np.ndarray      # (N,) slow-axis component
    e_fast_comp: np.ndarray      # (N,) fast-axis component
    gamma_total: float           # Effective phase retardation Gamma (rad)
    gamma_static: float          # Zero-field natural birefringence phase Gamma_0 (rad)
    gamma_eo: float              # Voltage-induced phase shift Delta_Gamma(V) (rad)
    transmittance_pol: float     # Output transmittance I_out / I_in through analyzer


def propagate_field_3d(
    state: PerturbedCrystalState,
    zero_field_state: PerturbedCrystalState,
    wavelength_m: float,
    length_m: float,
    pol_in_angle_deg: float = 45.0,
    analyzer_angle_deg: float = -45.0,
    compensate_static: bool = True,
    num_points: int = 400,
    visual_wave_cycles: float | None = None,
) -> WaveTrajectory3D:
    """
    Propagates the optical E-field through crystal length L and evaluates output intensity.
    """
    n_slow, n_fast = state.slice_indices
    e_slow_hat = state.slice_axes[:, 0]
    e_fast_hat = state.slice_axes[:, 1]

    n_slow_0, n_fast_0 = zero_field_state.slice_indices
    gamma_static = (2.0 * np.pi / wavelength_m) * (n_slow_0 - n_fast_0) * length_m
    gamma_raw = (2.0 * np.pi / wavelength_m) * (n_slow - n_fast) * length_m
    gamma_eo = gamma_raw - gamma_static
    gamma_eff = gamma_eo if compensate_static else gamma_raw

    theta_in = np.deg2rad(pol_in_angle_deg)
    c_slow = np.cos(theta_in)
    c_fast = np.sin(theta_in)

    s = np.linspace(0.0, length_m, num_points)
    s_norm = s / length_m

    if visual_wave_cycles is not None:
        phi_carrier = 2.0 * np.pi * visual_wave_cycles * s_norm
    else:
        phi_carrier = (2.0 * np.pi * n_slow / wavelength_m) * s

    phi_ret = gamma_eff * s_norm
    e_slow_comp = c_slow * np.cos(phi_carrier)
    e_fast_comp = c_fast * np.cos(phi_carrier - phi_ret)

    e_field_3d = np.outer(e_slow_comp, e_slow_hat) + np.outer(e_fast_comp, e_fast_hat)

    # Jones vector projection onto output analyzer
    theta_out = np.deg2rad(analyzer_angle_deg)
    jones_exit = np.array([c_slow, c_fast * np.exp(-1j * gamma_eff)], dtype=np.complex128)
    analyzer = np.array([np.cos(theta_out), np.sin(theta_out)], dtype=np.complex128)
    transmittance = float(np.abs(np.vdot(analyzer, jones_exit)) ** 2)

    return WaveTrajectory3D(
        z_coords=s,
        e_field_3d=e_field_3d,
        e_slow_comp=e_slow_comp,
        e_fast_comp=e_fast_comp,
        gamma_total=float(gamma_eff),
        gamma_static=float(gamma_static),
        gamma_eo=float(gamma_eo),
        transmittance_pol=transmittance,
    )


def compute_transfer_curve(
    crystal: LithiumNiobate,
    wavelength_m: float,
    length_m: float,
    gap_m: float,
    voltages: np.ndarray,
    field_direction: np.ndarray = np.array([0.0, 0.0, 1.0]),
    k_hat: np.ndarray = np.array([0.0, 1.0, 0.0]),
    mode: str = "polarization",
    compensate_static: bool = True,
    mzi_push_pull: bool = True,
    mzi_bias_rad: float = np.pi / 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweeps voltage V and returns (voltages, transmittance T(V))."""
    f_dir = np.asarray(field_direction, dtype=np.float64)
    f_dir /= np.linalg.norm(f_dir)

    zero_state = solve_electro_optic_state(crystal, wavelength_m, np.zeros(3), k_hat)
    transmittance = np.zeros_like(voltages, dtype=np.float64)

    for idx, v in enumerate(voltages):
        e_vec = (v / gap_m) * f_dir
        state = solve_electro_optic_state(crystal, wavelength_m, e_vec, k_hat)

        if mode == "polarization":
            traj = propagate_field_3d(
                state=state,
                zero_field_state=zero_state,
                wavelength_m=wavelength_m,
                length_m=length_m,
                compensate_static=compensate_static,
                num_points=2,
            )
            transmittance[idx] = traj.transmittance_pol
        elif mode == "mzi":
            n_e_0 = zero_state.slice_indices[1]
            n_e_v = state.slice_indices[1]
            dphi_1 = (2.0 * np.pi / wavelength_m) * (n_e_v - n_e_0) * length_m
            dphi_tot = (2.0 * dphi_1) if mzi_push_pull else dphi_1
            transmittance[idx] = np.cos(0.5 * (dphi_tot + mzi_bias_rad)) ** 2
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return voltages, transmittance


def simulate_rf_modulation(
    crystal: LithiumNiobate,
    wavelength_m: float,
    length_m: float,
    gap_m: float,
    v_bias: float,
    v_rf_amplitude: float,
    rf_freq_hz: float,
    time_array: np.ndarray,
    mode: str = "polarization",
    compensate_static: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulates time-domain optical output I_out(t) for V(t) = V_bias + V_rf sin(2*pi*f*t)."""
    v_t = v_bias + v_rf_amplitude * np.sin(2.0 * np.pi * rf_freq_hz * time_array)
    _, i_out_t = compute_transfer_curve(
        crystal=crystal,
        wavelength_m=wavelength_m,
        length_m=length_m,
        gap_m=gap_m,
        voltages=v_t,
        mode=mode,
        compensate_static=compensate_static,
    )
    return v_t, i_out_t