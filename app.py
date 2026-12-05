"""
app.py
------
Interactive 3D Physics & Engineering Workbench for a Lithium Niobate (LiNbO3)
Linear Electro-Optic (Pockels) Amplitude Modulator.

Run with: streamlit run app.py
"""

import numpy as np
import streamlit as st
from src.materials import LithiumNiobate
from src.electro_optics import solve_electro_optic_state, analytical_v_pi
from src.propagation import (
    propagate_field_3d,
    compute_transfer_curve,
    simulate_rf_modulation,
)
from src.visuals import (
    build_index_ellipsoid_figure,
    build_3d_wave_propagation_figure,
    build_transfer_and_rf_figure,
)

st.set_page_config(
    page_title="LiNbO3 Electro-Optic Modulator 3D Simulator",
    layout="wide",
)

st.title("Lithium Niobate ($\mathrm{LiNbO_3}$) Linear Electro-Optic Amplitude Modulator")
st.markdown(
    "Interactive 3D simulation of the **Pockels effect**, **optical indicatrix perturbation**, "
    "**polarization evolution**, and **amplitude modulation** in trigonal $3m$ $\mathrm{LiNbO_3}$."
)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Optical & Crystal Geometry")
wavelength_nm = st.sidebar.select_slider(
    "Laser Wavelength λ (nm)",
    options=[532.0, 632.8, 850.0, 1064.0, 1310.0, 1550.0],
    value=1550.0,
)
length_mm = st.sidebar.slider("Crystal Length L (mm)", min_value=5.0, max_value=50.0, value=20.0, step=1.0)
gap_mm = st.sidebar.slider("Electrode Gap d (mm)", min_value=0.05, max_value=5.0, value=1.0, step=0.05)

orientation_preset = st.sidebar.selectbox(
    "Crystal Cut & Field Orientation",
    options=[
        "Transverse Z-Field (k ∥ Y, E ∥ Z) — Exploits r33",
        "Transverse X-Field (k ∥ Y, E ∥ X) — Axes Rotate via r51",
        "Tilted Field (k ∥ Y, E in XZ plane at 45°)",
        "Propagation along X, Z-Field (k ∥ X, E ∥ Z)",
    ],
)

if "Transverse Z-Field" in orientation_preset:
    k_hat = np.array([0.0, 1.0, 0.0])
    f_dir = np.array([0.0, 0.0, 1.0])
elif "Transverse X-Field" in orientation_preset:
    k_hat = np.array([0.0, 1.0, 0.0])
    f_dir = np.array([1.0, 0.0, 0.0])
elif "Tilted Field" in orientation_preset:
    k_hat = np.array([0.0, 1.0, 0.0])
    f_dir = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
else:
    k_hat = np.array([1.0, 0.0, 0.0])
    f_dir = np.array([0.0, 0.0, 1.0])

st.sidebar.header("2. Modulator & Drive Controls")
mod_mode = st.sidebar.radio(
    "Modulator Architecture",
    options=["Crossed Polarizers (+45° / -45°)", "Mach-Zehnder Interferometer (Push-Pull)"],
)
mode_key = "polarization" if "Polarizers" in mod_mode else "mzi"

compensate_static = st.sidebar.checkbox(
    "Compensate Static Birefringence (Γ₀ = 0)",
    value=True,
    help="Simulates a Babinet-Soleil compensator cancelling natural (n_o - n_e)L retardation.",
)

crystal = LithiumNiobate()
lam_m = wavelength_nm * 1e-9
L_m = length_mm * 1e-3
d_m = gap_mm * 1e-3
v_pi_ref = analytical_v_pi(crystal, lam_m, L_m, d_m)
if mode_key == "mzi":
    v_pi_display = v_pi_ref * (
        abs(crystal.refractive_indices(lam_m)[1]**3 * crystal.r33 - crystal.refractive_indices(lam_m)[0]**3 * crystal.r13)
        / (2.0 * crystal.refractive_indices(lam_m)[1]**3 * crystal.r33)
    )
else:
    v_pi_display = v_pi_ref

v_max_slider = float(np.ceil(max(2.2 * v_pi_display, 50.0) / 10.0) * 10.0)
bias_preset = st.sidebar.selectbox(
    "Quick Bias Point Preset",
    options=["Manual Slider", "Null Point (0 V)", "Quadrature Point (Vπ / 2)", "Half-Wave Peak (Vπ)"],
)

if bias_preset == "Null Point (0 V)":
    v_dc = 0.0
elif bias_preset == "Quadrature Point (Vπ / 2)":
    v_dc = float(0.5 * v_pi_display)
elif bias_preset == "Half-Wave Peak (Vπ)":
    v_dc = float(v_pi_display)
else:
    v_dc = st.sidebar.slider("DC Bias Voltage V_DC (V)", min_value=-v_max_slider, max_value=v_max_slider, value=float(0.5 * v_pi_display), step=1.0)

v_rf_amp = st.sidebar.slider("RF Modulation Amplitude V_RF (V)", min_value=0.0, max_value=float(0.6 * v_pi_display), value=float(0.15 * v_pi_display), step=0.5)
exaggeration = st.sidebar.slider("3D Ellipsoid Exaggeration (×)", min_value=500.0, max_value=10000.0, value=3000.0, step=500.0)

# --- RUN PHYSICS ENGINE ---
e_vec = (v_dc / d_m) * f_dir
zero_state = solve_electro_optic_state(crystal, lam_m, np.zeros(3), k_hat)
state = solve_electro_optic_state(crystal, lam_m, e_vec, k_hat)

traj = propagate_field_3d(
    state=state,
    zero_field_state=zero_state,
    wavelength_m=lam_m,
    length_m=L_m,
    pol_in_angle_deg=45.0,
    analyzer_angle_deg=-45.0,
    compensate_static=compensate_static,
    num_points=450,
    visual_wave_cycles=10.0,
)

# Compute current transmittance in active mode
v_sweep = np.linspace(-v_max_slider, v_max_slider, 300)
_, t_sweep = compute_transfer_curve(
    crystal, lam_m, L_m, d_m, v_sweep,
    field_direction=f_dir, k_hat=k_hat, mode=mode_key, compensate_static=compensate_static,
)
_, t_now_arr = compute_transfer_curve(
    crystal, lam_m, L_m, d_m, np.array([v_dc]),
    field_direction=f_dir, k_hat=k_hat, mode=mode_key, compensate_static=compensate_static,
)
t_current = float(t_now_arr[0])

# Simulate 1 GHz RF drive over 3 ns
t_ns = np.linspace(0, 3.0, 300)
v_rf_t, i_out_t = simulate_rf_modulation(
    crystal, lam_m, L_m, d_m, v_dc, v_rf_amp, 1e9, t_ns * 1e-9,
    mode=mode_key, compensate_static=compensate_static,
)

# --- TOP KPI METRICS ---
n_o, n_e = crystal.refractive_indices(lam_m)
n_slow, n_fast = state.slice_indices
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Half-Wave Voltage Vπ", f"{v_pi_display:.1f} V")
col2.metric("EO Phase Shift ΔΓ(V)", f"{traj.gamma_eo / np.pi:.3f} π rad")
col3.metric("Output Transmittance", f"{t_current * 100:.1f} %")
col4.metric("Transverse Δn (slow−fast)", f"{(n_slow - n_fast):.6f}")
col5.metric("Electric Field |E|", f"{np.linalg.norm(e_vec) / 1e3:.1f} kV/m")

# --- 3D INTERACTIVE VISUALS ---
c_left, c_right = st.columns(2)
with c_left:
    fig_ellipsoid = build_index_ellipsoid_figure(state, zero_state, e_vec, k_hat, exaggeration=exaggeration)
    st.plotly_chart(fig_ellipsoid, use_container_width=True)
    st.caption(
        "**What to look for:** When E is along Z, the ellipsoid stretches along X, Y, Z without rotating. "
        "Switch to **Transverse X-Field** or **Tilted Field** to see off-diagonal r₅₁ terms tilt the slow/fast axes!"
    )

with c_right:
    fig_wave = build_3d_wave_propagation_figure(traj, pol_in_angle_deg=45.0, analyzer_angle_deg=-45.0)
    st.plotly_chart(fig_wave, use_container_width=True)
    st.caption(
        "**What to look for:** At ΔΓ = 0, E(s) stays linear at +45° (blocked by -45° analyzer). "
        "At ΔΓ = 0.5π (Quadrature), E(s) spirals into a circle. At ΔΓ = π (Vπ), E(s) flips to -45° (100% transmitted)."
    )

# --- TRANSFER CURVE & RF WAVEFORM ---
fig_rf = build_transfer_and_rf_figure(
    v_sweep, t_sweep, v_dc, t_current, v_pi_display, t_ns, v_rf_t, i_out_t, mod_mode
)
st.plotly_chart(fig_rf, use_container_width=True)

# --- LIVE PHYSICS & TENSOR INSPECTION ---
with st.expander("Inspect Live Perturbed Impermeability Matrix η(E) & Governing Equations"):
    eq_col, mat_col = st.columns(2)
    with eq_col:
        st.latex(r"\Delta \eta_{ij} = \sum_{k=1}^{3} r_{ijk} E_k, \qquad n'_m = \frac{1}{\sqrt{\lambda_m(\boldsymbol{\eta})}}")
        st.latex(r"\Gamma(V) = \frac{2\pi}{\lambda}(n_{\text{slow}} - n_{\text{fast}})L, \qquad T_{\text{pol}}(V) = \sin^2\!\left(\frac{\Gamma(V)}{2}\right)")
        st.write(f"**Unperturbed indices at {wavelength_nm} nm:** $n_o = {n_o:.5f}$, $n_e = {n_e:.5f}$")
        st.write(f"**Static birefringence phase $\Gamma_0$:** ${traj.gamma_static / np.pi:.2f}\\pi$ rad (why thermal stabilization or a compensator is needed!)")
    with mat_col:
        st.write(r"**Perturbation Matrix $\Delta\boldsymbol{\eta} \times 10^6$:**")
        st.dataframe(np.round(state.delta_eta * 1e6, 4))