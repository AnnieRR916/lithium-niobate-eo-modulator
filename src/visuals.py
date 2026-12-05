"""
visuals.py
----------
Builds interactive 3D and 2D Plotly visualizations for the Lithium Niobate
electro-optic amplitude modulator:
1. 3D Perturbed Index Ellipsoid + Transverse Polarization Ellipse
2. 3D Propagating Optical Electric Field Vector E(s) inside the Crystal
3. Modulator Transfer Function T(V) & Dynamic RF Waveform Response
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.electro_optics import PerturbedCrystalState
from src.propagation import WaveTrajectory3D


def build_index_ellipsoid_figure(
    state: PerturbedCrystalState,
    zero_state: PerturbedCrystalState,
    e_field_vec: np.ndarray,
    k_hat: np.ndarray,
    exaggeration: float = 2000.0,
) -> go.Figure:
    """
    Renders the 3D Index Ellipsoid by keeping natural birefringence (n_o vs n_e)
    at true 1x scale while magnifying ONLY the voltage-induced shift Delta_n(V).
    """
    # Separate natural uniaxial shape from voltage-induced electro-optic shift
    delta_n_eo = state.principal_indices - zero_state.principal_indices
    radii = np.clip(zero_state.principal_indices + exaggeration * delta_n_eo, 0.5, 4.0)

    # Parametric unit sphere -> ellipsoid in principal eigen-basis -> rotate to crystal XYZ
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 32)
    x_s = radii[0] * np.outer(np.cos(u), np.sin(v))
    y_s = radii[1] * np.outer(np.sin(u), np.sin(v))
    z_s = radii[2] * np.outer(np.ones_like(u), np.cos(v))

    pts = np.stack([x_s, y_s, z_s], axis=-1)
    pts_rot = pts @ state.principal_axes.T

    fig = go.Figure()

    # 1. Translucent 3D Index Ellipsoid
    fig.add_trace(go.Surface(
        x=pts_rot[:, :, 0],
        y=pts_rot[:, :, 1],
        z=pts_rot[:, :, 2],
        colorscale="Viridis",
        opacity=0.35,
        showscale=False,
        name="Index Ellipsoid",
        hoverinfo="skip",
    ))

    # 2. 2D Transverse Index Ellipse (same scaling rule so it hugs the 3D surface!)
    phi = np.linspace(0, 2 * np.pi, 120)
    n_slow, n_fast = state.slice_indices
    n_slow_0, n_fast_0 = zero_state.slice_indices
    r_slow = float(np.clip(n_slow_0 + exaggeration * (n_slow - n_slow_0), 0.5, 4.0))
    r_fast = float(np.clip(n_fast_0 + exaggeration * (n_fast - n_fast_0), 0.5, 4.0))

    e_slow_hat = state.slice_axes[:, 0]
    e_fast_hat = state.slice_axes[:, 1]

    ellipse_pts = (
        np.outer(r_slow * np.cos(phi), e_slow_hat)
        + np.outer(r_fast * np.sin(phi), e_fast_hat)
    )
    fig.add_trace(go.Scatter3d(
        x=ellipse_pts[:, 0],
        y=ellipse_pts[:, 1],
        z=ellipse_pts[:, 2],
        mode="lines",
        line=dict(color="#FF4B4B", width=6),
        name="Transverse Slice (⊥ k)",
    ))

    # 3. Slow and Fast Transverse Polarization Eigen-Axes
    for vec, label, col, pos in [
        (e_slow_hat * (r_slow + 0.55), f"Slow (n={n_slow:.5f})", "#FF4B4B", "top right"),
        (e_fast_hat * (r_fast + 0.55), f"Fast (n={n_fast:.5f})", "#00CC96", "top left"),
    ]:
        fig.add_trace(go.Scatter3d(
            x=[-vec[0], vec[0]],
            y=[-vec[1], vec[1]],
            z=[-vec[2], vec[2]],
            mode="lines+text",
            line=dict(color=col, width=5),
            text=["", label],
            textposition=pos,
            name=label,
        ))

    # 4. Propagation Vector k_hat and Applied Electric Field Vector E
    k_vis = (k_hat / np.linalg.norm(k_hat)) * 3.1
    fig.add_trace(go.Scatter3d(
        x=[0, k_vis[0]], y=[0, k_vis[1]], z=[0, k_vis[2]],
        mode="lines+text",
        line=dict(color="#FFA15A", width=5, dash="dash"),
        text=["", "k (Light)"],
        textposition="bottom right",
        name="Propagation k",
    ))

    e_norm = np.linalg.norm(e_field_vec)
    if e_norm > 1e-3:
        e_vis = (e_field_vec / e_norm) * 3.3
        fig.add_trace(go.Scatter3d(
            x=[0, e_vis[0]], y=[0, e_vis[1]], z=[0, e_vis[2]],
            mode="lines+text",
            line=dict(color="#AB63FA", width=6),
            text=["", "E_applied"],
            textposition="bottom left",
            name="Applied E-field",
        ))

    fig.update_layout(
        title=f"3D Optical Indicatrix (EO Shift Exaggerated {exaggeration:.0f}×)",
        scene=dict(
            xaxis=dict(title="Crystal X", range=[-3.8, 3.8]),
            yaxis=dict(title="Crystal Y", range=[-3.8, 3.8]),
            zaxis=dict(title="Crystal Z (Optic Axis)", range=[-3.8, 3.8]),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(orientation="h", y=-0.05),
        height=480,
    )
    return fig

def build_3d_wave_propagation_figure(
    traj: WaveTrajectory3D,
    pol_in_angle_deg: float = 45.0,
    analyzer_angle_deg: float = -45.0,
) -> go.Figure:
    s_mm = traj.z_coords * 1e3
    L_mm = s_mm[-1]
    e_slow = traj.e_slow_comp
    e_fast = traj.e_fast_comp

    fig = go.Figure()

    # 1. Main 3D Optical Electric Field Curve E(s)
    fig.add_trace(go.Scatter3d(
        x=s_mm,
        y=e_slow,
        z=e_fast,
        mode="lines",
        line=dict(color="#00D4FF", width=6),
        name="3D Optical E-Field E(s)",
    ))

    # 2. Field Vector Spokes
    step = max(1, len(s_mm) // 45)
    spoke_x, spoke_y, spoke_z = [], [], []
    for i in range(0, len(s_mm), step):
        spoke_x.extend([s_mm[i], s_mm[i], None])
        spoke_y.extend([0.0, e_slow[i], None])
        spoke_z.extend([0.0, e_fast[i], None])

    fig.add_trace(go.Scatter3d(
        x=spoke_x, y=spoke_y, z=spoke_z,
        mode="lines",
        line=dict(color="rgba(0, 212, 255, 0.35)", width=2),
        name="Field Vectors",
        hoverinfo="skip",
    ))

    # 3. Wall Projections
    wall = -1.25
    fig.add_trace(go.Scatter3d(
        x=s_mm, y=e_slow, z=np.full_like(s_mm, wall),
        mode="lines",
        line=dict(color="rgba(255, 75, 75, 0.55)", width=3),
        name="Slow-Axis Component",
    ))
    fig.add_trace(go.Scatter3d(
        x=s_mm, y=np.full_like(s_mm, wall), z=e_fast,
        mode="lines",
        line=dict(color="rgba(0, 204, 150, 0.55)", width=3),
        name="Fast-Axis Component",
    ))

    # 4. Exit Polarization Ellipse at s = L
    phase_cycle = np.linspace(0, 2 * np.pi, 100)
    theta_in = np.deg2rad(pol_in_angle_deg)
    ell_slow = np.cos(theta_in) * np.cos(phase_cycle)
    ell_fast = np.sin(theta_in) * np.cos(phase_cycle - traj.gamma_total)

    fig.add_trace(go.Scatter3d(
        x=np.full_like(phase_cycle, L_mm),
        y=ell_slow,
        z=ell_fast,
        mode="lines",
        line=dict(color="#FFD700", width=6),
        name="Exit Polarization Ellipse (s=L)",
    ))

    # 5. Output Analyzer Axis
    theta_out = np.deg2rad(analyzer_angle_deg)
    ay, az = np.cos(theta_out) * 1.15, np.sin(theta_out) * 1.15
    fig.add_trace(go.Scatter3d(
        x=[L_mm, L_mm], y=[-ay, ay], z=[-az, az],
        mode="lines",
        line=dict(color="#FF4B4B", width=5, dash="dash"),
        name=f"Analyzer Axis ({analyzer_angle_deg:.0f}°)",
    ))

    # 6. Crystal Wireframe Box
    b = 1.25
    box_edges = [
        ([0, L_mm], [-b, -b], [-b, -b]), ([0, L_mm], [b, b], [-b, -b]),
        ([0, L_mm], [-b, -b], [b, b]),   ([0, L_mm], [b, b], [b, b]),
        ([0, 0], [-b, b], [-b, -b]),     ([0, 0], [-b, b], [b, b]),
        ([0, 0], [-b, -b], [-b, b]),     ([0, 0], [b, b], [-b, b]),
        ([L_mm, L_mm], [-b, b], [-b, -b]), ([L_mm, L_mm], [-b, b], [b, b]),
        ([L_mm, L_mm], [-b, -b], [-b, b]), ([L_mm, L_mm], [b, b], [-b, b]),
    ]
    bx, by, bz = [], [], []
    for xs, ys, zs in box_edges:
        bx.extend([xs[0], xs[1], None])
        by.extend([ys[0], ys[1], None])
        bz.extend([zs[0], zs[1], None])

    fig.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz,
        mode="lines",
        line=dict(color="rgba(180, 180, 180, 0.4)", width=2),
        name="LiNbO3 Crystal Boundary",
        hoverinfo="skip",
    ))

    fig.update_layout(
        title=f"3D Electric Field Evolution in Crystal (Γ = {traj.gamma_total / np.pi:.2f}π rad)",
        scene=dict(
            xaxis_title="Propagation Distance s (mm)",
            yaxis_title="E_slow (a.u.)",
            zaxis_title="E_fast (a.u.)",
            aspectratio=dict(x=2.2, y=1.0, z=1.0),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(orientation="h", y=-0.05),
        height=480,
    )
    return fig


def build_transfer_and_rf_figure(
    voltages: np.ndarray,
    transmittance: np.ndarray,
    v_current: float,
    t_current: float,
    v_pi: float,
    time_ns: np.ndarray,
    v_rf_t: np.ndarray,
    i_out_t: np.ndarray,
    mode_label: str,
) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"{mode_label} Transfer Curve T(V)",
            "Dynamic RF Modulation: V(t) vs. Optical Output I_out(t)",
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(x=voltages, y=transmittance, mode="lines", name="T(V)", line=dict(color="#00D4FF", width=3)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[v_current], y=[t_current], mode="markers",
            name="Operating Point",
            marker=dict(color="#FF4B4B", size=13, line=dict(color="white", width=2)),
        ),
        row=1, col=1,
    )
    fig.add_vline(
        x=v_pi, line_dash="dash", line_color="#FFD700",
        annotation_text=f"Vπ = {v_pi:.1f} V", row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=time_ns, y=i_out_t, mode="lines",
            name="Optical Out I_out(t)/I_in",
            line=dict(color="#00CC96", width=3),
        ),
        row=1, col=2, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=time_ns, y=v_rf_t, mode="lines",
            name="Applied Voltage V(t) [V]",
            line=dict(color="#AB63FA", width=2, dash="dot"),
        ),
        row=1, col=2, secondary_y=True,
    )

    fig.update_xaxes(title_text="Applied Voltage V (Volts)", row=1, col=1)
    fig.update_yaxes(title_text="Normalized Transmittance I_out / I_in", range=[-0.05, 1.08], row=1, col=1)

    fig.update_xaxes(title_text="Time (ns)", row=1, col=2)
    fig.update_yaxes(title_text="Optical Transmittance", range=[-0.05, 1.08], row=1, col=2, secondary_y=False)
    fig.update_yaxes(title_text="Drive Voltage (V)", row=1, col=2, secondary_y=True)

    fig.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20), legend=dict(orientation="h", y=-0.18))
    return fig