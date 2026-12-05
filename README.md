# 3D Simulation of a Lithium Niobate ($`\text{LiNbO}_3`$) Linear Electro-Optic Amplitude Modulator

An interactive 3D photonics and crystal-optics simulation workbench modeling the **linear electro-optic (Pockels) effect**, **3D optical indicatrix perturbation**, **polarization evolution**, and **RF amplitude modulation** in congruent Lithium Niobate ($`\text{LiNbO}_3`$, trigonal point group $3m$).

![3D Optical Indicatrix and Wave Evolution](docs/Image1.png)

![Transfer Curve and Dynamic RF Modulation](docs/Image2.png)

![Live Impermeability Matrix and Equations](docs/Image3.png)

---

## 1. Physical Foundation & Mathematical Derivation

### 1.1 Microscopic Origin of Uniaxial Birefringence ($n_o$ vs. $n_e$)
When an optical wave propagates through a dielectric crystal, its oscillating electric field $`\mathbf{E}_{\text{opt}}`$ displaces valence electron clouds, inducing an electric polarization $`\mathbf{P} = \varepsilon_0 \boldsymbol{\chi}\mathbf{E}_{\text{opt}}`$ that re-radiates and slows the wave's phase velocity to $v_p = c/n$.

- In **$`\text{LiNbO}_3`$** (trigonal crystal system, point group $3m$), a 3-fold rotational symmetry axis ($C_3$) runs along the crystallographic **$c$-axis (defined as $Z$)**. Because a symmetric second-rank tensor cannot distinguish axes separated by $120^\circ$ in the basal plane, $X$ and $Y$ are optically degenerate ($`\varepsilon_{xx} = \varepsilon_{yy} = n_o^2`$).
- Along the $Z$-axis, $`\text{Li}^+`$ and $`\text{Nb}^{5+}`$ cations sit displaced inside the oxygen octahedra, creating a permanent spontaneous ferroelectric polarization $`P_s \parallel \hat{\mathbf{z}}`$. This stiffens the electronic restoring force along $Z$ relative to the $XY$-plane ($`k_z > k_x = k_y`$), lowering the susceptibility ($`\chi_{zz} < \chi_{xx}`$) and making light travel faster when polarized along $Z$:
  $$n_e < n_o \quad (\text{Negative Uniaxial Crystal: } n_o \approx 2.211, \; n_e \approx 2.138 \text{ at } \lambda = 1550\text{ nm})$$
- **Ordinary vs. Extraordinary Waves:** For a wave propagating at angle $\theta$ to the $Z$-axis (e.g., in the $YZ$-plane), the polarization perpendicular to $Z$ ($`\mathbf{E}_{\text{opt}} \parallel \hat{\mathbf{x}}`$) always experiences $n_o$ regardless of direction (**ordinary wave**). The orthogonal polarization in the $YZ$-plane samples both $n_o$ and $n_e$, experiencing an angle-dependent index (**extraordinary wave**):
  $$\frac{1}{n_e^2(\theta)} = \frac{\cos^2\theta}{n_o^2} + \frac{\sin^2\theta}{n_e^2}$$

---

### 1.2 Why the Linear Pockels Effect Requires Non-Centrosymmetry
Expanding the relative optical impermeability tensor $`\boldsymbol{\eta} = \boldsymbol{\varepsilon}^{-1}`$ in powers of an applied low-frequency electric field $\mathbf{E}$:
$$\eta_{ij}(\mathbf{E}) = \eta_{ij}^{(0)} + \sum_{k=1}^{3} r_{ijk} E_k + \sum_{k,l=1}^{3} s_{ijkl} E_k E_l + \cdots$$
Under spatial inversion ($\mathbf{r} \to -\mathbf{r}$), the polar vector $\mathbf{E} \to -\mathbf{E}$ while the second-rank tensor $`\eta_{ij} \to +\eta_{ij}`$. In a **centrosymmetric** crystal (such as Silicon), invariance requires $`\eta_{ij}(-\mathbf{E}) = \eta_{ij}(\mathbf{E})`$, forcing $`r_{ijk} = 0`$. Because $`\text{LiNbO}_3`$ **lacks inversion symmetry**, $+E_z$ pushes ions *with* the spontaneous polarization while $-E_z$ pushes *against* it, yielding a strong linear electro-optic response.

---

### 1.3 Symmetry Reduction of $`r_{ijk}`$ for Point Group $3m$
Applying **Neumann's Principle** ($`r'_{abc} = \sum R_{ai}R_{bj}R_{ck}r_{ijk} = r_{abc}`$) under the two generators of point group $3m$:
1. **Mirror plane $m_x$ ($x \to -x$):** Any component containing an odd number of $x$ ($1$) indices changes sign and must vanish ($8$ Voigt components eliminated).
2. **3-fold rotation $C_3$ ($120^\circ$ around $Z$):** Eliminates $`r_{32}, r_{43}`$ and locks $`r_{13} = r_{23}`$, $`r_{51} = r_{42}`$, and $`r_{12} = r_{61} = -r_{22}`$.

Out of $18$ contracted Voigt entries, only **$4$ independent coefficients** survive ($`r_{13} \approx 8.6`$, $`r_{22} \approx 3.4`$, $`r_{33} \approx 30.8`$, $`r_{51} \approx 28.0\text{ pm/V}`$), yielding the perturbed $3 \times 3$ impermeability matrix:

$$
\boldsymbol{\eta}(\mathbf{E}) = \begin{pmatrix}
\frac{1}{n_o^2} - r_{22}E_y + r_{13}E_z & -r_{22}E_x & r_{51}E_x \\\\
-r_{22}E_x & \frac{1}{n_o^2} + r_{22}E_y + r_{13}E_z & r_{51}E_y \\\\
r_{51}E_x & r_{51}E_y & \frac{1}{n_e^2} + r_{33}E_z
\end{pmatrix}
$$

- **Transverse $Z$-Field ($`\mathbf{E} = (0,0,E_z)`$):** Off-diagonal elements vanish; the ellipsoid stretches along $X, Y, Z$ without rotating and exploits the largest coefficient $`r_{33}`$.
- **Transverse $X$- or $Y$-Field ($`E_x, E_y \neq 0`$):** Off-diagonal $`r_{51}`$ and $`r_{22}`$ terms appear, **rotating the 3D principal axes** of the crystal.

---

### 1.4 Eigenvalue Solution, Phase Retardation & Amplitude Modulation
1. **3D Eigen-Decomposition:** Solving $`\boldsymbol{\eta}(\mathbf{E})\hat{\mathbf{v}}_m = \lambda_m \hat{\mathbf{v}}_m`$ yields the perturbed refractive indices $`n'_m = 1/\sqrt{\lambda_m}`$ and rotated 3D principal axes $`\hat{\mathbf{v}}_m`$.
2. **2D Transverse Slicing:** Projecting $\boldsymbol{\eta}(\mathbf{E})$ onto the plane perpendicular to propagation vector $\hat{\mathbf{k}}$ ($`\boldsymbol{\eta}_{2\text{D}} = \mathbf{B}^T\boldsymbol{\eta}\mathbf{B}`$) extracts the exact slow and fast refractive indices ($`n_{\text{slow}}, n_{\text{fast}}`$) and orthogonal polarization eigenstates.
3. **Phase Retardation & Modulation:** Over crystal length $L$ and electrode gap $d$ ($E_z = V/d$), the accumulated phase retardation is:
   $$\Gamma(V) = \frac{2\pi}{\lambda}(n_{\text{slow}} - n_{\text{fast}})L = \Gamma_0 + \Delta\Gamma(V), \qquad V_\pi = \frac{\lambda \, d}{\vert{}n_e^3 r_{33} - n_o^3 r_{13}\vert{} L}$$
   Between crossed polarizers ($\pm 45^\circ$), intensity transmittance follows $`T_{\text{pol}}(V) = \sin^2\left(\frac{\Gamma(V)}{2}\right)`$, while a push-pull Mach-Zehnder Interferometer (MZI) follows $`T_{\text{MZI}}(V) = \cos^2\left(\frac{\Delta\phi_{\text{MZI}} + \phi_{\text{bias}}}{2}\right)`$ with half the $V_\pi$.

---

## 2. Key Simulation Features & Engineering Insights
- **3D Optical Indicatrix Visualizer:** Displays the 3D index ellipsoid with adjustable deformation exaggeration, applied $\mathbf{E}$-field vector, wavevector $\hat{\mathbf{k}}$, and the 2D transverse slice ellipse.
- **3D Electric Field Evolution $\mathbf{E}(s)$:** Shows incident $+45^\circ$ linear light evolving into circular polarization at $V_\pi/2$ and rotating to $-45^\circ$ at $V_\pi$ inside the crystal volume.
- **Dynamic RF Modulation & Bias Point Analysis:** Demonstrates why biasing at **Quadrature ($V_\pi/2$)** produces linear analog modulation, whereas biasing at **Null ($0\text{ V}$)** causes second-harmonic frequency doubling.
- **Analytical Unit Test Suite (`pytest`):** Numerically verifies Neumann's $3m$ tensor invariance, angular dispersion $n_e(\theta)$, first-order Taylor expansion limits, and $V_\pi$ extinction.

---

## 3. Repository Structure & Quickstart

```text
lithium-niobate-eo-modulator/
├── app.py                         # Interactive Streamlit + Plotly 3D dashboard
├── docs/                          # Simulation screenshots for documentation
├── pytest.ini                     # Pytest root path configuration
├── requirements.txt               # Python dependencies
├── src/
│   ├── materials.py               # Zelmon Sellmeier dispersion & 3m Pockels tensor
│   ├── electro_optics.py          # 3D impermeability perturbation & 2D plane slicing
│   ├── propagation.py             # 3D wave trajectory, Jones calculus, MZI & RF driver
│   └── visuals.py                 # 3D Plotly indicatrix, E-field helix & RF plots
└── tests/
    └── test_analytical_limits.py  # Symmetry & analytical physics verification tests