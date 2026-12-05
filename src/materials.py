"""
materials.py
------------
Physical and optical properties of congruent Lithium Niobate (LiNbO3),
crystal point group 3m (trigonal).

Physical Basis:
1. Uniaxial Birefringence: Trigonal 3-fold symmetry around the c-axis (Z) makes
   X and Y optically degenerate (n_o), while spontaneous ferroelectric polarization
   along Z stiffens electronic restoring forces along Z (n_e < n_o, negative uniaxial).
2. Pockels Tensor (3m): Lack of inversion symmetry permits linear Delta_eta = r @ E.
   Mirror symmetry (x -> -x) and 3-fold rotation around Z reduce 18 components
   to 4 independent coefficients: r13, r22, r33, r51.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LithiumNiobate:
    """
    Stores Zelmon Sellmeier dispersion equations and the 6x3 Pockels electro-optic
    tensor r_{Ij} (in meters/Volt) for congruent LiNbO3 (point group 3m).
    """

    # Room-temperature Pockels coefficients (m/V)
    r13: float = 8.6e-12
    r22: float = 3.4e-12
    r33: float = 30.8e-12
    r51: float = 28.0e-12

    def refractive_indices(self, wavelength_m: float) -> tuple[float, float]:
        """
        Computes ordinary (n_o, along X & Y) and extraordinary (n_e, along Z)
        refractive indices using Zelmon et al. (1997) Sellmeier equations.
        """
        lam_um = wavelength_m * 1e6
        lam2 = lam_um ** 2

        no_sq = (
            1.0
            + (2.6734 * lam2) / (lam2 - 0.01764)
            + (1.2290 * lam2) / (lam2 - 0.05914)
            + (12.614 * lam2) / (lam2 - 474.60)
        )
        ne_sq = (
            1.0
            + (2.9804 * lam2) / (lam2 - 0.02047)
            + (0.5981 * lam2) / (lam2 - 0.0666)
            + (8.9543 * lam2) / (lam2 - 416.08)
        )
        return float(np.sqrt(no_sq)), float(np.sqrt(ne_sq))

    def electro_optic_tensor_voigt(self) -> np.ndarray:
        """
        Returns the 6x3 electro-optic tensor r_{Ij} (m/V) for point group 3m:
        Rows (Voigt): 0:xx, 1:yy, 2:zz, 3:yz, 4:xz, 5:xy
        Cols (Field): 0:Ex, 1:Ey, 2:Ez
        """
        r = np.zeros((6, 3), dtype=np.float64)

        # Response to Ex (survives mirror m_x only when x appears twice: xz*Ex, xy*Ex)
        r[4, 0] = self.r51
        r[5, 0] = -self.r22

        # Response to Ey (locked to Ex via 120-degree C3 rotation around Z)
        r[0, 1] = -self.r22
        r[1, 1] = self.r22
        r[3, 1] = self.r51

        # Response to Ez (optic axis: preserves diagonal ellipsoid, stretches X/Y via r13 and Z via r33)
        r[0, 2] = self.r13
        r[1, 2] = self.r13
        r[2, 2] = self.r33

        return r

    def electro_optic_tensor_rank3(self) -> np.ndarray:
        """
        Expands the 6x3 Voigt matrix into the full symmetric 3x3x3 tensor r_{ijk}
        (symmetric in first two indices i, j) for direct coordinate transformations.
        """
        r_voigt = self.electro_optic_tensor_voigt()
        voigt_map = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        r3 = np.zeros((3, 3, 3), dtype=np.float64)
        for voigt_idx, (i, j) in enumerate(voigt_map):
            r3[i, j, :] = r_voigt[voigt_idx, :]
            r3[j, i, :] = r_voigt[voigt_idx, :]
        return r3