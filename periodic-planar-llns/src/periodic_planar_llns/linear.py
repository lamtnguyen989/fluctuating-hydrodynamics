"""
Linear theory of the models
    Mainly to be used to verify (test) implementations
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

@jax.jit
def stress_noise_covariance(
    kT: float,
    eta: float,
    zeta_c: float
) -> jnp.ndarray:
    """
    Continuum covariance of the stochastic stress flux
        Returns the covariance tensor data representation [Sigma_xx, Sigma_yy, Sigma_xy = Sigma_yx]
    """
    return 2.0 * kT * jnp.array(
        [
            [eta + zeta_c,  zeta_c - eta,   0.0],   # xx
            [zeta_c - eta,  eta + zeta_c,   0.0],   # yy
            [0.0,           0.0,            eta],   # xy = yx
        ]
    )

def equilibrium_static_variances_per_cell(
    rho: float,
    kT: float,
    cT2: float,
    dV: float,
) -> jnp.ndarray:
    """
    Derived equilibrium variances from general compressibility per cell statistics with no mean flow
        Derived from the referenced equations (39) - (46)
    """
    return jnp.array(
        [
            (rho * kT) / (cT2 * dV),    # Density variance
            (rho * kT) / (dV),          # Static momentum_x variance
            (rho * kT) / (dV),          # Static momentum_y variance
        ]
    )

def equilibrium_structure_factors(
    rho: float,
    kT: float,
    cT2: float,
) -> dict[str, float]:
    """
    Static structure factors S = V <|f_q|^2>, flat in q
    """
    return {
        "rho": rho * kT / cT2,  # = rho m for an ideal gas
        "u": kT / rho,          # Each velocity component (longitudinal and transverse)
        "j": rho * kT,
    }


