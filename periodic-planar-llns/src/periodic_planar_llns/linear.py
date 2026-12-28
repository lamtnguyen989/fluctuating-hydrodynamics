"""
Linear theory of the models
    Mainly to be used to verify (test) implementations
"""

from __future__ import annotations

from periodic_planar_llns import IsothermalConfig
import numpy as np
import jax
import jax.numpy as jnp

def stress_noise_covariance(
    kT: float,
    eta: float,
    zeta_c: float
) -> jnp.ndarray:
    """
    Continuum covariance of the stochastic stress flux
    """
    return 2.0 * kT * jax.Array(
        [
            [zeta_c + eta, 0.0, zeta_c - eta],
            [0.0, eta, 0.0],
            [zeta_c - eta, 0.0, eta + zeta_c]
        ]
    )
