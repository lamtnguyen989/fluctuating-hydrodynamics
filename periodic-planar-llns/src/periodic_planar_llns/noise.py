"""
Stochastic fluxes
"""

from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

from .config import IsothermalConfig

def stress_tensor_noise(
    xi: jnp.ndarray,
    KT: jnp.ndarray | float,
    eta: jnp.ndarray | float, 
    zeta_c: jnp.ndarray | float,
    dV: float,
    dt: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Discretization of stochastic stress tensor noise
    """
    # Noise scailing matrix
    Z_xx = math.sqrt(2.0) * xi[0]
    Z_yy = math.sqrt(2.0) * xi[1]
    Z_xy = xi[2]

    # Scailing and incorporation factors
    scale = 1.0 / (math.sqrt(dV * dt))
    a = math.sqrt(2.0 * eta * KT)
    b = math.sqrt(0.5 * zeta_c * KT)

    # Stress tensor
    tr_Z = Z_xx + Z_yy
    Sigma_xx = scale * (a * (Z_xx - 0.5 * tr_Z) + (b * tr_Z))
    Sigma_yy = scale * (a * (Z_yy - 0.5 * tr_Z) + (b * tr_Z))
    Sigma_xy = scale * (a * Z_xy)

    return Sigma_xx, Sigma_yy, Sigma_xy
