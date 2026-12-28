"""
Stochastic fluxes
"""

from __future__ import annotations
from functools import partial

import math
import numpy as np
import jax
import jax.numpy as jnp

STRESS_NOISE_DIM = 3

@jax.jit
def stress_tensor_noise(
    xi: jnp.ndarray,
    kT: jnp.ndarray | float,
    eta: jnp.ndarray | float, 
    zeta_c: jnp.ndarray | float,
    dV: jnp.ndarray | float,
    dt: jnp.ndarray | float
) -> jax.Array:
    """
    Discretization of stochastic stress tensor noise
    """
    # Symmetric Gaussian matrix
    Z_xx = math.sqrt(2.0) * xi[0]
    Z_yy = math.sqrt(2.0) * xi[1]
    Z_xy = xi[2]

    # Scailing and incorporation factors
    scale = 1.0 / (jnp.sqrt(dV * dt))
    a = jnp.sqrt(2.0 * eta * kT)
    b = jnp.sqrt(0.5 * zeta_c * kT)

    # Stress tensor
    tr_Z = Z_xx + Z_yy
    Sigma_xx = scale * (a * (Z_xx - 0.5 * tr_Z) + (b * tr_Z))
    Sigma_yy = scale * (a * (Z_yy - 0.5 * tr_Z) + (b * tr_Z))
    Sigma_xy = scale * (a * Z_xy)

    return jnp.stack([Sigma_xx, Sigma_yy, Sigma_xy])

@partial(jax.jit, static_argnames="size")
def step_noise(
    key: jax.Array,
    step_index: int | jax.Array,
    size: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Deterministic noise generation for the timesteps
    """
    key_1, key_2 = jax.random.split(jax.random.fold_in(key, step_index))
    shape = (STRESS_NOISE_DIM, size, size)

    return jax.random.normal(key_1, shape, dtype=jnp.float64), jax.random.normal(key_2, shape, dtype=jnp.float64)
