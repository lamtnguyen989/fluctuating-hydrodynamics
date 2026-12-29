"""
Computing the isothermal model
    Since T stays constant, the energy equation is dropped, hence this simplies the model to the system
        dt rho + div(rho v) = 0
        dt (rho v) + div(rho (v ⊗ v) + pI) =  div(stress_tensor) + div(Sigma)
    where
        p:  (k_B * T_0)/m * rho (pressure)
        stress_tensor: eta(grad v + grad v^T - div(v)I) + zeta_c (div v)I
        Sigma: The stochastic stress noise tensor
"""

from __future__ import annotations
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from .config import *
from .noise import *
from .spectral import *

def primitives(U: jax.ndarray, cfg: IsothermalConfig):
    """
    Pointwise primitives
    """
    rho = cfg.rho0 + U[0]
    vx, vy = U[1]/rho, U[2]/rho
    dp = cfg.cT2 * U[0]
    return rho, vx, vy, dp

def rhs(
    U: jnp.ndarray,         # State vector
    W: jnp.ndarray,         # Stage noise
    cfg: IsothermalConfig,  # problem config
    grid: SpectralGrid      # Spectral operator grid
) -> jnp.ndarray:
    """
    Computing dU/dt for the state U
    """
    N = cfg.N
    rho, vx, vy, dp = primitives(U, cfg)

    # Computing velocity gradients dv[a,b] = dv_a/dx_b
    dv = spectral_gradient_projection(f=jnp.stack([vx, vy]), grid=grid)
    vx_dx, vx_dy, vy_dx, vy_dy = dv[0,0], dv[0,1], dv[1,0], dv[1,1]
    div_v = vx_dx + vy_dy

    # Stress tensor 
    stress_xx = cfg.eta * (vx_dx - vy_dy) + (cfg.zeta_c * div_v)
    stress_xy = cfg.eta * (vy_dx + vx_dy)
    stress_yy = cfg.eta * (vy_dy - vx_dx) + (cfg.zeta_c * div_v)
    stress_tensor = jnp.stack([stress_xx, stress_yy, stress_xy])

    # Stress noise injection
    if cfg.noise:
        stress_tensor += stress_tensor_noise(xi=W, kT=cfg.kT, eta=cfg.eta, zeta_c=cfg.zeta_c, dV=cfg.dV, dt=cfg.dt)
    
    # Fluxes
    jx, jy = U[1], U[2]     # Mass flux equivalent to momentum density here
    fluxes = jnp.stack(
        [
            jx,
            jy,
            (jx * vx) + dp - stress_xx,
            (jx * vy) - stress_xy,
            (jy * vy) + dp - stress_yy,
        ]
    )

    fluxes_hat = jnp.fft.rfft2(fluxes, axes=(-2,-1))
    iqx, iqy = 1j * grid.qx, 1j * grid.qy

    # Via rearraging, we essentially have the system dU/dt = -div(fluxes)
    div = jnp.stack(
        [
            (iqx * fluxes_hat[0]) + (iqy * fluxes_hat[1]),
            (iqx * fluxes_hat[2]) + (iqy * fluxes_hat[3]),
            (iqx * fluxes_hat[3]) + (iqy * fluxes_hat[4]),
        ]
    )
    return -jnp.fft.irfft2(grid.mask * div, s=(N, N), axes=(-2,-1))

def rk3_step(
    U: jnp.ndarray,         # State vector
    W_1: jnp.ndarray,       # Noise field 1 for the step
    W_2: jnp.ndarray,       # Noise field 2 for the step
    cfg: IsothermalConfig,  # config of the problem
    grid: SpectralGrid      # Spectral operator grid
) -> jnp.ndarray:
    """
    Computing the RK3 time step
    """
    # Setups
    dt = cfg.dt
    P = partial(spectral_projection, grid=grid)

    # Explicit stochastic RK3 stepping
    alpha, beta = zip(*RK3_WEIGHTS)
    U_stage1 = P(U + rhs(U, alpha[0]*W_1 + beta[0]*W_2, cfg, grid) * dt)
    U_stage2 = P(0.75*U + 0.25*(U_stage1 + rhs(U=U_stage1, W=alpha[1]*W_1 + beta[1]*W_2, cfg=cfg, grid=grid)*dt))
    return P(U/3.0 + (2.0/3.0) * (U_stage2 + rhs(U=U_stage2, W=alpha[2]*W_1 + beta[2]*W_2, cfg=cfg, grid=grid)*dt))
