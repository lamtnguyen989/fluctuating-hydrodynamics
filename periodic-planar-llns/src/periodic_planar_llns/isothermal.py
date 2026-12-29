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
from .linear import *

N_FIELDS = 3

# ---------------------------------------------------
# Simulation advancements
# ---------------------------------------------------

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
            (jx * vx) + dp - stress_tensor[0],
            (jx * vy) - stress_tensor[2],
            (jy * vy) + dp - stress_tensor[1],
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

@partial(jax.jit, static_argnames="cfg", donate_argnums=0)
def advance(
    U: jnp.ndarray, 
    starting_step: int, 
    n_steps: int,
    key: jnp.ndarray, 
    cfg: IsothermalConfig,
    grid: SpectralGrid,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Advancing `n_steps` from `starting_step` of the simulation 
        Returns the state vector and minimal density over all cells for testings
    """
    # Checking grid and configurations compatibility (this check should run at trace time)
    if grid.mask.shape[0] != cfg.N:
        raise ValueError(f"Spectral grid and configurations mismatch detected!")

    # Main step logic
    def _step(i: int, carried_info: tuple[jnp.ndarray, jnp.ndarray]) -> tuple[jnp.ndarray, jnp.ndarray]:
        U, rho_min = carried_info
        W_1, W_2 = step_noise(key, step_index=starting_step+i, size=cfg.N)
        U = rk3_step(U, W_1, W_2, cfg, grid)
        return U, jnp.minimum(rho_min, cfg.rho0 + jnp.min(U[0]))

    # Advance
    return jax.lax.fori_loop(0, n_steps, _step, init_val=(U, jnp.asarray(jnp.inf, dtype=U.dtype)))


class PositivityError(RuntimeError):
    pass

def time_integrate(
    U: jnp.ndarray,
    starting_step: int,
    n_steps: int,
    key: jax.Array,
    cfg: IsothermalConfig,
    chunk: int | None = 1000,
    rho_floor_factor: float = 0.5,
    grid: SpectralGrid | None = None
) -> tuple[jnp.ndarray, int]:
    """
    Host-side driver for time-integration (or simulation advancement)
        Raises a runtime exception if density too low to safeguard results
        Returns the simulation state and next time step index if resume later
    """
    # Setting the loop
    if grid is None:
        grid = spectral_grid(cfg.N, cfg.L) 
    n = starting_step
    end = starting_step + n_steps
    rho_floor = rho_floor_factor * cfg.rho0
    while n < end:
        # Advance simulation by chunks in the time steps 
        k = min(chunk, end-n) if chunk is not None else end-n
        U, rho_min = advance(U, n, k, key, cfg, grid)
        n += k

        # Check for the density floor
        if not rho_min > rho_floor:
            raise PositivityError(f"Minimum density {float(rho_min)} drops below {rho_floor} by time step index {n}")

    return U, n

# ---------------------------------------------------
# Initial profiles
# ---------------------------------------------------

def initial_equilibrium_profile(key: jax.Array, cfg: IsothermalConfig, grid: SpectralGrid) -> jax.ndarray:
    """
    Draw up initial equilibrium state to start the simulation
        Just simply per-cell white noise sampling
    """
    # Cell statistics and white noise
    variances = equilibrium_static_variances_per_cell(cfg.rho0, cfg.kT, cfg.cT2, cfg.dV)
    white_noise = jax.random.normal(key, shape=(N_FIELDS, cfg.N, cfg.N))

    # Dealias initial white-noise cells state
    U = jnp.sqrt(variances).reshape(-1,1,1) * white_noise
    nonzero = grid.mask.at[0,0].set(0.0)
    return jnp.fft.irfft2(nonzero * jnp.fft.rfft2(U, axes=(-2, -1)), s=(cfg.N, cfg.N), axes=(-2, -1))

# ---------------------------------------------------
# Simulation (wrapper) entry point
# ---------------------------------------------------

def simulate(
    seed: int,
    starting_step: int,
    n_steps: int,
    cfg: IsothermalConfig,
    U: jnp.ndarray | None = None,
    chunk: int | None = 1000,
    rho_floor_factor: float = 0.5
) -> tuple[jnp.ndarray, int]:
    """
    Running the simulation
    """
    # Initialize states and operators
    init_key, step_key = jax.random.split(jax.random.key(seed))
    grid = spectral_grid(cfg.N, cfg.L)

    # Initial state or resume
    if U is None:
        if starting_step != 0:
            raise ValueError(f"A fresh run should starts at time step index 0, got starting step = {starting_step}")
        U = initial_equilibrium_profile(init_key, cfg, grid)
    
    # Run
    return time_integrate(U, starting_step, n_steps, step_key, cfg, 
                        chunk=chunk, rho_floor_factor=rho_floor_factor, grid=grid)
