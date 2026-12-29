"""
Psuedo-spectral operators on NxN periodic grid
"""

from __future__ import annotations
from typing import NamedTuple
import functools

import math
import jax
import jax.numpy as jnp
import numpy as np

class SpectralGrid(NamedTuple):
    nx: jnp.ndarray  # (N, 1) integer wavenumbers along x
    ny: jnp.ndarray  # (1, N//2+1) integer wavenumbers along y (non-negative)
    qx: jnp.ndarray  # (N, N//2+1) physical wavenumbers, 1/m
    qy: jnp.ndarray  # (N, N//2+1)
    mask: jnp.ndarray  # (N, N//2+1) 1.0 on retained modes (3|n_x| < N and 3|n_y| < N)

def spectral_grid(N: int, L: float) -> SpectralGrid:
    nx = jnp.fft.fftfreq(N, d=1.0 / N)[:, None]
    ny = jnp.fft.rfftfreq(N, d=1.0 / N)[None, :]
    k0 = 2.0 * math.pi / L
    qx = jnp.broadcast_to(k0 * nx, (N, N // 2 + 1)).copy()
    qy = jnp.broadcast_to(k0 * ny, (N, N // 2 + 1)).copy()
    mask = ((3 * jnp.abs(nx) < N) & (3 * jnp.abs(ny) < N)).astype(jnp.float64)
    return SpectralGrid(nx, ny, qx, qy, mask)

def spectral_projection(f: jnp.ndarray, grid: SpectralGrid) -> jnp.ndarray:
    """
    Projection onto dealiased modes
    """
    N = grid.mask.shape[0]
    f_hat = grid.mask * jnp.fft.rfft2(f, axes=(-2,-1))
    return jnp.fft.irfft2(f_hat, s=(N, N), axes=(-2,-1))

def spectral_gradient_projection(f: jnp.ndarray, grid: SpectralGrid) -> jnp.ndarray:
    """
    Projecting spectral gradients with 2/3-dealias mask applied
    """
    N = grid.mask.shape[0]
    f_hat = f_hat = grid.mask * jnp.fft.rfft2(f, axes=(-2,-1))
    grad_f_hat = jnp.stack([1j * grid.qx * f_hat,  1j * grid.qy * f_hat], axis=-3)
    return jnp.fft.irfft2(grad_f_hat, s=(N, N), axes=(-2,-1))
