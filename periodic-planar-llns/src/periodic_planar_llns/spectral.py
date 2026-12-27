"""
Psuedo-spectral operators on NxN periodic grid
"""

from __future__ import annotations
from typing import NamedTuple
import functools

import math
import jax.numpy as jnp
import numpy as np

class SpectralGrid(NamedTuple):
    nx: np.ndarray  # (N, 1) integer wavenumbers along x
    ny: np.ndarray  # (1, N//2+1) integer wavenumbers along y (non-negative)
    qx: np.ndarray  # (N, N//2+1) physical wavenumbers, 1/m
    qy: np.ndarray  # (N, N//2+1)
    mask: np.ndarray  # (N, N//2+1) 1.0 on retained modes (3|n_x| < N and 3|n_y| < N)

@functools.lru_cache(maxsize=None)
def spectral_grid(N: int, L: float) -> SpectralGrid:
    nx = np.fft.fftfreq(N, d=1.0 / N)[:, None]
    ny = np.fft.rfftfreq(N, d=1.0 / N)[None, :]
    k0 = 2.0 * math.pi / L
    qx = np.broadcast_to(k0 * nx, (N, N // 2 + 1)).copy()
    qy = np.broadcast_to(k0 * ny, (N, N // 2 + 1)).copy()
    mask = ((3 * np.abs(nx) < N) & (3 * np.abs(ny) < N)).astype(np.float64)
    return SpectralGrid(nx, ny, qx, qy, mask)