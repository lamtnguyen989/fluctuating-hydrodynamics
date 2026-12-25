"""
Configurations to setup the model
"""

from __future__ import annotations

from dataclasses import dataclass
import math

# Constants
K_B = 1.380649e-23 # Boltzmann constant
MIN_GRID_RESOLUTION = 32    # Grid resolution floor should be 32 x 32

# Statbility region constants for the time-stepping
RK3_REAL_EXTENT = 2.51
RK3_IMAG_EXTENT = math.sqrt(3.0)

# ---------------------------------------------------
# Configurations data
# ---------------------------------------------------
@dataclass(frozen=True)
class IsothermalConfig:
    """
    Isothermal LLNS config for a N x N doubly periodic planar flow
    """
    N: int              # Simulating grid resolution along both dimension
    h: float            # Grid-spacing (m)
    T0: float           # Temperature (K)
    cfl: float          # CFL constant
    dt: float | None    # Time-step size, should be derived from the stability constants by default
    m: float            # Molecular mass
    rho0: float         # Molecular density
    eta: float          # Shear viscosity
    zeta: float         # Bulk viscosity
    convention: str     # Computing convention, either  # "slab" (3D gas, z-invariant) or "2d" (true 2D fluid dynamics)

    # Constructor checks
    def __post_init__(self):
        if self.convention not in ("slab", "2d"):
            raise ValueError(f"convention must be 'slab' or '2d', got {self.convention!r} instead.")
        if self.N < MIN_GRID_RESOLUTION:
            raise ValueError(f"N must be at least {MIN_N} (resolution floor), got {self.N} instead.")

    # Geometry from the config
    @property
    def L(self) -> float:
        return self.N * self.h