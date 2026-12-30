"""
Configurations to setup the model
"""

from __future__ import annotations
from typing import assert_never

from dataclasses import dataclass
import math
import sys

# Constants
K_B = 1.380649e-23          # Boltzmann constant
MIN_GRID_RESOLUTION = 32    # Grid resolution floor should be 32 x 32

# ---------------------------------------------------
# RK-3 constants
# ---------------------------------------------------

# Should have done more analysis, but using the standard stability polynomial
#       R(z) = 1 + z + z^2/2 + z^3/6

RK3_REAL_EXTENT = 1 + math.cbrt(math.sqrt(17) + 4) - math.cbrt(math.sqrt(17) - 4)
RK3_IMAG_EXTENT = math.sqrt(3.0)

# RK-3 stage weights (following Delong, et al)
RK3_WEIGHTS = [
    (1.0, (2.0 * math.sqrt(2.0) + math.sqrt(3.0)) / 5.0),
    (1.0, (3.0 * math.sqrt(3.0) - 4.0 * math.sqrt(2.0)) / 5.0),
    (1.0, (math.sqrt(2.0) - 2.0 * math.sqrt(3.0)) / 10.0)
]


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
    L_z: float | None   # Length in z-dimension (slab thickness)
    T0: float           # Temperature (K)
    cfl: float          # CFL constant
    dt: float | None    # Time-step size, should be derived from the stability constants by default
    m: float            # Molecular mass
    rho0: float         # Molecular density
    eta: float          # Shear viscosity
    zeta: float         # Bulk viscosity
    noise: bool         # Variable for incorporating noise
    convention: str     # Computing convention, either  # "slab" (3D gas, z-invariant) or "2d" (true 2D fluid dynamics)

    # Constructor checks
    def __post_init__(self):
        if self.convention.lower() not in ("slab", "2d"):
            raise ValueError(f"convention must be 'slab' or '2d', got {self.convention!r} instead.")
        if self.N < MIN_GRID_RESOLUTION:
            raise ValueError(f"N must be at least {MIN_GRID_RESOLUTION} (resolution floor), got {self.N} instead.")
        if self.dt is None:
            object.__setattr__(self, "dt", self.cfl * self.dt_limit())
        if self.dt <= 0:
            raise ValueError("dt must be positive!")
        if self.L_z is None:
            print(f"Defaulting slab thickness to {self.h} (grid-spacing)", file=sys.stderr)
            object.__setattr__(self, "L_z", self.h)

    # ----- Geometry from the config -----
    @property
    def L(self) -> float:
        """
        Planar square length
        """
        return self.N * self.h
    
    @property
    def dV(self) -> float:
        """
        Cell volume (mostly for use in `slab` convention)
        """
        return self.h**2 * self.L_z
    
    @property
    def V(self) -> float:
        """
        Box volume for the structure-factor normalization
        """
        return self.L**2 * self.L_z

    # ----- Spectral space considerations -----
    @property
    def k_max(self) -> int:
        """
        2/3-dealiasing retained modes
        """
        return (self.N - 1) // 3

    @property
    def q_max(self) -> float:
        """
        Largest q or Fourier mode under the dealising
        """
        return (2.0 * math.pi / self.L) * self.k_max * math.sqrt(2.0)

    # ----- Physics -----
    @property
    def kT(self) -> float:
        """
        Thermal energy
        """
        return K_B * self.T0
    
    @property
    def cT2(self) -> float:
        """
        Isothermal sound speed squared
        """
        return self.kT / self.m

    @property
    def p0(self) -> float:
        """
        Background pressure
        """
        return self.rho0 * self.cT2
    
    @property
    def zeta_c(self) -> float:
        """
        Bulk viscosity at chosen stress convention
        """
        match self.convention.lower():
            case "slab":
                return self.zeta + (self.eta / 3.0)
            case "2d":
                return self.zeta
            case _ as unreachable:
                assert_never(unreachable)

    @property
    def nu(self) -> float:
        """
        Kinematic viscosity
        """
        return self.eta / self.rho0
    
    @property
    def nu_L(self) -> float:
        """
        Logitudinal kineatic viscosity
        """
        return (self.eta + self.zeta_c) / self.rho0

    # ----- Time-stepping stability consideration -----
    def dt_limit(self):
        """
        Stable RK3 maximal timestep size
        """
        dt_acoustic = RK3_IMAG_EXTENT / (math.sqrt(self.cT2) * self.q_max)
        dt_diffusion = RK3_REAL_EXTENT / (self.nu_L * self.q_max**2)
        return min(dt_acoustic, dt_diffusion)


# ---------------------------------------------------
# Default configuration (argon at 300 K, 1 atm)
# ---------------------------------------------------
def default_argon_isothermal_config(*,
    N: int = 64,
    h: float = 1.25e-6,
    L_z: float | None = None,
    T0: float = 300.0,
    cfl: float = 0.5,
    dt: float | None = None, 
    m: float = 6.6335209e-26,
    rho0: float = 1.6228,
    eta: float = 2.27e-5,
    zeta: float = 0.0,
    noise: bool = True,
    convention: str = "slab",
) -> IsothermalConfig:
    """
    IsothermalConfig with argon defaults.
    """
    return IsothermalConfig(
        N=N, h=h, L_z=L_z, T0=T0, cfl=cfl, dt=dt, m=m, rho0=rho0,
        eta=eta, zeta=zeta, noise=noise, convention=convention,
    )
