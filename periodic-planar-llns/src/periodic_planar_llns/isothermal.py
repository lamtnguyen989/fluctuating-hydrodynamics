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


