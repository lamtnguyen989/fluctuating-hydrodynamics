"""
Computing the isothermal model
"""

from __future__ import annotations
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from .config import *
from .noise import *
from .spectral import *

