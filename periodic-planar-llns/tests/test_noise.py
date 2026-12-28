import jax
import jax.numpy as jnp

from periodic_planar_llns.noise import stress_tensor_noise, step_noise

import pytest

def test_deterministic_time_step_noise():
    """
    Testing reproducibility of noise generations
    """
    # Same keys (seeds)
    key = jax.random.key(67)
    a1, b1 = step_noise(key, step_index=69, grid_size=100)
    a2, b2 = step_noise(key, step_index=69, grid_size=100)

    # Different keys than above
    a3, b3 = step_noise(key, step_index=420, grid_size=100)

    # Tests
    assert jnp.array_equal(a1, a2) and jnp.array_equal(b1, b2)
    assert not jnp.array_equal(a1, b1)
    assert not jnp.array_equal(a1, a3) and not jnp.array_equal(b2, b3)
    
    