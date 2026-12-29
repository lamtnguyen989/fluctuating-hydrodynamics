import jax
import jax.numpy as jnp

from periodic_planar_llns.config import *
from periodic_planar_llns.noise import *
from periodic_planar_llns.linear import stress_noise_covariance

import pytest

def test_deterministic_time_step_noise():
    """
    Testing reproducibility of noise generations
    """
    # Same keys (seeds)
    key = jax.random.key(67)
    a1, b1 = step_noise(key, step_index=69, size=100)
    a2, b2 = step_noise(key, step_index=69, size=100)

    # Different keys than above
    a3, b3 = step_noise(key, step_index=420, size=100)

    # Tests
    assert jnp.array_equal(a1, a2) and jnp.array_equal(b1, b2)
    assert not jnp.array_equal(a1, b1)
    assert not jnp.array_equal(a1, a3) and not jnp.array_equal(b2, b3)
    
@pytest.mark.parametrize("convention, zeta", [("slab", 0.0), ("2d", 0.0), ("slab", 1.3e-5), ("2d", 1.3e-5)])
def test_stress_noise_covariance(convention, zeta):
    """
    Testing whether or not the discrete stress tensor sampling follow the theoretical noise covariance
        Note that the covariance is asymptotic estimate so relative tolerance is needed at finite size
    """
    # Setting up the parametrized config
    cfg = default_argon_isothermal_config(N=64, convention=convention, zeta=zeta)
    
    # Covariance expectation
    covariance_expectation = stress_noise_covariance(kT=cfg.kT, eta=cfg.eta, zeta_c=cfg.zeta_c)

    # Compute the stress noise and its sample covariance
    size = 6967420
    white_noise = jax.random.normal(jax.random.key(69), (STRESS_NOISE_DIM, size), dtype=jnp.float64)
    sigma = jnp.stack(stress_tensor_noise(xi=white_noise, kT=cfg.kT, eta=cfg.eta, zeta_c=cfg.zeta_c, dV=cfg.dV, dt=cfg.dt))
    sigma *= jnp.sqrt(cfg.dV * cfg.dt)  # Undoes the internall scailing of the stress noise generation
    covariance_stress = sigma @ (sigma.T / size)

    # Normalization factor
    norm_factor = 2.0 * cfg.kT * (cfg.eta + cfg.zeta_c)    # Largest Sigma scalar entry

    # Testing difference between the covariances
    assert jnp.allclose(covariance_stress, covariance_expectation)
    assert jnp.allclose(covariance_stress/norm_factor, covariance_expectation/norm_factor, atol=1e-3)  # Relative to the largest entry
