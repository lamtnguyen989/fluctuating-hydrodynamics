import jax

jax.config.update("jax_enable_x64", True)

from .config import IsothermalConfig, K_B

def main() -> None:
    print("Hello from periodic-planar-llns!")
