import jax

from .config import IsothermalConfig, K_B

jax.config.update("jax_enable_x64", True)

def main() -> None:
    print("Hello from periodic-planar-llns!")
