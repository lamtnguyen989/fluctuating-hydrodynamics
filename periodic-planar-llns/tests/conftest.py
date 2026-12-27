import os 
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import periodic_planar_llns  # noqa: E402,F401  (enables x64 before any array exists)