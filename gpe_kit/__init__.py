# gpe_kit/__init__.py
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
DTYPE_REAL = jnp.float64
DTYPE_COMPLEX = jnp.complex128
