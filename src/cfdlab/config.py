"""Process-level configuration helpers.

The only sanctioned places that enable 64-bit JAX are this module and tests/conftest.py.
"""

import jax

__all__ = ["enable_x64"]


def enable_x64(enabled: bool = True) -> None:
    """Enable (or disable) 64-bit floats in JAX for this process.

    Parameters
    ----------
    enabled : bool, optional
        Target state of ``jax_enable_x64``.
    """
    jax.config.update("jax_enable_x64", enabled)
