"""cfdlab: differentiable CFD reference implementations (JAX, Equinox, Lineax, Optimistix)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cfdlab")
except PackageNotFoundError:  # pragma: no cover  # why: only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
