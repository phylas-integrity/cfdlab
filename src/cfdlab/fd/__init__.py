"""Central, compact and upwind finite differences with Fourier symbols (Phase 1).

``Derivative``, ``Stencil`` (cfdlab.fd.derivative) and the symbol functions (cfdlab.fd.symbols) are
not re-exported here: they depend on cfdlab.bc, which itself imports cfdlab.fd.weights, so an eager
import from this package init creates an import cycle (measured at 22465a2; guarded by
tests/unit/test_import_order.py). Import them from their modules.
"""

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.mac import MACLaplacian, mac_curl, mac_curl_potential, mac_divergence, mac_gradient
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.fd.weights import central_weights, fornberg_weights, solve_rational, staggered_weights, upwind_weights

__all__ = [
    "CentralDifference",
    "CompactDifference",
    "MACLaplacian",
    "UpwindDifference",
    "central_weights",
    "fornberg_weights",
    "mac_curl",
    "mac_curl_potential",
    "mac_divergence",
    "mac_gradient",
    "solve_rational",
    "staggered_weights",
    "upwind_weights",
]
