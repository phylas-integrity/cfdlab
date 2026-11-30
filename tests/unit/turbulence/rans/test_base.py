"""Unit tests of cfdlab.turbulence.rans.base (contract docs/design/phase-10.md section 3.1).

Abstract/final rule (KICKOFF Appendix D4) for AbstractRANSClosure, the pointwise interface of the eddy-viscosity
closures of Launder and Spalding 1974 (doi:10.1016/0045-7825(74)90029-2), Menter 1994 (doi:10.2514/3.12149),
Wilcox 2008 (doi:10.2514/1.36541) and Spalart and Allmaras 1994. Decision 1 of section 1: a closure is not a model.
"""

import inspect

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractModel
from cfdlab.turbulence.rans.base import AbstractRANSClosure

pytestmark = pytest.mark.unit

METHODS = frozenset(
    {"default_coefficients", "eddy_viscosity", "sources", "diffusivities", "cross_terms", "homogeneous_rates"}
)


class _Coeffs(eqx.Module):
    c_mu: object


def _members(skip=frozenset()):
    """Return the bodies of a test-local probe closure: nu_t = c_mu k^2 / eps (Launder and Spalding 1974)."""
    body = {
        "default_coefficients": lambda self: _Coeffs(c_mu=jnp.asarray(0.09)),
        "eddy_viscosity": lambda self, q, grad_u_sq, d, nu, c: c.c_mu * q[0] ** 2 / q[1],
        "sources": lambda self, q, grad_u_sq, d, nu, c: jnp.zeros_like(q),
        "diffusivities": lambda self, q, d, nu, c: jnp.broadcast_to(nu, q.shape),
        "cross_terms": lambda self, q, dq, d, nu, c: jnp.zeros_like(q),
        "homogeneous_rates": lambda self, q, c: jnp.stack([-q[1], -(q[1] ** 2) / q[0]]),
    }
    return {k: v for k, v in body.items() if k not in skip}


def _closure_class(skip=frozenset(), names=True):
    ns = dict(_members(skip))
    if names:
        ns["names"] = ("k", "epsilon")
    return type("Probe", (AbstractRANSClosure,), ns)


def test_abstract_not_instantiable():
    """Abstract/final rule: AbstractRANSClosure has abstract members and cannot be instantiated."""
    with pytest.raises(TypeError, match="abstract"):
        AbstractRANSClosure()  # pyright: ignore[reportAbstractUsage]  # why: the test checks the class is abstract


def test_abstract_members():
    """Section 3.1: the declared abstract class variable and the six abstract methods, no concrete method."""
    assert frozenset({"names"}) == AbstractRANSClosure.__abstractclassvars__
    assert frozenset() == AbstractRANSClosure.__abstractvars__
    assert AbstractRANSClosure.__abstractmethods__ == METHODS
    own = [n for n, m in vars(AbstractRANSClosure).items() if inspect.isfunction(m) and not n.startswith("__")]
    assert frozenset(own) == METHODS
    assert all(getattr(vars(AbstractRANSClosure)[n], "__isabstractmethod__", False) for n in own)


def test_not_a_model():
    """Decision 1 (section 1): closures are not models; they are composed into final AbstractModel subclasses."""
    assert issubclass(AbstractRANSClosure, eqx.Module)
    assert not issubclass(AbstractRANSClosure, AbstractModel)


def test_full_implementation_instantiates():
    """A class implementing every member is concrete; hand value nu_t = 0.09 * 2^2 / 0.5 = 0.72 at one point."""
    m = _closure_class()()
    c = m.default_coefficients()
    q = jnp.asarray([[2.0], [0.5]])
    zero = jnp.zeros((1,))
    nu_t = m.eddy_viscosity(q, zero, jnp.ones((1,)), jnp.asarray(1e-3), c)
    assert nu_t.shape == (1,)
    assert np.array_equal(np.asarray(nu_t), np.asarray(jnp.asarray(0.09) * 4.0 / 0.5)[None])
    assert m.names == ("k", "epsilon")
    assert m.homogeneous_rates(q[:, 0], c).shape == (2,)


@pytest.mark.parametrize("missing", sorted(METHODS))
def test_missing_method_stays_abstract(missing):
    """Abstract/final rule: omitting any one of the six methods leaves the closure abstract."""
    cls = _closure_class(frozenset({missing}))
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_missing_names_stays_abstract():
    """Abstract/final rule: a closure without the ClassVar ``names`` stays abstract."""
    cls = _closure_class(names=False)
    with pytest.raises(TypeError, match="abstract"):
        cls()
