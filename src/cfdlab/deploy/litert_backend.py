# why: third-party typing gap (tensorflow and ai_edge_litert ship no usable stubs), see docs/decisions/tooling.md
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportAttributeAccessIssue=false, reportMissingImports=false
"""LiteRT fallback path: ``jax2tf`` to a TFLite flatbuffer, run by the LiteRT interpreter (P15-C03).

Discretization: none. ``convert_litert`` wraps the step map with ``jax.experimental.jax2tf.convert``, traces it as a
``tf.function`` with the float32 input signature and converts it with ``tf.lite.TFLiteConverter`` (TensorFlow, used
only to convert); ``run_litert`` executes the flatbuffer with ``ai_edge_litert.interpreter.Interpreter`` (the
``ai-edge-litert`` runtime, no TensorFlow). The ``deploy`` extra of ``pyproject.toml`` supplies both packages; the
imports are local so ``cfdlab.deploy`` imports without them.

AD modes: not applicable. Invariants: same as the IREE path (float32 round-off of the step map against the float64
reference). Limitations: CPU interpreter only; one array per state leaf; shapes are static; a step map whose ops the
TFLite converter cannot lower raises at ``convert_litert``.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["convert_litert", "run_litert"]


def convert_litert(fn: Callable[..., Any], specs: tuple[Any, ...]) -> bytes:
    """Convert a step function to a TFLite flatbuffer through ``jax2tf``.

    Parameters
    ----------
    fn : callable
        Pure JAX function of the flat state leaves (``StepMap.fn``).
    specs : tuple of jax.ShapeDtypeStruct
        Input signature (``StepMap.specs()``).

    Returns
    -------
    bytes
        The TFLite model.
    """
    import tensorflow as tf  # local import: optional ``deploy`` extra
    from jax.experimental import jax2tf

    signature = [tf.TensorSpec(s.shape, tf.as_dtype(s.dtype)) for s in specs]
    tf_fn = tf.function(jax2tf.convert(fn, with_gradient=False), autograph=False, input_signature=signature)
    concrete = tf_fn.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf_fn)
    return bytes(converter.convert())


def run_litert(model: bytes, *args: Any) -> tuple[Any, ...]:
    """Run a TFLite flatbuffer on ``args`` (NumPy arrays) with the LiteRT interpreter.

    Parameters
    ----------
    model : bytes
        Output of ``convert_litert``.
    *args : ndarray
        One array per input leaf, in signature order.

    Returns
    -------
    tuple of ndarray
        One array per output leaf, in output order.
    """
    from ai_edge_litert.interpreter import Interpreter  # local import: optional ``deploy`` extra

    interp = Interpreter(model_content=model)
    interp.allocate_tensors()
    for detail, a in zip(interp.get_input_details(), args, strict=True):
        interp.set_tensor(detail["index"], np.asarray(a))
    interp.invoke()
    return tuple(np.array(interp.get_tensor(d["index"])) for d in interp.get_output_details())
