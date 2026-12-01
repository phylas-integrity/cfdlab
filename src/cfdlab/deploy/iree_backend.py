# why: third-party typing gap (iree ships no type stubs), see docs/decisions/tooling.md
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportAttributeAccessIssue=false
"""IREE compile and run of an exported step map (P15-C02).

Discretization: none. ``compile_iree`` lowers the StableHLO text of a ``jax.export.Exported`` to an IREE VM
flatbuffer for the ``llvm-cpu`` target (``iree-base-compiler``); ``run_iree`` loads the flatbuffer in the IREE
runtime (``iree-base-runtime``, ``local-task`` CPU driver) and calls its entry point on NumPy arrays. The ``deploy``
extra of ``pyproject.toml`` supplies both packages; the imports are local so ``cfdlab.deploy`` imports without them.

AD modes: not applicable. Invariants: the artifact computes the step map in the policy dtype, so its error against
the float64 step map is the float32 round-off of the step map (``roundoff_atol`` with ``dtype=float32``), checked by
tests/validation/deploy/test_iree_physics.py. Limitations: CPU target only; the entry point is the exported
function (``main``), with one array argument per state leaf; float64 artifacts are not a deployment target.
"""

from typing import Any

import numpy as np

__all__ = ["compile_iree", "run_iree"]


def compile_iree(exported: Any, *, target_cpu: str = "generic") -> bytes:
    """Compile an exported step map to an IREE ``llvm-cpu`` VM flatbuffer.

    Parameters
    ----------
    exported : jax.export.Exported
        Artifact from ``cfdlab.deploy.export.export_step_map`` or ``deserialize``.
    target_cpu : str, optional
        ``--iree-llvmcpu-target-cpu`` value; ``"generic"`` (default) runs on any CPU of the architecture, ``"host"``
        targets the build machine.

    Returns
    -------
    bytes
        The compiled module (``.vmfb`` contents).
    """
    import iree.compiler as ic  # local import: optional ``deploy`` extra

    vmfb = ic.compile_str(
        exported.mlir_module(),
        input_type="stablehlo",
        target_backends=["llvm-cpu"],
        extra_args=[f"--iree-llvmcpu-target-cpu={target_cpu}"],
    )
    if vmfb is None:
        raise RuntimeError("iree.compiler.compile_str returned no module (output_file given?)")
    return bytes(vmfb)


def run_iree(vmfb: bytes, *args: Any) -> tuple[Any, ...]:
    """Run the entry point of a compiled module on ``args`` (NumPy arrays) and return the outputs as NumPy arrays.

    Parameters
    ----------
    vmfb : bytes
        Output of ``compile_iree``.
    *args : ndarray
        One array per state leaf, in the order of the exported signature.

    Returns
    -------
    tuple of ndarray
        One array per output leaf.
    """
    import iree.runtime as ir  # local import: optional ``deploy`` extra

    ctx = ir.SystemContext(config=ir.Config("local-task"))
    module = ir.VmModule.copy_buffer(ctx.instance, vmfb)
    ctx.add_vm_module(module)
    entry = ctx.modules[module.name]["main"]
    out = entry(*[np.asarray(a) for a in args])
    outs = out if isinstance(out, (tuple, list)) else (out,)
    return tuple(np.asarray(o) for o in outs)
