"""Sphinx configuration for cfdlab (MyST-NB, pydata-sphinx-theme). Built with -W in CI."""

import importlib.metadata

project = "cfdlab"
author = "cfdlab contributors"
copyright = "2026, cfdlab contributors"
release = importlib.metadata.version("cfdlab")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "dev/PROGRESS_TEMPLATE.md"]
# Napoleon turns the words of "Array of shape (...)" return types into Python cross-references, and
# every grid defines a `shape` attribute, so "shape" is ambiguous. Only that ambiguity category is
# suppressed (docs/decisions/tooling.md); all other warnings stay errors under -W.
suppress_warnings = ["ref.python"]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
# Phase 0 has no tutorials; Phase 13 switches to "cache" with executed jupytext tutorials.
nb_execution_mode = "off"
nb_execution_raise_on_error = True

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "undoc-members": False}

html_theme = "pydata_sphinx_theme"
html_title = "cfdlab"
