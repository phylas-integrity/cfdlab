"""Sphinx configuration for cfdlab (MyST-NB, sphinx-book-theme). Built with -W in CI.

The site is laid out as a book in the style of Jupyter Book: numbered parts under docs/book/<part>/,
each a toctree of executed notebooks, followed by the reference pages.
"""

import importlib.metadata

from docutils.nodes import Element

project = "cfdlab"
author = "cfdlab contributors"
copyright = "2026, cfdlab contributors"
release = importlib.metadata.version("cfdlab")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
]
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "dev/PROGRESS_TEMPLATE.md", "**/.ipynb_checkpoints"]
# Napoleon turns the words of "Array of shape (...)" return types into Python cross-references, and
# every grid defines a `shape` attribute, so "shape" is ambiguous. Only that ambiguity category is
# suppressed (docs/decisions/tooling.md); all other warnings stay errors under -W.
suppress_warnings = ["ref.python"]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "substitution"]
myst_heading_anchors = 3
# Book chapters are notebooks executed in place with saved outputs; the site never executes them.
nb_execution_mode = "off"
nb_execution_raise_on_error = True
nb_merge_streams = True

# MathJax 3, pinned to an exact release so the book renders the same everywhere. Equation numbers come from
# Sphinx/MyST labels, not MathJax tags, so no MathJax numbering is configured.
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "undoc-members": False}

# Copy-button: strip prompts so copied cells run as-is.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

html_theme = "sphinx_book_theme"
html_title = "cfdlab: differentiable CFD"
html_static_path = ["_static"]
html_theme_options = {
    "repository_url": "https://github.com/phylas-integrity/cfdlab",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "use_source_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "launch_buttons": {
        "binderhub_url": "https://mybinder.org",
        "colab_url": "https://colab.research.google.com",
        "notebook_interface": "jupyterlab",
    },
    "home_page_in_toc": True,
    "show_navbar_depth": 1,
    "show_toc_level": 2,
    "toc_title": "Contents",
}

# Book parts in reading order. Each part index (docs/book/<part>/index.md) holds a `:numbered:` toctree of its
# chapters, which Sphinx numbers from 1 within the part; the hook below prefixes the part number so chapter 2 of
# part 3 reads "3.2" in the sidebar, the page heading and the prev/next links, as in a printed book.
BOOK_PARTS = (
    "getting_started",
    "verification",
    "finite_volume",
    "incompressible",
    "spectral_fem_dg",
    "lattice_boltzmann",
    "particles",
    "fsi",
    "turbulence",
    "adjoint_uq",
    "rom_ml",
)


def _book_part_number(docname: str) -> int | None:
    bits = docname.split("/")
    if len(bits) >= 3 and bits[0] == "book" and bits[1] in BOOK_PARTS and bits[-1] != "index":
        return BOOK_PARTS.index(bits[1]) + 1
    return None


def _prefix_part_numbers(app, env):
    """Prefix chapter section numbers with their part number (runs after Sphinx assigns them each build)."""
    for docname, secnums in env.toc_secnumbers.items():
        part = _book_part_number(docname)
        if part is None:
            continue
        for anchor, num in list(secnums.items()):
            if num:
                secnums[anchor] = (part, *num)
        toc = env.tocs.get(docname)
        if toc is not None:
            for ref in toc.findall(lambda n: isinstance(n, Element) and n.get("secnumber") is not None):
                ref["secnumber"] = [part, *ref["secnumber"]]
        title = env.titles.get(docname)
        if title is not None and title.get("secnumber"):
            title["secnumber"] = [part, *title["secnumber"]]
    return []


def setup(app):
    """Register the hook that prefixes chapter numbers with the part number."""
    # Priority 900 runs after the built-in TocTreeCollector (priority 500) has assigned the numbers.
    app.connect("env-get-updated", _prefix_part_numbers, priority=900)
