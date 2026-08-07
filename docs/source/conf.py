"""Configuration for the openGraphVis documentation build."""

import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

from openGraphVis import __version__  # noqa: E402

project = "openGraphVis"
copyright = "2026, Pavlin Poličar"
author = "Pavlin Poličar"

release = __version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = []

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

autodoc_member_order = "bysource"

# scikit-learn attaches metadata-routing methods to every estimator subclass.
autodoc_default_options = {"exclude-members": "set_fit_request"}

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
