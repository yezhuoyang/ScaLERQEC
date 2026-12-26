# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import pathlib
import re

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "scalerqec"
copyright = "2025-2026, John Ye"
author = "John Ye"
release = re.search(
    r'^version = "(.*)"',
    (pathlib.Path(__file__).parents[2] / "pyproject.toml").read_text(),
    re.MULTILINE,
)[1]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))


extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
autosummary_generate = True
napoleon_use_ivar = True  # else every attribute that is a property is documented twice


autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    # "undoc-members": True,   # enable if you want *everything* listed
}


templates_path = ["_templates"]
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = []
