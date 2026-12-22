"""Sphinx configuration. Build with: pip install '.[docs]' && make -C docs html"""

from emepy import __version__

project = "EMEPy"
copyright = "2020, Ian Hammond"
author = "Ian Hammond"
release = __version__

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["tables.css"]

# The last three pages describe scripts and an API that no longer exist.
exclude_patterns = ["_build", "old_docs", "presentations", "taper.md", "bragg.md", "eigenmodes.md"]

# Optional packages are not needed to read the documentation.
autodoc_mock_imports = ["torch", "sklearn"]
autodoc_member_order = "bysource"
myst_heading_anchors = 3
