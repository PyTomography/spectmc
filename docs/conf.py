"""spectmc's documentation: a few pages and the tutorials, built with Sphinx.

    python docs/run_tutorials.py          # runs docs/tutorials/src/*.py on the GPU and writes the notebooks
    python -m sphinx -b html docs docs/_build/html
"""
import spectmc

project = "spectmc"
author = "Luke Polson"
copyright = "2026, Luke Polson"
release = version = spectmc.__version__

extensions = ["myst_nb", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx_copybutton", "sphinx_design"]
myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
nb_execution_mode = "off"            # the notebooks are run by run_tutorials.py and kept with their outputs
nb_merge_streams = True
exclude_patterns = ["_build", "tutorials/src", "**/.ipynb_checkpoints"]
autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_google_docstring = True

html_theme = "furo"
html_title = f"spectmc {release}"
html_static_path = ["_static"]
html_css_files = ["spectmc.css"]
html_theme_options = {
    "sidebar_hide_name": False,
    "light_css_variables": {"color-brand-primary": "#1f5fbf", "color-brand-content": "#1f5fbf"},
    "dark_css_variables": {"color-brand-primary": "#7fb0ff", "color-brand-content": "#7fb0ff"},
}
