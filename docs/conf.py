import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

from sctruechat import __version__

project = "scTrueChat"
author = "Zhao Li (李钊)"
copyright = "2026, Zhao Li"
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
nb_execution_mode = "off"
autosummary_generate = True
add_module_names = False

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_book_theme"
html_title = "scTrueChat"
html_theme_options = {
    "repository_url": "https://github.com/leelieber2025/scTrueChat",
    "use_repository_button": True,
    "use_issues_button": True,
}
