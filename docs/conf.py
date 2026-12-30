"""The settings of the documentation site.

`pip install ".[docs]"` and `python -m sphinx -b html docs site` build it from the pages in this
folder, the notebooks in tutorials/ and the docstrings.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).parent
ROOT = HERE.parent
# without a compiled engine in the source folder, the installed package is documented
if list((ROOT / "src/scalerqec").glob("_engine.*")):
    sys.path.insert(0, str(ROOT / "src"))

project = "ScaLERQEC"
author = "John Zhuoyang Ye and the ScaLERQEC contributors"
copyright = "2025-2026, " + author
release = re.search(
    r'^version = "(.*)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE
)[1]

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]
toc_object_entries = False
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints_format = "short"
napoleon_use_ivar = True  # else every attribute that is a property is documented twice
myst_enable_extensions = ["dollarmath", "attrs_inline", "colon_fence"]
myst_fence_as_directive = ["math"]
myst_heading_anchors = 4
nb_execution_mode = "off"  # the notebooks are stored with their results
nb_merge_streams = True
suppress_warnings = ["ref.python"]  # short names in docstrings that two modules have
autodoc_mock_imports = ["numba"]  # an extra, which the site does not need

html_theme = "furo"
html_title = f"ScaLERQEC {release}"
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_extra_path = ["_extra"]
html_favicon = "_static/favicon.svg"
html_logo = "../Figures/logo.svg"
html_theme_options = {
    "sidebar_hide_name": True,  # the logo has it
    "source_repository": "https://github.com/yezhuoyang/ScaLERQEC/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#1a5fb0", "color-brand-content": "#1a5fb0"},
    "dark_css_variables": {"color-brand-primary": "#6fb1f7", "color-brand-content": "#6fb1f7"},
}

# ---- Pages from outside this folder, and links that work both here and on GitHub ----

GITHUB = "https://github.com/yezhuoyang/ScaLERQEC"
PAGES = {
    "CHANGELOG.md": "project/changelog.md",
    "CONTRIBUTING.md": "project/contributing.md",
    "CODE_OF_CONDUCT.md": "project/code_of_conduct.md",
    "QEPG/engine/README.md": "project/engine.md",
    "verified/README.md": "project/proofs.md",
    "tutorials/README.md": "tutorials/index.md",
}
PAGES |= {
    path.relative_to(ROOT).as_posix(): path.relative_to(ROOT).as_posix()
    for path in (ROOT / "tutorials").glob("*/*.ipynb")
}
IMAGES = {".gif", ".png", ".svg"}
LINK = re.compile(r'(\]\(|(?:src|href|srcset)=\\?")([^)"\\\s#]+)')


def there(path: Path) -> str | None:
    """Where the site has this file of the repository: a page or an image."""
    name = path.relative_to(ROOT).as_posix()
    if path.is_relative_to(HERE) and path.suffix in {".md", ".rst"}:
        return path.relative_to(HERE).as_posix()
    if path.suffix in IMAGES:
        return path.relative_to(HERE).as_posix() if path.is_relative_to(HERE) else name
    return PAGES.get(name)


def relink(text: str, source: Path, page: str) -> str:
    """The text of `source` with the links that its copy on the site at `page` needs."""

    def new(match: re.Match) -> str:
        target = match[2]
        path = (source.parent / target).resolve()
        if ":" in target or not path.is_relative_to(ROOT) or not path.exists() or path == ROOT:
            return match[0]
        goal = there(path)
        if goal is None:
            kind = "tree" if path.is_dir() else "blob"
            return f"{match[1]}{GITHUB}/{kind}/main/{path.relative_to(ROOT).as_posix()}"
        up = len(PurePosixPath(page).parts) - 1
        return match[1] + "../" * up + goal

    return LINK.sub(new, text)


def contents(part: str) -> str:
    """The notebooks of a part of the course, for the menu."""
    names = sorted(path.stem for path in (ROOT / "tutorials" / part).glob("*.ipynb"))
    lines = [":hidden:", f":caption: {part.capitalize()}", "", *(f"{part}/{n}" for n in names)]
    return "\n".join(["", "```{toctree}", *lines, "```", ""])


def extra() -> None:
    """Build the pages that are not Sphinx's: papers/ for the papers that are measured again, and diagrams/ for the gallery."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    for command in (
        [str(ROOT / "reproductions/papers.py"), "--save", str(HERE / "_extra/papers")],
        [str(HERE / "gallery.py"), str(HERE / "_extra/diagrams")],
    ):
        subprocess.run([sys.executable, *command], check=True, env=env)


def prepare() -> None:
    """Copy the pages and images from outside this folder."""
    for name in ("project", "tutorials", "_extra"):
        shutil.rmtree(HERE / name, ignore_errors=True)
    for name, page in PAGES.items():
        (HERE / page).parent.mkdir(parents=True, exist_ok=True)
        text = relink((ROOT / name).read_text(encoding="utf-8"), ROOT / name, page)
        if page == "tutorials/index.md":
            text += "".join(contents(part) for part in ("basics", "papers"))
        (HERE / page).write_text(text, encoding="utf-8", newline="\n")
    for folder in ("Figures", "tutorials/figures", "docs/images"):
        for path in (ROOT / folder).iterdir():
            if path.suffix in IMAGES:
                # Images in Markdown are taken from here, those in HTML from `_extra`.
                for start in (HERE, HERE / "_extra"):
                    copy = start / there(path)
                    if copy != path:
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, copy)


def on_read(app, docname: str, content: list[str]) -> None:
    """Give the links in the pages of this folder their form on the site."""
    source = HERE / f"{docname}.md"
    if source.exists() and f"{docname}.md" not in PAGES.values():
        content[0] = relink(content[0], source, f"{docname}.md")


def setup(app) -> None:
    prepare()
    extra()
    app.connect("source-read", on_read)
