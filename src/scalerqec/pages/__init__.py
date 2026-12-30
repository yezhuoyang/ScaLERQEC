"""Results as interactive pages: one HTML file each, which needs nothing from elsewhere and works in
any browser and in notebooks.

`page.html` is the frame, `page.css` and `tools.js` are for all pages, and every kind of result has
a file with its view. A view is a function of the data and of the element that it fills. The data
are what `to_dict` returns, so a page shows nothing that a program or an AI agent cannot read as
well.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

HERE = Path(__file__).parent
LARGE = 300_000  # characters of data that a page carries as they are

__all__ = ["Shown", "opened", "page", "version", "written"]


def page(view: str, data: str, title: str, needs: tuple[str, ...] = ()) -> str:
    """The page with this view of the data, which are JSON.

    A view is a file of this folder, or the path of another one, both without ``.js``. `needs` names other views that it
    uses. Large data are compressed, so that notebooks and sites stay small.
    """
    if len(data) > LARGE:
        packed = base64.b64encode(zlib.compress(data.encode("utf-8"), 9)).decode("ascii")
        data = json.dumps(packed)
    parts = {
        name: (HERE / name).read_text(encoding="utf-8").strip() for name in ("page.css", "tools.js")
    }
    parts["views"] = "\n".join(
        (HERE / f"{name}.js").read_text(encoding="utf-8").strip() for name in (*needs, view)
    )
    parts |= {
        "title": html.escape(title),
        "view": json.dumps(Path(view).name),
        "data": data.replace("</", "<\\/").replace("<!--", "<\\!--"),
    }
    return re.sub(
        r"\{\{([a-z.]+)\}\}",
        lambda found: parts[found[1]],
        (HERE / "page.html").read_text(encoding="utf-8"),
    )


def version() -> str:
    """The version of ScaLERQEC, which every saved file names."""
    import scalerqec

    return scalerqec.__version__


def opened(path: str | os.PathLike[str], what: str, *formats: str | None) -> dict[str, Any]:
    """The data of a result that was saved as .json.

    Args:
        path: The file.
        what: The kind of file, for the error.
        formats: The formats that can be read. None: also a file that does not name its format.

    Raises:
        ValueError: If the file is something else.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:  # no text, or no JSON
        data = None
    found = data.get("format") if isinstance(data, dict) else ""
    if found in formats:
        return data
    raise ValueError(
        f"{os.fspath(path)} is no {what}"
        + (
            f": its format is {found!r}, and this version of ScaLERQEC reads "
            f"{' and '.join(repr(x) for x in formats if x)}"
            if found
            else ""
        )
    )


def written(path: str | os.PathLike[str], kinds: Mapping[str, Callable[[], str]]) -> Path:
    """Writes the text that belongs to the ending of the name, and returns the path.

    Raises:
        ValueError: If `kinds` has no such ending.
    """
    path = Path(path)
    if path.suffix.lower() not in kinds:
        *some, last = kinds
        raise ValueError(
            f"a result can be saved as {', '.join(some)} or {last}, not as "
            f"{path.suffix or path.name!r}"
        )
    path.write_text(kinds[path.suffix.lower()](), encoding="utf-8")
    return path


class Shown:
    """A result that is numbers for programs, text for people, and a page for everybody.

    In a notebook the page shows itself.
    """

    _view: ClassVar[str]
    _title: ClassVar[str]
    _needs: ClassVar[tuple[str, ...]] = ()

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers, text, lists and dictionaries, ready for `json.dumps`."""
        raise NotImplementedError

    def to_json(self) -> str:
        """The same as JSON."""
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)

    def to_html(self) -> str:
        """The page, complete in itself."""
        return page(self._view, self.to_json(), self._title, self._needs)

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{html.escape(self.to_html())}" '
            f'style="width:100%;height:900px;border:0" title="{html.escape(self._title)}"></iframe>'
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Writes an interactive page (.html), the same as numbers (.json) or the summary (.txt),
        and returns the path. `load` reads the .json file.

        Raises:
            ValueError: If the name of the file has another ending.
        """
        return written(
            path,
            {".html": self.to_html, ".json": self.to_json, ".txt": lambda: str(self) + "\n"},
        )
