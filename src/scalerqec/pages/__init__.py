"""Results as interactive pages: one HTML file each, which needs nothing from elsewhere and works in
any browser and in notebooks.

`page.html` is the frame, `page.css` and `tools.js` are for all pages, and every kind of result has
a file with its view. A view is a function of the data and of the element that it fills. The data
are what `to_dict` returns, so a page shows nothing that a program or an AI agent cannot read as
well.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, ClassVar

HERE = Path(__file__).parent

__all__ = ["Shown", "page"]


def page(view: str, data: str, title: str, needs: tuple[str, ...] = ()) -> str:
    """The page with this view of the data, which are JSON.

    `needs` names other views that it uses.
    """
    parts = {
        name: (HERE / name).read_text(encoding="utf-8").strip() for name in ("page.css", "tools.js")
    }
    parts["views"] = "\n".join(
        (HERE / f"{name}.js").read_text(encoding="utf-8").strip() for name in (*needs, view)
    )
    parts |= {
        "title": html.escape(title),
        "view": json.dumps(view),
        "data": data.replace("</", "<\\/").replace("<!--", "<\\!--"),
    }
    return re.sub(
        r"\{\{([a-z.]+)\}\}",
        lambda found: parts[found[1]],
        (HERE / "page.html").read_text(encoding="utf-8"),
    )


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

    def save(self, path: str | Path) -> Path:
        """Writes an interactive page (.html), the same as numbers (.json) or the summary (.txt),
        and returns the path.
        """
        path = Path(path)
        text = {".html": self.to_html, ".json": self.to_json, ".txt": lambda: str(self) + "\n"}.get(
            path.suffix.lower()
        )
        if text is None:
            raise ValueError(
                "a result can be saved as .html, .json or .txt, not as "
                f"{path.suffix or path.name!r}"
            )
        path.write_text(text(), encoding="utf-8")
        return path
