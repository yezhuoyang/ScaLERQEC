"""What has a diagram has a method for it, and in a notebook it shows its diagram."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .diagrams import Diagram


class Drawn:
    """Something with a diagram."""

    __slots__ = ()

    def diagram(self) -> Diagram:
        """The pictures of this, see `scalerqec.diagram`.

        In a notebook the mouse on a part shows what belongs to it, and a click on a qubit or on a star makes an error.
        """
        from .diagrams import diagram

        return diagram(self)

    def _repr_html_(self) -> str | None:
        """What a notebook shows. None if there is no diagram, or a very large one: then it shows the text."""
        from .diagrams import shown

        try:
            return shown(self) or None
        except Exception:  # something unfinished, for example
            return None


class DrawnText(Drawn):
    """Something with a diagram and a text. A notebook shows the diagram, and the text below."""

    __slots__ = ()

    def _repr_html_(self) -> str:
        from .diagrams import shown

        text: str = super(Drawn, self)._repr_html_()  # type: ignore[misc]
        try:
            made = shown(self)
        except (
            Exception
        ) as error:  # an unfinished program, for example: its text says what is missing
            return f"{text}<!-- no diagram: {html.escape(str(error))} -->"
        if not made:
            return text
        return f"{made}<details><summary>As a text</summary>{text}</details>"


__all__ = ["Drawn", "DrawnText"]
