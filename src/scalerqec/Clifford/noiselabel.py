"""Noise labeling system for circuit noise source categorization.

Each noise source (single-qubit Pauli channel) receives:

1. A **primary label** — exactly one of the four QStab IR error types:

   - ``data_qubit_error``  (Type 0, :math:`\\lambda_0`)
   - ``ghost_error``       (Type I, :math:`\\lambda_1`)
   - ``hook_error``        (Type II, :math:`\\lambda_2`)
   - ``measurement_error`` (Type III, :math:`\\lambda_3`)

2. **Tags** — additional descriptive labels such as ``"ancilla_qubit"``
   or ``"data_qubit"`` that are orthogonal to the primary type.  A noise
   source can have zero or more tags.

3. **Context** — metadata dict with keys like ``round``,
   ``stabilizer_index``, ``gate``, etc.

For DEPOLARIZE2 noise, each qubit gets its own noise index and is
classified independently (two noise indices per two-qubit noise event).

Typical usage::

    from scalerqec.Clifford.noiselabel import NoiseLabelMap

    label_map = NoiseLabelMap()
    label_map.add(0, "hook_error", qubit=3, tags={"ancilla_qubit"})
    label_map.add(1, "ghost_error", qubit=0, tags={"data_qubit"})
    label_map.add(2, "measurement_error", qubit=3, tags={"ancilla_qubit"})

    # Query by primary label
    hook_indices = label_map.get_indices("hook_error")

    # Query by tag
    ancilla_indices = label_map.get_indices_by_tag("ancilla_qubit")
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NoiseLabel:
    """A single labeled noise source.

    Attributes:
        noise_index: Index into the circuit's noise source list
            (``CliffordCircuit._index_to_noise``).  For DEPOLARIZE2,
            each qubit gets a separate index.
        label: Primary QStab IR error type (exactly one of
            ``data_qubit_error``, ``ghost_error``, ``hook_error``,
            ``measurement_error``).
        qubit: The qubit this noise source acts on.
        tags: Additional descriptive tags (e.g. ``"ancilla_qubit"``,
            ``"data_qubit"``).  Orthogonal to the primary label.
        context: Optional metadata such as round number, stabilizer
            index, or gate type.
    """

    noise_index: int
    label: str
    qubit: int = -1
    tags: set[str] = field(default_factory=set)
    context: dict[str, Any] = field(default_factory=dict)


class NoiseLabelMap:
    """The labels of the noise sources of a circuit: a :class:`NoiseLabel` for every index.

    It is made after the circuit and refers to the noise sources by their number. Lists of
    labels, tags and indices are in the order in which the sources were added.
    """

    def __init__(self) -> None:
        self._entries: dict[int, NoiseLabel] = {}

    def add(
        self,
        noise_index: int,
        label: str,
        qubit: int = -1,
        tags: Iterable[str] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Add a label for a noise source. If it already has one, that is replaced.

        Args:
            noise_index: Index of the noise source in the circuit.
            label: Primary QStab IR error type.
            qubit: Qubit this noise source acts on.
            tags: Additional descriptive tags.
            context: Optional metadata dict.
        """
        # Copies: the caller may use the same set for many sources.
        self._entries[noise_index] = NoiseLabel(
            noise_index, label, qubit, set(tags or ()), dict(context or {})
        )

    def add_tag(self, noise_index: int, tag: str) -> None:
        """Add an additional tag to an existing noise source.

        Raises:
            KeyError: If *noise_index* is not in the map.
        """
        self._entries[noise_index].tags.add(tag)

    def get_label(self, noise_index: int) -> str | None:
        """Return the primary label for a noise source, or ``None``."""
        entry = self._entries.get(noise_index)
        return entry.label if entry else None

    def get_tags(self, noise_index: int) -> set[str]:
        """Return the tags for a noise source (empty set if not found)."""
        entry = self._entries.get(noise_index)
        return entry.tags if entry else set()

    def get_entry(self, noise_index: int) -> NoiseLabel | None:
        """Return the full :class:`NoiseLabel` for a noise source."""
        return self._entries.get(noise_index)

    def get_indices(self, label: str) -> list[int]:
        """Return all noise indices with the given primary label."""
        return [entry.noise_index for entry in self if entry.label == label]

    def get_indices_by_tag(self, tag: str) -> list[int]:
        """Return all noise indices that have the given tag."""
        return [entry.noise_index for entry in self if tag in entry.tags]

    @property
    def categories(self) -> list[str]:
        """All distinct primary labels."""
        return list(self.category_counts())

    @property
    def all_tags(self) -> list[str]:
        """All distinct tags."""
        return list(self.tag_counts())

    @property
    def total(self) -> int:
        """Number of labeled noise sources."""
        return len(self._entries)

    def category_counts(self) -> dict[str, int]:
        """Return ``{label: count}`` for all primary labels."""
        return dict(Counter(entry.label for entry in self))

    def tag_counts(self) -> dict[str, int]:
        """Return ``{tag: count}`` for all tags."""
        return dict(Counter(tag for entry in self for tag in sorted(entry.tags)))

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[NoiseLabel]:
        return iter(self._entries.values())

    def __contains__(self, noise_index: int) -> bool:
        return noise_index in self._entries

    def to_dict(self) -> list[dict[str, Any]]:
        """Serialize to a list of dicts."""
        return [{**asdict(entry), "tags": sorted(entry.tags)} for entry in self]

    @classmethod
    def from_dict(cls, data: list[dict[str, Any]]) -> NoiseLabelMap:
        """Deserialize from a list of dicts."""
        label_map = cls()
        for entry in data:
            label_map.add(**entry)
        return label_map

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> NoiseLabelMap:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))

    def __repr__(self) -> str:
        counts = ", ".join(f"{label}={n}" for label, n in self.category_counts().items())
        return f"NoiseLabelMap({counts})"
