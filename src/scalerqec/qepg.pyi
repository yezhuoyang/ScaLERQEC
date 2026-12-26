"""Fault propagation in stabilizer circuits: a second, independent implementation.

scalerqec.sampling and scalerqec.rare use a newer and faster engine. This module shares no code with it, and the tests
compare the two. Both read all Clifford gates, measurements, resets and Pauli noise channels of Stim 1.15, REPEAT blocks
and Paulis that are controlled by measurement results. Anything else raises ValueError with the line number.

Fault sites. If the text has noise, its fault sites are the targets of the noise instructions, in their order (a target
of M(p) is a site too: the flip of its result). If it has no noise, there is one site before every qubit of every gate
and of every measurement; resets have none. Errors at a site are 1 = X, 2 = Y, 3 = Z.

Outputs. Detector i is output i and observable j is output (number of detectors) + j. The functions that sample have one
column for the observable and raise ValueError if the circuit declares several. "Flipped" means different from the
circuit without noise, so a detector or observable that is random even without noise raises ValueError.

Random numbers. The same `seed` gives the same samples. Without it, every call is different.
"""

from collections.abc import Sequence
from typing import Any, ClassVar, SupportsFloat, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike, NDArray

class CliffordCircuit:
    """A circuit that was read from text."""

    def __init__(self) -> None: ...
    def compile_from_rewrited_stim_string(self, prog_str: str) -> None:
        """Read a circuit in Stim's language."""
    def get_num_detector(self) -> int:
        """The number of detectors."""
    def get_num_noise(self) -> int:
        """The number of fault sites."""
    def get_num_qubit(self) -> int:
        """The largest qubit number plus one."""

class QEPGGraph:
    """Which detectors and observables every single fault flips. compile_QEPG() makes one from text."""

    def __init__(
        self, circuit: CliffordCircuit, num_detector: SupportsIndex, num_noise: SupportsIndex
    ) -> None:
        """The two numbers must be those of the circuit."""
    def backward_graph_construction(self) -> None:
        """Does nothing: the constructor has done the work. Kept for old programs."""
    def get_total_noise(self) -> int:
        """The number of fault sites."""
    def get_total_detector(self) -> int:
        """The number of detectors."""
    def get_total_observable(self) -> int:
        """The largest observable index plus one."""
    def sites(self) -> dict[str, NDArray[Any]]:
        """Where the fault sites are: a dict of the arrays `line`, in the text, and `qubit`, -1 for a result of MPAD."""
    def faults(
        self,
        *,
        error_rate: SupportsFloat | None = None,
        noise_probs: ArrayLike | None = None,
        corr_sources_a: NDArray[np.integer[Any]] | None = None,
        corr_sources_b: NDArray[np.integer[Any]] | None = None,
        corr_probs: ArrayLike | None = None,
    ) -> dict[str, NDArray[Any]]:
        """Every single fault that the noise allows, and what it flips.

        The noise is that of the text; or DEPOLARIZE1(error_rate) at every site; or the arrays described at
        return_samples_nonuniform_to_numpy. Works with any number of observables.

        Returns a dict of arrays with one entry per fault:
            channel      number of the noise channel. The channels are independent, and at most one fault of each happens.
            line         line of the noise in the text (or of the gate or measurement, if the text has no noise)
            probability
            start, bits  fault k flips the outputs bits[start[k]:start[k + 1]]
            site_start, sites, paulis   fault k has the errors paulis[i] at sites[i], for i in range(site_start[k], site_start[k + 1])
        """

class NoiseType:
    """Which part of syndrome extraction a fault belongs to.

    Members:

      DATA_QUBIT_ERROR : Type 0: on a data qubit with no syndrome gate ahead, or before the first one of the circuit

      GHOST_ERROR : Type I: on a data qubit in between; the checks that are ahead, in this round or a later one, see it

      HOOK_ERROR : Type II: on an ancilla that has a syndrome gate ahead before it is measured or reset

      MEASUREMENT_ERROR : Type III: on an ancilla that has none ahead, or a flip of its result
    """

    DATA_QUBIT_ERROR: ClassVar[NoiseType]
    GHOST_ERROR: ClassVar[NoiseType]
    HOOK_ERROR: ClassVar[NoiseType]
    MEASUREMENT_ERROR: ClassVar[NoiseType]
    __members__: ClassVar[dict[str, NoiseType]]
    def __init__(self, value: SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class NoiseLabel:
    """The label of one fault site."""

    @property
    def noise_index(self) -> int: ...
    @property
    def qubit(self) -> int: ...
    @property
    def type(self) -> NoiseType: ...
    @property
    def is_data(self) -> bool: ...

class NoiseLabelMap:
    """The labels of all fault sites of a circuit, made by auto_label()."""

    def get(self, noise_index: SupportsIndex) -> NoiseLabel:
        """The NoiseLabel of a site."""
    def get_type(self, noise_index: SupportsIndex) -> NoiseType:
        """The NoiseType of a site."""
    def get_indices(self, type: NoiseType) -> list[int]:
        """The sites with this type."""
    def category_counts(self) -> list[int]:
        """The number of sites of type 0, I, II and III."""
    def size(self) -> int:
        """The number of fault sites."""
    def __len__(self) -> int: ...

def compile_QEPG(prog_str: str) -> QEPGGraph:
    """Read a circuit in Stim's language and find what every single fault flips."""

def auto_label(circuit: CliffordCircuit, num_data_qubits: SupportsIndex) -> NoiseLabelMap:
    """Label every fault site of a circuit; qubits 0 .. num_data_qubits - 1 are the data qubits, the others are ancillas.

    A syndrome gate is a gate between a data qubit and an ancilla.
        Ancilla: hook error if the ancilla has a syndrome gate ahead before its next measurement or reset, else measurement error.
        Data qubit: ghost error if it has a syndrome gate ahead, unless the site lies before the first syndrome gate or after the
        last ancilla measurement of the circuit; else data qubit error.
    """

def return_detector_matrix(prog_str: str) -> list[list[bool]]:
    """What every error flips, as a list of 3 N rows for N fault sites: X errors at all sites, then Y, then Z.
    The columns are the detectors and, last, the observable.
    """

def return_samples(
    prog_str: str, weight: SupportsIndex, shots: SupportsIndex, seed: SupportsIndex | None = None
) -> list[list[bool]]:
    """Samples with errors at exactly `weight` sites; all sets of sites and all errors X, Y, Z are equally likely.
    Returns a list of `shots` lists of bool: the detectors and, last, the observable.
    """

def return_samples_Monte_separate_obs_with_QEPG(
    graph: QEPGGraph,
    error_rate: SupportsFloat,
    shot: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Samples with DEPOLARIZE1(error_rate) at every fault site. If the text has DEPOLARIZE1 noise with one rate everywhere,
    error_rate takes the place of that rate; other noise in the text raises ValueError.
    Returns uint8 arrays: detectors (shot, detectors) and observable (shot,).
    """

def return_samples_many_weights(
    prog_str: str,
    weight: Sequence[SupportsIndex],
    shots: Sequence[SupportsIndex],
    seed: SupportsIndex | None = None,
) -> list[list[list[bool]]]:
    """return_samples for several weights: a list with one entry for each weight[i], with shots[i] samples."""

def return_samples_many_weights_numpy(
    prog_str: str,
    weight: Sequence[SupportsIndex],
    shots: Sequence[SupportsIndex],
    seed: SupportsIndex | None = None,
) -> list[NDArray[np.bool_]]:
    """return_samples_numpy for several weights: a list with one array for each weight[i], with shots[i] samples."""

def return_samples_many_weights_separate_obs(
    prog_str: str,
    weight: Sequence[SupportsIndex],
    shots: Sequence[SupportsIndex],
    seed: SupportsIndex | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Samples for several weights, one weight after the other: the first shots[0] rows have weight[0], and so on.
    Returns bool arrays: detectors (sum of shots, detectors) and observable (sum of shots,).
    """

def return_samples_many_weights_separate_obs_with_QEPG(
    graph: QEPGGraph,
    weight: Sequence[SupportsIndex],
    shots: Sequence[SupportsIndex],
    seed: SupportsIndex | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """return_samples_many_weights_separate_obs for a compiled circuit."""

def return_samples_nonuniform_to_numpy(
    graph: QEPGGraph,
    noise_probs: ArrayLike,
    corr_sources_a: NDArray[np.integer[Any]],
    corr_sources_b: NDArray[np.integer[Any]],
    corr_probs: ArrayLike,
    shot: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Samples with noise that the caller describes; noise in the text only says where the fault sites are.
    At site s one of the errors X, Y, Z happens with the probabilities noise_probs[s]. In addition DEPOLARIZE2(corr_probs[i])
    acts on the sites corr_sources_a[i] and corr_sources_b[i]. All of these are independent.
    Returns uint8 arrays: detectors (shot, detectors) and observable (shot,).
    """

def return_samples_numpy(
    prog_str: str,
    weight: SupportsIndex,
    shots: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> NDArray[np.bool_]:
    """return_samples with a bool array of shape (shots, detectors + 1) as its result."""

def return_samples_with_fixed_QEPG(
    graph: QEPGGraph,
    weight: SupportsIndex,
    shots: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> list[list[bool]]:
    """return_samples for a compiled circuit."""

def return_samples_with_fixed_QEPG_numpy(
    graph: QEPGGraph,
    weight: SupportsIndex,
    shots: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """return_samples for a compiled circuit. Returns uint8 arrays: detectors (shots, detectors) and observable (shots,)."""

def return_samples_with_noise_vector(
    prog_str: str,
    weight: SupportsIndex,
    shots: SupportsIndex,
    seed: SupportsIndex | None = None,
) -> tuple[list[list[tuple[int, int]]], list[list[bool]]]:
    """return_samples together with the errors: (errors, samples), where errors[s] is a list of (site, 1 for X, 2 for Y, 3 for Z)."""
