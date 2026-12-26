"""The noise of a circuit as arrays, as ``qepg.return_samples_nonuniform_to_numpy`` of the older
core needs them.

New programs do not need this: :mod:`scalerqec.sampling` samples every noise model of Stim directly.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .. import qepg
from ..sampling import clifford_circuit


@dataclass
class CorrelatedNoisePair:
    """DEPOLARIZE2(prob) on two fault sites."""

    source_a: int
    source_b: int
    prob: float


@dataclass
class NonuniformNoiseModel:
    """Independent noise at the fault sites of a circuit.

    Attributes:
        noise_probs: Probabilities of the errors X, Y and Z at every site, shape (number of sites,
            3).
        correlated_pairs: The two-qubit channels, which come on top of ``noise_probs``.
    """

    noise_probs: np.ndarray
    correlated_pairs: list[CorrelatedNoisePair] = field(default_factory=list)

    @property
    def num_noise(self) -> int:
        """The number of fault sites."""
        return len(self.noise_probs)


def extract_noise_model(stim_text: str) -> NonuniformNoiseModel:
    """The noise that is written in a circuit. All probabilities are 0 if there is none.

    The fault sites are those of ``qepg.compile_QEPG(stim_text)`` for the *same* text. X_ERROR,
    Y_ERROR, Z_ERROR, DEPOLARIZE1, PAULI_CHANNEL_1, DEPOLARIZE2 and wrong measurement results as in
    M(0.01) can be written as such arrays. All other noise raises NotImplementedError.
    """
    circuit = clifford_circuit(stim_text, "extract_noise_model")
    graph = qepg.compile_QEPG(stim_text)
    model = NonuniformNoiseModel(np.zeros((graph.get_total_noise(), 3)))
    if circuit.without_noise() == circuit:
        return model
    faults = graph.faults()  # one entry per error; at most one error of each channel happens
    ends = np.append(np.unique(faults["channel"], return_index=True)[1], len(faults["channel"]))
    for a, b in itertools.pairwise(ends):
        probability, part = (
            faults["probability"][a:b],
            slice(faults["site_start"][a], faults["site_start"][b]),
        )
        sites = np.unique(faults["sites"][part]).tolist()
        if len(sites) == 1:
            model.noise_probs[sites[0], faults["paulis"][part] - 1] = probability
        elif len(sites) == 2 and len(probability) == 15 and np.ptp(probability) == 0:
            model.correlated_pairs.append(
                CorrelatedNoisePair(sites[0], sites[1], 15 * float(probability[0]))
            )
        else:
            raise NotImplementedError(
                f"line {faults['line'][a]}: this noise is neither independent errors on single "
                "qubits nor DEPOLARIZE2; "
                "use scalerqec.sampling, which knows all noise of Stim"
            )
    return model
