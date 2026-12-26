"""Exact answers for small circuits, from Stim's error model alone: nothing of this package is used."""

import numpy as np
import pymatching
import stim


def law(circuit):
    """The probability of every outcome.

    Bit i of its number is detector i; the observables follow the detectors.
    """
    c = circuit if isinstance(circuit, stim.Circuit) else stim.Circuit(circuit)
    probability = np.zeros(1 << (c.num_detectors + c.num_observables))
    probability[0] = 1
    outcomes = np.arange(len(probability))
    for error in c.detector_error_model().flattened():  # Stim's errors are independent
        if error.type == "error":
            flips = 0
            for target in error.targets_copy():
                flips ^= 1 << (target.val + c.num_detectors * target.is_logical_observable_id())
            q = error.args_copy()[0]
            probability = (1 - q) * probability + q * probability[outcomes ^ flips]
    return probability


def exact_ler(circuit, decoder=None):
    """The probability that `decoder` (an object with decode_batch; PyMatching by default) predicts
    any observable wrongly.
    """
    c = circuit if isinstance(circuit, stim.Circuit) else stim.Circuit(circuit)
    if decoder is None:
        decoder = pymatching.Matching.from_detector_error_model(
            c.detector_error_model(decompose_errors=True)
        )
    table = law(c).reshape(1 << c.num_observables, -1)  # [observables, syndrome]
    possible = np.flatnonzero(table.sum(axis=0))
    syndromes = (possible[:, None] >> np.arange(c.num_detectors)) % 2 == 1
    predicted = np.asarray(decoder.decode_batch(syndromes)).astype(int) @ (
        1 << np.arange(c.num_observables)
    )
    return 1 - table[predicted, possible].sum()
