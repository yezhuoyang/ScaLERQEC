"""The exact logical error rate of a small circuit, from Stim's error analysis and nothing of this
package.

For the flips x of the outputs and a set s of outputs, the mean of (-1)^(s.x) is a product over the
noise channels. The means for all s give the probability of every x by an inverse Walsh-Hadamard
transform.
"""

from collections import defaultdict

import numpy as np
import pymatching

from ..test_qepg.fault_oracle import single_faults


def channels_of(circuit):
    """[{flipped outputs, as a number: probability}] for every noise channel."""
    channels = defaultdict(lambda: defaultdict(float))
    for fault in single_faults(circuit):
        channels[fault.channel][sum(1 << bit for bit in fault.flips)] += fault.probability
    return list(channels.values())


def distribution(channels, outputs):
    """P(x) for every x < 2^outputs. The rounding error is about 1e-16 for every x."""
    s = np.arange(1 << outputs)
    mean = np.ones(len(s))
    for channel in channels:
        mean *= 1 - sum(2 * p * (np.bitwise_count(s & x) & 1) for x, p in channel.items())
    for i in range(outputs):
        pairs = mean.reshape(-1, 2, 1 << i)
        mean = np.stack([pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]], axis=1) / 2
    return mean.ravel()


def matching(circuit):
    """PyMatching as a function from bool[detectors] to bool[observables]; None if no error explains
    the syndrome.
    """
    model = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    decoder = pymatching.Matching.from_detector_error_model(model)

    def predict(syndrome):
        try:
            return decoder.decode(syndrome)
        except ValueError:
            return None

    return predict


def failing_patterns(circuit, predict):
    """The outputs for which the decoder is wrong, as numbers."""
    detectors, observables = circuit.num_detectors, circuit.num_observables
    failing = np.zeros(1 << detectors + observables, bool)
    for syndrome in range(1 << detectors):
        predicted = predict(np.array([syndrome >> i & 1 for i in range(detectors)], np.uint8))
        if predicted is not None:
            right = sum(int(bit) << i for i, bit in enumerate(np.atleast_1d(predicted)))
            failing[[syndrome | x << detectors for x in range(1 << observables) if x != right]] = (
                True
            )
    return failing


def reference(circuit, predict=None):
    """The logical error rate of a noisy circuit; the decoder is PyMatching for this noise unless
    `predict` is given.
    """
    law = distribution(channels_of(circuit), circuit.num_detectors + circuit.num_observables)
    return float(law[failing_patterns(circuit, predict or matching(circuit))].sum())
