# How ScaLER works inside

The [main README](../README.md) shows the usual way to a logical error rate (LER). This page shows the pieces, on a circuit
that is small enough to check the result: a circuit built gate by gate, shots with a fixed number of faults, and the sum that turns
them into the LER.

`CliffordCircuit` takes one gate after the other. Three qubits hold one bit, and two ancillas compare neighbours:

```python
from scalerqec import CliffordCircuit

circuit = CliffordCircuit(5)
circuit.error_rate = 0.01
for qubit in range(3):
    circuit.add_depolarize(qubit)                  # noise goes where you put it
for ancilla, (a, b) in ((3, (0, 1)), (4, (1, 2))):
    circuit.add_cnot(a, ancilla)
    circuit.add_cnot(b, ancilla)
    circuit.add_depolarize(ancilla)
for qubit in (3, 4, 0, 1, 2):                      # measurements 0 to 4
    circuit.add_measurement(qubit)

circuit.parityMatchGroup = [[0], [1], [0, 2, 3], [1, 3, 4]]     # detectors: measurements whose sum is even without noise
circuit.observable = [2]                                        # the bit that must survive
circuit.compile_detector_and_observable()
noisy = circuit.stimcircuit                        # the same circuit as a stim.Circuit
```

Next, the probability f_w that w faults make the decoder fail, for each number of faults w. Such failures are easy to see, no matter
how small the physical error rate is:

```python
import pymatching
from scalerqec import qepg

graph = qepg.compile_QEPG(str(noisy))              # which fault flips which detectors
weights, shots = [1, 2, 3, 4, 5], 100_000
detectors, observable = qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, weights, [shots] * 5)

matcher = pymatching.Matching.from_detector_error_model(noisy.detector_error_model(decompose_errors=True))
failed = matcher.decode_batch(detectors)[:, 0] != observable
f = failed.reshape(len(weights), shots).mean(axis=1)
```

The LER is the average of f_w over the number of faults, which has a binomial distribution. This circuit has 5 places for a
fault, so the five weights are all there are:

```python
from scipy.stats import binom
from scalerqec import rare

ler = sum(binom.pmf(weights, graph.get_total_noise(), 0.01) * f)
print(ler, rare.exact(rare.Experiment(noisy)).ler)              # both 1.3e-4
```

A large circuit has far too many weights to sample all of them, and f_w is tiny for the smallest ones. How the package deals with
that, and with noise that is not the same everywhere, is described in [docs/rare_events.md](../docs/rare_events.md).

The tests are in `../tests`; run them with `pytest tests` in the root of the repository.
