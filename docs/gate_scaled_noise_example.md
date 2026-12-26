# Example: gates p/5 and p, measurements 5p

On many devices a one-qubit gate is better than a two-qubit gate, and a measurement is worse. In this example a one-qubit gate fails with probability p/5, a two-qubit gate with p, and a
measurement with 5p. We want the logical error rate for several p from one simulation. The [guide](general_noise_usage.md) explains the class in general.

## The noise in a Stim circuit

Stim wants numbers. So write the circuit for one value of p, the reference, and tell `LinearNoiseModel` which one it was:

```python
import stim
from scalerqec.Stratified import LinearNoiseModel

p_ref = 0.01
circuit = stim.Circuit(f"""
    R 0 1 2
    S 0
    DEPOLARIZE1({p_ref / 5}) 0
    CX 0 1
    DEPOLARIZE2({p_ref}) 0 1
    CX 0 2
    DEPOLARIZE2({p_ref}) 0 2
    M({5 * p_ref}) 0 1 2
    DETECTOR rec[-3] rec[-2]
    DETECTOR rec[-2] rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-3]
""")
model = LinearNoiseModel(circuit, reference_p=p_ref)
print(model.rates, model.max_p)
```

```text
[0.2 1.  5. ] 0.2
```

Every noise argument q in the circuit now stands for c p with c = q / `reference_p`. Each qubit, gate and round may have its own c. The largest possible p is 0.2 here, where a measurement would always be wrong.

`DEPOLARIZE2(p)` causes one of 15 two-qubit errors, each with probability p/15. Nine of them, such as XX, act on both qubits. The model treats XX as one fault of probability p/15, not as two independent errors.

## A surface code

`NoiseModel` adds the same noise to every circuit. This is the complete calculation for a surface code of distance 3:

```python
from scalerqec import NoiseModel, SurfaceCode
from scalerqec.decoding import Decoder

code = SurfaceCode(distance=3, rounds=3)
code.noisemodel = NoiseModel(p_ref, p_1q=p_ref / 5, p_2q=p_ref, p_meas=5 * p_ref, p_reset=0)
model = LinearNoiseModel.from_stabcode(code)
decoder = Decoder(model.circuit_at(0.002))  # one decoder for all p, made for the smallest

result = model.sample_until_accuracy(
    decoder,
    [0.002, 0.005, 0.01, 0.02],
    relative_error=0.1,
    confidence=0.99,
    max_seconds=60,
    seed=260924,
)
print(result.status, result.shots)
for e in result.estimates:
    print(f"p = {e.p:<6g} {e.ler:.3e}  [{e.lower:.3e}, {e.upper:.3e}]")
```

```text
accuracy_met 21168
p = 0.002  4.397e-03  [4.143e-03, 4.657e-03]
p = 0.005  2.521e-02  [2.299e-02, 2.728e-02]
p = 0.01   8.450e-02  [7.775e-02, 9.099e-02]
p = 0.02   2.286e-01  [2.093e-01, 2.479e-01]
```

The status says that the accuracy was reached: with 99 % confidence, all four rates lie in their intervals and all four estimates are within 10 % of the truth.

As a check, the same circuit was simulated directly with Stim at every p, with the same decoder and 1,000,000 shots each:

| p | This run | Stim, with standard error |
|---:|---:|---:|
| 0.002 | 0.00440 | 0.00435 ± 0.00007 |
| 0.005 | 0.0252 | 0.0250 ± 0.0002 |
| 0.01 | 0.0845 | 0.0838 ± 0.0003 |
| 0.02 | 0.2286 | 0.2321 ± 0.0005 |

```py
import numpy as np

for e in result.estimates:
    code.noisemodel = NoiseModel(e.p, p_1q=e.p / 5, p_2q=e.p, p_meas=5 * e.p, p_reset=0)
    code.construct_circuit()
    sampler = code.stimcirc.compile_detector_sampler(seed=1)
    failed = sum(
        decoder.failures(*sampler.sample(50_000, separate_observables=True, bit_packed=True)).sum()
        for _ in range(20)
    )
    print(e.p, e.ler, failed / 1e6, np.sqrt(failed) / 1e6)
```

## A plot, and values in between

```python
import matplotlib.pyplot as plt
import numpy as np

p, ler, lower, upper = np.array([[e.p, e.ler, e.lower, e.upper] for e in result.estimates]).T
ps = np.geomspace(0.001, 0.02, 100)
curve = result.curve(ps)
fig, ax = plt.subplots()
ax.vlines(p, lower, upper, linewidth=2, label="99 % intervals")
ax.loglog(p, ler, "o", label="estimates")
ax.loglog(ps, [e.ler for e in curve], linewidth=1, label="the same run at other p")
ax.set(xlabel="p", ylabel="logical error rate")
ax.legend()
fig.savefig("ler_vs_p.png")
```

The curve is no fit. It is what the same histories say about the other p, with standard errors (`e.standard_error`) and without a guarantee. The four intervals are guaranteed.

If the accuracy was reached, the estimate can be kept as a polynomial. It knows for which p the shots determine it, and refuses the others:

```python
if result.converged:
    polynomial = result.to_polynomial()
    print("determined for p from {:.2g} to {:.2g}".format(*polynomial.covered[-1]))
    print(polynomial([0.004, 0.007, 0.015]))
    polynomial.save("ler_polynomial.npz")
```

```text
determined for p from 1e-11 to 0.043
[0.0166426  0.04619075 0.15667641]
```

## As a program

```text
python -m examples.gate_scaled_noise --output myresults                         the circuit with three qubits
python -m examples.gate_scaled_noise --output myresults --surface-distance 3    the surface code, to 20 %
```

The folder gets the numbers (`results.json`), the counts of the random shots by number of faults K and Pauli weight W (`counts.csv`), the plot, the circuit and the polynomial.
The circuit with three qubits has so few histories that all of them are judged. Then there are no random shots, the rates have no statistical error, and `counts.csv` contains only the names of its columns.

In such counts, `M(5p)` and an X error before the measurement are not the same. A wrong record has Pauli weight 0; the X that `NoiseModel` inserts has weight 1. The logical error rate is the same.
