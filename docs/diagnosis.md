# Why does it fail?

A logical error rate says how good a design is. A diagnosis says what to change.

```python
from scalerqec import SD6NoiseModel, codes, diagnose

report = diagnose(codes.surface_code(5).memory(rounds=5), noise=SD6NoiseModel(0.002), seconds=10)
report                                 # in a notebook: the page
report.save("report.html")             # the page as one file, for any browser
```

![A notebook: a diagnosis is typed and run, its page appears, a slider makes the CX gates better, and the map of the qubits follows](images/diagnosis.gif)

| On the page | It answers |
|---|---|
| **What matters** | Which noise causes the logical errors? Move a slider to see what better hardware would bring. |
| **Where** | Which qubits, pairs and rounds matter most? |
| **How it fails** | Which few faults make the answer of the decoder differ from the measured value, and what do they look like on the chip? |

The same from Python:

```python
report.what_if({"CX": 0.5})            # the logical error rate if CX gates were twice as good
answer = report.answer                 # the logical error rate itself, as from logical_error_rate
print(report)                          # the summary in words and numbers
```

## Which design is better?

```python
from scalerqec import SD6NoiseModel, codes, compare

result = compare(
    {"surface code": codes.surface_code(5).memory(5), "color code": codes.color_code(5).memory(5)},
    noise=SD6NoiseModel(0.002),
)
print(result)                          # which one is best, by how much, and whether this is more than chance
```

## How large must the code be?

```python
from scalerqec import SI1000NoiseModel, codes, sweep

def memory(d, p):
    return SI1000NoiseModel(p).apply(codes.surface_code(d).memory(rounds=d, common_readout=True))

result = sweep(memory, sizes=(3, 5, 7, 9), ps=(0.0005, 0.001, 0.002), rounds=lambda d: d, seconds=30, workers=8)
result.needed(1e-12, 0.001)            # the distance for this logical error rate per round
```

`threshold(family, sizes, ps)` finds where larger codes stop to help. All these results show a page in a notebook, and `save` writes them as `.html`, `.json` or `.txt`.

[How the numbers are made, and what is in the files](diagnosis_reference.md) · [Programs with `if` and `while`](dynamic.md#why-does-it-fail) · [Tutorial](https://yezhuoyang.github.io/ScaLERQEC/tutorials/basics/13_why_does_it_fail.html)
