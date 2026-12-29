# How to write what you want to test

A short design is an expression: `"surface_code(5).memory(5, common_readout=True)"`. For anything longer write a Python script, save the circuit with
`circuit.to_file("my.stim")`, and give the file to the commands. `scalerqec codes` lists all functions with their arguments. All blocks here run as they are.

## A gate schedule

`code.schedule` is a pair of matrices, for the X checks and for the Z checks. An entry t > 0 says that this check has its gate with this data qubit in time step t,
and 0 means that there is no gate. A schedule that does not measure the checks is refused, with a sentence that says why.

```python
import numpy as np
from scalerqec import SD6NoiseModel, codes

code = codes.surface_code(3)
swap = np.array([0, 1, 3, 2, 4])                       # the second and the third gate change places
bad = tuple(swap[steps] for steps in code.schedule)
SD6NoiseModel(0.002).apply(code.memory(3)).to_file("good.stim")
SD6NoiseModel(0.002).apply(code.memory(3, schedule=bad)).to_file("bad.stim")
```

```bash
scalerqec check bad.stim --code "surface_code(3)"
scalerqec diagnose bad.stim --seconds 10 --save bad.json
scalerqec report bad.json --section checks --limit 4
scalerqec compare bad.stim good.stim --seconds 10
```

`check` says that the code has the distance 3 but the circuit only 2, and names the two faults of the smallest logical error. If one of them is on an ancilla and
spreads, it says to which data qubits, and in which order this ancilla has its gates. The section `checks` shows this order for every ancilla, with positions. This is what goes wrong: an X error on the ancilla of an X check in the middle of its gates
reaches the data qubits that come later (for a Z check: a Z error). If the last two of an X check lie along a logical X operator, one fault does the work of two. So
the last two of an X check must lie across logical X, and the last two of a Z check across logical Z. In `surface_code` logical X is a row and logical Z a column.

A circuit whose generator you do not have can be changed as text. What stands between two TICKs is one time step, with its noise. So exchange two steps in every
round, and let `check` say whether the circuit still measures the code:

```python
import stim

steps = str(stim.Circuit.from_file("bad.stim").flattened()).split("TICK\n")
gates = [i for i, step in enumerate(steps) if "CX " in step]
for i in gates[1::4]:                                  # every round has four steps with gates
    steps[i], steps[i + 1] = steps[i + 1], steps[i]    # its second and its third one
stim.Circuit("TICK\n".join(steps)).to_file("new.stim")
```

For a code without such a picture, try several schedules and let `check` (distance) and `compare` decide.

Other things to change in a memory: `common_readout=True` (all ancillas are measured together, which helps if waiting during readout costs much; `--common-readout` for a code on the command line), `ideal="start end"`
(perfect ends), `basis="X"`, and `codes.with_cz(circuit)` (CZ and H instead of CX).

## A code of your own

```python
hamming = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
steane = codes.CheckMatrices(np.array(hamming), np.array(hamming))
print(steane, steane.distance_bounds())
SD6NoiseModel(0.001).apply(steane.memory(3)).to_file("steane.stim")
```

`scalerqec codes "surface_code(3)" --matrices` prints `hx`, `hz` and the schedule of a small code as lists. Changed or not, they go back as the source
`"CheckMatrices([[1, 1, 0], [0, 1, 1]], [[1, 1, 1]])"`, so you can do this without Python. Families over groups are expressions, too:

```bash
scalerqec codes "x, y = direct_product(cyclic(6, 'x'), cyclic(6, 'y')).generators; two_block_code(x**3 + y + y**2, y**3 + x + x**2)"
```

## A noise model

In an expression p is the strength. Change single rates of a usual model, or write rules:

```bash
scalerqec circuit "surface_code(3)" --rounds 3 --common-readout --noise "SI1000(p, p_meas=p)" --p 0.002 --save readout.stim
scalerqec circuit "surface_code(3)" --rounds 3 --noise "NoiseModel(p, p_idle=p/10)" --p 0.002 --save idle.stim
scalerqec circuit "surface_code(3)" --rounds 3 --noise "CustomNoiseModel(after={'two-qubit gate': f'DEPOLARIZE2[gate]({p})', 'reset': f'FLIP[reset]({p})'}, before={'measurement': f'FLIP[readout]({5*p})'}, idle={'measurement': f'Z_ERROR[waiting]({2*p})', 'any': f'Z_ERROR[idle]({p/10})'})" --p 0.002 --save custom.stim
```

Text in brackets is a tag. If the noise has tags, the diagnosis uses them as the kinds of noise, so its budget is the one that you defined. In your own Stim files write
`DEPOLARIZE2[coupler 3-7](0.004) 3 7`. Noise without a tag gets the name of what its qubits do in this time step.

## A logical program

Blocks of codes, gates, lattice surgery and measurements. Detectors and observables are found and checked for you. The commands also take the name of a `.py` file with
such lines. They do not run it as Python: only numbers, lists, and calls like these are allowed.

```python
from pathlib import Path

Path("surgery.py").write_text("""
from scalerqec import Program, codes

p = Program()
a = p.block(codes.surface_code(3), name="a")
b = p.block(codes.surface_code(3), "0", name="b")
p.idle(3)
p.surgery("ZZ", a, b, rounds=3)
p.idle(3)
p.measure(b, "X")
""")
```

```bash
scalerqec check surgery.py
scalerqec diagnose surgery.py --noise SD6 --p 0.002 --seconds 15 --save surgery.json
scalerqec report surgery.json --section blocks
```

A block without a state, such as `a`, is an input: all input states are tested, with perfect reference qubits. `Program().flows()` says in Python what every observable
tests. If you change `rounds=3` of the surgery, compare per shot: the program as a whole is what matters.

## Magic states

`cultivate` adds magic state cultivation to a program: a T state in a small color code, which is checked and grows. Every detection event discards the shot, and the error rate is that of the circuit
with its true T gates.

```bash
scalerqec ler "p = Program(); cultivate(p, (3,))" --noise SD6 --p 0.001 --seconds 20
```

Report `ler` and `kept` together. What to vary: `cultivate(p, (3, 5), rounds=2, times=2, scheme="superdense", check="shor(3)")`, where `rounds` and `times` are the rounds of checks and the checks of the state in every
stage, `scheme` is how the code is measured and `check` how the logical operator is. Do not judge a design by S gates in the place of T gates (`cultivate(p, (3,), "S")`): they hide some faults, and the true rate can be 10
times as high. Use them only for what needs a decoder: `postselect=False`, then `p.postselect("detectors")`, `p.grow(a, color_code(7))`, `p.idle(3)` and `p.postselect(gap_below(40))`, which discards a shot if the decoder is
less than 40 dB sure. A T state in a program without post-selection on all detectors is refused. `distill(p, "15-to-1", surface_code(3), rounds=3)` is a factory by lattice surgery.

A program with T gates has a logical error rate, but no diagnosis: diagnose the same program with S.

## A decoder

`--decoder` takes `pymatching`, `correlated`, `correlated_by_basis`, `bposd`, `separate_xz`, `certified` (matching in which a proved program checks every answer), `matching` and `matching on one basis`, `blossom` and `blossom on one basis` (two programs for matching, with the names of [`error_rate`](proofs.md)). Without it the choice follows the circuit, and `check` says why. `correlated` is usually better
than `pymatching` if there are Y errors, and `correlated_by_basis` often better again: take `correlated` to compare with numbers of sinter. A decoder of your own is a class with `compile_decoder_for_dem`, as for Sinter, and works only in Python:
`logical_error_rate(circuit, decoder=MyDecoder())`.

## Post-selection

`--postselect 0-7,L1` discards a shot if one of the detectors 0 to 7 fires, or if the observable L1 is wrong after the correction. `--postselect flag` means all detectors with this tag, and `--postselect detectors` all of them. Use it for preparations that can be
repeated. In a program, `p.postselect("detectors")` does it for everything so far. The logical error rate is that of the other shots, `kept` is their part: always
report both. Post-selecting on all detectors of a long memory is no design, because hardly any shot is kept.

```bash
scalerqec compare "surface_code(3)" "postselect=0-3; name=clean first round" --rounds 3 --noise SD6 --p 0.002 --seconds 10
```

## A circuit from elsewhere

The commands take every Stim circuit with `DETECTOR` and `OBSERVABLE_INCLUDE`. If you forgot a detector, `check` writes the line that is missing. `check --code "surface_code(3)"` finds out whether it measures the
checks of this code, if its data qubits have the numbers 0, 1, ... in the same order. `check --same-as other.stim` compares it with another noisy circuit fault by fault. Leakage and T gates have
instructions of their own; such a circuit has a logical error rate, but no diagnosis.
