# Mistakes that agents make

Go through this list before you report a result.

1. **Ranking by eye.** Two runs of `ler` gave 1.1e-3 and 1.3e-3, and the first is "18 % better". If the intervals overlap this may be chance. Use `compare` and quote the
   verdict.
2. **The wrong noise.** In Python `logical_error_rate(circuit, p=0.001)` is SID: noise before every gate, none on idle qubits. Most papers use SD6 or SI1000, for which the rates are
   higher, two or three times and more. Write `noise=SD6NoiseModel(0.001)`, and say which model you used. The commands refuse `--p` without `--noise` for this reason.
3. **Noise on noise.** `--noise` replaces all noise in the circuit. `SD6NoiseModel(p).apply(circuit)` in Python adds to what is there: apply it once, to a circuit without noise.
4. **Too few rounds.** One round of a distance 5 code says little: errors of the measurements never matter. Use at least d rounds. If the diagnosis says that the last
   round has most of the budget, you look at the end of the experiment.
5. **Per shot or per round?** 5 rounds and 10 rounds are different experiments. A code with 12 logical qubits fails if any of them fails. `compare` takes care of this, a table made by hand does not.
6. **An unsuitable decoder.** `--decoder pymatching` for a color code or a bicycle code ignores most errors, and the rate is far too high. Leave the decoder out, or read
   `decoder_reason`. After you have changed the circuit, the automatic choice can change, too: if you want to compare circuits only, name the same decoder for both.
7. **A warning is not noise.** A sentence in `warnings` or `notes` is about your circuit and says what to do. One of them often is the best idea for the next step. "check failed" in `trust` means that two methods
   disagree: do not use this number, run it with another seed and with `--method monte_carlo`.
8. **No failure is not the rate 0.** If no failure was seen, `ler` is 0, and the rate is probably below `high`. Give more seconds.
9. **The names of the kinds of noise.** They come from what a qubit does in a time step. With SI1000 and gates during the readout, "CX" also contains the noise that
   the readout of others causes on the qubits of the gate, so `p_2q=p/2` does not halve it. `check` shows how often each kind happens: run it before and after a change of the noise model.
   `--common-readout` and your own tags avoid this.
10. **Halving is not free.** `what-if` tells what better hardware would give, not what it costs. Ask what can be improved, and by how much. Then confirm the
    choice by a real run with the changed noise.
11. **One basis.** The default tests logical Z. A schedule or a biased noise can be good for Z and bad for X: also run `--basis X`.
12. **A changed circuit without a check.** A wrong detector, observable or schedule often only makes the rate somewhat higher. Run `check`, with `--code` if there is a code.
13. **"Proved" for what was measured.** Numbers from shots are measured, however small the interval is. A bound is the last line of a derivation: a theorem with the status ✓ or ○, or an end from `scalerqec.certify.error_rate` ([proofs](proofs.md#surface-codes)).
14. **Results without their conditions.** Report the rate with the interval, the noise model and p, the rounds, the decoder, per shot or per round, and the part of the shots that is kept.

```bash
scalerqec check "bicycle_code('[[72,12,6]]')" --rounds 3 --noise SI1000 --p 0.002 --no-distance
scalerqec check "bicycle_code('[[72,12,6]]')" --rounds 3 --noise "SI1000(p, p_2q=p/2)" --p 0.002 --no-distance
scalerqec check "bicycle_code('[[72,12,6]]')" --rounds 3 --noise SI1000 --common-readout --p 0.002 --no-distance
scalerqec compare "surface_code(3)" "basis=X; name=logical X" --rounds 3 --noise SD6 --p 0.002 --seconds 10
```
