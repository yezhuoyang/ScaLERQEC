# Honest comparisons, and how long they take

## What `compare` does

Every variant is simulated with random numbers of its own. The difference of two rates is judged on the logarithmic scale, with the error bars of both. The limit is
stricter the more variants there are, so that a wrong claim happens in at most 5 % of the comparisons, not in 5 % of the pairs. You get:

* **verdict**: the answer in a sentence. Quote it.
* **best** and **significant**: the winner, or null and false if the measurements do not tell them apart.
* **candidates**: all variants that can still be the best. Choose the simplest or cheapest of them, or give more seconds.
* **pairs**: for any two of them the `factor` between the rates with its interval, `low` to `high`, and the p-value.

With `--why` every variant gets a diagnosis, from the same failing shots: `reasons` in sentences, `budgets`, and `changes`, the strengths of the noise at which another variant
would be the best. `--save` keeps all diagnoses. Then `scalerqec report FILE.json --what-if "CX=0.5"` tells what better gates would do to each variant, and
`--design NAME` opens the diagnosis of one of them. It takes several times as long, so use it for the two or three designs that are left.

```bash
scalerqec compare "surface_code(5)" "decoder=correlated; name=correlated" --rounds 5 --noise SD6 --p 0.003 --seconds 20 --save two.json
scalerqec report two.json --what-if "CX=0.5"
scalerqec report two.json --design correlated --section steps --limit 3
```

"The measurements do not tell them apart" is not "they are equal". `high` in `pairs` says how large the difference can still be.

## What is compared

* Variants with the same rounds and the same number of observables: the rate per shot.
* Otherwise the rate per round and observable, if the variants are codes. `--per shot`, `--per round` and `--per observable` choose it yourself. A rate per round is only fair
  if each variant has at least as many rounds as its distance.
* Rates say nothing about cost. `notes` lists different numbers of qubits, and variants with post-selection have `kept`. For the same number of qubits, compare a small code
  used many times with one large code.

```bash
scalerqec compare "surface_code(3)" "source=surface_code(5); rounds=5" --rounds 3 --noise SD6 --p 0.002 --seconds 10
```

## Many attempts

If you try twenty designs one after the other and keep the best number, you keep luck, too. Do this:

1. Sort out with short runs: `--seconds 20`, all variants of one step in a single `compare`.
2. Take the best design and the old one, and compare these two again with another `--seed` and more time. Only this result counts.

## Time

`--seconds` is a limit, and a run stops earlier if it reaches `--rel-err`. In `compare` it is for all variants together.

With one process, for SD6 at p = 0.001 and the default accuracy:

| Circuit | `ler` | `diagnose` |
|---|---|---|
| surface code, d = 3 and 5 | below 10 s | 5 to 25 s |
| surface code, d = 7 to 11 | 10 to 30 s | 60 s |
| color code, d = 5 | 15 s | 60 s |
| color code, d = 7 | 2 minutes | several minutes |
| bicycle code [[72,12,6]] | 2 minutes for an error of 24 % | 7 minutes |
| larger quantum LDPC codes | many minutes, with several workers | the same |

* Stronger noise makes quantum LDPC codes much easier: [[72,12,6]] with SI1000 at p = 0.002 needs 40 s for each of the two.
* The relative error falls with the square root of the time: half the error needs four times the time.
* To see a difference of 10 %, both variants need a relative error of about 2 %. A difference of a factor of 2 needs only 15 %.
* `--workers 4` uses four processes. Do not use more than the computer has free.
* Lower noise is not always slower: for small rates the method changes, and `method` in the answer says to which. If `ler` takes too long at the noise that you care about,
  work at a noise two or three times as high to sort out designs, and test the last two where it matters. The order of two designs can change with the noise.
* `--scales 1,0.5,0.2` gives the rate at several strengths of the noise from the same run.

## Which size does a target need?

```bash
scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.001 --noise SD6 --target 1e-12 --seconds 30 --save sizes.json
```

`sweep` measures every size and fits a line through ln(LER) against the size. `needed` has the size for the target, and `extrapolated` is true if it is larger than all measured
sizes: then measure one or two more sizes before you promise anything. `trends` has the factor by which the rate falls if the size grows by 2, often called Lambda.
Families of quantum LDPC codes do not follow such a line in general.

## A test in a pipeline

Exit code 0 means that the whole measured 95 % interval is below the number after `--below`, 1 that it is not, 2 that the input is wrong, and 3 that the time was too short for a result.

```bash
scalerqec check "surface_code(3)" --rounds 3 --noise SD6 --p 0.001
scalerqec ler "surface_code(3)" --rounds 3 --noise SD6 --p 0.001 --seconds 20 --below 0.002
```

The seed is fixed by default. The same seed starts the same random numbers, but the speed of the computer decides how many of them are used. So two runs can differ within
their errors, and a comparison that is close can end differently. The number after `--below` should leave room: twice the rate that you expect.
