# Honest comparisons, and how long they take

## What `compare` does

Every variant is simulated with random numbers of its own. The difference of two rates is judged on the logarithmic scale, with the error bars of both. The limit is
stricter the more variants there are, so that a wrong claim happens in at most 5 % of the comparisons, not in 5 % of the pairs. You get:

* **verdict**: the answer in a sentence. Quote it.
* **best** and **significant**: the winner, or null and false if nothing is proved.
* **candidates**: all variants that can still be the best. Choose the simplest or cheapest of them, or give more seconds.
* **pairs**: for any two of them the `factor` between the rates with its interval, `low` to `high`, and the p-value.

"No difference is proved" is not "they are equal". `high` in `pairs` says how large the difference can still be.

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

| Circuit | `ler` | `diagnose` |
|---|---|---|
| surface code, d up to 5 | below 5 s | 5 to 20 s |
| surface code, d = 7 to 11 | 10 to 60 s | 60 s |
| color code, d = 5 to 7 | 10 to 60 s | 60 s |
| bicycle code [[72,12,6]], BP+OSD | 30 to 60 s | 60 to 300 s |
| bicycle code [[144,12,12]], BP+OSD | 300 s and more | 600 s and more |

* The relative error falls with the square root of the time: half the error needs four times the time.
* To see a difference of 10 %, both variants need a relative error of about 2 %. A difference of a factor of 2 needs only 15 %.
* `--workers 4` uses four processes. Do not use more than the computer has free.
* Lower noise is not always slower: for small rates the method changes, and `method` in the answer says to which. If `ler` takes too long at the noise that you care about,
  work at a noise two or three times as high to sort out designs, and test the last two where it matters. The order of two designs can change with the noise.
* `--scales 1,0.5,0.2` gives the rate at several strengths of the noise from the same run.

## A test in a pipeline

Exit code 0 means that the whole 95 % interval is below the limit, 1 that it is not, 2 that the input is wrong, and 3 that the time was too short for any result.

```bash
scalerqec check "surface_code(3)" --rounds 3 --noise SD6 --p 0.001
scalerqec ler "surface_code(3)" --rounds 3 --noise SD6 --p 0.001 --seconds 20 --below 0.002
```

Give a fixed `--seed`, which is the default. The same seed, version and number of workers give the same numbers unless the time limit ends the run. So limits for tests should
leave room: twice the rate that you expect.
