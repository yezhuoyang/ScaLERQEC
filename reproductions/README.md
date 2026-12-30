# Published results

One script per paper: `s<arXiv number>.py`. It builds the circuits of the paper with the public interface of ScaLERQEC, and
`bounds.py` has the proofs about the logical error rates. As a cross-check, `run.py` measures them, and compares with the published ones.
[docs/reproductions.md](../docs/reproductions.md) has both.

    python reproductions/bounds.py                                # what is proved, for all papers
    python reproductions/theorems.py --again ColorFlips3          # Lean makes the proof of this theorem again
    python reproductions/run.py                                   # what is measured, for all papers
    python reproductions/run.py 2204.13834 --seconds 30           # one paper
    python reproductions/papers.py --show                         # all papers as pages with plots, in the browser

## Which numbers are reproduced?

Those with a proof. `bounds.py` counts them, and `bounds/<arXiv number>.json` has the theorems. Lean has to check both ends of the
logical error rate, or its exact value, as the last line of a derivation, and all that this line rests on: the code, the program of the
experiment, the noise, the decoder, and that the circuit in the theorem is this program with this noise. No end comes from samples.

    python reproductions/bounds.py                          # for each paper: how many numbers are reproduced, and what the others have
    python reproductions/bounds.py 2108.10457               # each number between its ends, and what is not proved yet
    python reproductions/bounds.py 2108.10457 --search      # what could be proved, without Lean
    python reproductions/bounds.py 2108.10457 --prove       # ask Lean

If the ends are proved for the circuit of the script, and one of the other parts is not, the number is "proved for the circuit", and not
reproduced. An upper end is about plain matching. If the paper has another decoder, there is only a lower end, for every decoder. If
there is no end, `why` says the reason. If a published number is beyond an end, look at our circuit, noise, unit and decoder first, and
then at the error of the number.

## How to add a paper

1. `published/<arXiv number>.json` holds the numbers. Say for every item where they are from (`source`), and give the number of
   shots and failures if they are known. If they were read from a figure, `reading` is the relative error of that. `low` and `high`
   are always an interval of 95 %. `errors` says what the errors in the paper are, such as "one standard deviation", and `said`
   whether the paper says so. If it does not, `about` says what speaks for it, and which words would change with another meaning.

       {"paper": "2204.13834", "items": [{"name": "...", "source": "...", "errors": "...", "said": true, "points": [
           {"d": 4, "rounds": 5, "p": 0.01, "value": 0.418, "shots": 2400, "failures": 1003}]}]}

2. `s<arXiv number>.py` defines `study = Study(...)`. The names of the items are those of the JSON file. All other entries of a
   point (here d, rounds and p) are the arguments of the function that builds its circuit. If the language can say it, the code
   and its round are texts in [LogicalQ](../docs/language.md) with specifications, and the function gives a `Trial`. The noise model
   is a text, too, and [noises.py](noises.py) says where the paper describes it.

3. Use the noise, the decoder and the definition of the logical error rate of the paper. Where the paper leaves something open,
   say in the docstring what you chose and why. Never tune a setting until the numbers fit. If you chose between two readings of
   the paper after a look at the published numbers, say so in `notes` of the study, with what the other reading gives. The notes
   are on the page.

4. A `tolerance` must have a reason that was known before, such as another decoder. It is for all points together: the average
   ratio must be within it, too. [compare.py](compare.py) has the rule. If the average ratio is not known to 10 %, the verdict is
   "measured, too weak", and the points need more shots.

5. If a number does not agree, do not change the settings until it fits. The page only has results that agree, so leave the
   item out, and count it in `others` of the study. Then the page says that something of this paper is missing.

6. Write the page with `python reproductions/run.py --report`.

## How to add a proof about a paper

One file, `p<arXiv number>.py`. Nothing else has a list of the theorems.

1. Ask [`forecast`](../docs/claims.md#before-the-proof-a-forecast) first. In seconds it says how many errors the proof has to count, and how close both ends will be.

2. Take a general form, if there is one. Then the program and the noise are all that you write, and Python finds the numbers and the file for Lean:

   | the number is about | form in `scalerqec.claims.schemes` | example |
   |---|---|---|
   | a memory with at most 18 detectors for L | `Near`, and `Curved` for every p, or `CurvedKinds` for rates such as 5·p and p/10 | [p2502_07150.py](p2502_07150.py) |
   | a memory with more detectors, distance 3 | `Few`, and `Ranged` for every p | [p2604_21472_memory.py](p2604_21472_memory.py) |
   | a memory of a larger patch | `Certified`, and `Walked` for a decoder that gets the checks of both kinds | [p2307_10147.py](p2307_10147.py) |
   | another program with many detectors | `CertifiedProgram` | [p2408_00758.py](p2408_00758.py) |
   | shots that are kept if no check fires | `Kept`, and `Rated` for every p | [p2409_17595.py](p2409_17595.py) |
   | shots that are kept, with a decoder for the bits that are left | `NearKept`, and `KeptRange` for every p | [p2604_21472.py](p2604_21472.py) |
   | the same with more than about ten bits left | `KeptFew`, for every p | [p2604_21472_rates.py](p2604_21472_rates.py) |
   | only how often a shot is kept | `Share` | [p2302_12292.py](p2302_12292.py) |
   | flips on a color code | `Colored` | [p2404_07482.py](p2404_07482.py) |
   | a program that decides what it measures next | `Adaptive` in [adaptive.py](adaptive.py) | [p2305_00784.py](p2305_00784.py) |
   | a code where several lightest sets differ | `Ties` | [p2511_15177.py](p2511_15177.py) |
   | another experiment | a function with `@theorem`, or a new form: one subclass of [`Form`](../src/scalerqec/claims/schemes/form.py) | [p1108_5738.py](p1108_5738.py) |

3. Say with `ABOUT = About(...)` which labels of a published number belong to which theorem, and what the page says. [about.py](about.py) has an example.

4. `python reproductions/theorems.py --check <name>` asks Lean, and writes the statement and its derivation to `theorems.json`. The proof itself is not kept.

5. `python reproductions/bounds.py <arXiv number> --search` counts again, and `python reproductions/run.py --report` writes the page.

If a published number is not between the ends, first look at our own reading of the paper, and then at the error of the number. Do not change the theorem until it fits.

## Does a script still build what was counted?

A result stays in `results/` for a long time, and its script or ScaLERQEC may change. So `run.py` stores a fingerprint of every circuit
that it counts, in `circuits`: the numbers of qubits, detectors, observables and errors, and a hash of all errors with their
probabilities. If the script has a decoder of its own, `decoder` has a hash of the errors that it expects. A test builds both again
and compares. If it fails, the script does not count any more what was counted. Then repair the script, or, if the change is on
purpose, count again with `run.py --again`.

    python reproductions/circuits.py                        # how many results have a fingerprint
    python reproductions/circuits.py 2204.13834             # build the circuits of a paper again and compare

Results from before 27 December 2026 got their fingerprint later, on the day in `later`. Before that, the circuits were compared with
those of the script that had counted them, and both were built by the ScaLERQEC of this day. The fingerprint of their decoder is only
from this day. A script that counts by itself (`measure`) tells with `counted` which circuits these are.

## What has Lean checked?

Many scripts build their experiments as programs of [LogicalQ](../docs/language.md). `programs.json` says for each of them what the
proof is about, and which sizes Lean has checked. It also has the records of these proofs, so nobody needs Lean to read them.

    python reproductions/programs.py                        # show the table
    python reproductions/programs.py --check 60 --table     # with Lean, after a program was changed

A test fails if a program is not the one that Lean has checked.

## The page of a paper

`claims.py` shows a paper as [claims](../docs/claims.md). Every published number is one, with its source and its error, and gets one of the
words CONFIRMED, REFUTED and OPEN. They say what a measurement found, and none of them is a proof. Every study has such a page without more work: its numbers and the results of `run.py` become
claims by themselves.

    python reproductions/claims.py 2204.13834                    # as a text
    python reproductions/claims.py 2204.13834 --show             # a page with plots, in the browser
    python reproductions/claims.py 2204.13834 --save page.html   # the same as a file; also .json and .txt
    python reproductions/papers.py --save folder                 # the pages of all papers, and one over all of them

The page has the published curves with our points, and every number, ours divided by the published one, with both errors. A row opens
to its program, its decoder, the shots, the seed and the time. It is one file, which needs no network. In Python and in notebooks it is
`Paper(study).show()`.

A single number gets its word alone, with its error and ours: often it is OPEN, because one of them is not exact enough. All numbers of a
curve or a table together get a word, too, by the rules of [compare.py](compare.py). This is the sharper test.

## A paper as claims

A paper can say more about itself: what it leaves open, what the other choices give, and what does not agree. The first paper with this
is 2208.05601.

    python reproductions/claims.py 2208.05601 --seconds 300  # measure what is missing, for so long each
    python reproductions/claims.py 2208.05601 --program "Shor d = 3"  # one program, with its noise and its source

The script of the paper defines `paper = Paper(study, ...)` for it:

- Its `tests` have the published numbers as claims. A number that does not agree stays on the page, as REFUTED, and `differs` says what
  is known about the reason.
- Each `Choice` is something that the paper leaves open. If you chose after a look at the published numbers, say `looked=True`: the page
  tells it at the top, with the numbers that depend on it (`about`).
- Give such a choice `tests` with the same names and claims, but with the other way. They are measured, too, and a number that is
  CONFIRMED only with your choice gets the mark `*`.

Authors' files stay out of the repository. The numbers in `published/` are cited facts.
