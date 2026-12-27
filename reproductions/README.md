# Published results, measured again

One script per paper: `s<arXiv number>.py`. It builds the circuits of the paper with the public interface of ScaLERQEC, and
`run.py` compares the logical error rates with the published ones. [docs/reproductions.md](../docs/reproductions.md) has the
results and says how to read the verdicts.

    python reproductions/run.py                                   # all papers
    python reproductions/run.py 2204.13834 --seconds 30           # one paper
    python reproductions/papers.py --show                         # all papers as pages with plots, in the browser

## How to add a paper

1. `published/<arXiv number>.json` holds the numbers. Say for every item where they are from (`source`), and give the number of
   shots and failures if they are known. If they were read from a figure, `reading` is the relative error of that. `low` and `high`
   are always an interval of 95 %. `errors` says what the errors in the paper are, such as "one standard deviation", and `said`
   whether the paper says so. If it does not, `about` says what speaks for it, and which words would change with another meaning.

       {"paper": "2204.13834", "items": [{"name": "...", "source": "...", "errors": "...", "said": true, "points": [
           {"d": 4, "rounds": 5, "p": 0.01, "value": 0.418, "shots": 2400, "failures": 1003}]}]}

2. `s<arXiv number>.py` defines `study = Study(...)`. The names of the items are those of the JSON file. All other entries of a
   point (here d, rounds and p) are the arguments of the function that builds its circuit.

3. Use the noise, the decoder and the definition of the logical error rate of the paper. Where the paper leaves something open,
   say in the docstring what you chose and why. Never tune a setting until the numbers fit. If you chose between two readings of
   the paper after a look at the published numbers, say so in `notes` of the study, with what the other reading gives. The notes
   are on the page.

4. A `tolerance` must have a reason that was known before, such as another decoder. It is for all points together: the average
   ratio must be within it, too. [compare.py](compare.py) has the rule. If the average ratio is not known to 10 %, the verdict is
   "too weak", and the points need more shots.

5. If a number cannot be reproduced, do not change the settings until it fits. The page only has results that agree, so leave the
   item out, and count it in `others` of the study. Then the page says that something of this paper is missing.

6. Write the page with `python reproductions/run.py --report`.

## The page of a paper

`claims.py` shows a paper as [claims](../docs/claims.md). Every published number is one, with its source and its error, and gets one of the
words CONFIRMED, REFUTED and OPEN. Every study has such a page without more work: its numbers and the results of `run.py` become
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
