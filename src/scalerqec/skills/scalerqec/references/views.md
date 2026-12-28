# Views of a proof

Lean checks a proof. A view shows a part of it, and never changes it. Use this if the user asks what a proof says, finds it too long, or has changed a part of it.
The examples go on from `Rep3Memory` in the topic "proofs".

```python
from scalerqec.views import example, fold, say, view

first = Rep3Memory.proof.view()         # at most 12 lines are open
first.open(6)                           # and what line 6 needs
```

In a notebook, `first` as the last line of a cell is a page, and a click on ▸ opens a line. Decoders, programs and `error_rate(...)` have views, too.

## What you may write

* **Words only in `say`.** They stand in “ ” below a line, and nobody checks them. Do not say in them that something is proved, and do not add a claim that is not in the line.
* **Formulas only as `u = …`.** ScaLERQEC finds the expression in the proof and writes `u` there. If it is not there, you get an error. Never write a formula from your own head.
* **Always with `of=`.** ScaLERQEC writes it: `print(why.python)` is your function with a mark for each line that you speak about. Put this text into your cell. If the proof changes later, the view then leaves out your words
  about lines that say something else now, and names them.
* **More than 12 lines:** first `view()`, then open only the line that the user asks about.
* `example` runs one case. That is no proof, and the page says so. Do not call it one.
* The theorem with all its conditions, the status, and whatever is not proved or only measured always stay visible. Quote the status, and do not try to hide it.

## Explain

"Why does line 6 hold for every decoder?" Read the line and the lines it names, then write one or two sentences.

```python
@view(Rep3Memory)
def why(p):
    say(6, "T and T·A give the same d, so a decoder answers both alike. It can fit only one of them.")
    example(6, T={X[0]})

print(why.python)
```

## Simplify what is shown

Close the steps that only compute, and name what stands there more than once.

```python
@view(Rep3Memory)
def short(p):
    """The proof on one screen."""
    u = 3 * p**2 * (1 - p) + p**3
    fold(3, 5, 7)

short
```

## Simplify the proof

The statement stays, and Lean checks the new proof. Keep the old view, and compare: "9 lines → 4 lines. The new one says the same".

* **A program:** `Wait.prove(text)` takes the lines as `print(Wait.proof)` shows them. Cases are what can be saved: `(−1)^m·Z(b)` in one line instead of a proof for m = 0 and one for m = 1. If a line does not follow,
  the old proof stays, and the status of the answer names the line.
* **A decoder:** its proof is its invariants. Write the same decoder with fewer of them, and with no `ghost` that nothing needs.
* **A theorem:** its lines are found by ScaLERQEC, and cannot be replaced yet. Simplify the view, or the proof of its program and its decoder.

```python
before = Majority.proof.view()
print(before.changes(Majority))         # after the cell of the decoder has run again
```

## Update

The user changes the noise, the code or the decoder, and the cell of the theorem runs again. Do not write the view again from the start:

```python
@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {Y: p}, joint: nothing}

@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)

now = why.changes(Rep3Memory)
print(now)
print(now.python)
```

* **The status first.** NOT PROVED: the lines are no proof yet, and `scalerqec lean` says whether Lean can check them here. REFUTED: the statement does not hold. Tell the user, and do not weaken it without their yes.
* **the same**: leave these lines and your words about them.
* **the same words, but about what has changed**: read your words about these lines again. Here the theorem has the same words, but its errors are Y now.
* **gone** and **new**: only here you write something new.
* `now.python` is your function for the new proof. What may not fit any more stands there as `# write again: …`.
