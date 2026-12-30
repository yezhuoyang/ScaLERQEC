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

* **Words only in `say`.** They stand in “ ” below a line, and nobody checks them. They explain the formula and never replace it. Do not say in them that something is proved, and do not add a claim that is not in the line.
* **Formulas only as `u = …`.** ScaLERQEC finds the expression in the proof and writes `u` there. If it is not there, you get an error. Never write a formula from your own head.
* **Always with `of=`.** ScaLERQEC writes it: `print(why.python)` is your function with a mark for each line that you speak about. Put this text into your cell. If the proof changes later, the view then leaves out your words
  about lines that say something else now, and names them.
* **More than 12 lines:** first read `view()`, and speak only about the lines that are open there. Open another one only if the question needs it.
* `example` runs one case. That is no proof, and the page says so. Do not call it one.
* The theorem with all its conditions, the status, and whatever is not proved or only measured always stay visible. Quote the status, and do not try to hide it.

## Explain

Your words belong into the proof, below the line that they explain. So the answer to a question about a proof is a cell with `@view`. A text cell is only for what belongs to no line.

**One line.** "Why does line 4 hold?" Read the line and those that it names, then write one or two sentences.

```python
@view(Rep3Memory)
def why(p):
    say(4, "T and T·A give the same d. If two or three qubits flip, Majority answers for T·A, and that is the other sign.")
    example(4, T={X[0], X[1]})

print(why.python)
```

**The whole proof.** "Explain this proof." Write one short sentence for each open line, at most about 15 words: what the line says for the code, and only then why it holds. `say` without a number is for the idea of the proof, in one or two
sentences below the theorem. Add one `example` where a number helps most.

```python
@view(Rep3Memory)
def explained(p):
    say("One flip is found. Two flips look like one flip of the third qubit.")
    say(1, "The checks compare neighbors, and only a flip of qubit 0 changes Z̄.")
    say(2, "After at most one flip, the majority vote says whether qubit 0 has flipped.")
    say(3, "Flipping exactly the other qubits gives the same checks and the opposite sign.")
    say(4, "So Majority answers for the smaller one of the two sets of flips.")
    example(4, T={X[0], X[1]})
    say(5, "Two flips, in three ways, or all three.")
    say(6, "The sign differs after exactly these flips, so this is how often.")
    say("∴", "So often, the sign of the stored Z̄ is not what the decoder says.")
```

**"Can another decoder do better?"** `Rep3Memory.proof.every_decoder` is a proof of its own, with a view. Its line `for every decoder that reads d: ℙ[E] ≥ …` uses no promise of `Majority`: every decoder answers T and T·A
alike, and it fits only one of them.

**A long proof.** The automatic view has put equal lines into one, such as `for each i ∈ {0..7}`. Explain only what is open, and call each line by the number that stands there. This proof has 106 lines:

```python
@program
def Checks(q: Surface(3)):
    d = bits(8)
    for i in range(8):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(1 >> (-1) ** d[i] for i in range(8)))
    return q, d

@view(Checks)
def explained():
    say("The eight checks commute with each other and with X̄ and Z̄. So measuring them changes nothing that is stored.")
    say(1, "X̄ has the same sign before and after all eight measurements.")
    say("1.1–8", "A check of Z shares 0 or 2 qubits with X̄, so measuring it keeps X̄.")
    say(2, "The same for Z̄.")
    say("2.1–8", "A check of X shares 0 or 2 qubits with Z̄.")
    say("3–10", "Without noise, each of the eight results is 0.")
    say("3a", "In a state of the code each check has the value 1.")
    say("3b", "The checks that are measured before check i keep this value.")
    say("3c", "So the result of check i is 0.")
    say("3d", "What is measured later does not change this result.")
    say("11–18", "At the end q is in the code again.")
```

## Simplify what is shown

Close the steps that only compute, and name what stands there more than once.

```python
@view(Rep3Memory)
def short(p):
    """The proof on one screen."""
    u = 3 * p**2 * (1 - p) + p**3
    fold(2, 3)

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
