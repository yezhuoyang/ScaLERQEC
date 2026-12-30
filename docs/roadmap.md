# Roadmap

What ScaLERQEC can do today is in the [README](../README.md) and the [changelog](../CHANGELOG.md). This page says what is missing. If one of these points matters
to you, say so in a [discussion](https://github.com/yezhuoyang/ScaLERQEC/discussions), or take it: [CONTRIBUTING.md](../CONTRIBUTING.md) shows how to begin.

## In work

* **Closer ends for noise near the threshold.** For the surface code with 7 rounds and p = 1/1000, the two proved ends are a factor of 15 apart for d = 7, and 51 for d = 9 with 9 rounds. For p = 1/10000 it is less than 3.
* **Closer ends for every distance.** [One theorem](certify.md#one-theorem-for-every-distance) is there for each odd distance, but from d = 13 on its ends are far apart.
* **More published numbers with a proof.** [Here](reproductions.md) are those that have one.

## Faster and larger

* A GPU backend for the sampler and the BP+OSD decoder. Most of the time goes into decoding, so the decoder comes first.
* Narrow error bars for large qLDPC codes within minutes. Today [[144,12,12]] at p = 0.001 gets 20 to 25 %.
* Use the symmetries of a circuit to sample less.

## More to simulate

* Units that reduce leakage, and noise models for relaxation (T1 and T2) and for crosstalk between neighbours. Correlated errors that are written into a circuit work already.
* Finding a good region for a surgery between qLDPC codes (a region of your own works already: `region=`), and code switching between them.
* Gates and surgeries on T states, with corrections that depend on outcomes. [Dynamic circuits](dynamic.md) have such corrections, but no T gates and no leakage yet.
* The least-weight and sector methods for [dynamic circuits](dynamic.md), which now need a fixed list of faults.
* A `StabCode` scheme that measures the checks with Pauli measurements instead of CNOT gates.

## More to connect

* The bar for [your own AI agent](notebook_agent.md) in VS Code. `%%ask` works there inside its cell.
* Qiskit: read a `QuantumCircuit` and a `NoiseModel`. Export works already.
* IBM's dynamic circuits as [programs with `if` and `while`](dynamic.md).

## More to prove

* **BP+OSD** with circuit noise, and with more than one turn of belief propagation: there is a lower end, and no upper one.
* **PyMatching.** Our own matching decoders have a proof. For PyMatching we only test that it finds a lightest set.
* Decoders that use correlated errors, and rates with them.
* The rules for leakage and for T gates in LogicalQ.
* That the surface code memory in Lean, a family with d and r as variables, is the circuit of our Python code. It is compared for some sizes.
* The programs of the methods for rare events, around the formulas that are proved already.

## Planned languages: LogiQ and MagicQ

The language that runs today is [LogicalQ](language.md): codes, programs, noise and decoders with specifications that Lean checks. LogiQ and MagicQ are older designs for larger programs.

The two programs below show the design of languages of their own; neither runs today. What they describe can be written in Python with [`Program`](logical.md), which does run: blocks of codes,
logical gates, surgeries, factories and post-selection. A smaller language, LogicQ, runs too: a text with logical gates on named blocks becomes such a program. And there is a compiler that turns
logical gates on code blocks into QStab IR. [src/scalerqec/QEC/README.md](../src/scalerqec/QEC/README.md) has examples of both.

### LogiQ -- A high-level, fault-tolerant quantum programming language

LogiQ describes logical QEC blocks and Clifford+T operations. The language
example below illustrates the design; arbitrary adaptive programs do not yet
have a complete physical LER backend.

```text
# 1) Define a family of surface codes (sugar -> CSSCode core)
code surface(d: Int) as CellComplex over Z2 {

  cells {
    faces     F[x,y]  in 0..(d-2), 0..(d-2);
    edges_x   Ex[x,y] in 0..(d-2), 0..(d-1);
    edges_y   Ey[x,y] in 0..(d-1), 0..(d-2);
    vertices  V[x,y]  in 0..(d-1), 0..(d-1);
  }

  boundary {
    d2(F[x,y]) =
      Ex[x,y]   +
      Ey[x+1,y] +
      Ex[x,y+1] +
      Ey[x,y];

    d1(Ex[x,y]) = V[x,y]   + V[x+1,y];
    d1(Ey[x,y]) = V[x,y]   + V[x,y+1];
  }

  css {
    hx = matrix(d2);
    hz = transpose(matrix(d1));
  }
}

code five_qubit as StabilizerCode {

  # Number of physical qubits (optional if implied by generator length)
  n = 5;

  generators {
    S0 = "XZZXI";
    S1 = "IXZZX";
    S2 = "XIXZZ";
    S3 = "ZXIXZ";
  }

  logical_z {
    LZ0 = "ZZZZZ";
  }
}

surface q1 [n=40, k=1, d=5]   # First surface-code block (distance-5)
surface q2 [n=40, k=1, d=5]   # Second surface-code block (distance-5)
surface t0 [n=84, k=1, d=7]   # Magic-T ancilla block (distance-7)

q1[0] = LogicH q1[0]

t0 = Distill15to1_T[d=25]     # returns a magic_T handle (see MagicQ below)
InjectT q1[0], t0

q2[1] = LogicCNOT q1[0], q2[1]

c1 = LogicMeasure q1[0]
c2 = LogicMeasure q2[1]
```

### MagicQ -- A high level fault-tolerant quantum programming for dynamic protocol with Post-selection

MagicQ describes dynamic protocols such as magic-state factories and code
switching. Post-selection works for circuits today
(`logical_error_rate(..., postselect=[...])`), and [dynamic circuits](dynamic.md) can repeat
a preparation until it works; MagicQ on top of them is planned.

```text
protocol Distill15to1_T(surface f, int d):
  Repeat:

      # ---- X-type stabilizer checks ----
      c_x1 = LogicProp IIIIIIIXXXXXXXX
      c_x2 = LogicProp IIIXXXXIIIIXXXX
      c_x3 = LogicProp IXXIIXXIIXXIIXX
      c_x4 = LogicProp XIXIXIXIXIXIXIX

      # ---- Z-type stabilizer checks ----
      c_z1  = LogicProp IIIIIIIIZZZZZZZZ
      c_z2  = LogicProp IIIZZZZIIIIZZZZ
      c_z3  = LogicProp IZZIIZZIIZZIIZZ
      c_z4  = LogicProp ZIZIZIZIZIZIZIZ
      c_z12 = LogicProp IIIIIIIIIIZZZZ
      c_z13 = LogicProp IIIIIIIIZZIIIZZ
      c_z14 = LogicProp IIIIIIIIZIZIZIZ
      c_z23 = LogicProp IIIIIZZIIIIIIZZ
      c_z24 = LogicProp IIIIZIZIIIIIZIZ
      c_z34 = LogicProp IIZIIIZIIIZIIIZ

      Success = c_x1 == 0 && c_x2 == 0 && c_x3 == 0 && c_x4 == 0 &&
                c_z1 == 0 && c_z2 == 0 && c_z3 == 0 && c_z4 == 0 &&
                c_z12 == 0 && c_z13 == 0 && c_z14 == 0 &&
                c_z23 == 0 && c_z24 == 0 && c_z34 == 0
      Until Success

      return
```
