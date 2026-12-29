"""The noise models of the papers, each written as a text with a specification.

    from noises import noise_of
    print(noise_of("2505.23567"))            # the text, and what stands behind it
    noise_of("2505.23567")(p=0.001)          # a noise model for every function of ScaLERQEC

For every model, this file says where the paper defines it, and quotes the sentence that decides. If
the paper leaves something open, `open` says what, and how it was chosen.

All specifications are proved. `python reproductions/noises.py` lets Lean check them, and writes the
records for people who do not have Lean.
"""

from dataclasses import dataclass, replace
from pathlib import Path

from scalerqec.language import check_all
from scalerqec.logicalq import Noise, noise

RECORDS = Path(__file__).with_name("proofs.json")

TEXTS = {
    # the three models of Gidney, Newman, Fowler and Broughton, and close relatives
    "SD6": """
        noise SD6 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₁, gate₂, reset, measure = p, idle = p ≔
          gate₁   ↦ depolarize(p) after ;
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ flip(p) after ;
          measure ↦ flip(p) before ;
          idle    ↦ depolarize(p)""",
    "SI1000": """
        noise SI1000 (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0,
            gate₂ = p, gate₁ = p/10, reset = 2·p, measure = 5·p,
            idle and wait = 1 − (1 − p/10)·(1 − 2·p), idle = p/10, wait = 2·p ≔
          gate₁   ↦ depolarize(p/10) after ;
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ flip(2·p) after ;
          measure ↦ flip(5·p) before ;
          idle    ↦ depolarize(p/10) ;
          wait    ↦ depolarize(2·p)""",
    "SI1000M": """
        noise SI1000M (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 6·p, Pauli, ideal if p = 0,
            gate₂ = p, gate₁ = p/10, reset = 2·p, measure = 1 − (1 − 5·p)·(1 − p),
            idle and wait = 1 − (1 − p/10)·(1 − 2·p), idle = p/10, wait = 2·p ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p/10) after ;
          reset   ↦ flip(2·p) after ;
          measure ↦ flip_result(5·p), depolarize(p) after ;
          idle    ↦ depolarize(p/10) ;
          wait    ↦ depolarize(2·p)""",
    "EM3": """
        noise EM3 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            joint(a) = 7/8·p, joint(a, b) = 31/32·p, gate₁ = p, reset, measure = p/2, idle = p ≔
          joint   ↦ uniform(p) ;
          reset   ↦ flip(p/2) after ;
          measure ↦ flip(p/2) before ;
          gate₁   ↦ depolarize(p) after ;
          idle    ↦ depolarize(p)""",
    "WithoutIdle": """
        noise WithoutIdle (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₁, gate₂, reset, measure = p ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p) after ;
          reset   ↦ flip(p) after ;
          measure ↦ flip(p) before""",
    "Uniform": """
        noise Uniform (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ 2·p, Pauli, ideal if p = 0,
            gate₁, gate₂, reset = p, measure = 1 − (1 − p)², idle = p ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p) after ;
          reset   ↦ flip(p) after ;
          measure ↦ flip_result(p), depolarize(p) after ;
          idle    ↦ depolarize(p)""",
    "FourRates": """
        noise FourRates (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₁, gate₂, reset, measure = p, at round = p ≔
          gate₂    ↦ depolarize₂(p) after ;
          gate₁    ↦ depolarize(p) after ;
          reset    ↦ flip(p) after ;
          measure  ↦ flip(p) before ;
          at round ↦ depolarize(p)""",
    # variants of one paper
    "TwoRates": """
        noise TwoRates (u m : ℝ)
          ⊨ u ≤ 3/4, m ≤ 3/4, independent, local, each ≤ max(u, 2·m), Pauli, ideal if u = 0 ∧ m = 0,
            gate₁, gate₂ = u, reset = m, measure = 1 − (1 − m)², idle = u ≔
          gate₂   ↦ depolarize₂(u) after ;
          gate₁   ↦ depolarize(u) after ;
          reset   ↦ flip(m) after ;
          measure ↦ flip_result(m), depolarize(m) after ;
          idle    ↦ depolarize(u)""",
    "WrongResults": """
        noise WrongResults (p η : ℝ)
          ⊨ p ≤ 1/10, η ≤ 10, independent, local, each ≤ max(p, η·p), Pauli, ideal if p = 0,
            gate₁, gate₂, reset = p, measure = η·p, idle = p ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p) after ;
          reset   ↦ flip(p) after ;
          measure ↦ flip_result(η·p) ;
          idle    ↦ depolarize(p)""",
    "OnlyGates": """
        noise OnlyGates (p : ℝ) ⊨ p ≤ 15/16, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂ = p, reset, measure = 0 ≔
          gate₂ ↦ depolarize₂(p) after ;
          reset, measure ↦ nothing""",
    "Depolarizing": """
        noise Depolarizing (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            SWAP, gate₁ = 0, gate₂, reset, measure = p ≔
          SWAP, gate₁ ↦ nothing ;
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ depolarize(p) after ;
          measure ↦ depolarize(p) before""",
    "TwoThirds": """
        noise TwoThirds (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂ = p, reset, measure = 2·p/3, idle = p ≔
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ flip(2·p/3) after ;
          measure ↦ flip(2·p/3) before ;
          idle    ↦ depolarize(p)""",
    "TwoThirdsData": """
        noise TwoThirdsData (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂ = p, reset, measure = 2·p/3 ≔
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ flip(2·p/3) after ;
          measure ↦ flip_result(2·p/3) ;
          idle(q) if q ∈ data ↦ depolarize(p) ;
          idle    ↦ nothing""",
    "PairMeasurements": """
        noise PairMeasurements (p : ℝ)
          ⊨ p ≤ 3/4, independent, local, each ≤ 2·p, Pauli, ideal if p = 0,
            joint, measure = 1 − (1 − p)², gate₁, reset = p, idle = p ≔
          joint(a, b) ↦ flip_result(p), depolarize₂(p) after ;
          gate₁   ↦ depolarize(p) after ;
          reset   ↦ flip(p) after ;
          measure ↦ flip_result(p), depolarize(p) after ;
          idle    ↦ depolarize(p)""",
    "OneTenth": """
        noise OneTenth (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ 11/10·p, Pauli, ideal if p = 0,
            gate₂ = p, gate₁, reset = p/10, measure = 1 − (1 − p)·(1 − p/10), idle = p/10 ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p/10) after ;
          reset   ↦ depolarize(p/10) after ;
          measure ↦ flip_result(p), depolarize(p/10) after ;
          idle    ↦ depolarize(p/10)""",
    "Durations": """
        noise Durations (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0,
            gate₂ = p, gate₁ = p/10, reset = 2·p, measure = 1 − (1 − 4·p)·(1 − p) ≔
          gate₂   ↦ depolarize₂(p) after ;
          gate₁   ↦ depolarize(p/10) after ;
          reset   ↦ flip(2·p) after ;
          measure ↦ flip(4·p) before, flip_result(p) ;
          idle during measure ↦ depolarize(3/4·(1 − exp(−600·p/300))) ;
          idle during reset   ↦ depolarize(3/4·(1 − exp(−500·p/300))) ;
          idle during gate₂   ↦ depolarize(3/4·(1 − exp(−40·p/300))) ;
          idle                ↦ depolarize(3/4·(1 − exp(−20·p/300)))""",
    "IdleOnce": """
        noise IdleOnce (p : ℝ) (left right : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂, reset = p ≔
          gate₂      ↦ depolarize₂(p) after ;
          reset      ↦ flip(p) after ;
          measure(q) if q ∈ left  ↦ nothing ;
          measure(q) if q ∈ right ↦ nothing ;
          measure    ↦ flip(p) before ;
          idle(q) during gate₂ if q ∈ left  ↦ depolarize(p) ;
          idle(q) during reset if q ∈ right ↦ depolarize(p) ;
          idle       ↦ nothing""",
    "FoldedRounds": """
        noise FoldedRounds (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₁, gate₂, reset, measure = p, at round = p ≔
          gate₂    ↦ depolarize₂(p) after ;
          gate₁    ↦ depolarize(p) after ;
          reset    ↦ flip(p) after ;
          measure  ↦ flip(p) before ;
          idle(q) during CX if q ∈ data ↦ depolarize(p) ;
          idle during CZ ↦ depolarize(p) ;
          idle     ↦ nothing ;
          at round ↦ depolarize(p)""",
    "TurnedBases": """
        noise TurnedBases (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ 2·p, Pauli, ideal if p = 0,
            gate₁, gate₂, R, RY, M, MY = p, at round = p ≔
          RX(q) if q ∉ data ↦ flip(p) after, depolarize(p) after ;
          MX(q) if q ∉ data ↦ depolarize(p) before, flip(p) before ;
          reset    ↦ flip(p) after ;
          measure  ↦ flip(p) before ;
          gate₁    ↦ depolarize(p) after ;
          gate₂    ↦ depolarize₂(p) after ;
          at round ↦ depolarize(p)""",
    "CatStates": """
        noise CatStates (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂, measure = p, gate₁, reset = 0, at cat = p ≔
          at cat  ↦ depolarize(p) ;
          gate₂   ↦ depolarize₂(p) after ;
          measure ↦ flip_result(p) ;
          gate₁, reset ↦ nothing""",
    "CatGates": """
        noise CatGates (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0, gate₁, measure = p, reset = 0 ≔
          gate₁   ↦ depolarize(p) after ;
          gate₂(a, b) if b ∈ data ↦ depolarize₂(p) after ;
          gate₂   ↦ nothing ;
          measure ↦ flip_result(p) ;
          reset   ↦ nothing""",
    # the same errors, written so that p can be 1: then each place has one
    "CatGatesTo1": """
        noise CatGatesTo1 (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 1, independent, local, each ≤ p, Pauli, ideal if p = 0, gate₁, measure = p, reset = 0 ≔
          gate₁   ↦ {X : p/3, Y : p/3, Z : p/3} after ;
          gate₂(a, b) if b ∈ data ↦ {others : p/15} after ;
          gate₂   ↦ nothing ;
          measure ↦ flip_result(p) ;
          reset   ↦ nothing""",
    "Flags": """
        noise Flags (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            gate₂ = p, reset, measure = 4·p/15, at ready_Z = 4·p/15, at ready_X = 4·p/15 ≔
          gate₂   ↦ depolarize₂(p) after ;
          reset   ↦ flip(4·p/15) after ;
          measure ↦ flip_result(4·p/15) ;
          at ready_Z ↦ {X : 4·p/15} ;
          at ready_X ↦ {Z : 4·p/15}""",
    "MagicStates": """
        noise MagicStates (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            RY = p, gate₂, reset, measure = 0 ≔
          RY ↦ depolarize(p) after ;
          gate₂, reset, measure ↦ nothing""",
    # one layer of errors on the data qubits, and wrong results
    "OneLayer": """
        noise OneLayer (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
            at round = p, gate₁, gate₂, reset, measure, joint = 0 ≔
          at round ↦ depolarize(p) ;
          gate₁, gate₂, reset, measure, joint ↦ nothing""",
    "BitFlips": """
        noise BitFlips (p q : ℝ)
          ⊨ p ≤ 1, q ≤ 1, independent, local, each ≤ max(p, q), Pauli, ideal if p = 0 ∧ q = 0,
            at round = p, measure, joint = q, gate₁, gate₂, reset = 0 ≔
          at round ↦ {X : p} ;
          measure, joint ↦ flip_result(q) ;
          gate₁, gate₂, reset ↦ nothing""",
    "SomeBitFlips": """
        noise SomeBitFlips (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 1, independent, local, each ≤ p, Pauli, ideal if p = 0,
            measure, joint, gate₁, gate₂, reset = 0 ≔
          at round(q) if q ∈ data ↦ {X : p} ;
          at round ↦ nothing ;
          measure, joint, gate₁, gate₂, reset ↦ nothing""",
    "SomePhaseFlips": """
        noise SomePhaseFlips (p : ℝ) (data : Set 𝒬)
          ⊨ p ≤ 1, independent, local, each ≤ p, Pauli, ideal if p = 0,
            measure, joint, gate₁, gate₂, reset = 0 ≔
          at round(q) if q ∈ data ↦ {Z : p} ;
          at round ↦ nothing ;
          measure, joint, gate₁, gate₂, reset ↦ nothing""",
    "Erasures": """
        noise Erasures (p R : ℝ)
          ⊨ p ≤ 1, R ≤ 1, independent, local, each ≤ p, unreported ≤ (1 − R)·p, Pauli, ideal if p = 0,
            gate₂ = p, gate₁, reset, measure, joint = 0 ≔
          gate₂(a, b) ↦ {erased : R·p, others : (1 − R)·p/15} after ;
          gate₁, reset, measure, joint ↦ nothing""",
    "PhaseFlips": """
        noise PhaseFlips (p q : ℝ)
          ⊨ p ≤ 1, q ≤ 1, independent, local, each ≤ max(p, q), Pauli, ideal if p = 0 ∧ q = 0,
            at round = p, measure, joint = q, gate₁, gate₂, reset = 0 ≔
          at round ↦ {Z : p} ;
          measure, joint ↦ flip_result(q) ;
          gate₁, gate₂, reset ↦ nothing""",
    "BitAndPhaseFlips": """
        noise BitAndPhaseFlips (p q : ℝ)
          ⊨ p ≤ 1, q ≤ 1, independent, local, each ≤ max(2·p, q), Pauli, ideal if p = 0 ∧ q = 0,
            at round = 1 − (1 − p)², measure, joint = q, gate₁, gate₂, reset = 0 ≔
          at round ↦ {X : p}, {Z : p} ;
          measure, joint ↦ flip_result(q) ;
          gate₁, gate₂, reset ↦ nothing""",
    "Phenomenological": """
        noise Phenomenological (p q : ℝ)
          ⊨ p ≤ 3/4, q ≤ 1, independent, local, each ≤ max(p, q), Pauli, ideal if p = 0 ∧ q = 0,
            at round = p, measure, joint = q, gate₁, gate₂, reset = 0 ≔
          at round ↦ depolarize(p) ;
          measure, joint ↦ flip_result(q) ;
          gate₁, gate₂, reset ↦ nothing""",
}


def written(name: str) -> Noise:
    """The model with this name in `TEXTS`. Its proof has a record beside this file."""
    model = noise(TEXTS[name])
    model.proof.library = replace(model.proof.library, more=(RECORDS,))
    return model


@dataclass(frozen=True)
class Source:
    """Where a paper defines a noise model.

    Args:
        model: The name of a text in `TEXTS`.
        where: The section, table or figure of the paper.
        words: What decides, in the words of the paper. Empty if the paper does not say it.
        values: The numbers for the parameters, if they are not those of the published points.
        open: What the paper leaves open or says in another way, and what was chosen here.
        program: The program of the authors that decides it: its name, commit and file.
    """

    model: str
    where: str
    words: str = ""
    values: str = ""
    open: str = ""
    program: str = ""

    @property
    def noise(self) -> Noise:
        """The model as a program with a specification."""
        return written(self.model)

    def __call__(self, **values: float) -> Noise:
        """The noise model for these rates, such as ``p=0.001``."""
        return self.noise(**values)

    def __str__(self) -> str:
        lines = [str(self.noise), ""]
        lines.append(f'{self.where}: "{self.words}"' if self.words else self.where)
        lines += [f"Here: {self.values}"] * bool(self.values) + [self.open] * bool(self.open)
        lines += [f"The program of the authors: {self.program}"] * bool(self.program)
        return "\n".join(lines)


NOTEBOOK = "https://github.com/gongaa/SlidingWindowDecoder/blob/0e088feb22c0543ecc6e8c33faba6e28c4483147/IBM.ipynb"
SAME_AFTER_RESET = (
    "The paper has a wrong result and then a depolarized qubit. Every measured qubit is reset or not "
    "used again, so a flip before the measurement does the same."
)

PAPERS: dict[str, dict[str, Source]] = {
    "1108.5738": {
        "perfect syndromes": Source(
            "BitAndPhaseFlips",
            "Section II",
            "This model is the same as the phenomenological noise model, except that the syndrome-bit "
            "error rate is assumed to be zero.",
            "q = 0",
        ),
        "noisy syndromes": Source(
            "BitAndPhaseFlips",
            "Section II",
            'the circuit for syndrome extraction is modeled "phenomenologically," having a probability '
            "p for returning the wrong syndrome bit value",
            "q = p",
        ),
    },
    "1308.6270": {
        "paths": Source(
            "SomeBitFlips",
            "Section II",
            "every qubit is subjected to independent bit-flip and phase flip-errors, each applied with "
            "probability p (qubits on the external boundary of the lattice may be treated specially, see "
            "Section VII for details)",
            "data are all qubits, without those inside of the holes and those at the outer border",
        ),
        "loops": Source(
            "SomePhaseFlips",
            "Section II",
            "every qubit is subjected to independent bit-flip and phase flip-errors, each applied with "
            "probability p (qubits on the external boundary of the lattice may be treated specially, see "
            "Section VII for details)",
            "data are all qubits, without those inside of the hole",
        ),
        "circuit": Source(
            "Uniform",
            "Section VIII",
            "If a qubit remains idle during some round, it is acted upon by X, Y or Z error with "
            'probability p/3 each ("memory error").',
            open="The paper has no error after a measurement. No qubit is used after it without a reset, "
            "so this changes nothing. The rates of the circuit are added up on a graph, as in the paper.",
        ),
    },
    "1904.02703": {
        "one layer": Source(
            "OneLayer", "Section 3.2", "In this paper, we consider the depolarizing channel only."
        ),
    },
    "1905.06903": {
        "magic states": Source(
            "MagicStates",
            "Section 1",
            "if the faulty magic state is affected by a random Pauli error with probability p, i.e., by an "
            "X, Y or Z error with probabilities p/3, respectively",
            open="Only the errors of the magic states. Errors of whole logical rotations are not errors of "
            "one operation, and stay in the script.",
        ),
    },
    "2005.07016": {
        "one layer": Source(
            "BitFlips",
            "Section VI",
            "An error x is randomly sampled from a binary symmetric channel with bit error rate p.",
            "q = 0",
        ),
    },
    "2010.09626": {
        "circuit": Source(
            "TwoThirds",
            "Section V.5",
            "Ancilla state preparation and measurement errors each occur with probability 2p/3.",
            open="In the middle of an experiment every qubit is busy. The paper does not say how it begins "
            "and ends. Here the qubits that wait in the first and the last steps have no noise, as a part "
            "of the perfect beginning and end.",
        ),
    },
    "2105.13082": {
        "perfect syndromes": Source(
            "BitFlips",
            "Section 5.1, Figure 3(a)",
            "an independent noise model is used with perfect syndrome measurements",
            "q = 0",
            "The paper has Z errors and X checks, and here it is the other way round. On a torus this is the same.",
        ),
        "noisy syndromes": Source(
            "BitFlips",
            "Section 5.1, Figure 3(b)",
            "both syndrome measurement and single qubit Z errors occur with the same probability p",
            "q = p",
            "The paper has Z errors and X checks, and here it is the other way round. On a torus this is the same.",
        ),
    },
    "2108.10457": {
        "SD6": Source("SD6", "Section 2, Table 2", "Standard Depolarizing"),
        "SI1000": Source("SI1000", "Section 2, Table 2", "Superconducting Inspired"),
        "EM3": Source(
            "EM3",
            "Section 2, Table 2",
            "Entangling Measurements",
            open="The program of the authors differs from the text of the paper. In Table 2, resets and "
            "measurements of one qubit fail with probability p. In the program and here, it is p/2, as in the "
            "later paper arXiv:2202.11845. The rates are then 1.02 times the published ones, on average over "
            "6 points with d ≤ 8. With p, they are 1.05 times as large.",
            program="github.com/Strilanc/honeycomb_threshold, commit d71737d, src/noise.py, EM3_v2, called in "
            "src/paper/main_collect_all.py",
        ),
    },
    "2109.14609": {
        "circuit": Source(
            "SD6",
            "Supplement, Section I.2",
            "We use a circuit noise model in which each operation, including an identity gate, is faulty "
            "with probability p.",
        ),
    },
    "2201.03540": {
        "circuit": Source(
            "Erasures",
            "Section III",
            "We model this in the simulations by applying a Pauli error chosen uniformly at random from "
            "{I,X,Y,Z}⊗2.",
            "R = 1 and R = 0.98, which is called R_e in the paper",
        ),
    },
    "2202.11845": {
        "EM3": Source("EM3", "Appendix A, Table 3", "Entangling Measurements"),
    },
    "2203.04948": {
        "circuit": Source(
            "TwoThirdsData",
            "Appendix D",
            "Each single qubit gate location or single qubit idle location of the same duration (a single "
            "time step) is followed by a Z error with probability p/3 or an X or Y error each with "
            "probability p/(3η).",
            "η = 1, the unbiased case",
            "The paper does not say whether an ancilla without a gate is an idle location. Here it is not. "
            "The rates are then 0.98 times the published ones, on average over 7 points. If it is one, they "
            "are 1.03 times as large. The paper names no program for its circuits.",
        ),
    },
    "2204.13834": {
        "circuit": Source(
            "TwoRates",
            "Appendix A",
            "The noise model has two parameters: p_m (measure reset noise strength) and p_u (unitary "
            "operation noise strength).",
        ),
    },
    "2206.12780": {
        "pairs": Source(
            "PairMeasurements",
            "Appendix B",
            "The noise model applies anti-commuting Pauli errors after resets, depolarization after any "
            "other operation (including idling), and it probabilistically flips measurement results.",
        ),
    },
    "2208.05601": {
        "circuit": Source(
            "CatStates",
            "Section 5.2",
            "Ancilla qubits for a measurement of weight-w generator are initially prepared in a cat state "
            "and each qubit is subjected to the 1-qubit symmetric depolarizing noise with error "
            "probability p.",
            open="The paper also has errors after gates on one qubit. The H gates before the measurements have "
            "none here, because the published rates fit better so.",
        ),
        "d = 3": Source(
            "CatGates",
            "Section 5.2",
            "Ancilla qubits for a measurement of weight-w generator are initially prepared in a cat state "
            "and each qubit is subjected to the 1-qubit symmetric depolarizing noise with error "
            "probability p.",
            open="The same as the other model, for the programs in LogicalQ. The last gate of the preparation of a cat "
            "state is an H gate on each of its qubits, and it carries this noise.",
        ),
        "d = 3, p = 1": Source(
            "CatGatesTo1",
            "Section 5.2",
            "Ancilla qubits for a measurement of weight-w generator are initially prepared in a cat state "
            "and each qubit is subjected to the 1-qubit symmetric depolarizing noise with error "
            "probability p.",
            open="The same errors as CatGates for p ≤ 3/4 (tested), each written with its probability. The paper has the average number of "
            "rounds for p = 1, too, and `depolarize(p)` ends at p = 3/4.",
        ),
    },
    "2302.02192": {
        "uniform": Source(
            "Uniform",
            "Appendix D, Table D.2",
            "Measure the qubit in the Z-basis, followed by a one-qubit depolarizing channel of strength p, "
            "and flip the value of the classical measurement result with probability q.",
            open=SAME_AFTER_RESET,
        ),
        "SI1000": Source(
            "SI1000M", "Appendix D, Table D.2", "Superconducting Inspired", open=SAME_AFTER_RESET
        ),
    },
    "2302.07395": {
        "SI1000": Source(
            "SI1000M",
            "Appendix B, Table 3",
            "Qubits not being reset or measured during layers containing measurements or resets incur "
            "additional depolarization on top of other error mechanisms.",
            open=SAME_AFTER_RESET,
        ),
    },
    "2302.12292": {
        "SI1000": Source(
            "SI1000M",
            "Appendix A, Table 2",
            "All circuits in this paper were simulated using the superconducting-inspired noise model",
        ),
    },
    "2303.15933": {
        "circuit": Source(
            "FourRates",
            "Section 6",
            "p sets the strength of two-qubit depolarising noise after each CNOT gate, the probability that "
            "each reset or measurement fails, as well as the strength of single-qubit depolarising noise "
            "applied before each round",
        ),
    },
    "2305.00784": {
        "circuit": Source(
            "Flags",
            "Section IV",
            "With probability 4p/15, measurement outcomes are flipped.",
            open="An ancilla is made ready by a flip that depends on the last result. The marks ready_X and "
            "ready_Z stand behind it.",
        ),
    },
    "2307.10147": {
        "circuit": Source(
            "OneTenth",
            "Section 5",
            "one-qubit gates, reset and measurement are each followed by one-qubit depolarising channels "
            "with strength p/10",
        ),
    },
    "2308.03750": {
        "EM3": Source(
            "EM3",
            "Section III.5.1",
            "Initialisation of a qubit in the Z basis is followed by an X error, inserted with probability "
            "p/2.",
        ),
        "SD6": Source(
            "WithoutIdle",
            "Section III.5.2",
            "Each single-qubit Clifford gates is followed by a single-qubit depolarising channel, which with "
            "probability p inserts an error chosen uniformly at random from the set {X, Y, Z}.",
            open="The section does not name errors of idle qubits, so there are none.",
        ),
    },
    "2308.07915": {
        "circuit": Source(
            "SD6",
            "Section 6",
            "We have p_j = p/15 if U_j contains a faulty CNOT, p_j = p/3 if U_j contains a faulty idle "
            "qubit, and p_j = p if U_j contains a faulty qubit initialization or measurement.",
        ),
    },
    "2308.08648": {
        "circuit": Source(
            "OnlyGates",
            "Section IV",
            "a depolarizing error model without idling errors",
            open="The article names one rate, that of the gates. It does not say whether resets and "
            "measurements have errors. Here they have none.",
        ),
    },
    "2312.04522": {
        "SI1000": Source(
            "SI1000M",
            "Appendix A, Table 3",
            "Measurements are noisiest while single qubit gates are least noisy.",
            open=SAME_AFTER_RESET,
        ),
    },
    "2312.08813": {
        "uniform": Source(
            "Uniform", "Appendix, Table 2", 'Noisy gate for "uniform" model', open=SAME_AFTER_RESET
        ),
        "between rounds": Source(
            "Phenomenological",
            "Appendix, Table 3",
            "Data qubits are depolarized between rounds.",
            "p = q = 0.01",
        ),
    },
    "2312.11605": {
        "circuit": Source(
            "OneTenth",
            "Section 5",
            "a one-qubit depolarising channel with strength p/10 on each idling qubit in each layer",
        ),
    },
    "2403.03272": {
        "before the gate": Source(
            "BitAndPhaseFlips",
            "Decoding transversal Clifford gates",
            "perform a CNOT with single-physical-qubit X and Z errors before and after with probabilities "
            "p f_b and p (1 - f_b), respectively",
            "f_b = 1, q = 0",
        ),
    },
    "2403.18901": {
        "circuit": Source(
            "IdleOnce",
            "Section I",
            "Each operation in the (repeated) syndrome measurement circuit, including CNOT gates, qubit "
            "initializations, measurements, and idle qubits, is subject to noise.",
            open="The article says that all idle qubits have noise. The authors' program has one idle error for each "
            "data qubit and round, and none for the right block in the last round; their notebook says that only "
            f"one is implemented ({NOTEBOOK}). The proved end is about this program, and so is the circuit that is "
            "sampled here. The data qubits are measured without errors at the end.",
        ),
        "data qubits": Source("BitFlips", "Appendix A", "data qubit X-noise p_d", "q = 0"),
    },
    "2404.07482": {
        "circuit": Source(
            "SD6",
            "Section 2.3",
            "Every single- or two-qubit unitary gate (including the idle gate I) is followed by a single- or "
            "two-qubit depolarizing noise channel of strength p.",
        ),
        "bit flips": Source(
            "BitFlips",
            "Section 2.3",
            "every data qubit undergoes an X error with probability p at the start of each round",
            "q = 0",
            "In the program of the authors there is one more layer before the data qubits are measured. It is "
            "here, too.",
        ),
    },
    "2406.14445": {
        "circuit": Source(
            "SD6",
            "Section V.2",
            "idle qubits experience single-qubit depolarising errors with probability p_idle",
        ),
    },
    "2406.18655": {
        "bicycle codes": Source(
            "IdleOnce",
            "Section 4.3",
            "Idle qubits are subject to depolarizing errors with probability p.",
            open="The circuit is that of the program of arXiv:2403.18901: one idle error for each data qubit and round, "
            "and none for the right block in the last round.",
        ),
        "surface codes": Source(
            "FourRates",
            "Section 4.3",
            "For surface code simulations, we use the syndrome extraction circuits and noise model provided "
            "by Stim.",
        ),
        "one layer": Source(
            "OneLayer",
            "Appendix D",
            "we sample error vectors x from an independent and identically distributed noise model",
        ),
    },
    "2406.19151": {
        "one layer": Source(
            "OneLayer",
            "Appendix C",
            "study codes of stabilizer weights four and five under local depolarizing noise, where we "
            "assume that the syndrome readout is noiseless",
        ),
    },
    "2407.13826": {
        "SDMB": Source(
            "WrongResults",
            "Appendix A.1, Table 1",
            "In SDMB, all gate errors happen with probability p and measurement errors happen with "
            "probability η × p",
        ),
        "SI": Source("SI1000", "Appendix A.1, Table 1", "SI model"),
    },
    "2408.00758": {
        "durations": Source(
            "Durations",
            "Section II.1, Table 1",
            "As p changes, the T1 and T2 times are scaled accordingly",
        ),
    },
    "2409.17595": {
        "uniform": Source(
            "Uniform",
            "Appendix A, Figure 18",
            "The uniform depolarizing circuit noise model, used by simulations in this paper.",
        ),
    },
    "2412.01391": {
        "circuit": Source(
            "FoldedRounds",
            "Supplement, Section II.A",
            "We use the SD6 circuit noise model combined with pre-round depolarization noise in our "
            "simulation.",
            open="Which qubits are idle is taken from the circuits that the authors published: ancillas "
            "without a gate only during the CZ gates of the fold, and none during the H gates and the "
            "measurements.",
        ),
    },
    "2502.07150": {
        "surface codes": Source(
            "FourRates",
            "Section VI",
            open="The article does not say what circuit-level noise is. The circuits of the surface codes are "
            "those of Stim, with the same number for its four rates.",
        ),
    },
    "2503.10988": {
        "SI1000": Source(
            "SI1000", "Section 1", "we apply Tesseract to several circuits under SI1000 noise"
        ),
    },
    "2505.13587": {
        "circuit": Source(
            "Depolarizing",
            "Appendix E",
            "We employ a circuit-level noise model with single-qubit depolarizing channels applied with "
            "probability p during resets and measurements, and a two-qubit depolarizing channel with "
            "probability p on each two-qubit gate.",
        ),
    },
    "2505.13599": {
        "between gates": Source(
            "Phenomenological",
            "Section IV.2",
            "one applies an X error with probability p before a physical qubit Z measurement",
            "q = 2·p·(1 − p)",
            "The program of the authors differs from the text of the paper. It flips the qubit with "
            "probability p before the measurement, and the result with probability p. So does this model. The "
            "rates are then 0.96 to 1.04 times the published ones, for 12 points. With q = p, as in the text, "
            "they are 0.62 to 0.82 times as large for 10 of these points, and 0.98 and 1.36 for the others.",
            "github.com/MarcSerraPeralta/surface-sim, commit 77b9a63, surface_sim/models/library.py, "
            "PhenomenologicalDepolNoiseModel.measure, with CircuitNoiseSetup",
        ),
        "SI1000": Source("SI1000", "Section IV.2", "We use the SI1000 circuit-level noise model"),
    },
    "2505.23567": {
        "circuit": Source(
            "OneTenth",
            "Appendix A",
            "Depolarisation of each idle qubit and after each single qubit Clifford gate, including "
            "measurement and reset operations, with probability p/10.",
        ),
    },
    "2510.06159": {
        "circuit": Source(
            "Depolarizing",
            "Figure 2",
            "standard circuit-level depolarizing noise, excluding idling errors",
            open="The paper does not say whether resets and measurements have errors. Here they have. This was "
            "chosen because it agrees best with the data.",
        ),
    },
    "2511.15177": {
        "one layer": Source(
            "PhaseFlips",
            "Section 2.4",
            "we apply a Z error to each qubit independently with uniform probability p, then measure the "
            "X-type stabilizers of the code",
            "q = 0",
        ),
        "bicycle circuit": Source(
            "SD6",
            "Section 2.4",
            "State preparations and measurement outcomes fail independently with probability p. Idle gates fail "
            "independently as X, Y, or Z errors, each with probability p/3.",
        ),
        "surface circuit": Source(
            "FourRates",
            "Section 2.4",
            "We use Stim's built-in rotated-surface-code circuit",
            open="The paper also says that idle gates fail. The circuit of Stim has such noise once per round, "
            "and so has this model. For d = 6, the rates are then 0.80 to 0.94 times the published ones. With "
            "idle noise in every step, they are 1.5 to 3.2 times as large.",
        ),
    },
    "2603.01628": {
        "SD6": Source(
            "SD6",
            "Section V.1",
            "one- and two-qubit uniform depolarizing noise acts on the target qubits of each one- and "
            "two-qubit gate, respectively",
        ),
        "SI1000": Source("SI1000", "Section V", "SI1000"),
    },
    "2604.21472": {
        "circuit": Source(
            "TurnedBases",
            "Section 4.3",
            open="The article does not say how preparations and measurements in the X basis fail. This is taken "
            "from the program of the authors: they are a preparation or a measurement in the Z basis and an "
            "H gate with its own noise.",
        ),
    },
    "2609.18922": {
        "uniform": Source(
            "Uniform",
            "Section 1.1",
            "every operation such as preparation, idle, gate and mid-circuit measurements is noisy, only the "
            "final logical readout is noiseless",
        ),
    },
    "quant-ph/0207088": {
        "perfect syndromes": Source(
            "BitFlips",
            "Section III.2",
            "suppose that the Z errors are independently and identically distributed, occurring with "
            "probability p on each qubit",
            "q = 0",
            "The paper has Z errors and X checks, and here it is the other way round. On a torus this is "
            "the same.",
        ),
    },
}

WITHOUT_A_TEXT = {
    "2009.07851": "An error model without a circuit: a phase flip with probability p η/(1 + η), an X and a Y "
    "error with p/(2 (1 + η)) each on every data qubit in every step of time, and a wrong result with "
    "probability q = p (1 + 2 η)/(2 (1 + η)). Time is periodic, so there is no first round.",
    "2407.18490": "No noise.",
    "quant-ph/0207088": "With noisy syndromes, an error model without a circuit: a Z error with probability p "
    "on every data qubit in every step of time, and a wrong result with probability q. Time is periodic, "
    "so there is no first round.",
}


def noise_of(paper: str, name: str | None = None) -> Source:
    """The noise model of a paper. If it has several, give the name of one."""
    if paper not in PAPERS:
        raise KeyError(
            WITHOUT_A_TEXT.get(paper, f"there is no noise model for the paper {paper!r}")
        )
    found = PAPERS[paper]
    if name is None and len(found) > 1:
        raise KeyError(f"{paper} has several noise models: {', '.join(found)}")
    return found[name or next(iter(found))]


def main() -> None:
    proofs = [written(name).proof for name in TEXTS]
    check_all(proofs, again=True)  # and do not believe the records that this writes
    proofs[0].library.write(RECORDS, {p.lean: p.answer for p in proofs})
    print(len(proofs), "noise models are proved")


if __name__ == "__main__":
    main()
