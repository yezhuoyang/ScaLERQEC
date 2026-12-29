import LogicalQ.DecisionProgram
/-!
# The lines of a derivation about a loop

    ℙ[ again = 1 after turn 1 ] = u                                  H-sum
    ℙ[ again = 1 after turns 1 and 2 ] = u²                          H-sum
    𝔼[ rounds ] = 1 + ℙ[ again = 1 after turn 1 ] + ℙ[ again = 1 after turns 1 and 2 ]      H-turns
    ───────────────────────────────────────────────
    𝔼[ rounds ] = 1 + u + u²                                         H-mean

`While.most` is the limit, and both the text and the theorems read it.  After the last turn the loop ends, whatever `again` is, and the program goes on.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford

/-- `rounds ← 0; while again max most { turn; rounds ← rounds + 1 }`.  `again j` is the condition after the turn number `j`, from 0 on, about all results so far. -/
structure While where
  turn : Straight
  again : ℕ → (ℕ → Bool) → Bool
  most : ℕ

def While.program (L : While) : Deciding := .turns L.turn L.again 0 (L.most - 1)

/-- What a line says. -/
inductive LoopFact
  /-- `ℙ[ again = 1 after turns 1, …, k + 1 ] ⋈ q` -/
  | still (k : ℕ) (s : Sign) (q : Rate)
  /-- `𝔼[ rounds ] = 1 + ℙ[ again = 1 after turn 1 ] + … + ℙ[ again = 1 after turns 1, …, most − 1 ]` -/
  | split
  /-- `𝔼[ rounds ] ⋈ q` -/
  | mean (s : Sign) (q : Rate)

/-- Where the loop runs: beside which noise, on how many qubits, and from which states. -/
structure Setting where
  noise : Model
  resting : List ℕ := []
  qubits : ℕ
  start : Start

section
variable (S : Setting) (L : While) (V : Values)

/-- `ℙ[ again = 1 after turns 1, …, k + 1 ]`: the turns run one after the other, without a decision. -/
noncomputable def While.still (ψ : Clifford.State) (k : ℕ) : ℝ :=
  (Deciding.ends (L.turn.times k).tick).chance S.noise V S.resting S.qubits S.start ψ [] fun r _ => Deciding.still L.again 0 k r = true

/-- `𝔼[ rounds ]` -/
noncomputable def While.rounds (ψ : Clifford.State) : ℝ := L.program.expect S.noise V S.resting S.qubits S.start ψ L.program.counter

def LoopFact.Holds : LoopFact → Prop
  | still k s q => ∀ ψ, S.start.Of S.qubits ψ → s.Holds (L.still S V ψ k) (q.at V)
  | split => ∀ ψ, S.start.Of S.qubits ψ → L.rounds S V ψ = 1 + ∑ k ∈ Finset.range (L.most - 1), L.still S V ψ k
  | mean s q => ∀ ψ, S.start.Of S.qubits ψ → s.Holds (L.rounds S V ψ) (q.at V)
end

/-! ## The rules -/
section
variable {S : Setting} {L : While} {V : Values}

theorem Sign.Holds.add {s : Sign} {a b c d : ℝ} (h : s.Holds a b) (h' : s.Holds c d) : s.Holds (a + c) (b + d) := by
  cases s <;> simp only [Sign.Holds] at * <;> linarith
theorem Sign.Holds.trans {s : Sign} {a b c : ℝ} (h : s.Holds a b) (h' : s.Holds b c) : s.Holds a c := by
  cases s <;> simp only [Sign.Holds] at * <;> linarith

/-- **H-sum**, from the sum over the errors of the turns that run one after the other. -/
theorem H_still {k : ℕ} {s : Sign} {q : Rate} {φ : (ℕ → Bool) → List Bool → Prop} (same : ∀ r v, φ r v ↔ Deciding.still L.again 0 k r = true)
    (ends : S.noise.Ends S.resting S.qubits S.start (L.turn.times k).tick.given (L.turn.times k).tick.circuit V [] φ s (q.at V)) : (LoopFact.still k s q).Holds S L V := fun ψ hψ => by
  obtain ⟨c, hc, -, h⟩ := ends
  obtain rfl := Option.some.inj (((L.turn.times k).tick.is).symm.trans hc)
  obtain rfl : φ = fun r _ => Deciding.still L.again 0 k r = true := by funext r v; exact propext (same r v)
  rw [While.still, Deciding.chance_ends (by simp) _ []]
  exact h ψ hψ []

/-- **H-turns**: the counter is 1, and 1 more for each turn that comes after another one. -/
theorem H_split (one : L.turn.adds = 1) (right : L.program.Right S.qubits { recs := S.start.length }) : LoopFact.split.Holds S L V := fun _ hψ =>
  Deciding.H_turns one hψ.1 right

/-- **H-mean**: with a number for each of the probabilities there is one for the mean. -/
theorem H_mean {s : Sign} {q : ℕ → Rate} {r : Rate} (split : LoopFact.split.Holds S L V) (still : ∀ k < L.most - 1, (LoopFact.still k s (q k)).Holds S L V)
    (value : s.Holds (1 + ∑ k ∈ Finset.range (L.most - 1), (q k).at V) (r.at V)) : (LoopFact.mean s r).Holds S L V := fun ψ hψ => by
  have sum : ∀ m ≤ L.most - 1, s.Holds (1 + ∑ k ∈ Finset.range m, L.still S V ψ k) (1 + ∑ k ∈ Finset.range m, (q k).at V) := fun m => by
    induction m with
    | zero => intro _; cases s <;> simp [Sign.Holds]
    | succ m ih =>
      intro hm
      rw [Finset.sum_range_succ, Finset.sum_range_succ, ← add_assoc, ← add_assoc]
      exact (ih (by omega)).add (still m (by omega) ψ hψ)
  have := split ψ hψ
  show s.Holds _ _
  rw [this]
  exact (sum _ le_rfl).trans value
end

/-- **`{ start } rounds ← c ∥ noise { 𝔼[ rounds ] ⋈ q }`**: `c` is the program, and `L` is the same one with its time steps, beside its noise.
`range` says for which numbers the statement is, and the noise model has to allow them, too.  Each qubit that rests has the noise that the model
has for it. -/
structure While.Mean {n : ℕ} (c : Counted n) (S : Setting) (L : While) (range : Values → Prop) (s : Sign) (q : Values → ℝ) : Prop where
  qubits : S.qubits = n
  resting : S.resting = List.range n
  program : c.Is S.start.length L.program
  mean : ∀ V, S.noise.InRange V → range V → ∀ ψ, S.start.Of S.qubits ψ → s.Holds (L.rounds S V ψ) (q V)

theorem While.Mean.of {n : ℕ} {c : Counted n} {S : Setting} {L : While} {range : Values → Prop} {s : Sign} {q : Rate} (qubits : S.qubits = n) (resting : S.resting = List.range n) (program : c.Is S.start.length L.program)
    (last : ∀ V, S.noise.InRange V → range V → (LoopFact.mean s q).Holds S L V) : L.Mean c S range s q.at := ⟨qubits, resting, program, last⟩

end LogicalQ.Noise
