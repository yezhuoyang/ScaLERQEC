import LerProof.DerivesCircuit
/-!
Three qubits, each with a bit flip with the probability 1/10, and then all of them are measured.  Detector 0 compares the qubits 0 and 1, detector 1
the qubits 1 and 2, and the observable is qubit 0.
-/
open LerProof DecoderProof

def rep3 : Circuit where
  den := 10
  ops := [.flipX 1 0, .flipX 1 1, .flipX 1 2, .M 0 0, .M 1 1, .M 2 2]
  detectors := [[0, 1], [1, 2]]
  observables := [[0]]

theorem proper : rep3.Proper := Circuit.proper_of_all (by decide +kernel)

/-- The law of the three independent flips. -/
theorem law (g : Nat → Nat → Rat) : rep3.expect g =
    729 / 1000 * g 0 0 + 81 / 1000 * (g 1 1 + g 3 0 + g 2 0) + 9 / 1000 * (g 2 1 + g 3 1 + g 1 0) + 1 / 1000 * g 0 1 := by
  simp [Circuit.expect, rep3, outcome, oneOf, Op.flipX, Op.spread, PauliFrame.hit, PauliFrame.none, invert, parities]
  grind

abbrev X := rep3.withNoise proper
abbrev Y := rep3.law proper

/-- **A lower end for every decoder**: a set of errors and its opposite have the same syndrome. -/
theorem every (D : Nat → Option Nat) : Derives D X X.noneOrOther .ge (28 / 1000) := by
  refine .noise (B := fun _ l c => c ≠ some l) (rep3.withNoise_same proper) ?_
  let pairs : List (Rat × Nat × Nat × Nat) := [(1 / 1000, 0, 0, 1), (9 / 1000, 1, 1, 0), (9 / 1000, 3, 0, 1), (9 / 1000, 2, 0, 1)]
  have sum : 28 / 1000 ≤ rsum pairs fun a => a.1 * 1 := by decide +kernel
  exact .lower (by simp) (fun _ _ => id) (.pairs (.ofList pairs (·.1) (fun a => (a.2.1, a.2.2.1)) (fun a => (a.2.1, a.2.2.2))
    (by decide +kernel) (fun a ha => Y.twin_of rfl (by revert a; decide +kernel)) fun f pos => by
      show _ ≤ rep3.expect fun s l => f (s, l)
      rw [law]; simp only [pairs, rsum_cons, rsum_nil]
      have := pos (0, 0); have := pos (1, 1); have := pos (3, 0); have := pos (2, 0)
      grind)) sum

/-- The matching graph: one edge for each qubit. -/
def graph : Graph := [⟨1, [0], [0]⟩, ⟨1, [0, 1], []⟩, ⟨1, [1], []⟩]

/-- `T` has at most one flip: these are the syndrome and the observable of such a `T`. -/
def few (T : Nat × Nat) : Prop := T = (0, 0) ∨ T = (1, 1) ∨ T = (3, 0) ∨ T = (2, 0)

/-- A lightest set of edges for the syndrome of `T` flips what `T` flips, if `T` has at most one flip. -/
theorem answer {T : Nat × Nat} (h : few T) {x : Choice} (best : graph.Best T.1 x) : graph.observables x = T.2 := by
  obtain ⟨same, least⟩ := best
  let syndrome (a b c : Bool) : Nat := (if a then 1 else 0) ^^^ ((if b then 3 else 0) ^^^ ((if c then 2 else 0) ^^^ 0))
  let weight (a b c : Bool) : Nat := (if a then 1 else 0) + ((if b then 1 else 0) + ((if c then 1 else 0) + 0))
  let observable (a b c : Bool) : Nat := (if a then 1 else 0) ^^^ ((if b then 0 else 0) ^^^ ((if c then 0 else 0) ^^^ 0))
  rcases h with rfl | rfl | rfl | rfl
  · exact (by decide : ∀ a b c, syndrome a b c = 0 → weight a b c ≤ 0 → observable a b c = 0) (x 0) (x 1) (x 2) same (least (fun _ => false) rfl)
  · exact (by decide : ∀ a b c, syndrome a b c = 1 → weight a b c ≤ 1 → observable a b c = 1) (x 0) (x 1) (x 2) same (least (fun j => j == 0) rfl)
  · exact (by decide : ∀ a b c, syndrome a b c = 3 → weight a b c ≤ 1 → observable a b c = 0) (x 0) (x 1) (x 2) same (least (fun j => j == 1) rfl)
  · exact (by decide : ∀ a b c, syndrome a b c = 2 → weight a b c ≤ 1 → observable a b c = 0) (x 0) (x 1) (x 2) same (least (fun j => j == 2) rfl)

theorem ready : Checker.ready graph 2 100 = true := by decide +kernel

/-- **An upper end for `matching`**: if it answers, then not with another observable than that of `T`, unless `T` has two flips or more.  Nothing
is known about `propose`. -/
theorem matching_end (propose : Nat → List Nat) :
    Derives (matching graph 2 100 propose) X X.otherAnswer .le (28 / 1000) := by
  refine .noise (B := fun _ l c => c ≠ none ∧ c ≠ some l) (rep3.withNoise_same proper) ?_
  refine .promise_spec (A := few) (matching_computes graph 2 100 propose) (matching_spec ready) (fun T h => ?_) (fun T h c says no => ?_) (.upper (s := .eq) (by simp) (fun _ _ => id) (.sum _) ?_)
  · show T.1 < 2 ^ 2
    rcases h with rfl | rfl | rfl | rfl <;> decide
  · obtain none | ⟨x, best, rfl⟩ := says
    · exact no.1 none
    · exact no.2 (congrArg some (answer h best))
  · show rep3.expect (fun s l => ind (¬ few (s, l))) ≤ _
    rw [law]
    have yes {T : Nat × Nat} (h : few T) : ind (¬ few T) = 0 := ind_false (not_not_intro h)
    have a := ind_le_one (¬ few (2, 1)); have b := ind_le_one (¬ few (3, 1)); have c := ind_le_one (¬ few (1, 0)); have d := ind_le_one (¬ few (0, 1))
    rw [yes (.inl rfl), yes (.inr (.inl rfl)), yes (.inr (.inr (.inl rfl))), yes (.inr (.inr (.inr rfl)))]
    grind

/-- What both say about the circuit. -/
theorem both (propose : Nat → List Nat) :
    rep3.otherAnswer (matching graph 2 100 propose) ≤ 28 / 1000 ∧ ∀ D, 28 / 1000 ≤ rep3.noneOrOther D :=
  ⟨(matching_end propose).otherAnswer, fun D => (every D).noneOrOther⟩

#print axioms both
