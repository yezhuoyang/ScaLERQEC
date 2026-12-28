import DecoderProof.Promises
/-!
# A lightest correction is right below half of the distance

So `lightest` says more than that an answer is a lightest one: for errors that weigh less than half of the distance it is right
(`Decoder.Lightest.right`).  That there is an answer is not said, and a program that checks a proposal has none if the proposal is wrong.
-/
namespace DecoderProof
variable {G : Graph} {x y : Choice}

private theorem one_xor {a b : Bool} {n s t : Nat} :
    (if (a ^^ b) = true then n else 0) ^^^ (s ^^^ t) = ((if a = true then n else 0) ^^^ s) ^^^ ((if b = true then n else 0) ^^^ t) := by
  have swap : n ^^^ (s ^^^ t) = s ^^^ (n ^^^ t) := by rw [← Nat.xor_assoc, Nat.xor_comm n s, Nat.xor_assoc]
  have twice : n ^^^ (n ^^^ (s ^^^ t)) = s ^^^ t := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  cases a <;> cases b <;> simp [Nat.xor_assoc, ← swap, twice]

private theorem one_sum {a b : Bool} {n s t u : Nat} (h : u ≤ s + t) :
    (if (a ^^ b) = true then n else 0) + u ≤ ((if a = true then n else 0) + s) + ((if b = true then n else 0) + t) := by
  cases a <;> cases b <;> simp <;> omega

theorem Graph.syndrome_xor : G.syndrome (fun e => x e ^^ y e) = G.syndrome x ^^^ G.syndrome y := by
  induction G generalizing x y with
  | nil => exact (Nat.xor_self 0).symm
  | cons g G ih => simp only [Graph.syndrome, ih (x := fun i => x (i + 1)) (y := fun i => y (i + 1)), one_xor]

theorem Graph.observables_xor : G.observables (fun e => x e ^^ y e) = G.observables x ^^^ G.observables y := by
  induction G generalizing x y with
  | nil => exact (Nat.xor_self 0).symm
  | cons g G ih => simp only [Graph.observables, ih (x := fun i => x (i + 1)) (y := fun i => y (i + 1)), one_xor]

theorem Graph.weight_xor : G.weight (fun e => x e ^^ y e) ≤ G.weight x + G.weight y := by
  induction G generalizing x y with
  | nil => exact Nat.le_refl _
  | cons g G ih => exact one_sum ih

/-- **If a decoder promises `lightest`, each of its answers is right for errors `x` that weigh less than half of the distance.** -/
theorem IR.Decoder.Lightest.right {W : Type} {D : IR.Decoder W} {n : Nat} (h : D.Lightest G n) (small : G.syndrome x < 2 ^ n)
    (far : G.BelowDistance (2 * G.weight x)) {words : W} {o : Nat} (a : D.Answers (G.syndrome x) words o) : o = G.observables x := by
  obtain ⟨y, ⟨same, least⟩, rfl⟩ := h _ small words o a
  refine Classical.byContradiction fun no => ?_
  have light := least x rfl
  have := far (fun e => y e ^^ x e) (by rw [Graph.syndrome_xor, same, Nat.xor_self])
    fun z => no (by
      have := congrArg (· ^^^ G.observables x) (Graph.observables_xor.symm.trans z)
      simpa only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.zero_xor] using this)
  have := Graph.weight_xor (G := G) (x := y) (y := x)
  omega

end DecoderProof
