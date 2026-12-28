import DecoderProof.Answered
/-!
# The heaviest edge of a correction is as light as possible

A decoder that takes the edges in order of their weight, and solves for the syndrome with the first ones that suffice, does not give a lightest
correction.  But no edge `e` of its correction is heavier than all edges of any other set `T` with this syndrome: `weight(e) ≤ weight(i)` for
some `i ∈ T`.  This is `Decoder.Lowest`, for any number at each edge, which may depend on the syndrome.

So the answer is what `T` flips, if no set of edges that are not heavier than the heaviest one of `T` flips an observable and no detector
(`Graph.Covers`, `Decoder.Lowest.right`).  This is a fact about the graph and `T` alone.
-/
namespace DecoderProof
variable {G : Graph} {w : Nat → Nat} {x y : Choice}

/-- No edge of `y` is heavier than all edges of `x`. -/
def Graph.Under (G : Graph) (w : Nat → Nat) (x y : Choice) : Prop := ∀ e, e < G.length → y e = true → ∃ i, i < G.length ∧ x i = true ∧ w e ≤ w i

/-- No set under `x` flips an observable and no detector. -/
def Graph.Covers (G : Graph) (w : Nat → Nat) (x : Choice) : Prop := ∀ z, G.syndrome z = 0 → G.Under w x z → G.observables z = 0

namespace IR.Decoder
variable {W : Type} {D : Decoder W} {n : Nat} {v : Nat → Nat → Nat} {P : Choice → Prop}

/-- **Each answer belongs to a correction with the syndrome, and this correction is under every set with the syndrome.** -/
def Lowest (D : Decoder W) (G : Graph) (n : Nat) (v : Nat → Nat → Nat) : Prop :=
  D.Every n fun s o => ∃ y, G.syndrome y = s ∧ G.observables y = o ∧ ∀ x, G.syndrome x = s → G.Under (v s) x y

theorem Lowest.explains (h : D.Lowest G n v) : D.Explains G n := fun s small words o a => by
  obtain ⟨y, same, flips, _⟩ := h s small words o a
  exact ⟨y, same, flips⟩

/-- **The answer is what `x` flips**, if no set under `x` flips an observable silently. -/
theorem Lowest.right (h : D.Lowest G n v) (small : G.syndrome x < 2 ^ n) (covers : G.Covers (v (G.syndrome x)) x) {words : W} {o : Nat}
    (a : D.Answers (G.syndrome x) words o) : o = G.observables x := by
  obtain ⟨y, same, rfl, under⟩ := h _ small words o a
  have := covers (fun e => y e ^^ x e) (by rw [Graph.syndrome_xor, same, Nat.xor_self]) fun e he one => by
    cases hx : x e with
    | true => exact ⟨e, he, hx, Nat.le_refl _⟩
    | false => exact under x rfl e he (by simpa only [hx, Bool.xor_false] using one)
  have := congrArg (· ^^^ G.observables x) (Graph.observables_xor.symm.trans this)
  simpa only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.zero_xor] using this

/-- **There is an answer, and it is what the edges flip**, for all sets of edges that are covered. -/
theorem Answered.covered (h : D.Answered G P) (low : D.Lowest G n v) (small : ∀ x, G.syndrome x < 2 ^ n)
    (covers : ∀ x, P x → G.Covers (v (G.syndrome x)) x) : D.Right G P := fun x few words => by
  obtain ⟨o, a⟩ := h x few words
  exact low.right (small x) (covers x few) a ▸ a

end IR.Decoder
end DecoderProof
