import DecoderProof.Answered
import DecoderProof.Below
/-!
# As few edges as possible

A decoder that finds a set `C` with the syndrome and with the fewest edges: `Decoder.Fewest`.  What does it say about the errors `T` that have happened?
Both sets have the same syndrome, so `z = T ⊕ C` flips no detector, and the answer is `L(T) ⊕ L(z)`.  `C` has at most as many edges as `T`.  So at least
half of the edges of `z` are in `T`, and `z` has at most twice as many edges as `T` (`Fewest.half`).  This is about the graph alone: a set `z` with
`L(z) ≠ 0` that flips no detector, and half of it has happened.
-/
namespace DecoderProof
variable {G : Graph} {x y : Choice}

private theorem filter_next {f : Choice} {i : Nat} {l : List Nat} : ((i :: l).filter f).length = (f i).toNat + (l.filter f).length := by
  cases h : f i <;> simp [h, Nat.add_comm]

private theorem parts (l : List Nat) : (l.filter fun i => x i ^^ y i).length + (l.filter x).length = (l.filter y).length + 2 * (l.filter fun i => (x i ^^ y i) && x i).length ∧
    (l.filter fun i => x i ^^ y i).length ≤ (l.filter x).length + (l.filter y).length := by
  induction l with
  | nil => exact ⟨rfl, Nat.le_refl _⟩
  | cons i l ih =>
    simp only [filter_next]
    have : (x i ^^ y i).toNat + (x i).toNat = (y i).toNat + 2 * ((x i ^^ y i) && x i).toNat ∧ (x i ^^ y i).toNat ≤ (x i).toNat + (y i).toNat := by
      cases x i <;> cases y i <;> decide
    omega

namespace IR.Decoder
variable {W : Type} {D : Decoder W} {n : Nat}

/-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }`. -/
def Fewest (D : Decoder W) (G : Graph) (n : Nat) : Prop :=
  D.Every n fun s o => ∃ y, G.syndrome y = s ∧ G.observables y = o ∧ ∀ x, G.syndrome x = s → G.count y ≤ G.count x

theorem Fewest.explains (h : D.Fewest G n) : D.Explains G n := fun s small words o a => by
  obtain ⟨y, same, flips, _⟩ := h s small words o a
  exact ⟨y, same, flips⟩

/-- **Each answer is what `x` flips, and what a set `z` flips that is no error for any detector.  At least half of `z` is in `x`**, and `z` has at most
twice as many edges as `x`. -/
theorem Fewest.half (h : D.Fewest G n) (small : G.syndrome x < 2 ^ n) {words : W} {o : Nat} (a : D.Answers (G.syndrome x) words o) :
    ∃ z, G.syndrome z = 0 ∧ o = G.observables x ^^^ G.observables z ∧ G.count z ≤ 2 * (G.count fun i => z i && x i) ∧ G.count z ≤ 2 * G.count x := by
  obtain ⟨y, same, rfl, few⟩ := h _ small words o a
  have le := few x rfl
  have := parts (x := x) (y := y) (List.range G.length)
  have most : G.count (fun i => x i ^^ y i) ≤ 2 * (G.count fun i => (x i ^^ y i) && x i) := by unfold Graph.count at *; omega
  have size : G.count (fun i => x i ^^ y i) ≤ 2 * G.count x := by unfold Graph.count at *; omega
  exact ⟨fun i => x i ^^ y i, by rw [Graph.syndrome_xor, same, Nat.xor_self], by rw [Graph.observables_xor, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor], most, size⟩

end IR.Decoder
end DecoderProof
