import DecoderProof.Fewer
/-!
# The first of the smallest sets

Several sets with the same syndrome can have the fewest edges.  Then `Fewest` does not say which one a decoder returns.  A search has an order: it takes the first
detector that is still lit, and tries the edges there in the order of their numbers.  So of two sets with the same syndrome one comes first (`Graph.Before`, `C ≼ T`):

* take the first detector that is lit, and in each of the two sets the edge there with the smallest number;
* if these are two edges, then the set with the smaller number comes first;
* if they are the same edge, take it out of both sets, and compare what is left in the same way.

Only one of two sets can be before the other (`Graph.Before.one`).  So "the first smallest set" is one set, and `First` says what each answer is (`First.answer`).
-/
namespace DecoderProof
variable {G : Graph} {C T : Choice} {a b d d' s : Nat}

private theorem pick_same : ∀ {l : List Nat} {x y : Choice}, (∀ i, i < l.length → x i = y i) → pick l x = pick l y
  | [], _, _, _ => rfl
  | _ :: l, _, _, h => by
    rw [pick, pick, h 0 (Nat.succ_pos _), pick_same fun i hi => h (i + 1) (Nat.succ_lt_succ hi)]

/-- The detectors of the edge `i`. -/
def Graph.ends (G : Graph) (i : Nat) : List Nat := (G[i]?.map Edge.D).getD []

/-- `d` is the first detector that is lit in `s`, and `a` is the edge of `C` at `d` with the smallest number. -/
structure Graph.Takes (G : Graph) (s : Nat) (C : Choice) (d a : Nat) : Prop where
  lit : s.testBit d = true
  first : ∀ i, i < d → s.testBit i = false
  there : C a = true ∧ d ∈ G.ends a
  least : ∀ i, C i = true → d ∈ G.ends i → a ≤ i

/-- **`C ≼ T`**: the set `C` comes before `T` in the order of a search for `s`, or it is the same set. -/
inductive Graph.Before (G : Graph) : Nat → Choice → Choice → Prop
  | same {s : Nat} {C T : Choice} : (∀ i, i < G.length → C i = T i) → G.Before s C T
  | less {s : Nat} {C T : Choice} {d a b : Nat} : G.Takes s C d a → G.Takes s T d b → a < b → G.Before s C T
  | next {s : Nat} {C T : Choice} {d a : Nat} : G.Takes s C d a → G.Takes s T d a → G.Before (s ^^^ flips (G.ends a)) (put C a false) (put T a false) → G.Before s C T

theorem Graph.Takes.unique (one : G.Takes s C d a) (two : G.Takes s C d' b) : a = b := by
  obtain rfl : d = d' := by
    rcases Nat.lt_trichotomy d d' with l | l | l
    · have := two.first _ l; rw [one.lit] at this; cases this
    · exact l
    · have := one.first _ l; rw [two.lit] at this; cases this
  exact Nat.le_antisymm (one.least b two.there.1 two.there.2) (two.least a one.there.1 one.there.2)

/-- **Only one of two sets is before the other**, or they are the same set. -/
theorem Graph.Before.one (one : G.Before s C T) (two : G.Before s T C) : ∀ i, i < G.length → C i = T i := by
  induction one with
  | same is => exact is
  | less c t lt =>
    cases two with
    | same is => exact fun i hi => (is i hi).symm
    | less t' c' lt' => have := c.unique c'; have := t.unique t'; omega
    | next t' c' _ => have := c.unique c'; have := t.unique t'; omega
  | next c t _ ih =>
    cases two with
    | same is => exact fun i hi => (is i hi).symm
    | less t' c' lt' => have := c.unique c'; have := t.unique t'; omega
    | next t' c' two =>
      cases c.unique c'
      intro i hi
      have now := ih two i hi
      unfold put at now
      split at now
      · next is => rw [is, c.there.1, t.there.1]
      · exact now

namespace IR.Decoder
variable {W : Type} {D : Decoder W} {n : Nat}

/-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) }`. -/
def First (D : Decoder W) (G : Graph) (n : Nat) : Prop :=
  D.Every n fun s o => ∃ C, G.syndrome C = s ∧ G.observables C = o ∧ ∀ T, G.syndrome T = s → G.count C < G.count T ∨ G.count C = G.count T ∧ G.Before s C T

theorem First.fewest (h : D.First G n) : D.Fewest G n := fun s small words o a => by
  obtain ⟨C, same, flips, first⟩ := h s small words o a
  exact ⟨C, same, flips, fun T is => (first T is).elim Nat.le_of_lt fun is => Nat.le_of_eq is.1⟩

/-- **What each answer is**: if `C` is the first smallest set with its syndrome, then the answer is what `C` flips. -/
theorem First.answer (h : D.First G n) (small : G.syndrome C < 2 ^ n)
    (first : ∀ T, G.syndrome T = G.syndrome C → G.count C < G.count T ∨ G.count C = G.count T ∧ G.Before (G.syndrome C) C T)
    {words : W} {o : Nat} (a : D.Answers (G.syndrome C) words o) : o = G.observables C := by
  obtain ⟨C', same, rfl, first'⟩ := h _ small words o a
  have is : ∀ i, i < G.length → C' i = C i := by
    rcases first C' same with lt | ⟨eq, one⟩ <;> rcases first' C rfl with lt' | ⟨eq', two⟩
    all_goals first | omega | exact two.one one
  rw [Graph.observables_eq, Graph.observables_eq]
  exact pick_same fun i hi => is i (by rwa [List.length_map] at hi)

end IR.Decoder
end DecoderProof
