import LerProof.HalvesAbove
/-!
# A decoder that breaks ties by majority exists

The specification `Majority G D` of `HalvesAbove` asks that the answer `D s` has at least as many lightest explanations as
any other answer.  Explanations count as different if they differ in a symptom of the graph, so a syndrome has only finitely
many of them, and an answer with the most lightest explanations exists.  This file proves `∃ D, Majority G D`, so that the
theorems for such decoders (`Halves.ler_le_majority`, `name.majority`, `name.intervalMajority`) are about something.  The
decoder is not computed here: for small graphs `scalerqec.certify.classes.majority_decoder` enumerates the explanations.
-/
namespace LerProof
open DecoderProof

namespace Halves

/-- The values of a choice at the marks below `n`. -/
private def bits (n : Nat) (x : Choice) : List Bool := (List.range n).map x

/-- All lists of `n` truth values. -/
private def allBits : Nat → List (List Bool)
  | 0 => [[]]
  | n + 1 => (allBits n).flatMap fun l => [l ++ [false], l ++ [true]]

private theorem mem_allBits (n : Nat) (x : Choice) : bits n x ∈ allBits n := by
  induction n with
  | zero => simp [bits, allBits]
  | succ n ih =>
    rw [allBits, List.mem_flatMap]
    refine ⟨bits n x, ih, ?_⟩
    simp only [bits, List.range_succ, List.map_append, List.map_cons, List.map_nil]
    cases x n <;> simp

private theorem bits_ne {n : Nat} {x y : Choice} (h : ∃ i < n, x i ≠ y i) : bits n x ≠ bits n y := by
  obtain ⟨i, hi, ne⟩ := h
  intro e
  have := congrArg (fun l => l[i]?) e
  simp [bits, hi] at this
  exact ne this

/-- A list without repetitions is at most as long as a list that has all its members. -/
private theorem length_le_of_nodup {α : Type} [DecidableEq α] :
    ∀ (all l : List α), l.Nodup → (∀ a ∈ l, a ∈ all) → l.length ≤ all.length
  | [], l, _, sub => by
    cases l with
    | nil => exact Nat.le_refl _
    | cons a l => exact absurd (sub a List.mem_cons_self) List.not_mem_nil
  | b :: all, l, nodup, sub => by
    have rest := length_le_of_nodup all (l.erase b) (nodup.erase b) fun a ha => by
      have both := (List.Nodup.mem_erase_iff nodup).1 ha
      cases List.mem_cons.1 (sub a both.2) with
      | inl e => exact absurd e both.1
      | inr h => exact h
    have : l.length ≤ (l.erase b).length + 1 := by
      rw [List.length_erase]
      split <;> omega
    rw [List.length_cons]
    omega

/-- Choices that differ in the marks below `n`: there are at most `2 ^ n` of them (here: as many as `allBits n` has). -/
private theorem length_le {n : Nat} {l : List Choice} (h : l.Pairwise fun x y => ∃ i < n, x i ≠ y i) :
    l.length ≤ (allBits n).length := by
  have nodup : (l.map (bits n)).Nodup := List.pairwise_map.2 (h.imp bits_ne)
  have := length_le_of_nodup (allBits n) (l.map (bits n)) nodup fun a ha => by
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
    exact mem_allBits n x
  rwa [List.length_map] at this

/-- A bounded set of numbers with a member has a largest member. -/
private theorem exists_largest {Q : Nat → Prop} (B : Nat) (bound : ∀ k, Q k → k ≤ B) (some : Q 0) :
    ∃ m, Q m ∧ ∀ k, Q k → k ≤ m := by
  induction B with
  | zero => exact ⟨0, some, bound⟩
  | succ B ih =>
    by_cases top : Q (B + 1)
    · exact ⟨B + 1, top, bound⟩
    · refine ih fun k hk => ?_
      have := bound k hk
      by_cases e : k = B + 1
      · exact absurd (e ▸ hk) top
      · omega

end Halves

/-- **Some decoder breaks ties by majority**: for each syndrome take an answer with the most lightest explanations. -/
theorem exists_majority (G : Graph) : ∃ D : Nat → Nat, Majority G D := by
  have good : ∀ s, ∃ o, ∃ l' : List Choice, l'.Pairwise (fun x y => ∃ i < G.length, x i ≠ y i) ∧
      (∀ x ∈ l', G.Best s x ∧ G.observables x = o) ∧
      ∀ (o' : Nat) (l : List Choice), l.Pairwise (fun x y => ∃ i < G.length, x i ≠ y i) →
        (∀ x ∈ l, G.Best s x ∧ G.observables x = o') → l.length ≤ l'.length := by
    intro s
    obtain ⟨m, ⟨o, l', pw, all, len⟩, most⟩ := Halves.exists_largest
      (Q := fun k => ∃ o, ∃ l : List Choice, l.Pairwise (fun x y => ∃ i < G.length, x i ≠ y i) ∧
        (∀ x ∈ l, G.Best s x ∧ G.observables x = o) ∧ l.length = k)
      (Halves.allBits G.length).length (fun k ⟨_, l, pw, _, len⟩ => len ▸ Halves.length_le pw)
      ⟨0, [], .nil, nofun, rfl⟩
    exact ⟨o, l', pw, all, fun o' l pw' all' => len ▸ most _ ⟨o', l, pw', all', rfl⟩⟩
  refine ⟨fun s => Classical.choose (good s), fun s _ o l pw all => ?_⟩
  have ⟨l', pw', all', most⟩ := Classical.choose_spec (good s)
  exact ⟨l', pw', all', most o l pw all⟩

end LerProof
