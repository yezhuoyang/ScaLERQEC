import DecoderProof.Blossom
import DecoderProof.Fewer
/-!
# Graphs whose edges all have the same weight

If every edge weighs the same, a lightest set of edges is one with the fewest edges (`Lightest.fewest`).  And if a matching graph has such weights, a set with
few edges is light and flips few detectors, so `blossom()` has an answer (`few_of_count`).  This is the case for a program where each error has the
same probability, and no two of them flip the same detectors.
-/
namespace DecoderProof
variable {G : Graph} {x : Choice} {w : Nat}

/-- Every edge weighs `w`. -/
def Graph.Uniform (G : Graph) (w : Nat) : Prop := ∀ g ∈ G, g.w = w
instance : Decidable (G.Uniform w) := inferInstanceAs (Decidable (∀ g ∈ G, g.w = w))

theorem Graph.count_next {g : Edge} : Graph.count (g :: G) x = (x 0).toNat + Graph.count G fun i => x (i + 1) := by
  unfold Graph.count
  rw [List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
  cases x 0
  · simp [Function.comp_def]
  · simp [Function.comp_def, Nat.add_comm]

theorem Graph.weight_uniform : ∀ {G : Graph} {x : Choice}, G.Uniform w → G.weight x = w * G.count x
  | [], _, _ => rfl
  | g :: G, x, all => by
    have ih := weight_uniform (G := G) (x := fun i => x (i + 1)) fun g i => all g (.tail _ i)
    rw [Graph.count_next, Graph.weight, ih, all g (.head _), Nat.mul_add]
    cases x 0 <;> simp

/-- **With equal weights, the lightest set is one with the fewest errors.** -/
theorem IR.Decoder.Lightest.fewest {W : Type} {D : IR.Decoder W} {n : Nat} (h : D.Lightest G n) (all : G.Uniform w) (pos : 0 < w) : D.Fewest G n :=
  fun s small words o a => by
    obtain ⟨y, ⟨same, least⟩, flips⟩ := h s small words o a
    refine ⟨y, same, flips, fun x hx => ?_⟩
    have := least x hx
    rw [Graph.weight_uniform all, Graph.weight_uniform all] at this
    exact Nat.le_of_mul_le_mul_left this pos

namespace IR.Named.Blossom
variable [Limits] {B : Board}

omit [Limits] in
private theorem ones_xor (a b : Nat) : ones B (a ^^^ b) ≤ ones B a + ones B b := by
  unfold ones; rw [← tot_add]
  exact tot_le_tot fun i _ => by rw [Nat.testBit_xor]; cases a.testBit i <;> cases b.testBit i <;> decide

omit [Limits] in
private theorem ones_bit (i : Nat) : ones B (2 ^ i) ≤ 1 := by
  unfold ones
  have all : ∀ n, tot n (fun v => ((2 ^ i).testBit v).toNat) ≤ if i < n then 1 else 0 := by
    intro n
    induction n with
    | zero => exact Nat.le_refl _
    | succ n ih =>
      show ((2 ^ i).testBit n).toNat + tot n _ ≤ _
      rw [Nat.testBit_two_pow]
      by_cases e : i = n
      · subst e; rw [if_neg (Nat.lt_irrefl _)] at ih; rw [if_pos (Nat.lt_succ_self _), decide_eq_true rfl]; exact Nat.add_le_add_left ih 1
      · rw [decide_eq_false e, Bool.toNat_false, Nat.zero_add]
        refine Nat.le_trans ih ?_
        by_cases l : i < n
        · rw [if_pos l, if_pos (Nat.lt_succ_of_lt l)]; exact Nat.le_refl _
        · rw [if_neg l]; exact Nat.zero_le _
  exact Nat.le_trans (all _) (by split <;> decide)

omit [Limits] in
private theorem ones_none : ones B 0 = 0 := by
  unfold ones; rw [tot_congr (g := fun _ => 0) fun i _ => by rw [Nat.zero_testBit]; rfl]; exact tot_none

omit [Limits] in
private theorem ones_flips : ∀ l : List Nat, ones B (flips l) ≤ l.length
  | [] => by rw [flips, ones_none]; exact Nat.le_refl _
  | i :: l => by
    have := ones_xor (B := B) (2 ^ i) (flips l); have := ones_bit (B := B) i; have := ones_flips l
    rw [flips, List.length_cons]; omega

omit [Limits] in
private theorem ones_syndrome : ∀ (G : Graph) (T : Choice), (∀ g ∈ G, g.D.length ≤ 2) → ones B (G.syndrome T) ≤ 2 * G.count T
  | [], _, _ => by rw [Graph.syndrome, ones_none]; exact Nat.zero_le _
  | g :: G, T, two => by
    have ih := ones_syndrome G (fun i => T (i + 1)) fun g i => two g (.tail _ i)
    have := Nat.le_trans (ones_flips (B := B) g.D) (two g (.head _))
    rw [Graph.syndrome, Graph.count_next]
    refine Nat.le_trans (ones_xor _ _) ?_
    cases T 0
    · rw [if_neg (by decide), ones_none, Bool.toNat_false]; omega
    · rw [if_pos rfl, Bool.toNat_true]; show ones B (flips g.D) + _ ≤ _; omega

/-- **With equal weights, `blossom()` has an answer after few errors.** -/
theorem few_of_count {k : Nat} (two : (B.graph.all fun g => decide (g.D.length ≤ 2)) = true) (all : B.graph.Uniform w) (many : 2 * k ≤ cap)
    (light : w * k < long) {T : Choice} (h : B.graph.count T ≤ k) : Few B T := by
  have := ones_syndrome (B := B) B.graph T fun g i => of_decide_eq_true (List.all_eq_true.1 two g i)
  have le := Nat.mul_le_mul_left w h
  exact ⟨by omega, by rw [Graph.weight_uniform all]; omega⟩

end IR.Named.Blossom
end DecoderProof
