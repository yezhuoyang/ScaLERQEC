import LerProof.Chain
/-!
# Distance certificates

`D h b` is the distance from `h` to `b` along walks that meet the boundary only at their ends.  It is certified without
running a shortest-path algorithm: no edge shortens a distance (`step`), and each distance is reached through some last
edge (`reach`).  A walk can only leave the near side at its start, so a last edge from there counts for `h = near`
alone.
-/
namespace LerProof
open DecoderProof

structure Dist (N : Net) (D : Nat → Nat → Nat) : Prop where
  refl : ∀ h ≤ N.near, D h h = 0
  step : ∀ d, N.Uses d → ∀ h ≤ N.near, h ≠ N.far → D h d.b ≤ D h d.a + N.w d.i
  reach : ∀ h b, h ≤ N.near → h ≠ N.far → b ≤ N.far → b ≠ h →
    ∃ d, N.Uses d ∧ d.b = b ∧ (d.a = N.near → h = N.near) ∧ D h d.a + N.w d.i ≤ D h b

/-- Distance from a node to the nearer side of the boundary. -/
def edgeOf (N : Net) (D : Nat → Nat → Nat) (a : Nat) : Nat :=
  if a < N.n then min (D a N.far) (D N.near a) else 0

/-- Lower bound on a gap, rounded down. -/
def gapOf (N : Net) (D : Nat → Nat → Nat) (δ h a : Nat) : Nat :=
  if h = N.far then 0 else D h a / δ

/-- Upper bound on what a run saves, rounded up: go directly, or through the boundary. -/
def gainOf (N : Net) (D : Nat → Nat → Nat) (δ a c : Nat) : Nat :=
  let around := edgeOf N D a + edgeOf N D c
  ((if a < N.n ∧ c < N.n then min (D a c) around else around) + (δ - 1)) / δ

namespace Dist
variable {N : Net} {D : Nat → Nat → Nat}

/-- No walk is shorter than the distance. -/
private theorem le_len (hD : Dist N D) {h : Nat} (hh : h ≤ N.near) (hf : h ≠ N.far) {T : List Dart} {a b : Nat}
    (hT : N.Walk a T b) : D h b ≤ D h a + N.len (Net.edges T) := by
  induction T generalizing a with
  | nil => cases hT; exact Nat.le_add_right _ _
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have := hD.step d hd h hh hf
    have := ih hT
    simp only [Net.edges, List.map_cons, Net.len] at *
    omega

/-- Some correction for the detectors in `P` weighs at most `w`. -/
private def Fixes (N : Net) (P : Nat → Bool) (w : Nat) : Prop :=
  ∃ l, (∀ i ∈ l, i < N.m) ∧ (∀ b < N.n, N.bd l b = P b) ∧ N.len l ≤ w

private theorem Fixes.weaken {P Q : Nat → Bool} {v w : Nat} (h : Fixes N P v) (hP : ∀ b < N.n, P b = Q b)
    (hw : v ≤ w) : Fixes N Q w := by
  obtain ⟨l, h₁, h₂, h₃⟩ := h
  exact ⟨l, h₁, fun b hb => (h₂ b hb).trans (hP b hb), Nat.le_trans h₃ hw⟩

/-- Corrections add. -/
private theorem Fixes.both {P Q : Nat → Bool} {v w : Nat} (h : Fixes N P v) (h' : Fixes N Q w) :
    Fixes N (fun b => P b ^^ Q b) (v + w) := by
  obtain ⟨l, h₁, h₂, h₃⟩ := h
  obtain ⟨k, k₁, k₂, k₃⟩ := h'
  have bd : ∀ l b, N.bd (l ++ k) b = (N.bd l b ^^ N.bd k b) := by
    intro l b; induction l with
    | nil => simp [Net.bd]
    | cons i l ih => simp only [List.cons_append, Net.bd, ih, Bool.xor_assoc]
  have len : ∀ l, N.len (l ++ k) = N.len l + N.len k := by
    intro l; induction l with
    | nil => simp [Net.len]
    | cons i l ih => simp only [List.cons_append, Net.len, ih, Nat.add_assoc]
  exact ⟨l ++ k, fun i hi => (List.mem_append.1 hi).elim (h₁ i) (k₁ i), fun b hb => by rw [bd, h₂ b hb, k₂ b hb],
    len l ▸ Nat.add_le_add h₃ k₃⟩

/-- Distances are attained by corrections. -/
private theorem fixes (hN : N.Ok) (hD : Dist N D) {h b : Nat} (hh : h ≤ N.near) (hf : h ≠ N.far)
    (hb : b ≤ N.far ∨ b = h) : Fixes N (fun c => (h == c) ^^ (b == c)) (D h b) := by
  by_cases e : b = h
  · exact ⟨[], by simp, fun c _ => by simp [Net.bd, e], Nat.zero_le _⟩
  obtain ⟨d, hd, rfl, hn, hle⟩ := hD.reach h b hh hf (by omega) e
  have pos := hN.pos d.i hd.1
  have sides : N.near = N.far + 1 := rfl
  have ha : d.a ≤ N.near := by
    rcases hd.2.1 with a | a <;> rw [← a.1]
    · exact hN.u_le d.i hd.1
    · exact hN.v_le d.i hd.1
  obtain ⟨l, h₁, h₂, h₃⟩ := fixes hN hD hh hf (b := d.a) (by omega)
  refine ⟨d.i :: l, by simpa using ⟨hd.1, h₁⟩, fun c hc => ?_, by simp only [Net.len]; omega⟩
  rw [Net.bd, h₂ c hc]
  rcases hd.2.1 with ⟨a, b⟩ | ⟨a, b⟩ <;> grind [Net.inc]
termination_by D h b

/-- A single detector can be joined to the nearer side of the boundary. -/
private theorem fixes_edge (hN : N.Ok) (hD : Dist N D) (a : Nat) : Fixes N (a == ·) (edgeOf N D a) := by
  have sides : N.far = N.n ∧ N.near = N.n + 1 := ⟨rfl, rfl⟩
  unfold edgeOf
  split
  · have h₁ := (fixes hN hD (h := a) (b := N.far) (by omega) (by omega) (by omega)).weaken (Q := (a == ·))
      (fun b hb => by rw [beq_eq_false_iff_ne.2 (show N.far ≠ b by omega), Bool.xor_false]) (Nat.le_refl _)
    have h₂ := (fixes hN hD (h := N.near) (b := a) (by omega) (by omega) (by omega)).weaken (Q := (a == ·))
      (fun b hb => by rw [beq_eq_false_iff_ne.2 (show N.near ≠ b by omega), Bool.false_xor]) (Nat.le_refl _)
    rw [Nat.min_def]; split <;> assumption
  · exact ⟨[], by simp, fun b hb => by simp [Net.bd]; omega, Nat.le_refl _⟩

private theorem round_up {δ : Nat} (hδ : 0 < δ) (x : Nat) : x ≤ δ * ((x + (δ - 1)) / δ) := by
  have := Nat.lt_mul_div_succ (x + (δ - 1)) hδ
  rw [Nat.mul_succ] at this; omega

/-- A run can be replaced by a correction that weighs no more than its gain. -/
private theorem fixes_run (hN : N.Ok) (hD : Dist N D) {δ : Nat} (hδ : 0 < δ) (a c : Nat) :
    Fixes N (fun b => (a == b) ^^ (c == b)) (δ * gainOf N D δ a c) := by
  have sides : N.far = N.n ∧ N.near = N.n + 1 := ⟨rfl, rfl⟩
  have around := (fixes_edge hN hD a).both (fixes_edge hN hD c)
  refine Fixes.weaken ?_ (fun _ _ => rfl) (round_up hδ _)
  split
  · have direct := fixes hN hD (h := a) (b := c) (by omega) (by omega) (by omega)
    rw [Nat.min_def]; split <;> assumption
  · exact around

end Dist

/-- Certified distances give the table that the chain search needs. -/
theorem Dist.table {N : Net} (hN : N.Ok) {D : Nat → Nat → Nat} (h : Dist N D) {δ : Nat} (hδ : 0 < δ) (κ : Nat)
    (gap gain : Nat → Nat → Nat) (h₁ : ∀ a b, gap a b ≤ gapOf N D δ a b) (h₂ : ∀ a b, gainOf N D δ a b ≤ gain a b) :
    Table N δ κ gap gain (fun a => (edgeOf N D a + κ) / δ) (fun a => (edgeOf N D a + (δ - 1)) / δ) := by
  refine ⟨hδ, fun s T a hs hT => ?_, fun a c _ _ =>
    (h.fixes_run hN hδ a c).weaken (fun _ _ => rfl) (Nat.mul_le_mul_left δ (h₂ a c)), fun a _ => ?_⟩
  · refine Nat.le_trans (Nat.mul_le_mul_left δ (h₁ s a)) ?_
    unfold gapOf
    split
    · exact Nat.zero_le _
    · rename_i hf
      have := h.le_len hs hf hT
      rw [h.refl s hs, Nat.zero_add] at this
      exact Nat.le_trans (Nat.mul_div_le _ _) this
  · obtain ⟨l, h₁, h₂, h₃⟩ := h.fixes_edge hN a
    exact ⟨l, h₁, h₂, Nat.le_trans h₃ (round_up hδ _),
      Nat.lt_of_le_of_lt (Nat.add_le_add_right h₃ κ) (Nat.lt_mul_div_succ _ hδ)⟩

end LerProof
