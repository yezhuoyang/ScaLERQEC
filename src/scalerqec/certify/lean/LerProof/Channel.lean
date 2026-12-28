import LerProof.Price
/-!
# Faults that exclude each other

A noisy operation of a circuit causes at most one of several faults, so the edges of the matching graph that it flips are
not independent.  The chain argument does not need independence.  It only needs that a set of different edges is hit with
at most the product of their prices, and this holds for exclusive faults as well (`hit_le`), with the plain sum of the
fault probabilities as the price of an edge.
-/
namespace LerProof
open DecoderProof

/-- A noisy operation, seen from the matching graph: the numerators of the probabilities of its faults, and the edge that
each fault flips, if any. -/
abbrev Channel := List (Nat × Option Nat)

/-- Flip an edge, or nothing. -/
def toggle (y : Choice) : Option Nat → Choice
  | none => y
  | some i => put y i (!y i)

/-- Expected value of `f` after at most one of the options, where `rest` is the probability of all other cases. -/
def oneEdge (den : Nat) (f : Choice → Rat) (y : Choice) : Channel → Rat → Rat
  | [], rest => rest * f y
  | a :: l, rest => (a.1 : Rat) / den * f (toggle y a.2) + oneEdge den f y l (rest - (a.1 : Rat) / den)

/-- Expected value of `f` on the edges that have been flipped after all operations. -/
def flipped (den : Nat) (f : Choice → Rat) : List Channel → Choice → Rat
  | [], y => f y
  | c :: cs, y => oneEdge den (flipped den f cs) y c 1

/-- Numerator of the total probability of the faults that flip edge `i`. -/
def share (i : Nat) : Channel → Nat
  | [] => 0
  | a :: l => (if a.2 = some i then a.1 else 0) + share i l

def load (i : Nat) : List Channel → Nat
  | [] => 0
  | c :: cs => share i c + load i cs

/-- Numerator of the total probability of all faults of an operation. -/
def mass : Channel → Nat
  | [] => 0
  | a :: l => a.1 + mass l

/-- The options of each operation have total probability at most one. -/
def Exclusive (den : Nat) (cs : List Channel) : Prop := 0 < den ∧ ∀ c ∈ cs, mass c ≤ den

/-! ## Expected values -/

/-- A fraction of natural numbers is not negative. -/
theorem ratio_nonneg (p den : Nat) : 0 ≤ (p : Rat) / den := by
  have := Rat.divInt_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg den)
  rwa [Rat.divInt_eq_div] at this

/-- A larger function has a larger expected value, provided that `rest` covers the options. -/
private theorem oneEdge_mono {den : Nat} {f g : Choice → Rat} (hf : ∀ y, f y ≤ g y) (y : Choice) {c : Channel}
    {rest : Rat} (h : (mass c : Rat) / den ≤ rest) : oneEdge den f y c rest ≤ oneEdge den g y c rest := by
  induction c generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left (hf y) (Rat.le_trans (ratio_nonneg _ den) h)
  | cons a l ih =>
    have now := Rat.mul_le_mul_of_nonneg_left (hf (toggle y a.2)) (ratio_nonneg a.1 den)
    have later := ih (rest := rest - (a.1 : Rat) / den) (by rw [mass] at h; grind)
    simp only [oneEdge]; grind

/-- The expected value of a sum is the sum of the expected values. -/
private theorem oneEdge_rsum {α : Type} (den : Nat) (f : α → Choice → Rat) (y : Choice) (l : List α) (c : Channel)
    (rest : Rat) :
    oneEdge den (fun y => rsum l fun a => f a y) y c rest = rsum l fun a => oneEdge den (f a) y c rest := by
  induction c generalizing rest with
  | nil => exact (rsum_mul l rest _).symm
  | cons b c ih => simp only [oneEdge, ih, rsum_add, rsum_mul]

theorem flipped_mono {den : Nat} {cs : List Channel} (h : Exclusive den cs) {f g : Choice → Rat} (hf : ∀ y, f y ≤ g y)
    (y : Choice) : flipped den f cs y ≤ flipped den g cs y := by
  induction cs generalizing y with
  | nil => exact hf y
  | cons c cs ih =>
    obtain ⟨hc, hs⟩ := List.forall_mem_cons.1 h.2
    exact oneEdge_mono (ih ⟨h.1, hs⟩) y (ratio_unit h.1 hc).2

theorem flipped_rsum {α : Type} (den : Nat) (cs : List Channel) (l : List α) (f : α → Choice → Rat) (y : Choice) :
    flipped den (fun y => rsum l fun a => f a y) cs y = rsum l fun a => flipped den (f a) cs y := by
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => simp only [flipped, funext ih, oneEdge_rsum]

/-! ## Products -/

/-- A product depends only on the numbers at its positions. -/
private theorem wgt_congr {p q : Nat → Rat} {F : List Nat} (h : ∀ i ∈ F, p i = q i) : wgt p F = wgt q F := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [wgt, wgt, h i (by simp), ih fun j hj => h j (by simp [hj])]

/-- Raising one number of `q` by `t` is worth at least `t` times raising the same number of the smaller `p` by one. -/
private theorem wgt_raise {p p' q q' : Nat → Rat} {o : Option Nat} {t : Rat} (ht : 0 ≤ t) (hp : ∀ i, 0 ≤ p i)
    (hq : ∀ i, p i ≤ q i) (h : ∀ i, if o = some i then p' i ≤ p i + 1 ∧ q' i = q i + t else p' i = p i ∧ q' i = q i)
    {F : List Nat} (hF : F.Nodup) : t * (wgt p' F - wgt p F) ≤ wgt q' F - wgt q F := by
  induction F with
  | nil => simp only [wgt]; grind
  | cons i F ih =>
    obtain ⟨hi, hF⟩ := List.nodup_cons.1 hF
    have here := h i
    simp only [wgt]
    split at here
    · have other : ∀ k ∈ F, p' k = p k ∧ q' k = q k := fun k hk => by have := h k; grind
      rw [wgt_congr fun k hk => (other k hk).1, wgt_congr fun k hk => (other k hk).2, here.2]
      have a := Rat.mul_le_mul_of_nonneg_right here.1 (Rat.mul_nonneg ht (wgt_nonneg hp F))
      have b := Rat.mul_le_mul_of_nonneg_left (wgt_mono hp hq F) ht
      grind
    · rw [here.1, here.2]
      have up : wgt q F ≤ wgt q' F :=
        wgt_mono (fun k => Rat.le_trans (hp k) (hq k)) (fun k => by have := h k; grind) F
      have a := Rat.mul_le_mul_of_nonneg_left (ih hF) (hp i)
      have b := Rat.mul_le_mul_of_nonneg_right (hq i) ((Rat.le_iff_sub_nonneg _ _).1 up)
      grind

/-- An indicator is a product of indicators. -/
private theorem ind_all (y : Choice) (F : List Nat) :
    ind (∀ i ∈ F, y i = true) = wgt (fun i => if y i then 1 else 0) F := by
  induction F with
  | nil => exact ind_true (by simp)
  | cons i F ih =>
    rw [wgt, ← ih]
    cases h : y i
    · rw [ind_false fun a => by simp [a i (by simp)] at h]; simp [Rat.zero_mul]
    · simp [h, Rat.one_mul]

/-! ## The bound for a set of edges

When the operations start from any choice, the bound is a product over the edges of the set.  The factor of an edge is
its price, and one more if the edge is flipped now.  An option flips at most one edge, so it changes at most one factor,
and by at most one.  Its probability is a part of the price of that edge, and this pays for the change. -/

/-- The factor of edge `i` when the operations `cs` start from `y`. -/
private def factor (den : Nat) (cs : List Channel) (y : Choice) (i : Nat) : Rat :=
  (if y i then 1 else 0) + (load i cs : Rat) / den

/-- Factors are not negative. -/
private theorem factor_nonneg (den : Nat) (cs : List Channel) (y : Choice) (i : Nat) : 0 ≤ factor den cs y i := by
  have := ratio_nonneg (load i cs) den; unfold factor; split <;> grind

/-- An option changes the edge that it flips and no other. -/
private theorem toggle_apply (y : Choice) (o : Option Nat) (i : Nat) :
    toggle y o i = if o = some i then !y i else y i := by
  cases o <;> simp only [toggle, put] <;> grind

/-- What an option changes: the factors after it has happened, and the factors that take it into account. -/
private theorem factor_option (den : Nat) (a : Nat × Option Nat) (l : Channel) (cs : List Channel) (y : Choice)
    (i : Nat) : if a.2 = some i then factor den cs (toggle y a.2) i ≤ factor den cs y i + 1 ∧
      factor den ((a :: l) :: cs) y i = factor den (l :: cs) y i + (a.1 : Rat) / den
    else factor den cs (toggle y a.2) i = factor den cs y i ∧
      factor den ((a :: l) :: cs) y i = factor den (l :: cs) y i := by
  simp only [factor, load, share, toggle_apply]
  split
  · cases y i <;> grind
  · simp

/-- One operation in front of the operations `cs`.  For `rest = 1` the last term vanishes. -/
private theorem oneEdge_wgt (den : Nat) (cs : List Channel) {F : List Nat} (hF : F.Nodup) (y : Choice) (c : Channel)
    (rest : Rat) : oneEdge den (fun y => wgt (factor den cs y) F) y c rest
      ≤ wgt (factor den (c :: cs) y) F + (rest - 1) * wgt (factor den cs y) F := by
  induction c generalizing rest with
  | nil =>
    have : factor den ([] :: cs) y = factor den cs y := by funext i; simp [factor, load, share]
    rw [this, oneEdge]; grind
  | cons a l ih =>
    have low (i : Nat) : factor den cs y i ≤ factor den (l :: cs) y i := by
      have := ratio_nonneg (share i l) den; simp only [factor, load]; grind
    have now := wgt_raise (ratio_nonneg a.1 den) (factor_nonneg den cs y) low (factor_option den a l cs y) hF
    have later := ih (rest - (a.1 : Rat) / den)
    simp only [oneEdge]; grind

/-- The bound when the operations start from any choice. -/
private theorem hit_from {den : Nat} {cs : List Channel} (h : Exclusive den cs) {F : List Nat} (hF : F.Nodup)
    (y : Choice) : flipped den (fun y => ind (∀ i ∈ F, y i = true)) cs y ≤ wgt (factor den cs y) F := by
  induction cs generalizing y with
  | nil =>
    have : factor den [] y = fun i => if y i then 1 else 0 := by funext i; simp only [factor, load]; grind
    rw [flipped, this, ind_all]; exact Rat.le_refl
  | cons c cs ih =>
    obtain ⟨hc, hs⟩ := List.forall_mem_cons.1 h.2
    have now := oneEdge_mono (ih ⟨h.1, hs⟩) y (ratio_unit h.1 hc).2
    have later := oneEdge_wgt den cs hF y c 1
    rw [flipped]; grind

/-- A set of different edges is flipped with at most the product of their prices. -/
theorem hit_le {den : Nat} {cs : List Channel} (h : Exclusive den cs) {q : Nat → Rat}
    (hq : ∀ i, (load i cs : Rat) / den ≤ q i) {F : List Nat} (hF : F.Nodup) :
    flipped den (fun y => ind (∀ i ∈ F, y i = true)) cs quiet ≤ wgt q F := by
  refine Rat.le_trans (hit_from h hF quiet) (wgt_mono (factor_nonneg den cs quiet) (fun i => ?_) F)
  have := hq i; simp only [factor, quiet]; grind

/-- The union bound over fault sets, as in `Pr_cover`. -/
theorem flipped_cover {den : Nat} {cs : List Channel} (h : Exclusive den cs) {q : Nat → Rat}
    (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (𝓕 : List (List Nat)) {A : Choice → Prop}
    (cover : ∀ y, A y → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, y i = true) :
    flipped den (fun y => ind (A y)) cs quiet ≤ rsum 𝓕 (wgt q) := by
  have one (F : List Nat) : flipped den (fun y => ind (F.Nodup ∧ ∀ i ∈ F, y i = true)) cs quiet ≤ wgt q F := by
    by_cases hF : F.Nodup
    · exact Rat.le_trans (flipped_mono h (fun y => ind_mono And.right) quiet) (hit_le h hq hF)
    · have none (y : Choice) : ind (F.Nodup ∧ ∀ i ∈ F, y i = true) = 0 := ind_false fun a => hF a.1
      have zero : flipped den (fun _ => 0) cs quiet = 0 := flipped_rsum den cs ([] : List Nat) (fun _ _ => 0) quiet
      simp only [none, zero]
      exact wgt_nonneg (fun i => Rat.le_trans (ratio_nonneg _ den) (hq i)) F
  refine Rat.le_trans (flipped_mono h (g := fun y => rsum 𝓕 fun F => ind (F.Nodup ∧ ∀ i ∈ F, y i = true))
    (fun y => ?_) quiet) ?_
  · by_cases hA : A y
    · obtain ⟨F, hF, hN, hs⟩ := cover y hA
      refine Rat.le_trans ?_ (le_rsum (fun _ _ => ind_nonneg _) hF)
      rw [ind_true hA, ind_true ⟨hN, hs⟩]; exact Rat.le_refl
    · rw [ind_false hA]; exact rsum_nonneg fun _ _ => ind_nonneg _
  · rw [flipped_rsum]; exact rsum_le fun F _ => one F

/-- **The matching theorem for exclusive faults.** -/
theorem Prices.channels {N : Net} (hN : N.Ok) {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {z : Nat}
    (tab : Table N δ κ gap gain dip cap) {q : Nat → Rat} {K : Nat → Nat → Rat} {X : Nat → Int → Rat}
    (h : Prices N gap gain dip cap z q K X) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (load i cs : Rat) / den ≤ q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ X N.near 0 := by
  refine Rat.le_trans (flipped_cover hc hq _ fun y hy => ?_) ((h.super hN).sets_le h.q_nonneg (2 * N.m + 2)
    (.free N.near 0) ⟨Nat.le_refl _, by omega, by omega⟩)
  obtain ⟨F, hF, hn, hs⟩ := chain_cover hN tab y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

end LerProof
