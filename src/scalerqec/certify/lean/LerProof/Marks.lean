import LerProof.Exact
import LerProof.Trial
/-!
# Decoders as bit tables

A decoder that looks at `n` detectors and answers one observable is a table with `2^n` bits.  Its logical error rate on
a small model is the weight of the entries on which the table is wrong, and no table does better than always giving the
more likely answer.
-/
namespace LerProof
open DecoderProof
namespace Exact

/-- The decoder that looks up the detectors `sel` in the table `T`. -/
def look (sel : List Nat) (T s : Nat) : Nat := T >>> select sel s % 2

/-- `F` marks views on which `D` is wrong, and `R` views on which it is right, for all outcomes in `S`. -/
structure Marks (sel : List Nat) (S : Nat → Nat → Prop) (D : Nat → Nat) (F R : Nat) : Prop where
  F_lt : F < 2 ^ 2 ^ (sel.length + 1)
  R_lt : R < 2 ^ 2 ^ (sel.length + 1)
  wrong : ∀ s l, S s l → F.testBit (seen sel s l) = true → D s ≠ l
  right : ∀ s l, S s l → R.testBit (seen sel s l) = true → D s = l

/-- Probability of the marked views. -/
def share (L : Layout) (P F : Nat) : Rat := (Vec.total L.k (Vec.keep L.k (L.n + 1) F P) : Rat) / 2 ^ L.s

/-! ## From the table to probabilities -/

/-- The lanes of a valid layout are not empty. -/
theorem lane_pos {L : Layout} (hL : layoutOk L = true) : 0 < L.k :=
  Nat.zero_lt_of_lt (layoutOk_sound hL).1

/-- One unit of the table is not negative. -/
private theorem unit_nonneg (s : Nat) : (0 : Rat) ≤ (2 ^ s)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (Rat.pow_pos (by decide)))

/-- Scaling keeps the order. -/
theorem scale_le {a b : Nat} (h : a ≤ b) (s : Nat) : (a : Rat) / 2 ^ s ≤ (b : Rat) / 2 ^ s :=
  Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (unit_nonneg s)

/-- `total` never exceeds the sum of the lanes, even if that sum does not fit into one lane. -/
theorem total_le_rsum {k n s Q : Nat} (hk : 0 < k) (hQ : Q < 2 ^ (k * n)) {g : Nat → Rat}
    (h : ∀ x < n, (lane k Q x : Rat) / 2 ^ s ≤ g x) : (Vec.total k Q : Rat) / 2 ^ s ≤ rsum (List.range n) g := by
  have le : Vec.total k Q ≤ tot n (lane k Q) := by
    rcases Nat.lt_or_ge (tot n (lane k Q)) (2 ^ k - 1) with fit | over
    · exact Nat.le_of_eq (Vec.total_eq hQ fit)
    · have pos := Nat.sub_pos_of_lt (Nat.one_lt_two_pow (Nat.ne_of_gt hk))
      exact Nat.le_trans (Nat.le_of_lt (Nat.mod_lt Q pos)) over
  refine Rat.le_trans (scale_le le s) ?_
  rw [← rsum_tot, Rat.div_def, Rat.mul_comm, ← rsum_mul]
  exact rsum_le fun x hx => by rw [Rat.mul_comm]; exact h x (List.mem_range.1 hx)

/-- An error is the opposite of a success. -/
theorem failure_eq (E : (Nat → Nat → Rat) → Rat) (D : Nat → Nat) : failure E D = E fun s l => ind (D s ≠ l) := by
  rw [failure]; congr 1; funext s l
  by_cases h : D s = l
  · rw [if_pos h, ind_false (not_not_intro h)]
  · rw [if_neg h, ind_true h]

/-- The views in `B` weigh no more than an event that contains them. -/
theorem Covers.le_event {L : Layout} {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} (hE : Trial E S)
    {P : Nat} (hP : Covers L E P) {B : Nat → Prop} {A : Nat → Nat → Prop} (h : ∀ s l, S s l → B (seen L.sel s l) → A s l) :
    rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k P x : Rat) / 2 ^ L.s * ind (B x)) ≤ E fun s l => ind (A s l) :=
  Rat.le_trans (hP.2.2 (fun x => ind (B x)) fun _ => ind_nonneg _) (hE.mono fun s l hs => ind_mono (h s l hs))

/-- The marked views weigh no more than an event that contains them. -/
private theorem share_le {L : Layout} (hL : layoutOk L = true) {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop}
    (hE : Trial E S) {P F : Nat} (hP : Covers L E P) (hF : F < 2 ^ 2 ^ (L.n + 1)) {A : Nat → Nat → Prop}
    (h : ∀ s l, S s l → F.testBit (seen L.sel s l) = true → A s l) : share L P F ≤ E fun s l => ind (A s l) := by
  have hk := lane_pos hL
  obtain ⟨hQ, kept⟩ := Vec.lane_keep hk hF hP.1
  refine Rat.le_trans (total_le_rsum hk hQ fun x hx => ?_) (hP.le_event hE (B := fun x => F.testBit x = true) h)
  rw [kept x hx]
  by_cases marked : F.testBit x = true
  · rw [if_pos marked, ind_true marked, Rat.mul_one]; exact Rat.le_refl
  · rw [if_neg marked, ind_false marked, Rat.mul_zero, Rat.natCast_ofNat, Rat.div_def, Rat.zero_mul]; exact Rat.le_refl

/-- `F` marks views on which `A` happens, and `R` views on which it does not, for all outcomes in `S`. -/
structure Signs (sel : List Nat) (S A : Nat → Nat → Prop) (F R : Nat) : Prop where
  F_lt : F < 2 ^ 2 ^ (sel.length + 1)
  R_lt : R < 2 ^ 2 ^ (sel.length + 1)
  yes : ∀ s l, S s l → F.testBit (seen sel s l) = true → A s l
  no : ∀ s l, S s l → R.testBit (seen sel s l) = true → ¬A s l

/-- The marked views bound the probability of the event from both sides. -/
theorem Signs.bounds {L : Layout} (hL : layoutOk L = true) {E : (Nat → Nat → Rat) → Rat} {S A : Nat → Nat → Prop}
    (hE : Trial E S) {P : Nat} (hP : Covers L E P) {F R : Nat} (h : Signs L.sel S A F R) :
    share L P F ≤ (E fun s l => ind (A s l)) ∧ (E fun s l => ind (A s l)) ≤ 1 - share L P R := by
  have hn := (layoutOk_sound hL).2
  have no := share_le hL hE hP (hn ▸ h.R_lt) h.no
  have flip : (fun s l => ind (¬A s l)) = fun s l => 1 - ind (A s l) := by
    funext s l
    by_cases h : A s l
    · rw [ind_true h, ind_false (not_not_intro h)]; grind
    · rw [ind_false h, ind_true h]; grind
  rw [flip, hE.other] at no
  exact ⟨share_le hL hE hP (hn ▸ h.F_lt) h.yes, by grind⟩

/-- Marks for a decoder are marks for the event that it errs. -/
theorem Marks.signs {sel : List Nat} {S : Nat → Nat → Prop} {D : Nat → Nat} {F R : Nat} (h : Marks sel S D F R) :
    Signs sel S (fun s l => D s ≠ l) F R :=
  ⟨h.F_lt, h.R_lt, h.wrong, fun s l hs hr ne => ne (h.right s l hs hr)⟩

/-! ## Table decoders -/

/-- Views on which the table decoder is wrong, and those on which it is right. -/
def misses (n T : Nat) : Nat :=
  Nat.lor T (Nat.shiftLeft (Nat.sub (Nat.sub (Nat.pow 2 (Nat.pow 2 n)) 1) T) (Nat.pow 2 n))
def meets (n T : Nat) : Nat :=
  Nat.lor (Nat.sub (Nat.sub (Nat.pow 2 (Nat.pow 2 n)) 1) T) (Nat.shiftLeft T (Nat.pow 2 n))

/-- A view consists of the detectors that are looked at and, as its top bit, the observable. -/
theorem seen_eq_add (sel : List Nat) (s l : Nat) : seen sel s l = 2 ^ sel.length * (l % 2) + select sel s := by
  rw [Nat.two_pow_add_eq_or_of_lt (select_lt sel s), Nat.or_comm, Nat.mul_comm, ← Nat.shiftLeft_eq]
  rfl

/-- A bit table over the views consists of a table for each value of the observable. -/
theorem testBit_halves {sel : List Nat} {n A B : Nat} (hn : sel.length = n) (hA : A < 2 ^ 2 ^ n) (hB : B < 2 ^ 2 ^ n) :
    A ||| B <<< 2 ^ n < 2 ^ 2 ^ (n + 1) ∧ ∀ s, (A ||| B <<< 2 ^ n).testBit (seen sel s 0) = A.testBit (select sel s) ∧
      (A ||| B <<< 2 ^ n).testBit (seen sel s 1) = B.testBit (select sel s) := by
  have cat : A ||| B <<< 2 ^ n = 2 ^ 2 ^ n * B + A := by
    rw [Nat.two_pow_add_eq_or_of_lt hA, Nat.or_comm, Nat.shiftLeft_eq, Nat.mul_comm]
  rw [cat]
  refine ⟨?_, fun s => ?_⟩
  · have := Nat.mul_le_mul_left (2 ^ 2 ^ n) (Nat.succ_le_of_lt hB)
    rw [Nat.mul_succ] at this
    rw [Nat.pow_succ, Nat.mul_two, Nat.pow_add]
    omega
  · have := hn ▸ select_lt sel s
    rw [Nat.testBit_two_pow_mul_add _ hA, Nat.testBit_two_pow_mul_add _ hA, seen_eq_add, seen_eq_add, hn,
      if_pos (by omega), if_neg (by omega)]
    exact ⟨by simp, by congr 1; omega⟩

/-- Every view is marked, and the marks are correct. -/
theorem marks_exact {sel : List Nat} {n T : Nat} (hn : sel.length = n) (hT : T < 2 ^ 2 ^ n) :
    misses n T < 2 ^ 2 ^ (n + 1) ∧ meets n T < 2 ^ 2 ^ (n + 1) ∧ ∀ s, ∀ l < 2,
      (misses n T).testBit (seen sel s l) = (look sel T s != l) ∧
        (meets n T).testBit (seen sel s l) = (look sel T s == l) := by
  have hU : 2 ^ 2 ^ n - 1 - T < 2 ^ 2 ^ n := by omega
  refine ⟨(testBit_halves hn hT hU).1, (testBit_halves hn hU hT).1, fun s l hl => ?_⟩
  have other : (2 ^ 2 ^ n - 1 - T).testBit (select sel s) = !T.testBit (select sel s) := by
    rw [Nat.sub_sub, Nat.add_comm, Nat.testBit_two_pow_sub_succ hT, decide_eq_true (hn ▸ select_lt sel s),
      Bool.true_and]
  have miss := (testBit_halves hn hT hU).2 s
  have meet := (testBit_halves hn hU hT).2 s
  rw [other] at miss meet
  rw [look, Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
  generalize T.testBit (select sel s) = b at miss meet ⊢
  obtain rfl | rfl : l = 0 ∨ l = 1 := by omega
  · cases b <;> exact ⟨miss.1, meet.1⟩
  · cases b <;> exact ⟨miss.2, meet.2⟩

/-- A decoder that is a table is right where its table is, if there is one observable. -/
theorem look_marks {sel : List Nat} {n : Nat} (hn : sel.length = n) {S : Nat → Nat → Prop} (h₁ : ∀ s l, S s l → l < 2)
    {T : Nat} (hT : T < 2 ^ 2 ^ n) : Marks sel S (look sel T) (misses n T) (meets n T) := by
  obtain ⟨F_lt, R_lt, bits⟩ := marks_exact hn hT
  exact ⟨hn ▸ F_lt, hn ▸ R_lt, fun s l hs h => bne_iff_ne.1 ((bits s l (h₁ s l hs)).1.symm.trans h),
    fun s l hs h => beq_iff_eq.1 ((bits s l (h₁ s l hs)).2.symm.trans h)⟩

/-! ## The best decoder -/

/-- No decoder that looks at these detectors only does better than `Q`, a lower bound for the less likely answer. -/
def floorOk (L : Layout) (P Q : Nat) : Bool :=
  let N := Nat.pow 2 L.n
  let H := rep L.k (Nat.pow 2 (Nat.sub L.k 1)) L.n
  Nat.blt Q (Nat.pow 2 (Nat.mul L.k N)) && lanesLe L.k N H Q P && lanesLe L.k N H Q (Nat.shiftRight P (Nat.mul L.k N))

/-- `Q` is a lower bound for both answers. -/
private theorem floorOk_lanes {L : Layout} (hk : 0 < L.k) {P Q : Nat} (h : floorOk L P Q = true) :
    Q < 2 ^ (L.k * 2 ^ L.n) ∧ ∀ y < 2 ^ L.n, lane L.k Q y ≤ lane L.k P y ∧ lane L.k Q y ≤ lane L.k P (y + 2 ^ L.n) := by
  simp only [floorOk, Bool.and_eq_true, Nat.blt_eq, rep_eq] at h
  refine ⟨h.1.1, fun y hy => ⟨lanesLe_sound hk h.1.2 y hy, ?_⟩⟩
  rw [← lane_shiftRight]; exact lanesLe_sound hk h.2 y hy

/-- A sum over the views is a sum over the syndromes. -/
theorem rsum_views (n : Nat) (f : Nat → Rat) :
    rsum (List.range (2 ^ (n + 1))) f = rsum (List.range (2 ^ n)) fun y => f y + f (y + 2 ^ n) := by
  rw [Nat.pow_succ, Nat.mul_two, List.range_add, rsum_append, rsum_map, rsum_add]
  simp only [Nat.add_comm]

/-- If the answers depend on the view only, the decoder does no better than `Q`. -/
theorem floor_sound {L : Layout} (hL : layoutOk L = true) {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop}
    (hE : Trial E S) (h₁ : ∀ s l, S s l → l < 2) {P Q : Nat} (hP : Covers L E P) (hQ : floorOk L P Q = true)
    {D : Nat → Nat} (hD : ∀ s l s' l', S s l → S s' l' → select L.sel s = select L.sel s' → D s = D s') :
    (Vec.total L.k Q : Rat) / 2 ^ L.s ≤ failure E D := by
  have hk := lane_pos hL
  have hn := (layoutOk_sound hL).2
  have pos := Nat.two_pow_pos L.n
  obtain ⟨hQ, low⟩ := floorOk_lanes hk hQ
  obtain ⟨A, hA⟩ : ∃ A : Nat → Nat, ∀ s l, S s l → D s = A (select L.sel s) := by
    refine ⟨fun y => D (Classical.epsilon fun s => (∃ l, S s l) ∧ select L.sel s = y), fun s l hs => ?_⟩
    obtain ⟨⟨l', hs'⟩, same⟩ :=
      Classical.epsilon_spec (p := fun s' => (∃ l, S s' l) ∧ select L.sel s' = select L.sel s) ⟨s, ⟨l, hs⟩, rfl⟩
    exact (hD _ _ _ _ hs' hs same).symm
  have wrong := hP.le_event hE (A := fun s l => D s ≠ l) (B := fun x => A (x % 2 ^ L.n) ≠ x / 2 ^ L.n) fun s l hs h ok =>
    h (by
      have lt := hn ▸ select_lt L.sel s
      rw [seen_eq_add, hn, Nat.mul_add_mod, Nat.mod_eq_of_lt lt, ← hA s l hs, Nat.mul_add_div pos, Nat.div_eq_of_lt lt,
        Nat.add_zero, Nat.mod_eq_of_lt (h₁ s l hs)]
      exact ok)
  rw [rsum_views] at wrong
  rw [failure_eq]
  refine Rat.le_trans (total_le_rsum hk hQ fun y hy => ?_) wrong
  have a := scale_le (low y hy).1 L.s
  have b := scale_le (low y hy).2 L.s
  rw [Nat.add_mod_right, Nat.mod_eq_of_lt hy, Nat.add_div_right y pos, Nat.div_eq_of_lt hy]
  by_cases h : A y = 0
  · rw [ind_false (not_not_intro h), ind_true (show A y ≠ 0 + 1 by omega), Rat.mul_zero, Rat.zero_add, Rat.mul_one]
    exact b
  · have := Rat.mul_nonneg (Rat.mul_nonneg (Rat.natCast_nonneg (a := lane L.k P (y + 2 ^ L.n))) (unit_nonneg L.s))
      (ind_nonneg (A y ≠ 0 + 1))
    rw [ind_true h, Rat.mul_one]
    grind

/-- If all detectors are looked at, no decoder at all does better than `Q`. -/
theorem floor_every {L : Layout} (hL : layoutOk L = true) {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop}
    (hE : Trial E S) (h₁ : ∀ s l, S s l → l < 2) (hS : ∀ s l, S s l → s &&& scope L.sel = s) {P Q : Nat}
    (hP : Covers L E P) (hQ : floorOk L P Q = true) (D : Nat → Nat) : (Vec.total L.k Q : Rat) / 2 ^ L.s ≤ failure E D :=
  floor_sound hL hE h₁ hP hQ fun _ _ _ _ h h' same => congrArg D (select_inj (hS _ _ h) (hS _ _ h') same)

end Exact
end LerProof
