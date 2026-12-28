import LerProof.Joint
import LerProof.SoundExtract
/-!
# Soundness of the exact circuit engine

`P` holds lower bounds for the distribution of what the faults that are still to come change in the view.  A noisy
operation convolves this distribution with that of its own effect, and rounding only loses probability.
-/
namespace LerProof.Exact
open DecoderProof
open Sweep
open Tables (odd odd_xor lane_mix parities_cons parities_lt)
variable {W : Sweep} {L : Layout} {den : Nat}

/-! ## Mixing tables -/

/-- Bits below `n` belong to a view. -/
theorem bitsBelow_lt (e : Nat) {n b : Nat} (h : b ∈ bitsBelow e n) : b < n := by
  induction n with
  | zero => simp [bitsBelow] at h
  | succ n ih =>
    rw [bitsBelow, Bool.cond_eq_ite] at h
    split at h
    · rcases List.mem_cons.1 h with rfl | h
      · exact Nat.lt_succ_self _
      · exact Nat.lt_succ_of_lt (ih h)
    · exact Nat.lt_succ_of_lt (ih h)

/-- The bits make up the number again. -/
theorem mask_bitsBelow (e n : Nat) : Vec.mask (bitsBelow e n) = e % 2 ^ n := by
  induction n with
  | zero => simp [bitsBelow, Vec.mask, Nat.mod_one]
  | succ n ih =>
    apply Nat.eq_of_testBit_eq; intro i
    rw [bitsBelow, Bool.cond_eq_ite]
    split
    · rename_i h
      show (2 ^ n ^^^ Vec.mask (bitsBelow e n)).testBit i = _
      rw [ih, Nat.testBit_xor, Nat.testBit_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
      by_cases hi : i = n
      · subst hi; simp [h]
      · simp [show ¬ n = i by omega, show (i < n + 1) = (i < n) by simp; omega]
    · rename_i h
      rw [ih, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
      by_cases hi : i = n
      · subst hi; simp [h]
      · simp [show (i < n + 1) = (i < n) by simp; omega]

/-- Total probability of the effects. -/
private def spent (T : List (Nat × Nat)) : Nat := T.foldr (fun a n => a.2 + n) 0

/-- What the effects change in an expected value `G`, compared with no effect. -/
private def gain (G : Nat → Rat) (T : List (Nat × Nat)) : Rat := rsum T fun a => (a.2 : Rat) * (G a.1 - G 0)

/-- Expected value of `h` for a table whose entries are exchanged by `e`. -/
private def mean (k n P : Nat) (h : Nat → Rat) (e : Nat) : Rat :=
  rsum (List.range (2 ^ n)) fun x => (lane k P x : Rat) * h (x ^^^ e)

/-- Rounded coefficients are at most what they stand for. -/
private theorem coeff_le (p r den : Nat) : ((p * 2 ^ r / den : Nat) : Rat) * den ≤ p * 2 ^ r := by
  exact_mod_cast Nat.div_mul_le_self (p * 2 ^ r) den

/-- The mixed table, lane by lane and on average. -/
private theorem mixed_sound (hL : L.s + L.r < L.k) (h0 : 0 < den) {P : Nat} (hP : P < 2 ^ (L.k * 2 ^ (L.n + 1)))
    (hs : ∀ x, lane L.k P x ≤ 2 ^ L.s) {h : Nat → Rat} (hh : ∀ x, 0 ≤ h x) {T : List (Nat × Nat)}
    (hT : ∀ a ∈ T, a.1 < 2 ^ (L.n + 1)) {left : Nat} (hl : left ≤ den) (ht : spent T ≤ left) :
    (∀ x, lane L.k (mixed L den P T left) x ≤ left * 2 ^ L.r / den * 2 ^ L.s) ∧
      rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k (mixed L den P T left) x : Rat) * h x) * den ≤
        2 ^ L.r * (left * mean L.k (L.n + 1) P h 0 + gain (mean L.k (L.n + 1) P h) T) := by
  have hk : 0 < L.k := by omega
  have fit : 2 ^ L.r * 2 ^ L.s < 2 ^ L.k := by
    rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by decide) (by omega)
  have room {q : Nat} (hq : q ≤ den) : q * 2 ^ L.r / den ≤ 2 ^ L.r :=
    Nat.div_le_of_le_mul (Nat.mul_le_mul_right _ hq)
  have small {q v : Nat} (hq : q ≤ den) (hv : v ≤ 2 ^ L.s) : q * 2 ^ L.r / den * v < 2 ^ L.k :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul (room hq) hv) fit
  have mean_nonneg (e : Nat) : 0 ≤ mean L.k (L.n + 1) P h e :=
    rsum_nonneg fun x _ => Rat.mul_nonneg Rat.natCast_nonneg (hh _)
  -- one table, scaled
  have scaled {c Q : Nat} {G : Rat} (hc : ∀ x, c * lane L.k Q x < 2 ^ L.k)
      (hG : rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k Q x : Rat) * h x) = G) :
      rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k (c * Q) x : Rat) * h x) = c * G := by
    rw [← hG, ← rsum_mul]
    exact rsum_congr fun x _ => by rw [lane_mul hc, Rat.natCast_mul, Rat.mul_assoc]
  induction T generalizing left with
  | nil =>
    have fits (x : Nat) := small hl (hs x)
    refine ⟨fun x => ?_, ?_⟩
    · show lane L.k (left * 2 ^ L.r / den * P) x ≤ _
      rw [lane_mul fits]; exact Nat.mul_le_mul_left _ (hs x)
    · show rsum _ (fun x => (lane L.k (left * 2 ^ L.r / den * P) x : Rat) * h x) * den ≤ _
      rw [scaled fits (G := mean L.k (L.n + 1) P h 0) (rsum_congr fun x _ => by rw [Nat.xor_zero])]
      have := Rat.mul_le_mul_of_nonneg_right (coeff_le left L.r den) (mean_nonneg 0)
      simp only [gain, rsum_nil]
      grind
  | cons a T ih =>
    rw [List.forall_mem_cons] at hT
    have ht : a.2 + spent T ≤ left := ht
    obtain ⟨lanes, value⟩ := ih hT.2 (left := left - a.2) (by omega) (by omega)
    obtain ⟨hQ, lQ⟩ := Vec.lane_perm hk (fun b => bitsBelow_lt a.1) hP
    rw [mask_bitsBelow, Nat.mod_eq_of_lt hT.1] at lQ
    generalize hq : Vec.perm L.k (L.n + 1) (bitsBelow a.1 (L.n + 1)) P = Q at hQ lQ
    have hQs (x : Nat) : lane L.k Q x ≤ 2 ^ L.s := by
      by_cases hx : x < 2 ^ (L.n + 1)
      · rw [lQ x hx]; exact hs _
      · rw [lane_eq_zero hQ (Nat.le_of_not_lt hx)]; exact Nat.zero_le _
    have eq : mixed L den P (a :: T) left = a.2 * 2 ^ L.r / den * Q + mixed L den P T (left - a.2) := by rw [← hq]; rfl
    have fits (x : Nat) := small (show a.2 ≤ den by omega) (hQs x)
    have both (x : Nat) : a.2 * 2 ^ L.r / den * lane L.k Q x + lane L.k (mixed L den P T (left - a.2)) x
        ≤ left * 2 ^ L.r / den * 2 ^ L.s := by
      have split : a.2 * 2 ^ L.r / den + (left - a.2) * 2 ^ L.r / den ≤ left * 2 ^ L.r / den := by
        rw [Nat.le_div_iff_mul_le h0, Nat.add_mul]
        refine Nat.le_trans (Nat.add_le_add (Nat.div_mul_le_self ..) (Nat.div_mul_le_self ..)) (Nat.le_of_eq ?_)
        rw [← Nat.add_mul, Nat.add_sub_cancel' (by omega)]
      exact Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_left _ (hQs x)) (lanes x))
        (by rw [← Nat.add_mul]; exact Nat.mul_le_mul_right _ split)
    have sum (x : Nat) : lane L.k (mixed L den P (a :: T) left) x =
        a.2 * 2 ^ L.r / den * lane L.k Q x + lane L.k (mixed L den P T (left - a.2)) x := by
      rw [eq, lane_add fun j => ?_, lane_mul fits]
      rw [lane_mul fits]
      exact Nat.lt_of_le_of_lt (both j) (Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (room hl)) fit)
    refine ⟨fun x => sum x ▸ both x, ?_⟩
    have first : rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k Q x : Rat) * h x) = mean L.k (L.n + 1) P h a.1 := by
      have := Vec.rsum_xor hT.1 (f := fun x => (lane L.k P x : Rat) * h (x ^^^ a.1)) fun x =>
        Rat.mul_nonneg Rat.natCast_nonneg (hh _)
      rw [mean, ← this]
      exact rsum_congr fun x hx => by
        rw [lQ x (List.mem_range.1 hx), Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    have part := scaled fits first
    simp only [lane_mul fits, Rat.natCast_mul] at part
    simp only [sum, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul, rsum_add]
    rw [part]
    have c := Rat.mul_le_mul_of_nonneg_right (coeff_le a.2 L.r den) (mean_nonneg a.1)
    have rest : ((left - a.2 : Nat) : Rat) = left - a.2 := by
      have : left = (left - a.2) + a.2 := by omega
      have : (left : Rat) = ((left - a.2 : Nat) : Rat) + a.2 := by exact_mod_cast this
      grind
    rw [rest] at value
    simp only [gain, rsum_cons] at value ⊢
    grind

/-! ## The effects of the faults -/

/-- Adding a probability to the list changes the gain by its share. -/
private theorem gain_tally (G : Nat → Rat) (e p : Nat) (T : List (Nat × Nat)) :
    gain G (tally e p T) = p * (G e - G 0) + gain G T := by
  induction T with
  | nil => rfl
  | cons a T ih =>
    rw [tally, Bool.cond_eq_ite]
    split
    · rename_i h
      rw [gain, rsum_cons, gain, rsum_cons, Nat.eq_of_beq_eq_true h, Nat.add_eq, Rat.natCast_add]
      grind
    · rw [gain, rsum_cons]
      show _ + gain G (tally e p T) = _
      rw [ih, show gain G (a :: T) = a.2 * (G a.1 - G 0) + gain G T from rfl]
      grind

/-- It also adds the probability to the total. -/
private theorem spent_tally (e p : Nat) (T : List (Nat × Nat)) : spent (tally e p T) = p + spent T := by
  induction T with
  | nil => rfl
  | cons a T ih =>
    rw [tally, Bool.cond_eq_ite]
    split
    · show (a.2 + p) + spent T = p + (a.2 + spent T); omega
    · show a.2 + spent (tally e p T) = p + (a.2 + spent T); omega

/-- The effects in the list are those that were put into it. -/
private theorem mem_tally {e p n : Nat} (he : e < n) {T : List (Nat × Nat)} (hT : ∀ a ∈ T, a.1 < n) :
    ∀ a ∈ tally e p T, a.1 < n := by
  induction T with
  | nil => simpa [tally] using he
  | cons b T ih =>
    rw [List.forall_mem_cons] at hT
    rw [tally, Bool.cond_eq_ite]
    split
    · exact List.forall_mem_cons.2 ⟨he, hT.2⟩
    · exact List.forall_mem_cons.2 ⟨hT.1, ih hT.2⟩

/-- Total probability of some faults. -/
private def total (l : List Fault) : Nat := l.foldr (fun a n => a.p + n) 0

/-- Faults without an effect are not listed. -/
private theorem spent_effects (X Z : Nat) (l : List Fault) : spent (effects W X Z l) ≤ total l := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons a l ih =>
    rw [effects, Bool.cond_eq_ite]
    show _ ≤ a.p + total l
    split
    · omega
    · rw [spent_tally]; omega

/-- The gain is a sum over the faults. -/
private theorem gain_effects (G : Nat → Rat) (X Z : Nat) (l : List Fault) :
    gain G (effects W X Z l) = rsum l fun a => (a.p : Rat) * (G (W.effect X Z a) - G 0) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [effects, Bool.cond_eq_ite, rsum_cons, ← ih]
    split
    · rename_i h
      rw [Nat.eq_of_beq_eq_true h]; grind
    · rw [gain_tally]

/-- An XOR of lanes is as small as a lane. -/
private theorem gather_lt {K x v : Nat} (hv : v < 2 ^ K) (l : List Nat) : gather K x v l < 2 ^ K := by
  induction l with
  | nil => exact hv
  | cons j l ih => exact Nat.xor_lt_two_pow (lane_lt K x j) ih

/-- An effect is a view. -/
private theorem effects_lt (X Z : Nat) (l : List Fault) : ∀ a ∈ effects W X Z l, a.1 < 2 ^ W.K := by
  induction l with
  | nil => simp [effects]
  | cons a l ih =>
    rw [effects, Bool.cond_eq_ite]
    split
    · exact ih
    · exact mem_tally (gather_lt (gather_lt (gather_lt (Nat.two_pow_pos _) _) _) _) ih

/-! ## One noisy operation -/

/-- Lanes after rounding down. -/
private theorem lane_settle (hr : L.r ≤ L.k) (Q x : Nat) :
    lane L.k (settle L Q) x = if x < 2 ^ (L.n + 1) then lane L.k Q x / 2 ^ L.r else 0 := by
  have : settle L Q = Q >>> L.r &&& fill L.k (2 ^ (L.k - L.r) - 1) (2 ^ (L.n + 1)) := by rw [← rep_eq]; rfl
  rw [this, lane_shift_mask hr]

/-- A mean over the table, without the scale. -/
private def average (L : Layout) (P : Nat) (h : Nat → Rat) : Rat :=
  rsum (List.range (2 ^ (L.n + 1))) fun x => (lane L.k P x : Rat) / 2 ^ L.s * h x

/-- The table after a noisy operation, compared with the table before it. -/
private theorem settle_sound (hL : L.s + L.r < L.k) (h0 : 0 < den) {P : Nat} (hP : P < 2 ^ (L.k * 2 ^ (L.n + 1)))
    (hs : ∀ x, lane L.k P x ≤ 2 ^ L.s) (hK : W.K = L.n + 1) (X Z : Nat) {l : List Fault} (hl : total l ≤ den) :
    let Q := settle L (mixed L den P (effects W X Z l) den)
    Q < 2 ^ (L.k * 2 ^ (L.n + 1)) ∧ (∀ x, lane L.k Q x ≤ 2 ^ L.s) ∧ ∀ h : Nat → Rat, (∀ x, 0 ≤ h x) →
      average L Q h ≤ average L P h + rsum l fun a =>
        (a.p : Rat) / den * (average L P (fun x => h (x ^^^ W.effect X Z a)) - average L P h) := by
  intro Q
  have hk : 0 < L.k := by omega
  have r_pos : (0 : Rat) < 2 ^ L.r := Rat.pow_pos (by decide)
  have d_pos : (0 : Rat) < den := by exact_mod_cast h0
  have mix {h : Nat → Rat} (hh : ∀ x, 0 ≤ h x) := mixed_sound hL h0 hP hs hh
    (T := effects W X Z l) (fun a ha => hK ▸ effects_lt X Z l a ha) (Nat.le_refl den)
    (Nat.le_trans (spent_effects X Z l) hl)
  have lanes := lane_settle (L := L) (by omega) (mixed L den P (effects W X Z l) den)
  refine ⟨?_, fun x => ?_, fun h hh => ?_⟩
  · have small := Nat.pow_le_pow_right Nat.zero_lt_two (Nat.sub_le L.k L.r)
    have := Nat.two_pow_pos L.k
    show _ &&& rep L.k (2 ^ (L.k - L.r) - 1) (L.n + 1) < _
    rw [rep_eq]; exact Nat.and_lt_two_pow _ (fill_lt hk (by omega) _)
  · rw [lanes]
    split
    · refine Nat.div_le_of_le_mul (Nat.le_trans ((mix (h := fun _ => 0) fun _ => Rat.le_refl).1 x) ?_)
      exact Nat.mul_le_mul_right _ (Nat.div_le_of_le_mul (Nat.le_refl _))
    · exact Nat.zero_le _
  · have value := (mix hh).2
    rw [gain_effects] at value
    have scale (P : Nat) (h : Nat → Rat) : average L P h * 2 ^ L.s =
        rsum (List.range (2 ^ (L.n + 1))) fun x => (lane L.k P x : Rat) * h x := by
      rw [average, Rat.mul_comm, ← rsum_mul]
      refine rsum_congr fun x _ => ?_
      have : (2 ^ L.s : Rat) * (2 ^ L.s)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.pow_pos (by decide)))
      rw [Rat.div_def]; grind
    have means (e : Nat) : mean L.k (L.n + 1) P h e = average L P (fun x => h (x ^^^ e)) * 2 ^ L.s := (scale ..).symm
    have low : average L Q h * 2 ^ L.s * 2 ^ L.r ≤
        rsum (List.range (2 ^ (L.n + 1))) fun x => (lane L.k (mixed L den P (effects W X Z l) den) x : Rat) * h x := by
      rw [scale, Rat.mul_comm, ← rsum_mul]
      refine rsum_le fun x hx => ?_
      rw [lanes, if_pos (List.mem_range.1 hx), ← Rat.mul_assoc]
      refine Rat.mul_le_mul_of_nonneg_right ?_ (hh x)
      rw [Rat.mul_comm]; exact_mod_cast Nat.div_mul_le_self _ _
    simp only [means, Nat.xor_zero] at value
    have s_pos : (0 : Rat) < 2 ^ L.s := Rat.pow_pos (by decide)
    have unit : (den : Rat) * (den : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt d_pos)
    have pull : rsum l (fun a => (a.p : Rat) * (average L P (fun x => h (x ^^^ W.effect X Z a)) * 2 ^ L.s
        - average L P h * 2 ^ L.s)) = den * 2 ^ L.s * rsum l fun a =>
          (a.p : Rat) / den * (average L P (fun x => h (x ^^^ W.effect X Z a)) - average L P h) := by
      rw [← rsum_mul]
      exact rsum_congr fun a _ => by rw [Rat.div_def]; grind
    rw [pull] at value
    have := Rat.mul_le_mul_of_nonneg_right low (Rat.le_of_lt d_pos)
    refine Rat.le_of_mul_le_mul_right (c := 2 ^ L.s * 2 ^ L.r * den) ?_ (Rat.mul_pos (Rat.mul_pos s_pos r_pos) d_pos)
    generalize (rsum l fun a => _ : Rat) = V at *
    grind

/-- Compare the expected value after one operation with lower bounds `g` for each case. -/
private theorem le_oneOf (h0 : 0 < den) {X Z : Nat} {f : PauliFrame → Rat} {s : PauliFrame} {g : Nat → Rat}
    (hs : g 0 ≤ f s) (hf : ∀ a, g (W.effect X Z a) ≤ f (s.hit a)) {l : List Fault} {rest : Rat}
    (hr : (total l : Rat) / den ≤ rest) :
    rest * g 0 + rsum l (fun a => (a.p : Rat) / den * (g (W.effect X Z a) - g 0)) ≤ oneOf den f s l rest := by
  have pos (p : Nat) : 0 ≤ (p : Rat) / den :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))
  induction l generalizing rest with
  | nil =>
    have := Rat.mul_le_mul_of_nonneg_left hs (Rat.le_trans (pos 0) hr)
    rw [rsum_nil, Rat.add_zero]; exact this
  | cons a l ih =>
    have first := Rat.mul_le_mul_of_nonneg_left (hf a) (pos a.p)
    have split : (total (a :: l) : Rat) / den = (a.p : Rat) / den + (total l : Rat) / den := by
      rw [show total (a :: l) = a.p + total l from rfl, Rat.natCast_add, Rat.div_def, Rat.add_mul]; rfl
    have others := ih (rest := rest - (a.p : Rat) / den) (by grind)
    rw [rsum_cons, oneOf]
    grind

/-! ## The operations after a point of the circuit -/

/-- What is known about the operations after some point of the circuit: `X` and `Z` are the derivatives there, and `P`
bounds the distribution of what the remaining faults change in the view. -/
private structure Tail (W : Sweep) (L : Layout) (den : Nat) (view : (Nat → Bool) → Nat) (ops : List Op) (X Z P : Nat) :
    Prop where
  tracks : Tracks W (fun s => view (finish ops s).m) X Z
  lt : P < 2 ^ (L.k * 2 ^ (L.n + 1))
  le : ∀ x, lane L.k P x ≤ 2 ^ L.s
  low : ∀ {f : Nat → Rat}, (∀ x, 0 ≤ f x) → ∀ s,
    average L P (fun x => f (view (finish ops s).m ^^^ x)) ≤ outcome den (fun s => f (view s.m)) ops s

section
variable {view : (Nat → Bool) → Nat} {ops : List Op} {X Z P : Nat}

/-- At the end of the circuit there are no faults left. -/
private theorem Tail.nil (hL : layoutOk L = true) (hv : W.Views view) : Tail W L den view [] 0 0 (2 ^ L.s) where
  tracks :=
    have zero s j : view s = view s ^^^ lane W.K 0 j := by simp [lane]
    ⟨fun s => zero s.m, fun s => zero s.m, fun s => hv s.m⟩
  lt := (Under.start L hL den).1
  le := (Under.start L hL den).2.1
  low {f} hf s := by
    have := (Under.start L hL den).2.2 (fun x => f (view s.m ^^^ x)) fun x => hf _
    simp only [expect, seen_zero, Nat.xor_zero] at this
    exact this

/-- One operation, backwards. -/
private theorem Tail.back (h : Tail W L den view ops X Z P) (hL : L.s + L.r < L.k) (h0 : 0 < den) (hK : W.K = L.n + 1)
    {op : Op} (hop : ∀ l, op = .noise l → total l ≤ den) {k : Nat → Nat → Nat → Bool}
    (hb : joinBack W L den op X Z P k = true) :
    ∃ X' Z' P', Tail W L den view (op :: ops) X' Z' P' ∧ k X' Z' P' = true := by
  by_cases gate : ∀ l, op ≠ .noise l
  · have hb : W.back den op X Z [] 0 (fun X Z _ _ => k X Z P) = true := by
      cases op <;> first | exact hb | exact absurd rfl (gate _)
    obtain ⟨X', Z', ht, hb⟩ := h.tracks.gate gate hb
    refine ⟨X', Z', P, ⟨ht, h.lt, h.le, fun {f} hf s => ?_⟩, hb⟩
    have : outcome den (fun s => f (view s.m)) (op :: ops) s = outcome den (fun s => f (view s.m)) ops (op.spread s) := by
      cases op <;> first | rfl | exact absurd rfl (gate _)
    exact this ▸ h.low hf (op.spread s)
  · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by simpa using gate
    have hl := hop l rfl
    obtain ⟨lt, le, mean⟩ := settle_sound hL h0 h.lt h.le hK X Z hl
    have hb : cond (Nat.ble 0 (settle L (mixed L den P (effects W X Z l) den)))
      (k X Z (settle L (mixed L den P (effects W X Z l) den))) false = true := hb
    rw [Nat.ble_eq_true_of_le (Nat.zero_le _), cond_true] at hb
    refine ⟨X, Z, _, ⟨h.tracks, lt, le, fun {f} hf s => ?_⟩, hb⟩
    let g (e : Nat) : Rat := average L P fun x => f (view (finish ops s).m ^^^ (x ^^^ e))
    have case (a : Fault) : g (W.effect X Z a) ≤ outcome den (fun s => f (view s.m)) ops (s.hit a) := by
      have hit : view (finish ops (s.hit a)).m = view (finish ops s).m ^^^ W.effect X Z a := h.tracks.hit s a
      have := h.low hf (s.hit a)
      simp only [hit, Nat.xor_assoc, Nat.xor_comm (W.effect X Z a)] at this
      exact this
    have same : g 0 ≤ outcome den (fun s => f (view s.m)) ops s := by simpa [g] using h.low hf s
    have := le_oneOf (W := W) h0 same case (l := l) (rest := 1) (ratio_unit h0 hl).2
    simp only [g, Nat.xor_zero, Rat.one_mul] at this
    exact Rat.le_trans (mean (fun x => f (view (finish ops s).m ^^^ x)) fun x => hf _) this

/-- Some operations, backwards. -/
private theorem Tail.all (h : Tail W L den view ops X Z P) (hL : L.s + L.r < L.k) (h0 : 0 < den) (hK : W.K = L.n + 1)
    {ops' : List Op} (hop : ∀ l, .noise l ∈ ops' → total l ≤ den) {k : Nat → Nat → Nat → Bool}
    (hb : joinAll W L den ops' X Z P k = true) :
    ∃ X' Z' P', Tail W L den view (ops' ++ ops) X' Z' P' ∧ k X' Z' P' = true := by
  induction ops' generalizing k with
  | nil => exact ⟨X, Z, P, h, hb⟩
  | cons op ops' ih =>
    obtain ⟨X₁, Z₁, P₁, h₁, hb₁⟩ := ih (fun l hl => hop l (List.mem_cons_of_mem _ hl)) hb
    exact h₁.back hL h0 hK (fun l e => hop l (e ▸ List.mem_cons_self)) hb₁

/-- All stretches, backwards. -/
private theorem Joined.tail (h : Joined W L den ops X Z P) (hL : layoutOk L = true) (h0 : 0 < den) (hK : W.K = L.n + 1)
    (hv : W.Views view) (hop : ∀ l, .noise l ∈ ops → total l ≤ den) : Tail W L den view ops X Z P := by
  induction h with
  | done => exact .nil hL hv
  | more h _ ih =>
    obtain ⟨X₁, Z₁, P₁, ht, hk⟩ := (ih fun l hl => hop l (List.mem_append_right _ hl)).all (layoutOk_sound hL).1 h0 hK
      (fun l hl => hop l (List.mem_append_left _ hl)) h
    simp only [Bool.and_eq_true, Nat.beq_eq] at hk
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hk
    exact ht

end

/-! ## What the decoder sees -/

/-- XOR of the names of the sets in which an odd number of the results is inverted.  The sets are numbered from `d` on. -/
private def named (name : Nat → Nat) (m : Nat → Bool) : List (List Nat) → Nat → Nat
  | [], _ => 0
  | l :: ls, d => (if odd m l then name d else 0) ^^^ named name m ls (d + 1)

/-- Inversions add up. -/
private theorem named_xor (name : Nat → Nat) (m m' : Nat → Bool) (sets : List (List Nat)) (d : Nat) :
    named name (fun i => m i ^^ m' i) sets d = named name m sets d ^^^ named name m' sets d := by
  induction sets generalizing d with
  | nil => exact (Nat.xor_self 0).symm
  | cons l sets ih =>
    have : (if (odd m l ^^ odd m' l) = true then name d else 0) =
        (if odd m l then name d else 0) ^^^ if odd m' l then name d else 0 := by
      cases odd m l <;> cases odd m' l <;> simp
    rw [named, odd_xor, ih, this, named, named]; ac_rfl

/-- One name is added for each result in a set. -/
private theorem lane_names {K v : Nat} (h : v < 2 ^ K) (R i : Nat) (l : List Nat) :
    lane K (l.foldr (fun i R => mix K R i v) R) i = lane K R i ^^^ if odd (i == ·) l then v else 0 := by
  induction l with
  | nil => simp
  | cons j l ih =>
    show lane K (mix K (l.foldr (fun i R => mix K R i v) R) j v) i =
      lane K R i ^^^ if (i == j) ^^ odd (i == ·) l then v else 0
    rw [lane_mix h, ih, Nat.xor_assoc]
    congr 1
    by_cases e : i = j <;> cases odd (i == ·) l <;> simp [e]

/-- The lanes that `nameAll` leaves. -/
private theorem lane_nameAll {K : Nat} {name : Nat → Nat} (h : ∀ d, name d < 2 ^ K) (sets : List (List Nat))
    (d R i : Nat) : lane K (nameAll K name sets d R) i = lane K R i ^^^ named name (i == ·) sets d := by
  induction sets generalizing d R with
  | nil => simp [nameAll, named]
  | cons l sets ih => rw [nameAll, ih, lane_names (h d), named, Nat.xor_assoc]

/-- A selection of the detectors is made up of the names of the flipped ones. -/
private theorem select_parities (sel : List Nat) (m : Nat → Bool) (sets : List (List Nat)) (d : Nat) :
    select sel (parities m sets <<< d) = named (fun d => select sel (1 <<< d)) m sets d := by
  induction sets generalizing d with
  | nil => rw [parities, Nat.zero_shiftLeft, select_zero]; rfl
  | cons l sets ih =>
    rw [parities_cons, Nat.shiftLeft_xor_distrib, ← Nat.shiftLeft_add, Nat.add_comm 1 d, select_xor, ih, named]
    cases odd m l
    · simp [select_zero]
    · rfl

/-- What a decoder sees of the results of a circuit. -/
def sight (C : Circuit) (L : Layout) (m : Nat → Bool) : Nat :=
  seen L.sel (parities m C.detectors) (parities m C.observables)

/-- With one observable, the view is made up of names, too. -/
private theorem sight_eq {C : Circuit} (ho : C.observables.length = 1) (hn : L.sel.length = L.n) (m : Nat → Bool) :
    sight C L m = named (fun d => select L.sel (1 <<< d)) m C.detectors 0 ^^^
      named (fun _ => 2 ^ L.n) m C.observables 0 := by
  obtain ⟨o, ho⟩ := List.length_eq_one_iff.1 ho
  have both := seen_xor L.sel (parities m C.detectors) 0 0 (parities m [o])
  have dets := seen_eq_add L.sel (parities m C.detectors) 0
  have obs := seen_eq_add L.sel 0 (parities m [o])
  rw [Nat.xor_zero, Nat.zero_xor] at both
  rw [sight, ho, both, dets, obs, ← select_parities, Nat.shiftLeft_zero, named, named, parities_cons, hn]
  cases odd m o <;> simp [parities, select_zero]

/-- `viewsOk` says that `W.results` belongs to the view. -/
theorem viewsOk_sound {C : Circuit} (ho : C.observables.length = 1) (hn : L.sel.length = L.n)
    (h : viewsOk C W L = true) : W.K = L.n + 1 ∧ W.Views (sight C L) := by
  simp only [viewsOk, Bool.and_eq_true, Nat.beq_eq] at h
  obtain ⟨hK, hR⟩ := h
  have hR : W.results = nameAll W.K (fun _ => 2 ^ L.n) C.observables 0
    (nameAll W.K (fun d => select L.sel (1 <<< d)) C.detectors 0 0) := hR
  refine ⟨hK, fun m i => ?_⟩
  have flip : invert m [i] = fun j => m j ^^ (i == j) := by
    funext j; by_cases e : j = i <;> simp [invert, e, Bool.beq_eq_decide_eq, Ne.symm]
  have dets (d : Nat) : select L.sel (1 <<< d) < 2 ^ W.K :=
    hK ▸ Nat.lt_of_lt_of_le (select_lt ..) (hn ▸ Nat.pow_le_pow_right Nat.two_pos (Nat.le_succ _))
  have obs (_ : Nat) : 2 ^ L.n < 2 ^ W.K := hK ▸ Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self _)
  rw [sight_eq ho hn, sight_eq ho hn, flip, named_xor, named_xor, hR, lane_nameAll obs, lane_nameAll dets]
  simp only [lane, Nat.zero_shiftRight, Nat.zero_mod, Nat.zero_xor]
  ac_rfl

/-- What `properOk` says. -/
theorem properOk_sound {C : Circuit} (h : C.properOk = true) :
    0 < C.den ∧ C.observables.length = 1 ∧ ∀ l, .noise l ∈ C.ops → total l ≤ C.den := by
  simp only [Circuit.properOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, List.all_eq_true] at h
  exact ⟨h.1.1, h.1.2, fun l hl => Nat.le_of_ble_eq_true (h.2 _ hl)⟩

/-- **The table of a circuit.**  Each entry is a lower bound for the probability of its view. -/
theorem Joined.covers {C : Circuit} (hL : layoutOk L = true) (hC : C.properOk = true) (hV : viewsOk C W L = true)
    {X Z P : Nat} (h : Joined W L C.den C.ops X Z P) : Covers L C.expect P := by
  obtain ⟨h0, ho, hop⟩ := properOk_sound hC
  obtain ⟨hK, hv⟩ := viewsOk_sound ho (layoutOk_sound hL).2 hV
  have tail := h.tail hL h0 hK hv hop
  refine ⟨tail.lt, tail.le, fun f hf => ?_⟩
  have start : sight C L PauliFrame.none.m = 0 := by
    have := (sight_eq ho (layoutOk_sound hL).2 PauliFrame.none.m)
    have zero := named_xor (fun d => select L.sel (1 <<< d)) PauliFrame.none.m PauliFrame.none.m C.detectors 0
    have zero' := named_xor (fun _ => 2 ^ L.n) PauliFrame.none.m PauliFrame.none.m C.observables 0
    simp only [Bool.xor_self, Nat.xor_self] at zero zero'
    rw [this]
    show named _ (fun _ => false) _ _ ^^^ named _ (fun _ => false) _ _ = 0
    rw [zero, zero']; rfl
  have := tail.low hf .none
  simp only [finish_none, start, Nat.zero_xor] at this
  exact this

/-! ## A circuit is a trial -/

/-- Expected values after one operation grow with the values. -/
private theorem oneOf_mono (h0 : 0 < den) {f g : PauliFrame → Rat} (hf : ∀ s, f s ≤ g s) (s : PauliFrame)
    {l : List Fault} {rest : Rat} (hr : (total l : Rat) / den ≤ rest) : oneOf den f s l rest ≤ oneOf den g s l rest := by
  have pos (p : Nat) : 0 ≤ (p : Rat) / den :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))
  induction l generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left (hf s) (Rat.le_trans (pos 0) hr)
  | cons a l ih =>
    have split : (total (a :: l) : Rat) / den = (a.p : Rat) / den + (total l : Rat) / den := by
      rw [show total (a :: l) = a.p + total l from rfl, Rat.natCast_add, Rat.div_def, Rat.add_mul]; rfl
    have first := Rat.mul_le_mul_of_nonneg_left (hf (s.hit a)) (pos a.p)
    have others := ih (rest := rest - (a.p : Rat) / den) (by grind)
    exact Rat.le_trans (Rat.add_le_add_right.2 first) (Rat.add_le_add_left.2 others)

/-- So do expected values at the end of a circuit. -/
private theorem outcome_mono (h0 : 0 < den) {f g : PauliFrame → Rat} (hf : ∀ s, f s ≤ g s) {ops : List Op}
    (hop : ∀ l, .noise l ∈ ops → total l ≤ den) (s : PauliFrame) : outcome den f ops s ≤ outcome den g ops s := by
  induction ops generalizing s with
  | nil => exact hf s
  | cons op ops ih =>
    have ih := ih fun l hl => hop l (List.mem_cons_of_mem _ hl)
    cases op with
    | noise l => exact oneOf_mono h0 ih s (ratio_unit h0 (hop l List.mem_cons_self)).2
    | _ => exact ih _

/-- The expected value of the opposite after one operation. -/
private theorem oneOf_other (den : Nat) (f : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den (fun s => 1 - f s) s l rest = rest - oneOf den f s l rest := by
  induction l generalizing rest with
  | nil => simp only [oneOf]; grind
  | cons a l ih => simp only [oneOf, ih]; grind

/-- The expected value of the opposite at the end of a circuit. -/
private theorem outcome_other (den : Nat) (f : PauliFrame → Rat) (ops : List Op) (s : PauliFrame) :
    outcome den (fun s => 1 - f s) ops s = 1 - outcome den f ops s := by
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | noise l => rw [outcome, outcome, funext ih, oneOf_other]
    | _ => exact ih _

end Exact

/-- The outcomes of a circuit with one observable. -/
def Circuit.Occurs (C : Circuit) (s l : Nat) : Prop := s < 2 ^ C.detectors.length ∧ l < 2

/-- A noisy circuit describes a trial.  Its logical error rate is the error rate in this trial, by definition. -/
theorem Circuit.trial {C : Circuit} (h : C.properOk = true) : Trial C.expect C.Occurs := by
  obtain ⟨h0, ho, hop⟩ := Exact.properOk_sound h
  refine ⟨fun h => ?_, fun f => Exact.outcome_other ..⟩
  refine Exact.outcome_mono h0 (fun s => h _ _ ⟨Tables.parities_lt .., ?_⟩) hop _
  have := Tables.parities_lt s.m C.observables
  rwa [ho] at this

/-! ## Detectors that never fire

If the noise only flips bits, some detectors are never flipped, and no edge of the matching graph ends at them.  Should
one of them fire, a decoder that keeps the matching contract may answer anything.  So a theorem about such decoders needs
to know that this does not happen. -/

namespace Exact
open Sweep
variable {den : Nat}

/-- One operation, backwards.  No fault may flip a followed detector. -/
noncomputable def quietBack (W : Sweep) (op : Op) (X Z : Nat) (k : Nat → Nat → Bool) : Bool :=
  match op with
  | .noise l => cond (l.all fun a => Nat.beq (W.effect X Z a) 0) (k X Z) false
  | op => W.back 1 op X Z [] 0 fun X Z _ _ => k X Z

/-- All operations, from the last to the first. -/
noncomputable def quietAll (W : Sweep) (ops : List Op) : Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun X Z k => k X Z) (fun op _ ih X Z k => ih X Z fun X Z => quietBack W op X Z k) ops

/-- A backward pass that follows the detectors `dead`. -/
def quietSweep (C : Circuit) (dead : List Nat) : Sweep :=
  { K := dead.length, w := 0, count := 0, keep := 0, edges := .leaf, guard := 0,
    results := nameAll dead.length (fun d => select dead (Nat.shiftLeft 1 d)) C.detectors 0 0 }

/-- No fault of the circuit flips one of the detectors `dead`. -/
noncomputable def quietOk (C : Circuit) (dead : List Nat) : Bool :=
  dead.isEmpty || quietAll (quietSweep C dead) C.ops 0 0 fun _ _ => true

/-- `oneOf_mono`, where only the frames after one of the faults matter. -/
private theorem oneOf_mono_at (h0 : 0 < den) {f g : PauliFrame → Rat} {s : PauliFrame} (hs : f s ≤ g s) {l : List Fault}
    (hl : ∀ a ∈ l, f (s.hit a) ≤ g (s.hit a)) {rest : Rat} (hr : (total l : Rat) / den ≤ rest) :
    oneOf den f s l rest ≤ oneOf den g s l rest := by
  have pos (p : Nat) : 0 ≤ (p : Rat) / den :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))
  induction l generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left hs (Rat.le_trans (pos 0) hr)
  | cons a l ih =>
    have split : (total (a :: l) : Rat) / den = (a.p : Rat) / den + (total l : Rat) / den := by
      rw [show total (a :: l) = a.p + total l from rfl, Rat.natCast_add, Rat.div_def, Rat.add_mul]; rfl
    have first := Rat.mul_le_mul_of_nonneg_left (hl a List.mem_cons_self) (pos a.p)
    have others := ih (fun b hb => hl b (List.mem_cons_of_mem _ hb)) (rest := rest - (a.p : Rat) / den) (by grind)
    exact Rat.le_trans (Rat.add_le_add_right.2 first) (Rat.add_le_add_left.2 others)

/-- If no fault changes the view `V`, only frames with the view of the run without faults matter at the end. -/
private theorem quiet_mono {W : Sweep} (h0 : 0 < den) {V : PauliFrame → Nat} {ops : List Op}
    (hop : ∀ l, .noise l ∈ ops → total l ≤ den) {X Z : Nat} (hT : Tracks W V X Z) {k : Nat → Nat → Bool}
    (hq : quietAll W ops X Z k = true) :
    (∃ X' Z', Tracks W (fun s => V (finish ops s)) X' Z' ∧ k X' Z' = true) ∧
      ∀ (f g : PauliFrame → Rat) (s : PauliFrame), (∀ t, V t = V (finish ops s) → f t ≤ g t) →
        outcome den f ops s ≤ outcome den g ops s := by
  induction ops generalizing k with
  | nil => exact ⟨⟨X, Z, hT, hq⟩, fun f g s h => h s rfl⟩
  | cons op ops ih =>
    obtain ⟨⟨X₁, Z₁, hT₁, hk⟩, mono⟩ := ih (fun l hl => hop l (List.mem_cons_of_mem _ hl)) (k := fun X Z => quietBack W op X Z k) hq
    by_cases gate : ∀ l, op ≠ .noise l
    · have hk : W.back 1 op X₁ Z₁ [] 0 (fun X Z _ _ => k X Z) = true := by
        cases op <;> first | exact hk | exact absurd rfl (gate _)
      obtain ⟨X₂, Z₂, hT₂, hk⟩ := hT₁.gate gate hk
      refine ⟨⟨X₂, Z₂, hT₂, hk⟩, fun f g s h => ?_⟩
      cases op <;> first | exact mono f g _ h | exact absurd rfl (gate _)
    · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by
        cases op <;> first | exact ⟨_, rfl⟩ | exact absurd (fun l h => nomatch h) gate
      cases e : l.all fun a => Nat.beq (W.effect X₁ Z₁ a) 0 with
      | false => rw [quietBack, e] at hk; cases hk
      | true =>
        rw [quietBack, e] at hk
        refine ⟨⟨X₁, Z₁, hT₁, hk⟩, fun f g s h => ?_⟩
        refine oneOf_mono_at h0 (mono f g s h) (fun a ha => mono f g _ fun t ht => h t (ht.trans ?_))
          (ratio_unit h0 (hop l List.mem_cons_self)).2
        exact (hT₁.hit s a).trans (by rw [Nat.eq_of_beq_eq_true (List.all_eq_true.1 e a ha), Nat.xor_zero]; rfl)

/-- `quietSweep` reads the detectors `dead`. -/
private theorem quiet_tracks (C : Circuit) (dead : List Nat) :
    Tracks (quietSweep C dead) (fun s => select dead (parities s.m C.detectors)) 0 0 := by
  have names (m : Nat → Bool) := select_parities dead m C.detectors 0
  simp only [Nat.shiftLeft_zero] at names
  have views (m : Nat → Bool) (i : Nat) : select dead (parities (invert m [i]) C.detectors) =
      select dead (parities m C.detectors) ^^^ lane dead.length (quietSweep C dead).results i := by
    have flip : invert m [i] = fun j => m j ^^ (i == j) := by
      funext j; by_cases e : j = i <;> simp [invert, e, Bool.beq_eq_decide_eq, Ne.symm]
    rw [names, names, flip, named_xor]
    show _ = _ ^^^ lane dead.length (nameAll dead.length (fun d => select dead (1 <<< d)) C.detectors 0 0) i
    rw [lane_nameAll fun d => select_lt ..]
    simp [lane]
  have zero (s : PauliFrame) (j : Nat) : select dead (parities s.m C.detectors) =
      select dead (parities s.m C.detectors) ^^^ lane dead.length 0 j := by simp [lane]
  exact ⟨fun s => zero s, fun s => zero s, fun s => views s.m⟩

/-- Without faults, no detector fires. -/
private theorem quiet_none (C : Circuit) (dead : List Nat) :
    select dead (parities PauliFrame.none.m C.detectors) = 0 := by
  have names := select_parities dead PauliFrame.none.m C.detectors 0
  have zero := named_xor (fun d => select dead (1 <<< d)) PauliFrame.none.m PauliFrame.none.m C.detectors 0
  simp only [Bool.xor_self, Nat.xor_self] at zero
  rw [Nat.shiftLeft_zero] at names
  exact names.trans zero

end Exact

/-- The outcomes in which the detectors `dead` do not fire. -/
def Circuit.Quietly (C : Circuit) (dead : List Nat) (s l : Nat) : Prop := C.Occurs s l ∧ select dead s = 0

/-- **Silent detectors.**  If no fault flips them, these outcomes are all there are. -/
theorem Circuit.trial_quiet {C : Circuit} (h : C.properOk = true) {dead : List Nat} (hq : Exact.quietOk C dead = true) :
    Trial C.expect (C.Quietly dead) := by
  have all := C.trial h
  refine ⟨fun {f g} hf => ?_, all.other⟩
  cases dead with
  | nil => exact all.mono fun s l hs => hf s l ⟨hs, rfl⟩
  | cons d dead =>
    obtain ⟨h0, ho, hop⟩ := Exact.properOk_sound h
    refine (Exact.quiet_mono h0 hop (Exact.quiet_tracks C (d :: dead)) hq).2 _ _ _ fun t ht => hf _ _ ⟨⟨Tables.parities_lt .., ?_⟩, ?_⟩
    · have := Tables.parities_lt t.m C.observables
      rwa [ho] at this
    · rw [Sweep.finish_none] at ht
      exact ht.trans (Exact.quiet_none C (d :: dead))

end LerProof
