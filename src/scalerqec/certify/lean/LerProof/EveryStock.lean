import LerProof.EveryScore
/-!
# The tables of a word, from the tables of arcs

The tables of arcs say how likely an arc is that loses at most `-13`, `-12`, … (`upTo`).  `Kit.tee` needs the same in other units, and `Kit.aitch` a sum in which each arc has the factor
`2 ^ (- loss)`.  By `rows_le` this is a sum over the row, and `Kit.stocked` goes through a row once, from its end, and compares each number.
-/
namespace LerProof
open DecoderProof
open Memory (add_le raise raise_nonneg raise_sum raise_add)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

namespace Word

/-- The rest of a row that rises, each step with its factor: `p` is the number before it, and the factor is `2 ^ (J - i)` for the number `i`. -/
def rest (J : Nat) : Nat → Nat → List Nat → Nat
  | _, _, [] => 0
  | i, p, x :: xs => 2 ^ (J - i) * (x - p) + rest J (i + 1) x xs

theorem rest_sum (J : Nat) (xs : List Nat) : ∀ i p, rest J i p xs = nsum (List.range xs.length) fun j => 2 ^ (J - (i + j)) * ((p :: xs).getD (j + 1) 0 - (p :: xs).getD j 0) := by
  induction xs with
  | nil => intro i p; rfl
  | cons x xs ih =>
    intro i p
    rw [rest, ih, List.length_cons, List.range_succ_eq_map, nsum_cons, Memory.nsum_map]
    congr 1
    refine nsum_congr fun j _ => ?_
    rw [show i + 1 + j = i + (j + 1) by omega]; rfl

/-- What is left after the number `i`. -/
def drop (J : Nat) (r : List Nat) (i : Nat) : Nat := 2 ^ (J - (i + 1)) * r.getD (i + 1) 0 + rest J (i + 2) (r.getD (i + 1) 0) (r.drop (i + 2))

variable (K : Kit)

/-- The number `i` of a row is small enough, and `g` is what is left after it. -/
noncomputable def Kit.fits (U J : Nat) (e : Nat × Nat) (i x g : Nat) : Bool :=
  force (K.R e / 2 ^ (2 * K.b * i)) fun z => Nat.ble (x * K.Ut) (z % 2 ^ K.b * U) && Nat.ble (g * (2 ^ 13 * K.Uh)) (z / 2 ^ K.b % 2 ^ K.b * (U * 2 ^ J))

/-- All numbers of a row, from its end. -/
noncomputable def Kit.along (U J : Nat) (e : Nat × Nat) (xs : List Nat) : Nat → Nat → (Nat → Bool) → Bool :=
  xs.rec (fun i x k => K.fits U J e i x 0 && k 0) fun x' _ more i x k => more (i + 1) x' fun g => force (2 ^ (J - (i + 1))) fun w => K.fits U J e i x (w * x' + g) && force (w * (x' - x) + g) k

/-- **A row of the tables of arcs is in the tables of the word.** -/
noncomputable def Kit.stocked (U : Nat) (r : List Nat) (e : Nat × Nat) (J : Nat) : Bool := K.along U J e (r.tail.take J) 0 (r.getD 0 0) fun _ => true

variable {K} {U J : Nat} {e : Nat × Nat}

theorem along_spec (xs : List Nat) : ∀ {i x : Nat} {k : Nat → Bool}, K.along U J e xs i x k = true → k (rest J (i + 1) x xs) = true ∧
    ∀ m < xs.length, K.fits U J e (i + m) ((x :: xs).getD m 0) (2 ^ (J - (i + m + 1)) * (x :: xs).getD (m + 1) 0 + rest J (i + m + 2) ((x :: xs).getD (m + 1) 0) ((x :: xs).drop (m + 2))) = true := by
  induction xs with
  | nil => intro i x k h; exact ⟨((Bool.and_eq_true _ _).mp h).2, nofun⟩
  | cons x' xs ih =>
    intro i x k h
    obtain ⟨here, more⟩ := ih (show K.along U J e xs (i + 1) x' (fun g => force _ _) = true from h)
    simp only [force_eq, Bool.and_eq_true] at here
    refine ⟨here.2, fun m hm => ?_⟩
    obtain _ | m := m
    · exact here.1
    · have := more m (by rw [List.length_cons] at hm; omega)
      rw [show i + 1 + m = i + (m + 1) by omega] at this
      exact this

theorem along_last (xs : List Nat) : ∀ {i x : Nat} {k : Nat → Bool}, K.along U J e xs i x k = true → K.fits U J e (i + xs.length) ((x :: xs).getD xs.length 0) 0 = true := by
  induction xs with
  | nil => intro i x k h; exact ((Bool.and_eq_true _ _).mp h).1
  | cons x' xs ih =>
    intro i x k h
    have := ih (show K.along U J e xs (i + 1) x' (fun g => force _ _) = true from h)
    rw [List.length_cons, show i + (xs.length + 1) = i + 1 + xs.length by omega]; exact this

/-- **What the tables of the word say**, if a row says how likely the arcs are that lose at most `j - 13`. -/
theorem stocked_spec {r : List Nat} (long : J < r.length) (h : K.stocked U r e J = true) (U₀ : 0 < U) (u₀ : 0 < K.Ut ∧ 0 < K.Uh) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {l : List (Int × List Nat)}
    (is : ∀ j ≤ J, upTo q l ((j : Int) - 13) * U ≤ (r.getD j 0 : Rat)) {i : Nat} (hi : i ≤ J) :
    upTo q l ((i : Int) - 13) ≤ (K.tee e i : Rat) / K.Ut ∧
      (rsum l fun t => if (i : Int) - 13 < t.1 ∧ t.1 < (J : Int) - 12 then wgt q t.2 * raise 2 (1 / 2) (-t.1) else 0) ≤ (K.aitch e i : Rat) / K.Uh := by
  obtain ⟨x, r, rfl⟩ : ∃ x xs, r = x :: xs := by
    cases r with
    | nil => exact absurd long (Nat.not_lt_zero _)
    | cons x xs => exact ⟨x, xs, rfl⟩
  have len : (r.take J).length = J := by rw [List.length_take]; rw [List.length_cons] at long; omega
  have U' : (0 : Rat) < U := by exact_mod_cast U₀
  have same {m : Nat} (hm : m ≤ J) : (x :: r.take J).getD m 0 = (x :: r).getD m 0 := by
    obtain _ | m := m
    · rfl
    · simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_succ]; rw [List.getElem?_take_of_lt (by omega)]
  have far (m : Nat) : ((x :: r.take J).drop (i + 2)).getD m 0 = (x :: r.take J).getD (i + 2 + m) 0 := by
    simp only [List.getD_eq_getElem?_getD, List.getElem?_drop]
  -- the numbers of the row
  have fit : ∃ g, K.fits U J e i ((x :: r).getD i 0) g = true ∧ (i < J → g = nsum (List.range (J - i)) fun j => 2 ^ (J - (i + 1 + j)) * if j = 0 then (x :: r).getD (i + 1) 0 else
      (x :: r).getD (i + 1 + j) 0 - (x :: r).getD (i + j) 0) := by
    have all := along_spec (r.take J) (show K.along U J e (r.take J) 0 x (fun _ => true) = true from h)
    have last := along_last (r.take J) (show K.along U J e (r.take J) 0 x (fun _ => true) = true from h)
    rw [len] at last
    by_cases lt : i < J
    · have := all.2 i (by rw [len]; exact lt)
      rw [same hi, same (show i + 1 ≤ J by omega), Nat.zero_add] at this
      refine ⟨_, this, fun _ => ?_⟩
      rw [rest_sum, show J - i = ((x :: r.take J).drop (i + 2)).length + 1 by rw [List.length_drop, List.length_cons, len]; omega, List.range_succ_eq_map, nsum_cons, Memory.nsum_map, if_pos rfl]
      congr 1
      refine nsum_congr fun j hj => ?_
      have hj := List.mem_range.1 hj
      rw [List.length_drop, List.length_cons, len] at hj
      rw [if_neg (by omega), show i + 1 + (j + 1) = i + 2 + j by omega, show i + (j + 1) = i + 1 + j by omega]
      congr 2
      · rw [← same (show i + 2 + j ≤ J by omega), ← far]; rfl
      · obtain _ | j := j
        · rfl
        · rw [← same (show i + 1 + (j + 1) ≤ J by omega), show i + 1 + (j + 1) = i + 2 + j by omega, ← far]; rfl
    · obtain rfl : i = J := by omega
      rw [Nat.zero_add, same (Nat.le_refl _)] at last
      exact ⟨0, last, fun h => absurd h lt⟩
  obtain ⟨g, fit, is_g⟩ := fit
  rw [Kit.fits, force_eq, Bool.and_eq_true] at fit
  have f₁ := Nat.le_of_ble_eq_true fit.1
  have f₂ := Nat.le_of_ble_eq_true fit.2
  have t₀ : (0 : Rat) < K.Ut := by exact_mod_cast u₀.1
  have h₀ : (0 : Rat) < K.Uh := by exact_mod_cast u₀.2
  have cancel {a b c : Rat} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 hc))
    rwa [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hc), Rat.mul_one, Rat.mul_one] at this
  constructor
  · refine le_over t₀ (cancel U' ?_)
    have a := Rat.mul_le_mul_of_nonneg_right (is i hi) (Rat.le_of_lt t₀)
    have b : ((x :: r).getD i 0 : Rat) * K.Ut ≤ (K.tee e i : Rat) * U := by exact_mod_cast f₁
    grind
  · refine le_over h₀ (cancel U' ?_)
    let D (j : Nat) : Nat := if j = 0 then (x :: r).getD (i + 1) 0 else (x :: r).getD (i + 1 + j) 0 - (x :: r).getD (i + j) 0
    have two₀ : (0 : Rat) ≤ 2 := by grind
    have half₀ : (0 : Rat) ≤ 1 / 2 := by grind
    have inv : (2 : Rat) * (1 / 2) = 1 := by grind
    have i₀ : (0 : Rat) ≤ (U : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 U')
    -- the row rises from number to number
    have rises : ∀ j, (x :: r).getD (i + 1 + j) 0 ≤ nsum (List.range (j + 1)) D := by
      intro j
      induction j with
      | zero => exact Nat.le_refl _
      | succ j ih =>
        rw [List.range_succ, nsum_append, nsum_cons, nsum_nil]
        have : D (j + 1) = (x :: r).getD (i + 1 + (j + 1)) 0 - (x :: r).getD (i + (j + 1)) 0 := if_neg (by omega)
        rw [this, show i + (j + 1) = i + 1 + j by omega]; omega
    have key := rows_le q₀ (φ := fun j => raise 2 (1 / 2) (-((i : Int) - 12 + j))) (fun j => raise_nonneg two₀ half₀ _) (fun j => by
        have := raise_add inv (-((i : Int) - 12 + (j + 1 : Nat))) 1
        rw [show -((i : Int) - 12 + (j + 1 : Nat)) + ((1 : Nat) : Int) = -((i : Int) - 12 + j) by omega] at this
        (try dsimp only); rw [this]
        have := raise_nonneg two₀ half₀ (-((i : Int) - 12 + (j + 1 : Nat)))
        have e : (2 : Rat) ^ 1 = 2 := by rw [Rat.pow_succ, Rat.pow_zero, Rat.one_mul]
        rw [e]; grind) (l := l) (D := fun j => (D j : Rat) * (U : Rat)⁻¹) (L := (i : Int) - 12) (J - i) fun j hj => by
      have a := is (i + 1 + j) (by omega)
      have b : ((x :: r).getD (i + 1 + j) 0 : Rat) ≤ (nsum (List.range (j + 1)) D : Nat) := Rat.natCast_le_natCast.2 (rises j)
      rw [nsum_cast] at b
      have c := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans a b) i₀
      rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt U'), Rat.mul_one, Rat.mul_comm (rsum _ _), ← rsum_mul] at c
      rw [show ((i + 1 + j : Nat) : Int) - 13 = (i : Int) - 12 + j by omega] at c
      exact Rat.le_trans c (le_of_same (rsum_congr fun _ _ => Rat.mul_comm _ _))
    have left : (rsum l fun t => if (i : Int) - 13 < t.1 ∧ t.1 < (J : Int) - 12 then wgt q t.2 * raise 2 (1 / 2) (-t.1) else 0) =
        rsum l fun t => if (i : Int) - 12 ≤ t.1 ∧ t.1 < (i : Int) - 12 + (J - i : Nat) then raise 2 (1 / 2) (-((i : Int) - 12 + (t.1 - ((i : Int) - 12)).toNat)) * wgt q t.2 else 0 := by
      refine rsum_congr fun t _ => ?_
      by_cases c : (i : Int) - 13 < t.1 ∧ t.1 < (J : Int) - 12
      · rw [if_pos c, if_pos (by omega), Rat.mul_comm]; congr 2; omega
      · rw [if_neg c, if_neg (by omega)]
    rw [left]
    have p₀ : (0 : Rat) < ((2 ^ J : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos J
    refine cancel p₀ ?_
    have b : (g : Rat) * ((2 ^ 13 : Nat) * K.Uh) ≤ (K.aitch e i : Rat) * (U * (2 ^ J : Nat)) := by exact_mod_cast f₂
    have sum : (rsum (List.range (J - i)) fun j => raise 2 (1 / 2) (-((i : Int) - 12 + j)) * ((D j : Rat) * (U : Rat)⁻¹)) * (U * ((2 ^ J : Nat) : Rat)) ≤ (g : Rat) * (2 ^ 13 : Nat) := by
      by_cases lt : i < J
      · rw [is_g lt, nsum_cast, Rat.mul_comm (rsum _ _), ← rsum_mul, Rat.mul_comm (rsum _ _), ← rsum_mul]
        refine le_of_same (rsum_congr fun j hj => ?_)
        have hj := List.mem_range.1 hj
        have cast (j : Nat) : ((2 ^ j : Nat) : Rat) = (2 : Rat) ^ j := by rw [Rat.natCast_pow]; rfl
        have step := raise_add inv (-((i : Int) - 12 + j)) J
        rw [show -((i : Int) - 12 + j) + (J : Int) = ((13 + (J - (i + 1 + j)) : Nat) : Int) by omega] at step
        have pow : raise 2 (1 / 2) ((13 + (J - (i + 1 + j)) : Nat) : Int) = (2 : Rat) ^ 13 * 2 ^ (J - (i + 1 + j)) := by
          unfold raise; rw [if_pos (by omega), Int.toNat_natCast, LerProof.pow_add]
        rw [pow] at step
        have e := Rat.mul_inv_cancel _ (Rat.ne_of_gt U')
        rw [Rat.natCast_mul, cast, cast, cast]
        show _ = _ * (_ * ((D j : Nat) : Rat))
        generalize raise 2 (1 / 2) (-((i : Int) - 12 + j)) = z at *
        generalize ((D j : Nat) : Rat) = D' at *
        rw [show (U : Rat) * 2 ^ J * (z * (D' * (U : Rat)⁻¹)) = z * 2 ^ J * D' * ((U : Rat) * (U : Rat)⁻¹) by grind, e, ← step]; grind
      · rw [show J - i = 0 by omega, List.range_zero, rsum_nil, Rat.zero_mul]
        exact Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg
    have c₁ := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right key (Rat.mul_nonneg (Rat.le_of_lt U') (Rat.le_of_lt p₀))) (Rat.le_of_lt h₀)
    have c₂ := Rat.mul_le_mul_of_nonneg_right sum (Rat.le_of_lt h₀)
    have c₃ := Rat.le_trans c₁ (Rat.le_trans c₂ (Rat.le_trans (le_of_same (Rat.mul_assoc _ _ _)) b))
    refine Rat.le_trans (le_of_same ?_) (Rat.le_trans c₃ (le_of_same ?_)) <;> grind
end Word
end LerProof
