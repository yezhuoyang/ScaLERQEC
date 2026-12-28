import LerProof.Ties
import LerProof.SoundCluster
/-!
# The test for the union bound that counts a tie once

`tiesOk` compares the bound `tiesBound` of `Ties` with a fraction, in whole numbers, as `unionOk` does it for the bound of
`Union`.  `ties_of_counted` is the theorem for a circuit whose logical operators have been counted (`Cluster.Counted`) and
whose symptoms are independent (`Independent`).
-/
namespace LerProof
open DecoderProof
open scoped LerProof

namespace Halves

/-- What `n` operators with `w` symptoms add to the bound for `q = a / b`, times `b ^ K`: more than half of the operator,
and exactly half of it if `w` is even. -/
noncomputable def tiesTerm (a b K w n : Nat) : Nat :=
  Nat.add
    (Nat.mul (Nat.mul n (binomial w (Nat.succ (Nat.div w 2))))
      (Nat.mul (Nat.pow a (Nat.succ (Nat.div w 2))) (Nat.pow b (Nat.sub K (Nat.succ (Nat.div w 2))))))
    (if! (Nat.beq (Nat.mod w 2) 0) then
      Nat.mul (Nat.mul n (binomial (Nat.sub w 1) (Nat.sub (Nat.div w 2) 1)))
        (Nat.mul (Nat.pow a (Nat.div w 2)) (Nat.pow b (Nat.sub K (Nat.div w 2))))
    else 0)

/-- **The test for the kernel**: `tiesBound (a / b) (c / b) top N ≤ x / y`, with both sides multiplied by `y * b ^ K * K!`.
-/
noncomputable def tiesOk (a b c top : Nat) (N : Nat → Nat) (x y : Nat) : Bool :=
  let K := Nat.div (Nat.add top 2) 2
  let F := factorial K
  let S := tot (Nat.succ top) fun w => tiesTerm a b K w (N w)
  Nat.ble 1 b && Nat.ble 1 y
    && Nat.ble (Nat.mul y (Nat.add (Nat.mul F S) (Nat.pow c K))) (Nat.mul x (Nat.mul (Nat.pow b K) F))

private theorem factorial_pos (n : Nat) : 0 < factorial n := by
  induction n with
  | zero => exact Nat.one_pos
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

private theorem ratio_pow (a b k : Nat) : ((a : Rat) / b) ^ k = (a : Rat) ^ k / (b : Rat) ^ k := by
  induction k with
  | zero => simp only [Rat.pow_zero]; grind
  | succ k ih => simp only [Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]; grind

private theorem power_ratio (c b K : Nat) : power ((c : Rat) / b) K = (c : Rat) ^ K / ((b : Rat) ^ K * factorial K) := by
  induction K with
  | zero => rw [show factorial 0 = 1 from rfl]; simp only [power, Rat.pow_zero, Rat.natCast_ofNat]; grind
  | succ K ih =>
    have : ((factorial (K + 1) : Nat) : Rat) = ((K : Rat) + 1) * factorial K := by
      rw [show factorial (K + 1) = (K + 1) * factorial K from rfl, Rat.natCast_mul, Rat.natCast_add]; rfl
    rw [power, ih, this, Rat.pow_succ, Rat.pow_succ]
    simp only [Rat.div_def, Rat.inv_mul_rev]
    grind

/-- A number times a power of `a / b`, as a fraction with the denominator `b ^ K`. -/
private theorem term_eq {a b K k : Nat} (hb : 0 < b) (hk : k ≤ K) (m : Nat) :
    (m : Rat) * ((a : Rat) / b) ^ k = ((m * (a ^ k * b ^ (K - k)) : Nat) : Rat) / (b : Rat) ^ K := by
  have b0 : (b : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hb)
  have pos (k : Nat) : (b : Rat) ^ k ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (Rat.natCast_pos.2 hb))
  have split : (b : Rat) ^ K = (b : Rat) ^ k * (b : Rat) ^ (K - k) := by
    rw [← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_mul, ← Nat.pow_add, Nat.add_sub_cancel' hk]
  have p₁ := pos k
  have p₂ := pos (K - k)
  rw [ratio_pow, split]
  simp only [Rat.natCast_mul, Rat.natCast_pow]
  generalize (b : Rat) ^ k = B₁ at *
  generalize (b : Rat) ^ (K - k) = B₂ at *
  grind

private theorem tiesTerm_def (a b K w n : Nat) : tiesTerm a b K w n =
    n * choose w (w / 2 + 1) * (a ^ (w / 2 + 1) * b ^ (K - (w / 2 + 1)))
      + if w % 2 = 0 then n * choose (w - 1) (w / 2 - 1) * (a ^ (w / 2) * b ^ (K - w / 2)) else 0 := by
  rw [← binomial_eq, ← binomial_eq]
  show Nat.add _ (Bool.rec _ _ (Nat.beq (Nat.mod w 2) 0)) = _
  cases h : Nat.beq (Nat.mod w 2) 0
  · have odd : ¬ w % 2 = 0 := fun e => by
      rw [show Nat.mod w 2 = w % 2 from rfl, e] at h; cases h
    rw [if_neg odd]; rfl
  · rw [if_pos (show w % 2 = 0 from Nat.eq_of_beq_eq_true h)]; rfl

/-- One term of the sum. -/
private theorem tiesTerm_eq {a b K w : Nat} (hb : 0 < b) (hw : w / 2 + 1 ≤ K) (n : Nat) :
    ((n * choose w (w / 2 + 1) : Nat) : Rat) * ((a : Rat) / b) ^ (w / 2 + 1)
      + (if w % 2 = 0 then ((n * choose (w - 1) (w / 2 - 1) : Nat) : Rat) * ((a : Rat) / b) ^ (w / 2) else 0)
      = (tiesTerm a b K w n : Rat) / (b : Rat) ^ K := by
  rw [tiesTerm_def, Rat.natCast_add, term_eq hb hw]
  by_cases even : w % 2 = 0
  · rw [if_pos even, if_pos even, term_eq (K := K) hb (by omega)]
    simp only [Rat.div_def]; grind
  · rw [if_neg even, if_neg even]
    simp only [Rat.div_def, Rat.natCast_ofNat]; grind

/-- If the test succeeds, the bound holds. -/
theorem tiesOk_sound {a b c top : Nat} {N : Nat → Nat} {x y : Nat} (h : tiesOk a b c top N x y = true) :
    tiesBound ((a : Rat) / b) ((c : Rat) / b) top N ≤ (x : Rat) / y := by
  simp only [tiesOk, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨hb, hy⟩, h⟩ := h
  generalize hK : (top + 2) / 2 = K
  have h : y * (factorial K * tot (top + 1) (fun w => tiesTerm a b K w (N w)) + c ^ K) ≤ x * (b ^ K * factorial K) := hK ▸ h
  have sum : rsum (List.range (top + 1))
        (fun w => ((N w * choose w (w / 2 + 1) : Nat) : Rat) * ((a : Rat) / b) ^ (w / 2 + 1))
      + rsum (List.range (top + 1)) (fun w => if w % 2 = 0 then
          ((N w * choose (w - 1) (w / 2 - 1) : Nat) : Rat) * ((a : Rat) / b) ^ (w / 2) else 0)
      = (tot (top + 1) (fun w => tiesTerm a b K w (N w)) : Nat) / (b : Rat) ^ K := by
    rw [← rsum_add, ← rsum_tot, Rat.div_def (rsum _ _), Rat.mul_comm, ← rsum_mul]
    refine rsum_congr fun w hw => ?_
    have := List.mem_range.1 hw
    rw [tiesTerm_eq (K := K) hb (by omega), Rat.div_def, Rat.mul_comm]
  rw [tiesBound, hK, sum, power_ratio]
  generalize tot (top + 1) (fun w => tiesTerm a b K w (N w)) = S at h ⊢
  have h := Rat.natCast_le_natCast.2 h
  have hy : (0 : Rat) < y := Rat.natCast_pos.2 hy
  have hF : (0 : Rat) < factorial K := Rat.natCast_pos.2 (factorial_pos K)
  have hB : (0 : Rat) < (b : Rat) ^ K := Rat.pow_pos (Rat.natCast_pos.2 hb)
  simp only [Rat.natCast_mul, Rat.natCast_add, Rat.natCast_pow] at h
  generalize (b : Rat) ^ K = B at *
  generalize (c : Rat) ^ K = C at *
  generalize (factorial K : Rat) = F at *
  refine Rat.le_of_mul_le_mul_right (c := y * (B * F)) ?_ (Rat.mul_pos hy (Rat.mul_pos hB hF))
  have : (S / B + C / (B * F)) * (y * (B * F)) = y * (F * S + C) := by grind
  have : (x : Rat) / y * (y * (B * F)) = x * (B * F) := by grind
  grind

/-- **The bound with ties for a circuit**, as a number: the symptoms of the circuit are independent, the logical operators
of the graph have been counted, and the decoder explains each syndrome with the fewest symptoms. -/
theorem ties_of_counted {C : Circuit} {dets obs : List Nat} {S G : Graph} {a s den : Nat} {N : Nat → Nat}
    (counted : Cluster.Counted dets obs S G a s N) (law : Independent C dets obs (priceOf S den)) {D : Nat → Nat}
    (hD : MinWeight G D) {top x y : Nat} (ok : tiesOk a den s top N x y = true) : C.ler D ≤ (x : Rat) / y :=
  Rat.le_trans (ler_le_ties law counted.same (Cluster.weight_of_ones counted.ones) Nat.one_pos (ratio_nonneg a den)
    (fun i _ => (counted.prices_le den).1 i) (counted.prices_le den).2 (fun w _ => counted.counts w) hD) (tiesOk_sound ok)

end Halves
end LerProof
