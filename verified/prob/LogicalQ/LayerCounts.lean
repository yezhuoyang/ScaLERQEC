import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring
/-!
# In how many ways errors of several rounds add up to given ones

A set of errors says for each of `n` qubits in which of `r` rounds it has an error.  Together these are the errors on `k` qubits, those with an odd number.  How many
such sets have `T` errors in all?  With a weight `v` for each error, all of them have `odd ^ k · even ^ (n − k)`: a product over the qubits.  This is a polynomial in `v`,
and `ways` reads its coefficient off as a digit: `v` is a power of two that is larger than all coefficients.
-/
namespace LogicalQ.Layers
open Finset
variable {n r : ℕ}

/-- The weight of all ways to have an error in an odd number, and in an even number, of `r` rounds. -/
def both (v : ℕ) : ℕ → ℕ × ℕ
  | 0 => (0, 1)
  | r + 1 => match both v r with | (o, e) => (o + v * e, e + v * o)

/-- The rounds with an error. -/
def size (b : Fin r → Bool) : ℕ := ∑ t, (b t).toNat
/-- Is this number odd? -/
def parity (b : Fin r → Bool) : Bool := size b % 2 = 1

theorem size_cons (a : Bool) (b : Fin r → Bool) : size (Fin.cons a b : Fin (r + 1) → Bool) = a.toNat + size b := by
  rw [size, size, Fin.sum_univ_succ]; rfl

theorem parity_cons (a : Bool) (b : Fin r → Bool) : parity (Fin.cons a b : Fin (r + 1) → Bool) = (a ^^ parity b) := by
  rw [parity, parity, size_cons]
  cases a <;> rcases Nat.mod_two_eq_zero_or_one (size b) with h | h <;> simp [h, Nat.add_mod]

theorem first_round (f : (Fin (r + 1) → Bool) → ℕ) : (∑ b, f b) = (∑ b : Fin r → Bool, f (Fin.cons true b)) + ∑ b : Fin r → Bool, f (Fin.cons false b) := by
  rw [← (Fin.consEquiv fun _ : Fin (r + 1) => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool]; rfl

/-- One qubit: all its patterns with this parity. -/
theorem one_qubit (v : ℕ) : ∀ (r : ℕ) (o : Bool), (∑ b : Fin r → Bool, if parity b = o then v ^ size b else 0) = if o then (both v r).1 else (both v r).2
  | 0, o => by cases o <;> simp [parity, size, both]
  | r + 1, o => by
    have h := fun o => one_qubit v r o
    have flip : ∀ b : Fin r → Bool, (if parity (Fin.cons true b : Fin (r + 1) → Bool) = o then v ^ size (Fin.cons true b : Fin (r + 1) → Bool) else 0) =
        v * if parity b = !o then v ^ size b else 0 := by
      intro b; rw [parity_cons, size_cons, pow_add]; cases o <;> cases parity b <;> simp
    have keep : ∀ b : Fin r → Bool, (if parity (Fin.cons false b : Fin (r + 1) → Bool) = o then v ^ size (Fin.cons false b : Fin (r + 1) → Bool) else 0) =
        if parity b = o then v ^ size b else 0 := by
      intro b; rw [parity_cons, size_cons]; simp
    rw [first_round]
    simp only [flip, keep, ← mul_sum]
    rw [h, h]
    cases o <;> simp only [both, Bool.not_true, Bool.not_false, if_true, if_false, Bool.false_eq_true] <;> ring

/-- All errors of `x`. -/
def total (x : Fin n → Fin r → Bool) : ℕ := ∑ q, size (x q)

/-- All sets that give the errors `y`. -/
theorem all_over (v : ℕ) (y : Fin n → Bool) : (∑ x ∈ univ.filter fun x : Fin n → Fin r → Bool => (fun q => parity (x q)) = y, v ^ total x) =
    (both v r).1 ^ (univ.filter fun q => y q = true).card * (both v r).2 ^ (univ.filter fun q => ¬ y q = true).card := by
  have : ∀ x : Fin n → Fin r → Bool, (if (fun q => parity (x q)) = y then v ^ total x else 0) = ∏ q, if parity (x q) = y q then v ^ size (x q) else 0 := by
    intro x
    split
    · rename_i h; subst h; simp [total, prod_pow_eq_pow_sum]
    · rename_i h
      obtain ⟨q, hq⟩ := Function.ne_iff.1 h
      exact (prod_eq_zero (mem_univ q) (if_neg hq)).symm
  rw [sum_filter]
  simp only [this]
  rw [← Fintype.prod_sum fun q (b : Fin r → Bool) => if parity b = y q then v ^ size b else 0]
  simp only [one_qubit]
  rw [prod_ite, prod_const, prod_const]

/-- How many members of `S` have the number `T`, read off as a digit. -/
theorem digit {ι : Type*} {S : Finset ι} {g : ι → ℕ} {B : ℕ} (T : ℕ) (few : S.card < B) : (S.filter fun x => g x = T).card = (∑ x ∈ S, B ^ g x) / B ^ T % B := by
  have hB : 0 < B := by omega
  have low : (∑ x ∈ S.filter fun x => g x < T, B ^ g x) < B ^ T := by
    rcases T with _ | T
    · simp
    · calc (∑ x ∈ S.filter fun x => g x < T + 1, B ^ g x) ≤ ∑ _x ∈ S.filter fun x => g x < T + 1, B ^ T :=
            sum_le_sum fun x hx => Nat.pow_le_pow_right hB (Nat.lt_succ_iff.1 (mem_filter.1 hx).2)
        _ = (S.filter fun x => g x < T + 1).card * B ^ T := by rw [sum_const, smul_eq_mul]
        _ < B * B ^ T := Nat.mul_lt_mul_of_pos_right ((card_filter_le _ _).trans_lt few) (Nat.pow_pos hB)
        _ = _ := by rw [Nat.pow_succ, Nat.mul_comm]
  obtain ⟨c, high⟩ : ∃ c, (∑ x ∈ S.filter fun x => T < g x, B ^ g x) = B ^ T * (B * c) := by
    have : B ^ (T + 1) ∣ ∑ x ∈ S.filter fun x => T < g x, B ^ g x := dvd_sum fun x hx => Nat.pow_dvd_pow B (mem_filter.1 hx).2
    obtain ⟨c, h⟩ := this
    exact ⟨c, by rw [h, Nat.pow_succ, Nat.mul_assoc]⟩
  have here : (∑ x ∈ S.filter fun x => g x = T, B ^ g x) = B ^ T * (S.filter fun x => g x = T).card := by
    rw [sum_congr rfl fun x hx => by rw [(mem_filter.1 hx).2], sum_const, smul_eq_mul, Nat.mul_comm]
  have parts : (∑ x ∈ S, B ^ g x) = (∑ x ∈ S.filter fun x => g x < T, B ^ g x) + B ^ T * ((S.filter fun x => g x = T).card + B * c) := by
    rw [Nat.mul_add, ← here, ← high, sum_filter, sum_filter, sum_filter, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun x _ => ?_
    rcases Nat.lt_trichotomy (g x) T with h | h | h
    · simp [h, h.ne, h.not_gt]
    · simp [h]
    · simp [h, h.ne', h.not_gt]
  rw [parts, Nat.add_mul_div_left _ _ (Nat.pow_pos hB), Nat.div_eq_of_lt low, Nat.zero_add, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt ((card_filter_le _ _).trans_lt few)]

/-- In how many ways `T` errors on `n` qubits in `r` rounds are together the errors on `k` given qubits. -/
def ways (n r k T : ℕ) : ℕ := match both (2 ^ (n * r + 1)) r with | (o, e) => o ^ k * e ^ (n - k) / (2 ^ (n * r + 1)) ^ T % 2 ^ (n * r + 1)

theorem ways_right (y : Fin n → Bool) (T : ℕ) :
    (univ.filter fun x : Fin n → Fin r → Bool => (fun q => parity (x q)) = y ∧ total x = T).card = ways n r (univ.filter fun q => y q = true).card T := by
  have off : (univ.filter fun q => ¬ y q = true).card = n - (univ.filter fun q => y q = true).card := by
    have := card_filter_add_card_filter_not (s := (univ : Finset (Fin n))) fun q => y q = true
    rw [card_univ, Fintype.card_fin] at this; omega
  have few : (univ.filter fun x : Fin n → Fin r → Bool => (fun q => parity (x q)) = y).card < 2 ^ (n * r + 1) := by
    refine (card_filter_le _ _).trans_lt ?_
    rw [card_univ, Fintype.card_fun, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Fintype.card_fin, ← Nat.pow_mul, Nat.mul_comm r n]
    exact Nat.pow_lt_pow_succ (by decide)
  rw [← filter_filter, digit T few, all_over, off]; rfl
end LogicalQ.Layers
