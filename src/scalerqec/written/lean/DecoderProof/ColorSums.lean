import DecoderProof.ColorWalks
/-!
# What the lightest set of the second layer weighs and flips
-/
namespace DecoderProof.IR.Named
open Net Rows

/-- The sum over the pairs, with one more pair. -/
theorem total_next {k : Nat} {M : Map k} (MM : ∀ v, M (M v) = v) {d : Fin k → Fin k → Nat} (sym : ∀ u v, d u v = d v u) {j : Fin k} (lt : j < M j) :
    (total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0) = (total fun v => if v < j ∨ M v < j then (d v (M v) : Int) else 0) + 2 * d j (M j) := by
  have more : (total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0) =
      total fun v => (if v < j ∨ M v < j then (d v (M v) : Int) else 0) + ((if v = j then (d j (M j) : Int) else 0) + if v = M j then (d j (M j) : Int) else 0) := total_congr fun v => by
    by_cases a : v = j
    · subst a
      rw [if_neg (show ¬ (v < v ∨ M v < v) by omega), if_pos (rfl : v = v), if_neg (show ¬ v = M v by omega), if_pos (.inl (Nat.lt_succ_self _))]; omega
    · by_cases b : v = M j
      · subst b
        rw [if_neg (show ¬ (M j < j ∨ M (M j) < j) by rw [MM]; omega), if_neg a, if_pos (rfl : M j = M j), if_pos (.inr (by rw [MM]; exact Nat.lt_succ_self _)), MM, sym]; omega
      · have h1 : v.val ≠ j := fun q => a (Fin.ext q)
        have h2 : (M v).val ≠ j := fun q => b (by rw [← Fin.ext q, MM])
        have : (v.val < j + 1 ∨ (M v).val < j + 1) = (v < j ∨ M v < j) := propext (by omega)
        rw [if_neg a, if_neg b]; simp only [this]; omega
  rw [more, total_add, total_add, total_at, total_at]; omega

namespace Color
variable [Limits] {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
open Blossom

/-- **The weight and the flips of all paths between partners.** -/
theorem sums_right {sure : Bool} {k : Nat} {M : Map k} {node : Nat → Nat} (hk : k ≤ cap) (MM : ∀ v, M (M v) = v) (moved : ∀ v, M v ≠ v)
    (w11 : ∀ v : Fin k, σ.word 11 v = M v) (one : ∀ i j, i < k → j < k → node i = node j → i = j)
    (cost : ∀ u v, u < v → v < k → Cost B long (node u) (node v) (σ.word 6 (cap * u + v)) (σ.word 7 (cap * u + v)))
    (zero : σ.var 174 = 0) (to : σ.var 175 = k) (has : σ.var 176 = cap) (none : σ.var 172 = 0) (none' : σ.var 173 = 0)
    (few : sure = true → ∀ v, prices k (σ.word 6) v (M v) < long) (enough : sure = true → k ≤ σ.turns)
    (h : ∀ τ, But sums.writes σ τ → ∀ x : Choice, (∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, node i = v) →
      (2 * B.graph.weight x : Int) ≤ total (fun v => (prices k (σ.word 6) v (M v) : Int)) → total (fun v => (prices k (σ.word 6) v (M v) : Int)) = 2 * τ.var 172 →
      τ.var 172 ≤ cap * long → B.graph.observables x = τ.var 173 → (sure = true → σ.turns ≤ τ.turns + k) → Q τ) :
    wlp B sure sums Q σ := by
  have := bounds
  have sz : size = 4294967296 := rfl
  have up {j : Nat} (hj : j < k) : j * long + long ≤ cap * long := by
    have := Nat.mul_le_mul_right long (show j + 1 ≤ cap by omega); rwa [Nat.add_mul, Nat.one_mul] at this
  refine fors_if (fun j τ => ∃ x : Choice, (∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, (i.val < j ∨ (M i).val < j) ∧ node i = v) ∧
      ((2 * B.graph.weight x : Int) ≤ total fun v => if v.val < j ∨ (M v).val < j then (prices k (σ.word 6) v (M v) : Int) else 0) ∧
      B.graph.observables x = τ.var 173 ∧ (total fun v => if v.val < j ∨ (M v).val < j then (prices k (σ.word 6) v (M v) : Int) else 0) = 2 * τ.var 172 ∧
      τ.var 172 ≤ j * long) 0 zero to has hk (by free) (fun s => by have := enough s; fit) ?_ (fun j τ hj same eq ⟨x, odd, le, obs, sum, small'⟩ _ => ?_)
    fun τ same ⟨x, odd, le, obs, sum, small'⟩ left => ?_
  · obtain ⟨x, s, l, o⟩ := Board.Way.none (B := B) (p := 0)
    have z : (total fun v : Fin k => if v.val < 0 ∨ (M v).val < 0 then (prices k (σ.word 6) v (M v) : Int) else 0) = 0 :=
      (total_congr fun v => if_neg (by omega)).trans total_zero
    refine ⟨x, fun v hv => ?_, ?_, o.trans none'.symm, ?_, ?_⟩
    · rw [s v hv]; simp
    · rw [z]; omega
    · rw [z, none]; rfl
    · rw [none]; exact Nat.zero_le _
  · have e6 := same.word 6 (by free)
    have e7 := same.word 7 (by free)
    have := up hj
    obtain ⟨j, rfl⟩ : ∃ i : Fin k, i.val = j := ⟨⟨j, hj⟩, rfl⟩
    have e11 : τ.word 11 j = M j := by rw [same.word 11 (by free)]; exact w11 j
    have hM := (M j).isLt
    run_if sums.body
    simp only [e6, e7, eq, e11]
    small
    refine ⟨fun _ => by fit, fun _ => ⟨fun lt => ⟨fun _ => by fit, fun _ => ⟨fun s => ?_, fun low => ⟨fun _ => by fit, fun _ => ⟨fun _ => by fit, fun _ => ⟨?_, fun _ => by fit⟩⟩⟩⟩⟩,
      fun ge => ⟨?_, fun _ => by fit⟩⟩⟩
    · have := few s j
      unfold prices at this; rwa [if_pos lt] at this
    · have way := (cost j (M j) lt hM).way low
      have price : prices k (σ.word 6) j (M j) = σ.word 6 (cap * j + M j) := if_pos lt
      rw [← price] at way
      obtain ⟨y, odd', le', obs'⟩ := Board.join MM one (d := prices k (σ.word 6)) prices_sym lt way odd le
      have next := total_next MM (d := prices k (σ.word 6)) prices_sym (j := j) lt
      have more : (j.val + 1) * long = j * long + long := by rw [Nat.add_mul, Nat.one_mul]
      have sum : (total fun v => if v < j ∨ M v < j then (prices k (σ.word 6) v (M v) : Int) else 0) = 2 * τ.var 172 := sum
      have fits : (τ.var 172 + σ.word 6 (cap * j + M j)) % 4294967296 = τ.var 172 + σ.word 6 (cap * j + M j) := Nat.mod_eq_of_lt (by fit)
      refine ⟨y, odd', le', by rw [obs', obs], ?_, ?_⟩
      · rw [next, sum, price]; first | (rw [fits]; omega) | omega
      · first | (rw [fits, Nat.add_mul, Nat.one_mul]; omega) | (rw [Nat.add_mul, Nat.one_mul]; omega)
    · -- the partner has been earlier
      have ne : (M j).val ≠ j.val := fun e => moved j (Fin.ext e)
      have same (v : Fin k) : (v.val < j.val + 1 ∨ (M v).val < j.val + 1) = (v.val < j.val ∨ (M v).val < j.val) := propext (by
        by_cases a : v = j
        · subst a; fit
        · have a' : v.val ≠ j.val := fun e => a (Fin.ext e)
          by_cases b : M v = j
          · have : M j = v := by rw [← b, MM]
            rw [this] at ge ne; fit
          · have b' : (M v).val ≠ j.val := fun e => b (Fin.ext e)
            omega)
      exact ⟨x, fun v hv => by simp only [same]; exact odd v hv, by simp only [same]; exact le, obs, by simp only [same]; exact sum, by rw [Nat.add_mul]; omega⟩
  · have all : (total fun v => if v.val < k ∨ (M v).val < k then (prices k (σ.word 6) v (M v) : Int) else 0) = total fun v => (prices k (σ.word 6) v (M v) : Int) :=
      total_congr fun v => if_pos (.inl v.isLt)
    rw [all] at le sum
    refine h τ same x (fun v hv => (odd v hv).trans ⟨fun ⟨i, _, e⟩ => ⟨i, e⟩, fun ⟨i, e⟩ => ⟨i, .inl i.isLt, e⟩⟩) le sum (Nat.le_trans small' (Nat.mul_le_mul_right _ hk)) obs
      fun s => by have := left s; fit

end Color
end DecoderProof.IR.Named
