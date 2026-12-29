import LogicalQ.Rings
import Mathlib.Algebra.Order.Field.GeomSum
import Mathlib.Data.Real.Sqrt
/-!
# If a decoder of a smallest set is not right, half of a loop has errors

Each place is an edge between two checks, and each check has at most four places, as on a torus.  The errors are `T`, and the answer of the decoder is a smallest set `C` with the same
checks.  If `C` is not right, `T ⊕ C` has a loop `z` that goes around the torus, and at least half of `z` is in `T`: otherwise `C ⊕ z` is smaller than `C`.  How many loops are there?  One starts
at one of the places of the logical operators, and in each step it has three ways to go on, because it does not go back.

* `loop`: a set that no check sees, and that flips a logical operator, contains such a loop (`ways`).
* `half_loop`: at least half of one of them is in `T`.
* `half_le`: for `l` places this has the probability `(2·√(p·(1 − p)))ˡ` at most.
* `loops_most`: so for `m` places of the logical operators, if no such loop has less than `d` places: `ℙ[not right] ≤ m/3·tᵈ/(1 − t)` with `t = 6·√(p·(1 − p))`.  This goes to 0 for `t < 1`.

This is the argument of Dennis, Kitaev, Landahl and Preskill (2002).
-/
namespace LogicalQ.Layers.Far
open Finset

/-- **Places between checks**: the places of each check, and for a place and one of its checks the other one. -/
structure Between (ι κ : Type*) [DecidableEq ι] [DecidableEq κ] where
  check : κ → Finset ι
  first : ι → κ
  other : ι → κ → κ
  at_first : ∀ i, i ∈ check (first i)
  at_other : ∀ i c, i ∈ check c → i ∈ check (other i c) ∧ other i c ≠ c
  only : ∀ i c, i ∈ check c → ∀ c', i ∈ check c' → c' = c ∨ c' = other i c
  few : ∀ c, #(check c) ≤ 4

variable {ι κ : Type*} [DecidableEq ι] [DecidableEq κ] (G : Between ι κ)

/-- No check sees these errors: each one has an even number of them. -/
def Between.Closed (z : Finset ι) : Prop := ∀ c, #(z ∩ G.check c) % 2 = 0

/-- The places of all walks that begin with the place `i`, leave it through the check `c`, make `l` more steps and never go back at once -/
def Between.ways : ℕ → ι → κ → Finset (Finset ι)
  | 0, i, _ => {{i}}
  | l + 1, i, c => (G.check c \ {i}).biUnion fun j => (ways l j (G.other j c)).image (insert i)

/-- **Three ways to go on, in each step** -/
theorem Between.ways_card : ∀ (l : ℕ) (i : ι) (c : κ), i ∈ G.check c → #(G.ways l i c) ≤ 3 ^ l
  | 0, _, _, _ => by simp [ways]
  | l + 1, i, c, hi => by
    have three : #(G.check c \ {i}) ≤ 3 := by
      rw [card_sdiff_of_subset (singleton_subset_iff.2 hi), card_singleton]; have := G.few c; omega
    calc #(G.ways (l + 1) i c) ≤ ∑ j ∈ G.check c \ {i}, #((G.ways l j (G.other j c)).image (insert i)) := card_biUnion_le
      _ ≤ ∑ _j ∈ G.check c \ {i}, 3 ^ l := sum_le_sum fun j hj => card_image_le.trans (ways_card l j _ (G.at_other j c (mem_sdiff.1 hj).1).1)
      _ = #(G.check c \ {i}) * 3 ^ l := by rw [sum_const, smul_eq_mul]
      _ ≤ 3 * 3 ^ l := Nat.mul_le_mul_right _ three
      _ = 3 ^ (l + 1) := by ring

variable {G}

/-- With one place less, its two checks have another parity. -/
theorem erase_parity {R : Finset ι} {j : ι} {c v : κ} (hj : j ∈ R) (hc : j ∈ G.check c) :
    #(R.erase j ∩ G.check v) % 2 = (#(R ∩ G.check v) + (if v = c then 1 else 0) + if v = G.other j c then 1 else 0) % 2 := by
  obtain ⟨there, ne⟩ := G.at_other j c hc
  by_cases h : j ∈ G.check v
  · have one : #(R.erase j ∩ G.check v) + 1 = #(R ∩ G.check v) := by
      rw [erase_inter]; exact card_erase_add_one (mem_inter.2 ⟨hj, h⟩)
    rcases G.only j c hc v h with rfl | rfl
    · rw [if_pos rfl, if_neg (Ne.symm ne)]; omega
    · rw [if_neg ne, if_pos rfl]; omega
  · have same : R.erase j ∩ G.check v = R ∩ G.check v := by
      rw [erase_inter]; exact erase_eq_of_notMem fun m => h (mem_inter.1 m).2
    rw [same, if_neg fun e : v = c => h (e ▸ hc), if_neg fun e : v = G.other j c => h (e ▸ there)]; omega

/-- **A walk goes on until it comes back**: in the set `R`, only the check `c` where the walk is and the check `s` where it began have an odd number of places. -/
theorem walk : ∀ (k : ℕ) (R : Finset ι) (i : ι) (c s : κ), #R = k → i ∉ R → (∀ v, #(R ∩ G.check v) % 2 = ((if v = c then 1 else 0) + if v = s then 1 else 0) % 2) →
    ∃ W ⊆ R, insert i W ∈ G.ways #W i c ∧ ∀ v, #(W ∩ G.check v) % 2 = ((if v = c then 1 else 0) + if v = s then 1 else 0) % 2
  | k, R, i, c, s, size, hi, odd => by
    by_cases e : c = s
    · subst e
      refine ⟨∅, empty_subset _, by simp [Between.ways], fun v => ?_⟩
      split_ifs <;> simp
    have here := odd c
    rw [if_pos rfl, if_neg e] at here
    obtain ⟨j, hj⟩ : (R ∩ G.check c).Nonempty := by
      rw [← card_pos]; omega
    obtain ⟨hj, hc⟩ := mem_inter.1 hj
    have pos : 0 < #R := card_pos.2 ⟨j, hj⟩
    obtain ⟨W, sub, way, parity⟩ := walk (k - 1) (R.erase j) j (G.other j c) s (by rw [card_erase_of_mem hj, size]) (notMem_erase j R) fun v => by
      rw [erase_parity hj hc]; have := odd v; omega
    have new : j ∉ W := fun h => notMem_erase j R (sub h)
    refine ⟨insert j W, insert_subset hj (sub.trans (erase_subset _ _)), ?_, fun v => ?_⟩
    · rw [card_insert_of_notMem new]
      exact mem_biUnion.2 ⟨j, mem_sdiff.2 ⟨hc, fun h => hi (mem_singleton.1 h ▸ hj)⟩, mem_image.2 ⟨_, way, rfl⟩⟩
    · have := erase_parity (v := v) (mem_insert_self j W) hc
      rw [erase_insert new] at this
      have := parity v
      omega
  termination_by k => k
  decreasing_by omega

/-- What a set flips: with this logical operator it has an odd number of common places. -/
def Lost {α : Type*} (line : α → Finset ι) (z : Finset ι) : Prop := ∃ a, #(z ∩ line a) % 2 = 1

theorem parity_sdiff {z z' s : Finset ι} (h : z' ⊆ z) : #(z ∩ s) = #(z' ∩ s) + #((z \ z') ∩ s) := by
  rw [← card_union_of_disjoint (disjoint_of_subset_left inter_subset_left (disjoint_of_subset_right inter_subset_left disjoint_sdiff)), ← union_inter_distrib_right, union_sdiff_of_subset h]

/-- **A loop**: a set that no check sees, and that flips something, contains the places of a walk that begins at a logical operator and comes back, and this one flips something, too. -/
theorem loop {α : Type*} {line : α → Finset ι} : ∀ (k : ℕ) (z : Finset ι), #z = k → G.Closed z → Lost line z →
    ∃ z' ⊆ z, G.Closed z' ∧ Lost line z' ∧ ∃ i, (∃ a, i ∈ line a) ∧ z' ∈ G.ways (#z' - 1) i (G.first i)
  | k, z, size, closed, lost => by
    obtain ⟨a, odd⟩ := lost
    obtain ⟨i, hi⟩ : (z ∩ line a).Nonempty := by rw [← card_pos]; omega
    obtain ⟨hz, ha⟩ := mem_inter.1 hi
    have hc := G.at_first i
    obtain ⟨W, sub, way, parity⟩ := walk (G := G) _ (z.erase i) i (G.first i) (G.other i (G.first i)) rfl (notMem_erase i z) fun v => by
      rw [erase_parity hz hc]; have := closed v; omega
    have new : i ∉ W := fun h => notMem_erase i z (sub h)
    have inside : insert i W ⊆ z := insert_subset hz (sub.trans (erase_subset _ _))
    have closed' : G.Closed (insert i W) := fun v => by
      have := erase_parity (v := v) (mem_insert_self i W) hc
      rw [erase_insert new] at this
      have := parity v
      omega
    by_cases h : Lost line (insert i W)
    · exact ⟨_, inside, closed', h, i, ⟨a, ha⟩, by rwa [card_insert_of_notMem new, Nat.add_sub_cancel]⟩
    · -- without this walk the rest flips the same
      have less : #(z \ insert i W) < k := by
        rw [card_sdiff_of_subset inside, size, card_insert_of_notMem new]; have := card_pos.2 ⟨i, hz⟩; omega
      have none : ∀ b, #(insert i W ∩ line b) % 2 = 0 := fun b => by
        by_contra no; exact h ⟨b, by omega⟩
      obtain ⟨z', sub', rest⟩ := loop (line := line) _ (z \ insert i W) rfl (fun v => by have := parity_sdiff (s := G.check v) inside; have := closed v; have := closed' v; omega)
        ⟨a, by have := parity_sdiff (s := line a) inside; have := none a; omega⟩
      exact ⟨z', sub'.trans sdiff_subset, rest⟩
  termination_by k => k
  decreasing_by omega

/-! ## A smallest set -/

theorem card_symmDiff_inter (A B : Finset ι) : #(symmDiff A B) + 2 * #(A ∩ B) = #A + #B := by
  have a := card_sdiff_add_card_inter A B
  have b := card_sdiff_add_card_inter B A
  have c : #(symmDiff A B) = #(A \ B) + #(B \ A) := card_union_of_disjoint disjoint_sdiff_sdiff
  rw [inter_comm B A] at b; omega

/-- The parity of a sum of two sets -/
theorem parity_symmDiff (A B s : Finset ι) : #(symmDiff A B ∩ s) % 2 = (#(A ∩ s) + #(B ∩ s)) % 2 := by
  have e : symmDiff A B ∩ s = symmDiff (A ∩ s) (B ∩ s) := by ext i; simp only [mem_inter, mem_symmDiff]; tauto
  have h := card_symmDiff_inter (A ∩ s) (B ∩ s)
  rw [e]; omega

/-- **Half of a loop**: `C` is a smallest set with the same checks as `T`, and it does not flip what `T` flips.  Then `T` has at least half of a loop. -/
theorem half_loop {α : Type*} {line : α → Finset ι} {T C : Finset ι} (same : ∀ c, #(C ∩ G.check c) % 2 = #(T ∩ G.check c) % 2)
    (least : ∀ S : Finset ι, (∀ c, #(S ∩ G.check c) % 2 = #(T ∩ G.check c) % 2) → #C ≤ #S) (lost : ∃ a, #(C ∩ line a) % 2 ≠ #(T ∩ line a) % 2) :
    ∃ z, G.Closed z ∧ Lost line z ∧ (∃ i, (∃ a, i ∈ line a) ∧ z ∈ G.ways (#z - 1) i (G.first i)) ∧ #z ≤ 2 * #(T ∩ z) := by
  obtain ⟨z, sub, closed, lost, way⟩ := loop (G := G) (line := line) _ (symmDiff T C) rfl (fun c => by rw [parity_symmDiff]; have := same c; omega)
    (by obtain ⟨a, h⟩ := lost; exact ⟨a, by rw [parity_symmDiff]; omega⟩)
  refine ⟨z, closed, lost, way, ?_⟩
  -- `C ⊕ z` is not smaller
  have h := least (symmDiff C z) fun c => by rw [parity_symmDiff]; have := same c; have := closed c; omega
  have h1 := card_symmDiff_inter C z
  have h2 : #z = #(T ∩ z) + #(C ∩ z) := by
    rw [← card_union_of_disjoint (disjoint_left.2 fun i a b => ?_)]
    · congr 1; ext i
      have := @sub i
      simp only [mem_symmDiff, mem_union, mem_inter] at this ⊢; tauto
    · have := sub (mem_inter.1 a).2
      simp only [mem_symmDiff, mem_inter] at this a b; tauto
  omega

/-! ## How likely this is -/

variable [Fintype ι] {p : ℝ} {r : ι → ℝ}

/-- If half of the places or more have errors, this is less likely than `√(p·(1 − p))` for each place. -/
theorem half_one (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) {a l : ℕ} (le : a ≤ l) (half : l ≤ 2 * a) : p ^ a * (1 - p) ^ (l - a) ≤ √(p * (1 - p)) ^ l := by
  have q : p ≤ 1 - p := by linarith
  have q0 : 0 ≤ 1 - p := by linarith
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [← pow_mul, mul_comm l 2, pow_mul, Real.sq_sqrt (mul_nonneg h0 q0)]
  obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_le le
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le (show b ≤ a by omega)
  rw [Nat.add_sub_cancel_left]
  calc (p ^ (b + c) * (1 - p) ^ b) ^ 2 = (p ^ b * (1 - p) ^ b) ^ 2 * p ^ c * p ^ c := by ring
    _ ≤ (p ^ b * (1 - p) ^ b) ^ 2 * p ^ c * (1 - p) ^ c := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h0 q c) (by positivity)
    _ = (p * (1 - p)) ^ (b + c + b) := by simp only [mul_pow]; ring

/-- **Half of a set of `l` places**: `ℙ[ |T ∩ z| ≥ l/2 ] ≤ (2·√(p·(1 − p)))ˡ` -/
theorem half_le (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (rate : ∀ i, r i = p) (z : Finset ι) : ∑ T ∈ univ.filter (fun T => #z ≤ 2 * #(T ∩ z)), chance r univ T ≤ (2 * √(p * (1 - p))) ^ #z := by
  have pos : ∀ i, 0 ≤ r i := fun i => rate i ▸ h0
  have one : ∀ i, r i ≤ 1 := fun i => by rw [rate i]; linarith
  have q0 : 0 ≤ 1 - p := by linarith
  calc _ = ∑ T ∈ univ.powerset, chance r univ T * if #z ≤ 2 * #(T ∩ z) then 1 else 0 := by
        rw [powerset_univ, sum_filter]; exact sum_congr rfl fun T _ => by split_ifs <;> simp
    _ = ∑ A ∈ z.powerset, part p z A * ∑ B ∈ (univ \ z).powerset, chance r (univ \ z) B * if #z ≤ 2 * #((A ∪ B) ∩ z) then 1 else 0 := sum_cut (fun i _ => rate i) (subset_univ z) _
    _ ≤ ∑ _A ∈ z.powerset, √(p * (1 - p)) ^ #z := sum_le_sum fun A hA => by
        have hA := mem_powerset.1 hA
        have same : ∀ B ∈ (univ \ z).powerset, (A ∪ B) ∩ z = A := fun B hB => by
          ext i
          have : i ∈ B → i ∉ z := fun b => (mem_sdiff.1 (mem_powerset.1 hB b)).2
          have := @hA i
          simp only [mem_inter, mem_union]; tauto
        rw [sum_congr rfl fun B hB => by rw [same B hB], ← sum_mul, chance_all, one_mul]
        split_ifs with h
        · rw [mul_one]; exact half_one h0 h1 (card_le_card hA) h
        · rw [mul_zero]; positivity
    _ = _ := by rw [sum_const, card_powerset, nsmul_eq_mul, mul_pow]; push_cast; ring

/-- **The union over all loops**: `m` places belong to logical operators, and a loop that flips one of them has at least `d` places. -/
theorem loops_most {α : Type*} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (rate : ∀ i, r i = p) {line : α → Finset ι} {K : Finset ι} (from' : ∀ a, line a ⊆ K) {d : ℕ} (hd : 0 < d)
    (far : ∀ z, G.Closed z → Lost line z → d ≤ #z) (small : 6 * √(p * (1 - p)) < 1) (X : Finset (Finset ι))
    (half : ∀ T ∈ X, ∃ z, G.Closed z ∧ Lost line z ∧ (∃ i, (∃ a, i ∈ line a) ∧ z ∈ G.ways (#z - 1) i (G.first i)) ∧ #z ≤ 2 * #(T ∩ z)) :
    ∑ T ∈ X, chance r univ T ≤ #K / 3 * ((6 * √(p * (1 - p))) ^ d / (1 - 6 * √(p * (1 - p)))) := by
  have pos : ∀ T : Finset ι, 0 ≤ chance r univ T := chance_nonneg (fun i => rate i ▸ h0) (fun i => by rw [rate i]; linarith) _
  set s := √(p * (1 - p)) with hs
  have s0 : 0 ≤ s := Real.sqrt_nonneg _
  let bad (z : Finset ι) : Finset (Finset ι) := univ.filter fun T => #z ≤ 2 * #(T ∩ z)
  let some (i : ι) (l : ℕ) : Finset (Finset ι) := (G.ways (l - 1) i (G.first i)).filter fun z => #z = l
  have cover : X ⊆ K.biUnion fun i => (Ico d (Fintype.card ι + 1)).biUnion fun l => (some i l).biUnion bad := fun T hT => by
    obtain ⟨z, closed, lost, ⟨i, ⟨a, ha⟩, way⟩, h⟩ := half T hT
    refine mem_biUnion.2 ⟨i, from' a ha, mem_biUnion.2 ⟨#z, mem_Ico.2 ⟨far z closed lost, Nat.lt_succ_of_le (card_le_univ z)⟩, mem_biUnion.2 ⟨z, mem_filter.2 ⟨way, rfl⟩, ?_⟩⟩⟩
    exact mem_filter.2 ⟨mem_univ _, h⟩
  calc _ ≤ ∑ T ∈ K.biUnion fun i => (Ico d (Fintype.card ι + 1)).biUnion fun l => (some i l).biUnion bad, chance r univ T := sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T
    _ ≤ ∑ i ∈ K, ∑ l ∈ Ico d (Fintype.card ι + 1), ∑ z ∈ some i l, ∑ T ∈ bad z, chance r univ T := (sum_all_le pos _ _).trans (sum_le_sum fun i _ =>
        (sum_all_le pos _ _).trans (sum_le_sum fun l _ => sum_all_le pos _ _))
    _ ≤ ∑ _i ∈ K, ∑ l ∈ Ico d (Fintype.card ι + 1), 1 / 3 * (6 * s) ^ l := sum_le_sum fun i _ => sum_le_sum fun l hl => by
        obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' (hd.trans_le (mem_Ico.1 hl).1)
        calc _ ≤ ∑ _z ∈ some i (k + 1), (2 * s) ^ (k + 1) := sum_le_sum fun z hz => by
              exact (half_le (r := r) h0 h1 rate z).trans_eq (by rw [(mem_filter.1 hz).2])
          _ = #(some i (k + 1)) * (2 * s) ^ (k + 1) := by rw [sum_const, nsmul_eq_mul]
          _ ≤ 3 ^ k * (2 * s) ^ (k + 1) := mul_le_mul_of_nonneg_right (by exact_mod_cast (card_filter_le _ _).trans (G.ways_card k i _ (G.at_first i))) (by positivity)
          _ = 1 / 3 * (6 * s) ^ (k + 1) := by rw [show 6 * s = 3 * (2 * s) by ring, mul_pow 3]; ring
    _ = #K * (1 / 3 * ∑ l ∈ Ico d (Fintype.card ι + 1), (6 * s) ^ l) := by rw [sum_const, nsmul_eq_mul, ← mul_sum]
    _ ≤ #K * (1 / 3 * ((6 * s) ^ d / (1 - 6 * s))) := by
        have := geom_sum_Ico_le_of_lt_one (m := d) (n := Fintype.card ι + 1) (show 0 ≤ 6 * s by positivity) small
        gcongr
    _ = _ := by ring
end LogicalQ.Layers.Far
