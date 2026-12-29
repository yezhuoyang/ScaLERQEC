import LogicalQ.WaysLower
/-!
# Noise at operations as independent errors

`prob_own`: any event about what the errors flip is as likely for the noise at the operations as for one error at each place of a table, each with its own probability `rateOf`.
`rates`: these probabilities are between `m·u·(1 − m·u)` and `m·u·(1 + w·u)`, with the share `m` of the table.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Finset
variable {u : ℝ} {U : List (List ℕ)} {k : List ℕ}

/-- The independent errors. -/
noncomputable def apartOf (u : ℝ) (U : List (List ℕ)) (k : List ℕ) : List (ℕ × ℝ) := (List.zipWith (parted u) U k).flatten

/-- How likely it is that `v` is flipped by one error. -/
noncomputable def rateOf (u : ℝ) (U : List (List ℕ)) (k : List ℕ) (v : ℕ) : ℝ := unpaired (chancesOf (apartOf u U k) v)

theorem own_map (f : ℕ → ℝ) : ∀ V : List ℕ, own V (fun j => f (V.getD j 0)) = (V.map fun v => (v, f v)).map ([·])
  | [] => rfl
  | v :: V => by rw [own, List.map_cons, List.map_cons, ← own_map f V]; rfl

theorem parted_mem : ∀ {l : List ℕ} {k : ℕ} {x : ℕ × ℝ}, x ∈ parted u l k → x.1 ∈ l
  | [], _, _, h => by simp [parted] at h
  | [v], _, x, h => by simp only [parted, List.mem_singleton] at h; subst h; simp
  | a :: b :: l, k, x, h => by
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 (show x ∈ (a :: b :: l).map fun v => (v, root (k * u)) from h)
    exact hv

/-- **Noise at operations is one independent error for each effect.** -/
theorem prob_own {N : ℕ} {V : List ℕ} (fits : ∀ l ∈ U, threes l = true) (h0 : 0 ≤ u) (small : ∀ x ∈ k, 4 * (x * u) ≤ 1) (once : V.Nodup) (all : ∀ l ∈ U, ∀ v ∈ l, v ∈ V) (low : ∀ v ∈ V, v < 2 ^ N)
    (event : ℕ → Bool) : ℙ (shared u U k) (fun T => event T.flips = true) = ℙ (own V fun j => rateOf u U k (V.getD j 0)) fun T => event T.flips = true := by
  have parts : ∀ x ∈ apartOf u U k, x.1 ∈ V := fun x hx => by
    obtain ⟨l, hl, hx⟩ := List.mem_flatten.1 hx
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hl
    rw [List.getElem_zipWith] at hx
    exact all _ (List.getElem_mem _) _ (parted_mem hx)
  have law : weight (rowsFor (shared u U k)) = flipLaw (apartOf u U k) := flipLaw_parted h0 fits small
  rw [prob_flips (N := N) (fun l hl x hx => ?_), prob_flips (N := N) (fun l hl x hx => ?_), law, own_map (rateOf u U k), flipLaw_gather once parts]
  · exact sum_congr rfl fun v _ => by rw [flipLaw_single]; rfl
  · rw [own_map (rateOf u U k)] at hl
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hl
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hy
    simp only [List.mem_singleton] at hx; subst hx; exact low v hv
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hl
    simp only [shared, List.getElem_zipWith, List.mem_map] at hx
    obtain ⟨v, hv, rfl⟩ := hx
    exact low v (all _ (List.getElem_mem _) v hv)

/-- The shares of all errors that flip `v`. -/
def shareOf : List (List ℕ) → List ℕ → ℕ → ℕ
  | l :: U, k :: K, v => l.count v * k + shareOf U K v
  | _, _, _ => 0

/-- The errors that flip `v`, each with its share. -/
theorem chances_shares (h0 : 0 ≤ u) {w : ℕ} (v : ℕ) : ∀ {U : List (List ℕ)} {k : List ℕ}, (∀ x ∈ U.zip k, 4 * (x.2 * u) ≤ 1 ∧ (x.1.length = 1 ∨ 4 * x.2 ≤ w)) →
    ∃ L : List (ℝ × ℝ), L.map Prod.snd = chancesOf (apartOf u U k) v ∧ (L.map Prod.fst).sum = shareOf U k v * u ∧ ∀ a ∈ L, 0 ≤ a.1 ∧ a.1 ≤ a.2 ∧ a.2 ≤ 1 / 2 ∧ a.2 ≤ a.1 * (1 + w * u)
  | [], k, _ => ⟨[], by simp [apartOf, chancesOf], by simp [shareOf], by simp⟩
  | l :: U, [], _ => ⟨[], by simp [apartOf, chancesOf], by simp [shareOf], by simp⟩
  | l :: U, k :: K, h => by
    obtain ⟨L, e1, e2, e3⟩ := chances_shares h0 (w := w) v (U := U) (k := K) fun x hx => h x (List.mem_cons_of_mem _ hx)
    obtain ⟨hk, hw⟩ := h (l, k) (by simp)
    simp only at hk hw
    have ku : (0 : ℝ) ≤ k * u := mul_nonneg (Nat.cast_nonneg _) h0
    have wu : (0 : ℝ) ≤ w * u := mul_nonneg (Nat.cast_nonneg _) h0
    -- the errors of this place, each with the probability `q`
    have here : ∀ q : ℝ, k * u ≤ q → q ≤ 1 / 2 → q ≤ k * u * (1 + w * u) → parted u l k = l.map (fun x => (x, q)) →
        ∃ L : List (ℝ × ℝ), L.map Prod.snd = chancesOf (apartOf u (l :: U) (k :: K)) v ∧ (L.map Prod.fst).sum = shareOf (l :: U) (k :: K) v * u ∧
          ∀ a ∈ L, 0 ≤ a.1 ∧ a.1 ≤ a.2 ∧ a.2 ≤ 1 / 2 ∧ a.2 ≤ a.1 * (1 + w * u) := fun q q1 q2 q3 e => by
      have count : ((l.map fun x => (x, q)).filter fun x => x.1 = v).map (·.2) = List.replicate (l.count v) q := by
        rw [List.filter_map, List.map_map, List.eq_replicate_iff]
        refine ⟨?_, fun b hb => ?_⟩
        · rw [List.length_map, List.count, List.countP_eq_length_filter]
          congr 1
        · obtain ⟨x, -, rfl⟩ := List.mem_map.1 hb; rfl
      refine ⟨List.replicate (l.count v) ((k : ℝ) * u, q) ++ L, ?_, ?_, fun a ha => ?_⟩
      · have step : apartOf u (l :: U) (k :: K) = parted u l k ++ apartOf u U K := by simp [apartOf]
        rw [List.map_append, e1, List.map_replicate, step, chancesOf, chancesOf, List.filter_append, List.map_append, e, count]
      · rw [List.map_append, List.sum_append, e2, List.map_replicate, List.sum_replicate, nsmul_eq_mul, shareOf]; push_cast; ring
      · rcases List.mem_append.1 ha with ha | ha
        · rw [(List.mem_replicate.1 ha).2]; exact ⟨ku, q1, q2, q3⟩
        · exact e3 a ha
    by_cases one : ∃ x, l = [x]
    · obtain ⟨x, rfl⟩ := one
      exact here (k * u) le_rfl (by linarith) (by nlinarith [mul_nonneg ku wu]) (by simp [parted])
    · have hw := hw.resolve_left fun e => one (List.length_eq_one_iff.1 e)
      obtain ⟨b1, b2, b3⟩ := root_bounds ku hk
      have hw' : (4 : ℝ) * k ≤ w := by exact_mod_cast hw
      refine here (root (k * u)) b1 b2 (b3.trans (mul_le_mul_of_nonneg_left (by nlinarith) ku)) ?_
      unfold parted
      split
      · rename_i x; exact absurd ⟨x, rfl⟩ one
      · rfl

theorem rate_bounds (h0 : 0 ≤ u) {w : ℕ} (v : ℕ) (h : ∀ x ∈ U.zip k, 4 * (x.2 * u) ≤ 1 ∧ (x.1.length = 1 ∨ 4 * x.2 ≤ w)) :
    0 ≤ rateOf u U k v ∧ rateOf u U k v ≤ 1 / 2 ∧ (shareOf U k v : ℝ) * u * (1 - shareOf U k v * u) ≤ rateOf u U k v ∧ rateOf u U k v ≤ shareOf U k v * (u * (1 + w * u)) := by
  obtain ⟨L, e1, e2, e3⟩ := chances_shares h0 (w := w) v h
  have half : ∀ q ∈ L.map Prod.snd, 0 ≤ q ∧ q ≤ 1 / 2 := fun q hq => by
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hq
    exact ⟨(e3 a ha).1.trans (e3 a ha).2.1, (e3 a ha).2.2.1⟩
  obtain ⟨b1, b2, b3⟩ := unpaired_bounds half
  have low := unpaired_least (f := Prod.snd) (g := Prod.fst) (l := L) fun a ha => ⟨(e3 a ha).1, (e3 a ha).2.1, (e3 a ha).2.2.1⟩
  rw [rateOf, ← e1]
  refine ⟨b1, b2, le_trans (le_of_eq ?_) low, b3.trans ?_⟩
  · rw [e2]; ring
  · have : (L.map Prod.snd).sum ≤ (L.map fun a => a.1 * (1 + w * u)).sum := List.sum_le_sum fun a ha => (e3 a ha).2.2.2
    rw [List.sum_map_mul_right, e2] at this
    linarith
end LogicalQ.Noise
