import LogicalQ.OwnRates
/-!
# The table of the effects, compared with the places of the circuit

The noise is a list `U` of places, each with what its errors flip, and with a share `k`.  `I` says for each of these errors which number it has in the table.  `tableOk` checks that the table has
each effect once, and that its share there is the sum of the shares of all errors with this effect (`table_right`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Noise (shareOf)
open LerProof (lane lane_add lane_single)

/-- Numbers in lanes. -/
theorem lane_list {K : ℕ} : ∀ {L : List (ℕ × ℕ)}, (L.map (·.2)).sum < 2 ^ K → ∀ j, lane K (L.map fun x => x.2 <<< (K * x.1)).sum j = (L.map fun x => if j = x.1 then x.2 else 0).sum
  | [], _, j => by simp [lane]
  | x :: L, small, j => by
    simp only [List.map_cons, List.sum_cons] at small ⊢
    have ih := lane_list (K := K) (L := L) (by omega)
    have le : ∀ j, (L.map fun x => if j = x.1 then x.2 else 0).sum ≤ (L.map (·.2)).sum := fun j => List.sum_le_sum fun x _ => by split_ifs <;> simp
    have one := fun j => lane_single (k := K) (c := x.2) (by omega) x.1 j
    rw [lane_add fun j => ?_, one, ih]
    rw [one, ih]; have := le j; split_ifs <;> omega

/-- The table is ordered up to place `n`. -/
noncomputable def ordered (t : Table) (n : ℕ) : Bool := Nat.rec true (fun i ih => Bool.and (Nat.blt (valueAt t i) (valueAt t (Nat.succ i))) ih) n
theorem ordered_right {t : Table} : ∀ {n : ℕ}, ordered t n = true → ∀ i j, i < j → j ≤ n → valueAt t i < valueAt t j
  | 0, _, i, j, less, le => by omega
  | n + 1, h, i, j, less, le => by
    have h : Bool.and (Nat.blt (valueAt t n) (valueAt t (n + 1))) (ordered t n) = true := h
    rw [Bool.and_eq_true, Nat.blt_eq] at h
    rcases Nat.lt_or_eq_of_le le with l | rfl
    · exact ordered_right h.2 i j less (by omega)
    · rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.1 less) with l | rfl
      · exact (ordered_right h.2 i n l le_rfl).trans h.1
      · exact h.1

/-- The errors of one place have the numbers `I`. -/
noncomputable def placeOk (t : Table) (n : ℕ) (l : List ℕ) : List ℕ → Bool := List.rec (fun I => List.rec true (fun _ _ _ => false) I)
  (fun v _ ih I => List.rec false (fun i I _ => Bool.and (Bool.and (Nat.blt i n) (Nat.beq (valueAt t i) v)) (ih I)) I) l
theorem placeOk_right {t : Table} {n : ℕ} : ∀ {l I : List ℕ}, placeOk t n l I = true → l = I.map (valueAt t) ∧ ∀ i ∈ I, i < n
  | [], [], _ => by simp
  | [], _ :: _, h => absurd h (by simp [placeOk])
  | _ :: _, [], h => absurd h (by simp [placeOk])
  | v :: l, i :: I, h => by
    have h : Bool.and (Bool.and (Nat.blt i n) (Nat.beq (valueAt t i) v)) (placeOk t n l I) = true := h
    simp only [Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
    obtain ⟨a, b⟩ := placeOk_right h.2
    exact ⟨by rw [List.map_cons, h.1.2, ← a], fun j hj => (List.mem_cons.1 hj).elim (fun e => e ▸ h.1.1) (b j)⟩

/-- A place of the circuit: its errors, their share, and their numbers in the table. -/
structure Site where
  flips : List ℕ
  share : ℕ
  numbers : List ℕ

noncomputable def siteLanes (s : Site) : ℕ := sumOf (fun i => Nat.shiftLeft s.share (Nat.mul 16 i)) s.numbers
noncomputable def siteSum (s : Site) : ℕ := sumOf (fun _ => s.share) s.numbers

/-- The shares of the table, in lanes. -/
noncomputable def tableLanes (t : Table) (n : ℕ) : ℕ := Nat.rec 0 (fun i ih => Nat.add (Nat.shiftLeft (shareAt t i) (Nat.mul 16 i)) ih) n
noncomputable def tableSum (t : Table) (n : ℕ) : ℕ := Nat.rec 0 (fun i ih => Nat.add (shareAt t i) ih) n

noncomputable def tableOk (t : Table) (n m : ℕ) (S : List (List Site)) : Bool :=
  Bool.and (Bool.and (ordered t (Nat.pred n)) (Nat.blt (valueAt t (Nat.pred n)) (Nat.pow 2 m))) (Bool.and (allOf (allOf fun s => placeOk t n s.flips s.numbers) S)
    (Bool.and (Bool.and (Nat.blt (tableSum t n) 65536) (Nat.blt (sumOf (sumOf siteSum) S) 65536)) (Nat.beq (tableLanes t n) (sumOf (sumOf siteLanes) S))))

theorem tableLanes_eq (t : Table) : ∀ n, tableLanes t n = (((List.range n).map fun i => (i, shareAt t i)).map fun x => x.2 <<< (16 * x.1)).sum ∧ tableSum t n = (((List.range n).map fun i => (i, shareAt t i)).map (·.2)).sum
  | 0 => by simp [tableLanes, tableSum]
  | n + 1 => by
    obtain ⟨a, b⟩ := tableLanes_eq t n
    simp only [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    refine ⟨?_, ?_⟩
    · rw [← a, add_zero]; exact Nat.add_comm _ _
    · rw [← b, add_zero]; exact Nat.add_comm _ _

variable {t : Table} {n m : ℕ} {S : List (List Site)}

/-- **The table has every effect once, with all its shares.** -/
theorem table_right (h : tableOk t n m S = true) : (values t n).Nodup ∧ (∀ v ∈ values t n, v < 2 ^ m) ∧ (∀ l ∈ S.flatten.map Site.flips, ∀ v ∈ l, v ∈ values t n) ∧
    ∀ i < n, shareOf (S.flatten.map Site.flips) (S.flatten.map Site.share) (valueAt t i) = shareAt t i := by
  simp only [tableOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨⟨h1, h2⟩, h3, ⟨h4, h5⟩, h6⟩ := h
  have order := ordered_right h1
  have inj : ∀ i < n, ∀ j < n, valueAt t i = valueAt t j → i = j := fun i hi j hj e => by
    change _ = _ at e
    rcases Nat.lt_trichotomy i j with l | l | l
    · have := order i j l (by show j ≤ n - 1; omega); omega
    · exact l
    · have := order j i l (by show i ≤ n - 1; omega); omega
  have site : ∀ s ∈ S.flatten, s.flips = s.numbers.map (valueAt t) ∧ ∀ i ∈ s.numbers, i < n := fun s hs => by
    obtain ⟨l, hl, hs⟩ := List.mem_flatten.1 hs
    exact placeOk_right (allOf_right _ (allOf_right _ h3 l hl) s hs)
  refine ⟨?_, fun v hv => ?_, fun l hl v hv => ?_, fun i hi => ?_⟩
  · exact List.Nodup.map_on (fun i hi j hj e => inj i (List.mem_range.1 hi) j (List.mem_range.1 hj) e) List.nodup_range
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hv
    have hi := List.mem_range.1 hi
    have h2 : valueAt t (n - 1) < 2 ^ m := h2
    rcases Nat.lt_or_eq_of_le (by omega : i ≤ n - 1) with l | l
    · exact (order i (n - 1) l le_rfl).trans h2
    · rwa [l]
  · obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hl
    obtain ⟨e, low⟩ := site s hs
    rw [e] at hv
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hv
    exact List.mem_map.2 ⟨i, List.mem_range.2 (low i hi), rfl⟩
  · -- all errors of the circuit, each with its number and its share
    set L : List (ℕ × ℕ) := S.flatten.flatMap fun s => s.numbers.map fun i => (i, s.share) with hL
    have e1 : ∀ (f : ℕ × ℕ → ℕ) (g : Site → ℕ), (∀ s, g s = (s.numbers.map fun i => f (i, s.share)).sum) → sumOf (sumOf g) S = (L.map f).sum := fun f g hg => by
      rw [hL, List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map, List.map_flatten, List.sum_flatten, List.map_map, sumOf_eq]
      refine congrArg List.sum (List.map_congr_left fun l _ => ?_)
      rw [sumOf_eq]
      refine congrArg List.sum (List.map_congr_left fun s _ => ?_)
      simp only [Function.comp_apply, List.map_map, hg]; rfl
    have a1 := e1 (fun x => x.2 <<< (16 * x.1)) siteLanes fun s => sumOf_eq _ _
    have a2 := e1 (·.2) siteSum fun s => sumOf_eq _ _
    obtain ⟨b1, b2⟩ := tableLanes_eq t n
    have left := lane_list (K := 16) (L := (List.range n).map fun i => (i, shareAt t i)) (by rw [← b2]; exact h4) i
    have right := lane_list (K := 16) (L := L) (by rw [← a2]; exact h5) i
    rw [← b1, h6, a1, right] at left
    have table : (((List.range n).map fun i => (i, shareAt t i)).map fun x => if i = x.1 then x.2 else 0).sum = shareAt t i := by
      rw [List.map_map, ← List.sum_toFinset _ List.nodup_range]
      simp only [Function.comp_apply]
      rw [Finset.sum_ite_eq, if_pos (by simpa using hi)]
    rw [table] at left
    rw [← left, hL]
    have : ∀ l : List Site, (∀ s ∈ l, s.flips = s.numbers.map (valueAt t) ∧ ∀ i ∈ s.numbers, i < n) →
        shareOf (l.map Site.flips) (l.map Site.share) (valueAt t i) = ((l.flatMap fun s => s.numbers.map fun i => (i, s.share)).map fun x => if i = x.1 then x.2 else 0).sum := fun l => by
      induction l with
      | nil => intro _; simp [shareOf]
      | cons s l ih =>
        intro all
        obtain ⟨e, low⟩ := all s (by simp)
        rw [List.map_cons, List.map_cons, shareOf, ih fun s hs => all s (List.mem_cons_of_mem _ hs), List.flatMap_cons, List.map_append, List.sum_append, e]
        congr 1
        have : ∀ N : List ℕ, (∀ j ∈ N, j < n) → (N.map (valueAt t)).count (valueAt t i) * s.share = ((N.map fun j => (j, s.share)).map fun x => if i = x.1 then x.2 else 0).sum := fun N => by
          induction N with
          | nil => intro _; simp
          | cons j N ih =>
            intro low
            have ih := ih fun j hj => low j (List.mem_cons_of_mem _ hj)
            rw [List.map_cons, List.count_cons, List.map_cons, List.map_cons, List.sum_cons, ← ih, add_mul, add_comm]
            congr 1
            by_cases same : i = j
            · subst same; simp
            · have : ¬ valueAt t j = valueAt t i := fun e => same (inj j (low j (by simp)) i hi e).symm
              simp [same, this]
        exact this _ low
    exact this _ site
end LogicalQ.Ways
