import LogicalQ.BridgeQuiet
/-!
# From a theorem about the memory of LerProof to an assertion about a program, for every number of rounds

`Stored.law`: the program of the assertion `S.at_ k`, a memory with `k + 1` rounds, has the law of `LerProof.memory d (k + 1)`.  So a bound for this circuit, with `k` and `p` as
variables, is the bound for the program with its noise.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Asked Values Terms Laps ReadsAs Matches Sign)
open ScalerCore.Clifford (Op)
variable {n : ℕ}

namespace Stored
variable {S : Stored n} {w : Local} {k : ℕ}

/-- **What the kernel checks about the values without errors** -/
structure Calm (S : Stored n) (w : Local) : Prop where
  sizes : S.laps.first.size = w.a.size ∧ S.laps.round.size = w.b.size ∧ S.laps.last.size = w.c.size
  checks : (((w.reading S.first S.more).cs.zip (w.reading S.first S.more).ds).all fun x => S.laps.calm x.1 x.2) = true
  row : S.laps.toOne (S.laps.last.back w.row []) = true

theorem cs_less (h : S.Fits w) (g : S.Gets w) : ∀ m ∈ (w.reading S.first S.more).cs, m < w.b.size := fun m hm => by
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hm
  have := List.mem_range.1 hj
  have many := g.many
  have numbers := h.numbers
  simp only [List.all_eq_true, decide_eq_true_eq] at numbers
  have hi : S.first + j < w.checks.length := by omega
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; exact (numbers _ (List.getElem_mem hi)).2.2
theorem ds_less (g : S.Gets w) : ∀ l ∈ (w.reading S.first S.more).ds, ∀ x ∈ l, x < w.c.size := fun l hl x hx => by
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hl
  have ends := g.ends
  simp only [List.all_eq_true, decide_eq_true_eq] at ends
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hy
  exact (ends (w.last[i], i) (by rw [List.mem_zipIdx_iff_getElem?]; exact List.getElem?_eq_getElem hi)).2.1 x (List.mem_of_mem_tail hx)
theorem zip_of (g : S.Gets w) {m : ℕ} (hm : m ∈ (w.reading S.first S.more).cs) : ∃ ds, (m, ds) ∈ (w.reading S.first S.more).cs.zip (w.reading S.first S.more).ds := by
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hm
  have len : (w.reading S.first S.more).ds.length = (w.reading S.first S.more).cs.length := by simp [Local.reading, g.last]
  exact ⟨(w.reading S.first S.more).ds[i]'(by omega), by rw [List.mem_iff_getElem]; exact ⟨i, by simp [len, hi], by simp⟩⟩

theorem value_eq : (w.row.map (w.at_ k + ·)).map (1 + ·) = (w.reading S.first S.more).value (1 + w.a.size) k := by
  simp only [ReadsAs.value, Local.reading, Local.at_, List.map_map, Function.comp_def, Nat.add_assoc]

/-- All numbers are numbers of results. -/
theorem told_fits (h : S.Fits w) (g : S.Gets w) (k : ℕ) : (S.told_ w k).fits (1 + w.size k) 0 = true := by
  have one := cs_less h g
  have two := ds_less g
  have small := g.small
  have less : ∀ t ≤ k, ∀ m < w.c.size, (m < w.b.size ∨ t = k) → 1 + w.a.size + t * w.b.size + m < 1 + w.size k := fun t ht m hm hm' => by
    simp only [Local.size, Local.at_]
    rcases hm' with hm' | rfl
    · have : t * w.b.size ≤ k * w.b.size := Nat.mul_le_mul_right _ ht
      omega
    · omega
  simp only [Asked.fits, told_, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, ReadsAs.bits]
  refine ⟨fun l hl x hx => ?_, fun u hu => ?_⟩
  · simp only [List.mem_append, List.mem_map, List.mem_flatMap, List.mem_range] at hl
    rcases hl with ⟨m, hm, rfl⟩ | ⟨t, ht, m, hm, rfl⟩ | ⟨y, hy, rfl⟩
    · obtain rfl := List.mem_singleton.1 hx
      have := less 0 (Nat.zero_le _) m (by have := one m hm; omega) (.inl (one m hm)); omega
    · have b := one m hm
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl
      · exact less t (by omega) m (by omega) (.inl b)
      · exact less (t + 1) (by omega) m (by omega) (.inl b)
    · have hy := List.of_mem_zip hy
      rcases List.mem_cons.1 hx with rfl | hx
      · exact less k le_rfl _ (by have := one _ hy.1; omega) (.inr rfl)
      · obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hx; exact less k le_rfl z (two _ hy.2 z hz) (.inr rfl)
  · obtain rfl := List.mem_singleton.1 hu
    refine ⟨nofun, fun x hx => ?_⟩
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
    have := g.row.2 z hz
    simp only [Local.size]; omega

theorem table_eq (h : S.Fits w) (g : S.Gets w) (r : S.Runs w) (c : S.Calm w) (k : ℕ) : ∃ T, (S.told_ w k).table n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) [] = some T := by
  refine Laps.table r.right (by simp) ?_
  have := told_fits h g k
  rw [c.sizes.1, c.sizes.2.1, c.sizes.2.2]
  simpa only [Local.size, Local.at_, List.length_singleton, Nat.add_assoc] using this

/-- **Without errors nothing is flipped**, for every number of rounds. -/
theorem quiet_eq (h : S.Fits w) (g : S.Gets w) (r : S.Runs w) (c : S.Calm w) (k : ℕ) : (S.told_ w k).Quiet n [([], false)] (S.laps.does k) [] := by
  obtain ⟨T, table⟩ := table_eq h g r c k
  refine Asked.known_right (k := 0) (x := []) (start := [([], ⟨0, false⟩)]) table (Laps.steps_right r.right) ?_
  have right := r.right
  simp only [Laps.right, Noise.Lap.right, Bool.and_eq_true] at right
  have plain : S.laps.round.ops.all Noise.plain = true ∧ S.laps.last.ops.all Noise.plain = true := ⟨right.2.1.2.2.1, right.2.2.2.2.1⟩
  have checks := c.checks
  simp only [List.all_eq_true, Laps.calm, Bool.and_eq_true] at checks
  have one := cs_less h g
  have small := g.small
  obtain ⟨s1, s2, s3⟩ := c.sizes
  simp only [Asked.known, List.map_nil, List.append_nil, Bool.and_eq_true, List.all_eq_true, told_, ReadsAs.bits]
  have same (t m : ℕ) : 1 + w.a.size + t * w.b.size + m = ([([], ⟨0, false⟩)] : Noise.SignSums).length + S.laps.first.size + t * S.laps.round.size + m := by rw [s1, s2]; rfl
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · simp only [List.mem_append, List.mem_map, List.mem_flatMap, List.mem_range] at hl
    rcases hl with ⟨m, hm, rfl⟩ | ⟨t, ht, m, hm, rfl⟩ | ⟨y, hy, rfl⟩
    · obtain ⟨ds, hds⟩ := zip_of g hm
      obtain ⟨-, last, round, -⟩ := checks _ hds
      rcases Nat.eq_zero_or_pos k with rfl | pos
      · have := Laps.knows_last (k := 0) (start := [([], ⟨0, false⟩)]) last
        rw [List.map_singleton, ← same] at this; simpa using this
      · have := Laps.knows_round (k := k) (start := [([], ⟨0, false⟩)]) plain (by rw [s2]; exact one m hm) pos round
        rw [← same] at this; simpa using this
    · obtain ⟨ds, hds⟩ := zip_of g hm
      obtain ⟨-, -, -, last, round⟩ := checks _ hds
      have := Laps.knows_two (k := k) (start := [([], ⟨0, false⟩)]) plain (by rw [s2]; exact one m hm) (by rw [s2, s3]; exact small) ht last round
      rwa [← same, ← same] at this
    · have := Laps.knows_last (k := k) (start := [([], ⟨0, false⟩)]) (checks y hy).1
      rw [List.map_cons, ← same, List.map_congr_left fun z _ => (same k z).symm] at this; exact this
  · obtain rfl := List.mem_singleton.1 hu
    have := Laps.knows_last (k := k) (start := [([], ⟨0, false⟩)]) c.row
    rw [List.map_congr_left fun z _ => (same k z).symm] at this
    have e : (w.row.map (w.at_ k + ·)).map (1 + ·) = w.row.map (1 + w.a.size + k * w.b.size + ·) := by
      rw [List.map_map]; exact List.map_congr_left fun x _ => by simp only [Function.comp_apply, Local.at_]; omega
    rw [← e] at this
    exact this

/-- **The bridge for a memory with any number of rounds.**  What holds for the law of `LerProof.memory d (k + 1)` for all fractions `p = a / b` up to `α / β`, with an end that is
a continuous function of `p`, holds for the program with its noise, for every real `p` up to `α / β`.  `φ` is any event about the bits of the decoder and the flip of `L`. -/
theorem law (h : S.Fits w) (g : S.Gets w) (r : S.Runs w) (c : S.Calm w) {names : Terms} {d m α β : ℕ} {qubits results : List ℕ}
    (same : Matches S.laps names d (w.reading S.first S.more) qubits results) (ok : S.laps.can names 15 m α β = true) (range : 0 < 15 ∧ 0 < β ∧ m * α ≤ β * 15) (pos : 0 < α)
    (noise : S.noise.IsNoiseOf S.data S.resting (Noise.unroll (S.laps.circuit k))) (φ : ℕ → ℕ → Bool) {G : ℝ → ℝ} (hG : Continuous G) {s : Sign}
    (every : ∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β → s.Holds (((LerProof.memory d (k + 1) a b).expect fun x y => if φ x y then 1 else 0 : ℚ) : ℝ) (G (a / b)))
    {V : Values} (hV : S.data.Fits V) {t : ℝ} (hn : names.Right (S.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).tells φ) s (G t) := by
  obtain ⟨T, table⟩ := table_eq h g r c k
  refine Asked.bridge noise (Laps.steps_right r.right) table (quiet_eq h g r c k) (ok := Laps.can_right ok) range pos hG (fun a b hb le => ?_) hV hn h0 h1
  have zero : w.a.size = 0 := c.sizes.1.symm.trans same.sizes.1
  have law := same.expect (A := S.told_ w k) ok (s := 1) (k := k) (by show (w.reading S.first S.more).bits (1 + w.a.size) k = _; rw [zero]) (by
    show [(w.row.map (w.at_ k + ·)).map (1 + ·)] = _; rw [value_eq (S := S), zero]) a b
  show s.Holds (((Asked.circuit (S.told_ w k) names 15 (Noise.unroll (S.laps.circuit k)) (S.laps.does k) 1 a (b * 15)).expect _ : ℚ) : ℝ) _
  rw [law]
  exact every a b hb le
end Stored
end LogicalQ
