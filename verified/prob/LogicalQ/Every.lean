import LogicalQ.SetNoise
/-!
# A lower end for every decoder, from a sum

A decoder has one answer for each syndrome.  If the event is at least as likely as `q'` for every table of answers, then `≥ q` can be derived for each `q < q'`, with the rule
H-groups alone (`Derives.every`): the errors with one syndrome are one group, each of them as often as its probability says, in steps of `1/M`.

So a lower end for all decoders is a statement about sums of probabilities, and any way to find it is allowed.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Finset
variable {W : Sources} {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X}

open Classical in
/-- **Whatever is true for every table of answers can be derived.** -/
theorem Derives.every {B : Run → Prop} {q q' : ℝ} (less : q < q') (all : ∀ answer : ℕ → Option ℕ, q' ≤ ℙ W fun T => B ⟨T, answer (T.syndrome D)⟩) :
    Derives W D C words B .ge q := by
  set P := possible W with hP
  obtain ⟨M, hM⟩ : ∃ M : ℕ, (#P : ℝ) < M * (q' - q) := by
    obtain ⟨M, h⟩ := exists_nat_gt ((#P : ℝ) / (q' - q)); exact ⟨M, (div_lt_iff₀ (sub_pos.2 less)).1 h⟩
  have card : (0 : ℝ) ≤ #P := Nat.cast_nonneg _
  have M0 : (0 : ℝ) < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · rw [h, Nat.cast_zero, zero_mul] at hM; linarith
    · exact_mod_cast h
  let m : Happened → ℕ := fun T => ⌊M * ℙ W (· = T)⌋₊
  let Z : ℕ → Finset Happened := fun s => P.filter fun T => T.syndrome D = s
  let Y : ℕ → List Happened := fun s => (Z s).toList.flatMap fun T => List.replicate (m T) T
  have many : ∀ s c, howMany B (Y s) c = ∑ T ∈ Z s, if B ⟨T, c⟩ then m T else 0 := fun s c => by
    rw [howMany, List.countP_flatMap, Finset.sum_map_toList]
    refine sum_congr rfl fun T _ => ?_
    simp only [Function.comp_apply, List.countP_replicate, decide_eq_true_eq]
  have once : ∀ s E, (Y s).count E = if E ∈ Z s then m E else 0 := fun s E => by
    rw [List.count_flatMap, Finset.sum_map_toList]
    simp only [Function.comp_apply, List.count_replicate, beq_iff_eq]
    rw [Finset.sum_ite_eq' (Z s) E m]
  have least : ∀ s, ∃ c, ∀ c', howMany B (Y s) c ≤ howMany B (Y s) c' := fun s => by
    obtain ⟨n, ⟨c, rfl⟩, h⟩ := WellFounded.has_min Nat.lt_wfRel.wf (Set.range fun c => howMany B (Y s) c) ⟨_, none, rfl⟩
    exact ⟨c, fun c' => not_lt.1 (h _ ⟨c', rfl⟩)⟩
  choose answer min using least
  refine Rules.group ((P.image (·.syndrome D)).toList.map fun s => ((M : ℝ)⁻¹, howMany B (Y s) (answer s), Y s)) (fun fair => ⟨fun y hy => ?_, fun y hy => ?_, fun E => ?_⟩) ?_
  · obtain ⟨s, -, rfl⟩ := List.mem_map.1 hy; exact inv_nonneg.2 M0.le
  · obtain ⟨s, -, rfl⟩ := List.mem_map.1 hy
    have inside : ∀ T ∈ Y s, T.syndrome D = s := fun T hT => by
      obtain ⟨S, hS, h⟩ := List.mem_flatMap.1 hT
      rw [(List.mem_replicate.1 h).2]
      exact (mem_filter.1 (mem_toList.1 hS)).2
    exact ⟨fun T hT S hS => (inside S hS).trans (inside T hT).symm, .inl fun c => min s c⟩
  · rw [List.map_map, Finset.sum_map_toList]
    have pos : 0 ≤ ℙ W (· = E) := ℙ_nonneg fair _
    have le : (M : ℝ)⁻¹ * m E ≤ ℙ W (· = E) := by
      rw [inv_mul_le_iff₀ M0]
      exact Nat.floor_le (mul_nonneg M0.le pos)
    refine le_trans ?_ le
    have each : ∀ s, (M : ℝ)⁻¹ * ((Y s).count E : ℝ) = if s = E.syndrome D then (if E ∈ P then (M : ℝ)⁻¹ * m E else 0) else 0 := fun s => by
      rw [once]
      by_cases h1 : E ∈ P <;> by_cases h2 : s = E.syndrome D
      · subst h2; simp [Z, h1]
      · have : ¬ E.syndrome D = s := fun e => h2 e.symm
        simp [Z, h1, h2, this]
      · simp [Z, h1]
      · simp [Z, h1]
    simp only [Function.comp_def, each]
    rw [Finset.sum_ite_eq']
    have : (0 : ℝ) ≤ (M : ℝ)⁻¹ * m E := by positivity
    split_ifs <;> first | exact le_rfl | exact this
  · rw [List.map_map, Finset.sum_map_toList]
    have enough := all answer
    rw [prob_finset] at enough
    have sums : ∑ s ∈ P.image (·.syndrome D), (howMany B (Y s) (answer s) : ℝ) = ∑ T ∈ P, if B ⟨T, answer (T.syndrome D)⟩ then (m T : ℝ) else 0 := by
      rw [← Finset.sum_fiberwise_of_maps_to (t := P.image (·.syndrome D)) (g := fun T : Happened => T.syndrome D) fun T hT => mem_image_of_mem _ hT]
      refine sum_congr rfl fun s _ => ?_
      rw [many, Nat.cast_sum]
      refine sum_congr rfl fun T hT => ?_
      rw [(mem_filter.1 hT).2]
      split_ifs <;> simp
    simp only [Function.comp_def]
    rw [← mul_sum, sums, le_inv_mul_iff₀ M0]
    have each : ∀ T ∈ P, (M : ℝ) * (if B ⟨T, answer (T.syndrome D)⟩ then ℙ W (· = T) else 0) - 1 ≤ if B ⟨T, answer (T.syndrome D)⟩ then (m T : ℝ) else 0 := fun T _ => by
      split_ifs
      · have := Nat.lt_floor_add_one ((M : ℝ) * ℙ W (· = T)); show _ ≤ ((⌊_⌋₊ : ℕ) : ℝ); linarith
      · simp
    have total := sum_le_sum each
    rw [sum_sub_distrib, ← mul_sum, sum_const, nsmul_eq_mul, mul_one] at total
    have := mul_le_mul_of_nonneg_left enough M0.le
    nlinarith
end LogicalQ.Noise
