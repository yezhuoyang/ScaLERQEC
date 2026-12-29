import LogicalQ.ForNear
import LogicalQ.StepsWays
/-!
# A lower end for every decoder: at one `p`, and for one round

An assertion about every decoder that reads `d` says `ℙ[event] ≥ low(p)` for all `p ≤ p₀`.  `Experiment.Holds.at` gives one for a single `p`, with a number as its end.

Some papers print the rate of one round.  They get it from the rate `P` of `r` rounds with the formula `1 − (1 − P)^(1/r)`.  It is right if all rounds are equally good and
independent, and nothing here says so: `OneRound` is about the formula.

`Stretch.next` puts the rounds of a circuit together, one after the other.
-/
namespace LogicalQ
open Noise ScalerCore.Clifford
variable {n : ℕ}

/-! ## At one `p` -/
namespace Experiment
variable {e : Experiment n}

/-- **H-weaken**, for every decoder: a smaller range, and ends that follow from the old ones there. -/
theorem Holds.at (h : e.Holds) (whose : e.whose = .every) {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)}
    (allowed : ({ e with range, ends, name } : Experiment n).allowed = true) (inside : ∀ V, ({ e with range, ends, name } : Experiment n).InRange V → e.InRange V)
    (weaker : ∀ V, ({ e with range, ends, name } : Experiment n).InRange V → ∀ b ∈ ends, ∃ a ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ a.2.at V) :
    ({ e with range, ends, name } : Experiment n).Holds := by
  obtain ⟨right, given, asked, operators, same, found, all⟩ := h
  refine ⟨right, given, asked, operators, same_at same allowed, asked_at.trans found, fun V fits is x hx => ?_⟩
  obtain ⟨start, starts, all⟩ := all V fits (inside V is) x hx
  refine ⟨start, starts, ?_⟩
  simp only [whose] at all ⊢
  obtain ⟨least, every⟩ := all
  refine ⟨fun b hb => (weaker V is b hb).choose_spec.2.1, fun decoder b hb => ?_⟩
  obtain ⟨a, ha, ge, le⟩ := weaker V is b hb
  have old := every decoder a ha
  rw [least a ha] at old
  rw [ge]
  obtain ⟨c, hc, ht, old⟩ := old
  exact ⟨c, hc, ht, fun ψ hψ results => le.trans (old ψ hψ results)⟩

/-- `x = q` -/
theorem InRange.point {x : String} {q : Rate} {V : Values} (h : e.InRange V) (range : e.range = [[q, .name x, q]]) : V.number x = q.at V := by
  have h := h _ (range ▸ List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  exact le_antisymm h.2.1 h.1.1
/-- `a ≤ x ≤ b` -/
theorem inRange_of {x : String} {a b : Rate} {V : Values} (range : e.range = [[a, .name x, b]]) (low : a.at V ≤ V.number x) (high : V.number x ≤ b.at V) : e.InRange V := by
  intro r hr
  obtain rfl := List.mem_singleton.1 (range ▸ hr)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  exact ⟨⟨low, low.trans high⟩, high, by simp⟩
end Experiment

/-! ## For one round -/

/-- `1 − (1 − P)^(1/r)` -/
noncomputable def oneRound (r : ℕ) (P : ℝ) : ℝ := 1 - (1 - P) ^ (1 / r : ℝ)
/-- **The unit of a paper**: if `P ≥ low`, then `1 − (1 − P)^(1/r) ≥ a`. -/
def OneRound (r : ℕ) (low a : ℚ) : Prop := ∀ P : ℝ, low ≤ P → P ≤ 1 → a ≤ oneRound r P

theorem oneRound_least {r : ℕ} {low a : ℚ} (ok : 0 < r ∧ a ≤ 1 ∧ 1 - low ≤ (1 - a) ^ r) : OneRound r low a := fun P h one => by
  obtain ⟨r0, a1, le⟩ := ok
  have pos : 0 ≤ 1 - P := sub_nonneg.2 one
  have root : ((1 - P) ^ (1 / r : ℝ)) ^ r = 1 - P := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul pos, one_div_mul_cancel (Nat.cast_ne_zero.2 r0.ne'), Real.rpow_one]
  have le : (1 - low : ℝ) ≤ (1 - a) ^ r := by exact_mod_cast le
  have := le_of_pow_le_pow_left₀ r0.ne' (sub_nonneg.2 (by exact_mod_cast a1 : (a : ℝ) ≤ 1)) (root.trans_le ((by linarith : 1 - P ≤ 1 - (low : ℝ)).trans le))
  unfold oneRound
  linarith

/-! ## One round after the other -/
namespace Noise

/-- A stretch with the first `N` places, and then the others. -/
theorem Stretch.next {R : Reading} {given given' : List (List Op)} {lines lines' : List Noisy} {p q r : Pos} {a b c : Flat} {U : List (List ℕ)} {k : List ℕ} {N : ℕ}
    (h : Stretch R given lines p q a b (U.take N) (k.take N)) (h' : Stretch R given' lines' q r b c (U.drop N) (k.drop N)) :
    Stretch R (given ++ given') (lines ++ lines') p r a c U k := by
  have := h.join h'
  rwa [List.take_append_drop, List.take_append_drop] at this
end Noise

/-- **H-flow**, one round after the other. -/
theorem H_flow_circuit {e : Experiment n} {f : Found} {F : Families} {d : Families.Data} {V : Values} (h : f.Right e) : (FamiliesFact.fact .flow).Holds e f F d V := h.flow (V := V)
end LogicalQ
