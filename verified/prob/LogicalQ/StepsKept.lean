import LogicalQ.StepsSum
import LerProof.Kept
/-!
# The shots that are kept

Without a decoder, only the shots count in which all bits `d` are 0.  Then there are two numbers: how often this is, and the rate of the event in these shots:

    few ≤ ℙ[ d = 0 ] ≤ many        low · ℙ[ d = 0 ] ≤ ℙ[ L ≠ 0 ∧ d = 0 ] ≤ high · ℙ[ d = 0 ]        0 < few
    ───────────────────────────────────────────────────────────────────────────────
    few ≤ ℙ[ d = 0 ] ≤ many,  low ≤ ℙ[ L ≠ 0 | d = 0 ] ≤ high

Both are probabilities of the same final state, by Born's rule.
-/
namespace LogicalQ
open LerProof (ind)
open Noise
variable {n : ℕ}

private theorem ite_ind {b : Bool} {A : Prop} (h : b = true ↔ A) : (if b = true then (1 : ℚ) else 0) = ind A := by
  by_cases a : A
  · rw [LerProof.ind_true a, if_pos (h.2 a)]
  · rw [LerProof.ind_false a, if_neg (a ∘ h.1)]

/-- **From the two rates of the table to the assertion**, for an event that is one comparison. -/
theorem Experiment.holds_kept (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {few many low high : ℚ} {t : ℝ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = []) (event : f.asked.event = .unequal 0)
    (rate : LerProof.Kept.Rate (asCircuit den f.asked.bits.length f.asked.parts.length W) few many low high) (some : 0 < few)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t) (told : often ≠ [])
    (much : ∀ V, e.InRange V → ∀ b ∈ often, b.1 = .ge ∧ b.2.at V ≤ few ∨ b.1 = .le ∧ many ≤ b.2.at V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  have at_ (l : ℕ) (hl : l < 2) : f.asked.at l none = decide (l ≠ 0) := by
    simp only [Asked.at, event, one, Asked.Event.at, List.getElem?_cons_zero, Unequal.at, plain]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hl with h | rfl
    · obtain rfl := Nat.lt_one_iff.1 h; decide
    · decide
  have holds {s : Sign} {q x a b : ℝ} (h : s = .ge ∧ q ≤ a ∨ s = .le ∧ b ≤ q) (low : a ≤ x) (high : x ≤ b) : s.Holds x q := by
    rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact h.trans low
    · exact high.trans h
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, T, is, -, -, prob⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  set C := asCircuit den f.asked.bits.length f.asked.parts.length W
  have zero := prob fun d _ => decide (d = 0)
  have both := prob fun d a => f.asked.at a none && decide (d = 0)
  rw [show f.asked.tells (fun d _ => decide (d = 0)) = fun r _ => f.asked.word r = 0 by funext r v; simp [Asked.tells],
    show (C.expect fun d a => if decide (d = 0) = true then 1 else 0) = C.expect fun s _ => ind (s = 0) from
      expect_congr fun s l _ => ite_ind decide_eq_true_iff] at zero
  rw [show f.asked.tells (fun d a => f.asked.at a none && decide (d = 0)) = fun r v => f.asked.holds (fun _ => none) r v ∧ f.asked.word r = 0 by
      funext r v; simp [Asked.tells, Asked.holds],
    show (C.expect fun d a => if (f.asked.at a none && decide (d = 0)) = true then 1 else 0) = C.expect fun s l => ind (s = 0 ∧ l ≠ 0) from
      expect_congr fun s l hl => by
        rw [asCircuit_observables, one] at hl
        rw [at_ l hl]; exact ite_ind (by simp [and_comm])] at both
  have pos := lt_of_lt_of_le some rate.few
  obtain ⟨l, h⟩ := rate.given some
  refine ⟨start, is, ?_⟩
  dsimp only
  rw [kept]
  refine ⟨told, fun v hv => ?_, fun b hb => zero.of_eq ?_, fun b hb => Model.ends_if both zero (by exact_mod_cast pos) ?_⟩
  · rw [one] at hv; obtain rfl := List.mem_singleton.1 hv; exact plain
  · exact holds (much V inside b hb) (by exact_mod_cast rate.few) (by exact_mod_cast rate.many)
  · refine holds (ends V inside b hb) ?_ ?_ <;> rw [← Rat.cast_div] <;> exact_mod_cast ‹_›

end LogicalQ
