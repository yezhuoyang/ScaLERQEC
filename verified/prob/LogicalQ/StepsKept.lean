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

/-! ## The lines of the derivation -/

/-- What a line of the derivation says. -/
inductive KeptFact
  /-- With the errors `T`, the bits are `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ T: E ⇔ L(T) = 1` -/
  | decided
  /-- `ℙ[ ∂T = 0 ] ⋈ q` -/
  | often (s : Sign) (q : Rate)
  /-- `ℙ[ L(T) = 1 | ∂T = 0 ] ⋈ q` -/
  | given (s : Sign) (q : Rate)

/-- `ℙ[ ∂T = 0 ]` and `ℙ[ L(T) = 1 ∧ ∂T = 0 ]` -/
noncomputable def zeros (C : LerProof.Circuit) : ℚ := C.expect fun s _ => ind (s = 0)
noncomputable def zerosFlipped (C : LerProof.Circuit) : ℚ := C.expect fun s l => ind (s = 0 ∧ l ≠ 0)

section
variable (e : Experiment n) (f : Found) (C : LerProof.Circuit)
def KeptFact.Holds (V : Values) : KeptFact → Prop
  | flow => Fact.flow.Holds e f V
  | decided => ∀ l < 2 ^ f.asked.parts.length, f.asked.at l none = decide (l ≠ 0)
  | often s q => s.Holds (zeros C) (q.at V)
  | given s q => 0 < zeros C ∧ s.Holds (zerosFlipped C / zeros C : ℚ) (q.at V)
end

section
variable {e : Experiment n} {f : Found} {C : LerProof.Circuit} {V : Values} {few many low high : ℚ}
theorem H_flipped {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = []) (event : f.asked.event = .unequal 0) : KeptFact.decided.Holds e f C V := fun l hl => by
  rw [one] at hl
  simp only [Asked.at, event, one, Asked.Event.at, List.getElem?_cons_zero, Unequal.at, plain]
  rcases Nat.lt_succ_iff_lt_or_eq.1 hl with h | rfl
  · obtain rfl := Nat.lt_one_iff.1 h; decide
  · decide

private theorem within {s : Sign} {q x a b : ℝ} (h : s = .ge ∧ q ≤ a ∨ s = .le ∧ b ≤ q) (low : a ≤ x) (high : x ≤ b) : s.Holds x q := by
  rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans low
  · exact high.trans h
/-- **By the kernel**: the sum over all errors that flip no bit of `d` -/
theorem H_sum_often (rate : LerProof.Kept.Rate C few many low high) {s : Sign} {q : Rate} (le : s = .ge ∧ q.at V ≤ few ∨ s = .le ∧ many ≤ q.at V) :
    (KeptFact.often s q).Holds e f C V := within le (Rat.cast_le.2 rate.few) (Rat.cast_le.2 rate.many)
/-- **By the kernel**: those of them that flip the value of the event, divided by all of them -/
theorem H_sum_given (rate : LerProof.Kept.Rate C few many low high) (some : 0 < few) {s : Sign} {q : Rate} (le : s = .ge ∧ q.at V ≤ low ∨ s = .le ∧ high ≤ q.at V) :
    (KeptFact.given s q).Holds e f C V :=
  ⟨some.trans_le rate.few, within le (Rat.cast_le.2 (rate.given some).1) (Rat.cast_le.2 (rate.given some).2)⟩
end

/-- **Born's rule**: from the lines to the assertion about the final state, for an event without an answer -/
theorem Experiment.holds_shots (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (plain : ∀ u ∈ f.asked.parts, u.answer = [])
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t) (told : often ≠ [])
    (decided : ∀ V, e.InRange V → KeptFact.decided.Holds e f (asCircuit den f.asked.bits.length f.asked.parts.length W) V)
    (much : ∀ V, e.InRange V → ∀ b ∈ often, (KeptFact.often b.1 b.2).Holds e f (asCircuit den f.asked.bits.length f.asked.parts.length W) V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (KeptFact.given b.1 b.2).Holds e f (asCircuit den f.asked.bits.length f.asked.parts.length W) V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, T, is, -, -, prob⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  set C := asCircuit den f.asked.bits.length f.asked.parts.length W
  have zero := prob fun d _ => decide (d = 0)
  have two := prob fun d a => f.asked.at a none && decide (d = 0)
  rw [show f.asked.tells (fun d _ => decide (d = 0)) = fun r _ => f.asked.word r = 0 by funext r v; simp [Asked.tells],
    show (C.expect fun d a => if decide (d = 0) = true then 1 else 0) = zeros C from expect_congr fun s l _ => ite_ind decide_eq_true_iff] at zero
  rw [show f.asked.tells (fun d a => f.asked.at a none && decide (d = 0)) = fun r v => f.asked.holds (fun _ => none) r v ∧ f.asked.word r = 0 by
      funext r v; simp [Asked.tells, Asked.holds],
    show (C.expect fun d a => if (f.asked.at a none && decide (d = 0)) = true then 1 else 0) = zerosFlipped C from
      expect_congr fun s l hl => by
        rw [asCircuit_observables] at hl
        rw [decided V inside l hl]; exact ite_ind (by simp [and_comm])] at two
  refine ⟨start, is, ?_⟩
  dsimp only
  rw [kept]
  refine ⟨told, plain, fun b hb => zero.of_eq (much V inside b hb), fun b hb => ?_⟩
  obtain ⟨pos, h⟩ := ends V inside b hb
  exact Model.ends_if two zero (by exact_mod_cast pos) (by rw [← Rat.cast_div]; exact h)

/-- The same from the two rates of the table, for an event that is one comparison. -/
theorem Experiment.holds_kept (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {few many low high : ℚ} {t : ℝ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = []) (event : f.asked.event = .unequal 0)
    (rate : LerProof.Kept.Rate (asCircuit den f.asked.bits.length f.asked.parts.length W) few many low high) (some : 0 < few)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t) (told : often ≠ [])
    (much : ∀ V, e.InRange V → ∀ b ∈ often, b.1 = .ge ∧ b.2.at V ≤ few ∨ b.1 = .le ∧ many ≤ b.2.at V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds :=
  e.holds_shots f kept same known shared fits (fun v hv => by rw [one] at hv; obtain rfl := List.mem_singleton.1 hv; exact plain) h0 h1 unit value told
    (fun _ _ => H_flipped one plain event) (fun V inside b hb => H_sum_often rate (much V inside b hb)) (fun V inside b hb => H_sum_given rate some (ends V inside b hb)) right

/-! ## The text of the lines -/

/-- A comparison without an answer, with what the errors change: `Z̄(q) ≠ 1` is `Z̄(q) = (−1)^L(T)`. -/
def Experiment.flipped (e : Experiment n) : String :=
  let ports := e.after ++ [{ name := "L(T)", bits := [.sum 1] }]
  let flip := Bit.is (.all e.after.length)
  match e.event with
  | .same A B | .differ A B =>
    let B : Term := match B with
      | .one => .sign flip
      | .neg .one => .neg (.sign flip)
      | B => .mul B (.sign flip)
    s!"{(A.text ports).text} = {(B.text ports).text}"
  | .equal a b | .unequal a b => ((Bit.eq a (.xor b flip)).text ports).text
  | _ => "?"
def KeptFact.text (e : Experiment n) : KeptFact → String
  | flow => Fact.flowText e [e.flipped]
  | decided => "∀ T: E ⇔ L(T) = 1"
  | often s q => s!"ℙ[ ∂T = 0 ] {Fact.sign s} {q.short}"
  | given s q => s!"ℙ[ L(T) = 1 | ∂T = 0 ] {Fact.sign s} {q.short}"
/-- The lines above the derivation: what `E`, `T`, `∂T` and `L(T)` are. -/
def Experiment.keptText (e : Experiment n) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}", "T ≔ the errors that happen", s!"∂T ≔ the bits of {e.gets} that T flips"] ++ e.event.rows e.after (e.event.count = 1) 0

end LogicalQ
