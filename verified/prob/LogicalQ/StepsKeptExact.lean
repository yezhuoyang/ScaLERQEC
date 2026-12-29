import LogicalQ.Characters
import LogicalQ.StepsKept
/-!
# The shots that are kept, exactly and for every p

`StepsKept.lean` has both ends for one value of `p`.  If the errors have one rate, both probabilities are polynomials with few terms (`Characters.lean`), and so the rate of the
kept shots is a quotient of two polynomials, for every `p` of the range:

    ℙ[ ∂T = 0 ] = a        ℙ[ ∂T = 0 ∧ L(T) = 0 ] = b        0 < a
    ──────────────────────────────────────
    ℙ[ d = 0 ] = a        ℙ[ L ≠ 0 | d = 0 ] = 1 − b/a

| rule | says |
|---|---|
| H-flow | the errors flip these bits and these values |
| H-weaken | the event is a statement about the errors |
| H-sum | how likely it is that the errors flip nothing, as a sum over all products of the bits |
| H-minus | what is left of the kept shots |
-/
namespace LogicalQ
open Noise Noise.Characters
variable {n : ℕ}

/-- What a line of the derivation says. -/
inductive CleanFact
  /-- With the errors `T`, the bits are `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ T: E ⇔ L(T) ≠ 0` -/
  | decided
  /-- `(m, k)`: of all XORs of bits of `∂T`, or of `∂T` and `L(T)` if `all`, `m` are flipped by the errors of `k` places, by `few` errors of each of them. -/
  | words (all : Bool) (few : ℕ) (groups : List (ℕ × ℕ))
  /-- `ℙ[ ∂T = 0 ] = q`, and with `all` `ℙ[ ∂T = 0 ∧ L(T) = 0 ] = q` -/
  | none (all : Bool) (q : Rate)
  /-- `ℙ[ L(T) ≠ 0 | ∂T = 0 ] = q` -/
  | given (q : Rate)

namespace Found
variable (f : Found)
/-- All bits of `∂T`, or of `∂T` and `L(T)`. -/
def outputs (all : Bool) : ℕ := if all then f.bits + f.asked.parts.length else f.bits
/-- `ℙ[ ∂T = 0 ]`, or `ℙ[ ∂T = 0 ∧ L(T) = 0 ]` -/
noncomputable def silent (V : Values) (all : Bool) : ℝ := ℙ (f.sources V) fun T => T.syndrome f.bits = 0 ∧ (all = true → T.logical f.bits = 0)
/-- `ℙ[ ∂T = 0 ∧ L(T) ≠ 0 ]` -/
noncomputable def unseen (V : Values) : ℝ := ℙ (f.sources V) fun T => T.syndrome f.bits = 0 ∧ T.logical f.bits ≠ 0
end Found

section
variable (e : Experiment n) (f : Found)
def CleanFact.Holds (V : Values) : CleanFact → Prop
  | flow => Fact.flow.Holds e f V
  | decided => ∀ l < 2 ^ f.asked.parts.length, f.asked.at l Option.none = decide (l ≠ 0)
  | words all few groups => tallied (f.outputs all) few f.places groups = true ∧ f.shares = []
  | none all q => f.silent V all = q.at V
  | given q => 0 < f.silent V false ∧ f.unseen V / f.silent V false = q.at V
end

section
variable {e : Experiment n} {f : Found} {V : Values}

/-- **H-weaken**: the event is a statement about the errors.  The kernel looks at each value of `L(T)`. -/
theorem H_values (h : (∀ l < 2 ^ f.asked.parts.length, f.asked.at l Option.none = decide (l ≠ 0))) : CleanFact.decided.Holds e f V := h

private theorem both_zero {D K v : ℕ} : v % 2 ^ D = 0 ∧ v / 2 ^ D % 2 ^ K = 0 ↔ v % 2 ^ (D + K) = 0 := by
  rw [pow_add, Nat.mod_mul]
  have := Nat.two_pow_pos D
  constructor
  · rintro ⟨a, b⟩; rw [a, b]; simp
  · intro h
    have a : v % 2 ^ D = 0 := by omega
    rw [a, zero_add] at h
    exact ⟨a, (Nat.mul_eq_zero.1 h).resolve_left this.ne'⟩

theorem Found.words_iff {all : Bool} {few : ℕ} {groups : List (ℕ × ℕ)} (h : (CleanFact.words all few groups).Holds e f V) (size : ∀ l ∈ f.places, l.length = f.errors)
    (low : ∀ l ∈ f.places, ∀ v ∈ l, v < 2 ^ (f.bits + f.asked.parts.length)) :
    f.silent V all = (groups.map fun g => (g.1 : ℝ) * (1 - 2 * (few * (V.number f.parameter / f.parts))) ^ g.2).sum / 2 ^ f.outputs all := by
  rw [Found.silent, f.sources_plain h.2, ← prob_tallied h.1]
  refine prob_congr fun T hT => ?_
  have small : T.flips < 2 ^ (f.bits + f.asked.parts.length) := everyCase_lt low _ (hT.case size)
  cases all with
  | false => simp [Happened.syndrome, Found.outputs]
  | true =>
    have : T.flips / 2 ^ f.bits < 2 ^ f.asked.parts.length := Nat.div_lt_of_lt_mul (by rwa [← pow_add])
    show (T.flips % 2 ^ f.bits = 0 ∧ (true = true → T.flips / 2 ^ f.bits = 0)) ↔ T.flips % 2 ^ (f.bits + f.asked.parts.length) = 0
    rw [← both_zero, Nat.mod_eq_of_lt this]; simp

/-- **By the kernel**: which XORs of bits the errors flip -/
theorem H_words {all : Bool} {few : ℕ} {groups : List (ℕ × ℕ)} (h : tallied (f.outputs all) few f.places groups = true) (one : f.shares = [] := by rfl) :
    (CleanFact.words all few groups).Holds e f V := ⟨h, one⟩

/-- **H-sum**: how likely it is that the errors flip nothing -/
theorem H_sum_words {all : Bool} {few : ℕ} {groups : List (ℕ × ℕ)} {q : Rate} (h : (CleanFact.words all few groups).Holds e f V)
    (low : (f.places.all fun l => Nat.beq l.length f.errors && l.all fun v => Nat.blt v (2 ^ (f.bits + f.asked.parts.length))) = true)
    (value : (groups.map fun g => (g.1 : ℝ) * (1 - 2 * (few * (V.number f.parameter / f.parts))) ^ g.2).sum / 2 ^ f.outputs all = q.at V) : (CleanFact.none all q).Holds e f V := by
  simp only [List.all_eq_true, Bool.and_eq_true, Nat.blt_eq] at low
  exact (Found.words_iff h (fun l hl => Nat.eq_of_beq_eq_true (low l hl).1) fun l hl => (low l hl).2).trans value

/-- **H-minus**: of the kept shots, those with `L(T) = 0` are taken away -/
theorem H_minus_kept {a b q : Rate} (often : (CleanFact.none false a).Holds e f V) (both : (CleanFact.none true b).Holds e f V) (pos : 0 < a.at V) (value : 1 - b.at V / a.at V = q.at V) :
    (CleanFact.given q).Holds e f V := by
  have often : f.silent V false = a.at V := often
  have both : f.silent V true = b.at V := both
  refine ⟨often ▸ pos, ?_⟩
  have split := prob_split (W := f.sources V) (fun T => T.syndrome f.bits = 0) fun T => T.logical f.bits = 0
  have first : f.silent V false = ℙ (f.sources V) fun T => T.syndrome f.bits = 0 := prob_congr fun T _ => by simp
  have second : f.silent V true = ℙ (f.sources V) fun T => T.syndrome f.bits = 0 ∧ T.logical f.bits = 0 := prob_congr fun T _ => by simp
  have third : f.unseen V = a.at V - b.at V := by
    show ℙ (f.sources V) (fun T => T.syndrome f.bits = 0 ∧ ¬ T.logical f.bits = 0) = _
    rw [← often, ← both, first, second]; linarith
  rw [often, third, sub_div, div_self pos.ne', value]
end

/-! ## By Born's rule -/

/-- **An event about the bits and the operators** is as likely as the errors that flip them so. -/
theorem Found.tells {e : Experiment n} {f : Found} {T : List Fault} {start : Start} {V : Values} (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (table : f.asked.table (n + e.apart.length) start f.given (unroll e.circuit) f.operators = some T)
    (quiet : ∀ c, steps f.given (clean (unroll e.circuit)) = some c → f.asked.settled start c f.operators = true) (placed : f.placed T = true) (one : f.shares = [])
    (fits_V : e.data.Fits V) (named : (e.noise.values V).number f.parameter = V.number f.parameter) (h0 : 0 ≤ V.number f.parameter) (h1 : V.number f.parameter ≤ f.most.1 / f.most.2)
    (φ : ℕ → ℕ → Bool) : e.noise.Ends e.resting (n + e.apart.length) start f.given (unroll e.circuit) V f.operators (f.asked.tells φ) .eq
      (ℙ (f.sources V) fun S => φ (S.syndrome f.bits) (S.logical f.bits) = true) := by
  classical
  unfold Found.placed at placed
  rw [one] at placed
  simp only [placesOf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at placed
  obtain ⟨⟨⟨i3, hL, hβ, i4⟩, i5⟩, i6⟩ := placed
  have right : Terms.Right [(f.parameter, 1, 1, 1)] (e.noise.values V) (V.number f.parameter) := by simp [Terms.Right, named]
  obtain ⟨fine, rows⟩ := weights_right right hL hβ i4 h0 h1 i5
  have size : ∀ l ∈ f.places, l.length = f.errors := fun l hl => (i6 l hl).1
  refine Model.ends_told fits table (fun c hc => Asked.quiet (quiet c hc) _) i3 φ fits_V fine ?_
  have value : ℙ (f.sources V) (fun S => φ (S.syndrome f.bits) (S.logical f.bits) = true) =
      ((everyCase f.places).map fun c => chance (V.number f.parameter / f.parts) (1 - f.errors * (V.number f.parameter / f.parts)) f.places.length c.1 *
        if f.asked.reads φ c.2 then 1 else 0).sum := by
    rw [f.sources_plain one]
    refine (prob_same size fun c => f.asked.reads φ c.2 = true).trans (congrArg List.sum (List.map_congr_left fun c _ => ?_))
    split_ifs <;> simp
  rw [value, rows, List.map_map, ← sum_event _ _ (fun l hl v hv => (i6 l hl).2 v hv) (f.asked.reads φ)]
  refine Finset.sum_congr rfl fun v _ => ?_
  congr 2
  simp [Function.comp_def]

/-- **Born's rule**: from the lines to the assertion about the final state, exactly and for every value of the parameter in the range -/
theorem Experiment.holds_exactly (e : Experiment n) (f : Found) {often rate : Rate} (kept : e.whose = .kept [(.eq, often)]) (ends : e.ends = [(.eq, rate)])
    (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (one : f.shares = []) (plain : ∀ u ∈ f.asked.parts, u.answer = [])
    (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (decided : ∀ V, e.InRange V → CleanFact.decided.Holds e f V) (much : ∀ V, e.InRange V → (CleanFact.none false often).Holds e f V)
    (given : ∀ V, e.InRange V → (CleanFact.given rate).Holds e f V) (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  classical
  have all := checked
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at all
  refine ⟨right, f.given, f.asked, f.operators, all.1.1, all.1.2, fun V fits_V inside x hx => ?_⟩
  have h := all.2 x (Found.mem_vectors hx)
  split at h
  · rename_i start c h1 h2
    simp only [Bool.and_eq_true] at h
    obtain ⟨h3, h4⟩ := h
    split at h4
    · rename_i T h5
      refine ⟨start, h1, ?_⟩
      have low : ∀ l ∈ f.places, l.length = f.errors ∧ ∀ v ∈ l, v < 2 ^ (f.bits + f.asked.parts.length) := by
        have h4 := h4
        unfold Found.placed at h4
        rw [one] at h4
        simp only [placesOf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h4
        exact fun l hl => h4.2 l hl
      obtain ⟨h0, h6⟩ := range V inside
      have prob := Found.tells fits h5 (fun c' hc => by rw [h2] at hc; exact Option.some.inj hc ▸ h3) h4 one fits_V (named V) h0 h6
      have zero := prob fun d _ => decide (d = 0)
      have two := prob fun d a => f.asked.at (a % 2 ^ f.asked.parts.length) none && decide (d = 0)
      have size (r : ℕ → Bool) (v : List Bool) : f.asked.values r v < 2 ^ f.asked.parts.length := Nat.ofBits_lt_two_pow _
      rw [show f.asked.tells (fun d _ => decide (d = 0)) = fun r _ => f.asked.word r = 0 by funext r v; simp [Asked.tells],
        show ℙ (f.sources V) (fun S => decide (S.syndrome f.bits = 0) = true) = f.silent V false from prob_congr fun S _ => by simp,
        show f.silent V false = often.at V from much V inside] at zero
      obtain ⟨pos, quotient⟩ := given V inside
      rw [show f.asked.tells (fun d a => f.asked.at (a % 2 ^ f.asked.parts.length) none && decide (d = 0)) =
          fun r v => f.asked.holds (fun _ => none) r v ∧ f.asked.word r = 0 by
          funext r v; simp [Asked.tells, Asked.holds, Nat.mod_eq_of_lt (size r v)],
        show ℙ (f.sources V) (fun S => (f.asked.at (S.logical f.bits % 2 ^ f.asked.parts.length) none && decide (S.syndrome f.bits = 0)) = true) = f.unseen V from
          prob_congr fun S hS => by
            rw [decided V inside _ (Nat.mod_lt _ (Nat.two_pow_pos _))]
            have few : S.logical f.bits < 2 ^ f.asked.parts.length := by
              rw [f.sources_plain one] at hS
              exact Nat.div_lt_of_lt_mul (by rw [← pow_add]; exact everyCase_lt (fun l hl => (low l hl).2) _ (hS.case fun l hl => (low l hl).1))
            rw [Nat.mod_eq_of_lt few]; simp [and_comm]] at two
      dsimp only
      rw [kept]
      refine ⟨by simp, plain, fun b hb => ?_, fun b hb => ?_⟩
      · obtain rfl := List.mem_singleton.1 hb; exact zero
      · rw [ends] at hb
        obtain rfl := List.mem_singleton.1 hb
        rw [show f.silent V false = often.at V from much V inside] at pos quotient
        exact Model.ends_if two zero pos quotient
    · simp at h4
  · simp at h

/-! ## The text of the lines -/

/-- What the errors change: `Z̄(q) ≠ 1` is `Z̄(q) = (−1)^L(T)`, and with ∃ this is so for each number. -/
def Experiment.changed (e : Experiment n) : String :=
  match e.event with
  | .any i a more φ =>
    let one (k : ℕ) : String :=
      match φ k with
      | .differ A .one => s!"{(A.text e.after).text} = (−1)^L(T)[{k}]"
      | _ => "?"
    s!"∀ {Event.over i a more}, {Event.ranged e.after i a more one}"
  | _ => e.flipped
/-- `m = 0 for 1 χ, m = 8 for 15 χ` -/
def CleanFact.count (groups : List (ℕ × ℕ)) : String := ", ".intercalate (groups.map fun g => s!"m = {g.2} for {g.1} χ")
def CleanFact.text (e : Experiment n) (f : Found) : CleanFact → String
  | flow => Fact.flowText e [e.changed]
  | decided => if f.asked.parts.length = 1 then "∀ T: E ⇔ L(T) = 1" else "∀ T: E ⇔ L(T) ≠ 0"
  | words all few groups => s!"∀ χ ∈ 𝔹{raised (f.outputs all)}: {if few = 1 then "" else s!"{few} errors at each of "}m places flip χ·{if all then "(∂T, L(T))" else "∂T"}, with {count groups}"
  | none false q => s!"ℙ[ ∂T = 0 ] = {q.short}"
  | none true q => s!"ℙ[ ∂T = 0 ∧ L(T) = 0 ] = {q.short}"
  | given q => s!"ℙ[ L(T) {if f.asked.parts.length = 1 then "= 1" else "≠ 0"} | ∂T = 0 ] = {q.short}"
/-- The lines above the derivation -/
def Experiment.exactText (e : Experiment n) (f : Found) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}", s!"T ≔ the errors that happen, {e.happening f}", s!"∂T ≔ the bits of {e.gets} that T flips"] ++
    e.event.rows e.after (e.event.count = 1) 0 ++ ["χ·v ≔ the XOR of the bits of v where χ is 1"]

end LogicalQ
