import LogicalQ.StepsFast
import LogicalQ.StepsGiven
/-!
# X, Y and Z, seen in one basis

A qubit has X, Y or Z with probability `p/3` each.  The checks and the logical operators of one basis see the same after X and Y, and nothing after Z.  So for them each qubit has one error, with probability
`u = 2·p/3`, and all rules for places with one error each are rules for this noise: the lines of a derivation are about `found.flips "u"`, and the last one is about the noise of the assertion.

| rule | says |
|---|---|
| H-noise | outcomes of one place with the same effect are one error.  So each place has one error, independent, with probability `u = k·p/parts` |
| Born's rule | so what is known of `ℙ[E]` for `u` is known for `p` |
-/
namespace LogicalQ
open Noise
variable {n : ℕ}

/-- **The same places, where each error has the probability `u`** -/
def Found.flips (f : Found) (u : String) : Found := { f with shares := [], parts := 1, parameter := u }
/-- `u = k·p/parts`, and everything else as before -/
noncomputable def Found.seen (f : Found) (u : String) (k : ℕ) (V : Values) : Values := V.let_ u (k * (V.number f.parameter / f.parts))

variable {e : Experiment n} {f : Found} {u : String} {k : ℕ} {V : Values}

theorem Found.seen_rate : (f.flips u).rate (f.seen u k V) = k * (V.number f.parameter / f.parts) := by
  show (if u = u then _ else _) / ((1 : ℕ) : ℝ) = _
  rw [if_pos rfl, Nat.cast_one, div_one]

/-- What `u` is. -/
theorem Found.seen_here : (f.seen u k V).number u = k * (V.number f.parameter / f.parts) := if_pos rfl

/-- All errors have `k` shares of `p/parts`. -/
def Found.even (f : Found) (k : ℕ) : Bool := !f.shares.isEmpty && decide (f.shares = List.replicate f.places.length k)

/-- **H-noise**: the errors have the same law. -/
theorem Found.flips_sources (h : f.even k = true) : (f.flips u).sources (f.seen u k V) = f.sources V := by
  simp only [Found.even, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff] at h
  obtain ⟨some, h⟩ := h
  rw [Found.sources_shared some, Found.sources_plain (f := f.flips u) rfl]
  show Noise.same ((f.flips u).rate (f.seen u k V)) f.places = _
  rw [Found.seen_rate, h, Noise.same, Noise.shared]
  generalize f.places = l
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.length_cons, List.replicate_succ, List.zipWith_cons_cons, List.map_cons, ih]

/-- **What the line H-noise says**: outcomes of a place with the same effect are one error, so the flipped bits have the law of the errors with their shares; and this is the law of errors that
happen with probability `u` each. -/
def Found.One (f : Found) (e : Experiment n) (u : String) (k : ℕ) (V : Values) : Prop :=
  (∀ s T, e.start [] = some s → f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators = some T → ∀ event : ℕ → Bool,
      ℙ (f.sources V) (fun S => event S.flips = true) =
        ∑ v ∈ Finset.range (2 ^ (f.asked.bits.length + f.asked.parts.length)), if event v then weight (T.map (Fault.row (e.noise.values V))) v else 0) ∧
  (f.flips u).sources (f.seen u k V) = f.sources V

/-- **H-noise** -/
theorem H_noise (h : f.checked e = true) (even : f.even k = true) (named : (e.noise.values V).number f.parameter = V.number f.parameter)
    (h0 : 0 ≤ V.number f.parameter) (h1 : V.number f.parameter ≤ f.most.1 / f.most.2) : f.One e u k V := by
  refine ⟨fun s T hs hT event => ?_, Found.flips_sources even⟩
  have own : f.shares ≠ [] := by
    simp only [Found.even, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at even
    exact even.1
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true] at h
  have h := h.2 _ (Found.mem_vectors (List.length_replicate (n := e.bits.length) (a := false)))
  rw [e.start_zeros, hs] at h
  split at h
  · rename_i start c e1 e2
    cases e1
    simp only [hT, Bool.and_eq_true] at h
    have placed := h.2
    unfold Found.placed at placed
    split at placed
    · contradiction
    · rw [Found.sources_shared own]
      exact prob_sharedOf placed (by simp [Terms.Right, named]) h0 h1 event
  · cases h

/-- **From a line about `u` to the assertion**: `ℙ[E] ≤ q(u)`, so `ℙ[E] ≤ r(p)`, if `q(k·p/parts) = r(p)` -/
theorem Found.One.last {q r : Rate} {s : Sign} {every : Bool} (one : f.One e u k V) (line : (Fact.bound every s q).Holds e (f.flips u) (f.seen u k V))
    (value : q.at (f.seen u k V) = r.at V) : (Fact.bound every s r).Holds e f V := by
  cases every with
  | false =>
    have line : Derives ((f.flips u).sources (f.seen u k V)) f.bits e.decoder.promising () f.asked.run s (q.at (f.seen u k V)) := line
    rw [one.2, value] at line
    exact line
  | true =>
    intro X C words
    have line : Derives ((f.flips u).sources (f.seen u k V)) f.bits C words f.asked.run s (q.at (f.seen u k V)) := line C words
    rw [one.2, value] at line
    exact line

/-- What the program does is not a question of probabilities. -/
theorem H_flow_flips (h : f.checked e = true) : Fact.flow.Holds e (f.flips u) V := H_flow (e := e) (f := f) (V := V) h

/-! ## The text of the lines -/

def Found.oneText (e : Experiment n) (f : Found) : String := (e.effects f).getD "?"
/-- What stands above the lines: `T` with the errors of the noise and their shares, then what `u` is, and then the rest of what the lines about `u` use. -/
def Found.aboutOne (e : Experiment n) (f : Found) (u : String) (k : ℕ) (rest : List String) : List String :=
  f.text e ++ s!"{u} ≔ {(f.part k).text}" :: rest.drop ((f.flips u).text e).length
end LogicalQ
