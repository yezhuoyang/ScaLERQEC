import LogicalQ.StepsKept
import LogicalQ.KeptShots
/-!
# How often a shot is kept

An assertion with `whose := .kept often` and no other ends says only how likely it is that all bits `d` are 0: `{ a ≤ ℙ[ d = 0 ] ≤ b }`.  Its meaning is `Experiment.Holds` as before.
Here are its text, its lines and the theorem.  The event is not used, and so the text does not have one.
-/
namespace LogicalQ
open Noise
variable {n : ℕ}

/-- **The assertion that people read**, if it is only about the share of the shots that are kept -/
def Experiment.shareText (e : Experiment n) : List String := match e.whose, e.ends with
  | .kept often, [] => e.text.take 3 ++ ["{ " ++ Experiment.endsOf s!"ℙ[ {e.gets} = 0 ]" often ++ " }"] ++ e.programs.dropLast ++ ["no decoder"]
  | _, _ => ["?"]
/-- The lines of the derivation -/
def KeptFact.shareText (e : Experiment n) : KeptFact → String
  | flow => Fact.flowText e []
  | often s q => s!"ℙ[ ∂T = 0 ] {Fact.sign s} {q.short}"
  | _ => "?"
def Experiment.shareAbout (e : Experiment n) : List String := ["T ≔ the errors that happen", s!"∂T ≔ the bits of {e.gets} that T flips"]

/-- **By the kernel**: how likely it is that the errors flip no bit of `d`, from both ends of it -/
theorem H_sum_zeros {e : Experiment n} {f : Found} {C : LerProof.Circuit} {V : Values} {few many : ℚ} (low : few ≤ zeros C) (high : zeros C ≤ many) {s : Sign} {q : Rate}
    (le : s = .ge ∧ q.at V ≤ few ∨ s = .le ∧ many ≤ q.at V) : (KeptFact.often s q).Holds e f C V := by
  show s.Holds ((zeros C : ℚ) : ℝ) (q.at V)
  rcases le with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans (Rat.cast_le.2 low)
  · exact (Rat.cast_le.2 high).trans h

/-- **Born's rule**, for the share of the shots that are kept -/
theorem Experiment.holds_share (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (only : e.ends = []) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = []) (event : f.asked.event = .unequal 0)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t) (told : often ≠ [])
    (much : ∀ V, e.InRange V → ∀ b ∈ often, (KeptFact.often b.1 b.2).Holds e f (asCircuit den f.asked.bits.length f.asked.parts.length W) V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds :=
  e.holds_shots f kept same known shared fits (fun v hv => by rw [one] at hv; obtain rfl := List.mem_singleton.1 hv; exact plain) h0 h1 unit value told
    (fun _ _ => H_flipped one plain event) much (fun _ _ b hb => by rw [only] at hb; cases hb) right

/-! ## The smallest example -/
namespace KeptShare
/-- Three qubits, both checks, each qubit flipped with probability 1/10: `(9/10)³ + (1/10)³ = 0.73` -/
def assertion : Experiment 3 := { KeptShots.assertion with name := "KeptShare", ends := [] }
#guard assertion.shareText = [
  "theorem KeptShare (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.73 ≤ ℙ[ d = 0 ] ≤ 0.7301 }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder"]
#guard KeptShots.assertion.shareText = ["?"]
#guard assertion.shareAbout = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips"]
def fact1 : KeptFact := .flow
def fact2 : KeptFact := .often .ge (.num 73 2)
def fact3 : KeptFact := .often .le (.num 7301 4)
#guard [fact1, fact2, fact3].map (·.shareText assertion) = [
  "{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) with errors T { d = ∂T }",
  "ℙ[ ∂T = 0 ] ≥ 0.73",
  "ℙ[ ∂T = 0 ] ≤ 0.7301"]
theorem line2 (V : Values) : fact2.Holds assertion KeptShots.found KeptShots.circuit V := H_sum_often KeptShots.rate (.inl ⟨rfl, by norm_num [Rate.at]⟩)
theorem line3 (V : Values) : fact3.Holds assertion KeptShots.found KeptShots.circuit V := H_sum_often KeptShots.rate (.inr ⟨rfl, by norm_num [Rate.at]⟩)
theorem holds : assertion.Holds :=
  assertion.holds_share KeptShots.found (names := [("p", 1, 1, 1)]) (L := 1) (m := 1) (α := 1) (β := 10) (W := KeptShots.shares) (den := 10) (t := 1 / 10) rfl rfl
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (Model.fitsAll_right (by decide +kernel)) rfl rfl rfl (by norm_num) (by norm_num) (by norm_num)
    (fun V h => by simpa [Terms.Right, assertion, KeptShots.assertion, KeptShots.asks] using KeptShots.value h) (by simp)
    (fun V _ => List.forall_mem_cons.2 ⟨line2 V, List.forall_mem_cons.2 ⟨line3 V, List.forall_mem_nil _⟩⟩)
end KeptShare
end LogicalQ
