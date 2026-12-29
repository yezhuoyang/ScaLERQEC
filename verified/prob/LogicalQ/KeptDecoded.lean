import LogicalQ.KeptShots
import LogicalQ.StepsKeptNear
/-!
# The smallest example of `ℙ[ L ≠ c | d[0] = 0 ]`

Three qubits, two checks, and each qubit is flipped with the probability 1/10, as in `KeptShots`.  Now only the shots with `d[0] = 0` count, and a decoder gets `d`.  By hand: `d[0] = 0`
if the first two qubits are both flipped or both not, and then the answer is only right if they are not, since one flipped qubit is likelier than two:

    ℙ[ d[0] = 0 ] = (9/10)² + (1/10)² = 82/100        ℙ[ Z̄(q) ≠ (−1)^c | d[0] = 0 ] = (1/10)² / (82/100) = 1/82
-/
set_option linter.dupNamespace false
namespace LogicalQ.KeptDecoded
open Noise KeptShots DecoderProof.IR

/-- **The decoder**, a program of the language DecoderIR: `c` is 1 if a bit of `d` is 1.  The word with `d` stands behind the three words that every program has. -/
def fired : Tabled := ⟨.ite (.at (.num 3)) (.set 15 (.num 1)) (.set 15 (.num 0)), 3, 0, 2, [0, 0, 4], 2⟩
/-- `{ s = d } Fired { c = 1 if s ≠ 0, otherwise c = 0 }` -/
theorem fired_right {s : ℕ} (hs : s < 4) : fired.decoder s = some (if s = 0 then 0 else 1) := by
  have small : s % size = s := Nat.mod_eq_of_lt (hs.trans (by decide))
  by_cases zero : s = 0 <;>
    simp [fired, Tabled.decoder, Tabled.whole, Tabled.image, Tabled.split, Stmt.answer, Stmt.sandbox, Stmt.safe, inside, Exp.reads, run, begin, two, write, Exp.ok, Exp.val, Exp.low, Op.eval, small, zero,
      List.range, List.range.loop]

/-- Each qubit is an edge: what it flips of `d`, and that it flips `Z̄(q)`. -/
def graph : DecoderProof.Graph := [⟨1, [0], [0]⟩, ⟨1, [0, 1], [0]⟩, ⟨1, [1], [0]⟩]
def weighs : Weighs := ⟨graph, [[1], [2], [4]], .near (.div (.num 1 0) (.num 100 0))⟩

def asks (first : ℕ) : Experiment 3 where
  name := "KeptDecoded"
  numbers := ["p"]
  range := [[.div (.num 1 0) (.num 10 0), .name "p", .div (.num 1 0) (.num 10 0)]]
  input := [.is (.zbar none 0) .one]
  event := .differ (.zbar none 0) (.sign (.is (.all 2)))
  ends := [(.ge, .num 1219 5), (.le, .num 122 4)]
  runs := [{ calls := [{ returns := [⟨"q", none⟩, ⟨"d", none⟩], calls := "Wait", takes := ["q"], program := wait }] }]
  noise := SameNoise.flip false
  resting := [0, 1, 2]
  circuit := [⟨1, SameNoise.noisy [0, 1, 2]⟩]
  decoded := "Fired"
  decoder := fired
  whose := .keptSets weighs first [(.ge, .num 8199 4), (.le, .num 8201 4)]
  reads := 1
  answer := ("c", 1)
def assertion : Experiment 3 := asks 1

#guard assertion.text = [
  "theorem KeptDecoded (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.8199 ≤ ℙ[ d[0] = 0 ] ≤ 0.8201,",
  "  0.01219 ≤ ℙ[ Z̄(q) ≠ (−1)^c | d[0] = 0 ] ≤ 0.0122 }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "c ← D(d), for Fired and every other decoder D with",
  "  c = L(C) if d[0] = 0, where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges",
  "  an edge with the probability P under Flip(p) weighs ln((1 − P)/P)",
  "only the shots with d[0] = 0 count"]
#guard (asks 2).asks = "ℙ[ Z̄(q) ≠ (−1)^c | d[0..1] = 0 ]"

def found : Found where
  given := SameNoise.given
  asked := { bits := [[3], [4]], parts := [⟨[0], [], [0]⟩], event := .unequal 0 }
  operators := [[⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩]]
  places := []
  errors := 1
  parts := 1
  parameter := "p"
  most := (1, 10)
  graph := graph
def names : Terms := [("p", 1, 1, 1)]
/-- 2^20·ln((1 − P)/P) for each edge, rounded -/
def fine : List ℕ := [2303957, 2303957, 2303957]
/-- What the kernel has to know about the edges and the errors. -/
def S : Priced := { weighs := weighs, δ := .div (.num 1 0) (.num 100 0), names := names, L := 1, m := 1, α := 1, β := 10, den := 10, shares := shares }

theorem value {V : Values} (h : assertion.InRange V) : V.number "p" = 1 / 10 := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => le_antisymm b a
theorem lightest : assertion.Lightest graph 2 := fun s hs => by
  -- one qubit that flips what stands in `d`, and none if nothing does
  refine ⟨fun i => decide (s = 1 ∧ i = 0 ∨ s = 3 ∧ i = 1 ∨ s = 2 ∧ i = 2), ⟨?_, fun y hy => ?_⟩, (fired_right hs).trans ?_⟩
  · interval_cases s <;> decide
  · revert hy
    have bits : DecoderProof.flips [0] = 1 ∧ DecoderProof.flips [0, 1] = 3 ∧ DecoderProof.flips [1] = 2 := by decide
    interval_cases s <;> rcases a : y 0 with _ | _ <;> rcases b : y 1 with _ | _ <;> rcases c : y 2 with _ | _ <;>
      simp [graph, DecoderProof.Graph.syndrome, DecoderProof.Graph.weight, DecoderProof.Edge.dets, bits, a, b, c]
  · interval_cases s <;> decide
theorem proper : (S.circuit found).Proper := LerProof.Circuit.proper_of_all (by decide +kernel)
theorem sum : LerProof.Syndromes.Kept (S.circuit found) 1 (refined graph fine) 10488 (8199999 / 10000000) (8200001 / 10000000) (99999 / 10000000) (100001 / 10000000) :=
  LerProof.Syndromes.kept_sound (L := ⟨3, 108, 57, 49, 1, 562949953421312⟩) (hints := []) (sel := [1, 0]) (r := 1) proper rfl (by decide +kernel)
theorem close : ∀ s x, graph.Best s x 0 → (refined graph fine).Best s x 0 := LerProof.Syndromes.near_of (w := 43) (sel := [0, 1]) (M := 2303957) (by decide +kernel)
theorem heavy : ∀ a ∈ fine, 10488 < a := by decide
theorem whole {V : Values} (h : assertion.InRange V) : S.Rounded assertion found V (2 ^ 20) fine (1 / 10) where
  fitted := ⟨[[(1, 1)], [(2, 1)], [(4, 1)]], by decide +kernel, by decide +kernel⟩
  length := rfl
  pos := by norm_num
  dets := by decide +kernel
  value := by simpa [S, names, Terms.Right] using value h
  low := by norm_num
  high := by norm_num [S]
  unit := by norm_num [S]

/-! ## The derivation -/

def fact1 : KeptNearFact := .near .flow
def fact2 : KeptNearFact := .takes
def fact3 : KeptNearFact := .near .own
def fact4 : KeptNearFact := .often .ge (.num 8199 4)
def fact5 : KeptNearFact := .often .le (.num 8201 4)
def fact6 : KeptNearFact := .every (.num 1219 5)
def fact7 : KeptNearFact := .some (.num 122 4)
def fact8 : KeptNearFact := .bound .ge (.num 1219 5)
def fact9 : KeptNearFact := .bound .le (.num 122 4)
#guard S.text assertion = [
  "E ≔ Z̄(q) ≠ (−1)^c",
  "T ≔ the errors that happen",
  "∂T ≔ the bits of d that T flips",
  "L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0",
  "C ≔ a set of edges; ∂C and L(C) are what its edges flip together",
  "near(s) ≔ the sets C with ∂C = s that are at most 1/100 heavier than any other such set"]
#guard [fact1, fact2, fact3, fact4, fact5, fact6, fact7, fact8, fact9].map (·.text assertion found 1) = [
  "{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) with errors T { d = ∂T, Z̄(q) = (−1)^L(T) }",
  "∀ s with s[0] = 0: { s = d } D { c = L(C) for a C ∈ near(s) }",
  "∀ s: { s = d } Fired { c = L(C) for a C ∈ near(s) }",
  "ℙ[ ∂T[0] = 0 ] ≥ 0.8199",
  "ℙ[ ∂T[0] = 0 ] ≤ 0.8201",
  "ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) | ∂T[0] = 0 ] ≥ 0.01219",
  "ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) | ∂T[0] = 0 ] ≤ 0.0122",
  "ℙ[ E | ∂T[0] = 0 ] ≥ 0.01219",
  "ℙ[ E | ∂T[0] = 0 ] ≤ 0.0122"]

theorem line1 (V : Values) : fact1.Holds assertion found S 1 V :=
  H_flow_known (V := V) (names := names) (L := 1) (m := 1) (α := 1) (β := 10) (W := shares) (by decide +kernel) (by decide +kernel)

theorem line2 (V : Values) : fact2.Holds assertion found S 1 V :=
  H_kept_class (first := 1) (often := [(.ge, .num 8199 4), (.le, .num 8201 4)]) rfl rfl

theorem line3 (V : Values) (h : assertion.InRange V) : fact3.Holds assertion found S 1 V :=
  H_decoder_near lightest rfl close (whole h) (fun a h => lt_trans (by norm_num) (heavy a h)) (by norm_num [S, Rate.at, found])

theorem line4 (V : Values) : fact4.Holds assertion found S 1 V :=
  H_kept_often sum (.inl ⟨rfl, by norm_num [Rate.at]⟩)

theorem line5 (V : Values) : fact5.Holds assertion found S 1 V :=
  H_kept_often sum (.inr ⟨rfl, by norm_num [Rate.at]⟩)

theorem line6 (V : Values) (h : assertion.InRange V) : fact6.Holds assertion found S 1 V :=
  H_kept_every sum (by norm_num) (by norm_num) (whole h) heavy (by norm_num [S, Rate.at, found]) (by norm_num [Rate.at])

theorem line7 (V : Values) (h : assertion.InRange V) : fact7.Holds assertion found S 1 V :=
  H_kept_some sum (by norm_num) (by norm_num) (whole h) heavy (by norm_num [S, Rate.at, found]) (by norm_num [Rate.at])

theorem line8 (V : Values) (h : assertion.InRange V) : fact8.Holds assertion found S 1 V :=
  H_kept_weaken_every (by decide +kernel) rfl proper (by decide +kernel) le_rfl (line2 V) (line6 V h)

theorem line9 (V : Values) (h : assertion.InRange V) : fact9.Holds assertion found S 1 V :=
  H_kept_weaken_some (by decide +kernel) rfl proper (by decide +kernel) le_rfl (line2 V) (line7 V h)

/-- The assertion from these lines, by Born's rule -/
theorem kept_decoded : assertion.Holds :=
  assertion.holds_kept_lines found S 1 (M := [[(1, 1)], [(2, 1)], [(4, 1)]]) (t := 1 / 10) rfl rfl (by decide) (by simp) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (Model.fitsAll_right (by decide +kernel)) (by decide +kernel) (by norm_num) (by norm_num [S]) (by norm_num [S])
    (fun V h => by simpa [S, names, Terms.Right] using value h) (fun V h => line3 V h)
    (fun V _ => List.forall_mem_cons.2 ⟨line4 V, List.forall_mem_cons.2 ⟨line5 V, List.forall_mem_nil _⟩⟩)
    (fun V h => List.forall_mem_cons.2 ⟨line8 V h, List.forall_mem_cons.2 ⟨line9 V h, List.forall_mem_nil _⟩⟩)

/-! ## What does not hold -/

/-- `p` is 1/10. -/
noncomputable def V : Values where
  number _ := 1 / 10
  table _ _ := 0
  set _ := ∅
  turn _ _ := 0
  qubit _ := 0
#guard (asks 3).endsText = ["{ 0.8199 ≤ ℙ[ d[0..2] = 0 ] ≤ 0.8201,", "  0.01219 ≤ ℙ[ Z̄(q) ≠ (−1)^c | d[0..2] = 0 ] ≤ 0.0122 }"]
/-- **No bits, or bits that are not there**: `d` has two bits, so there is no `d[2]`. -/
theorem not_so_many {first : ℕ} (bad : first = 0 ∨ 2 < first) : ¬ (asks first).Holds := fun ⟨_, given, asked, operators, _, is, all⟩ => by
  have two : (asks first).asked = some (found.asked, found.operators) := show (asks 1).asked = _ by decide +kernel
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj (two.symm.trans is))
  obtain ⟨start, -, some, few, -⟩ := all V ⟨fun _ h => absurd h List.not_mem_nil, fun _ h => absurd h List.not_mem_nil⟩ (fun r hr => by
    obtain rfl := List.mem_singleton.1 hr; simp [V, Rate.at]) [] rfl
  have few : first ≤ 2 := few
  omega

end LogicalQ.KeptDecoded
