import LogicalQ.StepsKept
/-!
# A noise model with sets of qubits, and the same sets exchanged

Three qubits, and each one is measured.  Before this, a qubit of `left` is flipped with the probability 1/10, and one of `right` with 2/10.  The two bits of `d` are 0 if no
qubit is flipped or all three are.  By hand, for `left ≔ {q[0], q[1]}, right ≔ {q[2]}` and for the exchanged sets:

    ℙ[ d = 0 ] = (9/10)²·(8/10) + (1/10)²·(2/10) = 65/100        ℙ[ Z̄(q) ≠ 1 | d = 0 ] = 2/650
    ℙ[ d = 0 ] = (9/10)·(8/10)² + (1/10)·(2/10)² = 58/100        ℙ[ Z̄(q) ≠ 1 | d = 0 ] = 4/580

So the text has to say which qubits are in the sets.
-/
set_option linter.dupNamespace false
namespace LogicalQ.SetsExample
open Noise ScalerCore
open ScalerCore.Clifford (Op Stabilized norm_zeros)

def Rep3 : Rows where
  name := "Rep3"
  k := 3
  S := [⟨0, 0x0#3, 0x3#3⟩, ⟨0, 0x0#3, 0x6#3⟩]
  X := [⟨0, 0x7#3, 0x0#3⟩]
  Z := [⟨0, 0x0#3, 0x7#3⟩]
/-- Each qubit is measured, and `d` compares the results. -/
def look : Program 3 where
  circuit := .meas ⟨0, 0x0#3, 0x1#3⟩ ;; .meas ⟨0, 0x0#3, 0x2#3⟩ ;; .meas ⟨0, 0x0#3, 0x4#3⟩ ;; .skip
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3 }]
  outputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .any }, { name := "d", bits := [.sum 0b11, .sum 0b110] }]
/-- `at round (a) if a ∈ left ↦ {X : p} ; at round (a) if a ∈ right ↦ {X : 2·p} ; measure ↦ nothing` -/
def flips : Model where
  name := "Flips"
  parameters := [(["p"], .number), (["left", "right"], .set)]
  promises := []
  lets := []
  rules := [⟨.mark "round", ["a"], some (.mem [.name "a"] "left"), [⟨.choice [([(.X, "")], .name "p")] none, .there, ""⟩]⟩,
    ⟨.mark "round", ["a"], some (.mem [.name "a"] "right"), [⟨.choice [([(.X, "")], .mul (.num 2 0) (.name "p"))] none, .there, ""⟩]⟩,
    ⟨.op [.all .measure], [], none, []⟩]
/-- The qubits of `one` are flipped with the probability 1/10, and the qubits of `two` with 2/10. -/
def noisy (one two : List ℕ) : List Noisy :=
  [.line (.mark "round" [[0], [1], [2]]), .noise (.X_ERROR (.name "p")) (one.map ([·])), .noise (.X_ERROR (.mul (.num 2 0) (.name "p"))) (two.map ([·])),
    .line (.op .M [[0], [1], [2]])]

/-- The sets in the text are `sets`, and the circuit has the noise of `one` and `two`. -/
def asks (name : String) (few many low high : Rate) (sets : List (String × List (List ℕ))) (one two : List ℕ) : Experiment 3 where
  name
  numbers := ["p"]
  range := [[.div (.num 1 0) (.num 10 0), .name "p", .div (.num 1 0) (.num 10 0)]]
  input := [.is (.zbar none 0) .one]
  event := .differ (.zbar none 0) .one
  ends := [(.ge, low), (.le, high)]
  runs := [{ calls := [{ returns := [⟨"q", none⟩, ⟨"d", none⟩], calls := "Look", takes := ["q"], program := look }] }]
  noise := flips
  data := { sets }
  resting := [0, 1, 2]
  circuit := [⟨1, noisy one two⟩]
  whose := .kept [(.ge, few), (.le, many)]
  reads := 1
  answer := ("", 0)
def assertion : Experiment 3 := asks "Flips12" (.num 65 2) (.num 6501 4) (.num 307 5) (.num 308 5) [("left", [[0], [1]]), ("right", [[2]])] [0, 1] [2]
def exchanged : Experiment 3 := asks "Flips21" (.num 58 2) (.num 5801 4) (.num 689 5) (.num 69 4) [("left", [[2]]), ("right", [[0], [1]])] [2] [0, 1]

#guard assertion.text = [
  "theorem Flips12 (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.65 ≤ ℙ[ d = 0 ] ≤ 0.6501,",
  "  0.00307 ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ 0.00308 }",
  "q, d ← Look(q)",
  "Flips(p, left, right)",
  "  left ≔ {q[i] | i ∈ {0..1}}",
  "  right ≔ {q[2]}",
  "no decoder: only the shots with d = 0 count"]
#guard exchanged.text = [
  "theorem Flips21 (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.58 ≤ ℙ[ d = 0 ] ≤ 0.5801,",
  "  0.00689 ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ 0.0069 }",
  "q, d ← Look(q)",
  "Flips(p, left, right)",
  "  left ≔ {q[2]}",
  "  right ≔ {q[i] | i ∈ {0..1}}",
  "no decoder: only the shots with d = 0 count"]

/-! ## Both hold -/

def found : Found where
  given := [[], []]
  asked := { bits := [[3, 4], [4, 5]], parts := [⟨[0], [], []⟩], event := .unequal 0 }
  operators := [[⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩]]
  places := []
  errors := 1
  parts := 1
  parameter := "p"
  most := (1, 10)
  graph := []
/-- What each qubit flips, two bits of `d` and `Z̄(q)`, and with which probability, in tenths. -/
def shares (one two : ℕ) : Shares := [[(5, one)], [(7, one)], [(6, two)]]
theorem rate : LerProof.Kept.Rate (asCircuit 10 2 1 (shares 1 2)) (65000000 / 100000000) (65000001 / 100000000) (307692 / 100000000) (307693 / 100000000) :=
  LerProof.Kept.ok_sound (w := 85) (n := 2) (s := 80) (u := 1) (steps := [.enter 0 5 [0] [5, 0], .errors 10 1 4 [(1, 1)], .enter 1 2 [1] [5, 2], .errors 10 1 3 [(1, 3)],
    .leave 0 [0, 2], .enter 0 4 [0, 2] [4, 2], .errors 5 2 2 [(1, 3)], .leave 1 [4, 0]]) (by decide +kernel)
theorem rate' : LerProof.Kept.Rate (asCircuit 10 2 1 [[(6, 1)], [(5, 2)], [(7, 2)]]) (58000000 / 100000000) (58000001 / 100000000) (689655 / 100000000) (689656 / 100000000) :=
  LerProof.Kept.ok_sound (w := 84) (n := 2) (s := 80) (u := 1) (steps := [.enter 0 5 [0] [5, 0], .errors 5 2 3 [(1, 1)], .enter 1 2 [1] [5, 2], .errors 5 2 2 [(1, 3)],
    .leave 0 [0, 2], .enter 0 4 [0, 2] [4, 2], .errors 10 1 3 [(1, 3)], .leave 1 [4, 0]]) (by decide +kernel)

theorem value {V : Values} (h : assertion.InRange V) : V.number "p" = 1 / 10 := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => le_antisymm b a

/-- **`left ≔ {q[0], q[1]}, right ≔ {q[2]}`**, by Born's rule. -/
theorem flips12 : assertion.Holds :=
  assertion.holds_kept found (names := [("p", 1, 1, 1)]) (L := 1) (m := 2) (α := 1) (β := 10) (den := 10) (t := 1 / 10) rfl (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (Model.fitsAll_right (by decide +kernel)) rfl rfl rfl rate (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun V h => by simpa [Terms.Right, assertion, asks] using value h) (by simp) (fun V _ => by simp [Rate.at]; norm_num)
    (fun V _ => by simp [assertion, asks, Rate.at]; norm_num)
/-- **`left ≔ {q[2]}, right ≔ {q[0], q[1]}`** -/
theorem flips21 : exchanged.Holds :=
  exchanged.holds_kept found (names := [("p", 1, 1, 1)]) (L := 1) (m := 2) (α := 1) (β := 10) (den := 10) (t := 1 / 10) rfl (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (Model.fitsAll_right (by decide +kernel)) rfl rfl rfl rate' (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun V h => by simpa [Terms.Right, exchanged, asks] using value h) (by simp) (fun V _ => by simp [Rate.at]; norm_num)
    (fun V _ => by simp [exchanged, asks, Rate.at]; norm_num)

/-! ## With the exchanged sets, the first one does not hold

Nothing but the sets is changed.  The text says it, and Lean proves the opposite. -/

def mixed : Experiment 3 := { assertion with data := exchanged.data }
#guard (mixed.text.zip assertion.text).filter (fun x => x.1 ≠ x.2) = [
  ("  left ≔ {q[2]}", "  left ≔ {q[i] | i ∈ {0..1}}"),
  ("  right ≔ {q[i] | i ∈ {0..1}}", "  right ≔ {q[2]}")]
/-- The noise of the circuit is not that of the model with these sets. -/
theorem mixed_fits : mixed.noise.fitsAll mixed.data mixed.resting mixed.circuit = false := by decide +kernel

/-- Only a line `MPP`, `SPP` or a note needs that something is given. -/
def alone : Line → Bool
  | .note => false
  | .op g _ _ => g ≠ .MPP && g ≠ .SPP && g ≠ .SPP_DAG
  | _ => true
theorem steps_alone : ∀ {c : List Line} {a b : List (List Op)} {s t : List Step}, c.all alone = true → steps a c = some s → steps b c = some t → s = t := by
  have one : ∀ {l : Line} {a b : List Op} {s t : Step}, alone l = true → l.step a = some s → l.step b = some t → s = t := by
    intro l a b s t h ha hb
    cases l with
    | op g groups ideal =>
      simp only [alone, Bool.and_eq_true, decide_eq_true_eq] at h
      simp only [Line.step, h.1.1, h.1.2, h.2, or_self, if_false] at ha hb
      split_ifs at ha hb
      exact Option.some.inj (ha.symm.trans hb)
    | note => cases h
    | _ => simp only [Line.step] at ha hb; split_ifs at ha hb; exact Option.some.inj (ha.symm.trans hb)
  intro c
  induction c with
  | nil => intro a b s t _ ha hb; cases a <;> cases b <;> simp_all [steps]
  | cons l c ih =>
    intro a b s t h ha hb
    simp only [List.all_cons, Bool.and_eq_true] at h
    cases a <;> cases b <;> simp only [steps, reduceCtorEq, Option.bind_eq_some_iff, Option.map_eq_some_iff] at ha hb
    obtain ⟨x, hx, xs, hxs, rfl⟩ := ha
    obtain ⟨y, hy, ys, hys, rfl⟩ := hb
    rw [one h.1 hx hy, ih h.2 hxs hys]

/-- These values have the exchanged sets, and `p` is 1/10. -/
noncomputable def V : Values where
  number _ := 1 / 10
  table _ _ := 0
  set x := if x = "left" then {qs | qs ∈ [[2]]} else {qs | qs ∈ [[0], [1]]}
  turn _ _ := 0
  qubit _ := 0
/-- Each check and `Z̄(q)` has the value 1 in the state `|000⟩`. -/
theorem zero (a b c : Bool) : Stabilized (((if a then [⟨0, false, true⟩] else []) ++ if b then [⟨1, false, true⟩] else []) ++ if c then [⟨2, false, true⟩] else [])
    false (Clifford.zeros 3) := by
  funext s
  cases a <;> cases b <;> cases c <;> cases h0 : s 0 <;> cases h1 : s 1 <;> cases h2 : s 2 <;>
    simp [Clifford.Product.act, Clifford.act1, Clifford.scale, Clifford.sgn, Clifford.sum2, Clifford.pauli1, Clifford.put, Clifford.zeros, List.range_succ, h0, h1, h2] <;> rfl

/-- **Both assertions with these sets**: ℙ[ d = 0 ] would be at least 0.65 and at most 0.5801. -/
theorem not_mixed : ¬mixed.Holds := by
  rintro ⟨-, given, asked, operators, -, h1, h⟩
  obtain ⟨-, given', asked', operators', -, h1', h'⟩ := flips21
  obtain ⟨rfl, rfl⟩ : asked = asked' ∧ operators = operators' := by
    have same : mixed.asked = exchanged.asked := rfl
    rw [h1, h1'] at same
    simpa using same
  have fits : mixed.data.Fits V := by simp [mixed, exchanged, asks, Data.Fits, V]
  have range : mixed.InRange V := by simp [mixed, assertion, asks, Experiment.InRange, Rate.at, V]
  obtain ⟨start, hs, -, -, h, -⟩ := h V fits range [] rfl
  obtain ⟨start', hs', -, -, h', -⟩ := h' V fits range [] rfl
  have begins : mixed.start [] = some [([⟨0, false, true⟩, ⟨1, false, true⟩], false), ([⟨1, false, true⟩, ⟨2, false, true⟩], false),
    ([⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩], false)] := by decide +kernel
  obtain rfl : start = start' := Option.some.inj (hs.symm.trans (show mixed.start [] = _ from hs'))
  obtain rfl := Option.some.inj (hs.symm.trans begins)
  obtain ⟨c, hc, -, h⟩ := h (.ge, .num 65 2) (by simp)
  obtain ⟨c', hc', -, h'⟩ := h' (.le, .num 5801 4) (by simp)
  have clean : clean (unroll mixed.circuit) = clean (unroll exchanged.circuit) := by decide +kernel
  obtain rfl := steps_alone (by decide +kernel) (clean ▸ hc) hc'
  have zeros : Start.Of [([⟨0, false, true⟩, ⟨1, false, true⟩], false), ([⟨1, false, true⟩, ⟨2, false, true⟩], false),
      ([⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩], false)] 3 (Clifford.zeros 3) :=
    ⟨by rw [norm_zeros]; decide, by simpa using ⟨zero true true false, zero false true true, zero true true true⟩⟩
  have more := h _ zeros []
  have less := h' _ zeros []
  simp only [Model.chance] at more less
  have := le_trans more less
  norm_num [Rate.at] at this

/-! ## A set that the text does not name -/

def missing : Experiment 3 := { assertion with data := { sets := [("left", [[0], [1]])] } }
#guard missing.text.filter (fun x => "  ".isPrefixOf x) = ["  0.00307 ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ 0.00308 }", "  left ≔ {q[i] | i ∈ {0..1}}", "  ?"]
/-- **Then nothing holds**, whatever the probabilities are. -/
theorem not_missing : ¬missing.Holds := fun ⟨_, _, _, _, same, _⟩ => by
  have : missing.complete = false := by decide +kernel
  simp [Experiment.same, this] at same
/-- The same if a set has two meanings. -/
theorem not_twice : ¬({ assertion with data := { sets := [("left", [[0], [1]]), ("right", [[2]]), ("right", [])] } } : Experiment 3).Holds := fun ⟨_, _, _, _, same, _⟩ => by
  have : ({ assertion with data := { sets := [("left", [[0], [1]]), ("right", [[2]]), ("right", [])] } } : Experiment 3).complete = false := by decide +kernel
  simp [Experiment.same, this] at same

/-! ## Other sets, and tables

A table needs no entry for each qubit. For a qubit without one, the theorem holds for every value of it, and the printed text does not say so. -/

def printed (sets : List (String × List (List ℕ))) (turns : List (String × List (ℕ × ℕ)) := []) : List String :=
  ({ assertion with noise := { flips with parameters := [(["left", "right"], .set), (["near"], .set₂), (["twin"], .turn)] }, data := { sets, turns } } : Experiment 3).sets
#guard printed [("left", []), ("right", [[0], [2]]), ("near", [[0, 1], [1, 2]])] [("twin", [(0, 2), (2, 0)])] = [
  "  left ≔ {}",
  "  right ≔ {q[0], q[2]}",
  "  near ≔ {(q[0], q[1]), (q[1], q[2])}",
  "  twin ≔ {q[0] ↦ q[2], q[2] ↦ q[0]}"]
#guard printed [("left", [[1], [0]]), ("right", [[1], [2]]), ("near", [])] = ["  left ≔ {q[1], q[0]}", "  right ≔ {q[i] | i ∈ {1..2}}", "  near ≔ {}", "  ?"]
end LogicalQ.SetsExample
