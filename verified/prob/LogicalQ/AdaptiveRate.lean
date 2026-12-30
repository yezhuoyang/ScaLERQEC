import LogicalQ.CurveCrossing
/-!
# The text of an assertion about an error rate, for a program that decides by itself what it measures next

    theorem Below (p : ℝ)
    0 ≤ p ≤ 0.0035801
    { q : Five, r : 𝒬, X̄(q)·X(r) = 1, Z̄(q)·Z(r) = 1 }
    { ℙ[ XXXXX(q)·X(r) ≠ (−1)^x ∨ ZZZZZ(q)·Z(r) ≠ (−1)^z ] ≤ p }
    (q, x, z ← CorrectTwice(q)) ∥ FlagGates(p)
      CorrectTwice(q) : (q, x, z) ⊨ X̄(q) ↦ XXXXX(q), Z̄(q) ↦ ZZZZZ(q)

There is one program with decisions, and its text says what it returns: no decoder comes after it.  `r` is a reference that neither the program nor the noise knows.  With these two lines at the beginning it is
entangled with the logical qubit, so the event is that any logical error is left.

The part *What has to be read* is short, the rest is proved.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Sign Rate Values Model Data Straight Deciding Start Asked SignSums Shares xorOf holdsFor)
open ScalerCore.Clifford (Product)
open LerProof (Factors.Test)
variable {n : ℕ}

/-! ## What has to be read -/

/-- Is there a decision?  That a qubit is prepared is none. -/
def Circuit.decides : Circuit n → Bool
  | .ite _ _ _ => true
  | .seq c d => (prepared (.seq c d)).isNone && (c.decides || d.decides)
  | _ => false
/-- The same program, where the runs are followed from one decision to the next -/
def Circuit.counted : Circuit n → Counted n
  | .seq c d => if (Circuit.seq c d).decides then .seq c.counted d.counted else .run (.seq c d)
  | .ite e c d => .ite e c.counted d.counted
  | c => .run c
/-- It is the same program. -/
theorem Circuit.counted_plain (c : Circuit n) : c.counted.plain = c := by
  induction c with
  | seq c d ih ih' => unfold counted; split_ifs <;> simp [Counted.plain, ih, ih']
  | ite e c d ih ih' => simp [counted, Counted.plain, ih, ih']
  | _ => rfl

/-- No part has a line without noise, `R[ideal] 0`, or a mark. -/
def Noise.Deciding.plain : Deciding → Bool
  | .ends a => Experiment.plain (Noise.clean a.circuit)
  | .decide a _ yes no => Experiment.plain (Noise.clean a.circuit) && yes.plain && no.plain

/-- An assertion about one program with decisions beside its noise -/
structure Adaptive (n : ℕ) where
  name : String
  numbers : List String := []
  range : List (List Rate) := []
  /-- qubits of a reference -/
  apart : List String := []
  /-- what is known at the beginning -/
  input : List Input
  event : Event
  ends : List (Sign × Rate)
  /-- `q, x, z ← CorrectTwice(q)`: the names of what comes out, that of the program, and what goes in -/
  returns : List String
  calls : String
  takes : List String
  body : Program n
  spec : List (Term × Term)
  noise : Model
  data : Data := ⟨[], []⟩

namespace Adaptive
variable (e : Adaptive n)

/-- **The call as in `Experiment.lean`**.  From there are the names, what is known at the beginning, and the first lines of the text. -/
def alone : Experiment n where
  name := e.name
  numbers := e.numbers
  range := e.range
  apart := e.apart
  input := e.input
  event := e.event
  ends := e.ends
  runs := [{ calls := [{ returns := e.returns.map (⟨·, none⟩), calls := e.calls, takes := e.takes, program := .program e.body }] }]
  noise := e.noise
  data := e.data
  resting := List.range n
  circuit := []
  reads := .output 0

/-- The bits that come out, one after the other -/
def bits : List Cond := e.body.outputs.flatMap fun p => if p.qubits.isEmpty then p.bits else []
/-- These bits have the numbers `k, k + 1, …`. -/
def numbered : ℕ → List (Port n) → List (Port n)
  | _, [] => []
  | k, p :: l => if p.qubits.isEmpty then { p with bits := (List.range p.bits.length).map fun i => .sum (2 ^ (k + i)) } :: numbered (k + p.bits.length) l else p :: numbered k l
/-- The names at the end -/
def ports : List (Port (n + e.apart.length)) := (numbered 0 (called e.returns e.body.outputs)).map (·.up _) ++ e.alone.references
/-- The comparisons in the event -/
def compared : Option (List Compared) := (e.event.parts e.ports).mapM id

/-- **The parts belong together**: every name has one meaning, only qubits go in, and the noise is at operations. -/
def fits : Bool :=
  e.body.known = 0 && e.takes.length = e.body.inputs.length && e.returns.length = e.body.outputs.length && (e.body.inputs.all fun p => !p.qubits.isEmpty && p.bits.isEmpty) && !e.takes.contains "0" &&
    decide (e.alone.before.map (·.name)).Nodup && decide (e.ports.map (·.name)).Nodup && e.alone.complete && e.noise.atOperations

/-- **The event** at the end of a run: `u` are the bits that the program returns, and `v` says of each operator in the comparisons whether it is −1 in the final state. -/
def Happens (cs : List Compared) (u v : List Bool) : Prop := (e.event.tree 0).at (fun k => match cs[k]? with
  | some c => v.getD k false ^^ (Experiment.ones c.sum u.length).foldr (fun i b => u.getD i false ^^ b) c.sign
  | none => false) = true

/-- The parameters have values in their range, and the names of the noise model stand for these sets. -/
def InRange (V : Values) : Prop := e.data.Fits V ∧ e.alone.InRange V

/-- **What the assertion means.**  The program keeps its promise.  For all values in the range, and for every state with these checks and lines at the beginning, the probability of the event is as the text
says, where `R` is the program beside its noise. -/
def Holds : Prop := e.fits = true ∧ e.body.Meets e.spec ∧ (∀ V, e.InRange V → e.noise.InRange V) ∧ e.ends ≠ [] ∧
  ∃ start cs u R, e.alone.start [] = some start ∧ e.compared = some cs ∧ e.body.circuit.counted.returns start.length e.bits = some u ∧ e.body.circuit.counted.Runs start.length R ∧ R.plain = true ∧
    ∀ V, e.InRange V → ∀ ψ, start.Of (n + e.apart.length) ψ → ∀ b ∈ e.ends,
      b.1.Holds (R.chance e.noise V (List.range n) (n + e.apart.length) start ψ (cs.map (·.operator)) fun r v => e.Happens cs (u r) v) (b.2.at V)

/-! ## The text -/

def eventText : String := (e.event.text e.ports).text
/-- **Ends about all `p`**, where the upper one is the lower one and a rest: `L(p) ≤ ℙ[ … ] ≤ L(p) + C·p⁹`, and what `L(p)` is -/
def curved (asks : String) : List (Sign × Rate) → Option (String × String)
  | [(.ge, a), (.le, .add b rest)] =>
    let L := s!"L({comma e.numbers})"
    if a = b then some (s!"{L} ≤ {asks} ≤ {L} + {rest.text}", s!"{L} = {a.text}") else none
  | _ => none
def endsText : List String := match e.curved s!"ℙ[ {e.eventText} ]" e.ends with
  | some (both, what) => ["{ " ++ both ++ " }", "  " ++ what]
  | none => ["{ " ++ Experiment.endsOf s!"ℙ[ {e.eventText} ]" e.ends ++ " }"]
/-- **The assertion that people read** -/
def text : List String := e.alone.text.take 3 ++ e.endsText ++
  [s!"({comma e.returns} ← {e.calls}({comma e.takes})) ∥ {e.alone.noiseText}", s!"  {e.calls}({comma e.takes}) : ({comma e.returns}) ⊨ {comma (e.body.says e.spec)}"] ++ e.alone.sets

/-! ## The lines of the derivation -/

inductive Fact
  /-- `ℙ[ r[0] = 0 ∧ r[1] = 1 ∧ E ]`: how often a run takes the way number `i` and the event `E` happens -/
  | way (i : ℕ) (ends : List (Sign × Rate))
  /-- the error rate -/
  | rate (ends : List (Sign × Rate))

/-- `r[0] ⊕ r[2] = 1`: a decision about the results of a run, which are `r[0]`, `r[1]`, …  Before them there are `z` known values. -/
def said (z : ℕ) (B : List (List ℕ)) : Bool → Factors.Test → String
  | b, .bit φ => s!"{" ⊕ ".intercalate ((φ.flatMap (B.getD · [])).map fun i => s!"r[{i - z}]")} = {if b then 1 else 0}"
  | b, .not a => said z B (!b) a
  | true, .and a b => s!"{said z B true a} ∧ {said z B true b}"
  | _, _ => "?"
/-- The decisions on the way number `i` -/
def wayText (P : Plan) (B : List (List ℕ)) (z i : ℕ) : String := match P.paths[i]? with
  | some x => String.join (x.2.map fun d => s!"{said z B d.2 (Noise.Conditions.every d.1)} ∧ ")
  | none => "?"
/-- **A line of the derivation** -/
def line (P : Plan) (B : List (List ℕ)) (z : ℕ) : Fact → String
  | .way i ends => inOneLine s!"ℙ[ {wayText P B z i}E ]" ends
  | .rate ends => inOneLine "ℙ[ E ]" ends
where inOneLine (asks : String) (ends : List (Sign × Rate)) : String := match e.curved asks ends with
  | some (both, what) => s!"{both},  {what}"
  | none => Experiment.endsOf asks ends

variable (start : Start) (cs : List Compared) (u : (ℕ → Bool) → List Bool) (R : Deciding) (V : Values)
/-- `ℙ[ a run takes this way ∧ the event ]`, in the circuit of this way, which has no decisions -/
noncomputable def chance (ψ : ScalerCore.Clifford.State) (way : Straight × ((ℕ → Bool) → Bool)) : ℝ :=
  (Deciding.ends way.1).chance e.noise V (List.range n) (n + e.apart.length) start ψ (cs.map (·.operator)) fun r v => way.2 r = true ∧ e.Happens cs (u r) v
/-- **What a line of the derivation means** -/
def fact : Fact → Prop
  | .way i ends => ∃ way, R.paths[i]? = some way ∧ ∀ ψ, start.Of (n + e.apart.length) ψ → ∀ b ∈ ends, b.1.Holds (e.chance start cs u V ψ way) (b.2.at V)
  | .rate ends => ∀ ψ, start.Of (n + e.apart.length) ψ → ∀ b ∈ ends,
      b.1.Holds (R.chance e.noise V (List.range n) (n + e.apart.length) start ψ (cs.map (·.operator)) fun r v => e.Happens cs (u r) v) (b.2.at V)

/-! ## The event on one way, for the kernel -/
section Way
open Noise Noise.Conditions

/-- The outputs of the table of a way: the bits `B`, each a sum of results, and then the comparisons of the event -/
def along (B : List (List ℕ)) (cs : List Compared) : Asked := { bits := B, parts := (List.range cs.length).map fun k => ⟨[k], [], []⟩, event := .unequal 0 }

/-- An event as a condition, where the comparison number `k` is `u k` -/
def eventTest (u : ℕ → Factors.Test) : Asked.Event → Factors.Test
  | .unequal k => u k
  | .not φ => .not (eventTest u φ)
  | .and φ χ => .and (eventTest u φ) (eventTest u χ)
  | .or φ χ => .not (.and (.not (eventTest u φ)) (.not (eventTest u χ)))
theorem eventTest_holds (f : ℕ → Bool) (u : ℕ → Factors.Test) (φ : Asked.Event) : holdsFor f (eventTest u φ) = φ.at fun k => holdsFor f (u k) := by
  induction φ with
  | unequal k => rfl
  | not φ ih => simp only [eventTest, holdsFor, Asked.Event.at, ih]
  | and φ χ ih ih' => simp only [eventTest, holdsFor, Asked.Event.at, ih, ih']
  | or φ χ ih ih' => simp only [eventTest, holdsFor, Asked.Event.at, ih, ih', Bool.not_and, Bool.not_not]

/-- The comparison number `k`, where the program returns `w` and the operator has the number `D + k` -/
def comparison (cs : List Compared) (D : ℕ) (w : List Factors.Test) (k : ℕ) : Factors.Test := match cs[k]? with
  | some c => (Experiment.ones c.sum w.length).foldr (fun i a => .xor (w.getD i (.bit [])) a) (if c.sign then .not (.bit [D + k]) else .bit [D + k])
  | none => .bit []
/-- The event, where the program returns `w` -/
def happening (cs : List Compared) (D : ℕ) (w : List Factors.Test) : Factors.Test := eventTest (comparison cs D w) (e.event.tree 0)

theorem along_bit {B : List (List ℕ)} {cs : List Compared} (r : ℕ → Bool) (v : List Bool) {k : ℕ} (hk : k < cs.length) : (along B cs).bit r v (B.length + k) = v.getD k false := by
  unfold Asked.bit
  rw [if_neg (by simp [along])]
  simp [along, List.getD_eq_getElem?_getD, hk, xorOf]

theorem happening_right (cs : List Compared) {f : ℕ → Bool} {D : ℕ} {w : List Factors.Test} {v : List Bool} (last : ∀ k < cs.length, f (D + k) = v.getD k false) :
    e.Happens cs (w.map (holdsFor f)) v ↔ holdsFor f (e.happening cs D w) = true := by
  unfold Happens happening
  rw [eventTest_holds]
  suffices (fun k => match cs[k]? with
      | some c => v.getD k false ^^ (Experiment.ones c.sum (w.map (holdsFor f)).length).foldr (fun i b => (w.map (holdsFor f)).getD i false ^^ b) c.sign
      | none => false) = fun k => holdsFor f (comparison cs D w k) by rw [this]
  funext k
  unfold comparison
  cases hc : cs[k]? with
  | none => simp [holdsFor, xorOf]
  | some c =>
    have hk : k < cs.length := (List.getElem?_eq_some_iff.1 hc).1
    simp only [List.length_map]
    generalize Experiment.ones c.sum w.length = l
    induction l with
    | nil => cases h : c.sign <;> simp [holdsFor, xorOf, last k hk]
    | cons i l ih =>
      have W : (w.map (holdsFor f)).getD i false = holdsFor f (w.getD i (.bit [])) := by
        rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
        cases w[i]? <;> rfl
      rw [List.foldr_cons, List.foldr_cons, holdsFor, ← ih, W]
      cases holdsFor f (w.getD i (.bit [])) <;> cases v.getD k false <;> simp

/-- The conditions `l` on results are the conditions `w` on the bits `B`, one after the other. -/
def reads (B : List (List ℕ)) (l w : List Factors.Test) : Bool := l.length = w.length && (l.zip w).all fun x => alike (folded x.1) (folded (onResults B x.2))
theorem reads_right {B : List (List ℕ)} {l w : List Factors.Test} (h : reads B l w = true) (r : ℕ → Bool) : l.map (holdsFor r) = w.map (holdsFor fun j => xorOf (B.getD j []) r) := by
  simp only [reads, Bool.and_eq_true, decide_eq_true_eq] at h
  refine List.ext_getElem (by simp [h.1]) fun i h1 h2 => ?_
  have h1 : i < l.length := by simpa using h1
  have h2 : i < w.length := by simpa using h2
  rw [List.getElem_map, List.getElem_map, ← folded_holds, alike_holds r (List.all_eq_true.1 h.2 (l[i], w[i]) (List.mem_iff_getElem.2 ⟨i, by simp [h1, h2], by simp⟩)), folded_holds, onResults_holds]

/-- **What the kernel checks for one way**: which decisions there are and what the program returns, as conditions `k` and `w` on the bits `B`, and that `tests` are these decisions together with the event.  The
decisions of the program are about other bits, `B₀`. -/
def isWay (cs : List Compared) (o : Outs) (B₀ B : List (List ℕ)) (K : List (List Factors.Test × Bool)) (k w tests : List Factors.Test) : Bool :=
  (o.under (Plan.onRuns B₀ K)).any (reads B · w) && reads B ((Plan.conditions K).map (onResults B₀)) k && within B.length k && within B.length w && within (B.length + cs.length) tests &&
    sameAll (k ++ [e.happening cs B.length w]) tests

variable {e}
theorem way_right {cs : List Compared} {o : Outs} {B₀ B : List (List ℕ)} {K : List (List Factors.Test × Bool)} {k w tests : List Factors.Test} (h : e.isWay cs o B₀ B K k w tests = true) (r : ℕ → Bool) (v : List Bool) :
    (Plan.decided B₀ K r = true ∧ e.Happens cs (o.at r) v) ↔ tests.all (holdsFor ((along B cs).bit r v)) = true := by
  simp only [isWay, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨returns, decides⟩, small⟩, small'⟩, -⟩, same⟩ := h
  -- below the final state, a bit of the table is a sum of results
  have low {l : List Factors.Test} (hl : within B.length l = true) : l.map (holdsFor fun j => xorOf (B.getD j []) r) = l.map (holdsFor ((along B cs).bit r v)) :=
    List.map_congr_left fun a ha => holdsFor_congr fun φ hφ j hj => by
      have hj : j < B.length := by simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 hl a ha) φ hφ) j hj
      rw [Asked.bit, if_pos (by show j < B.length; exact hj)]; rfl
  rw [← sameAll_holds _ same, List.all_append, Bool.and_eq_true, List.all_cons, List.all_nil, Bool.and_true, ← Plan.conditions_right]
  have e₁ : allFor B₀ (Plan.conditions K) r = k.all (holdsFor ((along B cs).bit r v)) := by
    have := (reads_right decides r).trans (low small)
    rw [List.map_map] at this
    have l (l : List Factors.Test) (f : Factors.Test → Bool) : l.all f = (l.map f).all id := by rw [List.all_map]; rfl
    rw [l k, ← this, ← l]
    exact all_same fun a _ => (onResults_holds ..).symm
  rw [← e₁]
  refine and_congr_right fun hK => ?_
  rw [Plan.conditions_right] at hK
  obtain ⟨l, hl, all⟩ := Option.any_eq_true _ _ |>.1 returns
  rw [Outs.under_right (Plan.onRuns_right hK) hl, (reads_right all r).trans (low small')]
  exact e.happening_right cs fun k hk => along_bit r v hk
end Way

/-! ## The rules -/
section Rules
open Noise Noise.Signs ScalerProb
variable {e} {start : Start} {cs : List Compared} {u : (ℕ → Bool) → List Bool} {R : Deciding} {V : Values}

/-- Places where nothing is flipped, so that all ways have the same number of places -/
abbrev idle (S m : ℕ) (rows : Shares) : Shares := List.replicate m [(0, S)] ++ rows

/-- **H-sum** for one way, for all `p ≤ 1/β`: the table `rows` is compared with the circuit once, and `Ns` are the numbers of the decisions on the way together with the event. -/
theorem H_way {P : Plan} {o : Outs} {B₀ B : List (List ℕ)} {i : ℕ} {way : Straight} {K : List (List Factors.Test × Bool)} {signs : SignSums} {rows : Shares} {S β k M places C : ℕ} {d w tests : List Factors.Test} {Ns : List ℕ}
    (is : P.paths[i]? = some (way, K))
    (T : way.Fits ⟨e.noise, List.range n, n + e.apart.length, start⟩ e.data signs 0 [] (cs.map (·.operator)) (along B cs) [("p", 1, 1, 1)] S S 1 β (S * β) (asCircuit (S * β) (along B cs).bits.length (along B cs).parts.length rows))
    (same : e.isWay cs o B₀ B K d w tests = true) (numbers : Coefficients (idle S k rows) (B.length + cs.length) S M tests Ns) (qubits : (cs.all fun c => c.operator.all fun a => decide (a.qubit < n + e.apart.length)) = true)
    (size : ((idle S k rows).length = places ∧ Ns.length = M + 1 ∧ 1 < β ∧ S ≠ 0) ∧ places.choose (M + 1) = C) (hV : e.data.Fits V) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / β)
    (lets : e.noise.lets = [] := by rfl) :
    e.fact start cs o.at (P.run B₀) V (.way i [(.ge, least places S (.name "p") Ns), (.le, most places S (.name "p") Ns C (M + 1))]) := by
  obtain ⟨⟨len, len', hβ, hS⟩, rest⟩ := size
  have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
  have β1 : (1 : ℝ) < β := by exact_mod_cast hβ
  have p1 : V.number "p" < 1 := h1.trans_lt (by rw [div_lt_one (by linarith)]; exact β1)
  have size' : (along B cs).bits.length + (along B cs).parts.length = B.length + cs.length := by simp [along]
  refine ⟨(way, Plan.decided B₀ K), by rw [Plan.paths_run, List.getElem?_map, is]; rfl, fun ψ hψ => ?_⟩
  have value : e.chance start cs o.at V ψ (way, Plan.decided B₀ K) = meanOf (idle S k rows) (V.number "p" / S) (fun v => if tests.all (·.at_ v) then 1 else 0) 0 := by
    rw [meanOf_idle]
    refine T.every (by rw [size']; exact fun r hr => numbers.small r (List.mem_append_right _ hr)) rfl ?_ hV ?_ h0 h1 ?_ (fun r _ v => way_right same r v) hψ
    · intro Q hQ a ha
      obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hQ
      simpa using List.all_eq_true.1 (List.all_eq_true.1 qubits c hc) a ha
    · intro y hy
      obtain rfl := List.mem_singleton.1 hy
      refine ⟨one_pos, ?_⟩
      show (e.noise.values V).number "p" = _
      rw [show (e.noise.values V).number "p" = V.number "p" by simp [Model.values, lets]]
      simp
    · rw [size']; simp only [isWay, Bool.and_eq_true] at same; exact same.1.2
  have both := numbers.ends (x := V.number "p" / S) (by positivity) (by rwa [mul_div_cancel₀ _ S0.ne'])
  rw [mul_div_cancel₀ _ S0.ne', len, rest] at both
  rw [value]
  refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩
  · show (least places S (.name "p") Ns).at V ≤ _
    rw [least_at V hS _ len']; exact both.1
  · show _ ≤ (most places S (.name "p") Ns C (M + 1)).at V
    rw [most_at V hS _ len']; exact both.2

/-- **H-ways**, about all `p`: each run takes exactly one way, so the numbers of the ways are added up. -/
theorem H_ways {P : Plan} {B₀ : List (List ℕ)} (fine : P.fine (n + e.apart.length) B₀ { recs := start.length } = true) (qubits : (cs.all fun c => c.operator.all fun a => decide (a.qubit < n + e.apart.length)) = true)
    {places S M C : ℕ} {p : Rate} {ks : List (List ℕ × ℕ)} {Ls : List ℕ}
    (ways : ∀ x ∈ ks.zipIdx, e.fact start cs u (P.run B₀) V (.way x.2 [(.ge, least places S p x.1.1), (.le, most places S p x.1.1 x.1.2 (M + 1))])) (all : P.paths.length = ks.length)
    (sum : (ks.all fun y => y.1.length = M + 1) = true ∧ Ls = (List.range (M + 1)).map (fun k => (ks.map (·.1.getD k 0)).sum) ∧ C = (ks.map (·.2)).sum) (hS : S ≠ 0) :
    e.fact start cs u (P.run B₀) V (.rate [(.ge, least places S p Ls), (.le, most places S p Ls C (M + 1))]) := by
  obtain ⟨lens, rfl, rfl⟩ := sum
  simp only [List.all_eq_true, decide_eq_true_eq] at lens
  have len : ((List.range (M + 1)).map fun k => (ks.map (·.1.getD k 0)).sum).length = M + 1 := by simp
  have curve : Digits.first places S M (((List.range (M + 1)).map fun k => (ks.map (·.1.getD k 0)).sum).getD · 0) (p.at V / S) = (ks.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum := by
    rw [RateCalls.first_sum]
    exact Finset.sum_congr rfl fun k hk => by simp [List.getD_eq_getElem?_getD, Finset.mem_range.1 hk]
  intro ψ hψ
  have hP : ∀ Q ∈ cs.map (·.operator), ∀ a ∈ Q, a.qubit < n + e.apart.length := by
    intro Q hQ a ha
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hQ
    simpa using List.all_eq_true.1 (List.all_eq_true.1 qubits c hc) a ha
  rw [Deciding.H_paths (Plan.fine_right fine) hP]
  change ∀ b ∈ [(Sign.ge, least places S p _), (Sign.le, most places S p _ _ (M + 1))], b.1.Holds (((P.run B₀).paths.map (e.chance start cs u V ψ)).sum) _
  -- one way after the other
  have one : ∀ i, (hi : i < ks.length) → ∀ way, (P.run B₀).paths[i]? = some way →
      Digits.first places S M (ks[i].1.getD · 0) (p.at V / S) ≤ e.chance start cs u V ψ way ∧ e.chance start cs u V ψ way ≤ Digits.first places S M (ks[i].1.getD · 0) (p.at V / S) + ks[i].2 * p.at V ^ (M + 1) := fun i hi way hw => by
    obtain ⟨way', is, h⟩ := ways (ks[i], i) (List.mem_iff_getElem.2 ⟨i, by simpa using hi, by simp⟩)
    obtain rfl := Option.some.inj (hw.symm.trans is)
    have low := h ψ hψ _ (List.mem_cons_self ..)
    have high := h ψ hψ _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
    simp only [Sign.Holds] at low high
    rw [least_at V hS p (lens _ (List.getElem_mem hi))] at low
    rw [most_at V hS p (lens _ (List.getElem_mem hi))] at high
    exact ⟨low, high⟩
  have count : (P.run B₀).paths.length = ks.length := by rw [Plan.paths_run, List.length_map, all]
  have both : ∀ {l : List (Straight × ((ℕ → Bool) → Bool))} {ks : List (List ℕ × ℕ)}, l.length = ks.length →
      (∀ i, (hi : i < ks.length) → ∀ way, l[i]? = some way → Digits.first places S M (ks[i].1.getD · 0) (p.at V / S) ≤ e.chance start cs u V ψ way ∧
        e.chance start cs u V ψ way ≤ Digits.first places S M (ks[i].1.getD · 0) (p.at V / S) + ks[i].2 * p.at V ^ (M + 1)) →
      (ks.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum ≤ (l.map (e.chance start cs u V ψ)).sum ∧
        (l.map (e.chance start cs u V ψ)).sum ≤ (ks.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum + (ks.map (·.2)).sum * p.at V ^ (M + 1) := fun {l} => by
    induction l with
    | nil => intro ks len _; obtain rfl := List.length_eq_zero_iff.1 len.symm; simp
    | cons x l ih =>
      intro ks len h
      cases ks with
      | nil => simp at len
      | cons y ks =>
        have first := h 0 (by simp) x rfl
        have rest := ih (by simpa using len) fun i hi way hw => by simpa using h (i + 1) (by simpa using hi) way (by simpa using hw)
        simp only [List.getElem_cons_zero] at first
        simp only [List.map_cons, List.sum_cons, Nat.cast_add]
        constructor
        · linarith [first.1, rest.1]
        · rw [add_mul]; linarith [first.2, rest.2]
  obtain ⟨low, high⟩ := both count one
  refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩
  · show (least places S p _).at V ≤ _
    rw [least_at V hS p len, curve]; exact low
  · show _ ≤ (most places S p _ _ (M + 1)).at V
    rw [most_at V hS p len, curve]; exact high

/-- **From the last line to the assertion.**  `P` is the program as a plan, about the bits `B₀`. -/
theorem holds (e : Adaptive n) (fits : e.fits = true) (meets : e.body.Meets e.spec) (allows : ∀ V, e.InRange V → e.noise.InRange V) (some' : e.ends ≠ []) {P : Plan} {B₀ : List (List ℕ)} {o : Outs}
    (begins : e.alone.start [] = some start) (differ : e.compared = some cs) (outs : e.body.circuit.counted.returnsOuts start.length e.bits = some o) (is : e.body.circuit.counted.Runs start.length (P.run B₀))
    (plain : (P.run B₀).plain = true) (line : ∀ V, e.InRange V → e.fact start cs o.at (P.run B₀) V (.rate e.ends)) : e.Holds :=
  ⟨fits, meets, allows, some', start, cs, o.at, _, begins, differ, by rw [Counted.returns_outs, outs]; rfl, is, plain, line⟩

/-- **A part of the range, and other ends** -/
theorem Holds.part (h : e.Holds) {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (some' : ends ≠ []) (inside : ∀ V, ({ e with name, range, ends } : Adaptive n).InRange V → e.InRange V)
    (follows : ∀ V, ({ e with name, range, ends } : Adaptive n).InRange V → ∀ q : ℝ, (∀ b ∈ e.ends, b.1.Holds q (b.2.at V)) → ∀ b ∈ ends, b.1.Holds q (b.2.at V)) :
    ({ e with name, range, ends } : Adaptive n).Holds := by
  obtain ⟨fits, meets, allows, -, start, cs, u, R, begins, differ, returns, runs, plain, is⟩ := h
  exact ⟨fits, meets, fun V hV => allows V (inside V hV), some', start, cs, u, R, begins, differ, returns, runs, plain, fun V hV ψ hψ => follows V hV _ (is V (inside V hV) ψ hψ)⟩

/-! ## Where the rate passes `c·p` -/

/-- `2/3·p`, or `p` -/
def times (c : ℕ × ℕ) : Rate := if c = (1, 1) then .name "p" else RateCalls.line' c
theorem times_at {c : ℕ × ℕ} : (times c).at V = c.1 / c.2 * V.number "p" := by
  unfold times
  split_ifs with h
  · subst h; show V.number "p" = _; simp
  · exact RateCalls.line'_at
/-- The same assertion for `x ≤ p ≤ y`, with one end -/
def over (e : Adaptive n) (name : String) (x y : ℕ × ℕ) (s : Sign) (c : ℕ × ℕ) : Adaptive n := { e with name, range := e.numbers.map fun p => [.num x.1 x.2, .name p, .num y.1 y.2], ends := [(s, times c)] }

/-- **Where the rate passes `c·p`**, as in `RateCalls.Holds.crossing`: it is at most `c·p` for all `p ≤ p₁`, and at least `c·p` from `p₂` to the end of the range. -/
theorem Holds.crossing (h : e.Holds) {places S M C t d : ℕ} {Ns : List ℕ} {c p₁ p₂ : ℕ × ℕ} (one : e.numbers = ["p"]) (range : e.range = [[.num 0 0, .name "p", .num t d]])
    (ends : e.ends = [(.ge, least places S (.name "p") Ns), (.le, most places S (.name "p") Ns C (M + 1))]) (size : (S ≠ 0 ∧ M ≤ places ∧ t < 10 ^ d) ∧ Ns.length = M + 1)
    (low high : ℕ × ℕ) (b : ℕ) (cuts : List ℕ) (check : RateCalls.crosses places S M C Ns (t, d) c p₁ p₂ low high b cuts = true) (name name' : String) :
    (e.over name (0, 0) p₁ .le c).Holds ∧ (e.over name' p₂ (t, d) .ge c).Holds := by
  generalize htop : (t, d) = top at check
  obtain ⟨rfl, rfl⟩ : t = top.1 ∧ d = top.2 := by subst htop; exact ⟨rfl, rfl⟩
  simp only [RateCalls.crosses, Bool.and_eq_true, decide_eq_true_eq] at check
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨none, c0, b0, p10, p20, two⟩, inside⟩, at1⟩, high1⟩, small1⟩, at2⟩, low2⟩, cover⟩, long, small2, first, final⟩ := check
  obtain ⟨⟨hS, hM, top1⟩, len⟩ := size
  have c0' : (0 : ℝ) < c.2 := by exact_mod_cast c0
  have b0' : (0 : ℝ) < b := by exact_mod_cast b0
  have T0 : (0 : ℝ) < 10 ^ top.2 := by positivity
  have top1' : (top.1 : ℝ) / 10 ^ top.2 < 1 := by rw [div_lt_one T0]; exact_mod_cast top1
  set P₁ : ℝ := p₁.1 / 10 ^ p₁.2 with hP₁
  set P₂ : ℝ := p₂.1 / 10 ^ p₂.2 with hP₂
  have P10 : 0 < P₁ := by have : (0 : ℝ) < p₁.1 := by exact_mod_cast p10
                          positivity
  have P20 : 0 < P₂ := by have : (0 : ℝ) < p₂.1 := by exact_mod_cast p20
                          positivity
  have P1top : P₁ ≤ top.1 / 10 ^ top.2 := by rw [hP₁, div_le_div_iff₀ (by positivity) T0]; exact_mod_cast inside
  have range' (name : String) (x y : ℕ × ℕ) (s : Sign) : (e.over name x y s c).range = [[.num x.1 x.2, .name "p", .num y.1 y.2]] := by show e.numbers.map _ = _; rw [one]; rfl
  obtain ⟨u, us, rfl⟩ : ∃ u us, cuts = u :: us := by cases cuts with | nil => simp at long | cons u us => exact ⟨u, us, rfl⟩
  have hus : us ≠ [] := by rintro rfl; simp at long
  simp only [List.headD_cons] at small2 first
  have U : P₂ ≤ (u : ℝ) / b := by rw [hP₂, div_le_div_iff₀ (by positivity) b0']; exact_mod_cast first
  have Uone : ((places - 1 : ℕ) : ℝ) * (u / b) ≤ 1 := by rw [← mul_div_assoc, div_le_one b0']; exact_mod_cast small2
  have last : (top.1 : ℝ) / 10 ^ top.2 ≤ ((u :: us).getLast (List.cons_ne_nil _ _) : ℕ) / b := by
    rw [div_le_div_iff₀ T0 b0']
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil (List.cons_ne_nil _ _), Option.getD_some] at final
    exact_mod_cast final
  constructor
  · refine h.part (by simp) (fun V hV => ⟨hV.1, ?_⟩) fun V hV q hq => ?_
    · have p := (RateCalls.in_range (V := V) (range' name (0, 0) p₁ .le)).1 hV.2
      exact (RateCalls.in_range (x := (0, 0)) (y := top) range).2 ⟨p.1, p.2.trans P1top⟩
    · have p := (RateCalls.in_range (V := V) (range' name (0, 0) p₁ .le)).1 hV.2
      have p0 : 0 ≤ V.number "p" := by simpa using p.1
      have p1 : V.number "p" ≤ P₁ := p.2
      rw [ends] at hq
      have up : q ≤ (most places S (.name "p") Ns C (M + 1)).at V := hq _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      rw [most_at V hS _ len] at up
      have there := (around_right at1 hS (by positivity) (by exact_mod_cast (div_le_one (by positivity : (0 : ℝ) < 10 ^ p₁.2)).1 (P1top.trans top1'.le)) hM len (V := RateCalls.at_ P₁) (p := .name "p") (by simp [RateCalls.at_, Rate.at, hP₁])).2
      rw [most_at _ hS _ len] at there
      simp only [Rate.at, RateCalls.at_] at there up ⊢
      have grows := first_rises (c := (Ns.getD · 0)) none hS hM p0 p1 (P1top.trans_lt top1') (by rw [hP₁, ← mul_div_assoc, div_le_one (by positivity)]; exact_mod_cast small1)
      have high1 : (high.1 : ℝ) / 10 ^ high.2 ≤ c.1 / c.2 * P₁ := by rw [hP₁, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]; exact_mod_cast high1
      have rest : (C : ℝ) * V.number "p" ^ (M + 1) * P₁ ≤ C * P₁ ^ (M + 1) * V.number "p" := by
        have := pow_le_pow_left₀ p0 p1 M
        calc _ = C * (V.number "p" * P₁) * V.number "p" ^ M := by ring
          _ ≤ C * (V.number "p" * P₁) * P₁ ^ M := by gcongr
          _ = _ := by ring
      refine List.forall_mem_singleton.2 ?_
      show q ≤ (times c).at V
      rw [times_at]
      refine le_of_mul_le_mul_right ?_ P10
      calc q * P₁ ≤ _ := mul_le_mul_of_nonneg_right up P10.le
        _ ≤ (Digits.first places S M (Ns.getD · 0) (P₁ / S) + C * P₁ ^ (M + 1)) * V.number "p" := by rw [add_mul, add_mul]; exact add_le_add grows rest
        _ ≤ c.1 / c.2 * P₁ * V.number "p" := mul_le_mul_of_nonneg_right (there.trans high1) p0
        _ = _ := by ring
  · refine h.part (by simp) (fun V hV => ⟨hV.1, ?_⟩) fun V hV q hq => ?_
    · have p := (RateCalls.in_range (V := V) (range' name' p₂ top .ge)).1 hV.2
      exact (RateCalls.in_range (x := (0, 0)) (y := top) range).2 ⟨by simpa using P20.le.trans p.1, p.2⟩
    · have p := (RateCalls.in_range (V := V) (range' name' p₂ top .ge)).1 hV.2
      have p2 : P₂ ≤ V.number "p" := p.1
      rw [ends] at hq
      have down : (least places S (.name "p") Ns).at V ≤ q := hq _ (List.mem_cons_self ..)
      rw [least_at V hS _ len] at down
      refine List.forall_mem_singleton.2 ?_
      show (times c).at V ≤ q
      rw [times_at]
      refine le_trans ?_ down
      show _ ≤ Digits.first places S M (Ns.getD · 0) (V.number "p" / S)
      by_cases more : V.number "p" ≤ u / b
      · have there := (around_right at2 hS (by positivity) (by exact_mod_cast (div_le_one (by positivity : (0 : ℝ) < 10 ^ p₂.2)).1 (p2.trans (p.2.trans top1'.le))) hM len (V := RateCalls.at_ P₂) (p := .name "p") (by simp [RateCalls.at_, Rate.at, hP₂])).1
        rw [least_at _ hS _ len] at there
        simp only [Rate.at, RateCalls.at_] at there
        have grows := first_rises (c := (Ns.getD · 0)) none hS hM P20.le p2 (p.2.trans_lt top1') ((mul_le_mul_of_nonneg_left more (Nat.cast_nonneg _)).trans Uone)
        have low2 : c.1 / c.2 * P₂ ≤ (low.1 : ℝ) / 10 ^ low.2 := by rw [hP₂, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]; exact_mod_cast low2
        refine le_of_mul_le_mul_right ?_ P20
        calc _ = c.1 / c.2 * P₂ * V.number "p" := by ring
          _ ≤ Digits.first places S M (Ns.getD · 0) (P₂ / S) * V.number "p" := mul_le_mul_of_nonneg_right (low2.trans there) (P20.le.trans p2)
          _ ≤ _ := grows
      · exact over_right hS b0.ne' c0.ne' hM len cover (not_le.1 more).le (p.2.trans last) hus
end Rules
end Adaptive
end LogicalQ
