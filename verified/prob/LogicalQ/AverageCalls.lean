import Mathlib.Data.List.GetD
import LogicalQ.Average
import LogicalQ.DecisionMean
/-!
# The text of an assertion about a mean, for a program with `if`

    theorem CheckRounds (p : ℝ)
    p = 1/100
    { q : Rep3, any state of the code }
    { 2.038 ≤ 𝔼[ rounds ] ≤ 2.039 }
    rounds ← TwoOrThree(q)
      q, a ← Checks(q)
      q, b ← Checks(q)
      if a ≠ b {
        q, c ← Checks(q)
      }
      rounds counts the calls of Checks
      Checks(q) : (q, s) ⊨ Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1}
    FlipResults(p)

The program calls one other program again and again, and what comes next depends on the results.  `AverageCalls` is this text as a tree.  `AverageCalls.Holds` is what it means, and
`AverageCalls.text` prints it.  Lean compares the printed text with the one that people get.  `AverageCalls.fact` and `AverageCalls.line` do the same for a line of the derivation.
The part *What has to be read* is short, the rest is proved.
-/
namespace LogicalQ
open Noise (Sign Rate Values Model Data Straight Deciding Start allOps xorOf)
open ScalerCore.Clifford (Op Product)
variable {m n : ℕ}

/-! ## What has to be read -/

/-- **What a program calls.**  It is always the same program, and each call has a name for its results. -/
inductive Calls
  /-- no call any more.  `u ← c` or `u ← 0`: what the program returns here, if the assertion is about it -/
  | done (gives : Option (String × String) := none)
  /-- `q, a ← Checks(q)`, and then the rest -/
  | call (a : String) (next : Calls)
  /-- `if a ≠ b { yes } else { no }`, and without `b` it is `if a ≠ 0 { yes } else { no }` -/
  | differ (a : String) (b : Option String) (yes no : Calls)

/-- An assertion about the mean of a counter, for a program that calls another one, beside noise. -/
structure AverageCalls (m n : ℕ) where
  name : String
  numbers : List String := []
  range : List (List Rate) := []
  /-- `𝔼[ rounds ] = q`, `≤ q`, `≥ q` -/
  ends : List (Sign × Rate)
  counter : String := "rounds"
  /-- the name of the program, and the program with its counter -/
  calls : String
  program : Counted n
  /-- the program that it calls: its name, what it does, and what it promises.  A block goes in, and the same block comes out, with the results -/
  round : String
  body : Program m
  spec : List (Term × Term)
  tree : Calls
  noise : Model
  data : Data := ⟨[], []⟩
  /-- the first call beside the noise, the second one, and so on -/
  turns : List Straight

/-- **Only operations have noise**: there is none at marks, which no program has, and none on a qubit that rests.  Then the time steps don't count, and the text need not say them. -/
def Noise.Model.atOperations (M : Model) : Bool := M.rules.all fun r => match r.spot with
  | .op _ => true
  | _ => r.happens.isEmpty

/-- The same operation on other qubits -/
def Noise.onto (f : ℕ → ℕ) : Op → Op
  | .gate1 g q => .gate1 g (f q)
  | .gate2 g a b => .gate2 g (f a) (f b)
  | .spp d P => .spp d (on P)
  | .measure b P => .measure b (on P)
  | .reset a => .reset { a with qubit := f a.qubit }
  | .feedback k P => .feedback k (on P)
  | .observable j ks P => .observable j ks (on P)
  | .error P => .error (on P)
  | o => o
where on (P : Product) : Product := P.map fun a => { a with qubit := f a.qubit }

namespace AverageCalls
variable (e : AverageCalls m n)

/-- The names of the block and of the results in the program that is called -/
def block : String := (port e.body.inputs 0).name
def results : String := (port e.body.outputs 1).name

/-- **One call alone**, as in `Experiment.lean`.  From there are the names, what is known at the beginning, the sets of the noise, and what a call does. -/
def one : Experiment m where
  name := e.name
  numbers := e.numbers
  range := e.range
  input := []
  event := .equal (.const true) (.const true)
  ends := e.ends
  runs := [{ calls := [{ returns := [⟨e.block, none⟩, ⟨e.results, none⟩], calls := e.round, takes := [e.block], program := e.body }] }]
  noise := e.noise
  data := e.data
  resting := List.range m
  circuit := []
  reads := .output 1

/-- The qubits of the block.  All others are new ones in each call. -/
def own : List ℕ := (port e.body.inputs 0).qubits.map (·.val)
/-- The qubit `q` of the program that is called, in the call number `r` -/
def place (r q : ℕ) : ℕ := if q ∈ e.own then q else q + r * (m - e.own.length)

/-- What a call does -/
def ops : List Op := joined ((e.one.course.map fun w => w.done.flatMap (·.steps.flatten)).getD [])
/-- How many measurements a call has, and for each bit of its results the measurements that it is the XOR of -/
def reads : Option (ℕ × List (List ℕ)) := do
  let w ← e.one.course
  let bits ← (← w.bits e.results).mapM fun | .sum k => some (Experiment.ones k w.size) | _ => none
  return (w.size, bits)

/-- **It is a call**: the same operations, where the qubits outside the block are new.  Each operation has its noise, and the call counts 1. -/
def isCall (r : ℕ) (a : Straight) : Bool :=
  sameOps n (e.ops.map (Noise.onto (e.place r))) (allOps a.does) && Experiment.plain (Noise.clean a.circuit) && a.adds = 1
/-- **All of them are calls**, the block stays where it is, and each name has one meaning.  Only operations have noise, and the model has all its sets. -/
def right : Bool :=
  e.body.inputs.length = 1 && e.body.outputs.length = 2 && (port e.body.outputs 0).qubits = (port e.body.inputs 0).qubits && e.own = List.range e.own.length &&
    e.one.named && e.one.complete && e.noise.atOperations && e.turns.zipIdx.all fun x => e.isCall x.2 x.1

/-- `a ≠ b` for the calls number `i` and `j`: one of the bits is not the same.  `a ≠ 0`: one of the bits is 1.  Before the first call there are `z` values, and `reads` is that of `reads`. -/
def differ (z : ℕ) (reads : ℕ × List (List ℕ)) (i : ℕ) (j : Option ℕ) (r : ℕ → Bool) : Bool :=
  let bit (k : ℕ) (x : List ℕ) : Bool := xorOf (x.map (z + k * reads.1 + ·)) r
  reads.2.any fun x => bit i x ^^ j.elim false (bit · x)

/-- **The program beside the noise.**  `names` are those of the results so far, and `before` are the calls since the last decision. -/
def runFrom (z : ℕ) (reads : ℕ × List (List ℕ)) : Calls → (names : List String) → (before : Option Straight) → Option Deciding
  | .done _, _, before => some (.ends (before.getD { is := rfl }))
  | .call a next, names, before => if a ∈ e.block :: e.counter :: names then none else
      e.turns[names.length]?.bind fun x => runFrom z reads next (names ++ [a]) (some (before.elim x (·.then x)))
  | .differ a b yes no, names, before => (names.idxOf? a).bind fun i => (b.elim (some none) fun b => (names.idxOf? b).map some).bind fun j =>
      (runFrom z reads yes names none).bind fun yes => (runFrom z reads no names none).map fun no => .decide (before.getD { is := rfl }) (differ z reads i j) yes no
def run (z : ℕ) : Option Deciding := e.reads.bind fun x => e.runFrom z x e.tree [] none

/-- The parameters have values in their range, and the names of the noise model stand for these sets. -/
def InRange (V : Values) : Prop := e.data.Fits V ∧ e.one.InRange V

/-- **What the assertion means.**  The program is these calls, and what it calls keeps its promises.  The noise model allows all values of the parameters in the range.  For all of them, and for every
state in which the checks of the block are 1, the mean of the counter is as the text says. -/
def Holds : Prop := e.right = true ∧ e.body.Meets e.spec ∧ (∀ V, e.InRange V → e.noise.InRange V) ∧ e.ends ≠ [] ∧
  ∃ start R, e.one.start [] = some start ∧ e.run start.length = some R ∧ ∀ b ∈ e.ends, e.program.Mean ⟨e.noise, List.range n, n, start⟩ R e.InRange b.1 b.2.at

/-! ## The text -/

/-- `a ≠ b`, or `a = b` -/
def compared (a : String) (sign : String) (b : Option String) : String := s!"{a} {sign} {b.getD "0"}"
/-- Is there a call, or a result? -/
def _root_.LogicalQ.Calls.any : Calls → Bool
  | .done gives => gives.isSome
  | .call .. => true
  | .differ _ _ yes no => yes.any || no.any
/-- Is there a decision without a call? -/
def _root_.LogicalQ.Calls.none : Calls → Bool
  | .done _ => false
  | .call _ next => next.none
  | .differ _ _ yes no => !(yes.any || no.any) || yes.none || no.none

/-- **The calls.**  A decision without a call after it has `…`. -/
def lines : Calls → List String
  | .done none => []
  | .done (some x) => [s!"{x.1} ← {x.2}"]
  | .call a next => s!"{e.block}, {a} ← {e.round}({e.block})" :: lines next
  | .differ a b yes no =>
    let inside (x : Calls) (l : List String) := if x.any then l.map ("  " ++ ·) else ["  …"]
    if yes.any || no.any then s!"if {compared a "≠" b} \{" :: inside yes (lines yes) ++ (if no.any then "} else {" :: inside no (lines no) else []) ++ ["}"]
    else [s!"if {compared a "≠" b} \{ … }"]

/-- `S[i](q) ↦ (−1)^s[i] | i ∈ {0..5}`, if the last lines of a specification differ only in this number -/
def ranged (l : List String) : List String :=
  let from' (j : ℕ) : Bool := let one := l.getD j ""
    j + 1 < l.length && one.replace "[0]" "[1]" ≠ one && (l.drop j).zipIdx.all fun x => one.replace "[0]" s!"[{x.2}]" = x.1
  match (List.range l.length).find? from' with
  | some j => l.take j ++ [s!"{(l.getD j "").replace "[0]" "[i]"} | {Event.over "i" 0 (l.length - 1 - j)}"]
  | none => l

/-- `𝔼[ rounds ]` -/
def asks : String := s!"𝔼[ {e.counter} ]"

/-- **The assertion that people read.**  The first two lines are the name with the parameters, and their range. -/
def text : List String := e.one.text.take 2 ++ [s!"\{ {comma (e.one.inputs.map Experiment.kind)}, any state of the code }", "{ " ++ Experiment.endsOf e.asks e.ends ++ " }", s!"{e.counter} ← {e.calls}({e.block})"] ++ (e.lines e.tree).map ("  " ++ ·) ++
  [s!"  {e.counter} counts the calls of {e.round}{if e.tree.none then ", and … has none" else ""}",
    s!"  {e.round}({e.block}) : ({e.block}, {e.results}) ⊨ {comma (ranged (e.body.says e.spec))}", e.one.noiseText] ++ e.one.sets

/-! ## The lines of the derivation -/

/-- A line of the derivation. -/
inductive Fact
  /-- `ℙ[ a ≠ b ∧ b ≠ c ]`: how often a run takes the way number `k` after a decision -/
  | way (k : ℕ) (ends : List (Sign × Rate))
  /-- `𝔼[ rounds ] = 2 + ℙ[ a ≠ b ] + ℙ[ a ≠ b ∧ b ≠ c ]`: how many calls come first, and those on each way as often as a run takes it -/
  | split
  /-- the mean -/
  | mean (ends : List (Sign × Rate))

/-- **The ways after the decisions**: what the results are then.  They have the order of `Deciding.visits`. -/
def ways : Calls → List (List String)
  | .done _ => []
  | .call _ next => ways next
  | .differ a b yes no =>
    let way (sign : String) (after : List (List String)) := [compared a sign b] :: after.map (compared a sign b :: ·)
    way "≠" (ways yes) ++ way "=" (ways no)
/-- `ℙ[ a ≠ b ∧ b ≠ c ]` -/
def often (x : List String) : String := s!"ℙ[ {" ∧ ".intercalate x} ]"

/-- **A line of the derivation**, for the program `R` beside its noise.  A way without a call is not in the sum. -/
def line (R : Deciding) : Fact → String
  | .way k ends => Experiment.endsOf (((ways e.tree)[k]?.map often).getD "?") ends
  | .split =>
    let sum := ((ways e.tree).zip R.visits).filterMap fun x => match x.2.2.2 with
      | 0 => none
      | 1 => some (often x.1)
      | k => some s!"{k}·{often x.1}"
    if (ways e.tree).length = R.visits.length then s!"{e.asks} = {" + ".intercalate (toString R.begins :: sum)}" else "?"
  | .mean ends => Experiment.endsOf e.asks ends

/-- `ℙ[ the results are so that a run takes this way ]`: in the circuit of all calls before it, which has no decisions -/
noncomputable def chance (start : Start) (V : Values) (ψ : ScalerCore.Clifford.State) (x : Straight × ((ℕ → Bool) → Bool) × ℕ) : ℝ :=
  (Deciding.ends x.1.tick).chance e.noise V (List.range n) n start ψ [] fun r _ => x.2.1 r = true
/-- The mean of the counter -/
noncomputable def mean (start : Start) (V : Values) (ψ : ScalerCore.Clifford.State) (R : Deciding) : ℝ := R.expect e.noise V (List.range n) n start ψ R.counter

/-- **What a line of the derivation means**, for the program `R` beside its noise -/
def fact (R : Deciding) (start : Start) (V : Values) : Fact → Prop
  | .way k ends => ∃ x, R.visits[k]? = some x ∧ ∀ ψ, start.Of n ψ → ∀ b ∈ ends, b.1.Holds (e.chance start V ψ x) (b.2.at V)
  | .split => ∀ ψ, start.Of n ψ → e.mean start V ψ R = R.begins + (R.visits.map fun x => (x.2.2 : ℝ) * e.chance start V ψ x).sum
  | .mean ends => ∀ ψ, start.Of n ψ → ∀ b ∈ ends, b.1.Holds (e.mean start V ψ R) (b.2.at V)

/-! ## The same as a plan, whose conditions the kernel can compare -/

section
open LerProof (Factors.Test)
open Noise (allFor holdsFor)

theorem getD_rows {α β : Type} (l : List α) (f : ℕ → α → β) (d : β) (d' : α) {k i x : ℕ} (hi : i < k) (hx : x < l.length) :
    ((List.range k).flatMap fun r => l.map (f r)).getD (l.length * i + x) d = f i (l.getD x d') := by
  have len (k : ℕ) : ((List.range k).flatMap fun r => l.map (f r)).length = l.length * k := by
    induction k with
    | zero => simp
    | succ k ih => rw [List.range_succ, List.flatMap_append, List.length_append, ih]; simp [Nat.mul_succ]
  induction k with
  | zero => omega
  | succ k ih =>
    rw [List.range_succ, List.flatMap_append]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | rfl
    · have : l.length * i + x < l.length * k := lt_of_lt_of_le (by rw [Nat.mul_succ]; omega) (Nat.mul_le_mul_left l.length (Nat.succ_le_of_lt h))
      rw [List.getD_append _ _ _ _ (by rw [len]; exact this)]
      exact ih h
    · rw [List.getD_append_right _ _ _ _ (by rw [len]; omega), len, Nat.add_sub_cancel_left]
      simp [List.getD_eq_getElem?_getD, hx]

theorem any_range {α : Type} (l : List α) (d : α) (f : α → Bool) : l.any f = (List.range l.length).any fun x => f (l.getD x d) := by
  rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  constructor
  · rintro ⟨a, ha, h⟩
    obtain ⟨x, hx, rfl⟩ := List.getElem_of_mem ha
    exact ⟨x, List.mem_range.2 hx, by simpa [List.getD_eq_getElem?_getD, hx] using h⟩
  · rintro ⟨x, hx, h⟩
    have hx := List.mem_range.1 hx
    exact ⟨l[x], List.getElem_mem hx, by simpa [List.getD_eq_getElem?_getD, hx] using h⟩

/-- The bits of the first `k` calls.  If each call has `w` bits, the bit `x` of the call `r` is number `w * r + x`. -/
def bits (z : ℕ) (reads : ℕ × List (List ℕ)) (k : ℕ) : List (List ℕ) := (List.range k).flatMap fun r => reads.2.map fun x => x.map (z + r * reads.1 + ·)
/-- `a ≠ b`, or `a ≠ 0`, with the numbers of these bits -/
def test (w i : ℕ) (j : Option ℕ) : Factors.Test := .not (Noise.Conditions.every ((List.range w).map fun x => .not (.bit (match j with
  | some j => [w * i + x, w * j + x]
  | none => [w * i + x]))))

theorem test_holds {z : ℕ} {reads : ℕ × List (List ℕ)} {k i : ℕ} {j : Option ℕ} (hi : i < k) (hj : ∀ j' ∈ j, j' < k) (r : ℕ → Bool) :
    allFor (bits z reads k) [test reads.2.length i j] r = differ z reads i j r := by
  have bit {i x : ℕ} (hi : i < k) (hx : x < reads.2.length) :
      xorOf ((bits z reads k).getD (reads.2.length * i + x) []) r = xorOf ((reads.2.getD x []).map (z + i * reads.1 + ·)) r := by
    rw [bits, getD_rows reads.2 (fun r x => x.map (z + r * reads.1 + ·)) [] [] hi hx]
  unfold allFor test differ
  rw [any_range reads.2 [], List.all_cons, List.all_nil, Bool.and_true, holdsFor, Noise.Conditions.every_holds, List.all_map, List.not_all_eq_any_not, Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  refine exists_congr fun x => and_congr_right fun hx => ?_
  have hx := List.mem_range.1 hx
  refine (congrArg (· = true) ?_).to_iff
  simp only [Function.comp, holdsFor, Bool.not_not]
  cases j with
  | none => simp only [xorOf, List.foldr_cons, List.foldr_nil, Bool.xor_false, Option.elim_none]; exact bit hi hx
  | some j => simp only [xorOf, List.foldr_cons, List.foldr_nil, Bool.xor_false, Option.elim_some]; exact congrArg₂ _ (bit hi hx) (bit (hj j rfl) hx)

/-- `runFrom` as a plan, if each decision is about the first `k` calls.  Each call has `w` bits. -/
def planFrom (w k : ℕ) : Calls → List String → Option Straight → Option Plan
  | .done _, _, before => some (.ends (before.getD { is := rfl }))
  | .call a next, names, before => if a ∈ e.block :: e.counter :: names then none else
      e.turns[names.length]?.bind fun x => planFrom w k next (names ++ [a]) (some (before.elim x (·.then x)))
  | .differ a b yes no, names, before => (names.idxOf? a).bind fun i => (b.elim (some none) fun b => (names.idxOf? b).map some).bind fun j =>
      if i < k ∧ ∀ j' ∈ j, j' < k then (planFrom w k yes names none).bind fun yes => (planFrom w k no names none).map fun no => .decide (before.getD { is := rfl }) [test w i j] yes no else none

theorem planFrom_run {z k : ℕ} {reads : ℕ × List (List ℕ)} : ∀ {t : Calls} {names : List String} {before : Option Straight} {P : Plan}, e.planFrom reads.2.length k t names before = some P →
    e.runFrom z reads t names before = some (P.run (bits z reads k))
  | .done _, _, _, _, h => by obtain rfl := Option.some.inj h; rfl
  | .call a next, names, before, P, h => by
    unfold planFrom at h; unfold runFrom
    split_ifs at h ⊢
    obtain ⟨x, hx, h⟩ := Option.bind_eq_some_iff.1 h
    exact Option.bind_eq_some_iff.2 ⟨x, hx, planFrom_run h⟩
  | .differ a b yes no, names, before, P, h => by
    unfold planFrom at h; unfold runFrom
    obtain ⟨i, hi, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨j, hj, h⟩ := Option.bind_eq_some_iff.1 h
    split_ifs at h with small
    obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨n', hn, rfl⟩ := Option.map_eq_some_iff.1 h
    refine Option.bind_eq_some_iff.2 ⟨i, hi, Option.bind_eq_some_iff.2 ⟨j, hj, Option.bind_eq_some_iff.2 ⟨_, planFrom_run hy, ?_⟩⟩⟩
    rw [planFrom_run hn, Option.map_some, Plan.run]
    congr 2
    exact (funext fun r => test_holds small.1 small.2 r).symm

/-- **From the last line to the assertion.**  `P` is the program as a plan, about the bits `B`. -/
theorem holds (right : e.right = true) (meets : e.body.Meets e.spec) (allows : ∀ V, e.InRange V → e.noise.InRange V) (some' : e.ends ≠ []) {start : Start} (begins : e.one.start [] = some start)
    {reads : ℕ × List (List ℕ)} (gives : e.reads = some reads) {k : ℕ} {P : Plan} (plan : e.planFrom reads.2.length k e.tree [] none = some P) {B : List (List ℕ)} (table : bits start.length reads k = B)
    (is : e.program.Runs start.length (P.run B)) (last : ∀ V, e.InRange V → e.fact (P.run B) start V (.mean e.ends)) : e.Holds :=
  ⟨right, meets, allows, some', start, P.run B, begins, by rw [run, gives, Option.bind_some, e.planFrom_run plan, table], fun b hb => ⟨rfl, rfl, is, fun V _ hV ψ hψ => last V hV ψ hψ b hb⟩⟩
end

/-! ## The rules -/
section
variable {e} {R : Deciding} {start : Start} {V : Values} {x : Straight × ((ℕ → Bool) → Bool) × ℕ} {k : ℕ} {ends : List (Sign × Rate)}

/-- **H-sum**, from the sum over the errors of the calls before a decision. -/
theorem H_way (is : R.visits[k]? = some x) {φ : (ℕ → Bool) → List Bool → Prop} (same : ∀ r v, φ r v ↔ x.2.1 r = true)
    (h : ∀ b ∈ ends, e.noise.Ends (List.range n) n start x.1.tick.given x.1.tick.circuit V [] φ b.1 (b.2.at V)) : e.fact R start V (.way k ends) := by
  refine ⟨x, is, fun ψ hψ b hb => ?_⟩
  obtain ⟨c, hc, -, h⟩ := h b hb
  obtain rfl := Option.some.inj ((x.1.tick.is).symm.trans hc)
  obtain rfl : φ = fun r _ => x.2.1 r = true := by funext r v; exact propext (same r v)
  rw [chance, Deciding.chance_ends (by simp) _ []]
  exact h ψ hψ []

/-- **H-sum**, from two numbers of the kernel -/
theorem H_way_between {low high : Rate} (is : R.visits[k]? = some x) (h : ∀ ψ, start.Of n ψ → low.at V ≤ e.chance start V ψ x ∧ e.chance start V ψ x ≤ high.at V) :
    e.fact R start V (.way k [(.ge, low), (.le, high)]) :=
  ⟨x, is, fun ψ hψ => List.forall_mem_cons.2 ⟨(h ψ hψ).1, List.forall_mem_cons.2 ⟨(h ψ hψ).2, List.forall_mem_nil _⟩⟩⟩

/-- What a line about a way says -/
theorem between {low high : Rate} (line : e.fact R start V (.way k [(.ge, low), (.le, high)])) (is : R.visits[k]? = some x) {ψ : ScalerCore.Clifford.State} (hψ : start.Of n ψ) :
    low.at V ≤ e.chance start V ψ x ∧ e.chance start V ψ x ≤ high.at V := by
  obtain ⟨y, hy, h⟩ := line
  obtain rfl := Option.some.inj (is.symm.trans hy)
  exact ⟨(h ψ hψ (.ge, low) (by simp) : _ ≥ _), h ψ hψ (.le, high) (by simp)⟩
theorem equal {q : Rate} (line : e.fact R start V (.way k [(.eq, q)])) (is : R.visits[k]? = some x) {ψ : ScalerCore.Clifford.State} (hψ : start.Of n ψ) :
    q.at V ≤ e.chance start V ψ x ∧ e.chance start V ψ x ≤ q.at V := by
  obtain ⟨y, hy, h⟩ := line
  obtain rfl := Option.some.inj (is.symm.trans hy)
  have h : e.chance start V ψ x = q.at V := h ψ hψ _ (List.mem_singleton_self _)
  exact ⟨h.ge, h.le⟩

/-- **H-calls**: the calls that are always there, and each other one as often as a run comes to it. -/
theorem H_calls (fine : R.Right n { recs := start.length }) : e.fact R start V .split := fun _ hψ => Deciding.H_visits fine hψ.1

theorem sum_between {α : Type} {l : List (α × ℕ)} {g : α × ℕ → ℝ} {qs : List (ℝ × ℝ)} (h : List.Forall₂ (fun x q => x.2 = 0 ∨ q.1 ≤ g x ∧ g x ≤ q.2) l qs) :
    (List.zipWith (fun x q => (x.2 : ℝ) * q.1) l qs).sum ≤ (l.map fun x => (x.2 : ℝ) * g x).sum ∧ (l.map fun x => (x.2 : ℝ) * g x).sum ≤ (List.zipWith (fun x q => (x.2 : ℝ) * q.2) l qs).sum := by
  induction h with
  | nil => simp
  | cons one _ ih =>
    simp only [List.zipWith_cons_cons, List.sum_cons, List.map_cons]
    rcases one with zero | ⟨h1, h2⟩
    · simpa [zero] using ih
    · exact ⟨add_le_add (mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg _)) ih.1, add_le_add (mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _)) ih.2⟩

/-- **H-mean**: with ends for each way with a call there are ends for the mean, the sums of all lower ends and of all upper ones. -/
theorem H_mean (split : e.fact R start V .split) {qs : List (ℝ × ℝ)}
    (ways : ∀ ψ, start.Of n ψ → List.Forall₂ (fun x q => x.2.2 = 0 ∨ q.1 ≤ e.chance start V ψ x ∧ e.chance start V ψ x ≤ q.2) R.visits qs)
    (value : ∀ b ∈ ends, b.1.Holds (R.begins + (List.zipWith (fun x q => (x.2.2 : ℝ) * q.1) R.visits qs).sum) (b.2.at V) ∧
      b.1.Holds (R.begins + (List.zipWith (fun x q => (x.2.2 : ℝ) * q.2) R.visits qs).sum) (b.2.at V)) : e.fact R start V (.mean ends) := fun ψ hψ b hb => by
  obtain ⟨low, high⟩ := value b hb
  rw [split ψ hψ]
  have between := sum_between (l := R.visits.map fun x => ((x.1, x.2.1), x.2.2)) (g := fun x => e.chance start V ψ (x.1.1, x.1.2, x.2)) (qs := qs) (by
    rw [List.forall₂_map_left_iff]
    exact ways ψ hψ)
  simp only [List.map_map, List.zipWith_map_left, Function.comp_def] at between
  obtain ⟨s, q⟩ := b
  cases s <;> simp only [Sign.Holds] at low high ⊢ <;> linarith [between.1, between.2]

/-! ### For a program as a plan -/
variable {P : Plan} {B : List (List ℕ)}

/-- **H-sum**, from two numbers `a` and `b` of the kernel, which can have more digits than the text -/
theorem H_way_plan {c : Straight} {tests : List LerProof.Factors.Test} {m : ℕ} {low high : Rate} {a b : ℚ} (is : P.visits[k]? = some (c, tests, m)) (least : low.at V ≤ (a : ℝ)) (most : (b : ℝ) ≤ high.at V)
    (h : ∀ ψ, start.Of n ψ → (a : ℝ) ≤ (Deciding.ends c.tick).chance e.noise V (List.range n) n start ψ [] (fun r _ => Noise.allFor B tests r = true) ∧
      (Deciding.ends c.tick).chance e.noise V (List.range n) n start ψ [] (fun r _ => Noise.allFor B tests r = true) ≤ (b : ℝ)) :
    e.fact (P.run B) start V (.way k [(.ge, low), (.le, high)]) :=
  H_way_between (x := (c, Noise.allFor B tests, m)) (by rw [Plan.visits_run, List.getElem?_map, is]; rfl) fun ψ hψ => ⟨least.trans (h ψ hψ).1, (h ψ hψ).2.trans most⟩

/-- **H-mean**: `first` is the number of calls that are always there, and `counts` are those on each way. -/
theorem H_mean_plan (split : e.fact (P.run B) start V .split) {first : ℕ} {counts : List ℕ} (begins : P.begins = first) (is : P.visits.map (·.2.2) = counts) {qs : List (ℝ × ℝ)}
    (ways : ∀ ψ, start.Of n ψ → List.Forall₂ (fun x q => x.2.2 = 0 ∨ q.1 ≤ e.chance start V ψ x ∧ e.chance start V ψ x ≤ q.2) (P.run B).visits qs)
    (value : ∀ b ∈ ends, b.1.Holds (first + (List.zipWith (fun (k : ℕ) q => (k : ℝ) * q.1) counts qs).sum) (b.2.at V) ∧
      b.1.Holds (first + (List.zipWith (fun (k : ℕ) q => (k : ℝ) * q.2) counts qs).sum) (b.2.at V)) : e.fact (P.run B) start V (.mean ends) := by
  subst begins is
  refine H_mean split ways fun b hb => ?_
  have := value b hb
  simp only [List.zipWith_map_left] at this
  simpa only [Plan.begins_run, Plan.visits_run, List.zipWith_map_left] using this
end
end AverageCalls
end LogicalQ
