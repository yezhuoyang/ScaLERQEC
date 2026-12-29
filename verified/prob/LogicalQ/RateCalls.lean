import LogicalQ.AverageCalls
import LogicalQ.DecisionRates
/-!
# The text of an assertion about a logical error rate, for a program with `if`

    theorem StrongRate (p : ℝ) (x : 𝔹)
    p = 0.001
    { q : Color(3), Z̄(q) = (−1)^x }
    { 0.001662 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.001663 }
    (q, u ← AdaptiveStrong(q)) ∥ CatGates(p, data)
      q, a ← ShorRound(q)
      q, b ← ShorRound(q)
      if a ≠ b {
        q, c ← ShorRound(q)
        u ← c
      } else {
        u ← b
      }
      ShorRound(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..5}
      data ≔ {q[i] | i ∈ {0..6}}
    (q, s ← Checks(q)) ∥ nothing
      Checks(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..5}
    f ← Lookup(u[3..5])
    g ← Lookup(u[3..5] ⊕ s[3..5])

The first program calls one other program again and again, as in `AverageCalls.lean`.  At each end of it stands which results it returns.  Then the checks are measured once without noise, and a decoder answers.
The part *What has to be read* is short, the rest is proved.
-/
namespace LogicalQ
open Noise (Sign Rate Values Model Data Straight Deciding Start allOps xorOf)
open ScalerCore.Clifford (Op Product)
open LerProof (Factors.Test)
variable {m k n : ℕ}

/-! ## What has to be read -/

/-- `g ← Lookup(u[3..5] ⊕ s[3..5])`: the name of the answer, and what the decoder gets -/
structure Decoded where
  name : String
  takes : List String
  first : ℕ
  last : ℕ
/-- What the decoder gets, as a number.  `bits` gives the bits with a name. -/
def Decoded.word (d : Decoded) (bits : String → List Bool) : ℕ :=
  Nat.ofBits (n := d.last + 1 - d.first) fun i => (d.takes.map fun x => (bits x).getD (d.first + i) false).foldr xor false
def Decoded.text (d : Decoded) (decoder : String) : String := s!"{d.name} ← {decoder}({" ⊕ ".intercalate (d.takes.map (s!"{·}[{d.first}..{d.last}]"))})"

/-- An assertion about an error rate, for a program that calls another one, then a last program without noise, and a decoder -/
structure RateCalls (m k n : ℕ) extends AverageCalls m n where
  /-- the bits that the program returns: their name, and what they are in its text -/
  gives : String
  returned : List Cond
  /-- the last program: its name, that of its results, what it does, and what it promises.  `placed` is the same on the qubits of the block, and `ending` stands beside the noise. -/
  after : String
  left : String
  check : Program k
  checkSpec : List (Term × Term)
  placed : Circuit n
  ending : Straight
  /-- the bit `x` that is not known -/
  bit : String
  /-- `Z̄(q) = (−1)^x` -/
  input : Input
  decoded : String
  decoder : DecoderProof.IR.Tabled
  answers : List Decoded
  /-- the event `A ≠ B` in the final state, where `q` is the first name, `x` the second one, and then the answers follow -/
  event : Term × Term

namespace RateCalls
variable (e : RateCalls m k n)

/-- **The last call alone**, as in `Experiment.lean`.  From there are the names, and what is known at the beginning. -/
def alone : Experiment k where
  name := e.name
  numbers := e.numbers
  bits := [e.bit]
  range := e.range
  input := [e.input]
  event := .equal (.const true) (.const true)
  ends := e.ends
  runs := [{ calls := [{ returns := [⟨e.block, none⟩, ⟨e.left, none⟩], calls := e.after, takes := [e.block], program := e.check }] }]
  noise := e.noise
  data := e.data
  resting := List.range k
  circuit := []
  reads := .output 1
/-- What it does, and the measurements that its results are the XOR of -/
def checkOps : List Op := joined ((e.alone.course.map fun w => w.done.flatMap (·.steps.flatten)).getD [])
def checkReads : Option (List (List ℕ)) := do
  let w ← e.alone.course
  (← w.bits e.left).mapM fun | .sum k => some (Experiment.ones k w.size) | _ => none

/-- The names in the event: the block, the unknown bit, and the answers -/
def ports : List (Port k) := { port e.check.outputs 0 with name := e.block } :: (e.bit :: e.answers.map (·.name)).zipIdx.map fun x => { name := x.1, bits := [.sum (2 ^ x.2)] }
def differ : Option Compared := compared e.ports e.event.1 e.event.2

/-- **The parts belong together.**  The last program has the same operations here, and each one stands there without noise.  No name is for two things. -/
def fits : Bool :=
  e.right && e.check.inputs.length = 1 && e.check.outputs.length = 2 && (port e.check.outputs 0).qubits = (port e.check.inputs 0).qubits && ((port e.check.inputs 0).qubits.map (·.val)) = e.own &&
    (port e.check.inputs 0).code = (port e.body.inputs 0).code &&
    sameOps n e.checkOps (allOps e.ending.does) && (e.ending.circuit.all fun | .line l => Experiment.isIdeal l | _ => false) && e.alone.named && decide (e.block :: e.gives :: e.left :: e.bit :: e.answers.map (·.name)).Nodup

/-- **What the program returns**, and then the last one, for the results `r`: at the end `u ← c` these are the results of the call `c`, and `u ← 0` are zeros. -/
def returns (z : ℕ) (reads : ℕ × List (List ℕ)) (last : List (List ℕ)) : Calls → List String → (ℕ → Bool) → List Bool
  | .done what, names, r => (match what with
      | some (_, "0") => reads.2.map fun _ => false
      | some (_, c) => reads.2.map fun x => xorOf (x.map (z + (names.idxOf c) * reads.1 + ·)) r
      | none => []) ++ last.map fun x => xorOf (x.map (z + names.length * reads.1 + ·)) r
  | .call a next, names, r => returns z reads last next (names ++ [a]) r
  | .differ a b yes no, names, r => if AverageCalls.differ z reads (names.idxOf a) (b.map (names.idxOf ·)) r then returns z reads last yes names r else returns z reads last no names r

/-- **The event** for one course of events: `v` says whether the operator of the comparison is −1 in the final state, and `b` is what the two programs return, `size` bits of the first one.  Without an answer it counts, too. -/
def Happens (answers : List Decoded) (decoder : ℕ → Option ℕ) (gives left : String) (size : ℕ) (c : Compared) (x : Bool) (b v : List Bool) : Prop :=
  let bits y := if y = gives then b.take size else if y = left then b.drop size else []
  match answers.mapM fun d => decoder (d.word bits) with
  | some l => (((Experiment.ones c.sum (answers.length + 1)).map fun i => (x :: l.map (·.testBit 0)).getD i false).foldr xor (v.getD 0 false) ^^ c.sign) = true
  | none => True

/-- What follows `a`, wherever the program ends -/
def _root_.LogicalQ.Noise.Deciding.followed (a : Straight) : Deciding → Deciding
  | .ends b => .ends (b.then a)
  | .decide b f yes no => .decide b f (yes.followed a) (no.followed a)

/-- The parts of an assertion that are calculated from its text: what the results are the XOR of, the comparison, what is known at the beginning, and the program beside its noise -/
structure Parts (e : RateCalls m k n) (z : ℕ) (reads : ℕ × List (List ℕ)) (last : List (List ℕ)) (c : Compared) (start : Bool → Start) (R : Deciding) : Prop where
  reads : e.reads = some reads
  last : e.checkReads = some last
  differ : e.differ = some c
  start : ∀ x, e.alone.start [x] = some (start x) ∧ (start x).length = z
  run : (e.run z).map (·.followed e.ending) = some R
/-- The event for the results `r` -/
def Fails (reads : ℕ × List (List ℕ)) (last : List (List ℕ)) (c : Compared) (z : ℕ) (x : Bool) (r : ℕ → Bool) (v : List Bool) : Prop :=
  Happens e.answers e.decoder.decoder e.gives e.left reads.2.length c x (returns z reads last e.tree [] r) v

/-- **What the assertion means.**  The program and the last one keep their promises and do what the text says.  For all values in the range, for both values of `x`, and for every state with these checks and this
value of `Z̄(q)`, the probability of the event is as the text says. -/
def Holds : Prop := e.fits = true ∧ e.body.Meets e.spec ∧ e.check.Meets e.checkSpec ∧ (∀ V, e.InRange V → e.noise.InRange V) ∧ e.ends ≠ [] ∧
  ∃ z reads last c start R, e.Parts z reads last c start R ∧
    (∃ o, (e.program.seq (.run e.placed)).returns z (e.returned ++ (port e.check.outputs 1).bits.map (·.later (Circuit.size e.program.plain))) = some o ∧ ∀ r, o r = returns z reads last e.tree [] r) ∧
    (e.program.seq (.run e.placed)).Runs z R ∧
    ∀ V, e.InRange V → ∀ x ψ, (start x).Of n ψ → ∀ b ∈ e.ends, b.1.Holds (R.chance e.noise V (List.range n) n (start x) ψ [c.operator] (e.Fails reads last c z x)) (b.2.at V)

/-! ## The text -/

/-- `Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)` -/
def eventText : String := ((Event.differ e.event.1 e.event.2).text e.ports).text
def asksRate : String := s!"ℙ[ {e.eventText} ]"
/-- `Checks(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), …` -/
def promise (name block results : String) (flows : List String) : String := s!"  {name}({block}) : ({block}, {results}) ⊨ {comma (AverageCalls.ranged flows)}"

/-- **Ends about all `p`**, where the upper one is the lower one and a rest: `L(p) ≤ ℙ[ … ] ≤ L(p) + C·p⁹`, and what `L(p)` is -/
def curved (asks : String) : List (Sign × Rate) → Option (String × String)
  | [(.ge, a), (.le, .add b rest)] =>
    let L := s!"L({comma e.numbers})"
    if a = b then some (s!"{L} ≤ {asks} ≤ {L} + {rest.text}", s!"{L} = {a.text}") else none
  | _ => none
/-- Both ends: `{ 0.1 ≤ ℙ[ … ] ≤ 0.2 }`, or those of `curved` -/
def endsText : List String := match e.curved e.asksRate e.ends with
  | some (both, what) => ["{ " ++ both ++ " }", "  " ++ what]
  | none => ["{ " ++ Experiment.endsOf e.asksRate e.ends ++ " }"]

/-- **The assertion that people read** -/
def text : List String := e.alone.text.take 3 ++ e.endsText ++ [s!"({e.block}, {e.gives} ← {e.calls}({e.block})) ∥ {e.one.noiseText}"] ++ (e.lines e.tree).map ("  " ++ ·) ++
  [promise e.round e.block e.results (e.body.says e.spec)] ++ e.one.sets ++
  [s!"({e.block}, {e.left} ← {e.after}({e.block})) ∥ nothing", promise e.after e.block e.left (e.check.says e.checkSpec)] ++ e.answers.map (·.text e.decoded)

/-! ## The lines of the derivation -/

inductive Fact
  /-- What the decoder answers for `0`, `1`, …: the bits of these numbers are what it gets, the first one is the lowest. -/
  | answers (bits : ℕ) (l : List ℕ)
  /-- `ℙ[ a ≠ b ∧ the event ]`: how often a run takes the way number `i` and the event happens -/
  | way (i : ℕ) (ends : List (Sign × Rate))
  /-- the error rate -/
  | rate (ends : List (Sign × Rate))

/-- **The ways from the beginning to an end**: the decisions on them.  They have the order of `Deciding.paths`. -/
def paths : Calls → List (List String)
  | .done _ => [[]]
  | .call _ next => paths next
  | .differ a b yes no => (paths yes).map (AverageCalls.compared a "≠" b :: ·) ++ (paths no).map (AverageCalls.compared a "=" b :: ·)
/-- Both ends in one line -/
def inOneLine (asks : String) (ends : List (Sign × Rate)) : String := match e.curved asks ends with
  | some (both, what) => s!"{both},  {what}"
  | none => Experiment.endsOf asks ends
/-- **A line of the derivation** -/
def line : Fact → String
  | .answers size l => s!"{e.decoded}: {comma (l.zipIdx.map fun x => s!"{String.join ((List.range size).map fun i => if x.2.testBit i then "1" else "0")} ↦ {x.1}")}"
  | .way i ends => e.inOneLine (((paths e.tree)[i]?.map fun x => s!"ℙ[ {" ∧ ".intercalate (x ++ [e.eventText])} ]").getD "?") ends
  | .rate ends => e.inOneLine e.asksRate ends

variable (reads : ℕ × List (List ℕ)) (last : List (List ℕ)) (c : Compared) (start : Bool → Start) (R : Deciding) (V : Values)
/-- `ℙ[ a run takes this way ∧ the event ]`, in the circuit of all calls on this way, which has no decisions -/
noncomputable def chance (x : Bool) (ψ : ScalerCore.Clifford.State) (way : Straight × ((ℕ → Bool) → Bool)) : ℝ :=
  (Deciding.ends way.1).chance e.noise V (List.range n) n (start x) ψ [c.operator] fun r v => way.2 r = true ∧ e.Fails reads last c (start x).length x r v
/-- **What a line of the derivation means** -/
def fact : Fact → Prop
  | .answers size l => l.length = 2 ^ size ∧ ∀ x ∈ l.zipIdx, e.decoder.decoder x.2 = some x.1
  | .way i ends => ∃ way, R.paths[i]? = some way ∧ ∀ x ψ, (start x).Of n ψ → ∀ b ∈ ends, b.1.Holds (e.chance reads last c start V x ψ way) (b.2.at V)
  | .rate ends => ∀ x ψ, (start x).Of n ψ → ∀ b ∈ ends, b.1.Holds (R.chance e.noise V (List.range n) n (start x) ψ [c.operator] (e.Fails reads last c (start x).length x)) (b.2.at V)

/-! ## What the program returns, for the kernel -/

section
open Noise (holdsFor)
open Noise.Conditions

/-- The conditions of `Deciding`, as conditions on the results -/
def told (z : ℕ) (reads : ℕ × List (List ℕ)) (i : ℕ) (j : Option ℕ) : Factors.Test := .not (every (reads.2.map fun x => .not (.bit (x.map (z + i * reads.1 + ·) ++ j.elim [] fun j => x.map (z + j * reads.1 + ·)))))
theorem xorOf_append (a b : List ℕ) (r : ℕ → Bool) : xorOf (a ++ b) r = (xorOf a r ^^ xorOf b r) := by
  induction a with
  | nil => simp [xorOf]
  | cons i a ih => simp only [xorOf, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]
theorem told_holds (z : ℕ) (reads : ℕ × List (List ℕ)) (i : ℕ) (j : Option ℕ) (r : ℕ → Bool) : holdsFor r (told z reads i j) = AverageCalls.differ z reads i j r := by
  rw [told, holdsFor, every_holds, List.all_map, List.not_all_eq_any_not, AverageCalls.differ]
  congr 1; funext x
  simp only [Function.comp, holdsFor, Bool.not_not]
  cases j with
  | none => simp
  | some j => exact xorOf_append ..

/-- **The program returns what its text says**, on each way: `K` is what is known there. -/
def agrees (o : Outs) (z : ℕ) (reads : ℕ × List (List ℕ)) (last : List (List ℕ)) : Calls → List String → List (Factors.Test × Bool) → Bool
  | .done what, names, K =>
    let w : List Factors.Test := (match what with
      | some (_, "0") => reads.2.map fun _ => .bit []
      | some (_, c) => reads.2.map fun x => .bit (x.map (z + (names.idxOf c) * reads.1 + ·))
      | none => []) ++ last.map fun x => .bit (x.map (z + names.length * reads.1 + ·))
    (o.under K).any fun l => l.length = w.length && (l.zip w).all fun x => alike x.1 (folded (given K x.2))
  | .call a next, names, K => agrees o z reads last next (names ++ [a]) K
  | .differ a b yes no, names, K =>
    let T := folded (told z reads (names.idxOf a) (b.map (names.idxOf ·)))
    agrees o z reads last yes names (K ++ facts T true) && agrees o z reads last no names (K ++ facts T false)
theorem agrees_right {o : Outs} {z : ℕ} {reads : ℕ × List (List ℕ)} {last : List (List ℕ)} {r : ℕ → Bool} : ∀ {t : Calls} {names : List String} {K : List (Factors.Test × Bool)},
    (∀ x ∈ K, holdsFor r x.1 = x.2) → agrees o z reads last t names K = true → o.at r = returns z reads last t names r
  | .done what, names, K, hK, h => by
    unfold agrees at h
    obtain ⟨l, hl, all⟩ := Option.any_eq_true _ _ |>.1 h
    rw [Outs.under_right hK hl]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at all
    obtain ⟨len, all⟩ := all
    have same : ∀ {l w : List Factors.Test}, l.length = w.length → ((l.zip w).all fun x => alike x.1 (folded (given K x.2))) = true → l.map (holdsFor r) = w.map (holdsFor r) := by
      intro l w len all
      refine List.ext_getElem (by simp [len]) fun i h1 h2 => ?_
      have h1 : i < l.length := by simpa using h1
      have h2 : i < w.length := by simpa using h2
      rw [List.getElem_map, List.getElem_map, alike_holds r (List.all_eq_true.1 all (l[i], w[i]) (List.mem_iff_getElem.2 ⟨i, by simp [h1, h2], by simp⟩)), folded_holds, given_holds r hK]
    rw [same len all, returns.eq_def]
    dsimp only
    rw [List.map_append]
    congr 1
    · split <;> simp [holdsFor, xorOf]
    · simp [holdsFor]
  | .call a next, names, K, hK, h => by
    unfold agrees at h; unfold returns
    exact agrees_right hK h
  | .differ a b yes no, names, K, hK, h => by
    unfold agrees at h; unfold returns
    simp only [Bool.and_eq_true] at h
    have more {v : Bool} (hv : AverageCalls.differ z reads (names.idxOf a) (b.map (names.idxOf ·)) r = v) :
        ∀ x ∈ K ++ facts (folded (told z reads (names.idxOf a) (b.map (names.idxOf ·)))) v, holdsFor r x.1 = x.2 := by
      intro x hx
      rcases List.mem_append.1 hx with hx | hx
      · exact hK x hx
      · exact facts_right r (by rw [folded_holds, told_holds, hv]) x hx
    cases hv : AverageCalls.differ z reads (names.idxOf a) (b.map (names.idxOf ·)) r
    · simpa [hv] using agrees_right (more hv) h.2
    · simpa [hv] using agrees_right (more hv) h.1
end

end RateCalls

/-- The plan `P`, and then `a` wherever it ends -/
def Plan.followed (a : Straight) : Plan → Plan
  | .ends b => .ends (b.then a)
  | .decide b tests yes no => .decide b tests (yes.followed a) (no.followed a)
theorem Plan.followed_run (a : Straight) (B : List (List ℕ)) : ∀ P : Plan, (P.followed a).run B = (P.run B).followed a
  | .ends b => rfl
  | .decide b tests yes no => by rw [Plan.followed, Plan.run, followed_run a B yes, followed_run a B no]; rfl

namespace RateCalls
/-! ## The rules -/
section
variable {e : RateCalls m k n} {reads : ℕ × List (List ℕ)} {last : List (List ℕ)} {c : Compared} {start : Bool → Start} {R : Deciding} {V : Values} {i : ℕ} {ends : List (Sign × Rate)}

/-- **H-sum**, from two numbers of the kernel, which can have more digits than the text -/
theorem H_way {way : Straight × ((ℕ → Bool) → Bool)} {low high : Rate} {a b : ℚ} (is : R.paths[i]? = some way) (least : low.at V ≤ (a : ℝ)) (most : (b : ℝ) ≤ high.at V)
    (h : ∀ x ψ, (start x).Of n ψ → (a : ℝ) ≤ e.chance reads last c start V x ψ way ∧ e.chance reads last c start V x ψ way ≤ (b : ℝ)) : e.fact reads last c start R V (.way i [(.ge, low), (.le, high)]) :=
  ⟨way, is, fun x ψ hψ => List.forall_mem_cons.2 ⟨least.trans (h x ψ hψ).1, List.forall_mem_cons.2 ⟨(h x ψ hψ).2.trans most, List.forall_mem_nil _⟩⟩⟩

/-- What a line about a way says -/
theorem between {way : Straight × ((ℕ → Bool) → Bool)} {low high : Rate} (line : e.fact reads last c start R V (.way i [(.ge, low), (.le, high)])) (is : R.paths[i]? = some way) {x : Bool} {ψ : ScalerCore.Clifford.State}
    (hψ : (start x).Of n ψ) : low.at V ≤ e.chance reads last c start V x ψ way ∧ e.chance reads last c start V x ψ way ≤ high.at V := by
  obtain ⟨y, hy, h⟩ := line
  obtain rfl := Option.some.inj (is.symm.trans hy)
  exact ⟨h x ψ hψ (.ge, low) (by simp), h x ψ hψ (.le, high) (by simp)⟩

/-- **H-ways**: each run takes exactly one way.  So the probability of the event is the sum of `ℙ[ the run takes this way ∧ the event ]`, and both ends are the sums of the ends. -/
theorem H_ways (fine : ∀ x, R.Right n { recs := (start x).length }) (small : ∀ a ∈ c.operator, a.qubit < n) {qs : List (ℝ × ℝ)}
    (ways : ∀ x ψ, (start x).Of n ψ → List.Forall₂ (fun way q => q.1 ≤ e.chance reads last c start V x ψ way ∧ e.chance reads last c start V x ψ way ≤ q.2) R.paths qs)
    (value : ∀ b ∈ ends, b.1.Holds (qs.map (·.1)).sum (b.2.at V) ∧ b.1.Holds (qs.map (·.2)).sum (b.2.at V)) : e.fact reads last c start R V (.rate ends) := fun x ψ hψ b hb => by
  have sums : ∀ {l : List (Straight × ((ℕ → Bool) → Bool))} {qs : List (ℝ × ℝ)} (g : Straight × ((ℕ → Bool) → Bool) → ℝ), List.Forall₂ (fun x q => q.1 ≤ g x ∧ g x ≤ q.2) l qs →
      (qs.map (·.1)).sum ≤ (l.map g).sum ∧ (l.map g).sum ≤ (qs.map (·.2)).sum := fun g h => by
    induction h with
    | nil => simp
    | cons one _ ih => simp only [List.map_cons, List.sum_cons]; exact ⟨add_le_add one.1 ih.1, add_le_add one.2 ih.2⟩
  have h := sums _ (ways x ψ hψ)
  rw [Deciding.H_paths (fine x) (by simpa using small)]
  change b.1.Holds ((R.paths.map (e.chance reads last c start V x ψ)).sum) _
  obtain ⟨low, high⟩ := value b hb
  obtain ⟨s, q⟩ := b
  cases s <;> simp only [Sign.Holds] at low high ⊢ <;> linarith [h.1, h.2]

/-- **H-decoder**: what the decoder answers for each number, from its promise -/
theorem H_decoder {size : ℕ} {l : List ℕ} (all : l.length = 2 ^ size) (h : ∀ x ∈ l.zipIdx, e.decoder.decoder x.2 = some x.1) : e.fact reads last c start R V (.answers size l) := ⟨all, h⟩

/-- **H-ways**, from one line for each way: `rs` are their ends. -/
theorem H_ways_lines (fine : ∀ x, R.Right n { recs := (start x).length }) (small : ∀ a ∈ c.operator, a.qubit < n) {rs : List (Rate × Rate)} (all : R.paths.length = rs.length)
    (ways : ∀ x ∈ rs.zipIdx, e.fact reads last c start R V (.way x.2 [(.ge, x.1.1), (.le, x.1.2)]))
    (value : ∀ b ∈ ends, b.1.Holds (rs.map (·.1.at V)).sum (b.2.at V) ∧ b.1.Holds (rs.map (·.2.at V)).sum (b.2.at V)) : e.fact reads last c start R V (.rate ends) := by
  refine H_ways fine small (qs := rs.map fun x => (x.1.at V, x.2.at V)) (fun x ψ hψ => ?_) (by simpa [Function.comp_def] using value)
  refine List.forall₂_iff_get.2 ⟨by simpa using all, fun i h h' => ?_⟩
  have hi : i < rs.length := by simpa using h'
  have line := ways (rs[i], i) (List.mem_iff_getElem.2 ⟨i, by simpa using hi, by simp⟩)
  simpa using between line (List.getElem?_eq_getElem h) hψ

/-- **From the last line to the assertion.**  `P` is the program as a plan, about the bits `B`. -/
theorem holds (e : RateCalls m k n) (fits : e.fits = true) (meets : e.body.Meets e.spec) (check : e.check.Meets e.checkSpec) (allows : ∀ V, e.InRange V → e.noise.InRange V) (some' : e.ends ≠ []) {z : ℕ}
    (begins : ∀ x, e.alone.start [x] = some (start x) ∧ (start x).length = z) (gives : e.reads = some reads) (gives' : e.checkReads = some last) (differ : e.differ = some c)
    {j : ℕ} {P : Plan} (plan : e.planFrom reads.2.length j e.tree [] none = some P) {B : List (List ℕ)} (table : AverageCalls.bits z reads j = B) {o : Outs}
    (outs : (e.program.seq (.run e.placed)).returnsOuts z (e.returned ++ (port e.check.outputs 1).bits.map (·.later (Circuit.size e.program.plain))) = some o) (agree : agrees o z reads last e.tree [] [] = true)
    (is : (e.program.seq (.run e.placed)).Runs z ((P.followed e.ending).run B)) (line : ∀ V, e.InRange V → e.fact reads last c start ((P.followed e.ending).run B) V (.rate e.ends)) : e.Holds :=
  ⟨fits, meets, check, allows, some', z, reads, last, c, start, _, ⟨gives, gives', differ, begins, by rw [AverageCalls.run, gives, Option.bind_some, e.planFrom_run plan, table, Option.map_some, Plan.followed_run]⟩,
    ⟨o.at, by rw [Counted.returns_outs, outs]; rfl, fun r => agrees_right (fun _ h => absurd h List.not_mem_nil) agree⟩, is, fun V hV x ψ hψ => by
      have := line V hV x ψ hψ
      rwa [(begins x).2] at this⟩
end
end RateCalls
end LogicalQ
