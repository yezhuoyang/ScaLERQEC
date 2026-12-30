import LogicalQ.RepeatLines
import LogicalQ.StepsSame
import LogicalQ.OpsFast
import LogicalQ.Branch
/-!
# A long round is a call

`AverageCalls.right` compares a round with the call, one list of operations for each qubit.  For distance 7 and 9 this takes too much memory.  If the operations are written in the order of the program, it is
enough to go once through both lists.  And the kernel looks at one check after the other: `keeps_each`.
`AverageCalls.courseFast` and `Model.fitsInLine` compute what a call does and where its errors are without a search through all qubits at each line.
The noise is compared for one call, and `fits_times` says that it is right for all of them.  `RepeatCalls.flows_of` makes `RepeatCalls.flows` from its parts, so that the kernel computes them one after the other.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise
open ScalerCore.Clifford (Op)
variable {m n : ℕ}

/-! ## What a call does, computed quickly -/

/-- `opsOf` with `Circuit.opsFast` -/
def opsOfFast : List (Circuit n) → List Result → ℕ → Option (List (List Op) × List Result × ℕ)
  | [], s, k => some ([], s, k)
  | c :: l, s, k => (c.opsFast s k).bind fun x => (opsOfFast l x.2.1 x.2.2).map fun y => (x.1 :: y.1, y.2)
theorem opsOfFast_eq : ∀ (l : List (Circuit n)) (s : List Result) (k : ℕ), opsOfFast l s k = opsOf l s k
  | [], _, _ => rfl
  | c :: l, s, k => by simp only [opsOfFast, opsOf, Circuit.opsFast_eq, opsOfFast_eq l]

/-- `Call.go` with `opsOfFast` -/
def Call.goFast (c : Call n) (t : Option (String × ℕ)) (w : Course n) : Option (Course n) := do
  let p := c.program.whole
  let inputs := c.takes.zip p.inputs
  let own := inputs.filter fun x => !x.2.qubits.isEmpty
  let given ← (inputs.filter fun x => x.2.qubits.isEmpty).mapM fun x => if x.1 = "0" then some (x.2.bits.map fun _ => .sum 0) else w.bits x.1
  let known ← given.flatten.mapM Course.one
  let bits := p.inputs.flatMap fun p => if p.qubits.isEmpty then p.bits.map Cond.xors else []
  if !(c.program.fits && c.takes.length = p.inputs.length && c.returns.length = p.outputs.length && (own.all fun x => w.qubits x.1 = some x.2.qubits) &&
      bits = ((List.range p.known).map fun i => some (2 ^ i, false)) && known.length = p.known) then none
  let first := w.size
  let (steps, s, k) ← opsOfFast c.program.steps known.reverse first
  let places ← c.noise.qubits (own.map fun x => (x.1, x.2.qubits))
  let left := w.known.filter fun k => !(own.any fun x => x.1 = k.name) || c.returns.any fun y => y.name = k.name
  let w := { known := left, size := k, done := w.done ++ [⟨steps.map c.program.step, places, c.program.turns.map fun x => (x.1, turnsOf x.2 known.reverse first)⟩] }
  (c.returns.zip p.outputs).foldlM (init := w) fun w x => do
    let part ← match x.1.part, t with
      | none, _ => some none
      | some i, some (j, t) => if i = j then some (some t) else none
      | some _, none => none
    w.put { name := x.1.name, part, port := { x.2 with bits := ← x.2.bits.mapM (·.numbered s) } }
theorem Call.goFast_eq (c : Call n) (t : Option (String × ℕ)) (w : Course n) : c.goFast t w = c.go t w := by
  have same : @opsOfFast n = @opsOf n := by funext l s k; exact opsOfFast_eq l s k
  unfold Call.goFast
  rw [same]
  rfl

namespace AverageCalls
variable (e : AverageCalls m n)
/-- `e.one.course` with `Call.goFast` -/
def courseFast : Option (Course m) := e.one.runs.foldlM (fun w r => r.calls.foldlM (fun w c => c.goFast none w) w) { known := (e.one.inputs.filter fun p => !p.qubits.isEmpty).map fun p => { name := p.name, port := p } }
theorem courseFast_eq : e.courseFast = e.one.course := by
  simp only [courseFast, Call.goFast_eq]
  rfl

/-- The names at the end, if this is the course -/
def namesAt (w : Course m) : List String :=
  w.known.map (·.whole.name) ++ (e.one.references.map (·.name) ++ ((e.one.known w.size).map (·.name) ++ [e.one.answer.1]))
/-- What `right` says about a course: each name has one meaning, and the operations of all calls are those of the course, in the order of the program. -/
def rightAt (w : Course m) : Bool :=
  decide (e.one.before.map (·.name)).Nodup && decide (e.namesAt w).Nodup && e.turns.zipIdx.all fun x =>
    inLine n ((LogicalQ.joined (w.done.flatMap (·.steps.flatten))).map (Noise.onto (e.place x.2))) (Noise.allOps x.1.does) && Experiment.plain (Noise.clean x.1.circuit) && x.1.adds = 1

/-- `AverageCalls.right`, where the operations stand in the order of the program -/
def rightInLine : Bool :=
  e.body.inputs.length = 1 && e.body.outputs.length = 2 && (port e.body.outputs 0).qubits = (port e.body.inputs 0).qubits && e.own = List.range e.own.length &&
    e.one.complete && e.noise.atOperations && e.courseFast.elim false e.rightAt

variable {e}
theorem right_of (h : e.rightInLine = true) : e.right = true := by
  simp only [rightInLine, Bool.and_eq_true, courseFast_eq] at h
  obtain ⟨⟨⟨h, complete⟩, noise⟩, h'⟩ := h
  cases found : e.one.course with
  | none => rw [found] at h'; cases h'
  | some w =>
    rw [found] at h'
    simp only [Option.elim, rightAt, Bool.and_eq_true, List.all_eq_true] at h'
    obtain ⟨⟨before, after⟩, turns⟩ := h'
    have named : e.one.named = true := by
      simp only [Experiment.named, Bool.and_eq_true]
      refine ⟨⟨before, ?_⟩, rfl⟩
      simp only [Experiment.after, Experiment.outputs, Experiment.size, found, Option.map_some, Option.getD_some, List.map_map, Function.comp_def]
      simpa only [namesAt, List.map_append, List.map_map, Function.comp_def, List.append_assoc, List.map_cons, List.map_nil, Port.up] using after
    simp only [right, Bool.and_eq_true, List.all_eq_true]
    refine ⟨⟨⟨⟨h, named⟩, complete⟩, noise⟩, fun x hx => ?_⟩
    have := turns x hx
    simp only [isCall, ops, found, Option.map_some, Option.getD_some, Bool.and_eq_true]
    exact ⟨⟨sameOps_of this.1.1, this.1.2⟩, this.2⟩

variable (e) in
/-- `AverageCalls.reads` with `courseFast` -/
def readsFast : Option (ℕ × List (List ℕ)) := do
  let w ← e.courseFast
  let bits ← (← w.bits e.results).mapM fun | .sum k => some (Experiment.ones k w.size) | _ => none
  return (w.size, bits)
theorem reads_of {x : ℕ × List (List ℕ)} (h : e.readsFast = some x) : e.reads = some x := by
  rw [← h, readsFast, reads, courseFast_eq]
  rfl
end AverageCalls

/-- **One check after the other**: then the kernel forgets what it has remembered for the one before. -/
theorem keeps_each {K : List ScalerCore.Clifford.Product} {c : List ScalerCore.Clifford.Op} (h : ∀ Q ∈ K, keepsSigns n [Q] c = true) : keepsSigns n K c = true :=
  List.all_eq_true.2 fun Q hQ => by simpa [keepsSigns] using h Q hQ

/-! ## The noise of a call, computed quickly -/

/-- `Noise.rest` asks for each qubit whether it is in the lists of those with an operation.  Here these lists are the bits of a number. -/
def restFast (resting : List ℕ) (step : List Line) : List Site :=
  let bits (l : List ℕ) : ℕ := l.foldr (fun q s => Nat.lor (Nat.shiftLeft 1 q) s) 0
  let during := step.flatMap Line.during
  let busy := step.flatMap Line.busy
  if during.isEmpty && !busy.isEmpty then [] else
    computed (bits busy) fun busy => computed (bits (step.flatMap Line.read)) fun read => resting.filterMap fun q =>
      match busy.testBit q, during.any (·.1.reads) && !read.testBit q with
      | true, false => none
      | true, true => some ⟨[.wait], [q]⟩
      | false, false => some ⟨[.idle during], [q]⟩
      | false, true => some ⟨[.idle during, .wait], [q]⟩
theorem restFast_eq (resting : List ℕ) (step : List Line) : restFast resting step = rest resting step := by
  simp only [restFast, rest, computed_eq, Branch.foldr_bit]
  have empty : ((step.flatMap Line.during).isEmpty && !(step.flatMap Line.busy).isEmpty) = true ↔ step.flatMap Line.during = [] ∧ step.flatMap Line.busy ≠ [] := by simp
  by_cases h : step.flatMap Line.during = [] ∧ step.flatMap Line.busy ≠ []
  · rw [if_pos (empty.2 h), if_pos h]
  · rw [if_neg (mt empty.1 h), if_neg h]
    refine congrArg (List.filterMap · resting) (funext fun q => ?_)
    by_cases a : q ∈ step.flatMap Line.busy <;> by_cases b : (step.flatMap Line.during).any (·.1.reads) = true <;> by_cases c : q ∈ step.flatMap Line.read <;> simp [a, b, c]

/-- `Noise.placed`, where the lines of the time step are in the opposite order, the last one first -/
def placedFast (resting : List ℕ) : List Line → List Line → ℕ → List Placed
  | [], _, _ => []
  | .tick :: c, step, i => (restFast resting step.reverse).map (⟨·, ⟨i, false⟩, ⟨i, false⟩, .result i 0⟩) ++ placedFast resting c [] (i + 1)
  | l :: c, step, i => l.placed i ++ placedFast resting c (l :: step) (i + 1)
theorem placedFast_eq (resting : List ℕ) : ∀ (c step : List Line) (i : ℕ), placedFast resting c step i = placed resting c step.reverse i
  | [], _, _ => rfl
  | l :: c, step, i => by
    by_cases h : l = .tick
    · subst h
      rw [placedFast, placed, restFast_eq, placedFast_eq resting c]; rfl
    · rw [placedFast, placed, placedFast_eq resting c, List.reverse_cons] <;> exact h

/-- `Model.fits` for a circuit that has the sources of errors in the order of the model -/
def Noise.Model.fitsInLine (M : Model) (D : Data) (resting : List ℕ) (circuit : List Noisy) : Bool :=
  (clean circuit).all (fun l => l.Apart) && decide (Reported circuit) && (M.sources D (placedFast resting (clean circuit) [] 0)).elim false fun l => decide (l = Noise.sources circuit)
theorem Noise.Model.fits_of {M : Model} {D : Data} {resting : List ℕ} {circuit : List Noisy} (h : M.fitsInLine D resting circuit = true) : M.fits D resting circuit = true := by
  unfold fitsInLine at h
  unfold fits
  rw [Bool.and_eq_true, placedFast_eq, List.reverse_nil] at h
  rw [Bool.and_eq_true]
  refine ⟨h.1, ?_⟩
  cases found : M.sources D (placed resting (clean circuit)) with
  | none => rw [found] at h; cases h.2
  | some l =>
    rw [found] at h
    obtain rfl : l = Noise.sources circuit := of_decide_eq_true h.2
    exact List.isPerm_iff.2 (.refl _)

/-- **One call is enough for the noise**: between two calls there is a `TICK`, and what the model says about a time step does not depend on the steps before. -/
theorem fits_times {M : Model} {D : Data} {resting : List ℕ} {turn : Straight} (h : M.fits D resting turn.tick.circuit = true) : ∀ k, M.fits D resting (turn.times k).tick.circuit = true
  | 0 => h
  | k + 1 => by
    rw [Straight.times, Straight.then_tick]
    exact Model.fits_append h (fits_times h k)

/-- **The first calls**, from the parts of `flows` -/
theorem RepeatCalls.flows_of {m : ℕ} {e : RepeatCalls m} {turn : Straight} {start : SignSums} {reads : ℕ × List (List ℕ)} {R : Noise.Shares} {x : String} {L c α β M : ℕ} (call : e.OneCall turn start reads)
    (noise : e.call.noise.fits e.call.data (List.range m) turn.tick.circuit = true)
    (quiet : ((Until.asked (start.at 0 []).length reads M).walk start (turn.times (M - 1)).tick.does [] || (Until.asked (start.at 0 []).length reads M).settledAll start (turn.times (M - 1)).tick.does []) = true)
    (errors : (((Until.asked (start.at 0 []).length reads M).quick m (start.at 0 []) (turn.times (M - 1)).tick.given (turn.times (M - 1)).tick.circuit []).bind fun T =>
      sharesOf T ((Until.asked (start.at 0 []).length reads M).bits.length + (Until.asked (start.at 0 []).length reads M).parts.length) [(x, 1, 1, 1)] L c α β).elim false (fun W =>
        decide (W = RoundMeans.rounds reads.2.length R M)) = true) : e.flows turn start reads R x L c α β M = true := by
  simp only [flows, Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨?_, decide_eq_true call.measures⟩, call.own⟩, decide_eq_true call.one⟩, fits_times noise _⟩, quiet⟩, errors⟩
  refine List.all_eq_true.2 fun op hop => ?_
  have := List.all_eq_true.1 call.possible op hop
  rw [Bool.and_eq_true] at this
  exact this.1
end LogicalQ
