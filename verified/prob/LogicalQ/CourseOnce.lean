import LogicalQ.StepsSame

/-!
# The circuit of the text, for a whole memory

The kernel goes through the circuit of a memory with many qubits more than once: for `Body.fits`, for the results in each output, for the operations and for the time steps.  In one
theorem this needs much memory, so here each of them is a theorem of its own.  All of them begin with the same `w`, and `Experiment.course_once` says that it is `e.course`.

To find the results in an output, `numbersOf` goes through the list of all results each time.  Here the results are one number (`allIn`), so a result is found in one step.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Product)
open Noise (Line Step Asked)

/-! ## All results as one number -/

/-- A result as a digit in base 2^16 -/
def Result.digit : Result → ℕ
  | .hidden => 0
  | .value b => cond b 2 1
  | .number j => j + 3
def allIn : List Result → ℕ
  | [] => 0
  | r :: l => r.digit + 65536 * allIn l
def allDigits (l : List Result) : Bool := l.all fun r => Nat.blt r.digit 65536

theorem allIn_at : ∀ {l : List Result}, allDigits l = true → ∀ {i : ℕ} (h : i < l.length), allIn l / 65536 ^ i % 65536 = l[i].digit
  | [], _, _, h => absurd h (Nat.not_lt_zero _)
  | r :: l, small, i, h => by
    simp only [allDigits, List.all_cons, Bool.and_eq_true] at small
    have low := Nat.blt_eq.mp small.1
    cases i with
    | zero => simp [allIn, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low]
    | succ i =>
      rw [allIn, pow_succ', ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (by norm_num), Nat.div_eq_of_lt low, zero_add, List.getElem_cons_succ]
      exact allIn_at small.2 (by simpa using h)

/-- `numbersOf`, with all results in the number `T` -/
def numbersIn (T len m : ℕ) : Option (List ℕ × Bool) :=
  (onesOf m len).foldlM (fun x i => match T / 65536 ^ i % 65536 with
    | 0 => none
    | 1 => some x
    | 2 => some (x.1, !x.2)
    | j + 3 => some (x.1 ++ [j], x.2)) ([], false)

theorem numbersIn_step {α β : Type} {f g : β → α → Option β} : ∀ {l : List α} (z : β), (∀ a ∈ l, ∀ z, f z a = g z a) → l.foldlM f z = l.foldlM g z
  | [], _, _ => rfl
  | a :: l, z, h => by
    rw [List.foldlM_cons, List.foldlM_cons, h a List.mem_cons_self]
    exact congrArg _ (funext fun z => numbersIn_step z fun a ha => h a (List.mem_cons_of_mem _ ha))

theorem numbersIn_is {s : List Result} (small : allDigits s.reverse = true) (m : ℕ) : numbersIn (allIn s.reverse) s.length m = numbersOf m s := by
  refine numbersIn_step _ fun i hi z => ?_
  rw [onesOf_eq] at hi
  have hi := List.mem_range.1 (List.mem_filter.1 hi).1
  have here : i < s.reverse.length := by simpa using hi
  simp only [allIn_at small here, List.getElem?_eq_getElem here]
  cases s.reverse[i] with
  | hidden => rfl
  | number j => rfl
  | value b => cases b <;> simp [Result.digit]

variable {n : ℕ}
/-- `Cond.numbered`, with all results in the number `T` -/
def Cond.numberedIn (T len : ℕ) (b : Cond) : Option Cond := b.xors.bind fun x => (numbersIn T len x.1).map fun y =>
  let m := y.1.foldr (fun i m => 2 ^ i ^^^ m) 0
  if x.2 ^^ y.2 then .not (.sum m) else .sum m
theorem Cond.numberedIn_is {s : List Result} (small : allDigits s.reverse = true) : Cond.numberedIn (allIn s.reverse) s.length = Cond.numbered s := by
  funext b
  simp only [numberedIn, numbered, numbersIn_is small]

/-! ## What the calls do -/

/-- The end of `Call.go`: the calls up to here, and then the names of what comes back -/
def Call.back (c : Call n) (t : Option (String × ℕ)) (numbered : Cond → Option Cond) (w : Course n) : Option (Course n) :=
  (c.returns.zip c.program.whole.outputs).foldlM (init := w) fun w x => do
    let part ← match x.1.part, t with
      | none, _ => some none
      | some i, some (j, t) => if i = j then some (some t) else none
      | some _, none => none
    w.put { name := x.1.name, part, port := { x.2 with bits := ← x.2.bits.mapM numbered } }
/-- `Call.go`, without `Body.fits`, and with all results in one number -/
def Call.once (c : Call n) (t : Option (String × ℕ)) (w : Course n) : Option (Course n) := do
  let p := c.program.whole
  let inputs := c.takes.zip p.inputs
  let own := inputs.filter fun x => !x.2.qubits.isEmpty
  let given ← (inputs.filter fun x => x.2.qubits.isEmpty).mapM fun x => if x.1 = "0" then some (x.2.bits.map fun _ => .sum 0) else w.bits x.1
  let known ← given.flatten.mapM Course.one
  let bits := p.inputs.flatMap fun p => if p.qubits.isEmpty then p.bits.map Cond.xors else []
  if !(c.takes.length = p.inputs.length && c.returns.length = p.outputs.length && (own.all fun x => w.qubits x.1 = some x.2.qubits) &&
      bits = ((List.range p.known).map fun i => some (2 ^ i, false)) && known.length = p.known) then none
  let first := w.size
  let (steps, s, k) ← opsOf c.program.steps known.reverse first
  let places ← c.noise.qubits (own.map fun x => (x.1, x.2.qubits))
  let left := w.known.filter fun k => !(own.any fun x => x.1 = k.name) || c.returns.any fun y => y.name = k.name
  if !allDigits s.reverse then none
  c.back t (Cond.numberedIn (allIn s.reverse) s.length)
    { known := left, size := k, done := w.done ++ [⟨steps.map c.program.step, places, c.program.turns.map fun x => (x.1, turnsOf x.2 known.reverse first)⟩] }

theorem Call.once_is {c : Call n} (fits : c.program.fits = true) {t : Option (String × ℕ)} {w w' : Course n} (h : c.once t w = some w') : c.go t w = some w' := by
  unfold once at h
  unfold go
  simp only [bind, Option.bind_eq_some_iff] at h ⊢
  obtain ⟨given, h1, known, h2, h⟩ := h
  refine ⟨given, h1, known, h2, ?_⟩
  rw [fits, Bool.true_and]
  split at h
  · cases h
  rename_i good
  rw [if_neg good]
  simp only [Option.bind_eq_some_iff] at h ⊢
  obtain ⟨_, h0, ⟨steps, s, k⟩, h3, places, h4, h⟩ := h
  refine ⟨_, h0, (steps, s, k), h3, places, h4, ?_⟩
  split at h
  · cases h
  rename_i small
  simp only [Bool.not_eq_true', Bool.not_eq_false] at small
  rw [Cond.numberedIn_is small] at h
  exact h

theorem course_step {α β : Type} {f g : β → α → Option β} : ∀ {l : List α} {z z' : β}, (∀ a ∈ l, ∀ z z', f z a = some z' → g z a = some z') → l.foldlM f z = some z' → l.foldlM g z = some z'
  | [], _, _, _, h => h
  | a :: l, z, z', all, h => by
    rw [List.foldlM_cons] at h ⊢
    obtain ⟨y, h1, h2⟩ := Option.bind_eq_some_iff.1 h
    exact Option.bind_eq_some_iff.2 ⟨y, all a List.mem_cons_self _ _ h1, course_step (fun a ha => all a (List.mem_cons_of_mem _ ha)) h2⟩

/-- `Turns.go`, with `Call.once` -/
def Turns.once (r : Turns n) (w : Course n) : Option (Course n) := match r.loop with
  | none => r.calls.foldlM (fun w c => c.once none w) w
  | some (x, many) => (List.range many).foldlM (fun w t => r.calls.foldlM (fun w c => c.once (some (x, t)) w) w) w

namespace Experiment
variable (e : Experiment n)
/-- The time steps of each call, one after the other, are its program. -/
def turnsFit : Bool := e.runs.all fun r => r.calls.all fun c => c.program.fits
def tried : Option (Course n) := e.runs.foldlM (fun w r => r.once w) { known := (e.inputs.filter fun p => !p.qubits.isEmpty).map fun p => { name := p.name, port := p } }
/-- What all calls do, or nothing -/
def once : Course n := e.tried.getD { known := [] }
variable {e}

/-- **What all calls do** -/
theorem course_once (fits : e.turnsFit = true) (goes : e.tried.isSome = true) : e.course = some e.once := by
  obtain ⟨w, h⟩ := Option.isSome_iff_exists.1 goes
  rw [once, h, Option.getD_some]
  unfold tried at h
  refine course_step (fun r hr z z' h => ?_) h
  have fits := List.all_eq_true.1 (List.all_eq_true.1 fits r hr)
  obtain ⟨loop, calls⟩ := r
  cases loop
  · exact course_step (fun c hc _ _ h => Call.once_is (fits c hc) h) h
  · exact course_step (fun _ _ _ _ h => course_step (fun c hc _ _ h => Call.once_is (fits c hc) h) h) h

/-! ## The same questions as `named`, `asked` and `same`, if the calls do `w` -/

variable (e) (w : Course n)
def afterOf : List (Port (n + e.apart.length)) := (w.known.map (·.whole)).map (·.up _) ++ e.references ++ e.known w.size ++
  [{ name := e.answer.1, bits := (List.range e.answer.2).map fun i => .sum (2 ^ (w.size + e.bits.length + i)) }]
def givenOf : Option (List Cond) := match e.reads with
  | .output k => some (port (w.known.map (·.whole)) k).bits
  | .rows _ l => (l.flatMap Row.bits).mapM fun b => if b.there (w.known.map (·.whole)) then some (b.cond (w.known.map (·.whole))) else none
def askedOf : Option (Asked × List Product) := do
  let bits ← (← e.givenOf w).mapM fun b => do
    let (m, a) ← b.xors
    if a then none else some ((ones m w.size).map (e.lines.length + ·))
  let compared := e.event.parts (e.afterOf w)
  let (parts, Ps) ← e.partsFrom w.size 0 compared
  let minus := (List.range compared.length).filter fun k => (compared[k]?.bind id).any (·.sign)
  return ({ bits, parts, event := e.event.tree 0, minus }, Ps)
/-- Everything in `same` but the comparison with the circuit -/
def rightOf : Bool :=
  (decide (e.before.map (·.name)).Nodup && decide ((e.afterOf w).map (·.name)).Nodup && match e.reads with
  | .output _ => true
  | .rows d _ => (e.afterOf w).all (·.name ≠ d)) && e.complete && e.allowed && (!e.partly || e.marked) && e.resting = List.range n
/-- The lines of the circuit, each with what it does -/
def linesOf (given : List (List Op)) : List (Line × Step) :=
  let c := Noise.clean (Noise.unroll e.circuit)
  c.zip ((Noise.steps given c).getD [])
variable {e w}

theorem asked_once (course : e.course = some w) : e.asked = e.askedOf w := by
  unfold asked askedOf after afterOf given givenOf outputs size
  rw [course]
  rfl

/-- **The circuit with noise is that of the calls**, with a theorem for each part -/
theorem same_once {given : List (List Op)} (course : e.course = some w) (right : e.rightOf w = true) (runs : (Noise.steps given (Noise.clean (Noise.unroll e.circuit))).isSome = true)
    (operations : fitsInLine (n := n) e.marks w.done (e.linesOf given) = true) (time : (!e.rests || timeInLine (n := n) w.done (e.linesOf given)) = true) : e.same given = true := by
  refine same_of ?_
  obtain ⟨s, hs⟩ := Option.isSome_iff_exists.1 runs
  unfold linesOf at operations time
  unfold rightOf afterOf at right
  unfold sameInLine named after outputs size
  simp only [hs, Option.getD_some] at operations time
  simp only [course, hs, Option.map_some, Option.getD_some, operations, time, Bool.and_true]
  exact right
end Experiment
end LogicalQ
