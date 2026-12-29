import LogicalQ.BridgeSteps
import LogicalQ.BridgeMemory
/-!
# An assertion about a memory, for every number of rounds
-/
namespace LogicalQ
open ScalerCore.Clifford (Op)
open Noise (Rate Sign Model Data Laps Asked Unequal Reading)
variable {n : ℕ}

/-- A memory with noise, whose number of rounds is a variable.  The decoder gets the changes of the checks from number `first` on, `more + 1` of them. -/
structure Stored (n : ℕ) where
  name : String
  range : List (List Rate)
  calls : ℕ → String
  memory : Memory n
  noise : Model
  data : Data
  resting : List ℕ
  laps : Laps
  first : ℕ
  more : ℕ
  ends : ℕ → List (Sign × Rate)
namespace Stored
variable (S : Stored n) (k : ℕ)

/-- `d`: the checks of the first round, the changes from round to round, and those from the last round to the end -/
def rows : List Row := .all "i" S.first S.more (fun i => .is (.part 1 i)) :: ((match k with
  | 0 => []
  | j + 1 => [.each "r" 0 j "i" S.first S.more fun r i => .xor (.is (.part 1 (S.memory.checks * r + i))) (.is (.part 1 (S.memory.checks * (r + 1) + i)))]) ++
  [.all "i" 0 S.more fun i => .is (.part 2 i)])
def call : Call n := { returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := S.calls (k + 1), takes := ["0"], program := .memory S.memory (k + 1) }
/-- **The assertion for `k + 1` rounds** -/
def at_ : Experiment n where
  name := S.name
  numbers := ["p"]
  range := S.range
  input := []
  event := .unequal (.is (.all 3)) (.is (.all 0))
  ends := S.ends (k + 1)
  runs := [{ calls := [S.call k] }]
  noise := S.noise
  data := S.data
  resting := S.resting
  circuit := S.laps.circuit k
  reads := .rows "d" (S.rows k)
  answer := ("c", 1)

/-- What the kernel finds: what the three parts of the program do alone, and the numbers of the results.  `before` results of a round are there before its first `tick`.  In a round, check `i` has the
result `checks[i].2`, and in the program this is the number `checks[i].1` of the last part.  At the end, `L` is the sum `value`, of the results `row`, the values of the checks are the sums `ends`, and `last`
says for each check of the basis, by its number and its place, which results are in its last change. -/
structure Local where
  a : Memory.Did
  b : Memory.Did
  c : Memory.Did
  before : ℕ
  checks : List (ℕ × ℕ)
  value : ℕ
  row : List ℕ
  ends : List ℕ
  last : List ((ℕ × ℕ) × List ℕ)

/-- **What the kernel checks about these numbers** -/
structure Fits (S : Stored n) (w : Local) : Prop where
  inputs : ∃ name, S.memory.start.inputs = [{ name, bits := [.sum 1] }]
  known : S.memory.start.known = 1
  timed : S.memory.timed = true
  regular : S.memory.regular = true
  loose : S.memory.part2.all Circuit.loose = true ∧ S.memory.part3.all Circuit.loose = true
  first : Memory.does S.memory.part1 [.value false] = some w.a
  round : Memory.does S.memory.part2 [] = some w.b
  last : Memory.does S.memory.part3 [] = some w.c
  sizes : w.a.results.length = S.memory.start.known + S.memory.start.circuit.size + w.before ∧ w.b.results.length = S.memory.round.circuit.size ∧ w.before ≤ S.memory.round.circuit.size ∧ 0 < w.b.size
  checks : (port S.memory.round.outputs 1).bits = w.checks.map fun x => .sum (x.1 * 2 ^ w.before)
  numbers : (w.checks.all fun x => decide (readIn w.b.results x.1 = some [x.2] ∧ readIn w.c.results x.1 = some [x.2] ∧ x.2 < w.b.size)) = true
  value : (port S.memory.finish.outputs 0).bits = [.sum w.value]
  row : readIn w.c.results (w.value * 2 ^ (S.memory.round.circuit.size - w.before)) = some w.row
  ends : (port S.memory.finish.outputs 1).bits = w.ends.map .sum
  basis : S.memory.basis.zipIdx = w.last.map (·.1)
  changes : (w.last.all fun x => decide (readIn w.c.results ((w.checks.getD x.1.1 (0, 0)).1 ^^^ w.ends.getD x.1.2 0 * 2 ^ (S.memory.round.circuit.size - w.before)) = some x.2)) = true

variable {S} {k}
/-- What is known after the call: the bits of its three outputs -/
def told (S : Stored n) (k : ℕ) (O : List (List Op)) (N : ℕ) (l s e : List Cond) : Course n where
  known := [⟨"L", none, { name := "L", bits := l }⟩, ⟨"s", none, { name := "s", columns := S.memory.checks, bits := s }⟩, ⟨"e", none, { name := "e", bits := e }⟩]
  size := N
  done := [⟨O.map joined, some [], some ((S.memory.round.inputs.flatMap (·.qubits)).map (·.val), turnsOf (S.memory.turns (k + 1)) [.value false] 0)⟩]

/-- The bits of the three outputs, as the program has them -/
def bitsL (S : Stored n) (k : ℕ) : List Cond := (port S.memory.finish.outputs 0).bits.map fun c : Cond => c.later (S.memory.before (k + 1))
def bitsS (S : Stored n) (k : ℕ) : List Cond := (List.range (k + 1)).flatMap fun t => (port S.memory.round.outputs 1).bits.map fun c : Cond => c.later (S.memory.before t)
def bitsE (S : Stored n) (k : ℕ) : List Cond := S.memory.basis.zipIdx.map fun (i, j) => Cond.xor ((S.memory.result i).later (S.memory.before k)) ((S.memory.last j).later (S.memory.before (k + 1)))

/-- What a call of the memory gives, when the bits of its outputs are known -/
theorem go_eq (S : Stored n) {k : ℕ} {name : String} (inputs : S.memory.start.inputs = [{ name, bits := [.sum 1] }]) (one : S.memory.start.known = 1) (timed : S.memory.timed = true) {O : List (List Op)} {r : List Result} {N : ℕ}
    (ops : opsOf (S.memory.steps (k + 1)) [.value false] 0 = some (O, r, N)) {l s e : List Cond}
    (hl : (S.bitsL k).mapM (Cond.numbered r) = some l) (hs : (S.bitsS k).mapM (Cond.numbered r) = some s) (he : (S.bitsE k).mapM (Cond.numbered r) = some e) :
    (S.at_ k).course = some (S.told k O N l s e) := by
  have fits : (Body.memory S.memory (k + 1)).fits = true := decide_eq_true (Memory.steps_right timed (k + 1))
  have ins : (S.memory.program (k + 1)).inputs = [{ name, bits := [.sum 1] }] := inputs
  have known : (S.memory.program (k + 1)).known = 1 := one
  have start : (S.at_ k).course = (S.call k).go none { known := [] } := by
    have none' : ((S.at_ k).inputs.filter fun p => !p.qubits.isEmpty) = [] := by
      show ((called ["0"] (S.memory.program (k + 1)).inputs).filter (·.name ≠ "0")).filter _ = []
      rw [ins]; rfl
    show (List.foldlM _ _ [_]) = _
    simp only [none', List.foldlM_cons, List.foldlM_nil, Turns.go, bind_pure, List.map_nil]
  rw [start, Call.go]
  simp only [call, Body.whole, ins, known, fits, Body.steps]
  show (opsOf (S.memory.steps (k + 1)) [.value false] 0).bind _ = _
  rw [ops, Option.bind_some]
  show Option.bind (Option.bind ((S.bitsL k).mapM (Cond.numbered r)) _) _ = _
  rw [hl, Option.bind_some]
  show Option.bind (Option.bind ((S.bitsS k).mapM (Cond.numbered r)) _) _ = _
  rw [hs, Option.bind_some]
  show Option.bind (Option.bind ((S.bitsE k).mapM (Cond.numbered r)) _) _ = _
  rw [he, Option.bind_some]
  rfl

/-! ## The bits of the outputs, as numbers of results -/

theorem mapM_all {α β γ : Type} {f : α → β} {g : β → Option γ} {h : α → γ} : ∀ {l : List α}, (∀ x ∈ l, g (f x) = some (h x)) → (l.map f).mapM g = some (l.map h)
  | [], _ => rfl
  | a :: l, all => by
    rw [List.map_cons, List.mapM_cons, all a List.mem_cons_self, mapM_all fun x hx => all x (List.mem_cons_of_mem _ hx)]; rfl
theorem mapM_flatMap {α β γ : Type} {f : α → List β} {g : β → Option γ} {h : α → List γ} : ∀ {l : List α}, (∀ x ∈ l, (f x).mapM g = some (h x)) → (l.flatMap f).mapM g = some (l.flatMap h)
  | [], _ => rfl
  | a :: l, all => by
    rw [List.flatMap_cons, List.mapM_append, all a List.mem_cons_self, mapM_flatMap fun x hx => all x (List.mem_cons_of_mem _ hx)]; rfl

theorem numbered_sum {r : List Result} {x : ℕ} {l : List ℕ} (h : numbersOf x r = some (l, false)) : Cond.numbered r (.sum x) = some (.sum (sumOf l)) := by
  simp only [Cond.numbered, Cond.xors, Option.bind_some, h, Option.map_some]; rfl
theorem numbered_xor {r : List Result} {x y : ℕ} {l : List ℕ} (h : numbersOf (x ^^^ y) r = some (l, false)) : Cond.numbered r (.xor (.sum x) (.sum y)) = some (.sum (sumOf l)) := by
  simp only [Cond.numbered, Cond.xors, Option.bind_some, Option.map_some, h]; rfl

theorem xor_mul_pow (a b i : ℕ) : (a ^^^ b) * 2 ^ i = a * 2 ^ i ^^^ b * 2 ^ i := by simp only [← Nat.shiftLeft_eq, Nat.shiftLeft_xor_distrib]

variable {w : Local}
/-- The number of the first measurement in round `t` -/
def Local.at_ (w : Local) (t : ℕ) : ℕ := w.a.size + t * w.b.size
def Local.size (w : Local) (k : ℕ) : ℕ := w.at_ k + w.c.size

/-- A round in all results: what is before it, and what comes after it. -/
theorem track_window {t : ℕ} (h : t < k) : ∃ W, w.a.results ++ Memory.track w.a.size w.b w.c k =
    (w.a.results ++ (List.range t).flatMap fun u => w.b.results.map (·.after (w.at_ u))) ++ w.b.results.map (·.after (w.at_ t)) ++ W := by
  obtain ⟨j, rfl⟩ : ∃ j, k = t + (1 + j) := ⟨k - t - 1, by omega⟩
  refine ⟨((List.range j).flatMap fun u => w.b.results.map (·.after (w.at_ (t + (1 + u))))) ++ w.c.results.map (·.after (w.at_ (t + (1 + j)))), ?_⟩
  simp only [Memory.track, List.range_add, List.flatMap_append, List.map_append, List.flatMap_map, List.range_one, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_assoc, List.map_cons,
    List.map_nil, List.map_map, Nat.add_zero, Local.at_, Function.comp_def]

theorem length_rounds (c : ℕ) (h : w.b.results.length = c) (t : ℕ) : ((List.range t).flatMap fun u => w.b.results.map (·.after (w.at_ u))).length = t * c := by
  induction t with
  | zero => simp
  | succ t ih => rw [List.range_succ, List.flatMap_append, List.length_append, ih]; simp [h, Nat.succ_mul]

/-- **What is known after the memory**, for every number of rounds -/
theorem course_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).course = some (S.told k (w.a.ops ++ ((List.replicate k w.b.ops).flatten ++ w.c.ops)) (w.size k) [.sum (sumOf (w.row.map (w.at_ k + ·)))]
    ((List.range (k + 1)).flatMap fun t => w.checks.map fun x => .sum (sumOf [w.at_ t + x.2])) (w.last.map fun x => .sum (sumOf (x.2.map (w.at_ k + ·))))) := by
  obtain ⟨name, inputs⟩ := h.inputs
  obtain ⟨r, ops, all⟩ := Memory.opsOf_steps h.regular h.loose h.first h.round h.last k
  obtain ⟨la, lb, le, -⟩ := h.sizes
  set c := S.memory.round.circuit.size with hc
  have numbers := h.numbers
  simp only [List.all_eq_true, decide_eq_true_eq] at numbers
  have changes := h.changes
  simp only [List.all_eq_true, decide_eq_true_eq] at changes
  -- the place of a round in all results
  have place : ∀ t, (w.a.results ++ (List.range t).flatMap fun u => w.b.results.map (·.after (w.at_ u))).length = S.memory.before t + w.before := fun t => by
    rw [List.length_append, length_rounds c lb, la, Memory.before]; ring
  have lastly : r.reverse = (w.a.results ++ (List.range k).flatMap fun u => w.b.results.map (·.after (w.at_ u))) ++ w.c.results.map (·.after (w.at_ k)) ++ [] := by
    rw [all, List.append_nil, List.append_assoc]; rfl
  have next : S.memory.before (k + 1) = (c - w.before) + (S.memory.before k + w.before) := by
    have : S.memory.before (k + 1) = S.memory.before k + c := by simp only [Memory.before, ← hc]; ring
    omega
  refine S.go_eq inputs h.known h.timed ops ?_ ?_ ?_
  · rw [bitsL, h.value]
    refine mapM_all (l := [Cond.sum w.value]) (h := fun _ => _) fun x hx => ?_
    obtain rfl := List.mem_singleton.1 hx
    refine numbered_sum ?_
    have := numbersOf_window h.row (w.at_ k) _ _ r lastly
    rwa [place, Nat.mul_assoc, ← pow_add, ← next] at this
  · refine mapM_flatMap fun t ht => ?_
    rw [h.checks, List.map_map]
    refine mapM_all fun x hx => ?_
    obtain ⟨one, two, -⟩ := numbers x hx
    refine numbered_sum ?_
    rcases Nat.lt_or_ge t k with less | more
    · obtain ⟨W, e⟩ := track_window (w := w) less
      have := numbersOf_window one (w.at_ t) _ _ r (all.trans e)
      rw [place, Nat.add_comm, pow_add, ← Nat.mul_assoc] at this
      exact this
    · obtain rfl : t = k := by have := List.mem_range.1 ht; omega
      have := numbersOf_window two (w.at_ t) _ _ r lastly
      rw [place, Nat.add_comm, pow_add, ← Nat.mul_assoc] at this
      exact this
  · rw [bitsE, h.basis, List.map_map]
    refine mapM_all fun x hx => ?_
    have e1 : S.memory.result x.1.1 = .sum ((w.checks.getD x.1.1 (0, 0)).1 * 2 ^ w.before) := by
      rw [Memory.result, h.checks, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
      cases w.checks[x.1.1]? <;> simp
    have e2 : S.memory.last x.1.2 = .sum (w.ends.getD x.1.2 0) := by
      rw [Memory.last, h.ends, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
      cases w.ends[x.1.2]? <;> simp
    have := numbersOf_window (changes x hx) (w.at_ k) _ _ r lastly
    rw [place, xor_mul_pow] at this
    simp only [Function.comp_apply, e1, e2, Cond.later]
    refine numbered_xor ?_
    have same (u v : ℕ) : u * 2 ^ w.before * 2 ^ S.memory.before k ^^^ v * 2 ^ S.memory.before (k + 1) = u * 2 ^ (S.memory.before k + w.before) ^^^ v * 2 ^ (c - w.before) * 2 ^ (S.memory.before k + w.before) := by
      rw [next]; congr 1 <;> ring
    rw [same]
    exact this
end Stored
end LogicalQ
