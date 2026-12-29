import LogicalQ.Repeat
import LogicalQ.Text
/-!
# H-loop: a memory with any number of rounds, and a loop invariant

    { (−1)^x }  start    { Z̄ }          { 1 }     start    { S[i] }                                     for the checks i that are known
    { Z̄ }       round    { Z̄ }          { S[i] }  round    { (−1)^s[i] }      after it, S[i] = (−1)^s[i]
    { Z̄ }       read out { (−1)^L }     { S[i] }  read out { (−1)^c[i] }                                 for the checks i of the basis
    ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    { (−1)^x }  start ; repeat n { round } ; read out  { (−1)^L }                                         for every n ≥ 1
    { 1 }       start ; repeat n { round } ; read out  { (−1)^s[0, i] }, { (−1)^(s[r − 1, i] ⊕ s[r, i]) }, { (−1)^(s[n − 1, i] ⊕ c[i]) }

**The invariant**: after `k` rounds, `Z̄ = (−1)^x`, and each check has the value of its last result.  So one proof for each of the three parts is
enough, whatever `n` is, and the proof has the size of one round.  With X̄ in the place of Z̄ it is the same.

`Memory` are the three parts, `Memory.program n` is the program, `Memory.spec n` is what it promises, and `Memory.meets` is the theorem.
`Memory.steps n` are the time steps of the program, for the noise, and `Memory.steps_right` says that they are its circuit.
-/
namespace LogicalQ
variable {q : ℕ}
deriving instance DecidableEq for Letter, Place, Bit, Term
deriving instance DecidableEq for Cond
deriving instance DecidableEq for Circuit

/-- Some lines of a specification alone -/
theorem Program.Meets.mono {p : Program q} {spec some : List (Term × Term)} (h : p.Meets spec) (part : some.all (· ∈ spec) = true) : p.Meets some :=
  fun r hr ψ good t K run => ⟨(h r hr ψ good t K run).1, fun f hf => (h r hr ψ good t K run).2 f (by simpa using List.all_eq_true.1 part f hf)⟩

/-- The parts of a memory: the preparation, one round, and the last measurements.  The block is the first thing that they take and give. -/
structure Memory (q : ℕ) where
  /-- The bits `x` go in, and the block comes out. -/
  start : Program q
  /-- The block goes in.  The block comes out, and the results `s` of all its checks. -/
  round : Program q
  /-- The block goes in.  The bits `L` come out, and the values `c` of the checks of the basis. -/
  finish : Program q
  /-- X̄ instead of Z̄ -/
  X : Bool
  /-- The logical qubits: `none` for `Z̄(q)`, if there is only one, and `some j` for `Z̄[j](q)` -/
  logical : List (Option ℕ)
  /-- The checks that the last measurements read -/
  basis : List ℕ
  /-- The checks that have a value after the preparation.  They are the same ones if all qubits begin in the basis of the last measurements.  If a state is injected, they are others. -/
  known : List ℕ := basis
  /-- The checks whose results are compared from round to round -/
  compared : List ℕ
  /-- The three parts once more, in time: some commands, or `none` for a `tick` -/
  startTime : List (Option (Circuit q))
  roundTime : List (Option (Circuit q))
  finishTime : List (Option (Circuit q))
  /-- Is there a `tick` between two rounds? -/
  between : Bool

/-- `a` or `a[j]`, where `a` is the name number `p` -/
def Place.of (p : ℕ) : Option ℕ → Place
  | none => .all p
  | some j => .part p j

namespace Memory
variable (m : Memory q)

/-! ## The program and what it promises -/

/-- `Z̄[j](q)`, or `X̄[j](q)` -/
def bar (j : Option ℕ) : Term := if m.X then .xbar j 0 else .zbar j 0
/-- How many checks there are -/
def checks : ℕ := (port m.round.outputs 1).bits.length
/-- `s[i]` of one round, and `c[j]` of the last measurements -/
def result (i : ℕ) : Cond := (port m.round.outputs 1).bits.getD i (.sum 0)
def last (j : ℕ) : Cond := (port m.finish.outputs 1).bits.getD j (.sum 0)
/-- How many results there are before the round number `r` -/
def before (r : ℕ) : ℕ := r * m.round.circuit.size + (m.start.known + m.start.circuit.size)

/-- **`start ; repeat n { round } ; read out`**.  Its bits are `L`, the table `s`, and `e[j] = s[n − 1, i] ⊕ c[j]`, where `i` is the check
number `j` of the basis. -/
def program (n : ℕ) : Program q where
  circuit := .seq m.start.circuit
    (.seq ((m.round.circuit.times n).later (m.start.known + m.start.circuit.size)) (m.finish.circuit.later (m.before n)))
  inputs := m.start.inputs
  known := m.start.known
  outputs := [
    { name := "L", bits := (port m.finish.outputs 0).bits.map (·.later (m.before n)) },
    { name := "s", columns := m.checks,
      bits := (List.range n).flatMap fun r => (port m.round.outputs 1).bits.map (·.later (m.before r)) },
    { name := "e",
      bits := m.basis.zipIdx.map fun (i, j) => .xor ((m.result i).later (m.before (n - 1))) ((m.last j).later (m.before n)) }]

/-- `s[r, i]` is 0, and so on -/
def zero (e : Bit) : Term × Term := (.one, .sign e)
/-- What the program promises for `n` rounds -/
def spec (n : ℕ) : List (Term × Term) :=
  (m.logical.map fun j => (.sign (.is (.of 0 j)), .sign (.is (.of 0 j)))) ++
  (m.known.map fun i => zero (.is (.part 1 i))) ++
  ((List.range (n - 1)).flatMap fun r => m.compared.map fun i =>
    zero (.xor (.is (.part 1 (r * m.checks + i))) (.is (.part 1 ((r + 1) * m.checks + i))))) ++
  (List.range m.basis.length).map fun j => zero (.is (.part 2 j))

/-! ## Time steps -/

/-- The commands from one `tick` to the next one -/
def cut : List (Option (Circuit q)) → List (Circuit q)
  | [] => [.skip]
  | none :: l => .skip :: cut l
  | some c :: l => match cut l with
    | [] => [c]
    | d :: l => .seq c d :: l
/-- The same part of a program after `N` results -/
def moved (N : ℕ) (l : List (Option (Circuit q))) : List (Option (Circuit q)) := l.map (·.map (·.later N))
/-- **The time steps of `n` rounds**: the commands in one step happen together. -/
def steps (n : ℕ) : List (Circuit q) := cut <|
  m.startTime ++
  ((List.range n).flatMap fun r => (if m.between && 0 < r then [none] else []) ++ moved (m.before r) m.roundTime) ++
  moved (m.before n) m.finishTime
/-- **The time steps, cut where a round begins**: those of the preparation, of each round, and of the last round with the last measurements. -/
def turns (n : ℕ) : List (List (Circuit q)) :=
  let round := fun r => cut (moved (m.before r) m.roundTime)
  let last := cut (moved (m.before n) m.finishTime)
  match n with
  | 0 => [cut m.startTime ++ last]
  | k + 1 => cut m.startTime :: (List.range k).map round ++ [round k ++ last]
/-- The circuit that people get, with its time steps.  Two results never have the same name. -/
def shown (names : List (ℕ × String)) : List (Circuit q) → ℕ → List String
  | [], _ => []
  | [c], first => c.lines names first
  | c :: l, first => c.lines names first ++ "TICK" :: shown names l (first + c.size)
def reads (n : ℕ) (names : List (ℕ × String)) (lines : List String) : Bool :=
  (names.map (·.2)).Nodup ∧ shown names (m.steps n) m.start.known = lines

/-- The commands of a circuit, one after the other -/
def _root_.LogicalQ.Circuit.flat : Circuit q → List (Circuit q)
  | .seq c d => c.flat ++ d.flat
  | .skip => []
  | c => [c]
def flat (l : List (Option (Circuit q))) : List (Circuit q) := l.flatMap fun c => (c.map Circuit.flat).getD []
/-- The parts in time have the commands of the parts. -/
def timed : Bool :=
  flat m.startTime = m.start.circuit.flat && flat m.roundTime = m.round.circuit.flat && flat m.finishTime = m.finish.circuit.flat

/-! ## What the parts promise -/

def begins : List (Term × Term) :=
  (m.logical.map fun j => (.sign (.is (.of 0 j)), m.bar j)) ++ m.known.map fun i => (.one, .check i 0)
def keeps : List (Term × Term) :=
  (m.logical.map fun j => (m.bar j, m.bar j)) ++ (List.range m.checks).map fun i => (.check i 0, .sign (.is (.part 1 i)))
def ends : List (Term × Term) :=
  (m.logical.map fun j => (m.bar j, .sign (.is (.of 0 j)))) ++ m.basis.zipIdx.map fun (i, j) => (.check i 0, .sign (.is (.part 1 j)))

/-- The same block: the same qubits, and the same operators -/
def same (a b : Port q) : Bool := a.qubits = b.qubits && a.code = b.code
/-- The parts fit together.  Nothing is known about the checks of the block before a round, and after it they have the values `s[i]`. -/
def fits : Bool :=
  m.round.known = 0 && m.finish.known = 0 &&
  (LogicalQ.checks m.round.inputs).isEmpty && (LogicalQ.checks m.finish.inputs).isEmpty &&
  same (port m.start.outputs 0) (port m.round.inputs 0) && same (port m.round.outputs 0) (port m.round.inputs 0) &&
  same (port m.finish.inputs 0) (port m.round.inputs 0) &&
  decide ((port m.round.outputs 0).signs = .bits 1) && 0 < m.round.outputs.length &&
  ((port m.round.outputs 0).code.map (·.S.length)) = some m.checks &&
  m.round.circuit.near 0 && m.finish.circuit.near 0 &&
  (port m.round.outputs 1).bits.all (·.low m.round.circuit.size) &&
  (port m.finish.outputs 0).bits.all (·.low m.finish.circuit.size) && (port m.finish.outputs 1).bits.all (·.low m.finish.circuit.size) &&
  (port m.finish.outputs 1).bits.length = m.basis.length &&
  m.basis.all (· < m.checks) && m.compared.all (· < m.checks) && m.known.all (· < m.checks)

/-! ## Why -/

section
variable {n : ℕ}
theorem _root_.LogicalQ.Cond.later_later (a b : ℕ) (e : Cond) : (e.later a).later b = e.later (a + b) := by
  induction e with
  | sum k => simp only [Cond.later, pow_add, mul_assoc]
  | _ => simp_all [Cond.later]
theorem _root_.LogicalQ.Cond.near_low {N : ℕ} (M j : ℕ) (e : Cond) (h : e.low N = true) : (e.later M).near j = true := by
  induction e with
  | back k => simp [Cond.low] at h
  | _ => simp_all [Cond.low, Cond.later, Cond.near]
theorem _root_.LogicalQ.Cond.near_later (M j : ℕ) (e : Cond) : (e.later M).near j = e.near j := by
  induction e <;> simp_all [Cond.later, Cond.near]
theorem _root_.LogicalQ.Cond.near_more {i j : ℕ} (l : i ≤ j) (e : Cond) (h : e.near i = true) : e.near j = true := by
  induction e with
  | back k => simp only [Cond.near, decide_eq_true_eq] at h ⊢; omega
  | _ => simp_all [Cond.near]
theorem _root_.LogicalQ.Circuit.near_later (M : ℕ) (c : Circuit n) : ∀ j, (c.later M).near j = c.near j := by
  induction c <;> intro j <;> simp_all [Circuit.later, Circuit.near, Cond.near_later, Circuit.size_later]
theorem _root_.LogicalQ.Circuit.near_more (c : Circuit n) : ∀ {i j : ℕ}, i ≤ j → c.near i = true → c.near j = true := by
  induction c with
  | seq c d hc hd => intro i j l h; simp only [Circuit.near, Bool.and_eq_true] at h ⊢; exact ⟨hc l h.1, hd (by omega) h.2⟩
  | ite e c d hc hd =>
    intro i j l h; simp only [Circuit.near, Bool.and_eq_true] at h ⊢; exact ⟨⟨e.near_more l h.1.1, hc l h.1.2⟩, hd l h.2⟩
  | _ => intros; rfl
theorem _root_.LogicalQ.Circuit.near_times {c : Circuit n} (h : c.near 0 = true) : ∀ k, (c.times k).near 0 = true
  | 0 => rfl
  | k + 1 => by
    simp only [Circuit.times, Circuit.near, Bool.and_eq_true, Circuit.near_later]
    exact ⟨Circuit.near_times h k, c.near_more (by omega) h⟩

/-- −1 or 1 -/
def sg (b : Bool) : ℂ := if b then -1 else 1
theorem sg_twice (b : Bool) (φ : State n) : sg b • sg b • φ = φ := by cases b <;> simp [sg]
theorem sg_xor (a b : Bool) : sg (a ^^ b) = sg a * sg b := by cases a <;> cases b <;> simp [sg]
theorem op_sign (ports : List (Port n)) (t : Record) (e : Bit) (φ : State n) : (Term.sign e).op ports t φ = sg (e.at ports t) • φ := by
  simp only [Term.op, sg]; split <;> simp
/-- A logical operator and a check of the block `p` -/
def B (m : Memory n) (p : Port n) (j : Option ℕ) : Oper n := (p.word (if m.X then Rows.X else Rows.Z) (j.getD 0)).pauli.op
def C (p : Port n) (i : ℕ) : Oper n := (p.word Rows.S i).pauli.op
theorem op_bar (m : Memory n) (ports : List (Port n)) (t : Record) (j : Option ℕ) : (m.bar j).op ports t = m.B (port ports 0) j := by
  unfold bar B; cases m.X <;> rfl
theorem word_same {a b : Port n} (h : same a b = true) (row : (c : Rows) → List (Word c.k)) (i : ℕ) : a.word row i = b.word row i := by
  simp only [same, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold Port.word; rw [h.1, h.2]
theorem B_same {m : Memory n} {a b : Port n} (h : same a b = true) (j : Option ℕ) : m.B a j = m.B b j := by unfold B; rw [word_same h]
theorem C_same {a b : Port n} (h : same a b = true) (i : ℕ) : C a i = C b i := by unfold C; rw [word_same h]

theorem check_mem {ports : List (Port n)} {c i : ℕ} (there : 0 < ports.length) (signs : (port ports 0).signs = .bits 1)
    (size : (port ports 0).code.map (·.S.length) = some c) (h : i < c) :
    Term.mul (.sign (.is (.part 1 i))) (.check i 0) ∈ LogicalQ.checks ports := by
  obtain ⟨b, l, rfl⟩ := List.exists_cons_of_length_pos there
  have e : port (b :: l) 0 = b := rfl
  rw [e] at signs size
  obtain ⟨code, hc, hl⟩ := Option.map_eq_some_iff.1 size
  rw [LogicalQ.checks, List.zipIdx_cons, List.flatMap_cons]
  refine List.mem_append_left _ ?_
  simp only [hc, signs]
  exact List.mem_map.2 ⟨i, List.mem_range.2 (hl ▸ h), rfl⟩

theorem bits_later {l : List Cond} {N : ℕ} (low : l.all (·.low N) = true) (v s : Record) (i : ℕ) :
    (((l.map (·.later s.length))[i]?).toList).any (·.at (v ++ s)) = ((l[i]?).toList).any (·.at v) := by
  rw [List.getElem?_map]
  cases h : l[i]? with
  | none => rfl
  | some e =>
    have := List.all_eq_true.1 low e (List.mem_of_getElem? h)
    have near : e.near v.length = true := by simpa [Cond.near_later] using e.near_low 0 v.length this
    simp [Cond.later_right s e near]
theorem all_later {l : List Cond} {N : ℕ} (low : l.all (·.low N) = true) (v s : Record) :
    (l.map (·.later s.length)).any (·.at (v ++ s)) = l.any (·.at v) := by
  rw [List.any_map, Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  refine exists_congr fun e => and_congr_right fun h => ?_
  have near : e.near v.length = true := by simpa [Cond.near_later] using e.near_low 0 v.length (List.all_eq_true.1 low e h)
  simp [Cond.later_right s e near]
end

variable {m}
/-- `K` does the first `k` rounds to the state `φ`, and `vs r` are the results of round `r`: **the invariant**, and what is known about the results. -/
structure Inv (m : Memory q) (x : Option ℕ → Bool) (φ : State q) (vs : ℕ → Record) (k : ℕ) (K : Oper q) : Prop where
  logical : ∀ j ∈ m.logical, m.B (port m.round.inputs 0) j (K φ) = sg (x j) • K φ
  first : k = 0 → ∀ i ∈ m.known, C (port m.round.inputs 0) i (K φ) = K φ
  now : ∀ r, r + 1 = k → ∀ i < m.checks, C (port m.round.inputs 0) i (K φ) = sg ((m.result i).at (vs r)) • K φ
  zero : 0 < k → ∀ i ∈ m.known, sg ((m.result i).at (vs 0)) • K φ = K φ
  two : ∀ r, r + 1 < k → ∀ i < m.checks, sg ((m.result i).at (vs r) ^^ (m.result i).at (vs (r + 1))) • K φ = K φ

theorem result_bits {i : ℕ} (h : i < m.checks) (v : Record) :
    ((port m.round.outputs 1).bits[i]?.toList).any (·.at v) = (m.result i).at v := by
  unfold checks at h; unfold result
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; simp

/-- **One more round** -/
theorem Inv.step (hr : m.round.Meets m.keeps) (ok : m.fits = true) {x φ vs k K} (h : m.Inv x φ vs k K) {v : Record} {L : Oper q}
    (run : Run m.round.circuit.prog [] v L) : m.Inv x φ (Function.update vs k v) (k + 1) (L * K) := by
  simp only [fits, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨known, -⟩, none⟩, -⟩, -⟩, same⟩, -⟩, signs⟩, there⟩, size⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, first⟩ := ok
  obtain ⟨out, lines⟩ := hr [] known.symm (K φ) (by simp [none]) v L run
  -- what the round says about each check: before it, and after it
  have old : ∀ i < m.checks, sg ((m.result i).at v) • L (K φ) = L (C (port m.round.inputs 0) i (K φ)) := fun i hi => by
    have := lines (.check i 0, .sign (.is (.part 1 i))) (List.mem_append_right _ (List.mem_map.2 ⟨i, List.mem_range.2 hi, rfl⟩))
    rw [op_sign] at this
    rw [← result_bits hi]; exact this
  have new : ∀ i < m.checks, C (port m.round.inputs 0) i (L (K φ)) = sg ((m.result i).at v) • L (K φ) := fun i hi => by
    have := out _ (check_mem there signs size hi)
    rw [Term.op, Module.End.mul_apply, op_sign] at this
    have e : (Bit.is (.part 1 i)).at m.round.outputs v = (m.result i).at v := result_bits hi v
    rw [e] at this
    rw [← C_same same]
    have := congrArg (sg ((m.result i).at v) • ·) this
    simp only [sg_twice] at this
    exact this
  have here : Function.update vs k v k = v := Function.update_self ..
  have there : ∀ r, r < k → Function.update vs k v r = vs r := fun r h => Function.update_of_ne (by omega) ..
  constructor
  · intro j hj
    have := lines (m.bar j, m.bar j) (List.mem_append_left _ (List.mem_map.2 ⟨j, hj, rfl⟩))
    simp only [op_bar] at this
    rw [B_same same] at this
    rw [Module.End.mul_apply, this, h.logical j hj, map_smul]
  · intro z; omega
  · intro r e i hi
    obtain rfl : r = k := by omega
    rw [here]; exact new i hi
  · intro _ i hi
    have hi' : i < m.checks := by simpa using List.all_eq_true.1 first i hi
    rcases Nat.eq_zero_or_pos k with rfl | pos
    · rw [here, Module.End.mul_apply, old i hi', h.first rfl i hi]
    · rw [there 0 pos, Module.End.mul_apply, ← map_smul, h.zero pos i hi]
  · intro r hr i hi
    rcases Nat.lt_or_ge (r + 1) k with less | more
    · rw [there r (by omega), there (r + 1) less, Module.End.mul_apply, ← map_smul, h.two r less i hi]
    · obtain rfl : k = r + 1 := by omega
      rw [there r (by omega), here, sg_xor, mul_smul, Module.End.mul_apply, old i hi, h.now r rfl i hi, map_smul, sg_twice]

/-- The results of all rounds: `s[i]` of round `r`, whatever is measured later -/
def Tells (m : Memory q) (vs : ℕ → Record) (k : ℕ) (u : Record) : Prop :=
  ∀ r < k, ∀ e : Cond, e.low m.round.circuit.size = true → ∀ w, (e.later (r * m.round.circuit.size)).at (w ++ u) = e.at (vs r)

/-- **After every number of rounds** -/
theorem after (hr : m.round.Meets m.keeps) (ok : m.fits = true) {x φ} (h : m.Inv x φ (fun _ => []) 0 1) {k u K}
    (run : Run (m.round.circuit.times k).prog [] u K) : ∃ vs, m.Tells vs k u ∧ m.Inv x φ vs k K := by
  have near : m.round.circuit.near 0 = true := by simp only [fits, Bool.and_eq_true] at ok; tauto
  refine Circuit.times_right near (I := fun k u K => ∃ vs, m.Tells vs k u ∧ m.Inv x φ vs k K) ⟨_, fun r h => absurd h (by omega), h⟩ ?_ run
  rintro k u K v L lu lv ⟨vs, tells, inv⟩ r
  refine ⟨_, fun i hi e low w => ?_, inv.step hr ok r⟩
  rcases Nat.lt_succ_iff_lt_or_eq.1 hi with less | rfl
  · rw [Function.update_of_ne (by omega), ← List.append_assoc]; exact tells i less e low _
  · rw [Function.update_self, ← lu]; exact Cond.low_right lv w u e low

/-- **H-loop.**  If the preparation, one round and the last measurements do what they promise, and if they fit together, then the memory with
`n` rounds does what it promises, for every `n ≥ 1`. -/
theorem meets (hs : m.start.Meets m.begins) (hr : m.round.Meets m.keeps) (hf : m.finish.Meets m.ends) (ok : m.fits = true) {n : ℕ}
    (pos : 0 < n) : (m.program n).Meets (m.spec n) := by
  have ok' := ok
  simp only [fits, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff] at ok'
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨-, known⟩, -⟩, none⟩, same₀⟩, -⟩, same₁⟩, -⟩, -⟩, -⟩, near⟩, near'⟩, low⟩, lowL⟩, lowe⟩, size⟩, basis⟩, compared⟩, first⟩ := ok'
  have basis' : ∀ i ∈ m.basis, i < m.checks := fun i hi => by simpa using List.all_eq_true.1 basis i hi
  have first' : ∀ i ∈ m.known, i < m.checks := fun i hi => by simpa using List.all_eq_true.1 first i hi
  have compared' : ∀ i ∈ m.compared, i < m.checks := fun i hi => by simpa using List.all_eq_true.1 compared i hi
  intro r₀ hr₀ ψ good t K run
  cases run with | seq r₁ run =>
  cases run with | seq r₂ r₃ =>
  rename_i s₀ K₀ t₁ K₁ K₂
  -- the results of the three parts
  have l₀ : s₀.length = m.start.known + m.start.circuit.size := by
    have known₀ : r₀.length = m.start.known := hr₀
    rw [Circuit.size_right _ r₁, known₀]
  rw [← l₀] at r₂
  obtain ⟨u, rfl, rounds⟩ := Circuit.later_right (u := []) _ (Circuit.near_times near n) r₂
  have lu : u.length = n * m.round.circuit.size := by simpa [Circuit.size_times] using Circuit.size_right _ rounds
  have l₁ : (u ++ s₀).length = m.before n := by rw [List.length_append, lu, l₀, before]
  rw [← l₁] at r₃
  obtain ⟨v, rfl, finish⟩ := Circuit.later_right (u := []) _ near' r₃
  -- the state after the preparation, after all rounds, and at the end
  obtain ⟨-, begins⟩ := hs r₀ hr₀ ψ good s₀ K₀ r₁
  have start : m.Inv (fun j => (Bit.is (.of 0 j)).at m.start.inputs r₀) (K₀ ψ) (fun _ => []) 0 1 := by
    refine ⟨fun j hj => ?_, fun _ i hi => ?_, fun r h => by omega, fun h => by omega, fun r h => by omega⟩
    · have := begins (.sign (.is (.of 0 j)), m.bar j) (List.mem_append_left _ (List.mem_map.2 ⟨j, hj, rfl⟩))
      simp only [op_bar, op_sign, map_smul] at this
      rw [← B_same same₀]; exact this
    · have := begins (.one, .check i 0) (List.mem_append_right _ (List.mem_map.2 ⟨i, hi, rfl⟩))
      rw [← C_same same₀]; exact this
  obtain ⟨vs, tells, inv⟩ := after hr ok start rounds
  obtain ⟨-, ends⟩ := hf [] known.symm (K₁ (K₀ ψ)) (by simp [none]) v K₂ finish
  -- the bits of the program
  have sL : ∀ j, (Bit.is (.of 0 j)).at (m.program n).outputs (v ++ (u ++ s₀)) = (Bit.is (.of 0 j)).at m.finish.outputs v := fun j => by
    cases j with
    | none => have := all_later lowL v (u ++ s₀); rw [l₁] at this; exact this
    | some j => have := bits_later lowL v (u ++ s₀) j; rw [l₁] at this; exact this
  have lowi : ∀ i < m.checks, (m.result i).low m.round.circuit.size = true := fun i hi => by
    have hi' : i < (port m.round.outputs 1).bits.length := hi
    unfold result; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi']
    exact List.all_eq_true.1 low _ (List.getElem_mem hi')
  have value : ∀ r < n, ∀ i < m.checks, ((m.result i).later (m.before r)).at (v ++ (u ++ s₀)) = (m.result i).at (vs r) := fun r hr i hi => by
    rw [← tells r hr _ (lowi i hi) v, before, ← Cond.later_later, ← l₀, ← List.append_assoc]
    exact Cond.later_right s₀ _ (Cond.near_low _ _ _ (lowi i hi))
  have ss : ∀ r < n, ∀ i < m.checks, (Bit.is (.part 1 (r * m.checks + i))).at (m.program n).outputs (v ++ (u ++ s₀)) = (m.result i).at (vs r) :=
    fun r hr i hi => by
      have at' : (port (m.program n).outputs 1).bits[r * m.checks + i]? = some ((m.result i).later (m.before r)) := by
        have := rounds_at (port m.round.outputs 1).bits (fun r e => Cond.later (m.before r) e) hi hr
        refine this.trans ?_
        have hi' : i < (port m.round.outputs 1).bits.length := hi
        unfold result; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi']; rfl
      have : (Bit.is (.part 1 (r * m.checks + i))).at (m.program n).outputs (v ++ (u ++ s₀)) =
        ((port (m.program n).outputs 1).bits[r * m.checks + i]?.toList).any (·.at (v ++ (u ++ s₀))) := rfl
      rw [this, at']; simp [value r hr i hi]
  have se : ∀ j (hj : j < m.basis.length), (Bit.is (.part 2 j)).at (m.program n).outputs (v ++ (u ++ s₀)) =
      ((m.result m.basis[j]).at (vs (n - 1)) ^^ (Bit.is (.part 1 j)).at m.finish.outputs v) := fun j hj => by
    have at' : (port (m.program n).outputs 2).bits[j]? =
        some (.xor ((m.result m.basis[j]).later (m.before (n - 1))) ((m.last j).later (m.before n))) := by
      change (m.basis.zipIdx.map _)[j]? = _
      simp [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hj]
    have : (Bit.is (.part 2 j)).at (m.program n).outputs (v ++ (u ++ s₀)) =
      ((port (m.program n).outputs 2).bits[j]?.toList).any (·.at (v ++ (u ++ s₀))) := rfl
    rw [this, at']
    have hj' : j < (port m.finish.outputs 1).bits.length := by omega
    have e : (m.last j).at v = (Bit.is (.part 1 j)).at m.finish.outputs v := by
      change _ = ((port m.finish.outputs 1).bits[j]?.toList).any (·.at v)
      unfold last; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj']; simp
    have lowj : (m.last j).low m.finish.circuit.size = true := by
      unfold last; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj']
      exact List.all_eq_true.1 lowe _ (List.getElem_mem hj')
    have near'' : (m.last j).near v.length = true := by simpa [Cond.near_later] using Cond.near_low 0 v.length _ lowj
    have last := Cond.later_right (u ++ s₀) (m.last j) near''
    rw [l₁] at last
    simp [Cond.at, value (n - 1) (by omega) _ (basis' _ (List.getElem_mem hj)), last, e]
  refine ⟨fun s hs => absurd hs (by simp [LogicalQ.checks, program]), fun f hf => ?_⟩
  simp only [spec, List.mem_append, List.mem_map, List.mem_flatMap, List.mem_range, zero] at hf
  have apply : (K₂ * K₁ * K₀) ψ = K₂ (K₁ (K₀ ψ)) := rfl
  rcases hf with ((⟨j, hj, rfl⟩ | ⟨i, hi, rfl⟩) | ⟨r, hr, i, hi, rfl⟩) | ⟨j, hj, rfl⟩
  · -- L = x
    have := ends (m.bar j, .sign (.is (.of 0 j))) (List.mem_append_left _ (List.mem_map.2 ⟨j, hj, rfl⟩))
    simp only [op_bar, op_sign] at this
    rw [B_same same₁, inv.logical j hj, map_smul] at this
    simp only [op_sign, map_smul, sL]
    exact this
  · -- the first round
    have := inv.zero pos i hi
    have e := ss 0 pos i (first' i hi)
    rw [Nat.zero_mul, Nat.zero_add] at e
    simp only [op_sign, e]
    change _ • K₂ (K₁ (K₀ ψ)) = K₂ (K₁ (K₀ ψ))
    rw [← map_smul, this]
  · -- two rounds
    have := inv.two r (by omega) i (compared' i hi)
    have e : (Bit.xor (.is (.part 1 (r * m.checks + i))) (.is (.part 1 ((r + 1) * m.checks + i)))).at (m.program n).outputs (v ++ (u ++ s₀)) =
        ((m.result i).at (vs r) ^^ (m.result i).at (vs (r + 1))) :=
      congrArg₂ xor (ss r (by omega) i (compared' i hi)) (ss (r + 1) (by omega) i (compared' i hi))
    simp only [op_sign, e]
    change _ • K₂ (K₁ (K₀ ψ)) = K₂ (K₁ (K₀ ψ))
    rw [← map_smul, this]
  · -- the last round and the last measurements
    have now := inv.now (n - 1) (by omega) _ (basis' _ (List.getElem_mem hj))
    have := ends (.check m.basis[j] 0, .sign (.is (.part 1 j))) (List.mem_append_right _ (List.mem_map.2 ⟨(m.basis[j], j), by
      simp [List.mem_zipIdx_iff_getElem?, List.getElem?_eq_getElem hj], rfl⟩))
    rw [op_sign] at this
    replace this : _ = K₂ (C (port m.finish.inputs 0) m.basis[j] (K₁ (K₀ ψ))) := this
    rw [C_same same₁, now, map_smul] at this
    simp only [op_sign, se j hj, sg_xor, mul_smul]
    change _ • _ • K₂ (K₁ (K₀ ψ)) = K₂ (K₁ (K₀ ψ))
    rw [this, sg_twice]

/-! ## The time steps are the circuit -/

theorem cut_flat : ∀ l : List (Option (Circuit q)), (cut l).flatMap Circuit.flat = flat l
  | [] => rfl
  | none :: l => by simpa [cut, flat, Circuit.flat] using cut_flat l
  | some c :: l => by
    have := cut_flat l
    have e : flat (some c :: l) = c.flat ++ flat l := rfl
    rw [e, ← this, cut]
    cases cut l <;> simp [Circuit.flat]
theorem flat_later (N : ℕ) : ∀ c : Circuit q, (c.later N).flat = c.flat.map (·.later N)
  | .seq c d => by simp only [Circuit.later, Circuit.flat, flat_later N c, flat_later N d, List.map_append]
  | .skip | .abort | .rot _ | .meas _ | .ite _ _ _ => rfl
theorem circuit_later_later (a b : ℕ) (c : Circuit q) : (c.later a).later b = c.later (a + b) := by
  induction c <;> simp_all [Circuit.later, Cond.later_later]
theorem flat_times (c : Circuit q) : ∀ k, (c.times k).flat = (List.range k).flatMap fun r => c.flat.map (·.later (r * c.size))
  | 0 => rfl
  | k + 1 => by rw [Circuit.times, Circuit.flat, flat_times c k, flat_later, List.range_succ, List.flatMap_append]; simp
theorem flat_append (l l' : List (Option (Circuit q))) : flat (l ++ l') = flat l ++ flat l' := List.flatMap_append
theorem flat_moved (N : ℕ) (l : List (Option (Circuit q))) : flat (moved N l) = (flat l).map (·.later N) := by
  induction l with
  | nil => rfl
  | cons c l ih =>
    have e : ∀ (c : Option (Circuit q)) l, flat (c :: l) = (c.map Circuit.flat).getD [] ++ flat l := fun _ _ => rfl
    rw [moved, List.map_cons, e, e, List.map_append, ← ih]
    cases c <;> simp [flat_later, moved]

/-- **All time steps, one after the other, are the circuit of the program.** -/
theorem steps_right (h : m.timed = true) (n : ℕ) : (m.steps n).flatMap Circuit.flat = (m.program n).circuit.flat := by
  simp only [timed, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨start, round⟩, finish⟩ := h
  have rounds : flat ((List.range n).flatMap fun r => (if m.between && 0 < r then [none] else []) ++ moved (m.before r) m.roundTime) =
      ((m.round.circuit.times n).later (m.start.known + m.start.circuit.size)).flat := by
    rw [flat_later, flat_times, List.map_flatMap, flat, List.flatMap_assoc]
    refine List.flatMap_congr fun r _ => ?_
    change flat _ = _
    have none : flat (if m.between && 0 < r then [Option.none] else [] : List (Option (Circuit q))) = [] := by split <;> rfl
    rw [flat_append, none, List.nil_append, flat_moved, round, List.map_map]
    exact List.map_congr_left fun c _ => (circuit_later_later _ _ c).symm
  rw [steps, cut_flat, flat_append, flat_append, rounds, flat_moved, start, finish, program, Circuit.flat, Circuit.flat, flat_later, List.append_assoc]
  rw [flat_later]
end Memory
end LogicalQ
