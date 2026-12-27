import LogicalQ.Block
import LogicalQ.Gates
import LogicalQ.Numbers
/-!
# Many lines at once

`Derivation.lean` proves one line `A ↦ B` of a specification, and goes through the whole circuit for it.  A round of checks of a large code has
hundreds of lines and thousands of gates.  So here 64 lines go backwards through the circuit together.  For every qubit there are two numbers.  Bit
`f` of the first one says whether the operator of the line `f` has an X there (or a Y), and the second one says the same for Z.  A gate changes a few
of these numbers, with one operation for all lines.

This works for Clifford gates, measurements of Pauli operators, Pauli corrections that depend on a sum of results, and shots that are discarded.

Nobody has to read this file.  It ends with `Many.meets`, which speaks only of things from `Circuit.lean`.
-/
namespace LogicalQ.Many
open Matrix
variable {n : ℕ}

/-! ## Operators on few qubits -/

/-- `i^(k + 2·m)`, times X on the qubits `xs`, times Z on the qubits `zs`. -/
structure Op where
  k : Bool
  m : Bool
  xs : List ℕ
  zs : List ℕ

def num (b : Bool) : ZMod 2 := if b then 1 else 0
theorem num_xor (a b : Bool) : num (a ^^ b) = num a + num b := by cases a <;> cases b <;> decide
def phase (a b : Bool) : ZMod 4 := (if a then 1 else 0) + if b then 2 else 0
/-- How often is a qubit in the list, modulo 2? -/
def spots (l : List ℕ) (r : Fin n) : ZMod 2 := (l.map fun q => if r.val = q then 1 else 0).sum
def Op.pauli (p : Op) : Pauli n := ⟨phase p.k p.m, spots p.xs, spots p.zs⟩
/-- `i p` -/
def Op.turn (p : Op) : Op := { p with k := !p.k, m := p.m ^^ p.k }
theorem Op.pauli_turn (p : Op) : (p.turn.pauli : Pauli n) = p.pauli.turn := by
  obtain ⟨k, m, xs, zs⟩ := p
  simp only [Op.pauli, turn, Pauli.turn, Pauli.mk.injEq, and_true]
  cases k <;> cases m <;> decide
/-- Are all its qubits there? -/
def Op.fits (n : ℕ) (p : Op) : Bool := p.xs.all (Nat.blt · n) && p.zs.all (Nat.blt · n)

theorem spots_dot (l : List ℕ) (h : ∀ q ∈ l, q < n) (g : ℕ → Bool) : spots l ⬝ᵥ (fun q : Fin n => num (g q)) = num (l.foldr (fun q b => g q ^^ b) false) := by
  induction l with
  | nil => simp [spots, dotProduct, num]
  | cons q l ih =>
    have e : (spots (q :: l) : Fin n → ZMod 2) = (fun r : Fin n => if r.val = q then 1 else 0) + spots l := by funext r; simp [spots]
    have hq : q < n := h q List.mem_cons_self
    rw [e, add_dotProduct, ih fun q m => h q (List.mem_cons_of_mem _ m), List.foldr_cons, num_xor]; congr 1
    rw [dotProduct, Finset.sum_eq_single (⟨q, hq⟩ : Fin n)]
    · simp
    · intro r _ ne; rw [if_neg fun e => ne (Fin.ext e), zero_mul]
    · simp

/-! ## What the lines are, somewhere in the circuit -/

/-- The operators of 64 lines.  Bit `64 · (q + 1) + f` of `X` and `Z` is for the qubit `q` and the line `f`; the lowest 64 bits of these numbers mean
nothing.  Bit `f` of `a` and `b` is the phase.  Each number in `ms` is for a result, the last one first: its bit `f` says whether the sign of the
line `f` depends on it. -/
structure At where
  X : ℕ
  Z : ℕ
  a : ℕ
  b : ℕ
  ms : List ℕ

def bit (X q f : ℕ) : Bool := X.testBit (64 * (q + 1) + f)
/-- The sum of the results that change the sign of the line `f`. -/
def sum : List ℕ → Record → ℕ → Bool
  | m :: ms, r :: t, f => (m.testBit f && r) ^^ sum ms t f
  | _, _, _ => false
def At.pauli (s : At) (f : ℕ) : Pauli n := ⟨phase (s.a.testBit f) (s.b.testBit f), fun q => num (bit s.X q f), fun q => num (bit s.Z q f)⟩
/-- The operator of the line `f`, if `t` are the results so far. -/
def At.want (s : At) (f : ℕ) (t : Record) : Oper n := ((s.pauli f).sg (sum s.ms t f)).op
/-- From the lines `s'` before the circuit to the lines `s` after it -/
def Good (c : Prog n) (s' s : At) : Prop := ∀ f < 64, Flow c (s'.want f) (s.want f)

theorem Good.seq {c d : Prog n} {r s t : At} (h : Good c r s) (k : Good d s t) : Good (.seq c d) r t := fun f l => (h f l).seq (k f l)
theorem Good.skip {s : At} : Good (n := n) .skip s s := fun _ _ => .skip

/-! ## Reading and writing -/

/-- `2 ^ 64` -/
abbrev Full : ℕ := 18446744073709551616
theorem full : Full = 2 ^ 64 := by norm_num

def place (q : ℕ) : ℕ := Nat.add (Nat.mul 64 q) 64
theorem place_eq (q : ℕ) : place q = 64 * (q + 1) := by change 64 * q + 64 = _; ring
def read (X : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun q _ r => Nat.xor (Nat.mod (Nat.shiftRight X (place q)) Full) r) l
/-- The kernel finds numbers by their lowest 64 bits, so these change, too. -/
def tag (M : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) M (fun _ _ _ => 0) l
def write (X M : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) X (fun q l r => Nat.xor r (Nat.xor (Nat.shiftLeft M (place q)) (tag M l))) l

theorem read_cons (X q : ℕ) (l : List ℕ) : read X (q :: l) = (X >>> place q % Full) ^^^ read X l := rfl
theorem write_cons (X M q : ℕ) (l : List ℕ) : write X M (q :: l) = write X M l ^^^ ((M <<< place q) ^^^ tag M l) := rfl
theorem read_less (X : ℕ) : ∀ l, read X l < 2 ^ 64
  | [] => by simp [read]
  | q :: l => by rw [read_cons, full]; exact Nat.xor_lt_two_pow (Nat.mod_lt _ (by norm_num)) (read_less X l)
theorem read_bit (X : ℕ) {f : ℕ} (h : f < 64) : ∀ l, (read X l).testBit f = l.foldr (fun q b => bit X q f ^^ b) false
  | [] => by simp [read]
  | q :: l => by
    rw [read_cons, full, Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, read_bit X h l, place_eq]; simp [h, bit]
theorem write_bit (X : ℕ) {M f : ℕ} (h : f < 64) (m : M < 2 ^ 64) (r : Fin n) :
    ∀ l, num (bit (write X M l) r f) = (if M.testBit f then spots l r else 0) + num (bit X r f)
  | [] => by simp [write, spots]
  | q :: l => by
    have ih := write_bit X h m r l
    have one : (M <<< place q).testBit (64 * (r.val + 1) + f) = (decide (r.val = q) && M.testBit f) := by
      rw [place_eq, Nat.testBit_shiftLeft]
      rcases lt_trichotomy r.val q with c | c | c
      · simp [show ¬ 64 * (q + 1) ≤ 64 * (r.val + 1) + f by omega, c.ne]
      · simp [c]
      · rw [Nat.testBit_lt_two_pow (m.trans_le (Nat.pow_le_pow_right two_pos (by omega)))]; simp [c.ne']
    have none : (tag M l).testBit (64 * (r.val + 1) + f) = false := by
      cases l
      · exact Nat.testBit_lt_two_pow (m.trans_le (Nat.pow_le_pow_right two_pos (by omega)))
      · exact Nat.zero_testBit _
    rw [bit, write_cons, Nat.testBit_xor, Nat.testBit_xor, none, Bool.xor_false, num_xor, one]
    change num (bit (write X M l) r f) + _ = _
    rw [ih]
    have e : (spots (q :: l) r : ZMod 2) = (if r.val = q then 1 else 0) + spots l r := by simp [spots]
    rw [e]; cases M.testBit f <;> by_cases c : r.val = q <;> simp [c, num] <;> ring

/-! ## A product with an operator, for some of the lines -/

/-- The lines in the set `M` are multiplied with `p`.  `u` is `read X p.zs`. -/
def At.mul (s : At) (p : Op) (u M : ℕ) : At where
  X := write s.X M p.xs
  Z := write s.Z M p.zs
  a := Nat.xor s.a (cond p.k M 0)
  b := Nat.xor (Nat.xor s.b (Nat.land M u)) (Nat.xor (cond p.k (Nat.land s.a M) 0) (cond p.m M 0))
  ms := s.ms

theorem At.mul_pauli {s : At} {p : Op} {M f : ℕ} (g : p.fits n = true) (h : f < 64) (m : M < 2 ^ 64) :
    ((s.mul p (read s.X p.zs) M).pauli f : Pauli n) = if M.testBit f then p.pauli.mul (s.pauli f) else s.pauli f := by
  simp only [Op.fits, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at g
  have dot : (p.pauli : Pauli n).z ⬝ᵥ (s.pauli f : Pauli n).x = num ((read s.X p.zs).testBit f) := by
    rw [read_bit _ h]; exact spots_dot p.zs g.2 fun q => bit s.X q f
  have x : ((s.mul p (read s.X p.zs) M).pauli f : Pauli n).x = fun r => (if M.testBit f then spots p.xs r else 0) + num (bit s.X r f) :=
    funext fun r => write_bit _ h m r _
  have z : ((s.mul p (read s.X p.zs) M).pauli f : Pauli n).z = fun r => (if M.testBit f then spots p.zs r else 0) + num (bit s.Z r f) :=
    funext fun r => write_bit _ h m r _
  have a : (s.mul p (read s.X p.zs) M).a.testBit f = (s.a.testBit f ^^ (p.k && M.testBit f)) := by
    change (s.a ^^^ cond p.k M 0).testBit f = _
    rw [Nat.testBit_xor]; cases p.k <;> simp
  have b : (s.mul p (read s.X p.zs) M).b.testBit f = ((s.b.testBit f ^^ (M.testBit f && (read s.X p.zs).testBit f)) ^^
      ((p.k && (s.a.testBit f && M.testBit f)) ^^ (p.m && M.testBit f))) := by
    change ((s.b ^^^ (M &&& read s.X p.zs)) ^^^ (cond p.k (s.a &&& M) 0 ^^^ cond p.m M 0)).testBit f = _
    simp only [Nat.testBit_xor, Nat.testBit_and]; cases p.k <;> cases p.m <;> simp
  refine Pauli.ext ?_ ?_ ?_
  · change phase _ _ = _
    rw [a, b]
    split <;> rename_i t
    · change _ = phase p.k p.m + phase (s.a.testBit f) (s.b.testBit f) + twice _
      rw [dot, t]
      generalize s.a.testBit f = a; generalize s.b.testBit f = b; generalize (read s.X p.zs).testBit f = u
      generalize p.k = k; generalize p.m = m
      revert a b u k m; decide
    · rw [Bool.not_eq_true] at t; simp [t]; rfl
  · rw [x]; cases M.testBit f
    · simp only [Bool.false_eq_true, if_false, zero_add]; rfl
    · rfl
  · rw [z]; cases M.testBit f
    · simp only [Bool.false_eq_true, if_false, zero_add]; rfl
    · rfl

/-- The lines that anticommute with `p`. -/
def At.against (s : At) (p : Op) : ℕ := Nat.xor (read s.X p.zs) (read s.Z p.xs)
theorem At.against_less (s : At) (p : Op) : s.against p < 2 ^ 64 := Nat.xor_lt_two_pow (read_less _ _) (read_less _ _)
theorem At.against_bit {s : At} {p : Op} {f : ℕ} (g : p.fits n = true) (h : f < 64) :
    (s.against p).testBit f = !(p.pauli : Pauli n).comm (s.pauli f) := by
  simp only [Op.fits, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at g
  have x : (p.pauli : Pauli n).z ⬝ᵥ (s.pauli f : Pauli n).x = num ((read s.X p.zs).testBit f) := by
    rw [read_bit _ h]; exact spots_dot p.zs g.2 fun q => bit s.X q f
  have z : (s.pauli f : Pauli n).z ⬝ᵥ (p.pauli : Pauli n).x = num ((read s.Z p.xs).testBit f) := by
    rw [read_bit _ h, dotProduct_comm]; exact spots_dot p.xs g.1 fun q => bit s.Z q f
  rw [Pauli.comm, x, z]
  change ((_ : ℕ) ^^^ (_ : ℕ)).testBit f = _
  rw [Nat.testBit_xor]
  generalize (read s.X p.zs).testBit f = u; generalize (read s.Z p.xs).testBit f = v
  revert u v; decide

/-! ## One command -/

theorem _root_.LogicalQ.Pauli.comm_sg' {n : ℕ} (b : Bool) (p q : Pauli n) : p.comm (q.sg b) = p.comm q := by cases b <;> rfl
theorem mul_sg' (b : Bool) (p q : Pauli n) : p.mul (q.sg b) = (p.mul q).sg b := by
  cases b
  · rfl
  · simp only [Pauli.sg, if_true, Pauli.mul, Pauli.neg, Pauli.mk.injEq, and_true]; ring
theorem turn_sg (b : Bool) (p : Pauli n) : (p.sg b).turn = p.turn.sg b := by
  cases b
  · rfl
  · simp only [Pauli.sg, if_true, Pauli.turn, Pauli.neg, Pauli.mk.injEq, and_true]; ring

/-- Before a rotation -/
def At.rot (s : At) (p : Op) : At := s.mul p.turn (read s.X p.zs) (s.against p)
theorem rot_right {s : At} {p : Op} (g : p.fits n = true) (sq : (p.pauli : Pauli n).good = true) : Good (.rot (p.pauli : Pauli n)) (s.rot p) s := by
  intro f h r t K run
  cases run
  have k := back_sound (B := fun t => .is ((s.pauli f : Pauli n).sg (sum s.ms t f))) (.rot (p.pauli : Pauli n)) (s := r) .rot
  simp only [back, sq, if_true, Pauli.comm_sg'] at k
  have e : ((s.rot p).pauli f : Pauli n) = if (s.against p).testBit f then p.turn.pauli.mul (s.pauli f) else s.pauli f :=
    At.mul_pauli (p := p.turn) g h (s.against_less p)
  rw [At.want, At.want, e, show (s.rot p).ms = s.ms from rfl]
  by_cases c : (p.pauli : Pauli n).comm (s.pauli f) = true
  · rw [if_pos c] at k
    rw [At.against_bit g h, c, Bool.not_true, if_neg Bool.false_ne_true]
    rcases k with k | ⟨b, e, k⟩
    · cases k
    · cases e; exact k
  · rw [if_neg c] at k
    rw [At.against_bit g h, Bool.eq_false_iff.2 c, Bool.not_false, if_pos rfl, Op.pauli_turn]
    rcases k with k | ⟨b, e, k⟩
    · cases k
    · cases e
      rw [k]; congr 2
      rw [mul_sg', turn_sg]; congr 1
      simp only [Pauli.mul, Pauli.turn, Pauli.mk.injEq, and_true]; ring

/-- Before a measurement: the lines whose sign depends on the result are multiplied with `p`. -/
def At.meas (s : At) (p : Op) (M : ℕ) (ms : List ℕ) : At := { s.mul p (read s.X p.zs) M with ms := ms }
theorem meas_right {s : At} {p : Op} {m : ℕ} {ms : List ℕ} (g : p.fits n = true) (sq : (p.pauli : Pauli n).good = true) (z : s.against p = 0)
    (e : s.ms = m :: ms ∨ s.ms = [] ∧ m = 0 ∧ ms = []) : Good (.meas (p.pauli : Pauli n)) (s.meas p (m % 2 ^ 64) ms) s := by
  intro f h
  have com : (p.pauli : Pauli n).comm (s.pauli f) = true := by
    have := At.against_bit (s := s) g h; rw [z, Nat.zero_testBit] at this; simpa using this.symm
  have bit : (m % 2 ^ 64).testBit f = m.testBit f := by rw [Nat.testBit_mod_two_pow]; simp [h]
  have now : ∀ r, ((s.meas p (m % 2 ^ 64) ms).want f r : Oper n) = ((if m.testBit f then p.pauli.mul (s.pauli f) else s.pauli f).sg (sum ms r f)).op := fun r => by
    rw [At.want]; congr 2
    refine (At.mul_pauli (s := s) g h (Nat.mod_lt _ (by norm_num))).trans ?_
    rw [bit]
  have later : ∀ v r, (s.want f (v :: r) : Oper n) = ((s.pauli f).sg ((m.testBit f && v) ^^ sum ms r f)).op := fun v r => by
    rw [At.want]; rcases e with e | ⟨e, rfl, rfl⟩ <;> rw [e] <;> simp [sum]
  have c0 : ∀ b, (p.pauli : Pauli n).op * ((s.pauli f).sg b).op = ((s.pauli f).sg b).op * p.pauli.op := fun b => by
    have := op_comm (p := (p.pauli : Pauli n)) (q := (s.pauli f).sg b); rwa [Pauli.comm_sg', if_pos com] at this
  refine Flow.meas (op_good sq) (fun r => ?_) fun r v => ?_
  · rw [now]; split
    · have := op_comm (p := (p.pauli : Pauli n)) (q := (p.pauli.mul (s.pauli f)).sg (sum ms r f))
      rwa [Pauli.comm_sg', if_pos (comm_mul com)] at this
    · exact c0 _
  · rw [now, later]
    cases t : m.testBit f
    · left; simp
    · right
      simp only [if_true, Bool.true_and]
      rw [← mul_sg', op_mul, ← mul_assoc, op_good sq, one_mul, Pauli.op_sg, Pauli.op_sg, smul_smul]; congr 1
      cases v <;> cases sum ms r f <;> simp

theorem At.mul_none (s : At) (p : Op) (u : ℕ) : s.mul p u 0 = s := by
  have w : ∀ X l, write X 0 l = X := fun X l => by
    induction l with
    | nil => rfl
    | cons q l ih => rw [write_cons, ih]; cases l <;> simp [tag]
  obtain ⟨X, Z, a, b, ms⟩ := s
  simp only [At.mul, w, At.mk.injEq, true_and, and_true]
  constructor
  · change a ^^^ cond p.k 0 0 = a; cases p.k <;> simp
  · change (b ^^^ (0 &&& u)) ^^^ (cond p.k (a &&& 0) 0 ^^^ cond p.m 0 0) = b; cases p.k <;> cases p.m <;> simp

/-- A half turn is the operator itself, up to a phase. -/
theorem half {P : Oper n} (sq : P * P = 1) :
    (((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - Complex.I • P)) * (((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - Complex.I • P)) = -Complex.I • P := by
  have two : ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ * ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ = 1 / 2 := by
    rw [← mul_inv, ← Complex.ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
  rw [smul_mul_smul_comm, two]
  simp only [sub_mul, mul_sub, one_mul, mul_one, smul_mul_smul_comm, sq, Complex.I_mul_I]; module

/-- A condition that is a sum of results: which ones, counted from the last one, and whether 1 is added. -/
def lin : Cond → Option (List ℕ × Bool)
  | .sum 0 => some ([], false)
  | .back k => some ([k], false)
  | .not e => (lin e).map fun x => (x.1, !x.2)
  | .xor e f => (lin e).bind fun x => (lin f).map fun y => (x.1 ++ y.1, x.2 ^^ y.2)
  | _ => none
def added (js : List ℕ) (r : Record) : Bool := js.foldr (fun j b => r.getD j false ^^ b) false
theorem added_append (i j : List ℕ) (r : Record) : added (i ++ j) r = (added i r ^^ added j r) := by
  induction i with
  | nil => simp [added]
  | cons k i ih => simp only [added, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]
theorem lin_right (r : Record) (e : Cond) : ∀ {x}, lin e = some x → e.at r = (added x.1 r ^^ x.2) := by
  have zero : value 0 r = false := by induction r <;> simp_all [value]
  induction e with
  | sum m => intro x h; cases m with
    | zero => cases h; simp [Cond.at, zero, added]
    | succ m => cases h
  | back k => intro x h; cases h; simp [Cond.at, added]
  | not e ih => intro x h; obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1 h; simp [Cond.at, ih hy]
  | xor e f ih jh =>
    intro x h; obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.1 h; obtain ⟨z, hz, rfl⟩ := Option.map_eq_some_iff.1 h
    simp only [Cond.at, ih hy, jh hz, added_append]
    cases added y.1 r <;> cases y.2 <;> cases added z.1 r <;> cases z.2 <;> rfl
  | _ => intro x h; cases h

/-- The signs of the lines in `M` depend on the result number `j`, too. -/
def bump (M : ℕ) : ℕ → List ℕ → List ℕ
  | 0, [] => [M]
  | 0, m :: ms => Nat.xor m M :: ms
  | j + 1, [] => 0 :: bump M j []
  | j + 1, m :: ms => m :: bump M j ms
theorem sum_bump (M f : ℕ) : ∀ (j : ℕ) (ms : List ℕ) (r : Record), sum (bump M j ms) r f = (sum ms r f ^^ (M.testBit f && r.getD j false))
  | 0, ms, [] => by cases ms <;> simp [bump, sum]
  | j + 1, ms, [] => by cases ms <;> simp [bump, sum]
  | 0, [], v :: r => by cases r <;> simp [bump, sum]
  | 0, m :: ms, v :: r => by
    have : (Nat.xor m M).testBit f = (m.testBit f ^^ M.testBit f) := Nat.testBit_xor ..
    simp only [bump, sum, this, List.getD_cons_zero]; cases m.testBit f <;> cases M.testBit f <;> cases v <;> cases sum ms r f <;> rfl
  | j + 1, [], v :: r => by simp only [bump, sum, sum_bump M f j [] r, List.getD_cons_succ, Nat.zero_testBit]; simp
  | j + 1, m :: ms, v :: r => by simp only [bump, sum, sum_bump M f j ms r, List.getD_cons_succ, Bool.xor_assoc]
def bumps (M : ℕ) (js ms : List ℕ) : List ℕ := js.foldr (bump M) ms
theorem sum_bumps (M f : ℕ) (r : Record) (ms : List ℕ) : ∀ js, sum (bumps M js ms) r f = (sum ms r f ^^ (M.testBit f && added js r))
  | [] => by simp [bumps, added]
  | j :: js => by
    have ih := sum_bumps M f r ms js
    simp only [bumps, List.foldr_cons, sum_bump, added] at ih ⊢; rw [ih]
    cases sum ms r f <;> cases M.testBit f <;> cases r.getD j false <;> simp

/-- Before `p`, if a sum of results is 1: the lines that anticommute with `p` get this sum as a sign. -/
def At.fix (s : At) (js : List ℕ) (c : Bool) (M : ℕ) : At := { s with b := cond c (Nat.xor s.b M) s.b, ms := bumps M js s.ms }
theorem At.fix_none (s : At) (js : List ℕ) (c : Bool) (f : ℕ) (r : Record) : ((s.fix js c 0).want f r : Oper n) = s.want f r := by
  have b : (s.fix js c 0).b = s.b := by cases c <;> [rfl; exact Nat.xor_zero _]
  simp only [At.want, At.pauli, b]
  rw [show (s.fix js c 0).ms = bumps 0 js s.ms from rfl, sum_bumps]; simp [At.fix]

theorem fix_right {s : At} {p : Op} {e : Cond} {js : List ℕ} {c : Bool} (g : p.fits n = true) (sq : (p.pauli : Pauli n).good = true)
    (l : ∀ r, s.against p = 0 ∨ e.at r = (added js r ^^ c)) :
    Good (.ite e.at (.seq (.seq (.rot (p.pauli : Pauli n)) (.rot p.pauli)) .skip) (.seq .skip .skip)) (s.fix js c (s.against p)) s := by
  intro f h r t K run
  have M := s.against_bit (f := f) g h
  -- what the line is before
  have now : ((s.fix js c (s.against p)).want f r : Oper n) = ((s.pauli f).sg (sum s.ms r f ^^ ((s.against p).testBit f && e.at r))).op := by
    rcases l r with z | l
    · rw [z, At.fix_none, Nat.zero_testBit, Bool.false_and, Bool.xor_false]; rfl
    · have b : (s.fix js c (s.against p)).b.testBit f = (s.b.testBit f ^^ (c && (s.against p).testBit f)) := by
        cases c
        · simp [At.fix]
        · change (s.b ^^^ s.against p).testBit f = _; rw [Nat.testBit_xor, Bool.true_and]
      have sign : ∀ a b x : Bool, phase a (b ^^ x) = phase a b + if x then 2 else 0 := by decide
      rw [At.want, show (s.fix js c (s.against p)).ms = bumps (s.against p) js s.ms from rfl, sum_bumps, l]
      have e : ((s.fix js c (s.against p)).pauli f : Pauli n) = (s.pauli f).sg (c && (s.against p).testBit f) := by
        simp only [At.pauli, b, sign]
        cases c && (s.against p).testBit f <;> simp [Pauli.sg, Pauli.neg, At.fix]
      rw [e, Pauli.sg_sg]; congr 2
      cases c <;> cases (s.against p).testBit f <;> cases added js r <;> cases sum s.ms r f <;> rfl
  rw [now]
  cases run with
  | yes x run =>
    cases run with | seq run end' =>
    cases end'
    cases run with | seq one two =>
    cases one; cases two
    have sq := op_good sq
    have com := op_comm (p := (p.pauli : Pauli n)) (q := (s.pauli f).sg (sum s.ms r f))
    rw [Pauli.comm_sg'] at com
    rw [x, Bool.and_true, one_mul, half sq, M, At.want]
    cases d : (p.pauli : Pauli n).comm (s.pauli f)
    · rw [d, if_neg Bool.false_ne_true] at com
      have : ((s.pauli f : Pauli n).sg (sum s.ms r f ^^ !false)).op = -((s.pauli f).sg (sum s.ms r f)).op := by
        rw [Bool.not_false, Bool.xor_true, ← op_neg]
        cases sum s.ms r f <;> simp [Pauli.sg, Pauli.neg]
        congr 1; simp only [Pauli.mk.injEq, and_true, add_assoc]; rw [show (2 + 2 : ZMod 4) = 0 from rfl, add_zero]
      have minus : ∀ a b : Oper n, a * -b = -(a * b) := fun a b => mul_neg a b
      rw [this, smul_mul_assoc, mul_smul_comm, minus, com, neg_neg]
    · rw [d, if_pos rfl] at com
      rw [Bool.not_true, Bool.xor_false]; simp only [smul_mul_assoc, mul_smul_comm, com]
  | no x run =>
    cases run with | seq one two =>
    cases one; cases two
    rw [x, Bool.and_false, Bool.xor_false, At.want]; simp

theorem discard_right {s : At} {e : Record → Bool} : Good (n := n) (.ite e (.seq (.seq .abort .skip) .skip) (.seq .skip .skip)) s s := by
  intro f _ r t K run
  cases run with
  | yes _ run => cases run with | seq run _ => cases run with | seq run _ => cases run
  | no _ run => cases run with | seq one two => cases one; cases two; simp

/-! ## The operators in the text of a circuit -/

def mask (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun q _ r => Nat.xor (Nat.pow 2 q) r) l
/-- How often is `r` in the list, modulo 2? -/
def has (l : List ℕ) (r : ℕ) : Bool := List.rec (motive := fun _ => Bool) false (fun q _ b => xor (Nat.beq r q) b) l
theorem same {a b : ℕ} : Nat.beq a b = true ↔ a = b := by rw [Nat.beq_eq]
theorem other {a b : ℕ} (h : a ≠ b) : Nat.beq a b = false := Bool.eq_false_iff.2 fun e => h (same.1 e)
theorem has_right (r : Fin n) : ∀ l, spots l r = num (has l r)
  | [] => by simp [spots, has, num]
  | q :: l => by
    have e : (spots (q :: l) r : ZMod 2) = (if r.val = q then 1 else 0) + spots l r := by simp [spots]
    rw [e, has_right r l, show has (q :: l) r = (Nat.beq r q ^^ has l r) from rfl, num_xor]; congr 1
    by_cases c : r.val = q
    · rw [if_pos c, same.2 c]; rfl
    · rw [if_neg c, other c]; rfl
theorem mask_bit (r : ℕ) : ∀ l, (mask l).testBit r = has l r
  | [] => by simp [mask, has]
  | q :: l => by
    change (2 ^ q ^^^ mask l).testBit r = (Nat.beq r q ^^ has l r)
    rw [Nat.testBit_xor, mask_bit r l, Nat.testBit_two_pow]; congr 1
    rw [Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq]; exact eq_comm

def Op.sound (p : Op) : Bool := p.k == List.rec (motive := fun _ => Bool) false (fun q _ b => xor (has p.xs q) b) p.zs
theorem Op.sound_right {p : Op} (g : p.fits n = true) (h : p.sound = true) : (p.pauli : Pauli n).good = true := by
  simp only [Op.fits, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at g
  have x : (spots p.xs : Fin n → ZMod 2) = fun q : Fin n => num (has p.xs q) := funext fun q => has_right q _
  have d : (spots p.zs : Fin n → ZMod 2) ⬝ᵥ spots p.xs = num p.k := by
    rw [x, spots_dot p.zs g.2, beq_iff_eq.1 h]; congr 1
    generalize p.zs = zs; induction zs with
    | nil => rfl
    | cons q l ih => rw [List.foldr_cons, ih]
  have two : ∀ {v : Fin n → ZMod 2}, v + v = 0 := fun {v} => funext fun q => CharTwo.add_self_eq_zero _
  refine decide_eq_true ?_
  simp only [Op.pauli, Pauli.mul, Pauli.one, d, two, Pauli.mk.injEq, and_true]
  cases p.k <;> cases p.m <;> decide

/-- Is `w` this operator? -/
def Op.is (p : Op) (w : Word n) : Bool := decide (w.a = phase p.k p.m) && Nat.beq w.x.toNat (mask p.xs) && Nat.beq w.z.toNat (mask p.zs)
theorem Op.is_right {p : Op} {w : Word n} (h : p.is w = true) : w.pauli = p.pauli := by
  simp only [Op.is, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at h
  refine Pauli.ext h.1.1 (funext fun q => ?_) (funext fun q => ?_)
  · change (if w.x.toNat.testBit q then 1 else 0) = spots p.xs q; rw [h.1.2, mask_bit, has_right]; rfl
  · change (if w.z.toNat.testBit q then 1 else 0) = spots p.zs q; rw [h.2, mask_bit, has_right]; rfl
def Op.ok (n : ℕ) (p : Op) (w : Word n) : Bool := p.is w && p.fits n && p.sound

/-! ## Commands -/

/-- What is done next with the lines, and then says whether everything is right. -/
abbrev Next := ℕ → ℕ → ℕ → ℕ → List ℕ → Bool
abbrev Move := ℕ → ℕ → ℕ → ℕ → List ℕ → Next → Bool
/-- If `f` says yes, then the lines go backwards through `c` to some others, and what is done next with these says yes. -/
def Sound (c : Prog n) (f : Move) : Prop :=
  ∀ s next, f s.X s.Z s.a s.b s.ms next = true → ∃ s' : At, next s'.X s'.Z s'.a s'.b s'.ms = true ∧ Good c s' s
/-- First `f`, then `g`: so `g` is the first one that the lines meet. -/
def also (f g : Move) : Move := fun X Z a b ms next => g X Z a b ms fun X Z a b ms => f X Z a b ms next
theorem Sound.seq {c d : Prog n} {f g : Move} (h : Sound c f) (k : Sound d g) : Sound (.seq c d) (also f g) := fun s next y =>
  have ⟨t, y, r⟩ := k s _ y
  have ⟨u, y, q⟩ := h t next y
  ⟨u, y, q.seq r⟩

/-- `At.mul`, if `M` is not empty -/
def mul (p : Op) (u M : ℕ) : Move := fun X Z a b ms next =>
  hold (write X M p.xs) fun X' => hold (write Z M p.zs) fun Z' => hold (Nat.xor a (cond p.k M 0)) fun a' =>
  hold (Nat.xor (Nat.xor b (Nat.land M u)) (Nat.xor (cond p.k (Nat.land a M) 0) (cond p.m M 0))) fun b' => next X' Z' a' b' ms
theorem mul_eq (p : Op) (u M : ℕ) (s : At) (next : Next) : mul p u M s.X s.Z s.a s.b s.ms next =
    next (s.mul p u M).X (s.mul p u M).Z (s.mul p u M).a (s.mul p u M).b (s.mul p u M).ms := by simp only [mul, hold_eq, At.mul]
/-- `f M` if there is a line in `M`, and else nothing changes. -/
def some' (M : ℕ) (none : Bool) (f : ℕ → Bool) : Bool := Nat.rec (motive := fun _ => Bool) none (fun k _ => f (Nat.succ k)) M
theorem some_eq (M : ℕ) (b : Bool) (f : ℕ → Bool) : some' M b f = if M = 0 then b else f M := by cases M <;> rfl

def rot (p : Op) : Move := fun X Z a b ms next =>
  hold (read X p.zs) fun u => some' (Nat.xor u (read Z p.xs)) (next X Z a b ms) fun M => mul p.turn u M X Z a b ms next
theorem rot_sound {p : Op} (g : p.fits n = true) (h : p.sound = true) : Sound (.rot (p.pauli : Pauli n)) (rot p) := by
  intro s next y
  refine ⟨s.rot p, ?_, rot_right g (Op.sound_right g h)⟩
  rw [rot, hold_eq, some_eq] at y
  change (if s.against p = 0 then _ else mul _ _ (s.against p) _ _ _ _ _ _) = _ at y
  rw [mul_eq] at y
  split at y
  · rename_i z; rw [At.rot, z, At.mul_none]; exact y
  · exact y

def meas (p : Op) : Move := fun X Z a b ms next =>
  hold (read X p.zs) fun u => Nat.beq (Nat.xor u (read Z p.xs)) 0 &&
    List.rec (motive := fun _ => Bool) (next X Z a b []) (fun m ms _ => some' (Nat.mod m Full) (next X Z a b ms) fun M => mul p u M X Z a b ms next) ms
theorem meas_sound {p : Op} (g : p.fits n = true) (so : p.sound = true) : Sound (.meas (p.pauli : Pauli n)) (meas p) := by
  intro s next y
  rw [meas, hold_eq] at y
  simp only [Bool.and_eq_true, Nat.beq_eq] at y
  obtain ⟨z, y⟩ := y
  obtain ⟨X, Z, a, b, ms⟩ := s
  cases ms with
  | nil =>
    refine ⟨_, ?_, meas_right (m := 0) (ms := []) g (Op.sound_right g so) z (.inr ⟨rfl, rfl, rfl⟩)⟩
    simp only [At.meas, Nat.zero_mod, At.mul_none]; exact y
  | cons m ms =>
    refine ⟨_, ?_, meas_right (m := m) (ms := ms) g (Op.sound_right g so) z (.inl rfl)⟩
    simp only [some_eq] at y
    rw [show Nat.mod m Full = m % 2 ^ 64 by rw [← full]; rfl] at y
    split at y
    · rename_i z; simp only [At.meas, z, At.mul_none]; exact y
    · exact (mul_eq p _ _ ⟨X, Z, a, b, ms⟩ next).symm.trans y

def fix (e : Cond) (p : Op) : Move := fun X Z a b ms next =>
  some' (Nat.xor (read X p.zs) (read Z p.xs)) (next X Z a b ms) fun M =>
    Option.rec (motive := fun _ => Bool) false (fun l => hold (cond l.2 (Nat.xor b M) b) fun b' => next X Z a b' (bumps M l.1 ms)) (lin e)
theorem fix_sound {p : Op} (g : p.fits n = true) (so : p.sound = true) (e : Cond) :
    Sound (.ite e.at (.seq (.seq (.rot (p.pauli : Pauli n)) (.rot p.pauli)) .skip) (.seq .skip .skip)) (fix e p) := by
  intro s next y
  rw [fix, some_eq] at y
  change (if s.against p = 0 then _ else _) = _ at y
  split at y
  · rename_i z
    refine ⟨s, y, fun f h r t K run => ?_⟩
    have := fix_right (js := []) (c := false) g (Op.sound_right g so) (fun _ => .inl z) f h r t K run
    rwa [z, At.fix_none] at this
  · cases l : lin e with
    | none => rw [l] at y; cases y
    | some x =>
      rw [l] at y; simp only [hold_eq] at y
      exact ⟨_, y, fix_right g (Op.sound_right g so) fun r => .inr (lin_right r e l)⟩

theorem bits_two (q : ℕ) (h : q < n) : (bits (.twoPow n q) : Fin n → ZMod 2) = spots [q] := funext fun r => by
  have : (BitVec.twoPow n q).toNat = 2 ^ q := by rw [BitVec.toNat_twoPow, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by norm_num) h)]
  simp only [bits, this, spots, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, Nat.testBit_two_pow]
  by_cases c : r.val = q <;> simp [c, Ne.symm]
theorem bits_zero : (bits (0 : BitVec n) : Fin n → ZMod 2) = spots [] := funext fun r => by simp [bits, spots]

def X' (q : ℕ) : Op := ⟨false, false, [q], []⟩
def Y' (q : ℕ) : Op := ⟨true, false, [q], [q]⟩
def Z' (q : ℕ) : Op := ⟨false, false, [], [q]⟩
def Op.minus (p : Op) : Op := { p with m := !p.m }
/-- The operator is this one, and it is as it should be. -/
structure Fit (w : Word n) (p : Op) : Prop where
  same : w.pauli = p.pauli
  fits : p.fits n = true
  sound : p.sound = true
theorem Op.ok_right {w : Word n} {p : Op} (h : p.ok n w = true) : Fit w p := by
  simp only [Op.ok, Bool.and_eq_true] at h; exact ⟨p.is_right h.1.1, h.1.2, h.2⟩
section Named
variable {q a b : ℕ} (h : q < n) (ha : a < n) (hb : b < n)
include h in
theorem fit_X : Fit (.X q h) (X' q) := ⟨by simp only [Word.X, Word.pauli, bits_two q h, bits_zero]; rfl, by simp [Op.fits, X', Nat.blt_eq, h], rfl⟩
include h in
theorem fit_Z : Fit (.Z q h) (Z' q) := ⟨by simp only [Word.Z, Word.pauli, bits_two q h, bits_zero]; rfl, by simp [Op.fits, Z', Nat.blt_eq, h], rfl⟩
include h in
theorem fit_Y : Fit (.Y q h) (Y' q) := ⟨by simp only [Word.Y, Word.pauli, bits_two q h]; rfl, by simp [Op.fits, Y', Nat.blt_eq, h],
  by simp [Op.sound, Y', has]⟩
theorem Fit.neg {w : Word n} {p : Op} (h : Fit w p) : Fit w.neg p.minus := ⟨by
  rw [Word.pauli_neg, h.same]; simp only [Pauli.neg, Op.pauli, Op.minus, Pauli.mk.injEq, and_true]; cases p.k <;> cases p.m <;> decide, h.fits, h.sound⟩
theorem apart (ne : a ≠ b) (ha : a < n) : (spots [a] : Fin n → ZMod 2) ⬝ᵥ spots [b] = 0 := by
  have : (spots [b] : Fin n → ZMod 2) = fun q : Fin n => num (has [b] q) := funext fun q => has_right q _
  rw [this, spots_dot [a] (by simpa using ha)]; simp [has, num, ne]
theorem spots_two (a b : ℕ) : (spots [a, b] : Fin n → ZMod 2) = spots [a] + spots [b] := funext fun r => by simp [spots]
theorem spots_none : (spots [] : Fin n → ZMod 2) = 0 := funext fun r => by simp [spots]
include ha hb in
theorem fit_ZX (ne : a ≠ b) : Fit ((Word.Z a ha).mul (.X b hb)).neg ⟨false, true, [b], [a]⟩ := ⟨by
  rw [Word.pauli_neg, Word.pauli_mul, (fit_Z ha).same, (fit_X hb).same]
  simp only [Pauli.mul, Pauli.neg, Op.pauli, Z', X', apart ne ha, spots_none, zero_add, add_zero]; congr 1,
  by simp [Op.fits, Nat.blt_eq, ha, hb], by simp [Op.sound, has, other ne]⟩
include ha hb in
theorem fit_ZY (ne : a ≠ b) : Fit ((Word.Z a ha).mul (.Y b hb)).neg ⟨true, true, [b], [a, b]⟩ := ⟨by
  rw [Word.pauli_neg, Word.pauli_mul, (fit_Z ha).same, (fit_Y hb).same]
  simp only [Pauli.mul, Pauli.neg, Op.pauli, Z', Y', apart ne ha, spots_none, spots_two, zero_add]; congr 1,
  by simp [Op.fits, Nat.blt_eq, ha, hb], by simp [Op.sound, has, other ne]⟩
include ha hb in
theorem fit_ZZ : Fit ((Word.Z a ha).mul (.Z b hb)).neg ⟨false, true, [], [a, b]⟩ := ⟨by
  rw [Word.pauli_neg, Word.pauli_mul, (fit_Z ha).same, (fit_Z hb).same]
  simp only [Pauli.mul, Pauli.neg, Op.pauli, Z', spots_none, spots_two, dotProduct_zero, zero_add]; congr 1,
  by simp [Op.fits, Nat.blt_eq, ha, hb], by simp [Op.sound, has]⟩
end Named
theorem Fit.rot {w : Word n} {p : Op} (h : Fit w p) : Sound (.rot w.pauli) (rot p) := by rw [h.same]; exact rot_sound h.fits h.sound
theorem Fit.meas {w : Word n} {p : Op} (h : Fit w p) : Sound (.meas w.pauli) (meas p) := by rw [h.same]; exact meas_sound h.fits h.sound
theorem Fit.fix {w : Word n} {p : Op} (h : Fit w p) (e : Cond) : Sound (Circuit.fix e w).prog (fix e p) := by
  change Sound (.ite e.at (.seq (.seq (.rot w.pauli) (.rot w.pauli)) .skip) (.seq .skip .skip)) _; rw [h.same]; exact fix_sound h.fits h.sound e

inductive One | S | S_DAG | SQRT_X | SQRT_X_DAG | SQRT_Y | SQRT_Y_DAG | H | C_XYZ | C_ZYX
inductive Two | CX | CY | CZ | SWAP
def One.circuit : One → (q : ℕ) → q < n → Circuit n
  | S => @Circuit.S n | S_DAG => @Circuit.S_DAG n | SQRT_X => @Circuit.SQRT_X n | SQRT_X_DAG => @Circuit.SQRT_X_DAG n | SQRT_Y => @Circuit.SQRT_Y n
  | SQRT_Y_DAG => @Circuit.SQRT_Y_DAG n | H => @Circuit.H n | C_XYZ => @Circuit.C_XYZ n | C_ZYX => @Circuit.C_ZYX n
def One.move (q : ℕ) : One → Move
  | S => rot (Z' q) | S_DAG => rot (Z' q).minus | SQRT_X => rot (X' q) | SQRT_X_DAG => rot (X' q).minus | SQRT_Y => rot (Y' q)
  | SQRT_Y_DAG => rot (Y' q).minus | H => also (rot (Z' q)) (also (rot (X' q)) (rot (Z' q)))
  | C_XYZ => also (rot (X' q)) (rot (Z' q)) | C_ZYX => also (rot (Z' q).minus) (rot (X' q).minus)
theorem One.sound {q : ℕ} (h : q < n) : ∀ g : One, Sound (g.circuit q h).prog (g.move q)
  | S => (fit_Z h).rot | S_DAG => (fit_Z h).neg.rot | SQRT_X => (fit_X h).rot | SQRT_X_DAG => (fit_X h).neg.rot | SQRT_Y => (fit_Y h).rot
  | SQRT_Y_DAG => (fit_Y h).neg.rot | H => (fit_Z h).rot.seq ((fit_X h).rot.seq (fit_Z h).rot)
  | C_XYZ => (fit_X h).rot.seq (fit_Z h).rot | C_ZYX => (fit_Z h).neg.rot.seq (fit_X h).neg.rot
def Two.circuit : Two → (a b : ℕ) → a < n → b < n → Circuit n
  | CX => @Circuit.CX n | CY => @Circuit.CY n | CZ => @Circuit.CZ n | SWAP => @Circuit.SWAP n
def cx (a b : ℕ) : Move := also (rot (Z' a)) (also (rot (X' b)) (rot ⟨false, true, [b], [a]⟩))
def Two.move (a b : ℕ) : Two → Move
  | CX => cx a b
  | CY => also (rot (Z' a)) (also (rot (Y' b)) (rot ⟨true, true, [b], [a, b]⟩))
  | CZ => also (rot (Z' a)) (also (rot (Z' b)) (rot ⟨false, true, [], [a, b]⟩))
  | SWAP => also (cx a b) (also (cx b a) (cx a b))
theorem cx_sound {a b : ℕ} (ha : a < n) (hb : b < n) (ne : a ≠ b) : Sound (Circuit.CX a b ha hb).prog (cx a b) :=
  (fit_Z ha).rot.seq ((fit_X hb).rot.seq (fit_ZX ha hb ne).rot)
theorem Two.sound {a b : ℕ} (ha : a < n) (hb : b < n) (ne : a ≠ b) : ∀ g : Two, Sound (g.circuit a b ha hb).prog (g.move a b)
  | CX => cx_sound ha hb ne
  | CY => (fit_Z ha).rot.seq ((fit_Y hb).rot.seq (fit_ZY ha hb ne).rot)
  | CZ => (fit_Z ha).rot.seq ((fit_Z hb).rot.seq (fit_ZZ ha hb).rot)
  | SWAP => (cx_sound ha hb ne).seq ((cx_sound hb ha ne.symm).seq (cx_sound ha hb ne))

/-- A command of a circuit.  Where the text of a circuit has a word, the same operator stands beside it as an `Op`. -/
inductive Step (n : ℕ)
  | one (g : One) (q : ℕ)
  | two (g : Two) (a b : ℕ)
  | prepare (q : ℕ)
  | meas (w : Word n) (p : Op)
  | pauli (w : Word n) (p : Op)
  | fix (e : Cond) (w : Word n) (p : Op)
  | discard (e : Cond)
def Step.circuit : Step n → Circuit n
  | one g q => if h : q < n then g.circuit q h else .abort
  | two g a b => if h : a < n ∧ b < n ∧ a ≠ b then g.circuit a b h.1 h.2.1 else .abort
  | prepare q => if h : q < n then .prepare q h else .abort ;; .meas .one
  | meas w _ => .meas w
  | pauli w _ => .pauli w
  | fix e w _ => .fix e w
  | discard e => .ite e (.seq .abort .skip) .skip
def Step.move : Step n → Move
  | one g q => fun X Z a b ms next => Nat.blt q n && g.move q X Z a b ms next
  | two g c d => fun X Z a b ms next => (Nat.blt c n && Nat.blt d n && !Nat.beq c d) && g.move c d X Z a b ms next
  | prepare q => fun X Z a b ms next => Nat.blt q n && also (Many.meas (Z' q)) (Many.fix (.back 0) (X' q)) X Z a b ms next
  | meas w p => fun X Z a b ms next => p.ok n w && Many.meas p X Z a b ms next
  | pauli w p => fun X Z a b ms next => p.ok n w && also (rot p) (rot p) X Z a b ms next
  | fix e w p => fun X Z a b ms next => p.ok n w && Many.fix e p X Z a b ms next
  | discard _ => fun X Z a b ms next => next X Z a b ms
theorem Step.sound : ∀ s : Step n, Sound s.circuit.prog s.move
  | one g q => fun s next y => by
    simp only [move, Bool.and_eq_true, Nat.blt_eq] at y
    rw [circuit, dif_pos y.1]; exact g.sound y.1 s next y.2
  | two g a b => fun s next y => by
    simp only [move, Bool.and_eq_true, Nat.blt_eq, Bool.not_eq_true'] at y
    have ne : a ≠ b := fun e => by rw [same.2 e] at y; cases y.1.2
    rw [circuit, dif_pos ⟨y.1.1.1, y.1.1.2, ne⟩]; exact g.sound y.1.1.1 y.1.1.2 ne s next y.2
  | prepare q => fun s next y => by
    simp only [move, Bool.and_eq_true, Nat.blt_eq] at y
    rw [circuit, dif_pos y.1]; exact ((fit_Z y.1).meas.seq ((fit_X y.1).fix _)) s next y.2
  | meas w p => fun s next y => by
    simp only [move, Bool.and_eq_true] at y; exact (p.ok_right y.1).meas s next y.2
  | pauli w p => fun s next y => by
    simp only [move, Bool.and_eq_true] at y; exact ((p.ok_right y.1).rot.seq (p.ok_right y.1).rot) s next y.2
  | fix e w p => fun s next y => by
    simp only [move, Bool.and_eq_true] at y; exact (p.ok_right y.1).fix e s next y.2
  | discard _ => fun s _ y => ⟨s, y, discard_right⟩
def Step.size : Step n → ℕ
  | prepare _ => 1
  | meas .. => 1
  | _ => 0
/-- The commands with the same parentheses as in the circuit -/
inductive Plan (n : ℕ)
  | skip
  | step (s : Step n)
  | seq (p q : Plan n)
def Plan.circuit : Plan n → Circuit n
  | skip => .skip
  | step s => s.circuit
  | seq p q => .seq p.circuit q.circuit
noncomputable def Plan.move (p : Plan n) : Move :=
  Plan.rec (motive := fun _ => Move) (fun X Z a b ms next => next X Z a b ms) (fun s => s.move) (fun _ _ f g => also f g) p
theorem Plan.sound : ∀ p : Plan n, Sound p.circuit.prog p.move
  | skip => fun s _ y => ⟨s, y, .skip⟩
  | step s => s.sound
  | seq p q => p.sound.seq q.sound

/-! ## The beginning and the end -/

deriving instance DecidableEq for Cond

/-- A line `before ↦ (-1)^results · after` of a specification -/
structure Line (n : ℕ) where
  before : Word n
  after : Word n
  results : ℕ
deriving DecidableEq

def flag (l : List Bool) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun b _ r => Nat.add (cond b 1 0) (Nat.mul 2 r)) l
theorem flag_bit (f : ℕ) : ∀ l : List Bool, (flag l).testBit f = l.getD f false
  | [] => by simp [flag]
  | b :: l => by
    rw [show flag (b :: l) = cond b 1 0 + 2 * flag l from rfl]
    cases f with
    | zero => cases b <;> simp [Nat.testBit_zero, Nat.add_mod]
    | succ f =>
      rw [Nat.testBit_succ, show (cond b 1 0 + 2 * flag l) / 2 = flag l by cases b <;> simp <;> omega, flag_bit f l]; simp
def low (w : Word n) : Bool := decide (w.a = 1) || decide (w.a = 3)
def high (w : Word n) : Bool := decide (w.a = 2) || decide (w.a = 3)

/-- Is this what the lines are? -/
structure Are (s : At) (l : List (Word n)) : Prop where
  X : s.X >>> 64 = columns n 64 (l.map (·.x.toNat))
  Z : s.Z >>> 64 = columns n 64 (l.map (·.z.toNat))
  a : s.a = flag (l.map low)
  b : s.b = flag (l.map high)
theorem Are.pauli {s : At} {l : List (Word n)} (h : Are s l) (m : l.length ≤ 64) {f : ℕ} (hf : f < l.length) : s.pauli f = l[f].pauli := by
  have part : ∀ {X : ℕ} {g : Word n → BitVec n}, X >>> 64 = columns n 64 (l.map fun w => (g w).toNat) → ∀ q : Fin n, bit X q f = (g l[f]).toNat.testBit q := by
    intro X g e q
    have d := columns_digit (n := n) (w := 64) (q := q) (l := l.map fun w => (g w).toNat)
      (by simp only [List.mem_map]; rintro _ ⟨w, -, rfl⟩; exact (g w).isLt) (by simpa using m) q.isLt
    have t : (digit (columns n 64 (l.map fun w => (g w).toNat)) 64 q).testBit f = (column (l.map fun w => (g w).toNat) q).testBit f :=
      congrArg (Nat.testBit · f) d
    rw [← e] at t
    change ((X >>> 64) >>> (q.val * 64) % 2 ^ 64).testBit f = _ at t
    rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, Nat.testBit_shiftRight, column_bit, List.getD_eq_getElem _ _ (by simpa using hf), List.getElem_map] at t
    rw [bit, ← t, show 64 * (q.val + 1) + f = 64 + (q.val * 64 + f) by ring]; simp [show f < 64 by omega]
  refine Pauli.ext ?_ (funext fun q => ?_) (funext fun q => ?_)
  · change phase (s.a.testBit f) (s.b.testBit f) = l[f].a
    rw [h.a, h.b, flag_bit, flag_bit, List.getD_eq_getElem _ _ (by simpa using hf), List.getD_eq_getElem _ _ (by simpa using hf), List.getElem_map, List.getElem_map]
    simp only [low, high]; generalize l[f].a = a; revert a; decide
  · exact congrArg num (part (g := (·.x)) h.X q)
  · exact congrArg num (part (g := (·.z)) h.Z q)

/-- For each result, the last one first, the lines whose sign depends on it. -/
def record (C : ℕ) (R : ℕ) : List ℕ := Nat.rec (motive := fun _ => List ℕ) [] (fun r l => digit C 64 r :: l) R
theorem record_right {l : List ℕ} {R f : ℕ} (m : l.length ≤ 64) (h : ∀ x ∈ l, x < 2 ^ R) :
    ∀ t : Record, t.length ≤ R → sum (record (columns R 64 l) t.length) t f = value (l.getD f 0) t
  | [], _ => rfl
  | r :: t, le => by
    have le : t.length < R := le
    change (((digit (columns R 64 l) 64 t.length).testBit f && r) ^^ sum (record (columns R 64 l) t.length) t f) = _
    rw [columns_digit h m le, column_bit, record_right m h t le.le]; rfl

noncomputable def size (p : Plan n) : ℕ := Plan.rec (motive := fun _ => ℕ) 0 (fun s => s.size) (fun _ _ a b => Nat.add a b) p
theorem size_right : ∀ p : Plan n, p.circuit.size = size p
  | .skip => rfl
  | .seq p q => by rw [Plan.circuit, Circuit.size, size_right p, size_right q]; rfl
  | .step s => by
    change s.circuit.size = s.size
    cases s with
    | one g q => rw [Step.circuit]; split <;> [(cases g <;> rfl); rfl]
    | two g a b => rw [Step.circuit]; split <;> [(cases g <;> rfl); rfl]
    | prepare q => rw [Step.circuit]; split <;> rfl
    | _ => rfl

/-- The lines at the end of the circuit -/
def last (l : List (Line n)) (R : ℕ) : At :=
  ⟨Nat.shiftLeft (columns n 64 (l.map (·.after.x.toNat))) 64, Nat.shiftLeft (columns n 64 (l.map (·.after.z.toNat))) 64, flag (l.map (low ·.after)),
    flag (l.map (high ·.after)), record (columns R 64 (l.map (·.results))) R⟩
/-- Go through the circuit with up to 64 lines, and compare what comes out with the lines as they should be before it. -/
noncomputable def check (p : Plan n) (R : ℕ) (l : List (Line n)) : Bool :=
  Nat.ble l.length 64 && Nat.beq (size p) R && l.all (fun x => Nat.blt x.results (Nat.pow 2 R)) &&
  hold (columns R 64 (l.map (·.results))) fun C =>
  hold (Nat.shiftLeft (columns n 64 (l.map (·.after.x.toNat))) 64) fun X => hold (Nat.shiftLeft (columns n 64 (l.map (·.after.z.toNat))) 64) fun Z =>
  hold (flag (l.map (low ·.after))) fun a => hold (flag (l.map (high ·.after))) fun b =>
  p.move X Z a b (record C R) fun X Z a b _ =>
    Nat.beq (Nat.shiftRight X 64) (columns n 64 (l.map (·.before.x.toNat))) && Nat.beq (Nat.shiftRight Z 64) (columns n 64 (l.map (·.before.z.toNat))) &&
    Nat.beq a (flag (l.map (low ·.before))) && Nat.beq b (flag (l.map (high ·.before)))

/-- **All lines are right.** -/
theorem meets {p : Plan n} {R : ℕ} {l : List (Line n)} (h : check p R l = true) : ∀ x ∈ l, Meets p.circuit x.before (.is x.after x.results) := by
  simp only [check, hold_eq, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at h
  obtain ⟨⟨⟨m, rfl⟩, small⟩, h⟩ := h
  have m := Nat.le_of_ble_eq_true m
  intro x hx
  obtain ⟨f, hf, rfl⟩ := List.getElem_of_mem hx
  obtain ⟨s', y, good⟩ := p.sound (last l (size p)) _ h
  simp only [Bool.and_eq_true, Nat.beq_eq] at y
  have ends : Are s' (l.map (·.before)) := ⟨by rw [List.map_map]; exact y.1.1.1, by rw [List.map_map]; exact y.1.1.2, by rw [List.map_map]; exact y.1.2,
    by rw [List.map_map]; exact y.2⟩
  have starts : Are (last l (size p)) (l.map (·.after)) :=
    ⟨by rw [List.map_map]; exact Nat.shiftLeft_shiftRight .., by rw [List.map_map]; exact Nat.shiftLeft_shiftRight .., by rw [List.map_map]; rfl, by rw [List.map_map]; rfl⟩
  intro t K run
  have len : t.length = size p := by rw [← size_right]; simpa using Circuit.size_right _ run
  have k := good f (by omega) [] t K run
  refine ⟨_, rfl, ?_⟩
  rw [At.want, At.want, starts.pauli (by simpa using m) (by simpa using hf), ends.pauli (by simpa using m) (by simpa using hf)] at k
  have sign : sum (last l (size p)).ms t f = value l[f].results t := by
    have := record_right (l := l.map (·.results)) (R := size p) (f := f) (by simpa using m) (by simpa using small) t len.le
    rw [len, List.getD_eq_getElem _ _ (by simpa using hf), List.getElem_map] at this; exact this
  rw [sign] at k
  simp only [List.getElem_map] at k
  rw [show sum s'.ms [] f = false by cases s'.ms <;> rfl] at k
  exact k

/-! ## The circuit of a text -/

/-- The part number `k` of a list, 64 in each -/
def part {α : Type} (k : ℕ) (l : List α) : List α := (l.drop (64 * k)).take 64
theorem part_all {α : Type} {P : α → Prop} {l : List α} (K : ℕ) (le : l.length ≤ 64 * K) (h : ∀ k < K, ∀ x ∈ part k l, P x) : ∀ x ∈ l, P x := by
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
  refine h (i / 64) (by omega) _ (List.mem_iff_getElem.2 ⟨i % 64, by simp [part]; omega, ?_⟩)
  simp only [part, List.getElem_take, List.getElem_drop]; congr 1; omega

def _root_.LogicalQ.Word.same (p q : Word n) : Bool := decide (p.a = q.a) && Nat.beq p.x.toNat q.x.toNat && Nat.beq p.z.toNat q.z.toNat
theorem _root_.LogicalQ.Word.same_right {p q : Word n} (h : p.same q = true) : p = q := by
  obtain ⟨a, x, z⟩ := p; obtain ⟨b, y, w⟩ := q
  simp only [Word.same, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at h
  obtain ⟨⟨rfl, x⟩, z⟩ := h
  rw [BitVec.eq_of_toNat_eq x, BitVec.eq_of_toNat_eq z]
/-- Is it the same circuit?  A plan has no decisions but those that discard, and so the others are not compared. -/
noncomputable def same_as (c : Circuit n) : Circuit n → Bool := Circuit.rec (motive := fun _ => Circuit n → Bool)
  (fun d => Circuit.casesOn (motive := fun _ => Bool) d true false (fun _ => false) (fun _ => false) (fun _ _ => false) fun _ _ _ => false)
  (fun d => Circuit.casesOn (motive := fun _ => Bool) d false true (fun _ => false) (fun _ => false) (fun _ _ => false) fun _ _ _ => false)
  (fun p d => Circuit.casesOn (motive := fun _ => Bool) d false false (fun q => p.same q) (fun _ => false) (fun _ _ => false) fun _ _ _ => false)
  (fun p d => Circuit.casesOn (motive := fun _ => Bool) d false false (fun _ => false) (fun q => p.same q) (fun _ _ => false) fun _ _ _ => false)
  (fun _ _ f g d => Circuit.casesOn (motive := fun _ => Bool) d false false (fun _ => false) (fun _ => false) (fun a b => f a && g b) fun _ _ _ => false)
  (fun e _ _ f g d => Circuit.casesOn (motive := fun _ => Bool) d false false (fun _ => false) (fun _ => false) (fun _ _ => false) fun e' a b => decide (e = e') && f a && g b)
  c
theorem same_right : ∀ {c d : Circuit n}, same_as c d = true → c = d
  | .skip, d, h => by cases d <;> first | rfl | cases h
  | .abort, d, h => by cases d <;> first | rfl | cases h
  | .rot p, d, h => by cases d <;> first | exact congrArg _ (Word.same_right h) | cases h
  | .meas p, d, h => by cases d <;> first | exact congrArg _ (Word.same_right h) | cases h
  | .seq a b, d, h => by
    cases d <;> first | cases h | skip
    have h := Bool.and_eq_true_iff.1 h
    rw [same_right h.1, same_right h.2]
  | .ite e a b, d, h => by
    cases d <;> first | cases h | skip
    have h := Bool.and_eq_true_iff.1 h
    have k := Bool.and_eq_true_iff.1 h.1
    rw [of_decide_eq_true k.1, same_right k.2, same_right h.2]

/-! ## Blocks on qubits that follow each other

An operator of a code on the qubits `a`, `a + 1`, … is the same number, moved by `a` bits.  This is much faster than one qubit after the other. -/

def _root_.LogicalQ.Word.moved {k : ℕ} (p : Word k) (a : ℕ) : Word n :=
  ⟨p.a, .ofNat n (Nat.shiftLeft p.x.toNat a), .ofNat n (Nat.shiftLeft p.z.toNat a)⟩
theorem spread_bit' {k : ℕ} (v : BitVec k) (q : ℕ) (hq : q < n) : ∀ (l : List (Fin n)) (i : ℕ),
    (((l.zipIdx i).filter fun x => v.toNat.testBit x.2).foldr (fun x u => BitVec.twoPow n x.1 ||| u) 0).toNat.testBit q = true ↔
      ∃ j, (l.map Fin.val)[j]? = some q ∧ v.toNat.testBit (i + j) = true
  | [], i => by simp
  | r :: l, i => by
    have ih := spread_bit' v q hq l (i + 1)
    have two : (BitVec.twoPow n r).toNat.testBit q = true ↔ r.val = q := by
      rw [BitVec.toNat_twoPow, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by norm_num) r.2), Nat.testBit_two_pow]; simp
    have step : (∃ j, ((r :: l).map Fin.val)[j]? = some q ∧ v.toNat.testBit (i + j) = true) ↔
        (r.val = q ∧ v.toNat.testBit i = true) ∨ ∃ j, (l.map Fin.val)[j]? = some q ∧ v.toNat.testBit (i + 1 + j) = true := by
      constructor
      · rintro ⟨_ | j, a, b⟩
        · exact .inl ⟨by simpa using a, b⟩
        · exact .inr ⟨j, by simpa using a, by rwa [add_assoc, add_comm 1 j]⟩
      · rintro (⟨a, b⟩ | ⟨j, a, b⟩)
        · exact ⟨0, by simpa using a, b⟩
        · exact ⟨j + 1, by simpa using a, by rwa [add_assoc, add_comm 1 j] at b⟩
    rw [step, List.zipIdx_cons, List.filter_cons]
    split <;> rename_i c
    · rw [List.foldr_cons, BitVec.toNat_or, Nat.testBit_or, Bool.or_eq_true, two, ih]; simp only [c, and_true]
    · rw [ih]; simp only [c, Bool.false_eq_true, and_false, false_or]
theorem _root_.LogicalQ.Word.placed_moved {k a : ℕ} {l : List (Fin n)} (h : l.map Fin.val = List.range' a k) (p : Word k) : p.placed l = p.moved a := by
  have one : ∀ v : BitVec k, Word.placed.spread l v = .ofNat n (Nat.shiftLeft v.toNat a) := fun v => by
    refine BitVec.eq_of_toNat_eq (Nat.eq_of_testBit_eq fun q => ?_)
    by_cases hq : q < n
    · have e : (Nat.shiftLeft v.toNat a).testBit q = (decide (a ≤ q) && v.toNat.testBit (q - a)) := Nat.testBit_shiftLeft ..
      rw [BitVec.toNat_ofNat, Nat.testBit_mod_two_pow, e, Bool.eq_iff_iff, Word.placed.spread, spread_bit' v q hq l 0, h]
      have at_ : ∀ j r, (List.range' a k)[j]? = some r ↔ j < k ∧ a + j = r := fun j r => by
        by_cases c : j < k
        · rw [List.getElem?_eq_getElem (by simpa using c)]; simp [c]
        · rw [List.getElem?_eq_none (by simpa using c)]; simp [c]
      simp only [Bool.and_eq_true, decide_eq_true_eq, zero_add, at_]
      constructor
      · rintro ⟨j, ⟨-, rfl⟩, y⟩
        exact ⟨hq, by omega, by rwa [Nat.add_sub_cancel_left]⟩
      · rintro ⟨-, x, y⟩
        have : q - a < k := by
          by_contra c; rw [Nat.testBit_lt_two_pow (v.isLt.trans_le (Nat.pow_le_pow_right two_pos (by omega)))] at y; cases y
        exact ⟨q - a, ⟨this, by omega⟩, y⟩
    · rw [Nat.testBit_lt_two_pow ((BitVec.isLt _).trans_le (Nat.pow_le_pow_right two_pos (by omega))),
        Nat.testBit_lt_two_pow ((BitVec.isLt _).trans_le (Nat.pow_le_pow_right two_pos (by omega)))]
  simp only [Word.placed, Word.moved, one]

/-- `run` is the first qubit of a block, if the others follow it. -/
def fits (x : Port n × Option ℕ) : Bool := match x with
  | (p, some a) => match p.code with
    | some c => decide (p.qubits.map Fin.val = List.range' a c.k)
    | none => true
  | _ => true
/-- The same as `Port.word` -/
def quick (x : Port n × Option ℕ) (row : (c : Rows) → List (Word c.k)) (i : ℕ) : Word n := match x with
  | (p, some a) => match p.code with
    | some c => ((row c).getD i ⟨0, 0, 0⟩).moved a
    | none => ⟨0, 0, 0⟩
  | (p, none) => p.word row i
theorem quick_right {x : Port n × Option ℕ} (h : fits x = true) (row : (c : Rows) → List (Word c.k)) (i : ℕ) : quick x row i = x.1.word row i := by
  obtain ⟨p, _ | a⟩ := x
  · rfl
  · obtain ⟨name, qubits, bits, _ | c⟩ := p
    · rfl
    · exact (Word.placed_moved (of_decide_eq_true h) _).symm
/-- The same as `checks` -/
def quick_checks (l : List (Port n × Option ℕ)) : List (Word n) := l.flatMap fun x => match x.1.code with
  | some c => match x.2 with
    | some a => c.S.map (·.moved a)
    | none => c.S.map (·.placed x.1.qubits)
  | none => []
theorem quick_checks_right : ∀ {l : List (Port n × Option ℕ)}, l.all fits = true → quick_checks l = checks (l.map (·.1))
  | [], _ => rfl
  | x :: l, h => by
    have h := Bool.and_eq_true_iff.1 h
    have ih := quick_checks_right h.2
    simp only [quick_checks, checks, List.flatMap_cons, List.map_cons] at ih ⊢
    rw [ih]; congr 1
    obtain ⟨p, _ | a⟩ := x
    · rfl
    · obtain ⟨name, qubits, bits, _ | c⟩ := p
      · rfl
      · exact List.map_congr_left fun w _ => (Word.placed_moved (of_decide_eq_true h.1) w).symm
/-- The same as `Term.word` -/
def quick_word (l : List (Port n × Option ℕ)) : Term → Word n
  | .xbar i p => quick (l.getD p ({ name := "" }, none)) Rows.X (i.getD 0)
  | .zbar i p => quick (l.getD p ({ name := "" }, none)) Rows.Z (i.getD 0)
  | .ybar i p => ((quick (l.getD p ({ name := "" }, none)) Rows.X (i.getD 0)).mul (quick (l.getD p ({ name := "" }, none)) Rows.Z (i.getD 0))).turn
  | .check i p => quick (l.getD p ({ name := "" }, none)) Rows.S i
  | .neg s => (quick_word l s).neg
  | .mul r s => (quick_word l r).mul (quick_word l s)
  | t => t.word (l.map (·.1))
theorem quick_word_right {l : List (Port n × Option ℕ)} (h : l.all fits = true) (t : Term) : quick_word l t = t.word (l.map (·.1)) := by
  have one : ∀ p (row : (c : Rows) → List (Word c.k)) i, quick (l.getD p ({ name := "" }, none)) row i = (port (l.map (·.1)) p).word row i := by
    intro p row i
    have e : port (l.map (·.1)) p = (l.getD p ({ name := "" }, none)).1 := by
      simp only [port, List.getD_eq_getElem?_getD, List.getElem?_map]; cases l[p]? <;> rfl
    rw [e]; refine quick_right ?_ row i
    rw [List.getD_eq_getElem?_getD]
    cases c : l[p]? with
    | none => rfl
    | some x => exact List.all_eq_true.1 h x (List.mem_of_getElem? c)
  induction t with
  | neg s ih => rw [quick_word, ih, Term.word]
  | mul r s ih jh => rw [quick_word, ih, jh, Term.word]
  | xbar i p => rw [quick_word, one, Term.word]
  | ybar i p => rw [quick_word, one, one, Term.word]
  | zbar i p => rw [quick_word, one, Term.word]
  | check i p => rw [quick_word, one, Term.word]
  | _ => rfl

/-! ## The specification of a program -/

/-- A condition that is a sum of results, where `N` results are there: whether 1 is added, and the sum. -/
def linear (N : ℕ) : Cond → Option (Bool × ℕ)
  | .sum m => some (false, m)
  | .back k => some (false, if k < N then 2 ^ (N - 1 - k) else 0)
  | .not e => (linear N e).map fun x => (!x.1, x.2)
  | .xor e f => (linear N e).bind fun x => (linear N f).map fun y => (x.1 ^^ y.1, Nat.xor x.2 y.2)
  | .or e f => (linear N f).bind fun y => if y = (false, 0) then linear N e else none
  | .and _ _ => none
theorem linear_right {N : ℕ} {s : Record} (l : s.length = N) (e : Cond) : ∀ {x}, linear N e = some x → e.at s = (x.1 ^^ value x.2 s) := by
  induction e with
  | sum m => intro x h; cases h; simp [Cond.at]
  | back k =>
    intro x h; cases h; simp only [Cond.at, Bool.false_xor]
    split
    · rw [← l, value_back s k (by omega)]
    · rw [value_zero, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl
  | not e ih => intro x h; obtain ⟨y, hy, rfl⟩ := Option.map_eq_some_iff.1 h; simp [Cond.at, ih hy]
  | xor e f ih jh =>
    intro x h; obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.1 h; obtain ⟨z, hz, rfl⟩ := Option.map_eq_some_iff.1 h
    have : value (Nat.xor y.2 z.2) s = (value y.2 s ^^ value z.2 s) := value_xor ..
    simp only [Cond.at, ih hy, jh hz, this]
    cases y.1 <;> cases value y.2 s <;> cases z.1 <;> cases value z.2 s <;> rfl
  | or e f ih jh =>
    intro x h; obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.1 h
    split at h
    · rename_i z; subst z; simp [Cond.at, ih h, jh hy, value_zero]
    · cases h
  | and e f => intro x h; cases h

/-- `i^a X^x Z^z` times those operators of `S` whose bit is set in `u`.  This is `Word.mul` with `Word.span`, but every number is computed once. -/
def gather (j : ℕ) (S : List (Word n)) : ℕ → ZMod 4 → ℕ → ℕ → Word n := List.rec (motive := fun _ => ℕ → ZMod 4 → ℕ → ℕ → Word n)
  (fun _ a x z => ⟨a, .ofNat n x, .ofNat n z⟩)
  (fun s _ next u a x z => cond (Nat.beq (Nat.mod u 2) 0) (hold (Nat.div u 2) fun u => next u a x z)
    (hold (Nat.div u 2) fun u => hold (Nat.xor x s.x.toNat) fun x' => hold (Nat.xor z s.z.toNat) fun z' =>
      cond (parity j (Nat.land z s.x.toNat)) (next u (a + s.a + 2) x' z') (next u (a + s.a) x' z')))
  S
theorem gather_cons (j : ℕ) (s : Word n) (S : List (Word n)) (u : ℕ) (a : ZMod 4) (x z : ℕ) : gather j (s :: S) u a x z =
    cond (Nat.beq (Nat.mod u 2) 0) (hold (Nat.div u 2) fun u => gather j S u a x z)
      (hold (Nat.div u 2) fun u => hold (Nat.xor x s.x.toNat) fun x' => hold (Nat.xor z s.z.toNat) fun z' =>
        cond (parity j (Nat.land z s.x.toNat)) (gather j S u (a + s.a + 2) x' z') (gather j S u (a + s.a) x' z')) := rfl
theorem inj {p q : Word n} (h : p.pauli = q.pauli) : p = q := by
  have x := congrArg Pauli.x h; have z := congrArg Pauli.z h; have a := congrArg Pauli.a h
  have bit : ∀ {u v : BitVec n}, bits u = bits v → u = v := fun {u v} e => BitVec.eq_of_getLsbD_eq fun i hi => by
    have := congrFun e ⟨i, hi⟩
    change (if u.toNat.testBit i then (1 : ZMod 2) else 0) = if v.toNat.testBit i then 1 else 0 at this
    change u.toNat.testBit i = v.toNat.testBit i
    cases hu : u.toNat.testBit i <;> cases hv : v.toNat.testBit i <;> simp [hu, hv] at this ⊢
  obtain ⟨pa, px, pz⟩ := p; obtain ⟨qa, qx, qz⟩ := q
  exact Word.mk.injEq .. ▸ ⟨a, bit x, bit z⟩
theorem mul_assoc' (p q r : Word n) : (p.mul q).mul r = p.mul (q.mul r) := inj <| by
  simp only [Word.pauli_mul]
  refine Pauli.ext ?_ (add_assoc ..) (add_assoc ..)
  simp only [Pauli.mul, add_dotProduct, dotProduct_add]
  generalize p.pauli.z ⬝ᵥ q.pauli.x = a; generalize p.pauli.z ⬝ᵥ r.pauli.x = b; generalize q.pauli.z ⬝ᵥ r.pauli.x = c
  generalize p.pauli.a = i; generalize q.pauli.a = j; generalize r.pauli.a = k
  revert a b c i j k; decide
theorem mul_one' (p : Word n) : p.mul .one = p := inj <| by
  rw [Word.pauli_mul, Word.pauli_one]
  refine Pauli.ext ?_ (add_zero _) (add_zero _)
  simp [Pauli.mul, Pauli.one, twice]
theorem gather_right {j : ℕ} (hj : n < 2 ^ j) : ∀ (S : List (Word n)) (u : ℕ) (p : Word n), gather j S u p.a p.x.toNat p.z.toNat = p.mul (.span S u)
  | [], u, p => by
    rw [Word.span, mul_one']; change (⟨p.a, .ofNat n p.x.toNat, .ofNat n p.z.toNat⟩ : Word n) = p
    simp only [BitVec.ofNat_toNat, BitVec.setWidth_eq]
  | s :: S, u, p => by
    have ih := gather_right hj S
    have low : Nat.beq (Nat.mod u 2) 0 = !u.testBit 0 := by
      rw [Nat.testBit_zero]; change Nat.beq (u % 2) 0 = _
      rcases Nat.mod_two_eq_zero_or_one u with h | h <;> rw [h] <;> rfl
    have step : gather j (s :: S) u p.a p.x.toNat p.z.toNat = if u.testBit 0 then gather j S (u / 2) (p.mul s).a (p.mul s).x.toNat (p.mul s).z.toNat
        else gather j S (u / 2) p.a p.x.toNat p.z.toNat := by
      simp only [gather_cons, hold_eq, low]
      cases u.testBit 0
      · rfl
      · have e : meet p.z s.x = parity j (Nat.land p.z.toNat s.x.toNat) := by
          obtain ⟨m, h⟩ := Nat.exists_eq_add_of_lt hj
          have : Nat.land p.z.toNat s.x.toNat = (p.z &&& s.x).toNat := (BitVec.toNat_and ..).symm
          rw [meet_eq, parity_eq, this, h, add_assoc, odd_more (BitVec.isLt _)]
        have x : (p.mul s).x.toNat = Nat.xor p.x.toNat s.x.toNat := BitVec.toNat_xor ..
        have z : (p.mul s).z.toNat = Nat.xor p.z.toNat s.z.toNat := BitVec.toNat_xor ..
        have a : (p.mul s).a = p.a + s.a + if meet p.z s.x then 2 else 0 := rfl
        rw [x, z, a, e]
        cases parity j (Nat.land p.z.toNat s.x.toNat)
        · simp only [Bool.not_true, cond_false, if_true, Bool.false_eq_true, if_false, add_zero]; rfl
        · rfl
    rw [step, Word.span]
    split
    · rw [ih, mul_assoc']
    · exact ih _ _

/-- `A` times some checks -/
def times (j : ℕ) (S : List (Word n)) (A : Word n) (u : ℕ) : Word n := gather j S u A.a A.x.toNat A.z.toNat
theorem times_right {j : ℕ} {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} {u : ℕ} (hj : n < 2 ^ j) (h : Meets c (times j S A u) B) :
    On S c A B := h.on u (gather_right hj S u A)
/-- Are these the checks of the result?  Each one is a product of some operators in `W`. -/
def spans (j : ℕ) (W : List (Word n)) : List ℕ → List (Word n) → Bool
  | [], [] => true
  | u :: l, c :: m => (times j W .one u).same c && spans j W l m
  | _, _ => false
theorem spans_right {j : ℕ} {W : List (Word n)} (hj : n < 2 ^ j) : ∀ {l : List ℕ} {m : List (Word n)}, spans j W l m = true → m = l.map (.span W)
  | [], [], _ => rfl
  | u :: l, c :: m, h => by
    have h := Bool.and_eq_true_iff.1 h
    have one : ∀ p : Word n, Word.one.mul p = p := fun p => inj <| by
      rw [Word.pauli_mul, Word.pauli_one]
      refine Pauli.ext ?_ (zero_add _) (zero_add _)
      simp [Pauli.mul, Pauli.one, twice]
    rw [List.map_cons, ← spans_right hj h.2, ← Word.same_right h.1, times, gather_right hj, one]
  | [], _ :: _, h | _ :: _, [], h => by cases h

/-- A line of the specification, times some checks before the circuit -/
def flow (j : ℕ) (p : Program n) (i o : List (Port n × Option ℕ)) (S : List (Word n)) (f : Term × Term) (u : ℕ) : Option (Line n) :=
  (linear p.circuit.size (f.2.cond p.outputs)).map fun x =>
    ⟨times j S ((quick_word i f.1).sg ((f.1.cond p.inputs).at [])) u, (quick_word o f.2).sg x.1, x.2⟩
/-- What has to be shown for a program: each check in `W` has the value 1 at the end, and then the lines of the specification.  `i` and `o` are what
goes in and what comes out, with the first qubits of blocks.  Before the circuit, each operator may be multiplied with some checks `S`. -/
def goals (j : ℕ) (p : Program n) (i o : List (Port n × Option ℕ)) (S W : List (Word n)) (spec : List (Term × Term)) : List (ℕ → Option (Line n)) :=
  W.map (fun s u => some ⟨times j S .one u, s, 0⟩) ++ spec.map (flow j p i o S)
def Line.same (x y : Line n) : Bool := x.before.same y.before && x.after.same y.after && Nat.beq x.results y.results
/-- Are these the lines, with these checks before the circuit? -/
def agree : List (ℕ → Option (Line n)) → List ℕ → List (Line n) → Bool
  | [], _, [] => true
  | f :: l, u, y :: m => (match f (u.headD 0) with | some x => x.same y | none => false) && agree l u.tail m
  | _, _, _ => false
theorem agree_right : ∀ {l : List (ℕ → Option (Line n))} {u : List ℕ} {m : List (Line n)}, agree l u m = true → ∀ f ∈ l, ∃ v, ∃ y ∈ m, f v = some y
  | [], _, _, _ => by simp
  | f :: l, u, [], h => by cases h
  | f :: l, u, y :: m, h => by
    have h := Bool.and_eq_true_iff.1 h
    refine List.forall_mem_cons.2 ⟨⟨u.headD 0, y, List.mem_cons_self, ?_⟩, fun g k => ?_⟩
    · have h := h.1
      split at h
      · rename_i x e
        simp only [Line.same, Bool.and_eq_true, Nat.beq_eq] at h
        obtain ⟨a, b, c⟩ := x; obtain ⟨a', b', c'⟩ := y
        have ha : a = a' := Word.same_right h.1.1
        have hb : b = b' := Word.same_right h.1.2
        have hc : c = c' := h.2
        rw [e, ha, hb, hc]
      · cases h
    · obtain ⟨v, y, m, e⟩ := agree_right h.2 g k
      exact ⟨v, y, List.mem_cons_of_mem _ m, e⟩

/-- **A program meets its specification**, if all these lines are right. -/
theorem program {p : Program n} {spec : List (Term × Term)} {S W : List (Word n)} {products used : List ℕ} {plan : Plan n} {l : List (Line n)}
    (j : ℕ) (hj : Nat.blt n (Nat.pow 2 j) = true) (i o : List (Option ℕ)) (li : p.inputs.length ≤ i.length) (lo : p.outputs.length ≤ o.length)
    (fi : (p.inputs.zip i).all fits = true) (fo : (p.outputs.zip o).all fits = true)
    (given : S.Sublist (quick_checks (p.inputs.zip i))) (wanted : spans j W products (quick_checks (p.outputs.zip o)) = true)
    (same : same_as plan.circuit p.circuit = true) (are : agree (goals j p (p.inputs.zip i) (p.outputs.zip o) S W spec) used l = true) (R K : ℕ)
    (le : Nat.ble l.length (Nat.mul 64 K) = true) (h : ∀ k < K, check plan R (part k l) = true) : p.Meets spec := by
  have all : ∀ y ∈ l, Meets p.circuit y.before (.is y.after y.results) :=
    part_all K (Nat.le_of_ble_eq_true le) fun k m => same_right same ▸ meets (h k m)
  have have_ := agree_right are
  have hj := Nat.le_of_ble_eq_true hj
  have wanted := spans_right hj wanted
  rw [quick_checks_right fi, List.map_fst_zip li] at given
  rw [quick_checks_right fo, List.map_fst_zip lo] at wanted
  refine Program.meets given wanted (fun s m => ?_) fun f m => ?_
  · obtain ⟨v, y, m, e⟩ := have_ (fun u => some ⟨times j S .one u, s, 0⟩) (List.mem_append_left _ (List.mem_map.2 ⟨s, m, rfl⟩))
    cases e; exact times_right hj (all _ m)
  · obtain ⟨v, y, m, e⟩ := have_ (flow j p _ _ S f) (List.mem_append_right _ (List.mem_map.2 ⟨f, m, rfl⟩))
    obtain ⟨x, hx, hy⟩ := Option.map_eq_some_iff.1 (show (linear _ _).map _ = _ from e)
    have now := all y m
    rw [← hy] at now
    have now := times_right (S := S) hj (A := (quick_word (p.inputs.zip i) f.1).sg ((f.1.cond p.inputs).at [])) (u := v) now
    rw [quick_word_right fi, quick_word_right fo, List.map_fst_zip li, List.map_fst_zip lo] at now
    intro ψ s t K r
    obtain ⟨b, hb, k⟩ := now ψ s t K r
    refine ⟨b, ?_, k⟩
    have size : t.length = p.circuit.size := by simpa using Circuit.size_right _ r
    rw [Program.after, Assertion.at_branch _ size, linear_right size _ hx, ← hb]
    simp only [Assertion.at, Word.pauli_sg, Pauli.sg_sg, value_zero]
    cases x.1 <;> cases value x.2 t <;> simp [Pauli.sg, Word.pauli_neg, Pauli.neg_neg]
theorem none_yet {P : ℕ → Prop} : ∀ k < 0, P k := fun _ h => absurd h (Nat.not_lt_zero _)
theorem one_more {P : ℕ → Prop} {K : ℕ} (h : ∀ k < K, P k) (now : P K) : ∀ k < K + 1, P k := fun k l =>
  (Nat.lt_succ_iff_lt_or_eq.1 l).elim (h k) (· ▸ now)
scoped infixr:60 " ;> " => Plan.seq
end LogicalQ.Many
