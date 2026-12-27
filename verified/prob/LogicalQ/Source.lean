import LogicalQ.AllFlows
import LogicalQ.Certificate
/-!
# Every true specification of the language has a proof

`AllFlows.lean` proves this for circuits.  Here is the same for programs as they are written, so that nobody has to ask which circuits are meant.

* `Steps` is the text of a program: its steps, with names for bits.  `for` is `Steps.each`, all rounds one after the other.
* `Source.program` reads this text: it gives the circuit and what the names mean, or nothing if the text is not allowed, for example because a
  name is not there.
* `Program.allowed` are the rules for a specification.
* **`Source.complete`: if the program of a text meets its specification, then a proof exists that the checker accepts.**

What is not here is recursion for every number: a program with `match n` is a text of this kind for each number `n`.
-/
namespace LogicalQ
open Circuit
variable {n : ℕ}

/-! ## Bits as they are written -/

/-- A bit in a step: names, 0 and 1, and `¬ ∧ ∨ ⊕ = ≠` -/
inductive Expr
  | const (b : Bool)
  | name (x : String)
  | not (e : Expr)
  | and (e f : Expr)
  | or (e f : Expr)
  | xor (e f : Expr)
  | eq (e f : Expr)
  | ne (e f : Expr)

deriving instance DecidableEq for Cond

namespace Cond
/-! A condition is written as short as it is easy: the sum of two sums is one sum, and 0 and 1 disappear. -/
abbrev no : Cond := .sum 0
abbrev yes : Cond := .not (.sum 0)
def flip : Cond → Cond
  | not e => e
  | e => not e
def plus : Cond → Cond → Cond
  | sum a, sum b => sum (a ^^^ b)
  | e, f => if e = no then f else if f = no then e else if e = yes then flip f else if f = yes then flip e else xor e f
def both (e f : Cond) : Cond := if e = no ∨ f = no then no else if e = yes then f else if f = yes then e else and e f
def any (e f : Cond) : Cond := if e = yes ∨ f = yes then yes else if e = no then f else if f = no then e else or e f
/-- `a` if `e` holds, else `b` -/
def choose (e a b : Cond) : Cond := if a = b then a else plus (and e a) (and (not e) b)

/-- `f` is made of some conditions: if a record gives values to all of these, then it gives `f` a value.  And it is about the first `N` results. -/
structure Of (V : Set Cond) (N : ℕ) (f : Cond) : Prop where
  abs : f.abs N
  known : ∀ l, Knows l V → ∃ b, ∀ s, holds l s → f.at s = b
/-- The value of `f` and that of `e` are the same function. -/
theorem no_at (s : Record) : no.at s = false := value_zero s
theorem yes_at (s : Record) : yes.at s = true := by
  change (!value 0 s) = true; rw [value_zero]; rfl
theorem flip_at (s : Record) : ∀ e, (flip e).at s = !e.at s
  | not e => by rw [flip, Cond.at, Bool.not_not]
  | sum _ | back _ | and _ _ | or _ _ | xor _ _ => rfl
theorem plus_at (s : Record) (e f : Cond) : (plus e f).at s = (e.at s ^^ f.at s) := by
  unfold plus; split
  · exact value_xor _ _ s
  · split; · subst_vars; rw [no_at, Bool.false_xor]
    split; · subst_vars; rw [no_at, Bool.xor_false]
    split; · subst_vars; rw [yes_at, flip_at, Bool.true_xor]
    split; · subst_vars; rw [yes_at, flip_at, Bool.xor_true]
    rfl
theorem both_at (s : Record) (e f : Cond) : (both e f).at s = (e.at s && f.at s) := by
  unfold both; split
  · rename_i h; rcases h with rfl | rfl <;> simp [no_at]
  split; · subst_vars; rw [yes_at, Bool.true_and]
  split; · subst_vars; rw [yes_at, Bool.and_true]
  rfl
theorem any_at (s : Record) (e f : Cond) : (any e f).at s = (e.at s || f.at s) := by
  unfold any; split
  · rename_i h; rcases h with rfl | rfl <;> simp [yes_at]
  split; · subst_vars; rw [no_at, Bool.false_or]
  split; · subst_vars; rw [no_at, Bool.or_false]
  rfl
theorem choose_at (s : Record) (e a b : Cond) : (choose e a b).at s = if e.at s then a.at s else b.at s := by
  unfold choose; split
  · subst_vars; rw [ite_self]
  · rw [plus_at]; simp only [Cond.at]; cases e.at s <;> simp

theorem no_abs {N : ℕ} : no.abs N := Nat.two_pow_pos N
theorem flip_abs {N : ℕ} : ∀ {e}, abs N e → abs N (flip e)
  | not _, h => h
  | sum _, h | back _, h | and _ _, h | or _ _, h | xor _ _, h => h
theorem plus_abs {N : ℕ} {e f : Cond} (h : e.abs N) (k : f.abs N) : (plus e f).abs N := by
  unfold plus; split
  · exact Nat.xor_lt_two_pow h k
  · split; · exact k
    split; · exact h
    split; · exact flip_abs k
    split; · exact flip_abs h
    exact ⟨h, k⟩
theorem both_abs {N : ℕ} {e f : Cond} (h : e.abs N) (k : f.abs N) : (both e f).abs N := by
  unfold both; split; · exact no_abs
  split; · exact k
  split; · exact h
  exact ⟨h, k⟩
theorem any_abs {N : ℕ} {e f : Cond} (h : e.abs N) (k : f.abs N) : (any e f).abs N := by
  unfold any; split; · exact no_abs
  split; · exact k
  split; · exact h
  exact ⟨h, k⟩
theorem choose_abs {N : ℕ} {e a b : Cond} (h : e.abs N) (k : a.abs N) (l : b.abs N) : (choose e a b).abs N := by
  unfold choose; split
  exacts [k, plus_abs ⟨h, k⟩ ⟨h, l⟩]

namespace Of
variable {V : Set Cond} {N : ℕ} {e f : Cond}
theorem const (b : Bool) : Of V N (if b then yes else no) := by
  cases b
  · exact ⟨no_abs, fun _ _ => ⟨false, fun s _ => no_at s⟩⟩
  · exact ⟨no_abs, fun _ _ => ⟨true, fun s _ => yes_at s⟩⟩
theorem flip (h : Of V N e) : Of V N e.flip := ⟨flip_abs h.abs, fun l k => let ⟨b, x⟩ := h.known l k; ⟨!b, fun s y => by rw [flip_at, x s y]⟩⟩
theorem plus (h : Of V N e) (k : Of V N f) : Of V N (e.plus f) :=
  ⟨plus_abs h.abs k.abs, fun l z => let ⟨b, x⟩ := h.known l z; let ⟨c, y⟩ := k.known l z; ⟨b ^^ c, fun s w => by rw [plus_at, x s w, y s w]⟩⟩
theorem both (h : Of V N e) (k : Of V N f) : Of V N (e.both f) :=
  ⟨both_abs h.abs k.abs, fun l z => let ⟨b, x⟩ := h.known l z; let ⟨c, y⟩ := k.known l z; ⟨b && c, fun s w => by rw [both_at, x s w, y s w]⟩⟩
theorem any (h : Of V N e) (k : Of V N f) : Of V N (e.any f) :=
  ⟨any_abs h.abs k.abs, fun l z => let ⟨b, x⟩ := h.known l z; let ⟨c, y⟩ := k.known l z; ⟨b || c, fun s w => by rw [any_at, x s w, y s w]⟩⟩
end Of

/-- The same condition, if `N` results are there: a circuit counts them from the last one. -/
def rel (N : ℕ) : Cond → Cond
  | sum m => total (((List.range N).filter fun i => m.testBit i).map fun i => back (N - 1 - i))
  | back k => back k
  | not e => not (e.rel N)
  | and e f => and (e.rel N) (f.rel N)
  | or e f => or (e.rel N) (f.rel N)
  | xor e f => xor (e.rel N) (f.rel N)
where
  total : List Cond → Cond
    | [] => sum 0
    | [e] => e
    | e :: l => xor e (total l)
theorem total_low {N : ℕ} : ∀ {l : List Cond}, (∀ e ∈ l, e.under N) → (rel.total l).under N
  | [], _ => Nat.two_pow_pos N
  | [_], h => h _ List.mem_cons_self
  | _ :: f :: l, h => ⟨h _ List.mem_cons_self, total_low (l := f :: l) fun g k => h g (List.mem_cons_of_mem _ k)⟩
theorem total_early {N : ℕ} {s : Record} : ∀ l : List Cond, ((rel.total l).early N).at s = l.foldr (fun e b => (e.early N).at s ^^ b) false
  | [] => by simp [rel.total, early, Cond.at, value_zero]
  | [e] => by simp [rel.total]
  | e :: f :: l => by
    have := total_early (N := N) (s := s) (f :: l)
    rw [rel.total, early, Cond.at, this, List.foldr_cons (l := f :: l)]
    simp
theorem rel_low {N : ℕ} : ∀ {e : Cond}, e.abs N → (e.rel N).under N
  | sum m, _ => total_low fun e h => by obtain ⟨i, -, rfl⟩ := List.mem_map.1 h; trivial
  | back _, _ => trivial
  | not e, h => rel_low (e := e) h
  | and _ _, h | or _ _, h | xor _ _, h => ⟨rel_low h.1, rel_low h.2⟩
/-- A sum is the sum of its results. -/
theorem value_sum (s : Record) : ∀ N m, m < 2 ^ N → value m s = ((List.range N).filter fun i => m.testBit i).foldr (fun i b => value (2 ^ i) s ^^ b) false
  | 0, m, h => by obtain rfl : m = 0 := by simpa using h
                  simp [value_zero]
  | N + 1, m, h => by
    have low := value_sum s N (m % 2 ^ N) (Nat.mod_lt _ (Nat.two_pow_pos N))
    have same : (List.range N).filter (fun i => (m % 2 ^ N).testBit i) = (List.range N).filter fun i => m.testBit i :=
      List.filter_congr fun i k => by rw [Nat.testBit_mod_two_pow, decide_eq_true (List.mem_range.1 k), Bool.true_and]
    have start : ∀ (l : List ℕ) (b : Bool), l.foldr (fun i b => value (2 ^ i) s ^^ b) b = (l.foldr (fun i b => value (2 ^ i) s ^^ b) false ^^ b) := by
      intro l b; induction l with
      | nil => simp
      | cons i l h => rw [List.foldr_cons, h, List.foldr_cons, Bool.xor_assoc]
    rw [List.range_succ, List.filter_append, List.foldr_append, start, ← same, ← low]
    cases t : m.testBit N
    · have : m % 2 ^ N = m := Nat.mod_eq_of_lt <| Nat.lt_pow_two_of_testBit _ fun i a => by
        rcases Nat.eq_or_lt_of_le a with rfl | a
        exacts [t, Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right two_pos a))]
      simp [t, this]
    · have : m = m % 2 ^ N ^^^ 2 ^ N := Nat.eq_of_testBit_eq fun i => by
        rw [Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_two_pow]
        rcases Nat.lt_trichotomy i N with a | rfl | a
        · simp [a, a.ne']
        · simp [t]
        · rw [Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right two_pos a))]; simp [a.ne]
      nth_rewrite 1 [this]
      simp [t, value_xor]
theorem back_early {N : ℕ} (s : Record) : ∀ L : List ℕ, (∀ i ∈ L, i < N) →
    (L.map fun i => back (N - 1 - i)).foldr (fun e b => (e.early N).at s ^^ b) false = L.foldr (fun i b => value (2 ^ i) s ^^ b) false
  | [], _ => rfl
  | i :: L, h => by
    have k := h i List.mem_cons_self
    rw [List.map_cons, List.foldr_cons, List.foldr_cons, back_early s L fun j m => h j (List.mem_cons_of_mem _ m), early, if_pos (by omega),
      show N - 1 - (N - 1 - i) = i by omega]
    rfl
theorem rel_early {N : ℕ} (s : Record) : ∀ {e : Cond}, e.abs N → ((e.rel N).early N).at s = e.at s
  | sum m, h => by
    rw [rel, total_early, Cond.at, value_sum s N m h]
    exact back_early s _ fun i k => List.mem_range.1 (List.mem_filter.1 k).1
  | back _, h => h.elim
  | not e, h => by rw [rel, early, Cond.at, rel_early s (e := e) h, Cond.at]
  | and _ _, h | or _ _, h | xor _ _, h => by rw [rel, early, Cond.at, rel_early s h.1, rel_early s h.2, Cond.at]
theorem Of.uses {V : Set Cond} {N : ℕ} {e : Cond} (h : Of V N e) : (e.rel N).uses (insert e V) N := ⟨rel_low h.abs, e, .inl rfl, fun s => rel_early s h.abs⟩
theorem Of.insert {V : Set Cond} {N : ℕ} {e : Cond} (h : Of V N e) (l : List (ℕ × Bool)) (k : Knows l V) : Knows l (insert e V) := by
  rintro f (rfl | i)
  exacts [h.known l k, k f i]
end Cond

/-- What the names of bits mean -/
abbrev Names := List (String × Cond)
/-- The condition for a bit.  There is none if a name is not there. -/
def Expr.cond (names : Names) : Expr → Option Cond
  | const b => some (if b then .yes else .no)
  | name x => names.lookup x
  | not e => (e.cond names).map .flip
  | and e f => do return (← e.cond names).both (← f.cond names)
  | or e f => do return (← e.cond names).any (← f.cond names)
  | xor e f | ne e f => do return (← e.cond names).plus (← f.cond names)
  | eq e f => do return ((← e.cond names).plus (← f.cond names)).flip

/-! ## Programs as they are written -/

/-- The steps of a program.  Qubits are numbers here, because no step can change the name of a qubit, and bits have their names.  Each step stands
in front of the steps that come `next`. -/
inductive Steps (n : ℕ)
  | done
  /-- a gate, or a Pauli operator: some quarter turns (`Gates.lean`) -/
  | gate (g : Circuit n) (next : Steps n)
  /-- `P^e` -/
  | pauli (p : Word n) (e : Expr) (next : Steps n)
  /-- `q ← |0⟩` -/
  | zero (q : Fin n) (next : Steps n)
  /-- `x ← M(P)`, or only `M(P)` -/
  | measure (x : Option String) (p : Word n) (next : Steps n)
  /-- `x ← e` -/
  | bit (x : String) (e : Expr) (next : Steps n)
  | abort (next : Steps n)
  /-- `if e { … } else { … }` -/
  | decide (e : Expr) (yes no : Steps n) (next : Steps n)
  /-- `x, y ← F(d, e)`: the program `F` with its own names.  `given` are its names for the bits that go in, `found` are new names for what comes
  out. -/
  | call (given : List (String × Expr)) (body : Steps n) (found : List (String × Expr)) (next : Steps n)
/-- `for i ∈ l { … }` -/
def Steps.each {α : Type} (l : List α) (f : α → Steps n → Steps n) (next : Steps n) : Steps n := l.foldr f next

/-- Quarter turns, one after the other -/
def Circuit.gate : Circuit n → Bool
  | rot p => p.good
  | seq c d => c.gate && d.gate
  | _ => false
/-- `c`, and then `d` -/
def Circuit.then : Circuit n → Circuit n → Circuit n
  | seq c c', d => seq c (c'.then d)
  | _, d => d

/-- The names after a decision.  A name that has a value in only one branch is not there any more. -/
def joined (e : Cond) (yes no : Names) : Names :=
  yes.filterMap fun (x, _) => do return (x, e.choose (← yes.lookup x) (← no.lookup x))
/-- The meaning of some names -/
def Names.of (names : Names) (l : List (String × Expr)) : Option Names := l.mapM fun (x, e) => (e.cond names).map (x, ·)

/-- **What some steps mean**, if the bits have these `names` and `N` results are there: the circuit, and the names afterwards.  A decision about a
number is no decision: only one of its blocks is a part of the program. -/
def Steps.read : Steps n → Names → ℕ → Option (Circuit n × Names)
  | done, names, _ => some (.skip, names)
  | gate g next, names, N => if g.gate then do let (c, names') ← next.read names N; return (.seq g c, names') else none
  | pauli p e next, names, N => if p.good then do
      let f ← e.cond names
      let (c, names') ← next.read names N
      return (.seq (if f = .yes then .pauli p else .fix (f.rel N) p) c, names') else none
  | zero q next, names, N => do let (c, names') ← next.read names (N + 1); return (.seq (.prepare q q.2) c, names')
  | measure x p next, names, N => if p.good then do
      let (c, names') ← next.read (x.toList.map (·, .sum (2 ^ N)) ++ names) (N + 1)
      return (.seq (.meas p) c, names') else none
  | bit x e next, names, N => do next.read ((x, ← e.cond names) :: names) N
  | abort next, names, N => do let (c, names') ← next.read names N; return (.seq .abort c, names')
  | decide e yes no next, names, N => do
      let f ← e.cond names
      if f = .yes then
        let (a, names₁) ← yes.read names N
        let (c, names') ← next.read names₁ (N + a.size)
        return (a.then c, names')
      else if f = .no then
        let (a, names₁) ← no.read names N
        let (c, names') ← next.read names₁ (N + a.size)
        return (a.then c, names')
      else
        let (a, names₁) ← yes.read names N
        let (b, names₂) ← no.read names N
        let (c, names') ← next.read (joined f names₁ names₂) (N + max a.size b.size)
        return (.seq (.ite (f.rel N) a b) c, names')
  | call given body found next, names, N => do
      let own ← names.of given
      let (a, own') ← body.read own N
      let new ← own'.of found
      let (c, names') ← next.read (new ++ names) (N + a.size)
      return (a.then c, names')

/-- A program as it is written: its first line, its steps, and what it returns.  The bits that go in are the first `known` results.  Of what comes
out, the bits are given by their names in the program. -/
structure Source (n : ℕ) where
  inputs : List (Port n)
  known : ℕ := 0
  /-- the names of the bits that go in, and their numbers -/
  bits : List (String × ℕ) := []
  steps : Steps n
  outputs : List (Port n × List String)

/-- **The program that a text means** -/
def Source.program (t : Source n) : Option (Program n) := do
  if t.bits.all (·.2 < t.known) then
    let (circuit, names) ← t.steps.read (t.bits.map fun (x, i) => (x, .sum (2 ^ i))) t.known
    let outputs ← t.outputs.mapM fun (q, xs) => (xs.mapM fun x => names.lookup x).map fun bits => { q with bits }
    return { circuit, inputs := t.inputs, outputs, known := t.known }
  else none

/-! ## The circuit of a text is plain -/

def Names.conds (names : Names) : Set Cond := {e | ∃ x, (x, e) ∈ names}
def Names.low (names : Names) (N : ℕ) : Prop := ∀ x e, (x, e) ∈ names → e.abs N
theorem Names.low.more {names : Names} {N M : ℕ} (h : names.low N) (k : N ≤ M) : names.low M := fun x e i => (h x e i).more k

theorem lookup_mem {names : Names} {x : String} {e : Cond} (h : names.lookup x = some e) : (x, e) ∈ names := by
  induction names with
  | nil => cases h
  | cons f names ih =>
    obtain ⟨y, g⟩ := f
    rw [List.lookup_cons] at h
    split at h
    · rename_i a; cases h; rw [eq_of_beq a]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)
theorem Names.of_lookup {names : Names} {N : ℕ} (low : names.low N) {x : String} {e : Cond} (h : names.lookup x = some e) : Cond.Of names.conds N e :=
  ⟨low x e (lookup_mem h), fun _ k => k e ⟨x, lookup_mem h⟩⟩
theorem Expr.of {names : Names} {N : ℕ} (low : names.low N) : ∀ {e : Expr} {f : Cond}, e.cond names = some f → Cond.Of names.conds N f := by
  intro e; induction e with
  | const b => intro f h; cases h; exact .const b
  | name x => exact fun h => Names.of_lookup low h
  | not e he => intro f h; obtain ⟨a, x, rfl⟩ := Option.map_eq_some_iff.1 h; exact (he x).flip
  | and e f he hf | or e f he hf | xor e f he hf | ne e f he hf | eq e f he hf =>
    intro g h
    simp only [cond, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨a, x, b, y, rfl⟩ := h
    first | exact (he x).both (hf y) | exact (he x).any (hf y) | exact (he x).plus (hf y) | exact ((he x).plus (hf y)).flip

theorem then_size : ∀ {c d : Circuit n} {V V' : Set Cond} {N : ℕ}, Plain V N c V' → (c.then d).size = c.size + d.size := by
  intro c d V V' N p
  induction p with
  | done => exact (Nat.zero_add _).symm
  | bits _ _ ih => exact ih
  | _ => simp_all [Circuit.then, Circuit.size, Nat.add_assoc]
theorem Plain.then {V V' V₂ : Set Cond} {N : ℕ} {c d : Circuit n} (p : Plain V N c V') : Plain V' (N + c.size) d V₂ → Plain V N (c.then d) V₂ := by
  induction p with
  | done => exact fun q => q
  | bits more _ ih => exact fun q => .bits more (ih q)
  | quiet a _ ih => intro q; refine .quiet a (ih ?_); rwa [Circuit.size, a.size, Nat.zero_add] at q
  | meas g _ ih => intro q; refine .meas g (ih ?_); rwa [Circuit.size, Circuit.size, ← Nat.add_assoc] at q
  | prepare a h _ ih => intro q; refine .prepare a h (ih ?_); rwa [Circuit.size, ← Nat.add_assoc] at q
  | ite u a b names _ _ _ ih => intro q; refine .ite u a b names (ih ?_); rwa [Circuit.size, Circuit.size, ← Nat.add_assoc] at q

theorem gate_quiet {V : Set Cond} {N : ℕ} : ∀ {g : Circuit n}, g.gate = true → Quiet V N g
  | rot _, h => .rot h
  | seq c d, h => by rw [gate, Bool.and_eq_true] at h; exact .seq (gate_quiet h.1) (gate_quiet h.2)
  | .skip, h | .abort, h | .meas _, h | .ite _ _ _, h => by cases h

theorem mapM_mem {α β : Type} {f : α → Option β} : ∀ {l : List α} {r : List β}, l.mapM f = some r → ∀ y ∈ r, ∃ x ∈ l, f x = some y
  | [], r, h, y, m => by
    rw [List.mapM_nil] at h; cases h; cases m
  | x :: l, r, h, y, m => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨z, a, r', b, rfl⟩ := h
    rcases List.mem_cons.1 m with rfl | m
    · exact ⟨x, List.mem_cons_self, a⟩
    · obtain ⟨u, i, k⟩ := mapM_mem b y m; exact ⟨u, List.mem_cons_of_mem _ i, k⟩
theorem Names.of_right {names own : Names} {N : ℕ} (low : names.low N) : ∀ {l : List (String × Expr)}, names.of l = some own →
    ∀ x f, (x, f) ∈ own → Cond.Of names.conds N f := by
  intro l h x f i
  obtain ⟨⟨y, e⟩, -, q⟩ := mapM_mem h _ i
  obtain ⟨g, a, b⟩ := Option.map_eq_some_iff.1 q
  cases b; exact Expr.of low a

/-- **Conditions use only what has a name**: this is why the theorem about circuits is a theorem about texts. -/
theorem Steps.plain : ∀ (t : Steps n) {names names' : Names} {N : ℕ} {c : Circuit n}, t.read names N = some (c, names') → names.low N →
    Plain names.conds N c names'.conds ∧ names'.low (N + c.size) := by
  intro t
  induction t with
  | done => intro names names' N c h low; cases h; exact ⟨.done, low⟩
  | gate g next ih =>
    intro names names' N c h low
    rw [read] at h; split at h
    · rename_i good
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨d, _, r, rfl, rfl⟩ := h
      obtain ⟨p, l⟩ := ih r low
      have q := gate_quiet (V := names.conds) (N := N) good
      exact ⟨.quiet q p, by rwa [Circuit.size, q.size, Nat.zero_add]⟩
    · cases h
  | abort next ih =>
    intro names names' N c h low
    simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
    obtain ⟨d, _, r, rfl, rfl⟩ := h
    obtain ⟨p, l⟩ := ih r low
    exact ⟨.quiet .abort p, by rwa [Circuit.size, show (Circuit.abort : Circuit n).size = 0 from rfl, Nat.zero_add]⟩
  | pauli p e next ih =>
    intro names names' N c h low
    rw [read] at h; split at h
    · rename_i good
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨f, x, d, _, r, rfl, rfl⟩ := h
      obtain ⟨q, l⟩ := ih r low
      have o := Expr.of low x
      have two : Quiet (insert f names.conds) N (seq (rot p) (rot p)) := .seq (.rot good) (.rot good)
      have a : Quiet (insert f names.conds) N (if f = .yes then .pauli p else .fix (f.rel N) p) := by
        split
        exacts [two, .ite o.uses two .skip]
      exact ⟨.bits o.insert (.quiet a (.bits (fun _ k g i => k g (.inr i)) q)), by rwa [Circuit.size, a.size, Nat.zero_add]⟩
    · cases h
  | zero q next ih =>
    intro names names' N c h low
    simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
    obtain ⟨d, _, r, rfl, rfl⟩ := h
    obtain ⟨p, l⟩ := ih r (low.more (Nat.le_succ N))
    exact ⟨.prepare q q.2 p, by rwa [Circuit.size, ← Nat.add_assoc]⟩
  | measure x p next ih =>
    intro names names' N c h low
    rw [read] at h; split at h
    · rename_i good
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨d, _, r, rfl, rfl⟩ := h
      have mem : ∀ y e, (y, e) ∈ x.toList.map (fun z => (z, Cond.sum (2 ^ N))) ++ names → e = .sum (2 ^ N) ∨ (y, e) ∈ names := fun y e i => by
        rcases List.mem_append.1 i with i | i
        · obtain ⟨z, -, k⟩ := List.mem_map.1 i; exact .inl (Prod.mk.inj k).2.symm
        · exact .inr i
      obtain ⟨q, l⟩ := ih r fun y e i => (mem y e i).elim (fun k => by rw [k]; exact Nat.pow_lt_pow_right one_lt_two (Nat.lt_succ_self N))
        fun i => (low y e i).more (Nat.le_succ N)
      refine ⟨.meas good (.bits (fun _ k f i => ?_) q), by rwa [Circuit.size, Circuit.size, ← Nat.add_assoc]⟩
      obtain ⟨y, i⟩ := i
      exact (mem y f i).elim (fun e => k f (.inl e)) fun i => k f (.inr ⟨y, i⟩)
    · cases h
  | bit x e next ih =>
    intro names names' N c h low
    simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨f, a, r⟩ := h
    have o := Expr.of low a
    obtain ⟨q, l⟩ := ih r fun y e i => by
      rcases List.mem_cons.1 i with i | i
      exacts [by cases i; exact o.abs, low y e i]
    refine ⟨.bits (fun l k g i => ?_) q, l⟩
    obtain ⟨y, i⟩ := i
    rcases List.mem_cons.1 i with i | i
    exacts [by cases i; exact o.known l k, k g ⟨y, i⟩]
  | decide e yes no next hy hn ih =>
    intro names names' N c h low
    rw [read] at h
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨f, x, h⟩ := h
    have o := Expr.of low x
    split at h
    · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨a, _, r₁, d, _, r, rfl, rfl⟩ := h
      obtain ⟨p, l⟩ := hy r₁ low; obtain ⟨q, l'⟩ := ih r l
      exact ⟨p.then q, by rwa [then_size p, ← Nat.add_assoc]⟩
    split at h
    · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨a, _, r₁, d, _, r, rfl, rfl⟩ := h
      obtain ⟨p, l⟩ := hn r₁ low; obtain ⟨q, l'⟩ := ih r l
      exact ⟨p.then q, by rwa [then_size p, ← Nat.add_assoc]⟩
    · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨a, names₁, r₁, b, names₂, r₂, d, _, r, rfl, rfl⟩ := h
      obtain ⟨p₁, l₁⟩ := hy r₁ low; obtain ⟨p₂, l₂⟩ := hn r₂ low
      have mem : ∀ y g, (y, g) ∈ joined f names₁ names₂ → ∃ u v, (y, u) ∈ names₁ ∧ (y, v) ∈ names₂ ∧ g = f.choose u v := fun y g i => by
        obtain ⟨⟨z, w⟩, -, k⟩ := List.mem_filterMap.1 i
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at k
        obtain ⟨u, hu, v, hv, rfl, rfl⟩ := k
        exact ⟨u, v, lookup_mem hu, lookup_mem hv, rfl⟩
      obtain ⟨q, l⟩ := ih r fun y g i => by
        obtain ⟨u, v, hu, hv, rfl⟩ := mem y g i
        exact Cond.choose_abs (o.abs.more (Nat.le_add_right _ _)) ((l₁ y u hu).more (by omega)) ((l₂ y v hv).more (by omega))
      have p₁ := p₁.keep {f}; have p₂ := p₂.keep {f}
      have out : ∀ l, Knows l names.conds → Knows l (names.conds ∪ {f}) := fun l k g i => i.elim (k g) fun i => by cases i; exact o.known l k
      have at_ : ∀ s, ((f.rel N).early N).at s = f.at s := fun s => Cond.rel_early s o.abs
      refine ⟨.bits out (.ite (V₃ := (joined f names₁ names₂).conds) ⟨Cond.rel_low o.abs, f, .inr rfl, at_⟩ p₁ p₂ (fun g i => ?_) q),
        by rwa [Circuit.size, Circuit.size, ← Nat.add_assoc]⟩
      obtain ⟨y, i⟩ := i
      obtain ⟨u, v, hu, hv, rfl⟩ := mem y g i
      exact ⟨⟨u, .inl ⟨y, hu⟩, fun s k => by rw [Cond.choose_at, ← at_ s, k]; rfl⟩, v, .inl ⟨y, hv⟩, fun s k => by rw [Cond.choose_at, ← at_ s, k]; rfl⟩
  | call given body found next hb ih =>
    intro names names' N c h low
    simp only [read, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h
    obtain ⟨own, x, a, own', r₁, new, y, d, _, r, rfl, rfl⟩ := h
    have o := Names.of_right low x
    obtain ⟨p, l⟩ := hb r₁ fun z e i => (o z e i).abs
    have o' := Names.of_right l y
    obtain ⟨q, l'⟩ := ih r fun z e i => (List.mem_append.1 i).elim (fun i => (o' z e i).abs) fun i => (low z e i).more (Nat.le_add_right _ _)
    have p := p.keep names.conds
    refine ⟨.bits (W := own.conds ∪ names.conds) (fun l k g i => i.elim (fun ⟨z, i⟩ => (o z g i).known l k) (k g)) (p.then (.bits (fun l k g i => ?_) q)),
      by rwa [then_size p, ← Nat.add_assoc]⟩
    obtain ⟨z, i⟩ := i
    exact (List.mem_append.1 i).elim (fun i => (o' z g i).known l fun h j => k h (.inl j)) fun i => k g (.inr ⟨z, i⟩)

/-! ## Blocks of codes

If the codes of the blocks are proved, then their checks are as `AllFlows.lean` needs them. -/

section Placed
variable {k : ℕ} {qs : List (Fin n)}

theorem spread_bit (qs : List (Fin n)) (v : BitVec k) (q : Fin n) :
    (Word.placed.spread qs v).toNat.testBit q = true ↔ ∃ i, qs[i]? = some q ∧ v.toNat.testBit i = true := by
  have go : ∀ l : List (Fin n × ℕ), (l.foldr (fun x (u : BitVec n) => .twoPow n x.1 ||| u) 0).toNat.testBit q = true ↔ ∃ x ∈ l, x.1 = q := by
    intro l; induction l with
    | nil => simp
    | cons x l ih =>
      rw [List.foldr_cons, BitVec.toNat_or, Nat.testBit_or, Bool.or_eq_true, ih, BitVec.toNat_twoPow, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right one_lt_two x.1.isLt),
        Nat.testBit_two_pow, decide_eq_true_eq, Fin.val_inj]
      simp
  rw [Word.placed.spread, go]
  constructor
  · rintro ⟨⟨q', i⟩, m, rfl⟩
    obtain ⟨a, b⟩ := List.mem_filter.1 m
    exact ⟨i, List.mem_zipIdx_iff_getElem?.1 a, b⟩
  · rintro ⟨i, a, b⟩
    exact ⟨(q, i), List.mem_filter.2 ⟨List.mem_zipIdx_iff_getElem?.2 a, b⟩, rfl⟩

/-- The bits of a placed word: on the qubits of the block they are those of the word, and everywhere else 0. -/
theorem spread_in (len : qs.length = k) (nodup : qs.Nodup) (v : BitVec k) (i : Fin k) : bits (Word.placed.spread qs v) (qs[i]'(by rw [len]; exact i.isLt)) = bits v i := by
  have : (Word.placed.spread qs v).toNat.testBit (qs[i]'(by rw [len]; exact i.isLt)) = v.toNat.testBit i := by
    rw [Bool.eq_iff_iff, spread_bit]
    constructor
    · rintro ⟨j, a, b⟩
      obtain ⟨h, a⟩ := List.getElem?_eq_some_iff.1 a
      rwa [← (List.Nodup.getElem_inj_iff nodup).1 a]
    · exact fun b => ⟨i, List.getElem?_eq_getElem _, b⟩
  rw [bits, bits, this]
theorem spread_out {v : BitVec k} {q : Fin n} (h : q ∉ qs) : bits (Word.placed.spread qs v) q = 0 := by
  rw [bits, if_neg]
  rw [spread_bit]; rintro ⟨i, a, -⟩; exact h (List.mem_of_getElem? a)

theorem spread_dot (len : qs.length = k) (nodup : qs.Nodup) (v w : BitVec k) :
    bits (Word.placed.spread qs v) ⬝ᵥ bits (Word.placed.spread qs w) = bits v ⬝ᵥ bits w := by
  unfold dotProduct
  symm
  refine Finset.sum_of_injOn (fun i : Fin k => qs[i]'(by rw [len]; exact i.isLt)) (fun i _ j _ e => ?_) (fun _ _ => Finset.mem_coe.2 (Finset.mem_univ _))
    (fun q _ h => ?_) fun i _ => ?_
  · exact Fin.ext ((List.Nodup.getElem_inj_iff nodup).1 e)
  · rw [spread_out, zero_mul]
    intro m
    obtain ⟨i, l, rfl⟩ := List.mem_iff_getElem.1 m
    exact h ⟨⟨i, by rwa [← len]⟩, Finset.mem_coe.2 (Finset.mem_univ _), rfl⟩
  · rw [spread_in len nodup, spread_in len nodup]
theorem spread_xor (len : qs.length = k) (nodup : qs.Nodup) (v w : BitVec k) :
    bits (Word.placed.spread qs (v ^^^ w)) = bits (Word.placed.spread qs v) + bits (Word.placed.spread qs w) := by
  funext q
  rw [Pi.add_apply]
  by_cases m : q ∈ qs
  · obtain ⟨i, l, rfl⟩ := List.mem_iff_getElem.1 m
    have : ∀ u : BitVec k, bits (Word.placed.spread qs u) qs[i] = bits u ⟨i, by rwa [← len]⟩ := fun u => spread_in len nodup u ⟨i, by rwa [← len]⟩
    rw [this, this, this]
    have := congrFun (Word.bits_xor v w) ⟨i, by rwa [← len]⟩
    exact this
  · rw [spread_out m, spread_out m, spread_out m, add_zero]

theorem placed_comm (len : qs.length = k) (nodup : qs.Nodup) (p q : Word k) : (p.placed (n := n) qs).comm (q.placed qs) = p.comm q := by
  rw [← Word.pauli_comm, ← Word.pauli_comm]
  simp only [Pauli.comm, Word.pauli, Word.placed]
  exact decide_eq_decide.2 (by rw [spread_dot len nodup, spread_dot len nodup])
theorem placed_mul (len : qs.length = k) (nodup : qs.Nodup) (p q : Word k) : (p.mul q).placed (n := n) qs = (p.placed qs).mul (q.placed qs) := by
  refine Word.inj ?_
  rw [Word.pauli_mul]
  have a := Word.pauli_mul p q
  simp only [Word.pauli, Pauli.mul, Pauli.mk.injEq] at a
  simp only [Word.pauli, Pauli.mul, Word.placed, Pauli.mk.injEq, spread_dot len nodup]
  exact ⟨a.1, spread_xor len nodup _ _, spread_xor len nodup _ _⟩
theorem placed_one : (Word.one : Word k).placed qs = (Word.one : Word n) := by
  have : Word.placed.spread qs (0 : BitVec k) = (0 : BitVec n) := by
    refine BitVec.eq_of_toNat_eq (Nat.eq_of_testBit_eq fun i => ?_)
    by_cases h : i < n
    · have := (spread_bit qs (0 : BitVec k) ⟨i, h⟩).not.2 (by simp)
      simpa using this
    · rw [Nat.testBit_lt_two_pow ((BitVec.isLt _).trans_le (Nat.pow_le_pow_right two_pos (Nat.not_lt.1 h)))]; simp
  simp only [Word.one, Word.placed, this]
theorem placed_good (len : qs.length = k) (nodup : qs.Nodup) {p : Word k} (h : p.good = true) : (p.placed (n := n) qs).good = true := by
  simp only [Word.good, decide_eq_true_eq] at h ⊢
  rw [← placed_mul len nodup, h, placed_one]
/-- Operators of two blocks commute. -/
theorem placed_apart {k' : ℕ} {qs' : List (Fin n)} (h : List.Disjoint qs qs') (p : Word k) (q : Word k') : (p.placed qs).comm (q.placed qs') = true := by
  have zero : ∀ (v : BitVec k) (w : BitVec k'), bits (Word.placed.spread qs v) ⬝ᵥ bits (Word.placed.spread qs' w) = 0 := fun v w =>
    Finset.sum_eq_zero fun q _ => by
      by_cases m : q ∈ qs
      · rw [spread_out (fun m' => h m m'), mul_zero]
      · rw [spread_out m, zero_mul]
  rw [← Word.pauli_comm]
  simp only [Pauli.comm, Word.pauli, Word.placed, zero, dotProduct_comm (bits (Word.placed.spread qs' _)), decide_true]
end Placed

/-- Some state has the value 1 for each check, if each check has an error that only this one sees. -/
theorem proj_ne : ∀ {S : List (Word n)}, (∀ s ∈ S, s.good = true) → (∀ s ∈ S, ∀ t ∈ S, s.comm t = true) →
    (∀ s ∈ S, ∃ e : Word n, s.comm e = false ∧ ∀ t ∈ S, t = s ∨ t.comm e = true) → proj S ≠ 0
  | [], _, _, _ => one_ne
  | s :: S, g, c, h => by
    have gS := fun t i => g t (List.mem_cons_of_mem s i)
    have cS := fun t i u j => c t (List.mem_cons_of_mem s i) u (List.mem_cons_of_mem s j)
    have ih : proj S ≠ 0 := proj_ne gS cS fun t i => by
      obtain ⟨e, a, b⟩ := h t (List.mem_cons_of_mem s i); exact ⟨e, a, fun u j => b u (List.mem_cons_of_mem s j)⟩
    have gs := op_good ((Word.pauli_good s).trans (g s List.mem_cons_self))
    have keep := proj_comm (S := S) (a := s) fun t i => c t (List.mem_cons_of_mem s i) s List.mem_cons_self
    rw [proj]
    by_cases i : s ∈ S
    · have fix := proj_fix gS cS s i
      have : proj S * half s.pauli false = proj S := by
        simp only [half, Bool.false_eq_true, if_false, one_smul, mul_smul_comm, mul_add, mul_one, ← keep, fix]; module
      rwa [this]
    · obtain ⟨e, a, b⟩ := h s List.mem_cons_self
      have ce := proj_comm (S := S) (a := e) fun t j => (b t (List.mem_cons_of_mem s j)).resolve_left fun x => i (x ▸ j)
      intro zero
      -- then the check has the value −1 for all these states, and after the error it has the value 1
      have minus : s.pauli.op * proj S = (-1 : ℂ) • proj S := by
        simp only [half, Bool.false_eq_true, if_false, one_smul, mul_smul_comm, mul_add, mul_one, ← keep] at zero
        have := (smul_eq_zero.1 zero).resolve_left (by norm_num)
        exact (neg_eq_of_add_eq_zero_right this).symm.trans (neg_one_smul ℂ _).symm
      have turn : s.pauli.op * e.pauli.op = (-1 : ℂ) • (e.pauli.op * s.pauli.op) := by
        have := op_comm (p := s.pauli) (q := e.pauli); rw [Word.pauli_comm, a, if_neg Bool.false_ne_true] at this
        exact this.trans (neg_one_smul ℂ _).symm
      have e2 : e.pauli.op * proj S = 0 := by
        have y : s.pauli.op * (e.pauli.op * proj S) = e.pauli.op * proj S := by
          rw [← mul_assoc, turn, smul_mul_assoc, mul_assoc, minus, mul_smul_comm, smul_smul]; norm_num
        have z : s.pauli.op * (e.pauli.op * proj S) = (-1 : ℂ) • (e.pauli.op * proj S) := by rw [ce, ← mul_assoc, minus, smul_mul_assoc]
        have h := y.symm.trans z
        have two : (2 : ℂ) • (e.pauli.op * proj S) = 0 := by
          rw [two_smul]; nth_rewrite 2 [h]; rw [← one_smul ℂ (e.pauli.op * proj S), smul_smul, ← add_smul]; norm_num
        exact (smul_eq_zero.1 two).resolve_left two_ne_zero
      -- an operator can be undone
      obtain ⟨f, hf⟩ := op_inverse e
      exact ih (by rw [← one_mul (proj S), ← hf, mul_assoc, e2, mul_zero])
where
  op_inverse (e : Word n) : ∃ f : Oper n, f * e.pauli.op = 1 := by
    by_cases g : e.pauli.good = true
    · exact ⟨_, op_good g⟩
    · have : (e.turn).pauli.good = true := by
        simp only [Pauli.good, decide_eq_true_eq, Pauli.mul, Pauli.one, Pauli.mk.injEq, two_zero, and_true, Word.pauli, Word.turn] at g ⊢
        generalize bits e.z ⬝ᵥ bits e.x = b at g ⊢
        generalize e.a = a at g ⊢
        revert g; revert a b; decide
      refine ⟨Complex.I • e.turn.pauli.op, ?_⟩
      have := op_good this
      rw [Word.pauli_turn, op_turn] at this ⊢
      rw [smul_mul_assoc, ← mul_smul_comm]; exact this

/-- The code of a block is proved: this is what its own proof says about the size, X̄ and Z̄. -/
def Rows.Proved (c : Rows) : Prop := ∃ k free, (Sheet.of c.words k free).code.Has .size

/-- What a proof of a code says about its checks: each one is an observable, they commute, and there are some that are enough: the others are
products of these, and each of these has its own error. -/
theorem Rows.Proved.checks {c : Rows} (h : c.Proved) : ∃ B : List (Word c.k), (∀ s ∈ B, s.good = true) ∧ (∀ s ∈ B, ∀ t ∈ B, s.comm t = true) ∧
    (∀ s ∈ B, ∃ e : Word c.k, s.comm e = false ∧ ∀ t ∈ B, t = s ∨ t.comm e = true) ∧ ∀ s ∈ c.S, ∃ l : List (Word c.k), (∀ t ∈ l, t ∈ B) ∧ s = l.foldr Word.mul .one := by
  obtain ⟨k, free, ⟨good, comm⟩, ⟨-, errors, products⟩, -⟩ := h
  let w : Fin (c.k - k) → Word c.k := fun i => (Sheet.of c.words k free).S.getD i ⟨0, 0, 0⟩
  have same : ∀ i, (Sheet.of c.words k free).code.S i = (w i).pauli := fun _ => rfl
  refine ⟨List.ofFn w, fun s a => ?_, fun s a t b => ?_, fun s a => ?_, fun s m => ?_⟩
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 a; rw [← Word.pauli_good]; exact good i
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 a; obtain ⟨j, rfl⟩ := (List.mem_ofFn ..).1 b; rw [← Word.pauli_comm]; exact comm i j
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 a
    obtain ⟨e, h⟩ := errors i
    obtain ⟨e, rfl⟩ := Word.all e
    simp only [same, Word.pauli_comm] at h
    refine ⟨e, by simpa using (h i).not.2 (by simp), fun t b => ?_⟩
    obtain ⟨j, rfl⟩ := (List.mem_ofFn ..).1 b
    by_cases x : j = i
    exacts [.inl (by rw [x]), .inr ((h j).2 x)]
  · obtain ⟨j, l, rfl⟩ := List.mem_iff_getElem.1 m
    have own : c.S.getD j ⟨0, 0, 0⟩ = c.S[j] := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem l, Option.getD_some]
    by_cases f : j ∈ free.take (c.k - k)
    · obtain ⟨i, x, rfl⟩ := List.mem_iff_getElem.1 f
      have i' : i < c.k - k := x.trans_le (List.length_take_le ..)
      refine ⟨[w ⟨i, i'⟩], fun t a => ?_, ?_⟩
      · rw [List.mem_singleton.1 a]; exact (List.mem_ofFn ..).2 ⟨_, rfl⟩
      · rw [List.foldr_cons, List.foldr_nil, Word.mul_one]
        change _ = ((free.take (c.k - k)).map fun i => (c.words.getD 0 []).getD i ⟨0, 0, 0⟩).getD i ⟨0, 0, 0⟩
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem x]; exact own.symm
    · obtain ⟨l', e⟩ := products c.S[j].pauli (List.mem_map_of_mem (List.mem_map.2 ⟨(c.S[j], j), List.mem_filter.2
        ⟨List.mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem l), by simpa using f⟩, rfl⟩))
      refine ⟨l'.map w, fun t a => ?_, Word.inj ?_⟩
      · obtain ⟨i, -, rfl⟩ := List.mem_map.1 a; exact (List.mem_ofFn ..).2 ⟨i, rfl⟩
      · rw [e]; clear e
        induction l' with
        | nil => exact Word.pauli_one.symm
        | cons i l' h => rw [List.map_cons, List.foldr_cons, List.map_cons, List.foldr_cons, Word.pauli_mul, ← h]; rfl

/-! ## The theorem -/

/-- **The rules for a specification.**  Different names are different qubits, a block has as many qubits as its code, the bits of `q : Five[s]` have
their places (`Program.fits`), and each left side is an observable that changes no check of a block that goes in. -/
def Program.allowed (p : Program n) (spec : List (Term × Term)) : Bool :=
  decide (p.inputs.flatMap (·.qubits)).Nodup && (p.inputs.all fun q => q.code.all fun c => q.qubits.length = c.k) && p.fits spec &&
  spec.all fun f => (p.before f).good && (unsigned p.inputs).all (·.comm (p.before f))

theorem Program.begins {p : Program n} {spec : List (Term × Term)} (a : p.allowed spec = true)
    (codes : ∀ q ∈ p.inputs, ∀ c, q.code = some c → c.Proved) : p.Begins := by
  simp only [allowed, Bool.and_eq_true, decide_eq_true_eq] at a
  obtain ⟨⟨⟨nodup, size⟩, -⟩, -⟩ := a
  obtain ⟨nodup, apart⟩ := List.nodup_flatMap.1 nodup
  have size : ∀ q ∈ p.inputs, ∀ c, q.code = some c → q.qubits.length = c.k := fun q i c e => by
    have := List.all_eq_true.1 size q i; rw [e] at this; simpa using this
  have apart : ∀ q ∈ p.inputs, ∀ q' ∈ p.inputs, q ≠ q' → List.Disjoint q.qubits q'.qubits := fun q i q' j ne =>
    List.Pairwise.forall (R := fun a b : Port n => List.Disjoint a.qubits b.qubits) (fun _ _ h => h.symm) apart i j ne
  -- all checks that are enough, for all blocks
  choose! B good comm errors products using fun (c : Rows) (h : c.Proved) => h.checks
  let all : List (Word n) := p.inputs.flatMap fun q => match q.code with
    | some c => (B c).map (·.placed q.qubits)
    | none => []
  have mem : ∀ w, w ∈ all ↔ ∃ q ∈ p.inputs, ∃ c, q.code = some c ∧ ∃ v ∈ B c, w = v.placed q.qubits := fun w => by
    simp only [all, List.mem_flatMap]
    refine exists_congr fun q => and_congr_right fun _ => ?_
    split
    · rename_i c e; simp only [e, Option.some.injEq, exists_eq_left', List.mem_map, eq_comm]
    · rename_i e; simp [e]
  have two : ∀ q ∈ p.inputs, ∀ c, q.code = some c → ∀ q' ∈ p.inputs, ∀ c', q'.code = some c' → ∀ (v : Word c.k) (v' : Word c'.k),
      (q = q' → ∀ h : c = c', v.comm (h ▸ v') = true) → (v.placed q.qubits).comm (v'.placed q'.qubits) = true := by
    intro q i c e q' i' c' e' v v' h
    by_cases x : q = q'
    · subst x; obtain rfl : c = c' := by rw [e] at e'; exact Option.some.inj e'
      rw [placed_comm (size q i c e) (nodup q i)]; exact h rfl rfl
    · exact placed_apart (apart q i q' i' x) v v'
  have gA : ∀ w ∈ all, w.good = true := fun w m => by
    obtain ⟨q, i, c, e, v, j, rfl⟩ := (mem w).1 m
    exact placed_good (size q i c e) (nodup q i) (good c (codes q i c e) v j)
  have cA : ∀ w ∈ all, ∀ w' ∈ all, w.comm w' = true := fun w m w' m' => by
    obtain ⟨q, i, c, e, v, j, rfl⟩ := (mem w).1 m
    obtain ⟨q', i', c', e', v', j', rfl⟩ := (mem w').1 m'
    exact two q i c e q' i' c' e' v v' fun _ h => by subst h; exact comm c (codes q i c e) v j v' j'
  have eA : ∀ w ∈ all, ∃ e : Word n, w.comm e = false ∧ ∀ w' ∈ all, w' = w ∨ w'.comm e = true := fun w m => by
    obtain ⟨q, i, c, e, v, j, rfl⟩ := (mem w).1 m
    obtain ⟨x, a, b⟩ := errors c (codes q i c e) v j
    refine ⟨x.placed q.qubits, by rw [placed_comm (size q i c e) (nodup q i)]; exact a, fun w' m' => ?_⟩
    obtain ⟨q', i', c', e', v', j', rfl⟩ := (mem w').1 m'
    by_cases y : q' = q
    · subst y; obtain rfl : c' = c := by rw [e] at e'; exact (Option.some.inj e').symm
      rcases b v' j' with rfl | b
      exacts [.inl rfl, .inr (by rw [placed_comm (size q' i c' e) (nodup q' i)]; exact b)]
    · exact .inr (placed_apart (apart q' i' q i y) v' x)
  -- every check of a block is a product of these
  have product : ∀ q ∈ p.inputs, ∀ c, q.code = some c → ∀ v ∈ c.S, ∃ l : List (Word n), (∀ t ∈ l, t ∈ all) ∧ v.placed q.qubits = l.foldr Word.mul .one := by
    intro q i c e v j
    obtain ⟨l, h, rfl⟩ := products c (codes q i c e) v j
    refine ⟨l.map (·.placed q.qubits), fun t m => ?_, ?_⟩
    · obtain ⟨u, a, rfl⟩ := List.mem_map.1 m; exact (mem _).2 ⟨q, i, c, e, u, h u a, rfl⟩
    · clear h j
      induction l with
      | nil => exact placed_one
      | cons u l h => rw [List.foldr_cons, placed_mul (size q i c e) (nodup q i), h, List.map_cons, List.foldr_cons]
  have prod_comm : ∀ (l : List (Word n)) (w : Word n), (∀ t ∈ l, w.comm t = true) → w.comm (l.foldr Word.mul .one) = true := by
    intro l w h; induction l with
    | nil => exact comm_one w false
    | cons t l ih =>
      rw [← Word.pauli_comm, List.foldr_cons, Word.pauli_mul]
      exact comm_mul_right ((Word.pauli_comm _ _).trans (h t List.mem_cons_self)) ((Word.pauli_comm _ _).trans (ih fun u i => h u (List.mem_cons_of_mem _ i)))
  have swap : ∀ w w' : Word n, w.comm w' = true → w'.comm w = true := fun w w' h => by rw [← Word.pauli_comm] at h ⊢; exact comm_symm h
  have prod_good : ∀ l : List (Word n), (∀ t ∈ l, t ∈ all) → (l.foldr Word.mul .one).good = true := by
    intro l h; induction l with
    | nil => exact good_one false
    | cons t l ih =>
      have ih := ih fun u i => h u (List.mem_cons_of_mem _ i)
      have c := prod_comm l t fun u i => cA t (h t List.mem_cons_self) u (h u (List.mem_cons_of_mem _ i))
      have gt := gA t (h t List.mem_cons_self)
      rw [List.foldr_cons]
      generalize l.foldr Word.mul .one = r at ih c
      refine decide_eq_true (Word.inj ?_)
      have a := congrArg Word.pauli (of_decide_eq_true ih); have b := congrArg Word.pauli (of_decide_eq_true gt)
      simp only [Word.pauli_mul] at a b ⊢
      rw [Pauli.mul_assoc, ← Pauli.mul_assoc r.pauli, ← Pauli.mul_comm_of ((Word.pauli_comm _ _).trans c), Pauli.mul_assoc, a, Word.pauli_one, Pauli.mul_one, b, Word.pauli_one]
  -- the checks that go in are such products
  have held : ∀ w ∈ unsigned p.inputs ++ (signs p.inputs).map (·.1), ∃ l : List (Word n), (∀ t ∈ l, t ∈ all) ∧ w = l.foldr Word.mul .one := fun w m => by
    rcases List.mem_append.1 m with m | m
    · obtain ⟨q, i, m⟩ := List.mem_flatMap.1 m
      split at m
      · rename_i c e _; obtain ⟨v, j, rfl⟩ := List.mem_map.1 m; exact product q i c e v j
      · cases m
    · obtain ⟨s, a, rfl⟩ := List.mem_map.1 m
      obtain ⟨q, i, m⟩ := List.mem_flatMap.1 a
      split at m
      · rename_i c _ e _; obtain ⟨⟨v, j⟩, b, rfl⟩ := List.mem_map.1 m
        have b := List.mem_zipIdx_iff_getElem?.1 b
        exact product q i c e v (List.mem_of_getElem? b)
      · cases m
  refine ⟨fun w m => ?_, fun w m w' m' => ?_, ?_⟩
  · obtain ⟨l, h, rfl⟩ := held w m; exact prod_good l h
  · obtain ⟨l, h, rfl⟩ := held w m; obtain ⟨l', h', rfl⟩ := held w' m'
    exact prod_comm l' _ fun t i => swap _ _ (prod_comm l t fun u j => cA t (h' t i) u (h u j))
  · obtain ⟨φ, ne⟩ : ∃ φ, proj all φ ≠ 0 := by
      by_contra x; push Not at x; exact proj_ne gA cA eA (LinearMap.ext x)
    refine ⟨_, ne, fun w m => ?_⟩
    obtain ⟨l, h, rfl⟩ := held w (List.mem_append_left _ m)
    clear m
    induction l with
    | nil => rw [List.foldr_nil, Word.pauli_one, op_one]; rfl
    | cons t l ih =>
      rw [List.foldr_cons, Word.pauli_mul, op_mul, Module.End.mul_apply, ih fun u i => h u (List.mem_cons_of_mem _ i), ← Module.End.mul_apply,
        proj_fix gA cA t (h t List.mem_cons_self)]

/-- The sign of a line is made of the bits that the program returns, and of those that go in. -/
theorem Term.cond_of {ports : List (Port n)} {V : Set Cond} {N : ℕ} (h : ∀ q ∈ ports, ∀ e ∈ q.bits, Cond.Of V N e) (t : Term) : (t.cond ports).abs N ∧
    ∀ l, Knows l V → ∃ b, ∀ s, holds l s → (t.cond ports).at s = b := by
  have join : ∀ {e f : Cond} (o : Cond → Cond → Cond) (g : Bool → Bool → Bool), (∀ e f s, (o e f).at s = g (e.at s) (f.at s)) → (∀ e f, e.abs N → f.abs N → (o e f).abs N) →
      Cond.Of V N e → Cond.Of V N f → Cond.Of V N (o e f) := fun {e f} o g at_ abs a b =>
    ⟨abs e f a.abs b.abs, fun l k => let ⟨x, hx⟩ := a.known l k; let ⟨y, hy⟩ := b.known l k; ⟨g x y, fun s m => by rw [at_, hx s m, hy s m]⟩⟩
  have not_ : ∀ {e : Cond}, Cond.Of V N e → Cond.Of V N (.not e) := fun a =>
    ⟨a.abs, fun l k => let ⟨x, hx⟩ := a.known l k; ⟨!x, fun s m => by rw [Cond.at, hx s m]⟩⟩
  have and_ := fun {e f : Cond} => join (e := e) (f := f) .and and (fun _ _ _ => rfl) (fun _ _ a b => ⟨a, b⟩)
  have or_ := fun {e f : Cond} => join (e := e) (f := f) .or or (fun _ _ _ => rfl) (fun _ _ a b => ⟨a, b⟩)
  have xor_ := fun {e f : Cond} => join (e := e) (f := f) .xor xor (fun _ _ _ => rfl) (fun _ _ a b => ⟨a, b⟩)
  have zero : Cond.Of V N (.sum 0) := Cond.Of.const false
  have part : ∀ i, ∀ e ∈ (port ports i).bits, Cond.Of V N e := fun i e m => by
    rw [port, List.getD_eq_getElem?_getD] at m
    cases k : ports[i]? with
    | none => rw [k] at m; simp at m
    | some q => rw [k] at m; exact h q (List.mem_of_getElem? k) e m
  have fold : ∀ l : List Cond, (∀ e ∈ l, Cond.Of V N e) → Cond.Of V N (l.foldr Cond.or (.sum 0)) := by
    intro l h; induction l with
    | nil => exact zero
    | cons e l ih => exact or_ (h e List.mem_cons_self) (ih fun f i => h f (List.mem_cons_of_mem _ i))
  have bit : ∀ e : Bit, Cond.Of V N (e.cond ports) := by
    intro e; induction e with
    | const b => cases b; exacts [zero, not_ zero]
    | is p =>
      refine fold _ fun e m => ?_
      cases p with
      | all i => exact part i e m
      | part i j => exact part i e (List.mem_of_getElem? (Option.mem_toList.1 m))
    | not e a => exact not_ a
    | and e f a b => exact and_ a b
    | or e f a b => exact or_ a b
    | xor e f a b | ne e f a b => exact xor_ a b
    | eq e f a b => exact not_ (xor_ a b)
  have : Cond.Of V N (t.cond ports) := by
    induction t with
    | neg t a => exact a
    | mul s t a b => exact xor_ a b
    | sign e => exact bit e
    | _ => exact zero
  exact ⟨this.abs, this.known⟩

/-- **Every true specification has a proof**, for every program of the language without recursion.  `reads`: the text of the program is allowed.
`allowed`: its specification is allowed.  `codes`: the codes of the blocks that go in are proved.  If the program meets its specification, then
everything that `Program.meets_whole` asks for has a proof that the checker accepts (`Derived`). -/
theorem Source.complete {t : Source n} {p : Program n} {spec : List (Term × Term)} (reads : t.program = some p) (allowed : p.allowed spec = true)
    (codes : ∀ q ∈ p.inputs, ∀ c, q.code = some c → c.Proved) (true_ : p.Meets spec) :
    (∀ s ∈ unsigned p.outputs, Derived (unsigned p.inputs) p.whole p.free [] .one (.is s 0)) ∧
    (∀ s ∈ signed p.outputs, Derived (unsigned p.inputs) p.whole p.free [] .one (p.after (.one, s))) ∧
    ∀ f ∈ spec, Derived (unsigned p.inputs) p.whole p.free [] (p.before f) (p.after f) := by
  have begins := Program.begins allowed codes
  simp only [Program.allowed, Bool.and_eq_true, decide_eq_true_eq] at allowed
  obtain ⟨⟨-, fits⟩, left⟩ := allowed
  unfold program at reads; split at reads
  · rename_i low
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.exists] at reads
    obtain ⟨c, names, r, out, o, rfl⟩ := reads
    have start : ∀ x e, (x, e) ∈ (t.bits.map fun (x, i) => (x, Cond.sum (2 ^ i))) → ∃ i < t.known, e = .sum (2 ^ i) := fun x e m => by
      obtain ⟨⟨y, i⟩, a, k⟩ := List.mem_map.1 m
      cases k; exact ⟨i, by simpa using List.all_eq_true.1 low _ a, rfl⟩
    obtain ⟨plain, high⟩ := t.steps.plain r fun x e m => by
      obtain ⟨i, h, rfl⟩ := start x e m; exact Nat.pow_lt_pow_right one_lt_two h
    have ins : ∀ q ∈ t.inputs, ∀ e ∈ q.bits, Cond.Of (names.conds ∪ first t.known) (t.known + c.size) e := fun q i e j => by
      have f := fits; simp only [Program.fits, Bool.and_eq_true] at f
      obtain ⟨m, a, b⟩ := (Option.any_eq_true ..).1 (List.all_eq_true.1 (List.all_eq_true.1 f.1.2 q i) e j)
      rw [Cond.mask_right a]
      have b := of_decide_eq_true b
      refine ⟨b.trans_le (Nat.pow_le_pow_right two_pos (Nat.le_add_right _ _)), fun l k => ?_⟩
      have each : ∀ L : List ℕ, (∀ i ∈ L, i < t.known) → ∃ v, ∀ s, holds l s → L.foldr (fun i b => value (2 ^ i) s ^^ b) false = v := by
        intro L h; induction L with
        | nil => exact ⟨false, fun _ _ => rfl⟩
        | cons i L ih =>
          obtain ⟨v, x⟩ := ih fun j m => h j (List.mem_cons_of_mem _ m)
          obtain ⟨w, y⟩ := k (.sum (2 ^ i)) (.inr ⟨i, h i List.mem_cons_self, rfl⟩)
          exact ⟨w ^^ v, fun s m => by rw [List.foldr_cons, x s m]; exact congrArg (· ^^ v) (y s m)⟩
      obtain ⟨v, x⟩ := each ((List.range t.known).filter fun i => m.testBit i) fun i h => List.mem_range.1 (List.mem_filter.1 h).1
      exact ⟨v, fun s h => (Cond.value_sum s _ m b).trans (x s h)⟩
    have outs : ∀ q ∈ out, ∀ e ∈ q.bits, Cond.Of (names.conds ∪ first t.known) (t.known + c.size) e := fun q i e j => by
      obtain ⟨⟨q', xs⟩, -, a⟩ := mapM_mem o q i
      obtain ⟨bits, b, rfl⟩ := Option.map_eq_some_iff.1 a
      obtain ⟨x, -, d⟩ := mapM_mem b e j
      have := Names.of_lookup high d
      exact ⟨this.abs, fun l k => this.known l fun f m => k f (.inl m)⟩
    refine Program.complete (V := names.conds) (.bits (fun l k e m => ?_) plain) begins fits (fun f i => ?_) (fun f => ?_) true_
    · obtain ⟨x, m⟩ := m; obtain ⟨i, h, rfl⟩ := start x e m; exact k _ ⟨i, h, rfl⟩
    · have := List.all_eq_true.1 left f i
      simp only [Bool.and_eq_true, List.all_eq_true] at this; exact this
    · have a := Term.cond_of ins f.1; have b := Term.cond_of outs f.2
      change ((_ : Cond).abs _) ∧ _
      unfold Program.sign; split
      · exact b
      · split
        · exact ⟨⟨b.1, a.1⟩, fun l k => let ⟨x, hx⟩ := b.2 l k; let ⟨y, hy⟩ := a.2 l k; ⟨x ^^ !y, fun s m => by rw [Cond.at, Cond.at, hx s m, hy s m]⟩⟩
        · exact ⟨⟨b.1, a.1⟩, fun l k => let ⟨x, hx⟩ := b.2 l k; let ⟨y, hy⟩ := a.2 l k; ⟨x ^^ y, fun s m => by rw [Cond.at, hx s m, hy s m]⟩⟩
  · cases reads
end LogicalQ
