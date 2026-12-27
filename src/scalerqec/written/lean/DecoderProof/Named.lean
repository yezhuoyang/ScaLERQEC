import DecoderProof.Partial
import DecoderProof.Graph
/-!
# Programs with names

The text of a decoder speaks of variables, arrays, and the graph.  DecoderIR has registers and one memory.  This file has the programs
in between: every name of the text is still there, and every place in an array is checked by a statement of its own.  `Placed.lean` puts
such a program into registers and memory, and proves that nothing changes.  So what is proved here holds for DecoderIR.

`wlp B sure p Q σ` says that `Q` holds whenever `p`, started in the state `σ` for the graph `B`, ends with an answer.  With `sure` it also
says that `p` does this: no check fails, and its loops take at most the turns that the state has left.

A ghost is a value for the proof.  Only ghosts and invariants can read it, and nothing of it is in DecoderIR.
-/
namespace DecoderProof.IR.Named

/-! ## Graphs and numbers that depend on them -/

/-- A graph with its number of detectors and observables. -/
structure Board where
  graph : Graph
  detectors : Nat
  observables : Nat

namespace Board
variable (B : Board)

/-- `g.ends[e]` -/
def ends (e : Nat) : List Nat := (B.graph[e]?.map Edge.D).getD []
/-- `g.near[d]` -/
def near (d : Nat) : List Nat := (List.range B.graph.length).filter fun e => (B.ends e).contains d
/-- `g.weight[e]` -/
def weight (e : Nat) : Nat := (B.graph[e]?.map Edge.w).getD 0
/-- `g.flips[e]` -/
def flips (e : Nat) : Nat := (B.graph[e]?.map Edge.obs).getD 0
/-- `g.near[i]` or `g.ends[i]` -/
def list (near : Bool) (i : Nat) : List Nat := if near then B.near i else B.ends i
/-- How many of these lists there are. -/
def rows (near : Bool) : Nat := if near then B.detectors else B.graph.length

end Board

/-- A number that depends only on the graph. -/
inductive Size where
  | num (n : Nat)
  | edges | detectors | observables
  /-- The length of the longest list. -/
  | longest (near : Bool)
  | add (a b : Size)
  | sub (a b : Size)
  /-- The difference, or 0: how many turns a loop from `b` to `a` takes. -/
  | over (a b : Size)
  | mul (a b : Size)
  | pow (a b : Size)
deriving DecidableEq, Repr

def Size.val (B : Board) : Size → Nat
  | .num n => n
  | .edges => B.graph.length
  | .detectors => B.detectors
  | .observables => B.observables
  | .longest near => ((List.range (B.rows near)).map fun i => (B.list near i).length).foldl max 0
  | .add a b => a.val B + b.val B
  | .sub a b | .over a b => a.val B - b.val B
  | .mul a b => a.val B * b.val B
  | .pow a b => a.val B ^ b.val B

/-- How many lists there are, as a number of the text. -/
def Size.rows (near : Bool) : Size := if near then .detectors else .edges
/-- What the numbers in these lists are below. -/
def Size.bound (near : Bool) : Size := if near then .edges else .detectors

/-! ## States and values -/

/-- The variables, the arrays of words, and the arrays of bits. -/
structure State where
  var : Nat → Nat
  word : Nat → Nat → Nat
  bit : Nat → Nat → Bool
  /-- For the invariant of a loop over a list: the numbers that are still to come.  No program reads or writes this. -/
  rest : List Nat := []
  /-- How many turns the loops may still take, all together.  No program reads this. -/
  turns : Nat := 0

inductive Val where
  | num (n : Nat)
  | var (x : Nat)
  | size (e : Size)
  /-- `g.weight[i]` -/
  | weight (i : Val)
  /-- `g.flips[i]` -/
  | flips (i : Val)
  /-- An entry of an array of words. -/
  | word (a : Nat) (i : Val)
  /-- An entry of an array of bits. -/
  | bit (a : Nat) (i : Val)
  | op (o : Op) (a b : Val)
deriving DecidableEq, Repr

def Val.val (B : Board) (σ : State) : Val → Nat
  | .num n => n
  | .var x => σ.var x
  | .size e => e.val B
  | .weight i => B.weight (i.val B σ)
  | .flips i => B.flips (i.val B σ)
  | .word a i => σ.word a (i.val B σ)
  | .bit a i => (σ.bit a (i.val B σ)).toNat
  | .op o a b => o.eval (a.val B σ) (b.val B σ)

/-- An array with another entry. -/
def put {α : Type} (f : Nat → Nat → α) (a i : Nat) (v : α) : Nat → Nat → α := fun b j => if b = a ∧ j = i then v else f b j

namespace State
variable (σ : State)
def set (x v : Nat) : State := { σ with var := write σ.var x v }
def setWord (a i v : Nat) : State := { σ with word := put σ.word a i v }
def setBit (a i : Nat) (v : Bool) : State := { σ with bit := put σ.bit a i v }
/-- A turn less is left. -/
def tick : State := { σ with turns := σ.turns - 1 }
end State

/-! ## Programs -/

inductive Cmd where
  | skip
  | set (x : Nat) (v : Val)
  /-- Write into an array of words. -/
  | word (a : Nat) (i v : Val)
  /-- Write into an array of bits.  DecoderIR needs the two variables for the address and the word. -/
  | bit (address old a : Nat) (i v : Val)
  | seq (p q : Cmd)
  | ite (c : Val) (p q : Cmd)
  | loop (c : Val) (p : Cmd)
  /-- `for x` in the list number `i` of the graph.  DecoderIR needs the two variables for the place in the list and its end. -/
  | each (place last x : Nat) (near : Bool) (i : Val) (p : Cmd)
  /-- Refuse if the value is 0. -/
  | check (c : Val)
  /-- The same, but it is known already that the value is not 0. -/
  | known (c : Val)
  /-- Give a ghost a value. -/
  | ghost (p : Cmd)
deriving DecidableEq, Repr

/-- If the program ends, then with `Q`, and with `sure` it does.  A loop needs an invariant.  That of `each` also speaks of the part of the
list that is left. -/
def wlp (B : Board) (sure : Bool) : Cmd → (State → Prop) → State → Prop
  | .skip, Q, σ => Q σ
  | .set x v, Q, σ => Q (σ.set x (v.val B σ))
  | .word a i v, Q, σ => Q (σ.setWord a (i.val B σ) (v.val B σ))
  | .bit _ _ a i v, Q, σ => Q (σ.setBit a (i.val B σ) (v.val B σ % 2 == 1))
  | .seq p q, Q, σ => wlp B sure p (wlp B sure q Q) σ
  | .ite c p q, Q, σ => (c.val B σ ≠ 0 → wlp B sure p Q σ) ∧ (c.val B σ = 0 → wlp B sure q Q σ)
  | .loop c p, Q, σ => ∃ I : State → Prop, I σ ∧ ∀ τ, I τ →
      (c.val B τ ≠ 0 → (sure = true → 0 < τ.turns) ∧ wlp B sure p I τ.tick) ∧ (c.val B τ = 0 → Q τ)
  | .each _ _ x near i p, Q, σ => ∃ I : List Nat → State → Prop, I (B.list near (i.val B σ)) σ ∧
      (∀ d l τ, I (d :: l) τ → (sure = true → 0 < τ.turns) ∧ wlp B sure p (I l) (τ.tick.set x d)) ∧ ∀ τ, I [] τ → Q τ
  | .check c, Q, σ => (sure = true → c.val B σ ≠ 0) ∧ (c.val B σ ≠ 0 → Q σ)
  | .known c, Q, σ => c.val B σ ≠ 0 → Q σ
  | .ghost p, Q, σ => wlp B sure p Q σ

theorem wlp_mono {B : Board} {sure : Bool} {p : Cmd} : ∀ {Q R : State → Prop} {σ : State}, (∀ τ, Q τ → R τ) → wlp B sure p Q σ →
    wlp B sure p R σ := by
  induction p with
  | skip | set | word | bit => exact fun h w => h _ w
  | seq p q hp hq => exact fun h w => hp (fun _ => hq h) w
  | ite c p q hp hq => exact fun h w => ⟨fun n => hp h (w.1 n), fun z => hq h (w.2 z)⟩
  | loop c p => exact fun h ⟨I, first, turn⟩ => ⟨I, first, fun τ i => ⟨(turn τ i).1, fun z => h τ ((turn τ i).2 z)⟩⟩
  | each y z x near i p => exact fun h ⟨I, first, turn, last⟩ => ⟨I, first, turn, fun τ i => h τ (last τ i)⟩
  | check c => exact fun h w => ⟨w.1, fun n => h _ (w.2 n)⟩
  | known c => exact fun h w n => h _ (w n)
  | ghost p hp => exact fun h w => hp h w

/-- Two things that hold after a program hold together. -/
theorem wlp_and {B : Board} {sure : Bool} {p : Cmd} : ∀ {Q R : State → Prop} {σ : State}, wlp B sure p Q σ → wlp B false p R σ →
    wlp B sure p (fun τ => Q τ ∧ R τ) σ := by
  induction p with
  | skip | set | word | bit => exact fun h h' => ⟨h, h'⟩
  | seq p q hp hq => exact fun h h' => wlp_mono (p := p) (fun τ t => hq t.1 t.2) (hp h h')
  | ite c p q hp hq => exact fun h h' => ⟨fun n => hp (h.1 n) (h'.1 n), fun z => hq (h.2 z) (h'.2 z)⟩
  | loop c p hp =>
    exact fun ⟨I, first, turn⟩ ⟨J, first', turn'⟩ => ⟨fun τ => I τ ∧ J τ, ⟨first, first'⟩, fun τ t =>
      ⟨fun n => ⟨((turn τ t.1).1 n).1, hp ((turn τ t.1).1 n).2 ((turn' τ t.2).1 n).2⟩, fun z => ⟨(turn τ t.1).2 z, (turn' τ t.2).2 z⟩⟩⟩
  | each y z x near i p hp =>
    exact fun ⟨I, first, turn, last⟩ ⟨J, first', turn', last'⟩ => ⟨fun l τ => I l τ ∧ J l τ, ⟨first, first'⟩, fun d l τ t =>
      ⟨(turn d l τ t.1).1, hp (turn d l τ t.1).2 (turn' d l τ t.2).2⟩, fun τ t => ⟨last τ t.1, last' τ t.2⟩⟩
  | check c => exact fun h h' => ⟨h.1, fun n => ⟨h.2 n, h'.2 n⟩⟩
  | known c => exact fun h h' n => ⟨h n, h' n⟩
  | ghost p hp => exact fun h h' => hp h h'

/-! ## What a program does not write stays -/

inductive Name where
  | var (x : Nat)
  | word (a : Nat)
  | bit (a : Nat)
  /-- The number of turns that are left. -/
  | turns
deriving DecidableEq, Repr

/-- The names that a program writes. -/
def Cmd.writes : Cmd → List Name
  | .skip | .check _ | .known _ => []
  | .set x _ => [.var x]
  | .word a _ _ => [.word a]
  | .bit _ _ a _ _ => [.bit a]
  | .seq p q | .ite _ p q => p.writes ++ q.writes
  | .loop _ p => .turns :: p.writes
  | .ghost p => p.writes
  | .each _ _ x _ _ p => .var x :: .turns :: p.writes

/-- The states are the same but for these names. -/
structure But (l : List Name) (σ τ : State) : Prop where
  var : ∀ x, .var x ∉ l → τ.var x = σ.var x
  word : ∀ a, .word a ∉ l → τ.word a = σ.word a
  bit : ∀ a, .bit a ∉ l → τ.bit a = σ.bit a
  rest : τ.rest = σ.rest
  turns : .turns ∉ l → τ.turns = σ.turns

theorem But.rfl {l : List Name} {σ : State} : But l σ σ :=
  ⟨fun _ _ => .refl _, fun _ _ => .refl _, fun _ _ => .refl _, .refl _, fun _ => .refl _⟩

theorem But.trans {l l' m : List Name} {σ τ υ : State} (h : But l σ τ) (h' : But l' τ υ) (s : ∀ n ∈ l, n ∈ m) (s' : ∀ n ∈ l', n ∈ m) :
    But m σ υ :=
  ⟨fun x o => (h'.var x fun i => o (s' _ i)).trans (h.var x fun i => o (s _ i)),
    fun x o => (h'.word x fun i => o (s' _ i)).trans (h.word x fun i => o (s _ i)),
    fun x o => (h'.bit x fun i => o (s' _ i)).trans (h.bit x fun i => o (s _ i)), h'.rest.trans h.rest,
    fun o => (h'.turns fun i => o (s' _ i)).trans (h.turns fun i => o (s _ i))⟩

private theorem But.set {σ : State} {x v : Nat} : But [.var x] σ (σ.set x v) :=
  ⟨fun y o => if_neg fun e => o (by simp [e]), fun _ _ => .refl _, fun _ _ => .refl _, .refl _, fun _ => .refl _⟩

private theorem But.tick {σ : State} : But [.turns] σ σ.tick :=
  ⟨fun _ _ => .refl _, fun _ _ => .refl _, fun _ _ => .refl _, .refl _, fun o => absurd (.head _) o⟩

/-- **A program changes only the names that it writes.** -/
theorem wlp_but (B : Board) (p : Cmd) : ∀ σ, wlp B false p (But p.writes σ) σ := by
  induction p with
  | skip => exact fun σ => .rfl
  | check => exact fun σ => ⟨fun h => (nomatch h), fun _ => .rfl⟩
  | known => exact fun σ _ => .rfl
  | set x v => exact fun σ => .set
  | word a i v =>
    refine fun σ => ⟨fun _ _ => rfl, fun b o => ?_, fun _ _ => rfl, rfl, fun _ => rfl⟩
    funext j; exact if_neg fun e => o (by simp [Cmd.writes, e.1])
  | bit y z a i v =>
    refine fun σ => ⟨fun _ _ => rfl, fun _ _ => rfl, fun b o => ?_, rfl, fun _ => rfl⟩
    funext j; exact if_neg fun e => o (by simp [Cmd.writes, e.1])
  | seq p q hp hq =>
    exact fun σ => wlp_mono (p := p) (fun τ h => wlp_mono (p := q) (fun υ h' =>
      h.trans h' (fun _ => List.mem_append_left _) fun _ => List.mem_append_right _) (hq τ)) (hp σ)
  | ite c p q hp hq =>
    exact fun σ => ⟨fun _ => wlp_mono (p := p) (fun τ h => h.trans .rfl (fun _ => List.mem_append_left _) fun _ i => i) (hp σ),
      fun _ => wlp_mono (p := q) (fun τ h => h.trans .rfl (fun _ => List.mem_append_right _) fun _ i => i) (hq σ)⟩
  | loop c p hp =>
    exact fun σ => ⟨But (.turns :: p.writes) σ, .rfl, fun τ h => ⟨fun _ => ⟨fun h => (nomatch h), wlp_mono (p := p) (fun υ h' =>
      h.trans (But.tick.trans h' (m := .turns :: p.writes) (fun _ i => List.mem_singleton.1 i ▸ .head _) fun _ i => .tail _ i)
        (fun _ i => i) fun _ i => i) (hp _)⟩, fun _ => h⟩⟩
  | each y z x near i p hp =>
    exact fun σ => ⟨fun _ => But (.var x :: .turns :: p.writes) σ, .rfl, fun d l τ h => ⟨fun h => (nomatch h), wlp_mono (p := p) (fun υ h' =>
      h.trans (But.tick.trans (But.set.trans h' (m := .var x :: .turns :: p.writes) (fun _ i => List.mem_singleton.1 i ▸ .head _)
          fun _ i => .tail _ (.tail _ i)) (m := .var x :: .turns :: p.writes) (fun _ i => List.mem_singleton.1 i ▸ .tail _ (.head _)) fun _ i => i)
        (fun _ i => i) fun _ i => i) (hp _)⟩, fun τ h => h⟩
  | ghost p hp => exact hp

end DecoderProof.IR.Named
