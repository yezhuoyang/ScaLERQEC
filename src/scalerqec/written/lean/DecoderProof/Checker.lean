import DecoderProof.IR
import DecoderProof.Hills
/-!
# A program that checks a minimum-weight correction

The input is a syndrome, as the list of the detectors that fired, and any words at all as a proposal: hills, then the edges of
a correction.  The program refuses, or the edges are a correction of minimum weight, and it returns their observables.  It is
one program for all matching graphs, because the graph and its weights are tables in the memory.  It looks only at the edges
near the hills, so its time depends on the number of detectors that fired, and not on the size of the graph.

* `mark` writes the syndrome into a table, and `count` says how many entries of this table are not zero;
* `raise` writes the heights of one hill into a table and checks that the hill fits the syndrome;
* `slopes` takes the rise along each edge from what is left of the weight of this edge;
* `lower` clears the table;
* `answer` takes the weights of the correction from the sum of the tops, and flips the detectors at its edges.  In the end the
  table has to be zero again.
-/
namespace DecoderProof.Checker
open IR

/-! ## The program -/

instance (n : Nat) : OfNat Exp n := ⟨.num n⟩
instance : Add Exp := ⟨.op .add⟩
instance : Sub Exp := ⟨.op .sub⟩
instance : XorOp Exp := ⟨.op .xor⟩
instance : OrOp Exp := ⟨.op .or⟩
local infixr:35 " ;; " => Stmt.seq
/-- The number of a variable. -/
abbrev name : Exp → Nat
  | .var x => x
  | _ => 0
local notation:40 x:41 " ::= " e:41 => Stmt.set (name x) e
/-- `a < b`, as a word. -/
local infix:50 " <' " => Exp.op Op.ltu

namespace Var
/-! The variables. -/
abbrev p : Exp := .var 0
abbrev left : Exp := .var 1
abbrev h : Exp := .var 2
abbrev c : Exp := .var 3
abbrev top : Exp := .var 4
abbrev odd : Exp := .var 5
abbrev i : Exp := .var 6
abbrev v : Exp := .var 7
abbrev z : Exp := .var 8
abbrev e : Exp := .var 9
abbrev j : Exp := .var 10
abbrev r : Exp := .var 11
abbrev y : Exp := .var 12
abbrev lo : Exp := .var 13
abbrev hi : Exp := .var 14
abbrev obs : Exp := .var 15
abbrev n : Exp := .var 16
abbrev fired : Exp := .var 17
abbrev height : Exp := .var 18
abbrev table : Exp := .var 19
abbrev lists : Exp := .var 20
abbrev x : Exp := .var 21
abbrev count : Exp := .var 22
end Var
open Var

/-- Write the syndrome into the table. -/
def mark : Stmt :=
  .loop i (.store (fired + .at p) 1 ;; p ::= p + 1 ;; i ::= i - 1)

/-- The heights of one hill: each detector once, at most as high as the top, and exactly so if it fired. -/
def raise : Stmt :=
  i ::= c ;; .loop i (
    v ::= .at p ;; z ::= .at (p + 1) ;;
    .check (v <' n) ;; .check z ;; .check ((top <' z) ^^^ 1) ;; .check (.at (height + v) <' 1) ;;
    y ::= .at (fired + v) ;; .check ((y <' 1) ||| ((z ^^^ top) <' 1)) ;; odd ::= odd ^^^ y ;;
    .store (height + v) z ;; p ::= p + 2 ;; i ::= i - 1)

/-- Along each edge from a detector with the height `z` to a lower one, take the difference from what is left of the weight. -/
def around : Stmt :=
  .loop j (
    y ::= .at (height + .at e) ;;
    .ite (y <' z) (
      y ::= z - y ;; r ::= .at (e + 1) ;; x ::= .at r ;;
      .check ((x <' y) ^^^ 1) ;; .store r (x - y)) .skip ;;
    e ::= e + 2 ;; j ::= j - 1)

/-- Do this for all detectors of the hill. -/
def slopes : Stmt :=
  p ::= p - (c + c) ;; i ::= c ;; .loop i (
    v ::= .at p ;; z ::= .at (height + v) ;;
    e ::= .at (lists + (v + v)) ;; j ::= .at (lists + (v + v) + 1) ;; around ;;
    p ::= p + 2 ;; i ::= i - 1)

/-- Clear the heights. -/
def lower : Stmt :=
  p ::= p - (c + c) ;; i ::= c ;; .loop i (
    .store (height + .at p) 0 ;; p ::= p + 2 ;; i ::= i - 1)

/-- All hills.  The sum of their tops is `hi * 2^32 + lo`. -/
def hills : Stmt :=
  .loop h (
    .check (1 <' left) ;; c ::= .at p ;; top ::= .at (p + 1) ;; p ::= p + 2 ;; left ::= left - 2 ;;
    .check ((.op .srl left 1 <' c) ^^^ 1) ;; left ::= left - (c + c) ;;
    odd ::= 0 ;; raise ;; .check odd ;; slopes ;; lower ;;
    lo ::= lo + top ;; hi ::= hi + (lo <' top) ;; h ::= h - 1)

/-- Turn the detector `v`. -/
def flip : Stmt :=
  y ::= .at (fired + v) ;; z ::= y ^^^ 1 ;; .store (fired + v) z ;; count ::= count + z - y

/-- Take twice the weight of the edge at `e` from the sum of the tops. -/
def pay : Stmt :=
  y ::= .at (e + 2) ;; z ::= lo <' y ;; .check ((hi <' z) ^^^ 1) ;; lo ::= lo - y ;; hi ::= hi - z

/-- The edges of the correction. -/
def answer : Stmt :=
  .loop i (
    v ::= .at p ;; .check (v <' .at 7) ;; e ::= table + .op .sll v 2 ;;
    v ::= .at e ;; flip ;; v ::= .at (e + 1) ;; flip ;; pay ;;
    obs ::= obs ^^^ .at (e + 3) ;; p ::= p + 1 ;; i ::= i - 1)


/-- The syndrome, the hills, and the correction, which `last` reads. -/
def judge (last : Stmt) : Stmt :=
  lo ::= 0 ;; hi ::= 0 ;; obs ::= 0 ;; count ::= .at p ;; i ::= count ;; p ::= p + 1 ;; mark ;;
  .check left ;; h ::= .at p ;; p ::= p + 1 ;; left ::= left - 1 ;; hills ;;
  .check left ;; i ::= .at p ;; p ::= p + 1 ;; left ::= left - 1 ;; .check ((left <' i) ^^^ 1) ;; last ;;
  .check ((count ^^^ .at (fired + n)) <' 1)

/-- The first words of the memory say where the tables are. -/
def load (rest : Stmt) : Stmt :=
  n ::= .at 0 ;; fired ::= .at 1 ;; height ::= .at 2 ;; p ::= .at 3 ;; left ::= .at 4 ;; table ::= .at 5 ;; lists ::= .at 6 ;; rest

def program : Stmt := load (judge answer)

/-! ## Going through a program -/

/-- The difference of two words, where it is one. -/
def minus (a b : Nat) : Nat := (a + (4294967296 - b)) % 4294967296

theorem minus_eq {a b : Nat} (h : b ≤ a) (ha : a < 4294967296) : minus a b = a - b := by unfold minus; omega

theorem skip_wp (Q : State → Prop) (s : State) : wp .skip Q s = Q s := rfl
theorem set_wp (x : Nat) (e : Exp) (Q : State → Prop) (s : State) :
    wp (.set x e) Q s = (e.ok s ∧ Q ⟨write s.var x (e.val s), s.mem, s.room⟩) := rfl
theorem store_wp (a e : Exp) (Q : State → Prop) (s : State) : wp (.store a e) Q s =
    (a.ok s ∧ e.ok s ∧ a.val s < s.room ∧ Q ⟨s.var, write s.mem (a.val s) (e.val s), s.room⟩) := rfl
theorem seq_wp (p q : Stmt) (Q : State → Prop) (s : State) : wp (.seq p q) Q s = wp p (wp q Q) s := rfl
theorem ite_wp (c : Exp) (p q : Stmt) (Q : State → Prop) (s : State) :
    wp (.ite c p q) Q s = (c.ok s ∧ (c.val s ≠ 0 → wp p Q s) ∧ (c.val s = 0 → wp q Q s)) := rfl
theorem check_wp (c : Exp) (Q : State → Prop) (s : State) : wp (.check c) Q s = (c.ok s ∧ (c.val s ≠ 0 → Q s)) := rfl
theorem add_ok (s : State) (a b : Exp) : (a + b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem sub_ok (s : State) (a b : Exp) : (a - b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem xor_ok (s : State) (a b : Exp) : (a ^^^ b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem or_ok (s : State) (a b : Exp) : (a ||| b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem ltu_ok (s : State) (a b : Exp) : (Exp.op .ltu a b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem shift_ok (s : State) (a b : Exp) : (Exp.op .srl a b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem shiftl_ok (s : State) (a b : Exp) : (Exp.op .sll a b).ok s = (a.ok s ∧ b.ok s) := rfl
theorem var_ok (s : State) (x : Nat) : (Exp.var x).ok s = True := rfl
theorem at_ok (s : State) (a : Exp) : (Exp.at a).ok s = (a.ok s ∧ a.val s < s.room) := rfl
theorem num_ok (s : State) (n : Nat) : (no_index (OfNat.ofNat n) : Exp).ok s = True := rfl
theorem const_ok (s : State) (n : Nat) : (Exp.num n).ok s = True := rfl
theorem add_val (s : State) (a b : Exp) : (a + b).val s = (a.val s + b.val s) % 4294967296 := rfl
theorem sub_val (s : State) (a b : Exp) : (a - b).val s = minus (a.val s) (b.val s) := rfl
theorem xor_val (s : State) (a b : Exp) : (a ^^^ b).val s = a.val s ^^^ b.val s := rfl
theorem or_val (s : State) (a b : Exp) : (a ||| b).val s = a.val s ||| b.val s := rfl
theorem ltu_val (s : State) (a b : Exp) : (Exp.op .ltu a b).val s = if a.val s < b.val s then 1 else 0 := rfl
theorem shift_val (s : State) (a b : Exp) : (Exp.op .srl a b).val s = a.val s >>> (b.val s % 32) := rfl
theorem shiftl_val (s : State) (a b : Exp) : (Exp.op .sll a b).val s = a.val s <<< (b.val s % 32) % 4294967296 := rfl
theorem var_val (s : State) (x : Nat) : (Exp.var x).val s = s.var x := rfl
theorem at_val (s : State) (a : Exp) : (Exp.at a).val s = s.mem (a.val s) := rfl
theorem num_val (s : State) (n : Nat) : (no_index (OfNat.ofNat n) : Exp).val s = n := rfl
theorem const_val (s : State) (n : Nat) : (Exp.num n).val s = n := rfl
theorem holds (p : Prop) [Decidable p] : ((if p then 1 else 0) ≠ 0) = p := by by_cases h : p <;> simp [h]
theorem holds_not (p : Prop) [Decidable p] : ((if p then 1 else 0) ^^^ 1 ≠ 0) = ¬ p := by by_cases h : p <;> simp [h]
theorem holds_or (p q : Prop) [Decidable p] [Decidable q] :
    ((if p then 1 else 0) ||| (if q then 1 else 0) ≠ 0) = (p ∨ q) := by by_cases h : p <;> by_cases h' : q <;> simp [h, h']
theorem fails (p : Prop) [Decidable p] : ((if p then 1 else 0) = 0) = ¬ p := by by_cases h : p <;> simp [h]

/-- Replace `wp` of a program by what it means, up to the first loop, with the given facts about the variables.  Conditions that
the program has checked have to be introduced before the next part can be simplified. -/
macro "walk" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  simp -implicitDefEqProofs (disch := omega) only [skip_wp, set_wp, store_wp, seq_wp, ite_wp, check_wp, name, write, add_ok, sub_ok, xor_ok, or_ok, ltu_ok, shift_ok, shiftl_ok, var_ok, at_ok, num_ok, add_val,
    sub_val, xor_val, or_val, ltu_val, shift_val, shiftl_val, var_val, at_val, num_val, minus_eq, Nat.mod_eq_of_lt, holds, holds_not, holds_or, fails, true_and, and_true, ite_true, ite_false, reduceIte,
    Nat.reduceEqDiff, reduceCtorEq, $hs,*])

end DecoderProof.Checker
