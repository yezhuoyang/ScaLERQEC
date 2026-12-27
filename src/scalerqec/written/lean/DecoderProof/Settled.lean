import Lean
import DecoderProof.GraphSums
import DecoderProof.Promised
/-!
# A tactic for what is left of a derivation

`Proof.needs` leaves statements about single turns of the loops: if the invariant is true before a turn, then after it.  A turn changes
a few entries, so a sum over the graph changes in a few terms.  `settle` writes every statement in terms of the entries before the turn,
takes the terms that change out of the sums, and leaves the rest to `grind`.
-/
namespace DecoderProof.IR.Named
open Lean Meta Simp

/-- No number is twice in the list. -/
class Once (l : List Nat) : Prop where
  nodup : l.Nodup

instance (a b : Nat) : Once (between a b) := ⟨nodup_between a b⟩
instance (B : Board) (v : Nat) : Once (B.near v) := ⟨Board.nodup_near v⟩
instance (B : Board) [good : B.Good] (e : Nat) : Once (B.ends e) := ⟨good.nodup_ends e⟩

theorem xorAll_once {l : List Nat} [once : Once l] (f g : Nat → Nat) (e : Nat) (h : ∀ d, ¬ d = e → g d = f d) :
    xorAll l g = xorAll l f ^^^ if e ∈ l then f e ^^^ g e else 0 := xorAll_change once.nodup fun d _ => h d

/-- If the terms of a sum have a case for one number `e`, this is an extra term. -/
simproc_decl takeOut (xorAll _ _) := fun s => do
  let_expr xorAll l g := s | return .continue
  let .lam x type body _ := g | return .continue
  withLocalDeclD x type fun d => do
    let body := body.instantiate1 d
    let some found := body.find? fun t => t.isAppOfArity ``ite 5 && !t.hasLooseBVars && (match (t.getArg! 1).eq? with
      | some (_, a, b) => a == d && !b.containsFVar d.fvarId!
      | none => false) | return .continue
    let some (_, _, e) := (found.getArg! 1).eq? | return .continue
    let other := found.getArg! 4
    let hole ← kabstract body found
    let f ← mkLambdaFVars #[d] (hole.instantiate1 other)
    let some once ← synthInstance? (mkApp (mkConst ``Once) l) | return .continue
    let differs ← mkAppM ``Not #[← mkEq d e]
    let proof ← withLocalDeclD `h differs fun h => do
      let step ← mkAppOptM ``if_neg #[found.getArg! 1, found.getArg! 2, h, found.getArg! 0, found.getArg! 3, other]
      mkLambdaFVars #[d, h] (← mkCongrArg (.lam `t (← inferType found) hole .default) step)
    let whole := mkAppN (mkConst ``xorAll_once) #[l, once, f, g, e, proof]
    let some (_, _, right) := (← inferType whole).eq? | return .continue
    return .visit { expr := right, proof? := whole }

/-! ## Words and bits -/

theorem xorAll_nothing {l : List Nat} : xorAll l (fun _ => 0) = 0 := xorAll_zero fun _ _ => rfl

theorem ltu_ne {B : Board} {σ : State} {a b : Val} : (Val.op .ltu a b).val B σ ≠ 0 ↔ a.val B σ < b.val B σ := by
  simp only [Val.val, Op.eval]; split <;> simp [*]
theorem ltu_eq {B : Board} {σ : State} {a b : Val} : (Val.op .ltu a b).val B σ = 0 ↔ b.val B σ ≤ a.val B σ := by
  simp only [Val.val, Op.eval]; split <;> simp <;> omega
theorem eval_ltu {a b : Nat} : Op.eval .ltu a b = if a < b then 1 else 0 := rfl
theorem eval_lt {a b : Nat} : Op.eval .lt a b = if lift a < lift b then 1 else 0 := rfl
theorem eval_add {a b : Nat} : Op.eval .add a b = (a + b) % size := rfl
theorem eval_sub {a b : Nat} : Op.eval .sub a b = (a + (size - b)) % size := rfl
theorem eval_mul {a b : Nat} : Op.eval .mul a b = a * b % size := rfl
theorem eval_and {a b : Nat} : Op.eval .and a b = a &&& b := rfl
theorem eval_or {a b : Nat} : Op.eval .or a b = a ||| b := rfl
theorem eval_xor {a b : Nat} : Op.eval .xor a b = a ^^^ b := rfl

theorem bit_flip {b : Bool} : ((b.toNat ^^^ 1) % 2 == 1) = !b := by cases b <;> rfl
theorem bit_same {b : Bool} : (b.toNat % 2 == 1) = b := by cases b <;> rfl
theorem nat_not {b : Bool} : (!b).toNat = b.toNat ^^^ 1 := by cases b <;> rfl
theorem nat_ite {p : Prop} [Decidable p] {a b : Bool} : (if p then a else b).toNat = if p then a.toNat else b.toNat := by split <;> rfl
theorem flip_xor {b : Bool} : b.toNat ^^^ (b.toNat ^^^ 1) = 1 := by cases b <;> rfl
theorem flip_mul {b : Bool} {x : Nat} : b.toNat * x ^^^ (b.toNat ^^^ 1) * x = x := by cases b <;> simp

/-- What `explains` says about a state at the end. -/
def Explained (B : Board) (s : Nat) (σ : State) : Prop := ∃ x, B.graph.syndrome x = s ∧ B.graph.observables x = σ.var 0

/-! ## The tactic -/

/-- Write what is to be proved about a derivation in terms of the state before each turn, as one goal for each formula. -/
macro "turns " P:ident : tactic => `(tactic| (
  simp only [$P:ident, Proof.needs, Proof.pre, wlp, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, Explained, eval_ltu, eval_lt, eval_add, eval_sub, eval_mul, eval_and, eval_or, eval_xor,
    takeOut, mem_between, Board.mem_near, xorAll_nil, xorAll_cons, xorAll_nothing, sumAll_nil, sumAll_cons,
    bit_flip, bit_same, nat_not, nat_ite, flip_xor, flip_mul, Bool.toNat_false, Bool.toNat_true, Bool.true_and, Bool.false_and,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true,
    true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte]
  repeat' first | trivial | assumption | apply And.intro | intro))

/-- What `turns` leaves: the promise from the sums with the correction in the array `x`, and otherwise `grind`. -/
macro "settle " x:num : tactic => `(tactic| first
  | (refine Board.Good.explained (x := (‹State›).bit $x) inferInstance ‹_› ?_ ?_ <;> first | assumption | grind)
  | grind)

/-! ## `explains` for every graph -/

/-- **A derivation for the text of a decoder, once for all graphs, proves `explains` for the program that runs.** -/
theorem explains {M : Plan} {P : Proof} {p : Stmt} (c : Compiles M P.cmd 0 p) (framed : P.framed (some [.var 0]) = true)
    (h : ∀ (B : Board) [B.Good] (s : Nat), s < 2 ^ B.detectors → P.needs B (start s) (Explained B s) ∧ P.pre B (start s) (Explained B s) (start s))
    {B : Board} [good : B.Good] {turns : Nat} (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Explains B.graph B.detectors :=
  every c good.inside sound sized fun s small => Proof.right (l := some [.var 0]) (fun _ e _ _ same => by
    cases e; exact fun ⟨x, h, o⟩ => ⟨x, h, o.trans (same.var 0 (.head _)).symm⟩) framed (h B s small).1 (h B s small).2

end DecoderProof.IR.Named
