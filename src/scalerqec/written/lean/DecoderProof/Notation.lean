import DecoderProof.Checker
/-!
# How programs are written

`open Notation` gives DecoderIR the usual symbols.  `x ::= e` sets a variable, or the word at an address, and `;;` puts two
statements one after the other.  `a <' b` compares words, `a <± b` compares them with signs, and `a >>' b` is a shift.
-/
namespace DecoderProof.IR.Notation

instance : AndOp Exp := ⟨.op .and⟩
instance : Mul Exp := ⟨.op .mul⟩
scoped infixr:35 " ;; " => Stmt.seq

/-- Give a value to a variable, or to the word at an address. -/
def assign : Exp → Exp → Stmt
  | .var x, e => .set x e
  | .at a, e => .store a e
  | _, _ => .skip
scoped notation:40 x:41 " ::= " e:41 => assign x e
scoped infix:50 " <' " => Exp.op Op.ltu
scoped infix:50 " <± " => Exp.op Op.lt
scoped infixl:75 " >>' " => Exp.op Op.srl

/-! More comparisons.  The machine has only `<` and `<±`, and a comparison with zero is one instruction. -/

/-- `a = b`, as a word. -/
def _root_.DecoderProof.IR.Exp.same (a : Exp) : Exp → Exp
  | .num 0 => a <' 1
  | b => (a ^^^ b) <' 1
/-- `a ≠ b`. -/
def _root_.DecoderProof.IR.Exp.other (a : Exp) : Exp → Exp
  | .num 0 => 0 <' a
  | b => 0 <' (a ^^^ b)
/-- `a ≥ b`. -/
def _root_.DecoderProof.IR.Exp.least (a b : Exp) : Exp := (a <' b) ^^^ 1
/-- `a ≤ b`. -/
def _root_.DecoderProof.IR.Exp.most (a b : Exp) : Exp := (b <' a) ^^^ 1
/-- `a > b`. -/
def _root_.DecoderProof.IR.Exp.more (a b : Exp) : Exp := b <' a
/-- `a ≥ b` for numbers with a sign. -/
def _root_.DecoderProof.IR.Exp.least' (a b : Exp) : Exp := (a <± b) ^^^ 1
/-- `a ≤ b` for numbers with a sign. -/
def _root_.DecoderProof.IR.Exp.most' (a b : Exp) : Exp := (b <± a) ^^^ 1
/-- `a > b` for numbers with a sign. -/
def _root_.DecoderProof.IR.Exp.more' (a b : Exp) : Exp := b <± a

/-- They mean what they say. -/
theorem _root_.DecoderProof.IR.Exp.same_val (s : State) (a b : Exp) : (a.same b).val s = if a.val s = b.val s then 1 else 0 := by
  have zero : ∀ n, (if n < 1 then 1 else 0) = if n = 0 then 1 else 0 := fun n => by simp only [Nat.lt_one_iff]
  have xor : (a.val s ^^^ b.val s = 0) = (a.val s = b.val s) := by
    refine propext ⟨fun h => ?_, fun h => by rw [h, Nat.xor_self]⟩
    have := congrArg (· ^^^ b.val s) h
    simpa [Nat.xor_assoc] using this
  unfold Exp.same
  split
  · exact zero _
  · exact (zero (a.val s ^^^ b.val s)).trans (by simp only [xor])
theorem _root_.DecoderProof.IR.Exp.least_val (s : State) (a b : Exp) : (a.least b).val s = if a.val s ≥ b.val s then 1 else 0 := by
  show (if a.val s < b.val s then 1 else 0) ^^^ 1 = _
  by_cases h : a.val s < b.val s
  · rw [if_pos h, if_neg (by omega)]; rfl
  · rw [if_neg h, if_pos (by omega)]; rfl
theorem _root_.DecoderProof.IR.Exp.most_val (s : State) (a b : Exp) : (a.most b).val s = if a.val s ≤ b.val s then 1 else 0 :=
  Exp.least_val s b a
theorem _root_.DecoderProof.IR.Exp.more_val (s : State) (a b : Exp) : (a.more b).val s = if a.val s > b.val s then 1 else 0 := rfl

def when (c : Exp) (p : Stmt) : Stmt := .ite c p .skip
/-- `p` for `i = n, ..., 1`. -/
def each (i n : Exp) (p : Stmt) : Stmt := i ::= n ;; .loop i (p ;; i ::= i - 1)

end DecoderProof.IR.Notation
