import DecoderProof.Named
/-!
# Formulas about programs with names

This is the language of `invariant` in the text of a decoder.  The numbers in a formula are natural numbers: a sum does not start again
at `2^32`.  `old` is the value at the start of the program.  A name that a quantifier or a sum binds is a variable that the program does
not have.
-/
namespace DecoderProof.IR.Named

/-- `f d₁ ⊕ f d₂ ⊕ ...` for the numbers in the list. -/
def xorAll (l : List Nat) (f : Nat → Nat) : Nat := l.foldr (fun d r => f d ^^^ r) 0
/-- `f d₁ + f d₂ + ...` for the numbers in the list. -/
def sumAll (l : List Nat) (f : Nat → Nat) : Nat := l.foldr (fun d r => f d + r) 0

/-- `first ≤ d < last` -/
def between (first last : Nat) : List Nat := (List.range (last - first)).map (first + ·)

inductive Term where
  | num (n : Nat)
  | var (x : Nat)
  | size (e : Size)
  | weight (i : Term)
  | flips (i : Term)
  | word (a : Nat) (i : Term)
  | bit (a : Nat) (i : Term)
  | add (a b : Term)
  | mul (a b : Term)
  | xor (a b : Term)
  | and (a b : Term)
  /-- `a << b`, which is `a·2^b` -/
  | shl (a b : Term)
  /-- `a >> b`, which is `⌊a/2^b⌋` -/
  | shr (a b : Term)
  /-- The smaller one. -/
  | min (a b : Term)
  /-- 1 if both are equal, and otherwise 0. -/
  | same (a b : Term)
  /-- 1 if the first one is smaller, and otherwise 0. -/
  | less (a b : Term)
  /-- The value at the start of the program. -/
  | old (t : Term)
  /-- How many turns the loops may still take. -/
  | turns
  /-- `Σ first ≤ x < last, t` -/
  | sum (x : Nat) (first last t : Term)
  /-- `Σ x ∈ l, t`, where `l` is `g.near[i]`, `g.ends[i]` or `rest`. -/
  | sumIn (x : Nat) (l : Option Bool) (i t : Term)
  /-- `⊕ first ≤ x < last, t` -/
  | xorTo (x : Nat) (first last t : Term)
  | xorIn (x : Nat) (l : Option Bool) (i t : Term)
deriving DecidableEq, Repr

/-- `g.near[i]` or `g.ends[i]`, or what is left of the list of a loop. -/
def Board.among (B : Board) (σ : State) (i : Nat) : Option Bool → List Nat
  | some near => B.list near i
  | none => σ.rest

/-- The value of a term: `σ₀` is the state at the start of the program, and `σ` the one now. -/
def Term.val (B : Board) (σ₀ σ : State) : Term → Nat
  | .num n => n
  | .var x => σ.var x
  | .size e => e.val B
  | .weight i => B.weight (i.val B σ₀ σ)
  | .flips i => B.flips (i.val B σ₀ σ)
  | .word a i => σ.word a (i.val B σ₀ σ)
  | .bit a i => (σ.bit a (i.val B σ₀ σ)).toNat
  | .add a b => a.val B σ₀ σ + b.val B σ₀ σ
  | .mul a b => a.val B σ₀ σ * b.val B σ₀ σ
  | .xor a b => a.val B σ₀ σ ^^^ b.val B σ₀ σ
  | .and a b => a.val B σ₀ σ &&& b.val B σ₀ σ
  | .shl a b => a.val B σ₀ σ <<< b.val B σ₀ σ
  | .shr a b => a.val B σ₀ σ >>> b.val B σ₀ σ
  | .min a b => Min.min (a.val B σ₀ σ) (b.val B σ₀ σ)
  | .same a b => if a.val B σ₀ σ = b.val B σ₀ σ then 1 else 0
  | .less a b => if a.val B σ₀ σ < b.val B σ₀ σ then 1 else 0
  | .old t => t.val B σ₀ σ₀
  | .turns => σ.turns
  | .sum x a b t => sumAll (between (a.val B σ₀ σ) (b.val B σ₀ σ)) fun d => t.val B (σ₀.set x d) (σ.set x d)
  | .sumIn x l i t => sumAll (B.among σ (i.val B σ₀ σ) l) fun d => t.val B (σ₀.set x d) (σ.set x d)
  | .xorTo x a b t => xorAll (between (a.val B σ₀ σ) (b.val B σ₀ σ)) fun d => t.val B (σ₀.set x d) (σ.set x d)
  | .xorIn x l i t => xorAll (B.among σ (i.val B σ₀ σ) l) fun d => t.val B (σ₀.set x d) (σ.set x d)

inductive Formula where
  | eq (a b : Term)
  | lt (a b : Term)
  | le (a b : Term)
  | not (f : Formula)
  | and (f g : Formula)
  | or (f g : Formula)
  | imp (f g : Formula)
  /-- `∀ first ≤ x < last, f` -/
  | all (x : Nat) (first last : Term) (f : Formula)
  | allIn (x : Nat) (l : Option Bool) (i : Term) (f : Formula)
  | ex (x : Nat) (first last : Term) (f : Formula)
  | exIn (x : Nat) (l : Option Bool) (i : Term) (f : Formula)
  /-- A condition of the program that is not 0. -/
  | given (c : Val)
deriving DecidableEq, Repr

def Formula.holds (B : Board) (σ₀ σ : State) : Formula → Prop
  | .eq a b => a.val B σ₀ σ = b.val B σ₀ σ
  | .lt a b => a.val B σ₀ σ < b.val B σ₀ σ
  | .le a b => a.val B σ₀ σ ≤ b.val B σ₀ σ
  | .not f => ¬ f.holds B σ₀ σ
  | .and f g => f.holds B σ₀ σ ∧ g.holds B σ₀ σ
  | .or f g => f.holds B σ₀ σ ∨ g.holds B σ₀ σ
  | .imp f g => f.holds B σ₀ σ → g.holds B σ₀ σ
  | .all x a b f => ∀ d, a.val B σ₀ σ ≤ d → d < b.val B σ₀ σ → f.holds B (σ₀.set x d) (σ.set x d)
  | .allIn x l i f => ∀ d ∈ B.among σ (i.val B σ₀ σ) l, f.holds B (σ₀.set x d) (σ.set x d)
  | .ex x a b f => ∃ d, a.val B σ₀ σ ≤ d ∧ d < b.val B σ₀ σ ∧ f.holds B (σ₀.set x d) (σ.set x d)
  | .exIn x l i f => ∃ d ∈ B.among σ (i.val B σ₀ σ) l, f.holds B (σ₀.set x d) (σ.set x d)
  | .given c => c.val B σ ≠ 0

/-! ## What a formula reads -/

/-- The names that a value reads. -/
def Val.names : Val → List Name
  | .num _ | .size _ => []
  | .var x => [.var x]
  | .weight i | .flips i => i.names
  | .word a i => .word a :: i.names
  | .bit a i => .bit a :: i.names
  | .op _ a b => a.names ++ b.names

/-- The names whose values now a term reads.  The names that it binds are among them. -/
def Term.names : Term → List Name
  | .num _ | .size _ | .old _ => []
  | .turns => [.turns]
  | .var x => [.var x]
  | .weight i | .flips i => i.names
  | .word a i => .word a :: i.names
  | .bit a i => .bit a :: i.names
  | .add a b | .mul a b | .xor a b | .and a b | .shl a b | .shr a b | .min a b | .same a b | .less a b => a.names ++ b.names
  | .sum _ a b t | .xorTo _ a b t => a.names ++ (b.names ++ t.names)
  | .sumIn _ _ i t | .xorIn _ _ i t => i.names ++ t.names

def Formula.names : Formula → List Name
  | .eq a b | .lt a b | .le a b => a.names ++ b.names
  | .not f => f.names
  | .and f g | .or f g | .imp f g => f.names ++ g.names
  | .all _ a b f | .ex _ a b f => a.names ++ (b.names ++ f.names)
  | .allIn _ _ i f | .exIn _ _ i f => i.names ++ f.names
  | .given c => c.names

variable {B : Board}

/-- The states are the same for these names. -/
structure Same (l : List Name) (σ τ : State) : Prop where
  var : ∀ x, .var x ∈ l → τ.var x = σ.var x
  word : ∀ a, .word a ∈ l → τ.word a = σ.word a
  bit : ∀ a, .bit a ∈ l → τ.bit a = σ.bit a
  rest : τ.rest = σ.rest
  turns : .turns ∈ l → τ.turns = σ.turns

namespace Same
variable {l m : List Name} {σ τ : State}

theorem of (h : Same l σ τ) (s : ∀ n ∈ m, n ∈ l) : Same m σ τ :=
  ⟨fun x i => h.var x (s _ i), fun a i => h.word a (s _ i), fun a i => h.bit a (s _ i), h.rest, fun i => h.turns (s _ i)⟩
theorem left (h : Same (l ++ m) σ τ) : Same l σ τ := h.of fun _ => List.mem_append_left _
theorem right (h : Same (l ++ m) σ τ) : Same m σ τ := h.of fun _ => List.mem_append_right _
theorem tail {n : Name} (h : Same (n :: l) σ τ) : Same l σ τ := h.of fun _ => .tail _

/-- What a program does not write is the same. -/
theorem but (h : But m σ τ) (o : ∀ n ∈ l, n ∉ m) : Same l σ τ :=
  ⟨fun x i => h.var x (o _ i), fun a i => h.word a (o _ i), fun a i => h.bit a (o _ i), h.rest, fun i => h.turns (o _ i)⟩

theorem bind (h : Same l σ τ) (x d : Nat) : Same l (σ.set x d) (τ.set x d) :=
  ⟨fun y i => by
    show write _ _ _ _ = write _ _ _ _
    unfold write; split
    · rfl
    · exact h.var y i, h.word, h.bit, h.rest, h.turns⟩

private theorem among (h : Same l σ τ) (i : Nat) (o : Option Bool) : B.among τ i o = B.among σ i o := by
  cases o with
  | none => exact h.rest
  | some near => rfl

end Same

theorem Val.kept {v : Val} : ∀ {σ τ : State}, Same v.names σ τ → v.val B τ = v.val B σ := by
  induction v with
  | num | size => intros; rfl
  | var x => exact fun h => h.var x (.head _)
  | weight i ih | flips i ih => exact fun h => congrArg _ (ih h)
  | word a i ih =>
    intro σ τ h
    show τ.word a _ = σ.word a _
    rw [h.word a (.head _), ih h.tail]
  | bit a i ih =>
    intro σ τ h
    show (τ.bit a _).toNat = (σ.bit a _).toNat
    rw [h.bit a (.head _), ih h.tail]
  | op o a b ha hb => intro σ τ h; simp only [Val.val, ha h.left, hb h.right]

theorem Term.kept {t : Term} : ∀ {σ₀ σ τ : State}, Same t.names σ τ → t.val B σ₀ τ = t.val B σ₀ σ := by
  induction t with
  | num | size | old => intros; rfl
  | turns => exact fun h => h.turns (.head _)
  | var x => exact fun h => h.var x (.head _)
  | weight i ih | flips i ih => exact fun h => congrArg _ (ih h)
  | word a i ih =>
    intro σ₀ σ τ h
    show τ.word a _ = σ.word a _
    rw [h.word a (.head _), ih h.tail]
  | bit a i ih =>
    intro σ₀ σ τ h
    show (τ.bit a _).toNat = (σ.bit a _).toNat
    rw [h.bit a (.head _), ih h.tail]
  | add a b ha hb | mul a b ha hb | xor a b ha hb | and a b ha hb | shl a b ha hb | shr a b ha hb | min a b ha hb | same a b ha hb | less a b ha hb =>
    intro σ₀ σ τ h
    simp only [Term.val, ha h.left, hb h.right]
  | sum x a b t ha hb ht | xorTo x a b t ha hb ht =>
    intro σ₀ σ τ h
    simp only [Term.val, ha h.left, hb h.right.left, fun d => ht (σ₀ := σ₀.set x d) (h.right.right.bind x d)]
  | sumIn x l i t hi ht | xorIn x l i t hi ht =>
    intro σ₀ σ τ h
    simp only [Term.val, h.among, hi h.left, fun d => ht (σ₀ := σ₀.set x d) (h.right.bind x d)]

/-- **A formula stays true if nothing that it reads has changed.** -/
theorem Formula.kept {f : Formula} : ∀ {σ₀ σ τ : State}, Same f.names σ τ → (f.holds B σ₀ τ ↔ f.holds B σ₀ σ) := by
  induction f with
  | eq a b | lt a b | le a b => intro σ₀ σ τ h; simp only [Formula.holds, Term.kept h.left, Term.kept h.right]
  | not f ih => exact fun h => not_congr (ih h)
  | and f g hf hg => exact fun h => and_congr (hf h.left) (hg h.right)
  | or f g hf hg => exact fun h => or_congr (hf h.left) (hg h.right)
  | imp f g hf hg => exact fun h => imp_congr (hf h.left) (hg h.right)
  | all x a b f ih | ex x a b f ih =>
    intro σ₀ σ τ h
    simp only [Formula.holds, Term.kept h.left, Term.kept h.right.left, fun d => ih (σ₀ := σ₀.set x d) (h.right.right.bind x d)]
  | allIn x l i f ih | exIn x l i f ih =>
    intro σ₀ σ τ h
    simp only [Formula.holds, h.among, Term.kept h.left, fun d => ih (σ₀ := σ₀.set x d) (h.right.bind x d)]
  | given c => intro σ₀ σ τ h; simp only [Formula.holds, Val.kept h]

end DecoderProof.IR.Named
