import LogicalQ.Block
import LogicalQ.Certificate
import LogicalQ.Example
/-!
# What a Pauli error does to the results

A circuit whose decisions are only about Pauli operators, such as `Z(b)^(x ⊕ y)`, has this property: fixed Pauli errors at fixed places flip the same results in every
course of events, whatever the state is that goes in.  So every line `A ↦ (−1)^m·B` of its specification is still true with these errors, except for one sign, and this sign
is the same in every course.  For a detector, a line `1 ↦ (−1)^m`, this means: with these errors it has one value.

`Circuit.withErrors` puts the errors into a circuit, `Circuit.calm` says for which circuits this is true, and `Circuit.flips` computes the sign.  `Meets.seen` and
`Program.Meets.seen` are the theorems.  If the circuit discards shots, then the same errors discard all shots or none (`Circuit.discarded`), and `Circuit.passes` says
which.  The sign for several errors is the parity of the signs of the single ones (`Circuit.flips_all`), so a table with one row for every single error is enough.

It is not true for all circuits: `Seen.Example` has one with Hadamard gates in its decisions, and `calm` refuses it.
-/
namespace LogicalQ
open Complex
variable {n : ℕ}

/-! ## A circuit with errors -/
namespace Circuit

/-- The number of commands, one after the other.  A decision is one command. -/
def steps : Circuit n → ℕ
  | seq c d => c.steps + d.steps
  | _ => 1

/-- `E i` happens before the command number `i`. -/
def noisy (E : ℕ → Word n) : ℕ → Circuit n → Circuit n
  | i, seq c d => seq (c.noisy E i) (d.noisy E (i + c.steps))
  | i, c => seq (pauli (E i)) c
/-- **The circuit with the errors `E`**: `E i` happens before the command number `i`, and the last one after all commands.  An `E i` that is `1` is no error. -/
def withErrors (c : Circuit n) (E : ℕ → Word n) : Circuit n := seq (c.noisy E 0) (pauli (E c.steps))

/-! ## The circuits for which this works -/

/-- The product of these commands, if they are Pauli operators. -/
def product : Circuit n → Option (Word n)
  | skip => some .one
  | seq c d => match c, d with
    | rot p, rot q => if p.good && (p = q) then some p else none
    | c, d => c.product.bind fun p => d.product.map fun q => q.mul p
  | _ => none

/-- A condition that is a sum of results, where `N` results are there: whether 1 is added, and the sum. -/
def linear (N : ℕ) : Cond → Option (Bool × ℕ)
  | .sum m => some (false, m)
  | .back k => some (false, if k < N then 2 ^ (N - 1 - k) else 0)
  | .not e => (linear N e).map fun x => (!x.1, x.2)
  | .xor e f => (linear N e).bind fun x => (linear N f).map fun y => (x.1 ^^ y.1, x.2 ^^^ y.2)
  | .or e f => (linear N f).bind fun y => if y = (false, 0) then linear N e else none
  | .and _ _ => none

/-- The circuit that goes on where `c` discards a shot -/
def kept : Circuit n → Circuit n
  | seq c d => seq c.kept d.kept
  | ite e abort d => ite e skip d
  | c => c
/-- When shots are discarded: `(b, m)` stands for `b ⊕ m = 1`, where `m` is a sum of the first `N` results. -/
def discards : ℕ → Circuit n → List (Bool × ℕ)
  | N, seq c d => c.discards N ++ d.discards (N + c.size)
  | N, ite e abort _ => (linear N e).toList.map fun x => (x.1, x.2 % 2 ^ N)
  | _, _ => []

/-- **Whether errors flip the same results in every course**: every decision is a sum of results, and its branches are Pauli operators.  For a circuit that discards shots, this is
asked of `c.kept`. -/
def calm : ℕ → Circuit n → Bool
  | _, skip => true
  | _, abort => false
  | _, rot p => p.good
  | _, meas p => p.good
  | N, seq c d => c.calm N && d.calm (N + c.size)
  | N, ite e c d => (linear N e).isSome && c.product.isSome && d.product.isSome

/-- What an error `R` becomes, which is there before the command, and which results are flipped then, the last one first.  `f` are those that are flipped before. -/
def step : Circuit n → Word n × Record → Word n × Record
  | rot p, (R, f) => (if p.comm R then R else p.mul R, f)
  | meas p, (R, f) => (R, (!p.comm R) :: f)
  | ite e c d, (R, f) =>
    let turns := (linear f.length e).elim false fun x => value x.2 f
    (if turns then ((c.product.getD .one).mul (d.product.getD .one)).mul R else R, f)
  | _, x => x
/-- The same for a circuit with the errors `E`, whose first command has the number `i`. -/
def push (E : ℕ → Word n) : ℕ → Circuit n → Word n × Record → Word n × Record
  | i, seq c d, x => d.push E (i + c.steps) (c.push E i x)
  | i, c, (R, f) => c.step ((E i).mul R, f)

/-- **Whether the errors `E` change the sign of `(−1)^m·p` after the circuit**, if `N` results are there before it. -/
def flips (c : Circuit n) (E : ℕ → Word n) (N : ℕ) (p : Word n) (m : ℕ) : Bool :=
  let x := c.kept.push E 0 (.one, List.replicate N false)
  value m x.2 ^^ !((E c.steps).mul x.1).comm p
/-- **Whether the shots with the errors `E` are kept.**  Without errors they are. -/
def passes (c : Circuit n) (E : ℕ → Word n) (N : ℕ) : Bool := (c.discards N).all fun x => !c.flips E N .one x.2
end Circuit

/-! ## Why -/
namespace Seen
open Circuit

/-- Some results are flipped. -/
abbrev flip (s f : Record) : Record := List.zipWith xor s f

theorem value_flip (m : ℕ) : ∀ {s f : Record}, s.length = f.length → value m (flip s f) = (value m s ^^ value m f)
  | [], [], _ => rfl
  | a :: s, b :: f, h => by
    have h' : s.length = f.length := by simpa using h
    have l : (flip s f).length = s.length := by simp [flip, h']
    show ((m.testBit (flip s f).length && (a ^^ b)) ^^ value m (flip s f)) = _
    rw [value_flip m h', l, value, value, ← h']
    cases m.testBit s.length <;> cases a <;> cases b <;> cases value m s <;> cases value m f <;> rfl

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
    simp only [Cond.at, ih hy, jh hz, value_xor]
    cases y.1 <;> cases value y.2 s <;> cases z.1 <;> cases value z.2 s <;> rfl
  | or e f ih jh =>
    intro x h; obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.1 h
    split at h
    · rename_i z; subst z; simp [Cond.at, ih h, jh hy, value_zero]
    · cases h
  | and e f => intro x h; cases h

/-- Two quarter turns are the operator, up to a phase. -/
theorem twice_turned {p : Pauli n} (g : p.good = true) :
    (((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - I • p.op)) * (((Real.sqrt 2 : ℝ) : ℂ)⁻¹ • (1 - I • p.op)) = (-I) • p.op := by
  have r : ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ * ((Real.sqrt 2 : ℝ) : ℂ)⁻¹ = 2⁻¹ := by
    rw [← mul_inv, ← ofReal_mul, Real.mul_self_sqrt (by norm_num)]; norm_num
  have q := op_good g
  rw [smul_mul_smul_comm, r]
  simp only [sub_mul, mul_sub, one_mul, mul_one, smul_mul_smul_comm, q, I_mul_I]
  module

/-- A unit that nobody sees -/
abbrev Phase (u : ℂ) : Prop := normSq u = 1
theorem Phase.mul {u v : ℂ} (h : Phase u) (k : Phase v) : Phase (u * v) := by rw [Phase, normSq_mul, h, k, one_mul]
theorem Phase.turn : Phase (-I) := by simp [Phase]

/-- The same, up to a phase -/
def Near (A B : Oper n) : Prop := ∃ u, Phase u ∧ A = u • B
namespace Near
variable {A B C D : Oper n}
theorem refl (A : Oper n) : Near A A := ⟨1, by simp [Phase], by rw [one_smul]⟩
theorem of_eq (h : A = B) : Near A B := h ▸ refl A
theorem symm (h : Near A B) : Near B A := by
  obtain ⟨u, hu, rfl⟩ := h
  have z : u ≠ 0 := by rintro rfl; simp [Phase] at hu
  exact ⟨u⁻¹, by rw [Phase, map_inv₀, hu, inv_one], by rw [smul_smul, inv_mul_cancel₀ z, one_smul]⟩
theorem trans (h : Near A B) (k : Near B C) : Near A C := by
  obtain ⟨u, hu, rfl⟩ := h; obtain ⟨v, hv, rfl⟩ := k; exact ⟨u * v, hu.mul hv, smul_smul ..⟩
theorem mul (h : Near A B) (k : Near C D) : Near (A * C) (B * D) := by
  obtain ⟨u, hu, rfl⟩ := h; obtain ⟨v, hv, rfl⟩ := k; exact ⟨u * v, hu.mul hv, smul_mul_smul_comm ..⟩
theorem smul {u : ℂ} (h : Phase u) (A : Oper n) : Near (u • A) A := ⟨u, h, rfl⟩
end Near

theorem near_comm (p q : Pauli n) : Near (p.op * q.op) (q.op * p.op) := by
  have h := op_comm (p := p) (q := q)
  split at h
  · exact .of_eq h
  · exact ⟨-1, by simp [Phase], by rw [h]; module⟩
theorem near_square (p : Pauli n) : Near (p.op * p.op) 1 := by
  rw [← op_mul]
  have x : p.x + p.x = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  have z : p.z + p.z = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  refine ⟨I ^ (p.mul p).a.val, by simp [Phase], LinearMap.ext fun ψ => funext fun r => ?_⟩
  simp [Pauli.op, Pauli.mul, x, z, sign]

theorem run_pauli {p : Word n} (g : p.good = true) {s t K} (r : Run (Circuit.pauli p).prog s t K) : t = s ∧ K = (-I) • p.pauli.op := by
  cases r with | seq r q =>
  cases r; cases q
  exact ⟨rfl, twice_turned (by rwa [Word.pauli_good])⟩

theorem product_seq {c d : Circuit n} {P} (h : (Circuit.seq c d).product = some P) :
    (∃ p, c = .rot p ∧ d = .rot p ∧ p.good = true ∧ P = p) ∨ ∃ p q, c.product = some p ∧ d.product = some q ∧ P = q.mul p := by
  rw [Circuit.product.eq_def] at h
  dsimp only at h
  split at h
  · rename_i p q; split at h
    · rename_i w; simp only [Bool.and_eq_true, decide_eq_true_eq] at w; cases h; exact .inl ⟨_, rfl, by rw [w.2], w.1, rfl⟩
    · cases h
  · obtain ⟨p, hp, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨q, hq, rfl⟩ := Option.map_eq_some_iff.1 h
    exact .inr ⟨p, q, hp, hq, rfl⟩

theorem size_product : ∀ {c : Circuit n} {P}, c.product = some P → c.size = 0
  | skip, _, _ => rfl
  | seq c d, P, h => by
    rcases product_seq h with ⟨p, rfl, rfl, _⟩ | ⟨p, q, hp, hq, _⟩
    · rfl
    · rw [Circuit.size, size_product hp, size_product hq]

theorem run_product : ∀ {c : Circuit n} {P}, c.product = some P → ∀ {s t K}, Run c.prog s t K → t = s ∧ Near K P.pauli.op
  | skip, _, h, s, t, K, r => by
    cases h; cases r
    exact ⟨rfl, .of_eq (by rw [Word.pauli_one, op_one])⟩
  | seq c d, P, h, s, t, K, r => by
    rcases product_seq h with ⟨p, rfl, rfl, g, rfl⟩ | ⟨p, q, hp, hq, rfl⟩
    · obtain ⟨rfl, rfl⟩ := run_pauli g r
      exact ⟨rfl, .smul .turn _⟩
    · cases r with | seq r w =>
      obtain ⟨rfl, a⟩ := run_product hp r
      obtain ⟨rfl, b⟩ := run_product hq w
      exact ⟨rfl, by rw [Word.pauli_mul, op_mul]; exact b.mul a⟩

/-- Such commands can always run. -/
theorem product_runs : ∀ {c : Circuit n} {P}, c.product = some P → ∀ s, ∃ K, Run c.prog s s K
  | skip, _, _, s => ⟨_, .skip⟩
  | seq c d, P, h, s => by
    rcases product_seq h with ⟨p, rfl, rfl, _⟩ | ⟨p, q, hp, hq, _⟩
    · exact ⟨_, .seq .rot .rot⟩
    · obtain ⟨K, k⟩ := product_runs hp s; obtain ⟨L, l⟩ := product_runs hq s
      exact ⟨_, .seq k l⟩

/-- What a run with errors has to do with a run without them: `x` are the operator and the flipped results that `push` computes. -/
def Same (c : Circuit n) (s t : Record) (K R : Oper n) (x : Word n × Record) : Prop :=
  ∃ t₀ K₀, Run c.prog s t₀ K₀ ∧ x.2.length = t₀.length ∧ t = flip t₀ x.2 ∧ Near (K * R) (x.1.pauli.op * K₀)

theorem step_right {c : Circuit n} {N : ℕ} (h : c.calm N = true) (one : c.steps = 1) (no : ∀ a b, c ≠ .seq a b) {R : Word n} {s f t : Record} {K}
    (l : s.length = N) (l' : f.length = N) (r : Run c.prog (flip s f) t K) : Same c s t K R.pauli.op (c.step (R, f)) := by
  cases c with
  | skip => cases r; exact ⟨s, _, .skip, l'.trans l.symm, rfl, .of_eq (show 1 * R.pauli.op = R.pauli.op * 1 by rw [one_mul, mul_one])⟩
  | abort => cases h
  | seq a b => exact absurd rfl (no a b)
  | rot p =>
    cases r
    refine ⟨s, _, .rot, l'.trans l.symm, rfl, ?_⟩
    have g := op_good (p := p.pauli) (by rw [Word.pauli_good]; exact h)
    have q := op_comm (p := p.pauli) (q := R.pauli); rw [Word.pauli_comm] at q
    show Near _ ((if p.comm R then R else p.mul R).pauli.op * _)
    split at q <;> rename_i w
    · rw [if_pos w]
      exact .of_eq (by simp only [smul_mul_assoc, mul_smul_comm, sub_mul, mul_sub, one_mul, mul_one, q])
    · rw [if_neg w, Word.pauli_mul, op_mul]
      refine ⟨-I, .turn, ?_⟩
      have e : R.pauli.op * p.pauli.op = -(p.pauli.op * R.pauli.op) := by rw [q, neg_neg]
      have k : p.pauli.op * -(p.pauli.op * R.pauli.op) = -R.pauli.op := LinearMap.ext fun ψ => by
        show p.pauli.op (-(p.pauli.op (R.pauli.op ψ))) = -(R.pauli.op ψ)
        rw [map_neg]; exact congrArg Neg.neg (congrArg (· (R.pauli.op ψ)) g)
      simp only [smul_mul_assoc, mul_smul_comm, sub_mul, mul_sub, one_mul, mul_one, mul_assoc, e, k]
      rw [smul_comm (-I)]; congr 1
      rw [smul_sub, smul_smul, neg_mul, I_mul_I]; simp [sub_eq_add_neg, add_comm]
  | meas p =>
    cases r with | meas v =>
    refine ⟨(v ^^ !p.comm R) :: s, _, .meas _, by show (_ :: f).length = (_ :: s).length; simp [l, l'], ?_, .of_eq ?_⟩
    · show v :: flip s f = flip ((v ^^ !p.comm R) :: s) ((!p.comm R) :: f)
      cases v <;> cases p.comm R <;> rfl
    have q := op_comm (p := p.pauli) (q := R.pauli); rw [Word.pauli_comm] at q
    show _ = R.pauli.op * _
    cases w : p.comm R <;> rw [w] at q <;> simp only [Bool.false_eq_true, if_false, if_true] at q
    · simp only [smul_mul_assoc, mul_smul_comm, add_mul, mul_add, one_mul, mul_one, q]
      cases v <;> simp only [Bool.true_xor, Bool.false_xor, Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false] <;> try module
    · simp only [smul_mul_assoc, mul_smul_comm, add_mul, mul_add, one_mul, mul_one, q]
      cases v <;> simp only [Bool.true_xor, Bool.false_xor, Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false]
  | ite e c d =>
    simp only [calm, Bool.and_eq_true, Option.isSome_iff_exists] at h
    obtain ⟨⟨⟨x, hx⟩, P, hP⟩, Q, hQ⟩ := h
    have zc := size_product hP; have zd := size_product hQ
    have val : e.at (flip s f) = (e.at s ^^ value x.2 f) := by
      rw [linear_right (by simp [flip, l, l']) e hx, linear_right l e hx, value_flip _ (l.trans l'.symm), Bool.xor_assoc]
    have made : (Circuit.ite e c d).step (R, f) = (if value x.2 f then (P.mul Q).mul R else R, f) := by
      show ((if (linear f.length e).elim false fun x => value x.2 f then ((c.product.getD .one).mul (d.product.getD .one)).mul R else R), f) = _
      rw [l', hx, hP, hQ]; rfl
    rw [made]
    -- the branch that is taken with the errors, and the one that is taken without them
    have key : ∀ {a b : Circuit n} {A B : Word n}, a.product = some A → b.product = some B → ∀ s, ∃ K, Run b.prog s s K ∧ Near K B.pauli.op := by
      intro a b A B _ hB s; obtain ⟨K, k⟩ := product_runs hB s; exact ⟨K, k, (run_product hB k).2⟩
    have pads : Run (n := n) (pad 0) s s 1 := .skip
    have sorted : ∀ {A B : Word n} {K L : Oper n}, Near K A.pauli.op → Near L B.pauli.op →
        Near (K * R.pauli.op) (((A.mul B).mul R).pauli.op * L) := by
      intro A B K L a b
      rw [Word.pauli_mul, op_mul, Word.pauli_mul, op_mul]
      have : Near (A.pauli.op * B.pauli.op * R.pauli.op * L) (A.pauli.op * R.pauli.op) := by
        refine (Near.mul (.refl _) b).trans ?_
        rw [mul_assoc, mul_assoc]
        refine Near.mul (.refl _) (((Near.refl _).mul (near_comm _ _)).trans ?_)
        rw [← mul_assoc]
        exact ((near_square _).mul (.refl _)).trans (.of_eq (one_mul _))
      exact (a.mul (.refl _)).trans this.symm
    have swap : ∀ {A B : Word n} {L : Oper n}, Near (((A.mul B).mul R).pauli.op * L) (((B.mul A).mul R).pauli.op * L) := by
      intro A B L
      rw [Word.pauli_mul, op_mul, Word.pauli_mul, op_mul, Word.pauli_mul _ R, op_mul, Word.pauli_mul, op_mul]
      exact ((near_comm _ _).mul (.refl _)).mul (.refl _)
    have still : ∀ {A : Word n} {K L : Oper n}, Near K A.pauli.op → Near L A.pauli.op → Near (K * R.pauli.op) (R.pauli.op * L) := by
      intro A K L a b
      exact (a.mul (.refl _)).trans ((near_comm _ _).trans ((Near.refl _).mul b.symm))
    simp only [prog, zc, zd, Nat.sub_zero] at r
    cases r with
    | yes w r =>
      cases r with | seq r q =>
      cases q
      obtain ⟨rfl, a⟩ := run_product hP r
      rw [val] at w
      cases y : value x.2 f <;> rw [y] at w
      · obtain ⟨L, k, b⟩ := key hP hP s
        refine ⟨s, 1 * L, by simp only [prog, zc, zd, Nat.sub_zero]; exact .yes (by simpa using w) (.seq k .skip), l'.trans l.symm, rfl, ?_⟩
        rw [one_mul, one_mul]; simpa using still a b
      · obtain ⟨L, k, b⟩ := key hP hQ s
        refine ⟨s, 1 * L, by simp only [prog, zc, zd, Nat.sub_zero]; exact .no (by simpa using w) (.seq k .skip), l'.trans l.symm, rfl, ?_⟩
        rw [one_mul, one_mul]; simpa using sorted a b
    | no w r =>
      cases r with | seq r q =>
      cases q
      obtain ⟨rfl, a⟩ := run_product hQ r
      rw [val] at w
      cases y : value x.2 f <;> rw [y] at w
      · obtain ⟨L, k, b⟩ := key hQ hQ s
        refine ⟨s, 1 * L, by simp only [prog, zc, zd, Nat.sub_zero]; exact .no (by simpa using w) (.seq k .skip), l'.trans l.symm, rfl, ?_⟩
        rw [one_mul, one_mul]; simpa using still a b
      · obtain ⟨L, k, b⟩ := key hQ hP s
        refine ⟨s, 1 * L, by simp only [prog, zc, zd, Nat.sub_zero]; exact .yes (by simpa using w) (.seq k .skip), l'.trans l.symm, rfl, ?_⟩
        rw [one_mul, one_mul]; simpa using (sorted a b).trans swap

theorem push_right {E : ℕ → Word n} (good : ∀ i, (E i).good = true) (c : Circuit n) : ∀ {N i : ℕ} {R : Word n} {s f t : Record} {K : Oper n}, c.calm N = true →
    s.length = N → f.length = N → Run (c.noisy E i).prog (flip s f) t K → Same c s t K R.pauli.op (c.push E i (R, f)) := by
  -- one command, and the error before it
  have one : ∀ {c : Circuit n} {N i : ℕ} {R : Word n} {s f t : Record} {K : Oper n}, c.steps = 1 → (∀ a b, c ≠ .seq a b) → c.calm N = true →
      s.length = N → f.length = N → Run (Circuit.seq (.pauli (E i)) c).prog (flip s f) t K → Same c s t K R.pauli.op (c.step ((E i).mul R, f)) := by
    intro c N i R s f t K o no h l l' r
    cases r with | seq r q =>
    obtain ⟨rfl, rfl⟩ := run_pauli (good i) r
    obtain ⟨t₀, K₀, a, b, e, k⟩ := step_right (R := (E i).mul R) h o no l l' q
    refine ⟨t₀, K₀, a, b, e, .trans ⟨-I, .turn, ?_⟩ k⟩
    rw [Word.pauli_mul, op_mul, mul_smul_comm, smul_mul_assoc, mul_assoc]
  induction c with
  | seq c d hc hd =>
    intro N i R s f t K h l l' r
    simp only [calm, Bool.and_eq_true] at h
    cases r with | seq r q =>
    obtain ⟨t₀, K₀, a, b, rfl, k⟩ := hc (R := R) (f := f) h.1 l l' r
    have m : t₀.length = N + c.size := by rw [c.size_right a, l]
    obtain ⟨t₁, K₁, a', b', rfl, k'⟩ := hd (R := (c.push E i (R, f)).1) h.2 m (b.trans m) q
    refine ⟨t₁, K₁ * K₀, .seq a a', b', rfl, ?_⟩
    rw [mul_assoc]
    refine ((Near.refl _).mul k).trans ?_
    rw [← mul_assoc, ← mul_assoc]
    exact k'.mul (.refl _)
  | _ => intro N i R s f t K h l l' r; exact one rfl (by simp) h l l' r

/-- No result is flipped at the beginning. -/
theorem flip_none (s : Record) : flip s (List.replicate s.length false) = s := by
  induction s with
  | nil => rfl
  | cons a s h => show (a ^^ false) :: flip s (List.replicate s.length false) = _; rw [h, Bool.xor_false]
theorem comm_one (p : Word n) : p.comm .one = true := by rw [← Word.pauli_comm, Word.pauli_one]; simp [Pauli.comm, Pauli.one]

/-! Discarded shots -/
theorem size_kept (c : Circuit n) : c.kept.size = c.size := by
  induction c with
  | seq c d hc hd => simp only [kept, Circuit.size, hc, hd]
  | ite e c d => cases c <;> rfl
  | _ => rfl
theorem steps_kept (c : Circuit n) : c.kept.steps = c.steps := by
  induction c with
  | seq c d hc hd => simp only [kept, steps, hc, hd]
  | ite e c d => cases c <;> rfl
  | _ => rfl
theorem noisy_kept (E : ℕ → Word n) (c : Circuit n) : ∀ i, (c.noisy E i).kept = c.kept.noisy E i := by
  induction c with
  | seq c d hc hd => intro i; simp only [noisy, kept, hc, hd, steps_kept]
  | ite e c d => intro i; cases c <;> rfl
  | _ => intro i; rfl
theorem size_noisy (E : ℕ → Word n) (c : Circuit n) : ∀ i, (c.noisy E i).size = c.size := by
  induction c with
  | seq c d hc hd => intro i; simp only [noisy, Circuit.size, hc, hd]
  | _ => intro i; simp [noisy, Circuit.size, Circuit.pauli]
/-- The errors are no results. -/
theorem size_errors (E : ℕ → Word n) (c : Circuit n) : (c.withErrors E).size = c.size := by
  simp [withErrors, Circuit.size, size_noisy, Circuit.pauli]
theorem discards_noisy (E : ℕ → Word n) (c : Circuit n) : ∀ i N, (c.noisy E i).discards N = c.discards N := by
  induction c with
  | seq c d hc hd => intro i N; simp only [noisy, discards, hc, hd, size_noisy]
  | ite e c d => intro i N; cases c <;> simp [noisy, discards, Circuit.size, Circuit.pauli]
  | _ => intro i N; simp [noisy, discards, Circuit.pauli]

/-- A shot that is kept goes the same way in `c.kept`. -/
theorem run_kept (c : Circuit n) : ∀ {s t K}, Run c.prog s t K → Run c.kept.prog s t K := by
  induction c with
  | seq c d hc hd => intro s t K r; cases r with | seq r q => exact .seq (hc r) (hd q)
  | ite e c d =>
    intro s t K r
    cases c with
    | abort =>
      cases r with
      | yes _ r => cases r with | seq r _ => cases r
      | no w r => exact .no w r
    | _ => exact r
  | _ => intro s t K r; exact r

/-- The sums of the first results are what they were. -/
theorem value_suffix {N m : ℕ} {s t : Record} {K : Oper n} {c : Prog n} (l : s.length = N) (h : m < 2 ^ N) (r : Run c s t K) : value m t = value m s := by
  obtain ⟨u, rfl⟩ := run_more r; exact value_early (l ▸ h) u

theorem discards_low (c : Circuit n) : ∀ {N}, ∀ x ∈ c.discards N, x.2 < 2 ^ (N + c.size) := by
  induction c with
  | seq c d hc hd =>
    intro N x h
    rcases List.mem_append.1 h with h | h
    · exact (hc x h).trans_le (Nat.pow_le_pow_right (by norm_num) (by simp only [Circuit.size]; omega))
    · exact (hd x h).trans_le (Nat.pow_le_pow_right (by norm_num) (by simp only [Circuit.size]; omega))
  | ite e c d =>
    intro N x h
    cases c with
    | abort =>
      obtain ⟨y, _, rfl⟩ := List.mem_map.1 h
      exact (Nat.mod_lt _ (by positivity)).trans_le (Nat.pow_le_pow_right (by norm_num) (by omega))
    | _ => cases h
  | _ => intro N x h; cases h

/-- In a shot that is kept, no condition for a discard is true. -/
theorem run_passes (c : Circuit n) : ∀ {N s t K}, s.length = N → Run c.prog s t K → ∀ x ∈ c.discards N, (x.1 ^^ value x.2 t) = false := by
  induction c with
  | seq c d hc hd =>
    intro N s t K l r x h
    cases r with | seq r q =>
    have m := c.size_right r; rw [l] at m
    rcases List.mem_append.1 h with h | h
    · rw [value_suffix m (discards_low c x h) q]; exact hc l r x h
    · exact hd m q x h
  | ite e c d =>
    intro N s t K l r x h
    cases c with
    | abort =>
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 h
      have hy := Option.mem_toList.1 hy
      have low : y.2 % 2 ^ N < 2 ^ N := Nat.mod_lt _ (by positivity)
      rw [value_suffix l low r, value_low _ l.le, ← linear_right l e hy]
      cases r with
      | yes _ r => cases r with | seq r _ => cases r
      | no w _ => exact w
    | _ => cases h
  | _ => intro N s t K l r x h; cases h

/-- If no condition for a discard is true, then the shot is kept. -/
theorem run_back (c : Circuit n) : ∀ {N s t K}, c.kept.calm N = true → s.length = N → Run c.kept.prog s t K → (∀ x ∈ c.discards N, (x.1 ^^ value x.2 t) = false) →
    Run c.prog s t K := by
  induction c with
  | seq c d hc hd =>
    intro N s t K h l r all
    simp only [kept, calm, Bool.and_eq_true, size_kept] at h
    cases r with | seq r q =>
    have m := c.kept.size_right r; rw [l, size_kept] at m
    refine .seq (hc h.1 l r fun x i => ?_) (hd h.2 m q fun x i => all x (List.mem_append_right _ i))
    rw [← value_suffix m (discards_low c x i) q]; exact all x (List.mem_append_left _ i)
  | ite e c d =>
    intro N s t K h l r all
    cases c with
    | abort =>
      simp only [kept, calm, Bool.and_eq_true, Option.isSome_iff_exists] at h
      obtain ⟨⟨⟨y, hy⟩, _⟩, _⟩ := h
      have a := all (y.1, y.2 % 2 ^ N) (List.mem_map.2 ⟨y, by simp [hy], rfl⟩)
      have low : y.2 % 2 ^ N < 2 ^ N := Nat.mod_lt _ (by positivity)
      rw [value_suffix l low r, value_low _ l.le, ← linear_right l e hy] at a
      cases r with
      | yes w _ => rw [w] at a; cases a
      | no w r => exact .no w r
    | _ => exact r
  | _ => intro N s t K h l r all; exact r

/-- What a run with errors has to do with a run without them, for the whole circuit -/
theorem run_right {c : Circuit n} {s : Record} (h : c.kept.calm s.length = true) {E : ℕ → Word n} (good : ∀ i, (E i).good = true) {t : Record} {K : Oper n}
    (r : Run (c.withErrors E).prog s t K) :
    ∃ t₀ K₀ u, Run c.kept.prog s t₀ K₀ ∧ Phase u ∧ (∀ x ∈ c.discards s.length, (x.1 ^^ value x.2 t₀) = c.flips E s.length .one x.2) ∧
      ∀ (p : Word n) (m : ℕ), ∀ ψ : State n, (p.pauli.sg (value m t ^^ c.flips E s.length p m)).op (K ψ) = u • ((E c.steps).mul (c.kept.push E 0 (.one, List.replicate s.length false)).1).pauli.op ((p.pauli.sg (value m t₀)).op (K₀ ψ)) := by
  cases r with | seq r q =>
  obtain ⟨rfl, rfl⟩ := run_pauli (good _) q
  have kept := run_passes _ rfl r
  rw [discards_noisy] at kept
  have r := run_kept _ r
  rw [noisy_kept, ← flip_none s] at r
  obtain ⟨t₀, K₀, a, b, rfl, u, hu, k⟩ := push_right good c.kept (R := .one) h rfl (by simp) r
  rw [Word.pauli_one, op_one, mul_one] at k
  refine ⟨t₀, K₀, -I * u, a, Phase.turn.mul hu, fun x i => ?_, fun p m ψ => ?_⟩
  · have := kept x i
    rw [value_flip _ b.symm] at this
    simp only [flips, comm_one, Bool.not_true, Bool.xor_false]
    revert this; cases x.1 <;> cases value x.2 t₀ <;> cases value x.2 _ <;> simp
  simp only [flips]
  generalize c.kept.push E 0 (.one, List.replicate s.length false) = x at *
  subst k
  have q := op_comm (p := ((E c.steps).mul x.1).pauli) (q := p.pauli)
  rw [Word.pauli_comm, Word.pauli_mul, op_mul] at q
  rw [value_flip m b.symm, Pauli.op_sg, Pauli.op_sg, Word.pauli_mul, op_mul]
  simp only [LinearMap.smul_apply, Module.End.mul_apply, map_smul]
  generalize value m t₀ = v; generalize value m x.2 = w
  split at q <;> rename_i y <;> have q := congrArg (· (K₀ ψ)) q <;> simp only [Module.End.mul_apply, LinearMap.neg_apply] at q <;> rw [q]
  · rw [y]; cases v <;> cases w <;> simp [smul_smul, mul_comm]
  · rw [Bool.eq_false_iff.2 y]; cases v <;> cases w <;> simp [smul_smul, mul_comm]

theorem signs_moved : ∀ (u v w : Bool) (a b : State n), (if v ^^ w then -1 else 1 : ℂ) • a = (if u then -1 else 1 : ℂ) • b →
    (if u ^^ v then -1 else 1 : ℂ) • a = (if w then -1 else 1 : ℂ) • b := by
  rintro (_ | _) (_ | _) (_ | _) a b h <;> simp only [Bool.xor_false, Bool.xor_true, Bool.not_false, Bool.not_true, Bool.false_eq_true, if_true, if_false, one_smul, neg_smul] at h ⊢ <;>
    first | exact h | exact neg_inj.1 h | (rw [h, neg_neg]) | (rw [← h, neg_neg]) | (rw [h])
end Seen
open Seen

/-- **Fixed Pauli errors change a line by one sign.**  If `(−1)^m·p` afterwards is always the same as `φ` (what stands on the left side, for the state `ψ`), then with the
errors `E` it is the same in every course, except for the sign `c.flips E`, which does not depend on the course, and not on the state. -/
theorem Circuit.seen {c : Circuit n} {s : Record} (h : c.kept.calm s.length = true) {E : ℕ → Word n} (good : ∀ i, (E i).good = true) (pass : c.passes E s.length = true)
    {p : Word n} {m : ℕ} {ψ φ : State n} (line : ∀ t K, Run c.prog s t K → (p.pauli.sg (value m t)).op (K ψ) = K φ) :
    ∀ t K, Run (c.withErrors E).prog s t K → (p.pauli.sg (value m t ^^ c.flips E s.length p m)).op (K ψ) = K φ := by
  intro t K r
  obtain ⟨t₀, K₀, u, a, _, k, e⟩ := run_right h good r
  have all : ∀ x ∈ c.discards s.length, (x.1 ^^ value x.2 t₀) = false := fun x i => by
    rw [k x i]; simpa using List.all_eq_true.1 pass x i
  have none : ∀ χ : State n, K χ = u • ((E c.steps).mul (c.kept.push E 0 (.one, List.replicate s.length false)).1).pauli.op (K₀ χ) := by
    intro χ; have := e .one 0 χ
    simpa [flips, comm_one, value_zero, Pauli.sg, Word.pauli_one, op_one] using this
  rw [e, line _ _ (run_back c h rfl a all), none]

/-- **Other errors discard the shot, in every course**, if the conditions for a discard are detectors: without errors they are never true. -/
theorem Circuit.discarded {c : Circuit n} {s : Record} (h : c.kept.calm s.length = true) {E : ℕ → Word n} (good : ∀ i, (E i).good = true) (pass : c.passes E s.length = false)
    {ψ : State n} (detectors : ∀ x ∈ c.discards s.length, ∀ t K, Run c.kept.prog s t K → K ψ = 0 ∨ (x.1 ^^ value x.2 t) = false) :
    ∀ t K, Run (c.withErrors E).prog s t K → K ψ = 0 := by
  intro t K r
  obtain ⟨t₀, K₀, u, a, _, k, e⟩ := run_right h good r
  obtain ⟨x, i, w⟩ := List.all_eq_false.1 pass
  have z : K₀ ψ = 0 := (detectors x i _ _ a).resolve_right (by rw [k x i]; simpa using w)
  have := e .one 0 ψ
  simpa [flips, comm_one, value_zero, Pauli.sg, Word.pauli_one, op_one, z] using this

/-- **With fixed errors, a line of a specification is the same line with one sign.** -/
theorem Meets.seen {c : Circuit n} {A p : Word n} {m : ℕ} (line : Meets c A (.is p m)) (h : c.kept.calm 0 = true) {E : ℕ → Word n} (good : ∀ i, (E i).good = true)
    (pass : c.passes E 0 = true) : Meets (c.withErrors E) A (.is (p.sg (c.flips E 0 p m)) m) := by
  intro t K r
  refine ⟨_, rfl, LinearMap.ext fun ψ => ?_⟩
  rw [Word.pauli_sg, Pauli.sg_sg, Bool.xor_comm]
  refine Circuit.seen (s := []) h good pass (fun t K r => ?_) t K r
  obtain ⟨b, e, k⟩ := line t K r
  cases e; exact congrArg (· ψ) k

/-- **With fixed errors, a detector has one value.**  `1 ↦ (−1)^m` is a detector for the state `ψ`.  Then the sum `m` of the results is `c.flips E` in every course that can
happen: the length of `K ψ` is the probability of the course. -/
theorem Circuit.detector {c : Circuit n} {s : Record} (h : c.kept.calm s.length = true) {E : ℕ → Word n} (good : ∀ i, (E i).good = true) (pass : c.passes E s.length = true)
    {m : ℕ} {ψ : State n} (line : ∀ t K, Run c.prog s t K → (Word.one.pauli.sg (value m t)).op (K ψ) = K ψ) {t : Record} {K : Oper n}
    (r : Run (c.withErrors E).prog s t K) (happens : K ψ ≠ 0) : value m t = c.flips E s.length .one m := by
  have l := Circuit.seen h good pass line t K r
  rw [Pauli.op_sg, Word.pauli_one, op_one] at l
  cases v : value m t <;> cases w : c.flips E s.length .one m <;> rw [v, w] at l <;> first | rfl | exfalso
  all_goals
    simp only [Bool.xor_true, Bool.xor_false, Bool.not_false, if_true, LinearMap.smul_apply, Module.End.one_apply, neg_smul, one_smul] at l
    have two : (2 : ℂ) • K ψ = 0 := by rw [two_smul]; nth_rewrite 1 [← l]; simp
    exact happens ((smul_eq_zero.1 two).resolve_left two_ne_zero)

/-- **With fixed errors, every line of the specification of a program is true up to one sign**, the same for every course and for every state that goes in.  The sign on the right
side has to be a sum of results, as `x` says.  `u` are the values of the bits that go in: the sign does not depend on them either. -/
theorem Program.Meets.seen {p : Program n} {spec : List (Term × Term)} (h : p.Meets spec) (calm : p.circuit.kept.calm p.known = true) {E : ℕ → Word n}
    (good : ∀ i, (E i).good = true) (pass : p.circuit.passes E p.known = true) {f : Term × Term} (m : f ∈ spec) {x : Bool × ℕ}
    (sum : Circuit.linear (p.known + p.circuit.size) (f.2.cond p.outputs) = some x) {u : Record} (known : u.length = p.known)
    {ψ : State n} (one : ∀ s ∈ checks p.inputs, s.op p.inputs u ψ = ψ) {t : Record} {K : Oper n} (r : Run (p.circuit.withErrors E).prog u t K) :
    f.2.op p.outputs t (K ψ) = (if p.circuit.flips E p.known (f.2.word p.outputs) x.2 then -1 else 1 : ℂ) • K (f.1.op p.inputs u ψ) := by
  have line : ∀ t K, Run p.circuit.prog u t K → ((f.2.word p.outputs).pauli.sg (value x.2 t)).op (K ψ) =
      K ((if x.1 then -1 else 1 : ℂ) • f.1.op p.inputs u ψ) := by
    intro t K r
    have l := (h u known ψ one t K r).2 f m
    rw [Term.word_right, Seen.linear_right (by rw [Circuit.size_right _ r, known]) _ sum, Pauli.op_sg] at l
    rw [map_smul, ← l, Pauli.op_sg]
    cases x.1 <;> cases value x.2 t <;> simp
  have l := Circuit.seen (s := u) (by rw [known]; exact calm) good (by rw [known]; exact pass) line t K r
  have size : t.length = p.known + p.circuit.size := by rw [Circuit.size_right _ r, size_errors, known]
  rw [Term.word_right, Seen.linear_right size _ sum, Pauli.op_sg]
  rw [Pauli.op_sg, map_smul, known] at l
  exact signs_moved _ _ _ _ _ l

/-! ## Several errors

So the signs of a circuit are known if the sign of each single error is known: errors that happen together change the sign that an odd number of them changes. -/
namespace Seen

/-- `T` changes the signs that exactly one of `R` and `R'` changes. -/
abbrev Both (R R' T : Word n) : Prop := ∀ p, T.comm p = (R.comm p == R'.comm p)
theorem Both.mul {R R' T : Word n} (h : Both R R' T) (a b : Word n) : Both (a.mul R) (b.mul R') ((a.mul b).mul T) := fun p => by
  simp only [Word.mul_comm', h p]
  cases a.comm p <;> cases b.comm p <;> cases R.comm p <;> cases R'.comm p <;> rfl
theorem Both.turn {R R' T : Word n} (h : Both R R' T) (p : Word n) (a b : Bool) :
    Both (if a then p.mul R else R) (if b then p.mul R' else R') (if a ^^ b then p.mul T else T) := fun q => by
  cases a <;> cases b <;> simp only [Bool.xor_false, Bool.xor_true, Bool.not_false, Bool.not_true, Bool.false_eq_true, if_true, if_false, Word.mul_comm', h q] <;>
    cases p.comm q <;> cases R.comm q <;> cases R'.comm q <;> rfl

theorem step_mul (c : Circuit n) (one : ∀ a b, c ≠ .seq a b) {R R' T : Word n} {f f' : Record} (l : f.length = f'.length) (h : Both R R' T) :
    (c.step (R, f)).2.length = (c.step (R', f')).2.length ∧ Both (c.step (R, f)).1 (c.step (R', f')).1 (c.step (T, flip f f')).1 ∧
      (c.step (T, flip f f')).2 = flip (c.step (R, f)).2 (c.step (R', f')).2 := by
  have size : (flip f f').length = f.length := by simp [flip, l]
  cases c with
  | seq a b => exact absurd rfl (one a b)
  | skip => exact ⟨l, h, rfl⟩
  | abort => exact ⟨l, h, rfl⟩
  | rot p =>
    refine ⟨l, ?_, rfl⟩
    have k := h.turn p (!p.comm R) (!p.comm R')
    have e : p.comm T = (p.comm R == p.comm R') := by rw [Word.comm_swap, h p, Word.comm_swap R, Word.comm_swap R']
    show Both (if p.comm R then R else p.mul R) (if p.comm R' then R' else p.mul R') (if p.comm T then T else p.mul T)
    rw [e]; revert k; cases p.comm R <;> cases p.comm R' <;> exact id
  | meas p =>
    refine ⟨by show (_ :: f).length = (_ :: f').length; simp [l], h, ?_⟩
    have e : p.comm T = (p.comm R == p.comm R') := by rw [Word.comm_swap, h p, Word.comm_swap R, Word.comm_swap R']
    show (!p.comm T) :: flip f f' = flip ((!p.comm R) :: f) ((!p.comm R') :: f')
    rw [e]; cases p.comm R <;> cases p.comm R' <;> rfl
  | ite e c d =>
    refine ⟨l, ?_, rfl⟩
    show Both (if (Circuit.linear f.length e).elim false fun x => value x.2 f then ((c.product.getD .one).mul (d.product.getD .one)).mul R else R)
      (if (Circuit.linear f'.length e).elim false fun x => value x.2 f' then ((c.product.getD .one).mul (d.product.getD .one)).mul R' else R')
      (if (Circuit.linear (flip f f').length e).elim false fun x => value x.2 (flip f f') then ((c.product.getD .one).mul (d.product.getD .one)).mul T else T)
    rw [size, ← l]
    cases Circuit.linear f.length e with
    | none => exact h
    | some x =>
      have k := h.turn ((c.product.getD .one).mul (d.product.getD .one)) (value x.2 f) (value x.2 f')
      rwa [← value_flip _ l] at k

theorem push_mul (E F : ℕ → Word n) (c : Circuit n) : ∀ {i : ℕ} {R R' T : Word n} {f f' : Record}, f.length = f'.length → Both R R' T →
    (c.push E i (R, f)).2.length = (c.push F i (R', f')).2.length ∧
      Both (c.push E i (R, f)).1 (c.push F i (R', f')).1 (c.push (fun i => (E i).mul (F i)) i (T, flip f f')).1 ∧
      (c.push (fun i => (E i).mul (F i)) i (T, flip f f')).2 = flip (c.push E i (R, f)).2 (c.push F i (R', f')).2 := by
  induction c with
  | seq c d hc hd =>
    intro i R R' T f f' l h
    obtain ⟨a, b, e⟩ := hc (i := i) l h
    have k := hd (i := i + c.steps) a b
    rw [← e] at k
    exact k
  | _ => intro i R R' T f f' l h; exact step_mul _ (by simp) l (h.mul (E i) (F i))
end Seen

/-- **Two sets of errors change a sign if exactly one of them does.** -/
theorem Circuit.flips_mul (c : Circuit n) (E F : ℕ → Word n) (N : ℕ) (p : Word n) (m : ℕ) :
    c.flips (fun i => (E i).mul (F i)) N p m = (c.flips E N p m ^^ c.flips F N p m) := by
  obtain ⟨l, b, e⟩ := push_mul E F c.kept (i := 0) (R := .one) (R' := .one) (T := .one) (f := List.replicate N false) (f' := List.replicate N false) rfl
    (fun q => by rw [Word.comm_one]; rfl)
  have none : Seen.flip (List.replicate N false) (List.replicate N false) = List.replicate N false := by simp [Seen.flip]
  rw [none] at b e
  simp only [flips]
  rw [e, value_flip m l, (b.mul (E c.steps) (F c.steps)) p]
  cases value m _ <;> cases value m _ <;> cases Word.comm _ p <;> cases Word.comm _ p <;> rfl

/-- Without errors no sign changes. -/
theorem Circuit.flips_none (c : Circuit n) (N : ℕ) (p : Word n) (m : ℕ) : c.flips (fun _ => .one) N p m = false := by
  have h := c.flips_mul (fun _ => .one) (fun _ => .one) N p m
  have z : meet (0 : BitVec n) 0 = false := meet_none 0
  have e : (Word.one : Word n).mul .one = .one := by simp only [Word.mul, Word.one, z]; simp
  rw [e] at h
  rw [h, Bool.xor_self]

/-- **The sign for any number of errors is the parity of the signs of the single ones.** -/
theorem Circuit.flips_all (c : Circuit n) (N : ℕ) (p : Word n) (m : ℕ) : ∀ l : List (ℕ → Word n),
    c.flips (l.foldr (fun E F i => (E i).mul (F i)) fun _ => .one) N p m = l.foldr (fun E v => c.flips E N p m ^^ v) false
  | [] => c.flips_none N p m
  | E :: l => by rw [List.foldr_cons, Circuit.flips_mul, Circuit.flips_all c N p m l, List.foldr_cons]

/-! ## Examples -/
namespace Seen.Example
open Circuit LogicalQ.Example
/-- `m ← M(Z(c)) ; a ← |0⟩ ; if m { H(a) } ; if m { H(a) } ; d ← M(Z(a))`.  The two Hadamard gates cancel, so `d` is 0. -/
def twice : Circuit 2 := meas (.Z 0) ;; prepare 1 ;; ite (.sum 1) (H 1) skip ;; ite (.sum 1) (H 1) skip ;; meas (.Z 1)
example : one twice .one (.is .one 0b100) := by decide +kernel
/-- The error `Z(a)` between the two decisions -/
def between (i : ℕ) : Word 2 := if i = 4 then .Z 1 else .one
/-- With this error `d` is `m`, so it has two values. -/
example : one (twice.withErrors between) .one (.is .one 0b101) := by decide +kernel
/-- `calm` refuses this circuit. -/
example : twice.kept.calm 0 = false := by decide +kernel

/-- Teleportation from qubit 0 to qubit 1 -/
def moved : Circuit 2 := LogicalQ.Example.teleport (fix (.sum 0b100) (.X 1))
example : moved.kept.calm 0 = true := by decide +kernel
/-- `Z` on qubit 0 before `X X` is measured: the sign of `X(0) ↦ X(1)` is another one, and that of `Z(0) ↦ Z(1)` is not. -/
def early (i : ℕ) : Word 2 := if i = 2 then .Z 0 else .one
example : moved.flips early 0 (.X 1) 0 = true ∧ moved.flips early 0 (.Z 1) 0 = false := by decide +kernel

/-- `Z Z` of two qubits is measured twice, and the shot is discarded if the results differ. -/
def again : Circuit 2 := meas ZZ ;; meas ZZ ;; discard (.sum 0b11)
example : again.kept.calm 0 = true := by decide +kernel
/-- `X` on qubit 0 before the command `i` -/
def flipped (i j : ℕ) : Word 2 := if j = i then .X 0 else .one
example : again.passes (flipped 0) 0 = true ∧ again.passes (flipped 1) 0 = false ∧ again.passes (flipped 2) 0 = true := by decide +kernel
/-- The error at the beginning is not seen.  `Z Z ↦ Z Z` has another sign then, and `1 ↦ (−1)^m·Z Z` has the same. -/
example : again.flips (flipped 0) 0 ZZ 0 = true ∧ again.flips (flipped 0) 0 ZZ 0b1 = false := by decide +kernel
end Seen.Example
end LogicalQ
