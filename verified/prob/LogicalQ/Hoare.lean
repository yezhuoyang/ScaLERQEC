import LogicalQ.Loop
import LogicalQ.Matrices
/-!
# The rules, as people write them

**`{ A } c { B }`**: in every course of events of `c`, measuring `B` afterwards is the same as measuring `A` before.  Each rule of a printed
proof is a theorem here.  `Derivation.triple` says that the lines of a proof, which the checker reads, are such triples.

| Rule | Theorem |
|---|---|
| H-init, H-meas, H-pauli, H-gate, H-abort, H-skip | `Triple.init`, `.meas`, `.pauli`, `.gate`, `.abort`, `.skip` |
| H-seq, H-if, H-weaken | `Triple.seq`, `.ite`, `.weaken` |
| H-cases, H-never | `Triple.cases`, `.never`; with the checks of blocks `H_cases`, `H_never` in `Block.lean` |
| H-rec | `Triple.again`; for a program as it is written `H_rec` in `Loop.lean` |
| H-repeat | `Triple.repeat` in `Repeat.lean`; for a program with a specification `Program.Meets.repeat` |
| H-loop | `Circuit.times_right` in `Repeat.lean`; for a memory experiment `Memory.meets` in `Memory.lean` |
-/
namespace LogicalQ
variable {n N : ℕ}
open Circuit

/-- **`{ A } c { B }`**, if there are `N` results before -/
def Triple (N : ℕ) (A : Assertion n) (c : Circuit n) (B : Assertion n) : Prop :=
  ∀ s t K, s.length = N → Run c.prog s t K → Right (A.at s) (B.at t) K

/-- For two operators with their signs, this is the equation `B · K = K · A`. -/
theorem Triple.word {a b : Word n} {i j : ℕ} {c : Circuit n} : Triple N (.is a i) c (.is b j) ↔
    ∀ s t K, s.length = N → Run c.prog s t K → (b.pauli.sg (value j t)).op * K = K * (a.pauli.sg (value i s)).op := by
  refine ⟨fun h s t K l r => ?_, fun h s t K l r => .inr (.inr ⟨_, rfl, h s t K l r⟩)⟩
  rcases h s t K l r with rfl | h | ⟨_, e, k⟩
  · simp
  · cases h
  · cases e; exact k

/-- The lines of a proof, if the checker accepts them -/
theorem Derivation.triple (d : Derivation n) {B : Assertion n} (h : d.ok N B = true) : Triple N (d.first B) d.circuit B :=
  fun _ _ _ l r => d.right h l r

theorem Circuit.Right.refl (w : Want n) : Right w w 1 := by right; cases w <;> simp [Claim]

/-- **H-seq** -/
theorem Triple.seq {A B C : Assertion n} {c d : Circuit n} (h : Triple N A c B) (k : Triple (N + c.size) B d C) :
    Triple N A (.seq c d) C := by
  intro s t K l r
  cases r with | seq r q => exact (h _ _ _ l r).trans (k _ _ _ (by rw [size_right c r, l]) q)

section Algebra
variable {R : Type*} [Ring R] {a p K : R}
theorem to_right (c : p * a = -(a * p)) : a * p = p * -a ∧ -a * p = p * a := by rw [mul_neg, neg_mul, c, neg_neg]; exact ⟨rfl, rfl⟩
theorem vanish [Algebra ℂ R] (h : -1 * K = K * 1) : K = 0 := by
  have two : (2 : ℂ) • K = 0 := by rw [two_smul]; nth_rewrite 1 [← mul_one K, ← h]; simp
  exact (smul_eq_zero.1 two).resolve_left two_ne_zero
end Algebra
theorem anti {p a : Pauli n} (h : ¬p.comm a = true) (b : Bool) : (a.sg b).op * p.op = p.op * (a.sg !b).op := by
  have c := op_comm (p := p) (q := a); rw [if_neg h] at c
  cases b <;> simp only [Pauli.sg, Bool.not_true, Bool.not_false, if_true, Bool.false_eq_true, if_false, op_neg]
  exacts [(to_right c).1, (to_right c).2]

/-! ## Commands -/

/-- **H-skip** -/
theorem Triple.skip {A : Assertion n} : Triple N A .skip A := by rintro _ _ _ _ ⟨⟩; exact .refl _
/-- **H-abort**: a discarded shot is no course of events. -/
theorem Triple.abort {A B : Assertion n} : Triple N A .abort B := by rintro _ _ _ _ ⟨⟩

/-- **H-gate**: `U A = B U`, where `U` is the matrix of the gate -/
theorem Triple.gate {a b : Word n} {m : ℕ} {c : Circuit n} {U : Oper n} (g : c.Is U) (h : b.pauli.op * U = U * a.pauli.op) :
    Triple N (.is a m) c (.is b m) := by
  rw [word]; intro s t K _ r
  obtain ⟨z, -, k⟩ := g; obtain ⟨rfl, rfl⟩ := (k s t K).1 r
  simp only [Pauli.op_sg, smul_mul_smul_comm, h]; rw [mul_comm]

/-- The new result does not change a sum of earlier ones. -/
theorem value_old {m : ℕ} {s : Record} (h : m < 2 ^ s.length) (v : Bool) : value m (v :: s) = value m s := by
  rw [value, Nat.testBit_lt_two_pow h]; simp
theorem value_new {m : ℕ} {s : Record} (h : m < 2 ^ s.length) (v : Bool) : value (m ^^^ 2 ^ s.length) (v :: s) = (value m s ^^ v) := by
  have := value_low (N := s.length) (2 ^ s.length) (s := s) le_rfl
  rw [Nat.mod_self, value_zero] at this
  rw [value_xor, value_old h, value, ← this]; simp

/-- **H-meas**: `P` is measured, and it commutes with `A`.  Then `A` stays, and `P = (-1)^r` with the new result `r`, so `P A` is there
with this sign, too. -/
theorem Triple.meas {a p : Word n} {m : ℕ} (g : p.good = true) (h : p.comm a = true) (l : m < 2 ^ N) :
    Triple N (.is a m) (.meas p) (.is a m) ∧ Triple N (.is a m) (.meas p) (.is (p.mul a) (m ^^^ 2 ^ N)) := by
  constructor <;> intro s t K e r <;> subst e <;> cases r with | meas v => ?_
  · exact .inr (seen_right g (.inr ⟨a, a, value m s, by simp [Assertion.seen, h], rfl, by rw [Assertion.at, value_old l]⟩) (.meas (s := s) v))
  · refine .inr (seen_right g (.inr ⟨a, (p.mul a).sg v, value m s, by simp [Assertion.seen, h], rfl, ?_⟩) (.meas (s := s) v))
    rw [Assertion.at, value_new l, Word.pauli_sg, Pauli.sg_sg, Bool.xor_comm]

/-- **H-pauli**: `P^e` changes the sign of an operator that anticommutes with `P`, if the sum `e` is 1. -/
theorem Triple.pauli {a p : Word n} {m j : ℕ} {e : Cond} (g : p.good = true) (k : ∀ s : Record, s.length = N → e.at s = value j s) :
    Triple N (.is a (if p.comm a then m else m ^^^ j)) (fix e p) (.is a m) := by
  rw [word]; intro s t K l r
  obtain ⟨rfl, rfl⟩ := (fix_is e g s t K).1 r
  rw [k _ l]
  by_cases v : value j t = true
  · rw [if_pos v]; simp only [mul_smul_comm, smul_mul_assoc]; congr 1
    by_cases x : p.comm a = true
    · have c := op_comm (p := p.pauli) (q := a.pauli.sg (value m t)); rw [Pauli.comm_sg, Word.pauli_comm, if_pos x] at c
      rw [if_pos x, c]
    · rw [if_neg x, value_xor, v, Bool.xor_true]; exact anti (by rwa [Word.pauli_comm]) _
  · rw [if_neg v, mul_one, one_mul]; split
    · rfl
    · rw [value_xor, Eq.mp (Bool.not_eq_true _) v, Bool.xor_false]

/-- **H-init**: `A` does not touch the qubit `q`.  Then `A` stays, and `Z(q) = 1`, so `Z(q) A` is there, too. -/
theorem Triple.init {a : Word n} {m q : ℕ} (h : q < n) (x : (Word.X q h).comm a = true) (z : (Word.Z q h).comm a = true) (l : m < 2 ^ N) :
    Triple N (.is a m) (prepare q h) (.is a m) ∧ Triple N (.is a m) (prepare q h) (.is ((Word.Z q h).mul a) m) := by
  have good : ∀ p ∈ [Word.X q h, Word.Z q h], p.good = true := by
    simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
    constructor <;> rw [← Word.pauli_good, Pauli.good, decide_eq_true_iff] <;>
      simp [Word.X, Word.Z, Word.pauli, Pauli.mul, Pauli.one, bits_zero, twice] <;> exact funext fun _ => CharTwo.add_self_eq_zero _
  have flip : ¬(Word.X q h).comm ((Word.Z q h).mul a) = true := by
    rw [← Word.pauli_comm, Pauli.comm, decide_eq_true_iff] at x ⊢; rw [Word.pauli_mul]
    simp [Word.X, Word.Z, Word.pauli, Pauli.mul, bits_twoPow q h, bits_zero] at x ⊢
    simp [← x]
  have k : ∀ s : Record, s.length = N + 1 → (Cond.back 0).at s = value (2 ^ N) s := by
    intro s l; have := value_back s 0 (by omega); rw [l] at this; simpa [Cond.at] using this.symm
  have one := Triple.meas (good (.Z q h) (by simp)) z l
  have two (b : Word n) : Triple (N + 1) (.is b _) (fix (.back 0) (.X q h)) (.is b m) := Triple.pauli (good (.X q h) (by simp)) k
  have a' := two a; have b' := two ((Word.Z q h).mul a)
  rw [if_pos x] at a'; rw [if_neg flip] at b'
  exact ⟨one.1.seq a', one.2.seq b'⟩

/-! ## Several commands -/

/-- **H-if**: one proof for each branch.  Both have as many results. -/
theorem Triple.ite {A A' B : Assertion n} {e : Cond} {c d : Circuit n} (l : c.size = d.size) (h : Triple N A c B) (k : Triple N A' d B) :
    Triple N (.branch N e A A') (.ite e c d) B := by
  intro s t K l' r; rw [Assertion.at_branch _ l']
  cases r with
  | yes x r => rw [if_pos x]; cases r with | seq r q => rw [l, Nat.sub_self] at q; cases q; rw [one_mul]; exact h _ _ _ l' r
  | no x r => rw [if_neg (by simp [x])]; cases r with | seq r q => rw [l, Nat.sub_self] at q; cases q; rw [one_mul]; exact k _ _ _ l' r

/-- **H-weaken**: `A'` follows from `A`, and `B` from `B'`.  To follow is to be the same without doing anything. -/
theorem Triple.weaken {A A' B B' : Assertion n} {c : Circuit n} (h : Triple N A .skip A') (k : Triple N A' c B')
    (h' : Triple (N + c.size) B' .skip B) : Triple N A c B := by
  intro s t K l r
  have := ((h s s 1 l .skip).trans (k s t K l r)).trans (h' t t 1 (by rw [size_right c r, l]) .skip)
  simpa using this

/-- **H-cases**: one proof for the results with the sum 1, and one for all others -/
theorem Triple.cases {A B : Assertion n} {c : Circuit n} (m : ℕ) (yes : Triple N A c (.cases m B .any)) (no : Triple N A c (.cases m .any B)) :
    Triple N A c B := by
  intro s t K l r
  have y := yes s t K l r; have n := no s t K l r
  cases e : value m t <;> simp_all [Assertion.at]

/-- **H-never**: the sum `m` is always 0.  So nothing has to be proved for the results with the sum 1. -/
theorem Triple.never {A B : Assertion n} {c : Circuit n} {m : ℕ} (h : Triple N (.is .one 0) c (.is .one m)) :
    Triple N A c (.cases m B .any) := by
  intro s t K l r
  cases e : value m t
  · simp only [Assertion.at, e]; exact .inr (claim_any _ _)
  · left
    have := (word.1 h) s t K l r
    simp only [e, value_zero, Pauli.sg, Word.pauli_one, op_neg, op_one, if_true, Bool.false_eq_true, if_false] at this
    exact vanish this

/-- **H-rec**: a program that calls itself, for every number: the last turn, and one turn, if the specification is right for the call -/
theorem Triple.again {A B : Assertion n} {f : ℕ → Circuit n} (zero : ∀ N, Triple N A (f 0) B)
    (more : ∀ k, (∀ N, Triple N A (f k) B) → ∀ N, Triple N A (f (k + 1)) B) : ∀ k N, Triple N A (f k) B
  | 0 => zero
  | k + 1 => more k (Triple.again zero more k)

end LogicalQ
