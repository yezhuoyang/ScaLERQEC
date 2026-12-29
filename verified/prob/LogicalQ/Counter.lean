import LogicalQ.Derivation
/-!
# A program that counts

    rounds ← 0;  a;  rounds ← rounds + 1;  if e: { b; rounds ← rounds + 1 }

The counter is a whole number, and it is no result: nothing in the program depends on it.  So a program with a counter is a circuit, `Counted.plain`, and one more number for
each of its runs.  The triples are about the circuit.

The first part has to be read.
-/
namespace LogicalQ
variable {n : ℕ}

/-- A circuit with a counter that begins with 0. -/
inductive Counted (n : ℕ)
  | run (c : Circuit n)
  /-- `rounds ← rounds + k` -/
  | add (k : ℕ)
  | seq (a b : Counted n)
  | ite (e : Cond) (a b : Counted n)

namespace Counted

/-- The circuit without the counter -/
def plain : Counted n → Circuit n
  | run c => c
  | add _ => .skip
  | seq a b => .seq a.plain b.plain
  | ite e a b => .ite e a.plain b.plain

/-- `Ran c s t K k`: the program, started with the results `s`, can end with the results `t`; then it has done `K` to the state, and the counter has `k` more. -/
inductive Ran : Counted n → Record → Record → Oper n → ℕ → Prop
  | run {c s t K} : Run c.prog s t K → Ran (.run c) s t K 0
  | add {k s} : Ran (.add k) s s 1 k
  | seq {a b s t u K L i j} : Ran a s t K i → Ran b t u L j → Ran (.seq a b) s u (L * K) (i + j)
  | yes {e a b s t u K L k} : e.at s = true → Ran a s t K k → Run (Circuit.pad (b.plain.size - a.plain.size)) t u L → Ran (.ite e a b) s u (L * K) k
  | no {e a b s t u K L k} : e.at s = false → Ran b s t K k → Run (Circuit.pad (a.plain.size - b.plain.size)) t u L → Ran (.ite e a b) s u (L * K) k

/-- The smallest and the largest number that the counter can have at the end -/
def least : Counted n → ℕ
  | run _ => 0
  | add k => k
  | seq a b => a.least + b.least
  | ite _ a b => min a.least b.least
def most : Counted n → ℕ
  | run _ => 0
  | add k => k
  | seq a b => a.most + b.most
  | ite _ a b => max a.most b.most

/-! ## Why this is right -/

/-- A run of the program with the counter is a run of the circuit. -/
theorem Ran.plain {c : Counted n} {s t : Record} {K : Oper n} {k : ℕ} (h : c.Ran s t K k) : Run c.plain.prog s t K := by
  induction h with
  | run h => exact h
  | add => exact .skip
  | seq _ _ h h' => exact .seq h h'
  | yes e _ p h => exact .yes e (.seq h p)
  | no e _ p h => exact .no e (.seq h p)

/-- Each run of the circuit is a run of the program with the counter. -/
theorem ran (c : Counted n) : ∀ {s t : Record} {K : Oper n}, Run c.plain.prog s t K → ∃ k, c.Ran s t K k := by
  induction c with
  | run c => exact fun h => ⟨0, .run h⟩
  | add k => intro s t K h; cases h; exact ⟨k, .add⟩
  | seq a b ha hb =>
    intro s t K h
    cases h with
    | seq h h' =>
      obtain ⟨i, h⟩ := ha h
      obtain ⟨j, h'⟩ := hb h'
      exact ⟨_, .seq h h'⟩
  | ite e a b ha hb =>
    intro s t K h
    cases h with
    | yes e h =>
      cases h with
      | seq h p => obtain ⟨k, h⟩ := ha h; exact ⟨k, .yes e h p⟩
    | no e h =>
      cases h with
      | seq h p => obtain ⟨k, h⟩ := hb h; exact ⟨k, .no e h p⟩

/-- **`least ≤ rounds ≤ most`** at the end of each run -/
theorem Ran.between {c : Counted n} {s t : Record} {K : Oper n} {k : ℕ} (h : c.Ran s t K k) : c.least ≤ k ∧ k ≤ c.most := by
  induction h with
  | run _ => exact ⟨le_rfl, le_rfl⟩
  | add => exact ⟨le_rfl, le_rfl⟩
  | seq _ _ h h' => exact ⟨Nat.add_le_add h.1 h'.1, Nat.add_le_add h.2 h'.2⟩
  | yes _ _ _ h => exact ⟨(min_le_left _ _).trans h.1, h.2.trans (le_max_left _ _)⟩
  | no _ _ _ h => exact ⟨(min_le_right _ _).trans h.1, h.2.trans (le_max_right _ _)⟩

/-- The line `low ≤ rounds ≤ high` of a specification -/
def Between (c : Counted n) (low high : ℕ) : Prop := ∀ {s t : Record} {K : Oper n} {k : ℕ}, c.Ran s t K k → low ≤ k ∧ k ≤ high

theorem between {c : Counted n} {low high : ℕ} (h : low ≤ c.least ∧ c.most ≤ high) : c.Between low high := fun r => ⟨h.1.trans r.between.1, r.between.2.trans h.2⟩

/-- The value of the counter, from the results at the end -/
def counter : Counted n → Record → ℕ
  | run _, _ => 0
  | add k, _ => k
  | seq a b, t => a.counter (t.drop b.plain.size) + b.counter t
  | ite e a b, t => if e.at (t.drop (max a.plain.size b.plain.size)) then a.counter (t.drop (b.plain.size - a.plain.size)) else b.counter (t.drop (a.plain.size - b.plain.size))

private theorem run_drop {p : Prog n} {s t : Record} {K : Oper n} {m : ℕ} (r : Run p s t K) (h : t.length = s.length + m) : t.drop m = s := by
  obtain ⟨u, rfl⟩ := run_more r
  rw [List.length_append] at h
  exact List.drop_left' (by omega)

/-- **The results say what the counter is**, so it can stand in an assertion about the results. -/
theorem Ran.counter {c : Counted n} {s t : Record} {K : Oper n} {k : ℕ} (h : c.Ran s t K k) : k = c.counter t := by
  induction h with
  | run _ => rfl
  | add => rfl
  | seq _ h' i j => rw [Counted.counter, run_drop h'.plain (Circuit.size_right _ h'.plain), ← i, ← j]
  | @yes e a b s t u K L k y h p i =>
    have l := (Circuit.pad_right _ rfl p).1
    have l' := Circuit.size_right _ h.plain
    have r : Run (.seq a.plain.prog (Circuit.pad (b.plain.size - a.plain.size))) s u (L * K) := .seq h.plain p
    rw [Counted.counter, run_drop r (by omega), if_pos y, run_drop p l, ← i]
  | @no e a b s t u K L k y h p i =>
    have l := (Circuit.pad_right _ rfl p).1
    have l' := Circuit.size_right _ h.plain
    have r : Run (.seq b.plain.prog (Circuit.pad (a.plain.size - b.plain.size))) s u (L * K) := .seq h.plain p
    rw [Counted.counter, run_drop r (by omega), if_neg (by simp [y]), run_drop p l, ← i]

end Counted
end LogicalQ
