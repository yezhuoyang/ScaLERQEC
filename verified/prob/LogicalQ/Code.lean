import LogicalQ.Term
/-!
# What the specification of a code means

    code Name ⊨ ⟦n, k, d⟧, X̄ = …, Z̄ = …, weight ≤ w, degree ≤ w, CSS ≔ ⟨checks⟩

This page has to be read: each promise has one definition, and `Listed` is the text of a code, part by part as it is written.  `Certificate.lean` has the rules that prove them for a code
that is written down, and `library` proves them for families.

| Promise | Definitions |
|---|---|
| `⟦n, k⟧` with X̄ and Z̄ | `Code.Commute`, `Code.Count`, `Code.Logical` |
| `distance ≥ d` | `Code.AtLeast` |
| `distance ≤ d` | `Code.AtMost` |
| `⟦n, k, d⟧` | all of these: `Code.Is` |
| `weight ≤ w`, `degree ≤ w`, `CSS` | `Code.Weight`, `Code.Degree`, `Code.CSS` |
-/
namespace LogicalQ
variable {n k : ℕ}

/-- On how many qubits is `e` not the identity? -/
def Pauli.weight (e : Pauli n) : ℕ := (Finset.univ.filter fun q => e.x q ≠ 0 ∨ e.z q ≠ 0).card

/-- A stabilizer code: independent checks, and a pair of logical operators for each logical qubit.  `T` has more checks, which are products
of those in `S`. -/
structure Code (n k : ℕ) where
  S : Fin (n - k) → Pauli n
  X : Fin k → Pauli n
  Z : Fin k → Pauli n
  T : List (Pauli n) := []

instance : DecidableEq (Code n k) := fun C D =>
  decidable_of_iff ((∀ i, C.S i = D.S i) ∧ (∀ j, C.X j = D.X j) ∧ (∀ j, C.Z j = D.Z j) ∧ C.T = D.T)
    ⟨fun ⟨s, x, z, t⟩ => by cases C; cases D; congr 1 <;> first | exact t | (funext i; first | exact s i | exact x i | exact z i), by rintro rfl; simp⟩

/-- A Pauli operator written down in full: `i^a`, the X part, the Z part. -/
def Pauli.of (a : ZMod 4) (x z : List (ZMod 2)) : Pauli n := ⟨a, fun q => x.getD q 0, fun q => z.getD q 0⟩

namespace Code
variable (C : Code n k)

/-- All checks. -/
def every : List (Pauli n) := List.ofFn C.S ++ C.T

/-- The checks are observables, and they commute. -/
def Commute : Prop := (∀ i, (C.S i).good) ∧ ∀ i i', (C.S i).comm (C.S i')

/-- There are `n - k` independent checks: for each one there is an error that only this one sees.  The others are products of these. -/
def Count : Prop := k ≤ n ∧ (∀ i, ∃ e : Pauli n, ∀ i', (C.S i').comm e ↔ i' ≠ i) ∧
  ∀ t ∈ C.T, ∃ l : List (Fin (n - k)), t = (l.map C.S).foldr Pauli.mul .one

/-- X̄ and Z̄ are observables that commute with the checks.  Among themselves they are like X and Z of `k` qubits: only X̄ and Z̄ of the same
number anticommute. -/
def Logical : Prop := (∀ j, (C.X j).good ∧ (C.Z j).good) ∧ (∀ i j, (C.S i).comm (C.X j) ∧ (C.S i).comm (C.Z j)) ∧
  ∀ j j', (C.X j).comm (C.X j') ∧ (C.Z j).comm (C.Z j') ∧ ((C.X j).comm (C.Z j') ↔ j ≠ j')

/-- `distance ≥ d`: an error on fewer than `d` qubits that no check sees changes no logical qubit. -/
def AtLeast (d : ℕ) : Prop := ∀ e : Pauli n, e.weight < d → (∀ i, (C.S i).comm e) → ∀ j, (C.X j).comm e ∧ (C.Z j).comm e

/-- `distance ≤ d`: there is an error on at most `d` qubits that no check sees and that changes a logical qubit. -/
def AtMost (d : ℕ) : Prop := ∃ e : Pauli n, e.weight ≤ d ∧ (∀ i, (C.S i).comm e) ∧ ∃ j, ¬((C.X j).comm e ∧ (C.Z j).comm e)

/-- `weight ≤ w`: every check is on at most `w` qubits. -/
def Weight (w : ℕ) : Prop := ∀ s ∈ C.every, s.weight ≤ w

/-- `degree ≤ w`: every qubit is in at most `w` checks. -/
def Degree (w : ℕ) : Prop := ∀ q : Fin n, C.every.countP (fun s => s.x q ≠ 0 ∨ s.z q ≠ 0) ≤ w

/-- `CSS`: every check has only X or only Z. -/
def CSS : Prop := ∀ s ∈ C.every, s.z = 0 ∨ s.x = 0

/-- `C ⊨ ⟦n, k, d⟧` -/
structure Is (C : Code n k) (d : ℕ) : Prop where
  commute : C.Commute
  count : C.Count
  logical : C.Logical
  lower : C.AtLeast d
  upper : C.AtMost d

end Code

/-- A promise in the specification of a code -/
inductive Promise
  /-- `⟦n, k⟧`, with X̄ and Z̄ -/
  | size
  | atLeast (d : ℕ)
  | atMost (d : ℕ)
  | weight (w : ℕ)
  | degree (w : ℕ)
  | css
/-- **What each promise means.** -/
def Code.Has (C : Code n k) : Promise → Prop
  | .size => C.Commute ∧ C.Count ∧ C.Logical
  | .atLeast d => C.AtLeast d
  | .atMost d => C.AtMost d
  | .weight w => C.Weight w
  | .degree w => C.Degree w
  | .css => C.CSS

/-! ## A code that is written down -/

/-- Checks and logical operators as words. -/
structure Sheet (n k : ℕ) where
  S : List (Word n)
  X : List (Word n)
  Z : List (Word n)
  T : List (Word n) := []
deriving DecidableEq

/-- The code that a sheet stands for. -/
def Sheet.code (c : Sheet n k) : Code n k where
  S i := (c.S.getD i ⟨0, 0, 0⟩).pauli
  X j := (c.X.getD j ⟨0, 0, 0⟩).pauli
  Z j := (c.Z.getD j ⟨0, 0, 0⟩).pauli
  T := c.T.map Word.pauli

/-- The operators of a code as they are written: the checks, X̄ and Z̄.  A term can be `XZZXI` or `X[0]·Z[3]`. -/
structure Listed where
  S : List Term
  X : List Term
  Z : List Term
namespace Listed
/-- The qubits of a code have no names, only numbers. -/
def ports (n : ℕ) : List (Port n) := [{ name := "", qubits := List.finRange n }]

/-- The operators, multiplied out. -/
def words (c : Listed) (n : ℕ) : List (List (Word n)) := [c.S, c.X, c.Z].map (·.map (·.plain (ports n)))
end Listed
/-- The same for the code of a block in a program. -/
def Rows.words (c : Rows) : List (List (Word c.k)) := [c.S, c.X, c.Z]

/-- The code with these checks, X̄ and Z̄.  `free` are the numbers of `n - k` checks that are independent.  Each of the others is in `T`, so none
is forgotten. -/
def Sheet.of {n : ℕ} (words : List (List (Word n))) (k : ℕ) (free : List ℕ) : Sheet n k :=
  let free := free.take (n - k)
  let checks := words.getD 0 []
  { S := free.map fun i => checks.getD i ⟨0, 0, 0⟩
    X := words.getD 1 []
    Z := words.getD 2 []
    T := (checks.zipIdx.filter fun x => x.2 ∉ free).map (·.1) }

/-! ## The same, computed quickly

Nobody has to read this part: it is only for proofs. -/

namespace Sheet
/-- Whether these are the same words: numbers are compared, not bits. -/
def same : List (Word n) → List (Word n) → Bool
  | [], [] => true
  | p :: l, q :: r => p.a.val.beq q.a.val && p.x.toNat.beq q.x.toNat && p.z.toNat.beq q.z.toNat && same l r
  | _, _ => false
theorem same_right : ∀ {l r : List (Word n)}, same l r = true → l = r
  | [], [], _ => rfl
  | p :: l, q :: r, h => by
    simp only [same, Bool.and_eq_true] at h
    obtain ⟨⟨⟨a, x⟩, z⟩, t⟩ := h
    have a := ZMod.val_injective 4 (Nat.eq_of_beq_eq_true a)
    have x := BitVec.eq_of_toNat_eq (Nat.eq_of_beq_eq_true x)
    have z := BitVec.eq_of_toNat_eq (Nat.eq_of_beq_eq_true z)
    rw [same_right t]; cases p; cases q; simp_all
  | [], _ :: _, h => by simp [same] at h
  | _ :: _, [], h => by simp [same] at h

/-- The checks with the numbers `free`, and the others, in one turn.  `i` is the number of the first check, and the numbers go up. -/
def split : List (Word n) → ℕ → List ℕ → List (Word n) × List (Word n)
  | [], _, _ => ([], [])
  | l, _, [] => ([], l)
  | p :: l, i, f :: free => match i.beq f with
    | true => let r := split l (i + 1) free; (p :: r.1, r.2)
    | false => let r := split l (i + 1) (f :: free); (r.1, p :: r.2)
/-- Whether the numbers go up, from `i` on, and end before `m`. -/
def up (m : ℕ) : ℕ → List ℕ → Bool
  | _, [] => true
  | i, f :: free => i.ble f && f.blt m && up m (f + 1) free

theorem up_right (m : ℕ) : ∀ {i : ℕ} {free : List ℕ}, up m i free = true → ∀ f ∈ free, i ≤ f ∧ f < m
  | i, g :: free, h, f, w => by
    simp only [up, Bool.and_eq_true, Nat.blt_eq] at h
    have a := Nat.le_of_ble_eq_true h.1.1
    rcases List.mem_cons.1 w with rfl | w
    · exact ⟨a, h.1.2⟩
    · have := up_right m h.2 f w; omega
theorem up_more (m : ℕ) {i : ℕ} {f : ℕ} {free : List ℕ} (h : up m i (f :: free) = true) (ne : i ≠ f) : up m (i + 1) (f :: free) = true := by
  simp only [up, Bool.and_eq_true] at h ⊢
  have a := Nat.le_of_ble_eq_true h.1.1
  exact ⟨⟨Nat.ble_eq_true_of_le (by omega), h.1.2⟩, h.2⟩

theorem split_right : ∀ {l : List (Word n)} {i : ℕ} {free : List ℕ}, up (i + l.length) i free = true →
    split l i free = (free.map fun j => l.getD (j - i) ⟨0, 0, 0⟩, ((l.zipIdx i).filter fun x => x.2 ∉ free).map (·.1))
  | [], i, [], _ => rfl
  | [], i, f :: free, h => absurd (up_right _ h f (by simp)) (by simp)
  | p :: l, i, [], _ => by
    have e : split (p :: l) i [] = ([], p :: l) := rfl
    rw [e]; simp
  | p :: l, i, f :: free, h => by
    have len : i + (p :: l).length = i + 1 + l.length := by simp; omega
    rw [len] at h
    by_cases e : i = f
    · subst e
      have u : up (i + 1 + l.length) (i + 1) free = true := by simp only [up, Bool.and_eq_true] at h; exact h.2
      have later := up_right _ u
      have s : split (p :: l) i (i :: free) = (p :: (split l (i + 1) free).1, (split l (i + 1) free).2) := by
        rw [split]; rw [show i.beq i = true from Nat.beq_refl i]
      rw [s, split_right u]
      refine Prod.ext ?_ ?_
      · simp only [List.map_cons, Nat.sub_self, List.getD_cons_zero, List.cons.injEq, true_and]
        refine List.map_congr_left fun j w => ?_
        have := later j w
        rw [show j - i = (j - (i + 1)) + 1 by omega, List.getD_cons_succ]
      · simp only [List.zipIdx_cons, List.mem_cons, not_or]
        rw [List.filter_cons_of_neg (by simp)]
        congr 1
        refine List.filter_congr fun x w => ?_
        have := List.le_snd_of_mem_zipIdx w
        have : x.2 ≠ i := by omega
        simp [this]
    · have u := up_more _ h e
      have later := up_right _ u
      have s : split (p :: l) i (f :: free) = ((split l (i + 1) (f :: free)).1, p :: (split l (i + 1) (f :: free)).2) := by
        rw [split]; rw [show i.beq f = false from Bool.eq_false_iff.2 fun w => e (Nat.eq_of_beq_eq_true w)]
      rw [s, split_right u]
      have no : i ∉ f :: free := fun w => by have := later i w; omega
      refine Prod.ext ?_ ?_
      · dsimp only; refine List.map_congr_left (l := f :: free) fun j w => ?_
        have := later j w
        show l.getD (j - (i + 1)) _ = _
        rw [show j - i = (j - (i + 1)) + 1 by omega, List.getD_cons_succ]
      · rw [List.zipIdx_cons, List.filter_cons_of_pos (by simpa using no)]; rfl

/-- Whether `Sheet.of rows k free` is this sheet. -/
def fits (rows : List (List (Word n))) (k : ℕ) (free : List ℕ) (c : Sheet n k) : Bool :=
  let l := rows.getD 0 []
  let r := split l 0 free
  up l.length 0 free && free.length.ble (n - k) && same r.1 c.S && same r.2 c.T && same (rows.getD 1 []) c.X && same (rows.getD 2 []) c.Z
theorem fits_right {rows : List (List (Word n))} {free : List ℕ} {c : Sheet n k} (h : fits rows k free c = true) : Sheet.of rows k free = c := by
  simp only [fits, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨u, s⟩, S⟩, T⟩, X⟩, Z⟩ := h
  have e := split_right (i := 0) (free := free) (by rw [Nat.zero_add]; exact u)
  have S := same_right S; have T := same_right T
  rw [e] at S T
  have t := List.take_of_length_le (Nat.le_of_ble_eq_true s)
  cases c
  simp only [Sheet.of, t, Sheet.mk.injEq]
  exact ⟨by simpa using S, same_right X, same_right Z, by simpa using T⟩

/-- Whether two sheets are the same. -/
def equal (c d : Sheet n k) : Bool := same c.S d.S && same c.X d.X && same c.Z d.Z && same c.T d.T
theorem equal_right {c d : Sheet n k} (h : equal c d = true) : c = d := by
  simp only [equal, Bool.and_eq_true] at h
  obtain ⟨⟨⟨S, X⟩, Z⟩, T⟩ := h
  have S := same_right S; have X := same_right X; have Z := same_right Z; have T := same_right T
  cases c; cases d; simp_all
end Sheet
namespace Rows
/-- Whether these are the three lists of operators of a text. -/
def equal (given : List (List (Word n))) (S X Z : List (Word n)) : Bool := match given with
  | [S', X', Z'] => Sheet.same S' S && Sheet.same X' X && Sheet.same Z' Z
  | _ => false
theorem right (c : Rows) {given : List (List (Word c.k))} (h : equal given c.S c.X c.Z = true) : given = c.words := by
  unfold equal at h; split at h
  · simp only [Bool.and_eq_true] at h; obtain ⟨⟨a, b⟩, c⟩ := h
    rw [Sheet.same_right a, Sheet.same_right b, Sheet.same_right c]; rfl
  · cases h
end Rows
/-- The code of a text is the code of this sheet. -/
theorem Sheet.of_right {n k : ℕ} {given rows : List (List (Word n))} {free : List ℕ} {c : Sheet n k} (h : given = rows) (e : Sheet.fits rows k free c = true) :
    (Sheet.of given k free).code = c.code := by rw [h, Sheet.fits_right e]
end LogicalQ
