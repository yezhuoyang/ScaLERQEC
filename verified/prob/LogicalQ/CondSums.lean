import LogicalQ.Block
/-!
# An XOR of results in an `if` is one sum

The text of a program says `if a[0] ⊕ b[0] ∨ …`, result by result.  Backwards through the program, each result would double the assertion, and an XOR of eight results is 256 cases.  As one sum
(`Cond.sum`) it is two cases.  Here each XOR in a condition becomes one sum, and the program stays the same (`Circuit.run_sums`).

In a file with this import, `H_lines` and `H_short` are the rules below.  They say the same as those in `Block.lean`, and only the calculation of the kernel is another one.
-/
namespace LogicalQ
variable {n : ℕ}

/-- The results of an XOR as one number, if there are `N` results -/
def Cond.asSum (N : ℕ) : Cond → Option ℕ
  | .sum m => some m
  | .back k => some (if k < N then 2 ^ (N - 1 - k) else 0)
  | .xor e f => match e.asSum N, f.asSum N with
    | some a, some b => some (a ^^^ b)
    | _, _ => none
  | _ => none
theorem Cond.asSum_at {s : Record} {e : Cond} : ∀ {m : ℕ}, e.asSum s.length = some m → value m s = e.at s := by
  induction e with
  | sum k => intro m h; obtain rfl := Option.some.inj h; rfl
  | back k =>
    intro m h
    obtain rfl := Option.some.inj h
    split_ifs with h
    · exact value_back s k h
    · rw [value_zero, Cond.at, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl
  | xor e f he hf =>
    intro m h
    unfold asSum at h
    split at h
    · rename_i a b ha hb
      obtain rfl := Option.some.inj h
      rw [value_xor, he ha, hf hb]; rfl
    · cases h
  | _ => intro m h; cases h

/-- The same condition, where each XOR of several results is one sum -/
def Cond.sums (N : ℕ) : Cond → Cond
  | .not e => .not (e.sums N)
  | .and e f => .and (e.sums N) (f.sums N)
  | .or e f => .or (e.sums N) (f.sums N)
  | .xor e f => match (Cond.xor e f).asSum N with
    | some m => .sum m
    | none => .xor (e.sums N) (f.sums N)
  | e => e
theorem Cond.sums_at (s : Record) (e : Cond) : (e.sums s.length).at s = e.at s := by
  induction e with
  | xor e f he hf =>
    unfold sums
    split
    · rename_i m h; exact asSum_at h
    · simp only [Cond.at, he, hf]
  | _ => simp_all [sums, Cond.at]

namespace Circuit
/-- The same circuit after `N` results, with these conditions -/
def sums : ℕ → Circuit n → Circuit n
  | N, seq c d => seq (c.sums N) (d.sums (N + c.size))
  | N, ite e c d => ite (e.sums N) (c.sums N) (d.sums N)
  | _, c => c
theorem sums_size (c : Circuit n) : ∀ N, (c.sums N).size = c.size := by
  induction c with
  | seq c d hc hd => intro N; simp only [sums, size, hc, hd]
  | ite e c d hc hd => intro N; simp only [sums, size, hc, hd]
  | _ => intro N; rfl
/-- **It is the same program.** -/
theorem run_sums (c : Circuit n) : ∀ {s t : Record} {K}, Run c.prog s t K → Run (c.sums s.length).prog s t K := by
  induction c with
  | seq c d hc hd =>
    intro s t K r
    cases r with | seq r q =>
    exact .seq (hc r) (by have := hd q; rwa [size_right c r] at this)
  | ite e c d hc hd =>
    intro s t K r
    simp only [sums, prog, sums_size] at r ⊢
    cases r with
    | yes x r => cases r with | seq r q => exact .yes ((Cond.sums_at s e).trans x) (.seq (hc r) q)
    | no x r => cases r with | seq r q => exact .no ((Cond.sums_at s e).trans x) (.seq (hd r) q)
  | _ => intro s t K r; exact r
end Circuit

namespace Derivation
/-- The same lines for this circuit -/
def sums : ℕ → Derivation n → Derivation n
  | _, done => done
  | N, line A c next => line A (c.sums N) (next.sums (N + c.size))
  | N, cases A e yes no next => cases A (e.sums N) (yes.sums N) (no.sums N) (next.sums (N + max yes.circuit.size no.circuit.size))
theorem circuit_sums (d : Derivation n) : ∀ N, (d.sums N).circuit = d.circuit.sums N := by
  induction d with
  | done => intro N; rfl
  | line A c next h => intro N; simp only [sums, circuit, Circuit.sums, h]
  | cases A e yes no next hy hn h => intro N; simp only [sums, circuit, Circuit.sums, Circuit.size, hy, hn, h]
end Derivation

namespace Checked
variable {S : List (Word n)} {l : List (ℕ × Bool)} {A A' : Word n} {B : Assertion n} {k : ℕ}

/-- **H-lines**, as in `Block.lean`: every line is right where `l` holds, and the first one needs `A` times some checks of the input. -/
theorem H_lines (d : Derivation n) (m : ℕ) (e : A' = A.mul (.span S m))
    (h : (Assertion.both (fun a b => a = b) (.is A' 0) ((d.sums k).first (B.within l)) && B.definite && (d.sums k).ok k (B.within l)) = true) : OnIf S d.circuit l A B k := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1.1 h.1.2 fun u r => (d.sums k).right h.2 u (by rw [d.circuit_sums, ← u]; exact d.circuit.run_sums r)

/-- **H-short**, as in `Block.lean`: the same in one step, and the lines are not written down. -/
theorem H_short {c : Circuit n} (m : ℕ) (e : A' = A.mul (.span S m))
    (h : (Assertion.both (fun a b => a = b) (.is A' 0) ((c.sums k).pull k (B.within l)) && B.definite) = true) : OnIf S c l A B k := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1 h.2 fun u r => (c.sums k).pull_right u (by rw [← u]; exact c.run_sums r)
end Checked
end LogicalQ
