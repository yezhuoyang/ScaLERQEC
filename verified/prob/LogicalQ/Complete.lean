import LogicalQ.Certificate
import Mathlib.Tactic.Ring
/-!
# Every true promise about a code has a proof by the rules

Written by an AI agent.  `Certificate.lean` has one rule for each promise, and shows that it proves nothing wrong.  This file shows the other
direction, for a code that is written down: if a promise is true, then there is a certificate that its rule accepts.

| Promise | Rule | Every true one has a certificate |
|---|---|---|
| the checks commute | C-commute | `Sheet.commute_iff` |
| `n - k` checks are independent, the others are products | C-count | `Sheet.count_iff` |
| X̄ and Z̄ are logical operators | C-logical | `Sheet.logical_iff` |
| `distance ≥ d` | C-distance with C-search | `Sheet.lower_iff` |
| `distance ≤ d` | C-operator | `Sheet.upper_iff` |
| `weight ≤ w`, `degree ≤ w`, `CSS` | C-weight, C-degree, C-CSS | `Sheet.weight_iff`, `Sheet.degree_iff`, `Sheet.css_iff` |

If a promise is wrong, then its rule accepts no certificate, because the rules are right.  And a wrong distance has an example: it is not at least
`d + 1` exactly if it is at most `d` (`Sheet.not_lower`).

This says that a certificate exists, not that it is short.  The one for the distance in the proof below lists nothing, and Lean looks at all errors
on fewer than `d` qubits.
-/
namespace LogicalQ
open Matrix
variable {n k : ℕ}

theorem busy_same {b c : ℕ → ℕ} : ∀ {k}, (∀ q < k, b q = c q) → busy b k = busy c k
  | 0, _ => rfl
  | k + 1, h => by rw [busy, busy, h k (by omega), busy_same fun q l => h q (by omega)]
theorem busy_zero : ∀ k, busy (fun _ => 0) k = 0
  | 0 => rfl
  | k + 1 => by simp [busy, busy_zero k]

/-- If all errors are right, then the search says so. -/
theorem search_complete {p : ℕ → Bool} {o : ℕ → List ℕ} : ∀ {k w v}, (∀ b : ℕ → ℕ, (∀ q, b q = 0 ∨ b q ∈ o q) → busy b k ≤ w →
    p (v ^^^ total b k) = true) → search p (down o k) w v = true := by
  have none : ∀ {k w v}, (∀ b : ℕ → ℕ, (∀ q, b q = 0 ∨ b q ∈ o q) → busy b k ≤ w → p (v ^^^ total b k) = true) → p v = true := fun {k w v} h => by
    have := h (fun _ => 0) (fun _ => .inl rfl) (by rw [busy_zero]; exact Nat.zero_le _)
    rwa [busy_none (busy_zero k), Nat.xor_zero] at this
  intro k
  induction k with
  | zero => intro w v h; exact none h
  | succ k ih =>
    intro w v h
    cases w with
    | zero => exact none h
    | succ w =>
      -- one more qubit, on which the error does `a`
      have more : ∀ a, (a = 0 ∨ a ∈ o k) → ∀ b : ℕ → ℕ, (∀ q, b q = 0 ∨ b q ∈ o q) → (if a = 0 then 0 else 1) + busy b k ≤ w + 1 →
          p ((v ^^^ a) ^^^ total b k) = true := fun a ha b hb l => by
        have off : ∀ q < k, Function.update b k a q = b q := fun q l => Function.update_of_ne (by omega) _ _
        have := h (Function.update b k a) (fun q => by
          by_cases e : q = k
          · subst e; rw [Function.update_self]; exact ha
          · rw [Function.update_of_ne e]; exact hb q) (by rw [busy, Function.update_self, busy_same off]; exact l)
        rwa [total, Function.update_self, total_same off, ← Nat.xor_assoc] at this
      have e : search p (o k :: down o k) (w + 1) v = and (search p (down o k) (w + 1) v)
        (List.rec (motive := fun _ => Bool) true (fun a _ r => and (force (Nat.xor v a) (search p (down o k) w)) r) (o k)) := rfl
      rw [down, e, Bool.and_eq_true]
      refine ⟨ih fun b hb l => by simpa using more 0 (.inl rfl) b hb (by simpa using l), ?_⟩
      have each : ∀ a ∈ o k, search p (down o k) w (v ^^^ a) = true := fun a m => ih fun b hb l => more a (.inr m) b hb (by split <;> omega)
      clear e more ih h
      generalize o k = row at each ⊢
      induction row with
      | nil => rfl
      | cons a l ih =>
        change and (force (v ^^^ a) (search p (down o k) w)) (List.rec (motive := fun _ => Bool) true
          (fun a _ r => and (force (Nat.xor v a) (search p (down o k) w)) r) l) = true
        rw [Bool.and_eq_true, force_eq]
        exact ⟨each a List.mem_cons_self, ih fun b m => each b (List.mem_cons_of_mem a m)⟩

namespace Sheet
variable {c : Sheet n k}

/-- Are there as many independent checks and logical operators as `n` and `k` say?  Python writes no other sheet. -/
def sized (c : Sheet n k) : Bool := c.S.length == n - k && c.X.length == k && c.Z.length == k

theorem dual_of {a b : List (Word n)} (h : ∀ i j (hi : i < a.length) (hj : j < b.length), a[i].comm b[j] = true ↔ i ≠ j) : dual a b = true := by
  simp only [dual, List.all_eq_true]
  rintro ⟨p, i⟩ hp ⟨q, j⟩ hq
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 (List.mk_mem_zipIdx_iff_getElem?.1 hp)
  obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.1 (List.mk_mem_zipIdx_iff_getElem?.1 hq)
  rw [beq_iff_eq, Bool.eq_iff_iff, h i j hi hj, bne_iff_ne]

/-- What the error `w` does, as a number: bit `i` is set if row `i` anticommutes with it. -/
def does (c : Sheet n k) (w : Word n) (q : ℕ) : ℕ := touch c.zs w.x.toNat q ^^^ touch c.xs w.z.toNat q
theorem does_bit (w : Word n) (i : ℕ) : (total (c.does w) n).testBit i = !(c.rows.getD i ⟨0, 0, 0⟩).comm w := by
  change (total (fun q => touch c.zs w.x.toNat q ^^^ touch c.xs w.z.toNat q) n).testBit i = _
  rw [total_xor, Nat.testBit_xor, touch_z, touch_x, Word.comm, meet_swap w.z]
  cases meet (c.rows.getD i ⟨0, 0, 0⟩).z w.x <;> cases meet (c.rows.getD i ⟨0, 0, 0⟩).x w.z <;> rfl

/-- Each choice of the search is an error. -/
theorem word_of {b : ℕ → ℕ} (h : ∀ q, b q = 0 ∨ b q ∈ c.errors q) : ∃ w : Word n, w.pauli.weight ≤ busy b n ∧ total (c.does w) n = total b n := by
  classical
  let e : Pauli n := ⟨0, fun q => if b q = 0 then 0 else if b q = column c.zs q ∨ b q = column c.zs q ^^^ column c.xs q then 1 else 0,
    fun q => if b q = 0 then 0 else if b q = column c.zs q then 0 else 1⟩
  obtain ⟨w, hw⟩ := Word.all e
  have x : ∀ q : Fin n, w.x.toNat.testBit q = decide (e.x q ≠ 0) := fun q => by
    rw [← hw]; simp only [Word.pauli, bits]; by_cases v : w.x.toNat.testBit q = true <;> simp [v]
  have z : ∀ q : Fin n, w.z.toNat.testBit q = decide (e.z q ≠ 0) := fun q => by
    rw [← hw]; simp only [Word.pauli, bits]; by_cases v : w.z.toNat.testBit q = true <;> simp [v]
  refine ⟨w, ?_, total_same fun q l => ?_⟩
  · have g : ∀ k ≤ n, (Finset.univ.filter fun q : Fin n => q.val < k ∧ b q ≠ 0).card ≤ busy b k := by
      intro k
      induction k with
      | zero => intro _; simp
      | succ k ih =>
        intro l; have ih := ih (by omega); rw [busy]
        have sub : (Finset.univ.filter fun q : Fin n => q.val < k + 1 ∧ b q ≠ 0) ⊆
            (if b k = 0 then ∅ else {⟨k, by omega⟩}) ∪ Finset.univ.filter fun q : Fin n => q.val < k ∧ b q ≠ 0 := by
          intro q m
          simp only [Finset.mem_filter, Finset.mem_univ, true_and] at m
          by_cases e : q.val = k
          · have : q = ⟨k, by omega⟩ := Fin.ext e
            rw [Finset.mem_union, if_neg (e ▸ m.2)]; exact .inl (Finset.mem_singleton.2 this)
          · exact Finset.mem_union_right _ (by simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact ⟨by omega, m.2⟩)
        refine (Finset.card_le_card sub).trans ((Finset.card_union_le _ _).trans (Nat.add_le_add ?_ ih))
        split <;> simp
    refine le_trans (Finset.card_le_card fun q m => ?_) (g n le_rfl)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at m ⊢
    refine ⟨q.isLt, fun k => ?_⟩
    rw [hw] at m; simp [e, k] at m
  · have x := x ⟨q, l⟩; have z := z ⟨q, l⟩
    simp only [e] at x z
    rw [does, touch, touch, x, z]
    by_cases k : b q = 0
    · simp [k]
    · have m := (h q).resolve_left k
      simp only [errors, List.mem_cons, List.not_mem_nil, or_false] at m
      by_cases a : b q = column c.zs q
      · simp [a]; intro r; rw [r] at a; exact (k a).elim
      · by_cases a' : b q = column c.zs q ^^^ column c.xs q
        · simp [a']
          split_ifs <;> simp_all
        · have := (m.resolve_left a).resolve_right a'
          simp only [k, a, a', if_false, or_self]; simp [this]

theorem knows_iff {t : Tree} {m v : ℕ} {no : Bool} : t.knows m no v = match t.look (v % m) with | none => no | some w => Nat.beq v w := by
  rw [Tree.knows, force_eq, force_eq, Tree.find_eq]; rfl

/-! ## One promise after the other -/

theorem parts_of (s : c.sized = true) : c.S.length = n - k ∧ c.X.length = k ∧ c.Z.length = k := by
  simp only [sized, Bool.and_eq_true, beq_iff_eq] at s; exact ⟨s.1.1, s.1.2, s.2⟩
theorem at_S {i : ℕ} (l : i < c.S.length) (h : i < n - k) : c.code.S ⟨i, h⟩ = c.S[i].pauli := by simp only [code]; rw [List.getD_eq_getElem _ _ l]
theorem at_X {i : ℕ} (l : i < c.X.length) (h : i < k) : c.code.X ⟨i, h⟩ = c.X[i].pauli := by simp only [code]; rw [List.getD_eq_getElem _ _ l]
theorem at_Z {i : ℕ} (l : i < c.Z.length) (h : i < k) : c.code.Z ⟨i, h⟩ = c.Z[i].pauli := by simp only [code]; rw [List.getD_eq_getElem _ _ l]
theorem each {l : List (Word n)} {P : Word n → Prop} (h : ∀ i (h : i < l.length), P l[i]) : ∀ p ∈ l, P p := fun p m => by
  obtain ⟨i, l, rfl⟩ := List.getElem_of_mem m; exact h i l

/-- C-commute is complete. -/
theorem commute_iff (s : c.sized = true) : c.code.Commute ↔ c.commutes' = true := by
  refine ⟨fun h => ?_, C_commute⟩
  obtain ⟨ls, -, -⟩ := parts_of s
  rw [commutes_eq]; simp only [commutes, Bool.and_eq_true, List.all_eq_true]
  exact ⟨each fun i l => by have := h.1 ⟨i, ls ▸ l⟩; rwa [at_S l, Word.pauli_good] at this,
    each fun i l => each fun j l' => by have := h.2 ⟨i, ls ▸ l⟩ ⟨j, ls ▸ l'⟩; rwa [at_S l, at_S l', Word.pauli_comm] at this⟩

theorem twice_add (a b : ZMod 2) : twice (a + b) = twice a + twice b := by revert a b; decide
theorem _root_.LogicalQ.Pauli.one_mul (p : Pauli n) : Pauli.one.mul p = p := by ext <;> simp [Pauli.mul, Pauli.one, twice]
theorem _root_.LogicalQ.Pauli.mul_one (p : Pauli n) : p.mul .one = p := by ext <;> simp [Pauli.mul, Pauli.one, twice]
theorem _root_.LogicalQ.Pauli.mul_assoc (p q r : Pauli n) : (p.mul q).mul r = p.mul (q.mul r) := by
  simp only [Pauli.mul, Pauli.mk.injEq, add_dotProduct, dotProduct_add, twice_add, add_assoc, and_true]; ring
theorem _root_.LogicalQ.Pauli.mul_comm_of {p q : Pauli n} (h : p.comm q = true) : p.mul q = q.mul p := by
  simp only [Pauli.comm, decide_eq_true_eq] at h
  simp only [Pauli.mul, h, add_comm p.a, add_comm p.x, add_comm p.z]
theorem one_mul' (p : Word n) : Word.one.mul p = p := Word.inj (by rw [Word.pauli_mul, Word.pauli_one, Pauli.one_mul])
theorem mul_one' (p : Word n) : p.mul .one = p := Word.inj (by rw [Word.pauli_mul, Word.pauli_one, Pauli.mul_one])
theorem mul_assoc' (p q r : Word n) : (p.mul q).mul r = p.mul (q.mul r) := Word.inj (by simp only [Word.pauli_mul, Pauli.mul_assoc])
theorem swap_of {p q : Word n} (h : p.comm q = true) : p.mul q = q.mul p := Word.inj (by
  rw [Word.pauli_mul, Word.pauli_mul]; exact Pauli.mul_comm_of (by rw [Word.pauli_comm]; exact h))

/-- One more factor: it goes to its place, or takes itself away. -/
theorem span_more : ∀ {l : List (Word n)}, (∀ p ∈ l, p.good = true) → (∀ p ∈ l, ∀ q ∈ l, p.comm q = true) → ∀ i (h : i < l.length) (a : ℕ),
    ∃ b, l[i].mul (Word.span l a) = Word.span l b
  | [], _, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | s :: l, g, c, 0, _, a => by
    refine ⟨a ^^^ 1, ?_⟩
    have half : (a ^^^ 1) / 2 = a / 2 := by rw [Nat.xor_div_two]; simp
    have low : (a ^^^ 1).testBit 0 = !a.testBit 0 := by rw [Nat.testBit_xor]; simp
    simp only [List.getElem_cons_zero, Word.span, half, low]
    cases a.testBit 0
    · rfl
    · have : s.mul s = .one := by simpa [Word.good] using g s List.mem_cons_self
      simp only [Bool.not_true, Bool.false_eq_true, if_false, if_true]; rw [← mul_assoc', this, one_mul']
  | s :: l, g, c, i + 1, h, a => by
    have h' : i < l.length := by simpa using h
    obtain ⟨b, e⟩ := span_more (fun p m => g p (List.mem_cons_of_mem s m)) (fun p m q m' => c p (List.mem_cons_of_mem s m) q (List.mem_cons_of_mem s m')) i h' (a / 2)
    refine ⟨2 * b + a % 2, ?_⟩
    have half : (2 * b + a % 2) / 2 = b := by omega
    have low : (2 * b + a % 2).testBit 0 = a.testBit 0 := by simp [Nat.testBit_zero]
    simp only [List.getElem_cons_succ, Word.span, half, low]
    split
    · rw [← mul_assoc', swap_of (c _ (List.mem_cons_of_mem s (List.getElem_mem h')) s List.mem_cons_self), mul_assoc', e]
    · exact e

/-- C-count is complete. -/
theorem count_iff (s : c.sized = true) (o : c.code.Commute) : c.code.Count ↔ ∃ (E : List (Word n)) (P : List ℕ), c.counts' E P = true := by
  refine ⟨fun ⟨size, free, more⟩ => ?_, fun ⟨E, P, h⟩ => C_count E P h⟩
  obtain ⟨ls, -, -⟩ := parts_of s
  have o := (commute_iff s).1 o
  rw [commutes_eq] at o; simp only [commutes, Bool.and_eq_true, List.all_eq_true] at o
  choose e he using free
  choose E hE using fun i => Word.all (e i)
  have some : ∀ t ∈ c.T, ∃ a, t = Word.span c.S a := fun t m => by
    obtain ⟨l, e⟩ := more t.pauli (List.mem_map_of_mem m)
    have g : ∀ l : List (Fin (n - k)), ∃ a, (l.map c.code.S).foldr Pauli.mul .one = (Word.span c.S a).pauli := fun l => by
      induction l with
      | nil =>
        have z : ∀ l : List (Word n), Word.span l 0 = .one := fun l => by induction l with | nil => rfl | cons s l ih => simpa [Word.span] using ih
        exact ⟨0, by rw [z, Word.pauli_one]; rfl⟩
      | cons i l ih =>
        obtain ⟨a, e⟩ := ih
        have li : i.val < c.S.length := by rw [ls]; exact i.isLt
        obtain ⟨b, e'⟩ := span_more o.1 o.2 i li a
        exact ⟨b, by rw [List.map_cons, List.foldr_cons, e, at_S li, ← Word.pauli_mul, e']⟩
    obtain ⟨a, e'⟩ := g l; exact ⟨a, Word.inj (e.trans e')⟩
  have list : ∀ T : List (Word n), (∀ t ∈ T, ∃ a, t = Word.span c.S a) → ∃ P : List ℕ, T = P.map (.span c.S) := fun T => by
    induction T with
    | nil => exact fun _ => ⟨[], rfl⟩
    | cons t T ih =>
      intro h; obtain ⟨a, e⟩ := h t List.mem_cons_self; obtain ⟨P, e'⟩ := ih fun q m => h q (List.mem_cons_of_mem t m)
      exact ⟨a :: P, by rw [List.map_cons, ← e, ← e']⟩
  obtain ⟨P, hP⟩ := list c.T some
  refine ⟨List.ofFn E, P, ?_⟩
  rw [counts_eq]; simp only [counts, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  refine ⟨⟨⟨⟨size, ls⟩, List.length_ofFn⟩, dual_of fun i j hi hj => ?_⟩, hP⟩
  have hj' : j < n - k := by simpa using hj
  have := he ⟨j, hj'⟩ ⟨i, ls ▸ hi⟩
  rw [at_S hi, ← hE, Word.pauli_comm] at this
  rw [List.getElem_ofFn, this, ne_eq, ne_eq, Fin.ext_iff]

/-- C-logical is complete. -/
theorem logical_iff (s : c.sized = true) : c.code.Logical ↔ c.pairs' = true := by
  refine ⟨fun ⟨good, checks, h⟩ => ?_, C_logical⟩
  obtain ⟨ls, lx, lz⟩ := parts_of s
  rw [pairs_eq]; simp only [pairs, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  have both : ∀ {P : Word n → Prop}, (∀ i (h : i < c.X.length), P c.X[i]) → (∀ i (h : i < c.Z.length), P c.Z[i]) → ∀ p ∈ c.logical, P p := fun a b p m =>
    (List.mem_append.1 m).elim (each a p) (each b p)
  refine ⟨⟨⟨⟨⟨⟨lx, lz⟩, both (fun i l => ?_) fun i l => ?_⟩, each fun i l => both (fun j l' => ?_) fun j l' => ?_⟩, each fun i l => each fun j l' => ?_⟩,
    each fun i l => each fun j l' => ?_⟩, dual_of fun i j l l' => ?_⟩
  · have := (good ⟨i, lx ▸ l⟩).1; rwa [at_X l, Word.pauli_good] at this
  · have := (good ⟨i, lz ▸ l⟩).2; rwa [at_Z l, Word.pauli_good] at this
  · have := (checks ⟨i, ls ▸ l⟩ ⟨j, lx ▸ l'⟩).1; rwa [at_S l, at_X l', Word.pauli_comm] at this
  · have := (checks ⟨i, ls ▸ l⟩ ⟨j, lz ▸ l'⟩).2; rwa [at_S l, at_Z l', Word.pauli_comm] at this
  · have := (h ⟨i, lx ▸ l⟩ ⟨j, lx ▸ l'⟩).1; rwa [at_X l, at_X l', Word.pauli_comm] at this
  · have := (h ⟨i, lz ▸ l⟩ ⟨j, lz ▸ l'⟩).2.1; rwa [at_Z l, at_Z l', Word.pauli_comm] at this
  · have := (h ⟨i, lx ▸ l⟩ ⟨j, lz ▸ l'⟩).2.2; rwa [at_X l, at_Z l', Word.pauli_comm, ne_eq, Fin.ext_iff] at this

/-- **C-distance is complete**, with C-search and a table that has only one line: no error does nothing. -/
theorem lower_iff {d : ℕ} (s : c.sized = true) : c.code.AtLeast d ↔ ∃ (t : Tree) (inner outer : ℕ) (o : List (List ℕ)),
    (decide (d ≤ inner + outer + 1) && table (n := n) t (2 ^ c.S.length) inner outer o c.errors) = true := by
  obtain ⟨ls, lx, lz⟩ := parts_of s
  refine ⟨fun h => ?_, fun ⟨t, a, b, o, h⟩ => ?_⟩
  swap
  · rw [Bool.and_eq_true] at h; exact C_distance (by simp [ls]) (C_search t a b o h.1 h.2)
  have far : ∀ b : ℕ → ℕ, (∀ q, b q = 0 ∨ b q ∈ c.errors q) → busy b n ≤ d - 1 → total b n % 2 ^ c.S.length = 0 → total b n = 0 := fun b hb l z => by
    obtain ⟨w, hw, e⟩ := word_of hb
    rcases Nat.eq_zero_or_pos d with d0 | pos
    · exact busy_none (by omega)
    have low : ∀ i, (c.rows.getD i ⟨0, 0, 0⟩).comm w = !(total b n).testBit i := fun i => by rw [← e, does_bit, Bool.not_not]
    have seen : ∀ i, (c.code.S i).comm w.pauli := fun ⟨i, l⟩ => by
      have l' : i < c.S.length := by omega
      have := congrArg (Nat.testBit · i) z
      simp only [Nat.testBit_mod_two_pow, Nat.zero_testBit, l', decide_true, Bool.true_and] at this
      have r := low i
      rw [this, List.getD_eq_getElem _ _ (by rw [rows, List.length_append]; omega)] at r
      simp only [rows, List.getElem_append_left l'] at r
      rw [at_S l', Word.pauli_comm]; simpa using r
    have safe := h w.pauli (by omega) seen
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.zero_testBit, ← Bool.not_eq_true', ← low]
    by_cases l' : i < c.rows.length
    · rw [List.getD_eq_getElem _ _ l']
      have m : c.rows[i] ∈ c.rows := List.getElem_mem l'
      generalize c.rows[i] = p at m
      rcases List.mem_append.1 m with m | m
      · exact each (P := fun p => p.comm w = true) (fun i l => by have := seen ⟨i, ls ▸ l⟩; rwa [at_S l, Word.pauli_comm] at this) p m
      · rcases List.mem_append.1 m with m | m
        · exact each (P := fun p => p.comm w = true) (fun j l => by have := (safe ⟨j, lx ▸ l⟩).1; rwa [at_X l, Word.pauli_comm] at this) p m
        · exact each (P := fun p => p.comm w = true) (fun j l => by have := (safe ⟨j, lz ▸ l⟩).2; rwa [at_Z l, Word.pauli_comm] at this) p m
    · rw [List.getD_eq_default _ _ (not_lt.1 l')]; exact Word.comm_one w
  refine ⟨.node .leaf 0 0 .leaf, 0, d - 1, down c.errors n, ?_⟩
  simp only [table, Bool.and_eq_true, decide_eq_true_eq, beq_self_eq_true, true_and]
  refine ⟨by omega, search_complete fun b _ l => ?_, search_complete fun b hb l => ?_⟩
  · rw [busy_none (Nat.le_zero.1 l), knows_iff]; simp [Tree.look, Nat.blt]
  · rw [Nat.zero_xor, knows_iff]
    by_cases z : total b n % 2 ^ c.S.length = 0
    · rw [z, far b hb l z]; rfl
    · have : (Tree.node .leaf 0 0 .leaf).look (total b n % 2 ^ c.S.length) = none := by
        simp only [Tree.look]; split
        · rfl
        · rw [if_neg]; simpa [Nat.beq_eq] using z
      rw [this]

/-- C-operator is complete. -/
theorem upper_iff {d : ℕ} (s : c.sized = true) : c.code.AtMost d ↔ ∃ (e : Word n) (j : ℕ), (decide (j < k) && decide (size' e ≤ d) && c.S.all (·.comm e) &&
    !((c.X.getD j ⟨0, 0, 0⟩).comm e && (c.Z.getD j ⟨0, 0, 0⟩).comm e)) = true := by
  refine ⟨fun ⟨e, w, h, j, l⟩ => ?_, fun ⟨e, j, h⟩ => C_operator e j h⟩
  obtain ⟨e, rfl⟩ := Word.all e
  refine ⟨e, j, ?_⟩
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
  refine ⟨⟨⟨j.isLt, by rwa [size_eq', ← size_eq]⟩, seen (by simp [(parts_of s).1]) h⟩, ?_⟩
  have l : ¬((c.X.getD j ⟨0, 0, 0⟩).comm e = true ∧ (c.Z.getD j ⟨0, 0, 0⟩).comm e = true) := by simpa only [code, Word.pauli_comm] using l
  rw [Bool.not_eq_true', Bool.eq_false_iff, ne_eq, Bool.and_eq_true]; exact l

/-- **Of `distance ≥ d + 1` and `distance ≤ d`, one is true and one is wrong.** -/
theorem not_lower {d : ℕ} (C : Code n k) : ¬ C.AtLeast (d + 1) ↔ C.AtMost d := by
  constructor
  · intro h; by_contra g; exact h fun e w s j => by_contra fun l => g ⟨e, by omega, s, j, l⟩
  · rintro ⟨e, w, s, j, l⟩ h; exact l (h e (by omega) s j)

theorem every_of (s : c.sized = true) : c.code.every = (c.S ++ c.T).map Word.pauli := by
  obtain ⟨ls, -, -⟩ := parts_of s
  rw [Code.every, List.map_append]; congr 1
  refine List.ext_getElem (by simp [ls]) fun i a b => ?_
  simp only [List.getElem_ofFn, List.getElem_map, code]; rw [List.getD_eq_getElem]

/-- C-weight is complete. -/
theorem weight_iff {w : ℕ} (s : c.sized = true) : c.code.Weight w ↔ ((c.S ++ c.T).all fun s => decide (size' s ≤ w)) = true := by
  refine ⟨fun h => ?_, C_weight⟩
  simp only [List.all_eq_true, decide_eq_true_eq]
  exact fun p m => by rw [size_eq', ← size_eq]; exact h _ (by rw [every_of s]; exact List.mem_map_of_mem m)

/-- C-CSS is complete. -/
theorem css_iff (s : c.sized = true) : c.code.CSS ↔ ((c.S ++ c.T).all fun s => s.z == 0 || s.x == 0) = true := by
  refine ⟨fun h => ?_, C_css⟩
  have z : ∀ v : BitVec n, bits v = 0 → v = 0 := fun v e => BitVec.eq_of_toNat_eq (Nat.eq_of_testBit_eq fun i => by
    by_cases l : i < n
    · have := congrFun e ⟨i, l⟩; simp only [bits, Pi.zero_apply, ite_eq_right_iff, one_ne_zero, imp_false] at this; simpa using this
    · rw [BitVec.testBit_toNat, BitVec.getLsbD_of_ge _ _ (not_lt.1 l)]; simp)
  simp only [List.all_eq_true, Bool.or_eq_true, beq_iff_eq]
  exact fun p m => (h _ (by rw [every_of s]; exact List.mem_map_of_mem m)).imp (z _) (z _)

/-- C-degree is complete. -/
theorem degree_iff {w : ℕ} (s : c.sized = true) : c.code.Degree w ↔ crowds' (c.S ++ c.T) w = true := by
  refine ⟨fun h => ?_, C_degree (by simp [(parts_of s).1])⟩
  rw [crowds_eq]; simp only [crowds, List.all_eq_true, decide_eq_true_eq]
  intro q _
  have := h q; rw [every_of s, List.countP_map] at this
  refine le_trans (le_of_eq (List.countP_congr fun s _ => ?_)) this
  simp only [Function.comp, Word.pauli, bits]
  by_cases a : s.x.toNat.testBit q <;> by_cases b : s.z.toNat.testBit q <;> simp [a, b]
end Sheet
end LogicalQ
