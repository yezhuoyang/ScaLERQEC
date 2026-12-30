import LerProof.EveryTree
/-!
# The sum over all words, as a program

`Bill.all` goes through all words and has two sums: of the words whose number is at most `2 ^ k`, each with its number (`good`), and of the others, each with `1` (`bad`).  A word whose
number is larger than `2 ^ k` counts as if it always failed.

There are thousands of words for a large distance, and the kernel keeps what it has calculated until a theorem ends.  So the words are in `m` parts, by the remainder of the sum of
`2 ^ l` over their levels (`inPart`), and a program goes through one of them.  All parts together have all words (`trees_parts`).  If `m` is a power of two, the first levels decide the part.
-/
namespace LerProof.Memory.Ways
open DecoderProof

/-- The number of a word if it is at most `2 ^ k`. -/
def good (k : Nat) (g : Spell → Nat) (s : Spell) : Nat := if g s ≤ 2 ^ k then g s else 0
/-- `1` for the other words. -/
def bad (k : Nat) (g : Spell → Nat) (s : Spell) : Nat := if g s ≤ 2 ^ k then 0 else 1

/-- `f` for the words of part `q`, and zero for all others. -/
def inPart (m q : Nat) (f : Spell → Nat) (s : Spell) : Nat := if s.1 % m = q then f s else 0

section
variable {W : Weights} {d h : Nat} {α : Type}

theorem tree_sum (l : List α) (F : α → Spell → Nat) (k : Nat) : ∀ {i a j n : Nat} {s : Spell} {m : Nat → Nat},
    tree d W h (fun s => nsum l fun q => F q s) k i a j n s m = nsum l fun q => tree d W h (F q) k i a j n s m := by
  induction k with
  | zero =>
    intro i a j n s m
    simp only [tree]
    split
    · rw [← nsum_mul]
    · exact (nsum_zero fun _ _ => rfl).symm
  | succ k ih =>
    intro i a j n s m
    simp only [tree]
    rw [ih, nsum_add, ← nsum_comm]
    congr 1
    refine nsum_congr fun τ _ => ?_
    (try dsimp only)
    split
    · exact ih
    · exact (nsum_zero fun _ _ => rfl).symm

theorem trees_sum (l : List α) (F : α → Spell → Nat) (k : Nat) : ∀ {i j : Nat}, trees d W h (fun s => nsum l fun q => F q s) k i j = nsum l fun q => trees d W h (F q) k i j := by
  induction k with
  | zero => intro i j; exact (nsum_zero fun _ _ => rfl).symm
  | succ k ih =>
    intro i j
    simp only [trees]
    rw [ih, nsum_add]
    congr 1
    split
    · exact tree_sum l F k
    · exact (nsum_zero fun _ _ => rfl).symm

/-- **All parts together.** -/
theorem trees_parts {m : Nat} (pos : 0 < m) (f : Spell → Nat) (k i j : Nat) : trees d W h f k i j = nsum (List.range m) fun q => trees d W h (inPart m q f) k i j := by
  rw [← trees_sum]
  congr 1
  funext s
  have := LerProof.nsum_one m (s.1 % m) fun _ => f s
  rw [if_pos (Nat.mod_lt _ pos)] at this
  rw [← this]
  refine nsum_congr fun q _ => ?_
  unfold inPart
  by_cases h : s.1 % m = q
  · rw [if_pos h, if_pos h.symm]
  · rw [if_neg h, if_neg (Ne.symm h)]
end

/-- The number for a column of level `a`. -/
noncomputable def look (a : Nat) (ms : List Nat) (u : Nat) : Nat := nth (u - (a + 1) / 2) ms

/-- What the program needs: the weights, the distance, how many errors, the number of a word, the unit, and which part of the words. -/
structure Bill where
  W : Weights
  d : Nat
  h : Nat
  g : Nat → Nat → Nat → Nat
  k : Nat
  m : Nat
  q : Nat

namespace Bill
variable (B : Bill) {α : Type}

/-- The number of a word. -/
def of (s : Spell) : Nat := B.g s.1 s.2.1 s.2.2

/-- The words of this part, each with its number. -/
def fine : Spell → Nat := inPart B.m B.q (good B.k B.of)
/-- The words of this part whose number is too large. -/
def lost : Spell → Nat := inPart B.m B.q (bad B.k B.of)

/-- A word is complete. -/
noncomputable def leaf (n mask hop toll : Nat) (ms : List Nat) (x z : Nat) (c : Nat → Nat → α) : α :=
  bif Nat.beq n B.h && Nat.beq (mask % B.m) B.q then force (nsum ms id) fun t => force (B.g mask hop toll) fun v => bif Nat.ble v (2 ^ B.k) then force (x + t * v) fun x => c x z else force (z + t) fun z => c x z else c x z

/-- One more error, after a gap of the kind `τ`. -/
noncomputable def next (more : Nat → Nat → Nat → Nat → Nat → Nat → Nat → List Nat → Nat → Nat → (Nat → Nat → α) → α) (τ i a j n mask hop toll' : Nat) (ms : List Nat) (x z : Nat) (c : Nat → Nat → α) : α :=
  force (toll B.W τ) fun t => force (t + B.W.loss B.d i) fun u => bif Nat.ble u j then
    each (fun u k => force (carry B.d τ a i (look a ms) u) k) (cols B.d (i + 1)) fun ms => force (i + 1) fun i' => force (j - u) fun j => force (n + 1) fun n => force (mask + 2 ^ i) fun mask =>
      bif Nat.beq t 0 then more i' i' j n mask hop toll' ms x z c else more i' i' j n mask a t ms x z c
  else c x z

/-- No word that goes on from here with errors from level `i` on is in this part. -/
noncomputable def outside (i mask : Nat) : Bool := Nat.beq (2 ^ i % B.m) 0 && !Nat.beq (mask % B.m) B.q

/-- **All words that go on from level `a`.** -/
noncomputable def go (k : Nat) : Nat → Nat → Nat → Nat → Nat → Nat → Nat → List Nat → Nat → Nat → (Nat → Nat → α) → α :=
  k.rec (fun _ _ _ n mask hop toll ms x z c => B.leaf n mask hop toll ms x z c) fun k more i a j n mask hop toll ms x z c =>
    bif Nat.blt (n + (k + 1)) B.h || Nat.blt B.h n || B.outside i mask then c x z else
      force (i + 1) fun i' => more i' a j n mask hop toll ms x z fun x z => B.next more 0 i a j n mask hop toll ms x z fun x z => B.next more 1 i a j n mask hop toll ms x z fun x z =>
        B.next more 2 i a j n mask hop toll ms x z c

/-- **All words.** -/
noncomputable def all (k : Nat) : Nat → Nat → Nat → Nat → (Nat → Nat → α) → α :=
  k.rec (fun _ _ x z c => c x z) fun k more i j x z c => force (i + 1) fun i' => more i' j x z fun x z =>
    bif Nat.ble (B.W.loss B.d i) j then each (fun u k => force (paid B.d i (fun _ => 1) u) k) (cols B.d (i + 1)) fun ms => force (j - B.W.loss B.d i) fun j => force (2 ^ i) fun mask =>
      B.go k i' i' j 1 mask 0 0 ms x z c
    else c x z

variable {B}

private theorem blt_decide (a b : Nat) : Nat.blt a b = decide (a < b) := by
  cases h : Nat.blt a b with
  | true => exact (decide_eq_true (show a < b from Nat.le_of_ble_eq_true h)).symm
  | false => rw [decide_eq_false]; intro h'; rw [Nat.blt, Nat.ble_eq_true_of_le h'] at h; cases h

private theorem ble_decide (a b : Nat) : Nat.ble a b = decide (a ≤ b) := by
  cases h : Nat.ble a b with
  | true => rw [decide_eq_true (Nat.le_of_ble_eq_true h)]
  | false => rw [decide_eq_false]; intro h'; rw [Nat.ble_eq_true_of_le h'] at h; cases h

private theorem beq_decide (a b : Nat) : Nat.beq a b = decide (a = b) := by
  cases h : Nat.beq a b with
  | true => rw [decide_eq_true (Nat.eq_of_beq_eq_true h)]
  | false => rw [decide_eq_false]; rintro rfl; rw [Nat.beq_refl] at h; cases h

section
variable {W : Weights} {d h : Nat} {g : Spell → Nat}

/-- Too few levels are left, or there are too many errors. -/
theorem tree_none (k : Nat) : ∀ {i a j n : Nat} {s : Spell} {m : Nat → Nat}, n + k < h ∨ h < n → tree d W h g k i a j n s m = 0 := by
  induction k with
  | zero => intro i a j n s m e; rw [tree, if_neg (by omega)]
  | succ k ih =>
    intro i a j n s m e
    rw [tree, ih (by omega), nsum_zero fun τ _ => by split; exact ih (by omega); rfl]

/-- The later errors do not change the part. -/
theorem tree_outside {m q : Nat} {f : Spell → Nat} (k : Nat) : ∀ {i a j n : Nat} {s : Spell} {w : Nat → Nat}, 2 ^ i % m = 0 → s.1 % m ≠ q → tree d W h (inPart m q f) k i a j n s w = 0 := by
  induction k with
  | zero => intro i a j n s w _ e; rw [tree, inPart, if_neg e, Nat.mul_zero, ite_self]
  | succ k ih =>
    intro i a j n s w zero e
    have zero' : 2 ^ (i + 1) % m = 0 := by rw [Nat.pow_succ, Nat.mul_mod, zero, Nat.zero_mul, Nat.zero_mod]
    rw [tree, ih zero' e, nsum_zero fun τ _ => by
      split
      · exact ih zero' (by show (s.1 + 2 ^ i) % m ≠ q; rwa [Nat.add_mod, zero, Nat.add_zero, Nat.mod_mod])
      · rfl]

theorem carry_congr {τ a i : Nat} {m m' : Nat → Nat} (same : ∀ u ∈ cols d a, m u = m' u) : carry d τ a i m = carry d τ a i m' := by
  have w : window τ (cols d a) (i - a) m = window τ (cols d a) (i - a) m' := by
    funext u
    unfold window
    split
    all_goals exact congrArg _ (nsum_congr fun c hc => by rw [same c hc])
  unfold carry; rw [w]

/-- Only the numbers of the columns count. -/
theorem tree_congr (k : Nat) : ∀ {i a j n : Nat} {s : Spell} {m m' : Nat → Nat}, (∀ u ∈ cols d a, m u = m' u) → tree d W h g k i a j n s m = tree d W h g k i a j n s m' := by
  induction k with
  | zero => intro i a j n s m m' same; rw [tree, tree, nsum_congr same]
  | succ k ih => intro i a j n s m m' same; rw [tree, tree, ih same]; congr 1; exact nsum_congr fun τ _ => by rw [carry_congr same]
end

theorem look_map (l : Nat) (f : Nat → Nat) : ∀ u ∈ cols B.d l, look l ((cols B.d l).map f) u = f u := by
  intro u hu
  have := List.mem_range'_1.1 hu
  unfold look cols
  rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range' (by omega)]
  simp only [Nat.one_mul, Option.map_some, Option.getD_some]
  congr 1; omega

theorem look_sum (l : Nat) (f : Nat → Nat) : nsum ((cols B.d l).map f) id = nsum (cols B.d l) (look l ((cols B.d l).map f)) := by
  rw [nsum_map]; exact (nsum_congr fun u hu => look_map l f u hu).symm

/-- **The program has the two sums.** -/
theorem go_eq (k : Nat) : ∀ {i a j n mask hop toll' x z : Nat} {f : Nat → Nat} {c : Nat → Nat → α}, B.go k i a j n mask hop toll' ((cols B.d a).map f) x z c =
    c (x + tree B.d B.W B.h B.fine k i a j n (mask, hop, toll') f) (z + tree B.d B.W B.h B.lost k i a j n (mask, hop, toll') f) := by
  induction k with
  | zero =>
    intro i a j n mask hop toll' x z f c
    show B.leaf _ _ _ _ _ _ _ _ = _
    unfold leaf
    simp only [force_eq, beq_decide, ble_decide, tree]
    by_cases e : n = B.h
    · rw [decide_eq_true e, Bool.true_and, if_pos e, if_pos e, nsum_map]
      unfold fine lost inPart
      by_cases p : mask % B.m = B.q
      · rw [decide_eq_true p, cond_true, if_pos p, if_pos p]
        show (bif decide (B.of (mask, hop, toll') ≤ 2 ^ B.k) then _ else _) = _
        unfold good bad
        by_cases le : B.of (mask, hop, toll') ≤ 2 ^ B.k
        · rw [decide_eq_true le, cond_true, if_pos le, if_pos le, Nat.mul_zero, Nat.add_zero]; rfl
        · rw [decide_eq_false le, cond_false, if_neg le, if_neg le, Nat.mul_zero, Nat.mul_one, Nat.add_zero]; rfl
      · rw [decide_eq_false p, cond_false, if_neg p, if_neg p, Nat.mul_zero, Nat.add_zero, Nat.add_zero]
    · rw [decide_eq_false e, Bool.false_and, cond_false, if_neg e, if_neg e, Nat.add_zero, Nat.add_zero]
  | succ k ih =>
    intro i a j n mask hop toll' x z f c
    have eq : B.go (k + 1) i a j n mask hop toll' ((cols B.d a).map f) x z c = bif Nat.blt (n + (k + 1)) B.h || Nat.blt B.h n || B.outside i mask then c x z else
      force (i + 1) fun i' => B.go k i' a j n mask hop toll' ((cols B.d a).map f) x z fun x z => B.next (B.go k) 0 i a j n mask hop toll' ((cols B.d a).map f) x z fun x z =>
        B.next (B.go k) 1 i a j n mask hop toll' ((cols B.d a).map f) x z fun x z => B.next (B.go k) 2 i a j n mask hop toll' ((cols B.d a).map f) x z c := rfl
    rw [eq, blt_decide, blt_decide, ← Bool.decide_or]
    by_cases few : n + (k + 1) < B.h ∨ B.h < n
    · rw [decide_eq_true few, Bool.true_or, cond_true, tree_none _ few, tree_none _ few, Nat.add_zero, Nat.add_zero]
    rw [decide_eq_false few, Bool.false_or]
    cases out : B.outside i mask with
    | true =>
      rw [outside, beq_decide, beq_decide, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true', decide_eq_false_iff_not] at out
      rw [cond_true, fine, lost, tree_outside _ out.1 out.2, tree_outside _ out.1 out.2, Nat.add_zero, Nat.add_zero]
    | false =>
    rw [cond_false, force_eq, ih]
    -- one more error
    have one (τ x z : Nat) (c : Nat → Nat → α) : B.next (B.go k) τ i a j n mask hop toll' ((cols B.d a).map f) x z c =
        c (x + if toll B.W τ + B.W.loss B.d i ≤ j then tree B.d B.W B.h B.fine k (i + 1) (i + 1) (j - toll B.W τ - B.W.loss B.d i) (n + 1) (noted (mask, hop, toll') a (toll B.W τ) i) (carry B.d τ a i f) else 0)
          (z + if toll B.W τ + B.W.loss B.d i ≤ j then tree B.d B.W B.h B.lost k (i + 1) (i + 1) (j - toll B.W τ - B.W.loss B.d i) (n + 1) (noted (mask, hop, toll') a (toll B.W τ) i) (carry B.d τ a i f) else 0) := by
      unfold next
      rw [force_eq, force_eq, ble_decide]
      by_cases le : toll B.W τ + B.W.loss B.d i ≤ j
      · rw [decide_eq_true le, cond_true, if_pos le, if_pos le, each_eq (g := carry B.d τ a i (look a ((cols B.d a).map f))) fun u k => force_eq _ _]
        simp only [force_eq]
        rw [carry_congr (look_map a f), show j - toll B.W τ - B.W.loss B.d i = j - (toll B.W τ + B.W.loss B.d i) by omega, beq_decide]
        unfold noted
        by_cases t : toll B.W τ = 0
        · rw [decide_eq_true t, cond_true, ih, if_pos t]
        · rw [decide_eq_false t, cond_false, ih, if_neg t]
      · rw [decide_eq_false le, cond_false, if_neg le, if_neg le, Nat.add_zero, Nat.add_zero]
    rw [one, one, one, tree, tree]
    simp only [nsum_cons, nsum_nil, Nat.add_zero, Nat.add_assoc]

theorem all_eq (k : Nat) : ∀ {i j x z : Nat} {c : Nat → Nat → α}, B.all k i j x z c = c (x + trees B.d B.W B.h B.fine k i j) (z + trees B.d B.W B.h B.lost k i j) := by
  induction k with
  | zero => exact fun {_ _ _ _ _} => rfl
  | succ k ih =>
    intro i j x z c
    have eq : B.all (k + 1) i j x z c = force (i + 1) fun i' => B.all k i' j x z fun x z =>
      bif Nat.ble (B.W.loss B.d i) j then each (fun u k => force (paid B.d i (fun _ => 1) u) k) (cols B.d (i + 1)) fun ms => force (j - B.W.loss B.d i) fun j => force (2 ^ i) fun mask =>
        B.go k i' i' j 1 mask 0 0 ms x z c
      else c x z := rfl
    rw [eq, force_eq, ih, ble_decide, trees, trees]
    by_cases le : B.W.loss B.d i ≤ j
    · rw [decide_eq_true le, cond_true, if_pos le, if_pos le, each_eq (g := paid B.d i fun _ => 1) fun u k => force_eq _ _]
      simp only [force_eq]
      rw [go_eq, Nat.add_assoc, Nat.add_assoc]
    · rw [decide_eq_false le, cond_false, if_neg le, if_neg le]; simp only [Nat.add_zero]
end Bill
end LerProof.Memory.Ways
