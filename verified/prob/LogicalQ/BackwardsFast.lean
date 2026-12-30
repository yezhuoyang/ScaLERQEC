import LogicalQ.Backwards
/-!
# Many comparisons at the same time

`Back.knows` goes back through the circuit with one operator for one comparison.  Here one walk does it for all comparisons: for each qubit there is one number that
says in which operators there is an `X`, and one for `Z`, with one bit for each comparison, and one number holds the signs of all operators.  The walk goes time step by
time step, and each number is computed before the next step (`now`).  So nothing gets deep in the kernel.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Back
open ScalerCore ScalerCore.Clifford

/-- `k a`, but the number `a` is computed first. -/
def now {α : Type} (a : ℕ) (k : ℕ → α) : α := match a + 1 with
  | 0 => k 0
  | b + 1 => k b
theorem now_is {α : Type} (a : ℕ) (k : ℕ → α) : now a k = k a := rfl

section
variable (w : ℕ)

/-- The Pauli matrix at the qubit `q`, in the operator of the comparison `k`.  An error `X` is seen by a `Z`, so `f.x` holds the bits of `Z`. -/
def bitsAt (f : Flat) (k q : ℕ) : ℕ := ((got w f.z q).testBit k).toNat + 2 * ((got w f.x q).testBit k).toNat
/-- The comparisons whose operator has the Pauli matrix `m` at `q` -/
def having (f : Flat) (q m : ℕ) : ℕ :=
  (if m.testBit 0 then got w f.z q else (2 ^ w - 1) ^^^ got w f.z q) &&& (if m.testBit 1 then got w f.x q else (2 ^ w - 1) ^^^ got w f.x q)

/-- An error with the bits `i` is seen by the operator with the bits `m`, on one or two qubits. -/
def sees (i m : ℕ) : Bool := (i.testBit 0 && m.testBit 1) ^^ ((i.testBit 1 && m.testBit 0) ^^ ((i.testBit 2 && m.testBit 3) ^^ (i.testBit 3 && m.testBit 2)))
/-- `U† P U` without its sign, from the images of `X` and `Z` -/
def pulled₁ (g : Clifford.Gate) (m : ℕ) : ℕ := (sees (g.image.getD 1 0) m).toNat + 2 * (sees (g.image.getD 0 0) m).toNat
def pulled₂ (g : Clifford.Gate) (m : ℕ) : ℕ := pulled₁ g m + 4 * ((sees (g.image.getD 3 0) m).toNat + 2 * (sees (g.image.getD 2 0) m).toNat)
/-- The operators that get a sign.  The kernel finds this once for each gate. -/
def turned (g : Clifford.Gate) (size : ℕ) : List ℕ := (List.range size).filter fun m => (pull g m).2

/-- This step is known for all comparisons.  `r` is the number of results before it. -/
def clear (r : ℕ) (f : Flat) : Op → Bool
  | .gate1 g _ => !(pull g 0).2 && (List.range 4).all fun m => Nat.beq (pull g m).1 (pulled₁ g m)
  | .gate2 g a b => !Nat.beq a b && (!(pull g 0).2 && (List.range 16).all fun m => Nat.beq (pull g m).1 (pulled₂ g m))
  | .measure _ N => N.distinct && (Nat.beq (f.of w N) 0 && N.all fun a => Nat.beq (got w f.recs r &&& f.of w [a]) 0)
  | .reset a => (a.x || a.z) && Nat.beq (f.of w [a]) 0
  | _ => false
/-- The comparisons whose operator gets a sign in this step -/
def signs (r : ℕ) (f : Flat) : Op → ℕ
  | .gate1 g q => (turned g 4).foldr (fun m v => having w f q m ^^^ v) 0
  | .gate2 g a b => (turned g 16).foldr (fun m v => (having w f a (m % 4) &&& having w f b (m / 4)) ^^^ v) 0
  | .measure neg _ => if neg then got w f.recs r else 0
  | _ => 0

/-- All operators at one place of the circuit: `r` results are before it, `s` has the signs. -/
structure All where
  r : ℕ
  x : ℕ
  z : ℕ
  s : ℕ

variable (R : ℕ)
/-- Back through operations, the last one first.  `R` says which results are compared. -/
def go : List Op → All → Option All
  | [], a => some a
  | op :: c, a => now (if records op then a.r - 1 else a.r) fun r =>
    bif clear w r ⟨a.x, a.z, R⟩ op then
      now (Flat.back w 0 op ⟨r, 0⟩ ⟨a.x, a.z, R⟩).x fun x => now (Flat.back w 0 op ⟨r, 0⟩ ⟨a.x, a.z, R⟩).z fun z => now (a.s ^^^ signs w r ⟨a.x, a.z, R⟩ op) fun s => go c ⟨r, x, z, s⟩
    else none
/-- Back through time steps, the last one first -/
def goes : List (List Op) → All → Option All
  | [], a => some a
  | l :: L, a => match go w R l.reverse a with
    | some a => goes L a
    | none => none
end

/-- How many results there are after these operations, if there are `r` before them. -/
def count : List Op → ℕ → ℕ
  | [], r => r
  | op :: c, r => now (if records op then r + 1 else r) (count c)
def counts : List (List Op) → ℕ → ℕ
  | [], r => r
  | l :: L, r => now (count l r) (counts L)

/-- The results that are compared, in one number: the comparisons in `Ms` have the numbers from `k`. -/
def comparedIn (w : ℕ) : List (List ℕ) → ℕ → ℕ → ℕ
  | [], _, a => a
  | M :: Ms, k, a => now (M.foldr (fun m a => a ^^^ (1 <<< (m * w + k))) a) (comparedIn w Ms (k + 1))

/-- The operator of the comparison `k` -/
def operator (w : ℕ) (a : All) (k : ℕ) : Product := (List.range ((max a.x a.z).log2 / w + 1)).filterMap fun q =>
  let m := bitsAt w ⟨a.x, a.z, 0⟩ k q
  if m = 0 then none else some ⟨q, m.testBit 0, m.testBit 1⟩

/-- **All comparisons in `Ms` are known**, with one walk: the XOR number `k` is `no k`.  The circuit is in time steps. -/
def knowsAll (start : SignSums) (c : List (List Op)) (Ms : List (List ℕ)) (no : ℕ → Bool := fun _ => false) : Bool :=
  match goes Ms.length (comparedIn Ms.length Ms 0 0) c.reverse ⟨counts c start.length, 0, 0, 0⟩ with
  | none => false
  | some a => Ms.zipIdx.all fun M => ((([], ⟨0, false⟩) : Product × SignSum) :: start).any fun l => l.1.isPerm (operator Ms.length a M.2) &&
      decide (l.2.xor (xorAll (M.1.filter (· < start.length)) fun i => (start.map (·.2)).getD i ⟨0, false⟩) = ⟨0, a.s.testBit M.2 ^^ no M.2⟩)

/-! ## It finds the same -/

section
variable {w k : ℕ} {f : Flat} {P Q N : Product}

theorem bitsAt_lt (q : ℕ) : bitsAt w f k q < 4 := by
  unfold bitsAt; have := ((got w f.z q).testBit k).toNat_le; have := ((got w f.x q).testBit k).toNat_le; omega
theorem testBit_xorIf (b : Bool) (u v : ℕ) : (xorIf b u v).testBit k = ((b && u.testBit k) ^^ v.testBit k) := by
  unfold xorIf; cases b <;> simp
theorem bitsAt_x (q : ℕ) : (bitsAt w f k q).testBit 0 = (got w f.z q).testBit k ∧ (bitsAt w f k q).testBit 1 = (got w f.x q).testBit k := by
  unfold bitsAt; cases (got w f.z q).testBit k <;> cases (got w f.x q).testBit k <;> decide

theorem testBit_having (hk : k < w) {m : ℕ} (hm : m < 4) (q : ℕ) : (having w f q m).testBit k = decide (bitsAt w f k q = m) := by
  have full : (2 ^ w - 1).testBit k = true := by rw [Nat.testBit_two_pow_sub_one]; simpa using hk
  have key : ∀ m < 4, ∀ a b : Bool, ((if m.testBit 0 then a else !a) && (if m.testBit 1 then b else !b)) = decide (a.toNat + 2 * b.toNat = m) := by decide
  rw [bitsAt, ← key m hm, having, Nat.testBit_and]
  congr 1 <;> split <;> simp [full]

/-- One qubit after another: the operator `P` has the same Pauli matrices as the numbers. -/
structure Rel (w k : ℕ) (f : Flat) (P : Product) : Prop where
  distinct : P.distinct
  full : ∀ a ∈ P, Factor.bits a ≠ 0
  same : ∀ q, look P q = bitsAt w f k q

theorem look_cons (a : Factor) (P : Product) (q : ℕ) : look (a :: P) q = if a.qubit = q then Factor.bits a else look P q := by
  unfold look
  by_cases h : a.qubit = q
  · rw [List.find?_cons_of_pos (by simp [h]), if_pos h]
  · rw [List.find?_cons_of_neg (by simp [h]), if_neg h]
theorem look_none {q : ℕ} (h : ∀ a ∈ P, a.qubit ≠ q) : look P q = 0 := by
  unfold look; rw [List.find?_eq_none.2 fun a ha => by simpa using h a ha]
theorem look_mem (d : P.distinct) {a : Factor} (h : a ∈ P) : look P a.qubit = Factor.bits a := by
  induction P with
  | nil => cases h
  | cons b P ih =>
    obtain ⟨h', d'⟩ := List.nodup_cons.1 (of_decide_eq_true d)
    rw [look_cons]
    rcases List.mem_cons.1 h with rfl | h
    · rw [if_pos rfl]
    · rw [if_neg fun e => h' (List.mem_map.2 ⟨a, h, e.symm⟩), ih (decide_eq_true d') h]
theorem look_off_eq (q r : ℕ) : look (off P q) r = if r = q then 0 else look P r := by
  split
  · rename_i h; subst h; exact look_none fun _ h => (off_mem.1 h).2
  · rename_i h; exact look_other fun e => h e.symm
theorem two_bits : ∀ m < 4, (m.testBit 0).toNat + 2 * (m.testBit 1).toNat = m := by decide
theorem look_on {q m : ℕ} (hm : m < 4) (h : look P q = 0) (r : ℕ) : look (on q m P) r = if r = q then m else look P r := by
  unfold on
  split
  · rename_i e; subst e; split
    · rename_i e; subst e; exact h
    · rfl
  · rw [look_cons]
    simp only [eq_comm (a := q), Factor.bits, two_bits m hm]
theorem full_on {q m : ℕ} (hm : m < 4) (h : ∀ a ∈ P, Factor.bits a ≠ 0) : ∀ a ∈ on q m P, Factor.bits a ≠ 0 := by
  unfold on
  split
  · exact h
  · rename_i e
    intro a ha
    rcases List.mem_cons.1 ha with rfl | ha
    · simpa only [Factor.bits, two_bits m hm] using e
    · exact h a ha
theorem full_off {q : ℕ} (h : ∀ a ∈ P, Factor.bits a ≠ 0) : ∀ a ∈ off P q, Factor.bits a ≠ 0 := fun a ha => h a (off_mem.1 ha).1

/-- Two matrices do not commute. -/
def apart (m b : ℕ) : Bool := (m.testBit 0 && b.testBit 1) ^^ (m.testBit 1 && b.testBit 0)
theorem bits_x (a : Factor) : (Factor.bits a).testBit 0 = a.x ∧ (Factor.bits a).testBit 1 = a.z := by
  have key : ∀ x z : Bool, (x.toNat + 2 * z.toNat).testBit 0 = x ∧ (x.toNat + 2 * z.toNat).testBit 1 = z := by decide
  exact key a.x a.z

theorem testBit_of (N : Product) : (f.of w N).testBit k = N.foldr (fun a b => apart (bitsAt w f k a.qubit) (Factor.bits a) ^^ b) false := by
  induction N with
  | nil => simp [Flat.of]
  | cons a N ih =>
    simp only [Flat.of, List.foldr_cons] at ih ⊢
    rw [testBit_xorIf, testBit_xorIf, ih, ← Bool.xor_assoc]
    simp only [apart, (bitsAt_x (w := w) (k := k) (f := f) a.qubit).1, (bitsAt_x (w := w) (k := k) (f := f) a.qubit).2, (bits_x a).1, (bits_x a).2]
    congr 1
    cases a.x <;> cases a.z <;> cases (got w f.x a.qubit).testBit k <;> cases (got w f.z a.qubit).testBit k <;> rfl

theorem anti_none (a : Factor) (h : ∀ b ∈ P, b.qubit ≠ a.qubit) : P.anti (Frame.ofFactor a) = false := by
  induction P with
  | nil => rfl
  | cons b P ih =>
    have e := h b List.mem_cons_self
    have ih := ih fun c hc => h c (List.mem_cons_of_mem _ hc)
    show (((b.x && (Frame.ofFactor a).z b.qubit) ^^ (b.z && (Frame.ofFactor a).x b.qubit)) ^^ Product.anti P (Frame.ofFactor a)) = false
    rw [ih]
    obtain ⟨q, x, z⟩ := a
    cases x <;> cases z <;> simp_all [Frame.ofFactor, Frame.ofX, Frame.ofZ, Frame.keep, only]
theorem anti_one (d : P.distinct) (a : Factor) : P.anti (Frame.ofFactor a) = apart (look P a.qubit) (Factor.bits a) := by
  induction P with
  | nil => simp [Product.anti, apart, look]
  | cons b P ih =>
    obtain ⟨h', d'⟩ := List.nodup_cons.1 (of_decide_eq_true d)
    show (((b.x && (Frame.ofFactor a).z b.qubit) ^^ (b.z && (Frame.ofFactor a).x b.qubit)) ^^ Product.anti P (Frame.ofFactor a)) = _
    rw [look_cons]
    by_cases e : b.qubit = a.qubit
    · rw [if_pos e, anti_none a fun c hc e' => h' (List.mem_map.2 ⟨c, hc, e'.trans e.symm⟩)]
      simp only [apart, (bits_x _).1, (bits_x _).2, Bool.xor_false]
      obtain ⟨q, x, z⟩ := a; obtain ⟨r, x', z'⟩ := b; obtain rfl : r = q := e
      cases x <;> cases z <;> cases x' <;> cases z' <;> simp [Frame.ofFactor, Frame.ofX, Frame.ofZ, Frame.keep, only]
    · rw [if_neg e, ← ih (decide_eq_true d')]
      obtain ⟨q, x, z⟩ := a
      have e' : ¬ q = b.qubit := fun h => e h.symm
      cases x <;> cases z <;> simp_all [Frame.ofFactor, Frame.ofX, Frame.ofZ, Frame.keep, only]
theorem anti_look (d : P.distinct) (N : Product) : P.anti (Frame.ofProduct N) = N.foldr (fun a b => apart (look P a.qubit) (Factor.bits a) ^^ b) false := by
  induction N with
  | nil => exact Product.anti_zero P
  | cons a N ih => rw [List.foldr_cons, ← ih, ← anti_one d]; exact Product.anti_xor ..
theorem Rel.anti (h : Rel w k f P) (N : Product) : P.anti (Frame.ofProduct N) = (f.of w N).testBit k := by
  rw [anti_look h.distinct, testBit_of]; simp only [h.same]

/-! ### Gates -/

theorem bitsAt_put₁ {x z q x' z' : ℕ} (hx : x' < 2 ^ w) (hz : z' < 2 ^ w) {R R' : ℕ} (r : ℕ) :
    bitsAt w ⟨putAt w x q x', putAt w z q z', R⟩ k r = if r = q then (z'.testBit k).toNat + 2 * (x'.testBit k).toNat else bitsAt w ⟨x, z, R'⟩ k r := by
  simp only [bitsAt, got_putAt _ _ hx, got_putAt _ _ hz]; split <;> rfl

theorem sees_one (q i : ℕ) : (f.of₁ w q i).testBit k = sees i (bitsAt w f k q) := by
  have h2 : ∀ m < 4, m.testBit 2 = false ∧ m.testBit 3 = false := by decide
  have e := bitsAt_x (w := w) (k := k) (f := f) q
  rw [Flat.of₁, testBit_xorIf, testBit_xorIf, sees, e.1, e.2, (h2 _ (bitsAt_lt q)).1, (h2 _ (bitsAt_lt q)).2]; simp
theorem sees_two (a b i : ℕ) : (f.of₂ w a b i).testBit k = sees i (bitsAt w f k a + 4 * bitsAt w f k b) := by
  have key : ∀ m < 4, ∀ m' < 4, (m + 4 * m').testBit 0 = m.testBit 0 ∧ (m + 4 * m').testBit 1 = m.testBit 1 ∧
      (m + 4 * m').testBit 2 = m'.testBit 0 ∧ (m + 4 * m').testBit 3 = m'.testBit 1 := by decide
  obtain ⟨h0, h1, h2, h3⟩ := key _ (bitsAt_lt (w := w) (f := f) (k := k) a) _ (bitsAt_lt (w := w) (f := f) (k := k) b)
  have e := bitsAt_x (w := w) (k := k) (f := f) a
  have e' := bitsAt_x (w := w) (k := k) (f := f) b
  rw [Flat.of₂, testBit_xorIf, testBit_xorIf, testBit_xorIf, testBit_xorIf, sees, h0, h1, h2, h3, e.1, e.2, e'.1, e'.2]; simp

theorem testBit_fold {g : ℕ → ℕ} {m : ℕ} (l : List ℕ) (nodup : l.Nodup) (h : ∀ i ∈ l, (g i).testBit k = decide (m = i)) :
    (l.foldr (fun i v => g i ^^^ v) 0).testBit k = decide (m ∈ l) := by
  induction l with
  | nil => simp
  | cons i l ih =>
    obtain ⟨n1, n2⟩ := List.nodup_cons.1 nodup
    rw [List.foldr_cons, Nat.testBit_xor, h i List.mem_cons_self, ih n2 fun j hj => h j (List.mem_cons_of_mem _ hj)]
    by_cases e : m = i
    · subst e; simp [n1]
    · simp [e]
theorem turned_mem {g : Clifford.Gate} {size m : ℕ} (hm : m < size) : decide (m ∈ turned g size) = (pull g m).2 := by
  simp [turned, hm]
theorem turned_nodup (g : Clifford.Gate) (size : ℕ) : (turned g size).Nodup := List.nodup_range.filter _
theorem turned_lt {g : Clifford.Gate} {size m : ℕ} (h : m ∈ turned g size) : m < size := List.mem_range.1 (List.mem_filter.1 h).1

variable {r p : ℕ}

/-- **One step**: for each comparison, `stepBack` finds what the numbers say. -/
def Follows (w k r : ℕ) (f : Flat) (op : Op) (P : Product) : Prop := ∃ Q e, stepBack op (records op && (got w f.recs r).testBit k) P = some (Q, e) ∧
  Rel w k (f.back w 0 op ⟨r, 0⟩) Q ∧ (signs w r f op).testBit k = e

theorem follows_gate1 (hk : k < w) (h : Rel w k f P) {g : Clifford.Gate} {q : ℕ} (ok : clear w r f (.gate1 g q) = true) : Follows w k r f (.gate1 g q) P := by
  simp only [clear, Bool.and_eq_true, List.all_eq_true, List.mem_range, Nat.beq_eq, Bool.not_eq_true'] at ok
  obtain ⟨zero, ok⟩ := ok
  have lt := bitsAt_lt (w := w) (f := f) (k := k) q
  have next (s : ℕ) : bitsAt w (f.back w 0 (.gate1 g q) ⟨r, 0⟩) k s = if s = q then (pull g (bitsAt w f k q)).1 else bitsAt w f k s := by
    rw [Flat.back, bitsAt_put₁ (R' := f.recs) (of₁_lt ..) (of₁_lt ..), sees_one, sees_one, ok _ lt]; rfl
  have sign : (signs w r f (.gate1 g q)).testBit k = (pull g (bitsAt w f k q)).2 := by
    rw [signs, testBit_fold (m := bitsAt w f k q) _ (turned_nodup g 4) fun i hi => testBit_having hk (turned_lt hi) q, turned_mem lt]
  have small : (pull g (bitsAt w f k q)).1 < 4 := by
    have := next q; rw [if_pos rfl] at this; rw [← this]; exact bitsAt_lt q
  unfold Follows stepBack
  simp only [records, Bool.false_and, Bool.false_eq_true, if_false]
  split
  · rename_i un
    have none : look P q = 0 := look_none fun a ha => by simpa [Op.touches] using List.all_eq_true.1 un a ha
    have at0 : bitsAt w f k q = 0 := by rw [← h.same, none]
    refine ⟨P, false, rfl, ⟨h.distinct, h.full, fun s => ?_⟩, by rw [sign, at0, zero]⟩
    rw [next, at0, h.same]; split
    · rename_i e; rw [e, at0, ok 0 (by decide)]; simp [pulled₁, sees]
    · rfl
  · refine ⟨_, _, rfl, ⟨distinct_on (distinct_off h.distinct) fun b hb => (off_mem.1 hb).2, full_on (h.same q ▸ small) (full_off h.full), fun s => ?_⟩, by rw [sign, h.same]⟩
    rw [look_on (h.same q ▸ small) (by rw [look_off_eq, if_pos rfl]), next, look_off_eq, h.same, h.same]
    split <;> rfl

theorem follows_gate2 (hk : k < w) (h : Rel w k f P) {g : Clifford.Gate} {a b : ℕ} (ok : clear w r f (.gate2 g a b) = true) : Follows w k r f (.gate2 g a b) P := by
  simp only [clear, Bool.and_eq_true, List.all_eq_true, List.mem_range, Nat.beq_eq, Bool.not_eq_true'] at ok
  obtain ⟨ab, zero, ok⟩ := ok
  have ab : a ≠ b := fun e => by simp [e] at ab
  have la := bitsAt_lt (w := w) (f := f) (k := k) a
  have lb := bitsAt_lt (w := w) (f := f) (k := k) b
  set m := bitsAt w f k a + 4 * bitsAt w f k b with hm
  have lt : m < 16 := by omega
  have next (s : ℕ) : bitsAt w (f.back w 0 (.gate2 g a b) ⟨r, 0⟩) k s = if s = b then (pull g m).1 / 4 else if s = a then (pull g m).1 % 4 else bitsAt w f k s := by
    have l0 : pulled₁ g m < 4 := by
      unfold pulled₁; have := (sees (g.image.getD 1 0) m).toNat_le; have := (sees (g.image.getD 0 0) m).toNat_le; omega
    rw [Flat.back, bitsAt_put₁ (R' := f.recs) (of₂_lt ..) (of₂_lt ..), bitsAt_put₁ (R' := f.recs) (of₂_lt ..) (of₂_lt ..), sees_two, sees_two, sees_two, sees_two,
      ok _ lt, ← hm, pulled₂, show (pulled₁ g m + 4 * ((sees (g.image.getD 3 0) m).toNat + 2 * (sees (g.image.getD 2 0) m).toNat)) / 4 =
        (sees (g.image.getD 3 0) m).toNat + 2 * (sees (g.image.getD 2 0) m).toNat by omega,
      show (pulled₁ g m + 4 * ((sees (g.image.getD 3 0) m).toNat + 2 * (sees (g.image.getD 2 0) m).toNat)) % 4 = pulled₁ g m by omega]
    rfl
  have sign : (signs w r f (.gate2 g a b)).testBit k = (pull g m).2 := by
    rw [signs, testBit_fold (m := m) _ (turned_nodup g 16) fun i hi => ?_, turned_mem lt]
    have := turned_lt hi
    rw [Nat.testBit_and, testBit_having hk (Nat.mod_lt _ (by decide)), testBit_having hk (by omega), ← Bool.decide_and]
    exact decide_eq_decide.2 (by omega)
  have small : (pull g m).1 / 4 < 4 := by
    have := next b; rw [if_pos rfl] at this; rw [← this]; exact bitsAt_lt b
  have small' : (pull g m).1 % 4 < 4 := Nat.mod_lt _ (by decide)
  unfold Follows stepBack
  simp only [records, Bool.false_and, Bool.false_eq_true, if_false]
  split
  · rename_i un
    have none (q : ℕ) (hq : q = a ∨ q = b) : bitsAt w f k q = 0 := by
      rw [← h.same]
      refine look_none fun c hc e => ?_
      have := List.all_eq_true.1 un c hc
      rcases hq with rfl | rfl <;> simp [Op.touches, e] at this
    have at0 : m = 0 := by rw [hm, none a (.inl rfl), none b (.inr rfl)]
    have p0 : (pull g 0).1 = 0 := by rw [ok 0 (by decide)]; simp [pulled₂, pulled₁, sees]
    refine ⟨P, false, rfl, ⟨h.distinct, h.full, fun s => ?_⟩, by rw [sign, at0, zero]⟩
    rw [next, at0, h.same, p0]; split
    · rename_i e; rw [e, none b (.inr rfl)]
    · split
      · rename_i e; rw [e, none a (.inl rfl)]
      · rfl
  · have e : look P a + 4 * look P b = m := by rw [h.same, h.same]
    simp only [e]
    have apartb : ∀ c ∈ off (off P a) b, c.qubit ≠ b := fun c hc => (off_mem.1 hc).2
    have aparta : ∀ c ∈ off (off P a) b, c.qubit ≠ a := fun c hc => (off_mem.1 (off_mem.1 hc).1).2
    refine ⟨_, _, rfl, ⟨distinct_on (distinct_on (distinct_off (distinct_off h.distinct)) apartb) fun c hc => (on_mem hc).elim (· ▸ ab.symm) (aparta c),
      full_on small' (full_on small (full_off (full_off h.full))), fun s => ?_⟩, sign⟩
    have at_b : look (off (off P a) b) b = 0 := by rw [look_off_eq, if_pos rfl]
    have at_a : look (on b ((pull g m).1 / 4) (off (off P a) b)) a = 0 := by rw [look_on small at_b, if_neg ab, look_off_eq, if_neg ab, look_off_eq, if_pos rfl]
    rw [look_on small' at_a, look_on small at_b, look_off_eq, look_off_eq, next, h.same]
    by_cases sa : s = a <;> by_cases sb : s = b <;> simp_all

theorem follows_reset (h : Rel w k f P) {a : Factor} (ok : clear w r f (.reset a) = true) : Follows w k r f (.reset a) P := by
  simp only [clear, Bool.and_eq_true, Nat.beq_eq] at ok
  obtain ⟨some, ok⟩ := ok
  have com : apart (look P a.qubit) (Factor.bits a) = false := by
    have := testBit_of (w := w) (k := k) (f := f) [a]
    rw [ok, Nat.zero_testBit, List.foldr_cons, List.foldr_nil, Bool.xor_false, ← h.same] at this; exact this.symm
  have two : look P a.qubit = 0 ∨ look P a.qubit = Factor.bits a := by
    have key : ∀ m < 4, ∀ x z : Bool, (x || z) = true → apart m (x.toNat + 2 * z.toNat) = false → m = 0 ∨ m = x.toNat + 2 * z.toNat := by decide
    exact key _ look_lt _ _ some com
  have next (s : ℕ) : bitsAt w (f.back w 0 (.reset a) ⟨r, 0⟩) k s = if s = a.qubit then 0 else bitsAt w f k s := by
    rw [Flat.back, bitsAt_put₁ (R' := f.recs) (Nat.two_pow_pos w) (Nat.two_pow_pos w)]; simp
  unfold Follows stepBack
  simp only [records, Bool.false_and, Bool.false_eq_true, if_false, signs, Nat.zero_testBit]
  split
  · rename_i un
    have none : look P a.qubit = 0 := look_none fun c hc => by simpa [Op.touches] using List.all_eq_true.1 un c hc
    refine ⟨P, false, rfl, ⟨h.distinct, h.full, fun s => ?_⟩, rfl⟩
    rw [next, h.same]; split
    · rename_i e; rw [e, ← h.same, none]
    · rfl
  · rename_i un
    have eq : look P a.qubit = Factor.bits a := two.resolve_left fun e => un (List.all_eq_true.2 fun c hc => by
      have : c.qubit ≠ a.qubit := fun q => h.full c hc (by rw [← look_mem h.distinct hc, q, e])
      simpa [Op.touches] using this)
    rw [if_pos eq]
    refine ⟨_, _, rfl, ⟨distinct_off h.distinct, full_off h.full, fun s => ?_⟩, rfl⟩
    rw [look_off_eq, next, h.same]

/-! ### Measurements -/

theorem times_look : ∀ {N P : Product}, N.distinct → (∀ a ∈ P, Factor.bits a ≠ 0) → (∀ a ∈ N, turn (look P a.qubit) (Factor.bits a) = 0) →
    (times P N).2 = 0 ∧ (∀ q, look (times P N).1 q = look P q ^^^ look N q) ∧ ∀ a ∈ (times P N).1, Factor.bits a ≠ 0
  | [], P, _, full, _ => ⟨rfl, fun q => by simp [times, look], full⟩
  | a :: N, P, d, full, h => by
    obtain ⟨h', d'⟩ := List.nodup_cons.1 (of_decide_eq_true d)
    have small : look P a.qubit ^^^ Factor.bits a < 4 := Nat.xor_lt_two_pow (n := 2) look_lt (bits_lt a)
    have look' (r : ℕ) : look (on a.qubit (look P a.qubit ^^^ Factor.bits a) (off P a.qubit)) r = if r = a.qubit then look P a.qubit ^^^ Factor.bits a else look P r := by
      rw [look_on small (by rw [look_off_eq, if_pos rfl]), look_off_eq]; split <;> rfl
    obtain ⟨h1, h2, h3⟩ := times_look (N := N) (P := on a.qubit (look P a.qubit ^^^ Factor.bits a) (off P a.qubit)) (decide_eq_true d') (full_on small (full_off full))
      fun b hb => by rw [look', if_neg fun e => h' (List.mem_map.2 ⟨b, hb, e⟩)]; exact h b (List.mem_cons_of_mem _ hb)
    refine ⟨by rw [times, h1, h a List.mem_cons_self], fun q => ?_, h3⟩
    rw [times, h2, look', look_cons]
    by_cases e : q = a.qubit
    · subst e; rw [if_pos rfl, if_pos rfl, look_none fun b hb e => h' (List.mem_map.2 ⟨b, hb, e⟩), Nat.xor_zero]
    · rw [if_neg e, if_neg fun h => e h.symm]

theorem bitsAt_anti {v : ℕ} (hv : v < 2 ^ w) : ∀ {N : Product}, N.distinct → ∀ q, bitsAt w (f.anti w N v) k q = if v.testBit k then bitsAt w f k q ^^^ look N q else bitsAt w f k q
  | [], _, q => by simp [Flat.anti, look]
  | a :: N, d, q => by
    obtain ⟨h', d'⟩ := List.nodup_cons.1 (of_decide_eq_true d)
    have ih := bitsAt_anti hv (N := N) (decide_eq_true d') q
    have key : ∀ (x z c b b' : Bool), (((if x then c ^^ b else b)).toNat + 2 * ((if z then c ^^ b' else b')).toNat) =
        if c then (b.toNat + 2 * b'.toNat) ^^^ (x.toNat + 2 * z.toNat) else b.toNat + 2 * b'.toNat := by decide
    show bitsAt w { f.anti w N v with
      x := if a.z then putAt w (f.anti w N v).x a.qubit (v ^^^ got w (f.anti w N v).x a.qubit) else (f.anti w N v).x
      z := if a.x then putAt w (f.anti w N v).z a.qubit (v ^^^ got w (f.anti w N v).z a.qubit) else (f.anti w N v).z } k q = _
    have one (b : Bool) (n : ℕ) : (got w (if b then putAt w n a.qubit (v ^^^ got w n a.qubit) else n) q).testBit k =
        if q = a.qubit then (if b then v.testBit k ^^ (got w n q).testBit k else (got w n q).testBit k) else (got w n q).testBit k := by
      cases b
      · simp
      · rw [if_pos rfl, got_putAt _ _ (Nat.xor_lt_two_pow hv (got_lt ..))]; split
        · rename_i e; rw [e]; simp
        · rfl
    rw [look_cons]
    by_cases e : q = a.qubit
    · rw [look_none fun b hb e' => h' (List.mem_map.2 ⟨b, hb, e'.trans e⟩), Nat.xor_zero, ite_self] at ih
      rw [if_pos e.symm, ← ih, Factor.bits, bitsAt, one, one, if_pos e, if_pos e, key]; rfl
    · rw [if_neg (show ¬ a.qubit = q from fun h => e h.symm), ← ih, bitsAt, one, one, if_neg e, if_neg e]; rfl

theorem follows_measure (h : Rel w k f P) {neg : Bool} (ok : clear w r f (.measure neg N) = true) : Follows w k r f (.measure neg N) P := by
  simp only [clear, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true] at ok
  obtain ⟨d, all, each⟩ := ok
  have next := bitsAt_anti (f := f) (k := k) (got_lt (w := w) f.recs r) d
  have sign : (signs w r f (.measure neg N)).testBit k = (neg && (got w f.recs r).testBit k) := by unfold signs; cases neg <;> simp
  have com : P.anti (Frame.ofProduct N) = false := by rw [h.anti, all, Nat.zero_testBit]
  unfold Follows stepBack
  simp only [records, Bool.true_and]
  cases c : (got w f.recs r).testBit k
  · rw [c] at sign next
    rw [Bool.and_false] at sign
    have same : Rel w k (f.back w 0 (.measure neg N) ⟨r, 0⟩) P := ⟨h.distinct, h.full, fun q => by rw [Flat.back, next, h.same]; simp⟩
    simp only [Bool.false_eq_true, if_false, com]
    split <;> exact ⟨P, false, rfl, same, sign⟩
  · rw [c] at sign next
    simp only [if_true] at next ⊢
    have one : ∀ a ∈ N, turn (look P a.qubit) (Factor.bits a) = 0 := fun a ha => by
      have e := congrArg (·.testBit k) (each a ha)
      simp only [Nat.testBit_and, c, Bool.true_and, Nat.zero_testBit, testBit_of, List.foldr_cons, List.foldr_nil, Bool.xor_false, ← h.same] at e
      have key : ∀ m < 4, ∀ b < 4, apart m b = false → turn m b = 0 := by decide
      exact key _ look_lt _ (bits_lt a) e
    obtain ⟨t0, t1, t2⟩ := times_look d h.full one
    have d' := (times_right (N := N) h.distinct).2.1
    have com' : (times P N).1.anti (Frame.ofProduct N) = false := by
      rw [← com, anti_look d', anti_look h.distinct]
      have key : ∀ m < 4, ∀ b < 4, apart (m ^^^ b) b = apart m b := by decide
      have go : ∀ l : Product, (∀ a ∈ l, a ∈ N) → l.foldr (fun a b => apart (look (times P N).1 a.qubit) (Factor.bits a) ^^ b) false =
          l.foldr (fun a b => apart (look P a.qubit) (Factor.bits a) ^^ b) false := fun l hl => by
        induction l with
        | nil => rfl
        | cons a l ih => rw [List.foldr_cons, List.foldr_cons, ih fun b hb => hl b (List.mem_cons_of_mem _ hb), t1, look_mem d (hl a List.mem_cons_self), key _ look_lt _ (bits_lt a)]
      exact go N fun _ h => h
    simp only [t0, com', Nat.zero_mod, show ((0 : ℕ) == 1) = false from rfl, Bool.or_false, Bool.false_eq_true, if_false]
    refine ⟨_, _, rfl, ⟨d', t2, fun q => by rw [t1, h.same]; exact (next q).symm⟩, ?_⟩
    rw [sign]; cases neg <;> rfl

theorem follows (hk : k < w) (h : Rel w k f P) {op : Op} (ok : clear w r f op = true) : Follows w k r f op P := by
  cases op with
  | gate1 g q => exact follows_gate1 hk h ok
  | gate2 g a b => exact follows_gate2 hk h ok
  | measure neg N => exact follows_measure h ok
  | reset a => exact follows_reset h ok
  | _ => cases ok
end

/-! ### The whole circuit -/

section
variable {w k R : ℕ} {M : List ℕ}

/-- The numbers `a` belong to the operator of `M` at the place `p`; the circuit `c` is after it. -/
structure At (w k R : ℕ) (M : List ℕ) (c : List Op) (p : Pos) (a : All) : Prop where
  recs : p.recs = a.r
  found : ∃ P e, back M c p = some (P, e) ∧ Rel w k ⟨a.x, a.z, R⟩ P ∧ a.s.testBit k = e

theorem back_recs (op : Op) (p : Pos) (f : Flat) : clear w p.recs f op = true → (f.back w 0 op p).recs = f.recs := by
  cases op <;> intro ok <;> first | rfl | cases ok | skip
  rename_i neg N
  show (f.anti w N _).recs = _
  generalize got w f.recs p.recs = v
  clear ok
  induction N with
  | nil => rfl
  | cons a N ih => exact ih

theorem go_right (hk : k < w) (hR : ∀ i, (got w R i).testBit k = xorOf M (· == i)) : ∀ {l : List Op} {a b : All}, go w R l a = some b →
    ∀ {c : List Op} {p : Pos}, At w k R M c (after l.reverse p) a → At w k R M (l.reverse ++ c) p b
  | [], a, b, h, c, p, at' => by cases h; exact at'
  | op :: l, a, b, h, c, p, at' => by
    rw [List.reverse_cons, after_append] at at'
    rw [List.reverse_cons, List.append_assoc]
    obtain ⟨recs, P, e, h1, h2, h3⟩ := at'
    generalize hq : after l.reverse p = q at recs h1
    change (op.next q).recs = a.r at recs
    change back M c (op.next q) = some (P, e) at h1
    have hr : (if records op then a.r - 1 else a.r) = q.recs := by
      rw [← recs, records_next]; split <;> simp
    simp only [go, now_is, hr] at h
    rw [Bool.cond_eq_ite] at h
    split_ifs at h with ok
    obtain ⟨Q, e', f1, f2, f3⟩ := follows hk h2 ok
    refine go_right hk hR h ⟨by rw [hq], Q, e' ^^ e, ?_, ?_, ?_⟩
    · rw [hq]
      show ((back M c (op.next q)).bind fun r => _) = _
      rw [h1, Option.bind_some, ← hR]
      show (stepBack op (records op && (got w R q.recs).testBit k) P).map _ = _
      rw [show (got w R q.recs).testBit k = (got w (Flat.mk a.x a.z R).recs q.recs).testBit k from rfl, f1]; rfl
    · refine ⟨f2.distinct, f2.full, fun s => (f2.same s).trans ?_⟩; rfl
    · show (a.s ^^^ _).testBit k = _
      rw [Nat.testBit_xor, h3, f3, Bool.xor_comm]

theorem goes_right (hk : k < w) (hR : ∀ i, (got w R i).testBit k = xorOf M (· == i)) : ∀ {L : List (List Op)} {a b : All}, goes w R L a = some b →
    ∀ {c : List Op} {p : Pos}, At w k R M c (after L.reverse.flatten p) a → At w k R M (L.reverse.flatten ++ c) p b
  | [], a, b, h, c, p, at' => by cases h; exact at'
  | l :: L, a, b, h, c, p, at' => by
    rw [goes] at h
    split at h
    · rename_i a' h'
      rw [List.reverse_cons, List.flatten_append, List.flatten_singleton] at at' ⊢
      rw [List.append_assoc]
      rw [after_append] at at'
      have := go_right hk hR h' (c := c) (p := after L.reverse.flatten p) (by rwa [List.reverse_reverse])
      rw [List.reverse_reverse] at this
      exact goes_right hk hR h this
    · cases h

theorem count_right : ∀ {c : List Op} {p : Pos}, count c p.recs = (after c p).recs
  | [], _ => rfl
  | op :: c, p => by rw [count, now_is, ← records_next]; exact count_right (c := c) (p := op.next p)
theorem counts_right : ∀ {L : List (List Op)} {p : Pos}, counts L p.recs = (after L.flatten p).recs
  | [], _ => rfl
  | l :: L, p => by rw [counts, now_is, count_right, List.flatten_cons, after_append]; exact counts_right

theorem testBit_got' {a i : ℕ} (hk : k < w) : (got w a i).testBit k = a.testBit (i * w + k) := by rw [testBit_got]; simp [hk]

theorem comparedIn_right (hk : k < w) (i : ℕ) : ∀ {Ms : List (List ℕ)} {j a : ℕ}, j + Ms.length ≤ w →
    (comparedIn w Ms j a).testBit (i * w + k) = (a.testBit (i * w + k) ^^ (decide (j ≤ k) && xorOf (Ms.getD (k - j) []) (· == i)))
  | [], j, a, _ => by simp [comparedIn, xorOf]
  | M :: Ms, j, a, h => by
    rw [List.length_cons] at h
    have one : (M.foldr (fun m a => a ^^^ (1 <<< (m * w + j))) a).testBit (i * w + k) = (a.testBit (i * w + k) ^^ (decide (j = k) && xorOf M (· == i))) := by
      induction M with
      | nil => simp [xorOf]
      | cons m M ih =>
        rw [List.foldr_cons, Nat.testBit_xor, ih, Nat.one_shiftLeft, Nat.testBit_two_pow, Bool.xor_assoc]
        have : (m * w + j = i * w + k) ↔ (j = k ∧ m = i) := by
          constructor
          · intro e
            rcases lt_trichotomy m i with h | rfl | h
            · have := Nat.mul_le_mul_right w (Nat.succ_le_of_lt h); rw [Nat.succ_mul] at this; omega
            · exact ⟨by omega, rfl⟩
            · have := Nat.mul_le_mul_right w (Nat.succ_le_of_lt h); rw [Nat.succ_mul] at this; omega
          · rintro ⟨rfl, rfl⟩; rfl
        rw [show xorOf (m :: M) (· == i) = ((m == i) ^^ xorOf M (· == i)) from rfl]
        simp only [this]
        by_cases jk : j = k
        · by_cases mi : m = i
          · simp [jk, mi, Bool.xor_comm]
          · simp [jk, mi, beq_false_of_ne mi]
        · simp [jk]
    rw [comparedIn, now_is, comparedIn_right hk i (by omega), one, Bool.xor_assoc]
    congr 1
    rcases lt_trichotomy j k with h | rfl | h
    · rw [show k - j = (k - (j + 1)) + 1 by omega, List.getD_cons_succ]; simp [h.ne, h.le, h]
    · simp
    · simp [h.ne', show ¬ j ≤ k by omega, show ¬ j + 1 ≤ k by omega]

theorem operator_perm (hk : k < w) {a : All} {P : Product} (h : Rel w k ⟨a.x, a.z, R⟩ P) : P.Perm (operator w a k) := by
  have none (q : ℕ) (hq : (max a.x a.z).log2 / w + 1 ≤ q) : bitsAt w ⟨a.x, a.z, 0⟩ k q = 0 := by
    have big : max a.x a.z < 2 ^ (q * w) := by
      refine Nat.lt_log2_self.trans_le (Nat.pow_le_pow_right (by decide) ?_)
      have := Nat.lt_div_mul_add (a := (max a.x a.z).log2) (b := w) (by omega)
      have := Nat.mul_le_mul_right w hq
      rw [Nat.succ_mul] at this; omega
    have zero {n : ℕ} (hn : n ≤ max a.x a.z) : got w n q = 0 := by rw [got, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (hn.trans_lt big), Nat.zero_mod]
    simp [bitsAt, zero (le_max_left ..), zero (le_max_right ..)]
  have mem (b : Factor) : b ∈ operator w a k ↔ bitsAt w ⟨a.x, a.z, 0⟩ k b.qubit = Factor.bits b ∧ Factor.bits b ≠ 0 := by
    simp only [operator, List.mem_filterMap, List.mem_range]
    constructor
    · rintro ⟨q, -, e⟩
      split at e
      · cases e
      · rename_i ne
        rw [Option.some.injEq] at e; subst e
        simp only [Factor.bits, two_bits _ (bitsAt_lt q)]; exact ⟨trivial, ne⟩
    · rintro ⟨e, ne⟩
      refine ⟨b.qubit, Nat.lt_of_not_le fun h => ne (e ▸ none _ h), ?_⟩
      rw [if_neg (by rw [e]; exact ne), e, (bits_x b).1, (bits_x b).2]
  refine (List.perm_ext_iff_of_nodup (List.Nodup.of_map _ (of_decide_eq_true h.distinct)) ?_).2 fun b => ?_
  · refine List.Nodup.filterMap (fun q q' b hb hb' => ?_) List.nodup_range
    simp only [Option.mem_def] at hb hb'
    split at hb <;> [cases hb; skip]
    split at hb' <;> [cases hb'; skip]
    exact congrArg Factor.qubit (Option.some.inj (hb.trans hb'.symm))
  · rw [mem]
    have e : bitsAt w ⟨a.x, a.z, 0⟩ k b.qubit = look P b.qubit := (h.same b.qubit).symm
    rw [e]
    refine ⟨fun hb => ⟨look_mem h.distinct hb, h.full b hb⟩, fun ⟨e, ne⟩ => ?_⟩
    unfold look at e
    split at e
    · rename_i c hc
      have q := List.find?_some hc
      have m := List.mem_of_find?_eq_some hc
      obtain ⟨q1, x1, z1⟩ := b; obtain ⟨q2, x2, z2⟩ := c
      obtain rfl : q2 = q1 := by simpa using q
      cases x1 <;> cases z1 <;> cases x2 <;> cases z2 <;> first | exact m | (simp [Factor.bits] at e)
    · exact absurd e.symm ne

/-- **What the walk says is what `knows` finds**, for each comparison. -/
theorem knowsAll_right {start : SignSums} {c : List (List Op)} {Ms : List (List ℕ)} {no : ℕ → Bool} (h : knowsAll start c Ms no = true) :
    ∀ k (hk : k < Ms.length), knows start c.flatten Ms[k] (no k) = true := by
  intro k hk
  unfold knowsAll at h
  split at h
  · cases h
  rename_i a found
  have hR (i : ℕ) : (got Ms.length (comparedIn Ms.length Ms 0 0) i).testBit k = xorOf Ms[k] (· == i) := by
    rw [testBit_got' hk, comparedIn_right hk i (by omega)]
    simp [hk]
  have := goes_right (M := Ms[k]) hk hR found (c := []) (p := ⟨start.length, 0⟩) (by
    rw [List.reverse_reverse]
    refine ⟨(counts_right (L := c) (p := ⟨start.length, 0⟩)).symm, [], false, rfl, ⟨rfl, by simp, fun q => ?_⟩, by simp⟩
    simp [look, bitsAt, got])
  rw [List.reverse_reverse, List.append_nil] at this
  obtain ⟨-, P, e, h1, h2, h3⟩ := this
  have all := List.all_eq_true.1 h (Ms[k], k) (List.mem_zipIdx_iff_getElem?.2 (by simp [hk]))
  unfold knows
  rw [h1]
  refine List.any_eq_true.2 ?_
  obtain ⟨l, hl, hp⟩ := List.any_eq_true.1 all
  rw [Bool.and_eq_true] at hp
  exact ⟨l, hl, by rw [Bool.and_eq_true, ← h3]; exact ⟨List.isPerm_iff.2 ((List.isPerm_iff.1 hp.1).trans (operator_perm hk h2).symm), hp.2⟩⟩
end
end LogicalQ.Noise.Back

namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

/-- **The check for `Asked.known`**, with one walk for all comparisons -/
def Asked.walk (A : Asked) (start : SignSums) (c : List Step) (Ps : List Product) : Bool :=
  let l := c.map fun s => s.first ++ s.second
  let base := Back.counts l start.length
  Back.knowsAll start (l ++ [Ps.map (Op.measure false)]) (A.bits ++ A.parts.map fun u => u.operators.map (base + ·) ++ u.results) A.sign

theorem Asked.known_of {A : Asked} {start : SignSums} {c : List Step} {Ps : List Product} (h : A.walk start c Ps = true) : A.known start c Ps = true := by
  have all : (c.map fun s => s.first ++ s.second).flatten = allOps c := by rw [allOps, List.flatMap_def]
  have pads : after (start.map fun _ => (.pad false : Op)) = ⟨start.length, 0⟩ := by
    have (l : SignSums) (p : Pos) : after (l.map fun _ => (.pad false : Op)) p = ⟨p.recs + l.length, p.dets⟩ := by
      induction l generalizing p with
      | nil => rfl
      | cons a l ih => rw [List.map_cons, show after (_ :: _) p = after _ (Op.next (.pad false) p) from rfl, ih, List.length_cons]; simp [Op.next]; omega
    rw [this]; simp
  have base : Back.counts (c.map fun s => s.first ++ s.second) start.length = (after ((start.map fun _ => (.pad false : Op)) ++ allOps c)).recs := by
    rw [after_append, pads, ← all]; exact Back.counts_right (p := ⟨start.length, 0⟩)
  have h := Back.knowsAll_right h
  rw [List.flatten_append, all, List.flatten_singleton, base] at h
  simp only [Asked.known, Bool.and_eq_true, List.all_eq_true]
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hl
    have := h k (by simp; omega)
    simpa [Asked.sign, show ¬ A.bits.length ≤ k by omega, List.getElem_append_left hk] using this
  · obtain ⟨hk, e⟩ := List.getElem?_eq_some_iff.1 (List.mem_zipIdx_iff_getElem?.1 hu)
    have := h (A.bits.length + u.2) (by simp; omega)
    simpa [Asked.sign, hk, e] using this

end LogicalQ.Noise

namespace LogicalQ
open Noise
variable {n : ℕ}

/-- Without errors all bits that the decoder gets, and all parts of the event, have the value 0, whatever `x` is.  The results can be random. -/
def Found.known (f : Found) (e : Experiment n) : Bool := match e.signs, steps f.given (clean (unroll e.circuit)) with
  | some start, some c => f.asked.settledAll start c f.operators || f.asked.known start c f.operators
  | _, _ => false

/-- `Found.known`, with one walk for all comparisons -/
def Found.walk (f : Found) (e : Experiment n) : Bool := match e.signs, steps f.given (clean (unroll e.circuit)) with
  | some start, some c => f.asked.walk start c f.operators
  | _, _ => false
theorem Found.known_of {f : Found} {e : Experiment n} (h : f.walk e = true) : f.known e = true := by
  unfold Found.walk at h
  unfold Found.known
  split
  · rename_i h1 h2; simp only [h1, h2] at h; rw [Asked.known_of h, Bool.or_true]
  · rename_i no; split at h <;> [exact (no _ _ ‹_› ‹_›).elim; cases h]
end LogicalQ

namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

/-! ## Examples -/
section
private def gate (name : String) : Clifford.Gate := (table.find? (·.name == name)).getD ⟨"", 0, 0, [], [], 0⟩
private def z (q : ℕ) : Op := .measure false [⟨q, false, true⟩]
private def zero (q : ℕ) : Op := .reset ⟨q, false, true⟩
private def pair : List (List Op) := [[zero 0, zero 1], [.gate1 (gate "H") 0], [.gate2 (gate "CX") 0 1], [z 0, z 1]]
/-- Two results that are equal, and one of them alone, which is random -/
example : (Back.knowsAll [([], ⟨0, false⟩)] pair [[1, 2], [], [2, 1]], Back.knowsAll [([], ⟨0, false⟩)] pair [[1, 2], [1]]) = (true, false) := by decide +kernel
/-- After `X` they are different. -/
example : Back.knowsAll [([], ⟨0, false⟩)] (pair.take 3 ++ [[.gate1 (gate "X") 1], [z 0, z 1]]) [[1, 2]] = false := by decide +kernel
/-- `S·S = Z` gives a sign: `|+⟩` becomes `|−⟩`, and `H` makes `|1⟩` of it. -/
example : ([1, 2, 4].map fun k => Back.knowsAll [([], ⟨0, false⟩)] ([[zero 0], [.gate1 (gate "H") 0]] ++ List.replicate k [.gate1 (gate "S") 0] ++ [[.gate1 (gate "H") 0], [z 0]]) [[1]]) =
    [false, false, true] := by decide +kernel
/-- A block that starts with the value `x` of `Z₀Z₁` keeps it. -/
example : ([[1, 2], [2]].map fun M => Back.knowsAll [([], ⟨0, false⟩), ([⟨0, false, true⟩, ⟨1, false, true⟩], ⟨1, false⟩)]
    [[zero 2], [.gate2 (gate "CX") 0 2], [.gate2 (gate "CX") 1 2], [z 2]] [M]) = [true, false] := by decide +kernel
end
end LogicalQ.Noise
