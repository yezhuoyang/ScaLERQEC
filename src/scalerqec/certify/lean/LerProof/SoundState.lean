import LerProof.SoundCycles
/-!
# Changing and reading the number of a state

The search stores a state as one number, see `Layout.code`.  It changes this number by a few additions and subtractions,
and it looks at some of its bits.  This file proves that both have the right meaning.

* **Changes.**  An edge is locked: its flag is subtracted (`Stores.lock`).  An edge `j` is used: its flag is subtracted, and
  what is added for its observables and the units of all its detectors.  A detector that was violated before is not violated
  afterwards.  So twice its unit is too much, and `number_use` says how much this is for all of them together.
* **Reading.**  At most 80 edges are used, and each of them has at most seven detectors.  So the number is a row of fields
  that do not run into each other.  This stays true if small numbers are added to the fields (`Stores.reads`), and `Reads`
  says what each bit means then.
* **Counting.**  All powers of `2 ^ w` have the remainder 1 modulo `2 ^ w - 1`.  So a remainder counts flags (`Reads.flags`).
-/
namespace LerProof
open DecoderProof
open Graph
namespace Forest
namespace Layout

/-! ## Sums -/

/-- A sum is zero if and only if all its terms are. -/
private theorem tot_eq_zero {n : Nat} {f : Nat → Nat} : tot n f = 0 ↔ ∀ i < n, f i = 0 := by
  induction n with
  | zero => simp [tot]
  | succ n ih => simp [tot, ih, Nat.forall_lt_succ_right, and_comm]

/-- Two sums that differ in one term, which is `a` in one of them and `b` in the other. -/
theorem tot_change {n i a b : Nat} (hi : i < n) {f g : Nat → Nat} (h : ∀ j ≠ i, g j = f j) (hf : f i = a) (hg : g i = b) :
    tot n g + a = tot n f + b := by
  induction n with
  | zero => omega
  | succ n ih => have := tot_congr' (m := i) fun j hj => h j (Nat.ne_of_lt hj); grind [tot]

/-- Zero has no bits. -/
theorem ones_zero (m : Nat) : ones m 0 = 0 := tot_eq_zero.2 fun i _ => by simp

/-! ## The number and its changes -/

/-- The number for the violated detectors in the mask `V`, the used edges `U` and the free edges `free`. -/
def number (X : Layout) (G : Graph) (V : Nat) (U : List Nat) (free : Nat → Bool) : Nat :=
  X.units G V + (U.map (X.flips G)).sum + tot G.length fun j => if free j then X.flag j else 0

/-- `free` without the edge `j`. -/
abbrev without (free : Nat → Bool) (j : Nat) : Nat → Bool := fun i => free i && decide (i ≠ j)

variable {X : Layout} {G : Graph} {V : Nat} {U : List Nat} {free : Nat → Bool}

/-- An edge is locked: it is no longer free. -/
theorem number_lock {j : Nat} (hj : j < G.length) (h : free j = true) :
    X.number G V U free = X.number G V U (without free j) + X.flag j := by
  have := tot_change hj (f := fun i => if free i then X.flag i else 0)
    (g := fun i => if without free j i then X.flag i else 0) (by grind) (if_pos h) (if_neg (by simp))
  simp only [number]; omega

/-- The units of two masks: a detector in both of them counts twice. -/
private theorem units_xor (V D : Nat) :
    X.units G V + X.units G D = X.units G (V ^^^ D) + 2 * X.units G (V &&& D) := by
  simp only [units]
  rw [← tot_plus, ← tot_scale, ← tot_plus]
  exact tot_congr fun c _ => by
    rw [Nat.testBit_xor, Nat.testBit_and]; cases V.testBit c <;> cases D.testBit c <;> simp; omega

/-- **An edge is used.**  Each of its detectors changes.  Those that were violated are counted twice too often. -/
theorem number_use {j : Nat} (hj : j < G.length) (h : free j = true) :
    X.number G V U free - X.flag j + (X.flips G j + X.units G (G.detsAt j))
      = X.number G (V ^^^ G.detsAt j) (j :: U) (without free j) + 2 * X.units G (V &&& G.detsAt j) := by
  have := units_xor (X := X) (G := G) V (G.detsAt j)
  rw [number_lock hj h]
  simp only [number, List.map_cons, List.sum_cons]; omega

/-- No detector is in the mask zero. -/
theorem units_zero : X.units G 0 = 0 := tot_eq_zero.2 fun _ _ => by simp

/-! ## Rows of fields -/

/-- `n` fields of `w` bits each, the first one at bit `p`. -/
private def row (p w n : Nat) (f : Nat → Nat) : Nat := tot n fun i => f i * 2 ^ (p + w * i)

/-- If no field overflows, then a number below `2 ^ p` and a row that starts at bit `p` do not run into each other. -/
private theorem row_spec {p w n low : Nat} {f : Nat → Nat} (hl : low < 2 ^ p) (hf : ∀ i < n, f i < 2 ^ w) :
    low + row p w n f < 2 ^ (p + w * n) ∧ (∀ b < p, (low + row p w n f).testBit b = low.testBit b) ∧
      ∀ i < n, ∀ b < w, (low + row p w n f).testBit (p + w * i + b) = (f i).testBit b := by
  induction n with
  | zero => exact ⟨hl, fun _ _ => rfl, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
  | succ n ih =>
    obtain ⟨lt, below, inside⟩ := ih fun i hi => hf i (by omega)
    have last := Nat.mul_le_mul_left (2 ^ (p + w * n)) (Nat.succ_le_of_lt (hf n (Nat.lt_succ_self n)))
    rw [Nat.mul_succ, ← Nat.pow_add] at last
    have split : low + row p w (n + 1) f = 2 ^ (p + w * n) * f n + (low + row p w n f) := by
      simp only [row, tot, Nat.mul_comm (f n)]; omega
    have bit := Nat.testBit_two_pow_mul_add (f n) lt
    rw [split, show p + w * (n + 1) = p + w * n + w by rw [Nat.mul_succ]; omega]
    refine ⟨by omega, fun b hb => by rw [bit, if_pos (by omega), below b hb], fun i hi b hb => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with lt | rfl
    · have := Nat.mul_le_mul_left w (Nat.succ_le_of_lt lt)
      rw [Nat.mul_succ] at this
      rw [bit, if_pos (by omega), inside i lt b hb]
    · rw [bit, if_neg (by omega), Nat.add_sub_cancel_left]

/-- Two rows are added field by field. -/
private theorem row_add (p w n : Nat) (f g : Nat → Nat) : row p w n f + row p w n g = row p w n fun i => f i + g i := by
  rw [row, row, ← tot_plus]; exact tot_congr fun i _ => (Nat.add_mul ..).symm

/-- A row where some fields have the number `a`, and the others are zero. -/
private theorem row_some (p w n a : Nat) (b : Nat → Bool) :
    (tot n fun i => if b i then a * 2 ^ (p + w * i) else 0) = row p w n fun i => a * (b i).toNat :=
  tot_congr fun i _ => by dsimp only; cases b i <;> simp

/-! ## Sets of edges -/

/-- One more edge flips one more mask of the list `ds`, which has the detectors or the observables of all edges. -/
private theorem pick_cons_picked (ds : List Nat) {j : Nat} (h : (j :: U).Nodup) :
    pick ds (picked (j :: U)) = ds.getD j 0 ^^^ pick ds (picked U) := by
  rw [pick_picked ds h, pick_picked ds (List.nodup_cons.1 h).2]; rfl

/-- Without edges no detector is violated. -/
theorem syndrome_nil : G.syndrome (picked []) = 0 := (syndrome_eq G _).trans (pick_quiet _)

/-- One more edge flips its detectors. -/
theorem syndrome_cons {j : Nat} (h : (j :: U).Nodup) :
    G.syndrome (picked (j :: U)) = G.detsAt j ^^^ G.syndrome (picked U) := by
  rw [syndrome_eq, syndrome_eq, pick_cons_picked _ h]; rfl

/-- One more edge flips its observables. -/
private theorem observables_cons {j : Nat} (h : (j :: U).Nodup) :
    G.observables (picked (j :: U)) = G.obsAt j ^^^ G.observables (picked U) := by
  rw [observables_eq, observables_eq, pick_cons_picked _ h]; rfl

/-- Each edge violates at most seven detectors. -/
theorem syndrome_small (room : X.Room G) (h : U.Nodup) :
    G.syndrome (picked U) < 2 ^ X.m ∧ ones X.m (G.syndrome (picked U)) ≤ 7 * U.length := by
  induction U with
  | nil => rw [syndrome_nil, ones_zero]; exact ⟨Nat.two_pow_pos _, Nat.le_refl 0⟩
  | cons j U ih =>
    obtain ⟨lt, le⟩ := ih (List.nodup_cons.1 h).2
    have seven : ones X.m (G.detsAt j) ≤ 7 := room.seven j
    have sum : ones X.m (G.detsAt j ^^^ G.syndrome (picked U)) ≤ ones X.m (G.detsAt j) + ones X.m (G.syndrome (picked U)) :=
      Nat.le_trans (tot_mono fun i _ => by grind) (Nat.le_of_eq (tot_plus ..))
    rw [syndrome_cons h, List.length_cons]
    exact ⟨Nat.xor_lt_two_pow (room.dets j) lt, by omega⟩

/-- A counter grows by one, or it does not.  Its lowest bit tells whether it is odd. -/
private theorem counter_more {b t : Bool} {f n : Nat} (h : f ≤ n ∧ f.testBit 0 = t) :
    1 * b.toNat + f ≤ n + 1 ∧ (1 * b.toNat + f).testBit 0 = (b ^^ t) := by
  cases b <;> grind [Nat.testBit_two_pow_add_eq]

/-- What the used edges add for the observables: a counter for each of them, which is odd if the observable is flipped. -/
private theorem flips_row (room : X.Room G) (h : U.Nodup) : ∃ f, (U.map (X.flips G)).sum = row X.po 8 X.k f ∧
    G.observables (picked U) < 2 ^ X.k ∧
    ∀ i, f i ≤ U.length ∧ (f i).testBit 0 = (G.observables (picked U)).testBit i := by
  induction U with
  | nil =>
    have none : G.observables (picked []) = 0 := (observables_eq G _).trans (pick_quiet _)
    rw [none]
    exact ⟨fun _ => 0, by simp [row, tot_zero], Nat.two_pow_pos _, fun i => ⟨Nat.le_refl 0, by simp⟩⟩
  | cons j U ih =>
    obtain ⟨f, sum, lt, hf⟩ := ih (List.nodup_cons.1 h).2
    have next := observables_cons (G := G) h
    refine ⟨fun i => 1 * ((G.obsAt j).testBit i).toNat + f i, ?_, next ▸ Nat.xor_lt_two_pow (room.obs j) lt, fun i => ?_⟩
    · rw [← row_add, ← row_some, List.map_cons, List.sum_cons, sum]; simp only [flips, Nat.one_mul]
    · rw [next, Nat.testBit_xor, List.length_cons]; exact counter_more (hf i)

/-! ## Reading -/

/-- The number of violated detectors of the edge `j`. -/
def hits (X : Layout) (G : Graph) (V j : Nat) : Nat := ones X.m (G.detsAt j &&& V)

/-- The field of the edge `j`: the number of its violated detectors, plus 8 if it is free. -/
def field (X : Layout) (G : Graph) (V : Nat) (free : Nat → Bool) (j : Nat) : Nat := 8 * (free j).toNat + X.hits G V j

/-- An edge has at most seven violated detectors. -/
theorem hits_le (room : X.Room G) (V j : Nat) : X.hits G V j ≤ 7 :=
  Nat.le_trans (tot_mono fun i _ => by grind) (room.seven j)

/-- The units of the violated detectors among the first `m`: their number, a sum of tags, a bit for each of them, and for
each edge the number of those that it has. -/
private theorem units_row (room : X.Room G) (m : Nat) : ∃ tags ≤ 2 ^ 38 * ones m V,
    (tot m fun c => if V.testBit c then X.unit G c else 0) = ones m V + 2 ^ 16 * tags
      + row 64 1 m (fun c => (V.testBit c).toNat) + row X.pe X.w G.length fun j => ones m (G.detsAt j &&& V) := by
  induction m with
  | zero => exact ⟨0, Nat.zero_le _, by simp [ones, tot, row, tot_zero]⟩
  | succ m ih =>
    obtain ⟨tags, small, ih⟩ := ih
    have edges : (row X.pe X.w G.length fun j => ones (m + 1) (G.detsAt j &&& V)) =
        (tot G.length fun j => if (G.detsAt j).testBit m && V.testBit m then 1 * 2 ^ (X.pe + X.w * j) else 0)
          + row X.pe X.w G.length fun j => ones m (G.detsAt j &&& V) := by
      rw [row_some, row_add]; simp only [ones, tot, Nat.testBit_and, Nat.one_mul]
    have := room.tags m
    rw [edges, show ones (m + 1) V = (V.testBit m).toNat + ones m V from rfl, row]
    simp only [tot, ih, row]
    cases V.testBit m
    · exact ⟨tags, by simpa using small, by simp [tot_zero]⟩
    · exact ⟨X.tag m + tags, by simp only [Bool.toNat_true]; omega, by simp [unit, onesAt, place]; omega⟩

/-- **What the program reads** in the number `T`, if `a` was added to the number of violated detectors, and `x j` to the
field of each edge `j`: these fields, whether a detector is violated, and whether an observable is flipped. -/
structure Reads (X : Layout) (G : Graph) (T V : Nat) (U : List Nat) (free : Nat → Bool) (a : Nat) (x : Nat → Nat) :
    Prop where
  count : T &&& 65535 = ones X.m V + a
  detector : ∀ c < X.m, T.testBit (64 + c) = V.testBit c
  observable : ∀ i < X.k, T.testBit (X.po + 8 * i) = (G.observables (picked U)).testBit i
  edge : ∀ j < G.length, ∀ b < X.w, T.testBit (X.place j + b) = (X.field G V free j + x j).testBit b

/-- **No field overflows**, so all bits have their meaning. -/
theorem Stores.reads (room : X.Room G) {T : Nat} {s : State} (h : X.Stores G T s) (len : s.used.length ≤ X.W) {a : Nat}
    (ha : a ≤ 2 ^ 15) {x : Nat → Nat} (hx : ∀ j, x j ≤ 16) :
    X.Reads G (T + a + tot G.length fun j => x j * 2 ^ X.place j) (G.syndrome (picked s.used)) s.used s.free a x := by
  have few := (syndrome_small room h.nodup).2
  rw [h.code, Layout.code, units]
  generalize G.syndrome (picked s.used) = V at few ⊢
  obtain ⟨f, sum, -, hf⟩ := flips_row room h.nodup
  obtain ⟨tags, small, units⟩ := units_row (V := V) room X.m
  have fields : ones X.m V + 2 ^ 16 * tags + row 64 1 X.m (fun c => (V.testBit c).toNat)
        + (row X.pe X.w G.length fun j => ones X.m (G.detsAt j &&& V)) + row X.po 8 X.k f
        + (tot G.length fun j => if s.free j then X.flag j else 0) + a + (tot G.length fun j => x j * 2 ^ X.place j)
      = ones X.m V + a + 2 ^ 16 * tags + row 64 1 X.m (fun c => (V.testBit c).toNat) + row X.po 8 X.k f
        + row X.pe X.w G.length fun j => X.field G V s.free j + x j := by
    simp only [field, hits, flag, place]
    rw [row_some, ← row_add, ← row_add]; simp only [row]; omega
  rw [units, sum, fields]
  have size := room.size
  have po := room.observables
  have pe := room.edges
  have wide : 2 ^ 5 ≤ 2 ^ X.w := Nat.pow_le_pow_right Nat.two_pos room.wide
  have up {a b x : Nat} (hx : x < 2 ^ a) (h : a ≤ b) : x < 2 ^ b :=
    Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right Nat.two_pos h)
  -- The rows of the detectors, the observables and the edges start above everything that comes before them.
  obtain ⟨lt₁, below₁, dets⟩ := row_spec (p := 64) (w := 1) (n := X.m) (low := ones X.m V + a + 2 ^ 16 * tags) (by omega)
    fun c _ => Nat.lt_succ_of_le (Bool.toNat_le (V.testBit c))
  obtain ⟨lt₂, below₂, counters⟩ := row_spec (w := 8) (n := X.k) (up lt₁ (by omega : _ ≤ X.po))
    fun i _ => Nat.lt_of_le_of_lt (hf i).1 (by omega)
  obtain ⟨-, below₃, edges⟩ := row_spec (w := X.w) (n := G.length) (f := fun j => X.field G V s.free j + x j)
    (up lt₂ (by omega : _ ≤ X.pe)) fun j _ => by
      have := hits_le room V j; have := Bool.toNat_le (s.free j); have := hx j; simp only [field]; omega
  refine ⟨?_, fun c hc => ?_, fun i hi => ?_, edges⟩
  · have low : (ones X.m V + a + 2 ^ 16 * tags) % 2 ^ 16 = ones X.m V + a := by omega
    refine (Nat.and_two_pow_sub_one_eq_mod _ 16).trans (.trans (Nat.eq_of_testBit_eq fun b => ?_) low)
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hb : b < 16
    · rw [below₃ b (by omega), below₂ b (by omega), below₁ b (by omega)]
    · simp [hb]
  · have := dets c hc 0 Nat.one_pos
    rw [Nat.one_mul, Nat.add_zero] at this
    rw [below₃ _ (by omega), below₂ _ (by omega), this]; cases V.testBit c <;> rfl
  · rw [below₃ _ (by omega), ← (hf i).2]; exact counters i hi 0 (by decide)

/-- The same for the number itself, to which nothing was added. -/
theorem Stores.read (room : X.Room G) {T : Nat} {s : State} (h : X.Stores G T s) (len : s.used.length ≤ X.W) :
    X.Reads G T (G.syndrome (picked s.used)) s.used s.free 0 fun _ => 0 := by
  simpa [tot_zero] using h.reads room len (Nat.zero_le _) (x := fun _ => 0) fun _ => Nat.zero_le _

/-! ## Masks -/

/-- A mask with a single bit. -/
theorem and_two_pow (y p : Nat) : y &&& 2 ^ p = (y.testBit p).toNat * 2 ^ p :=
  Nat.eq_of_testBit_eq fun b => by grind

/-- A bit that is not set may be added or combined by XOR. -/
private theorem add_two_pow {x b : Nat} (h : x.testBit b = false) : x + 2 ^ b = x ^^^ 2 ^ b := by
  induction b generalizing x with
  | zero =>
    have := @Nat.xor_mod_two_eq_one x 1
    have := @Nat.xor_div_two x 1
    grind [Nat.mod_two_eq_zero_iff_testBit_zero]
  | succ b ih =>
    have := @Nat.xor_mod_two_eq_one x (2 ^ b * 2)
    have : (x ^^^ 2 ^ b * 2) / 2 = x / 2 + 2 ^ b := by
      rw [Nat.xor_div_two, Nat.mul_div_cancel _ Nat.two_pos, ih (by rwa [← Nat.testBit_succ])]
    rw [Nat.pow_succ]; omega

/-- A bit that is set may be subtracted or combined by XOR. -/
theorem sub_two_pow {x b : Nat} (h : x.testBit b = true) : x - 2 ^ b = x ^^^ 2 ^ b := by
  have clear : (x ^^^ 2 ^ b).testBit b = false := by rw [Nat.testBit_xor, Nat.testBit_two_pow_self, h]; rfl
  have := add_two_pow clear
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at this
  omega

/-- A row where some fields have a one. -/
private theorem some_eq_row (p w n : Nat) (b : Nat → Bool) :
    (tot n fun i => if b i then 2 ^ (p + w * i) else 0) = row p w n fun i => (b i).toNat := by
  simpa using row_some p w n 1 b

/-- A mask with a bit for some of the fields keeps the bits of these fields. -/
private theorem and_some {w : Nat} (hw : 0 < w) (y p n : Nat) (b : Nat → Bool) :
    y &&& (tot n fun i => if b i then 2 ^ (p + w * i) else 0)
      = tot n fun i => if b i && y.testBit (p + w * i) then 2 ^ (p + w * i) else 0 := by
  induction n with
  | zero => exact Nat.and_zero y
  | succ n ih =>
    have lt : (tot n fun i => if b i then 2 ^ (p + w * i) else 0) < 2 ^ (p + w * n) := by
      rw [some_eq_row]
      simpa using (row_spec (low := 0) (Nat.two_pow_pos p) fun i _ =>
        Nat.lt_of_le_of_lt (Bool.toNat_le (b i)) (Nat.one_lt_two_pow (Nat.ne_of_gt hw))).1
    have join := Nat.or_two_pow_eq_add_of_lt (Nat.lt_of_le_of_lt (Nat.and_le_right (n := y)) lt)
    rw [ih] at join
    simp only [tot]
    cases b n
    · simpa using ih
    · simp only [if_true, Bool.true_and]
      rw [Nat.add_comm, ← Nat.or_two_pow_eq_add_of_lt lt, Nat.and_or_distrib_left, ih, and_two_pow, Nat.add_comm (ite ..)]
      cases y.testBit (p + w * n)
      · simp
      · simpa using join

/-- Such a row tells which fields have a one. -/
private theorem some_inj {w : Nat} (hw : 0 < w) {p n : Nat} {a b : Nat → Bool} :
    ((tot n fun i => if a i then 2 ^ (p + w * i) else 0) = tot n fun i => if b i then 2 ^ (p + w * i) else 0)
      ↔ ∀ i < n, a i = b i := by
  constructor
  · intro h i hi
    have bit (c : Nat → Bool) : (0 + row p w n fun i => (c i).toNat).testBit (p + w * i + 0) = c i := by
      rw [(row_spec (Nat.two_pow_pos p) fun i _ =>
        Nat.lt_of_le_of_lt (Bool.toNat_le (c i)) (Nat.one_lt_two_pow (Nat.ne_of_gt hw))).2.2 i hi 0 hw]
      cases c i <;> rfl
    rw [← bit a, ← bit b, ← some_eq_row, ← some_eq_row, h]
  · exact fun h => tot_congr fun i hi => by rw [h i hi]

/-- The program counts edges by a remainder, since all powers of `2 ^ w` have the remainder 1. -/
private theorem count_some {w p n : Nat} (hw : 2 ≤ w) (hp : p % w = 0) {b : Nat → Bool}
    (few : (tot n fun i => (b i).toNat) < 2 ^ w - 1) :
    (tot n fun i => if b i then 2 ^ (p + w * i) else 0) % (2 ^ w - 1) = tot n fun i => (b i).toNat := by
  have big : 2 ^ 2 ≤ 2 ^ w := Nat.pow_le_pow_right Nat.two_pos hw
  have one (i : Nat) : 2 ^ (p + w * i) % (2 ^ w - 1) = 1 := by
    have base : 2 ^ w % (2 ^ w - 1) = 1 := by
      rw [Nat.mod_eq_sub_mod (by omega), show 2 ^ w - (2 ^ w - 1) = 1 by omega, Nat.mod_eq_of_lt (by omega)]
    rw [show p + w * i = w * (p / w + i) by rw [Nat.mul_add, Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hp)], Nat.pow_mul,
      Nat.pow_mod, base, Nat.one_pow, Nat.mod_eq_of_lt (by omega)]
  refine .trans ?_ (Nat.mod_eq_of_lt few)
  clear few
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [tot]
    rw [Nat.add_mod, ih, Nat.add_mod (b n).toNat]
    cases b n
    · rfl
    · rw [if_pos rfl, one]; simp [Nat.mod_eq_of_lt (show 1 < 2 ^ w - 1 by omega)]

/-- The flag of an edge is a single bit. -/
theorem flag_eq (X : Layout) (j : Nat) : X.flag j = 2 ^ (X.place j + 3) := by rw [flag, Nat.pow_add, Nat.mul_comm]

/-- It is above the bits of all detectors. -/
theorem Room.above (room : X.Room G) (j : Nat) : 64 + X.m ≤ X.place j := by
  have := room.observables; have := room.edges; simp only [place]; omega

/-- A mask with the bits of the detectors in `D`, and with the flag of the edge `j`. -/
theorem mask_bits (room : X.Room G) {D : Nat} (hD : D < 2 ^ X.m) (j : Nat) :
    (∀ c < X.m, (2 ^ 64 * D + X.flag j).testBit (64 + c) = D.testBit c) ∧
      (2 ^ 64 * D + X.flag j).testBit (X.place j + 3) = true := by
  have above := room.above j
  have lt : 2 ^ 64 * D < 2 ^ (X.place j + 3) := Nat.lt_of_lt_of_le
    (show 2 ^ 64 * D < 2 ^ (64 + X.m) by rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_left hD (by decide))
    (Nat.pow_le_pow_right Nat.two_pos (by omega))
  have bit := Nat.testBit_two_pow_mul_add 1 lt
  rw [Nat.mul_one, Nat.add_comm, ← flag_eq] at bit
  refine ⟨fun c hc => ?_, ?_⟩
  · rw [bit, if_pos (by omega), Nat.testBit_two_pow_mul]; simp
  · rw [bit, if_neg (by omega), Nat.sub_self]; rfl

/-! ## What the tests of the program say -/

namespace Reads
variable {T : Nat} (room : X.Room G)
include room

section
variable (h : X.Reads G T V U free 0 fun _ => 0)
include h

/-- The bit of the flag tells whether an edge is free. -/
theorem free_bit {j : Nat} (hj : j < G.length) : T.testBit (X.place j + 3) = free j := by
  rw [h.edge j hj 3 (Nat.lt_of_lt_of_le (by decide) room.wide), Nat.add_zero, field]
  have := Nat.testBit_two_pow_mul_add (i := 3) (free j).toNat (Nat.lt_succ_of_le (hits_le room V j)) 3
  exact this.trans (by cases free j <;> rfl)

/-- Is the edge free? -/
theorem locked {j : Nat} (hj : j < G.length) : T &&& X.flag j = 0 ↔ free j = false := by
  have := Nat.two_pow_pos (X.place j + 3)
  rw [flag_eq, and_two_pow, h.free_bit room hj]; grind

/-- The lowest three bits of a field are the number of violated detectors. -/
theorem hits {j : Nat} (hj : j < G.length) : T >>> X.place j &&& 7 = X.hits G V j := by
  have small : X.field G V free j % 2 ^ 3 = X.hits G V j := by
    have := hits_le room V j; simp only [field]; omega
  rw [← small]
  refine (Nat.and_two_pow_sub_one_eq_mod _ 3).trans (Nat.eq_of_testBit_eq fun b => ?_)
  rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]
  by_cases hb : b < 3
  · rw [h.edge j hj b (Nat.lt_of_lt_of_le hb (Nat.le_trans (by decide) room.wide)), Nat.add_zero]
  · simp [hb]

/-- The flags of the free edges at the detector `c`. -/
theorem flags (c : Nat) : T &&& 8 * X.onesAt G c
    = tot G.length fun j => if (G.detsAt j).testBit c && free j then 2 ^ (X.pe + 3 + X.w * j) else 0 := by
  have all : 8 * X.onesAt G c = tot G.length fun j => if (G.detsAt j).testBit c then 2 ^ (X.pe + 3 + X.w * j) else 0 := by
    rw [onesAt, ← tot_scale]
    exact tot_congr fun j _ => by
      split
      · rw [Nat.add_right_comm, Nat.pow_add _ _ 3, Nat.mul_comm]; rfl
      · rfl
  rw [all, and_some (Nat.lt_of_lt_of_le (by decide) room.wide)]
  exact tot_congr fun j hj => by
    rw [show X.pe + 3 + X.w * j = X.place j + 3 by simp only [place]; omega, h.free_bit room hj]

/-- Is no edge at the detector `c` free? -/
theorem flags_none {c : Nat} (none : T &&& 8 * X.onesAt G c = 0) {j : Nat} (hj : j < G.length)
    (hc : (G.detsAt j).testBit c = true) : free j = false := by
  rw [h.flags room, tot_eq_zero] at none
  have := none j hj
  have := Nat.two_pow_pos (X.pe + 3 + X.w * j)
  rw [hc, Bool.true_and] at *
  cases e : free j
  · rfl
  · simp [e] at *

/-- The number of free edges at the detector `c`. -/
theorem flags_count {c : Nat} (few : (tot G.length fun j => ((G.detsAt j).testBit c).toNat) < 2 ^ X.w - 1) :
    (T &&& 8 * X.onesAt G c) % (2 ^ X.w - 1) =
      ((List.range G.length).filter fun j => (G.detsAt j).testBit c && free j).length := by
  rw [h.flags room, count_some (Nat.le_trans (by decide) room.wide) room.aligned, tot_count]
  exact Nat.lt_of_le_of_lt (tot_mono fun j _ => by cases (G.detsAt j).testBit c <;> cases free j <;> decide) few

/-- The used edges flip the same observables as the edge `j`. -/
theorem same_observables {M : Masks} (masks : X.Masked G M) (nodup : U.Nodup) {j : Nat} (new : j ∉ U) :
    T &&& M.observables = X.flips G j ↔ G.observables (picked (j :: U)) = 0 := by
  obtain ⟨-, -, lt, -⟩ := flips_row room nodup
  have all := and_some (w := 8) (by decide) T X.po X.k fun _ => true
  simp only [if_true, Bool.true_and] at all
  rw [masks.observables, all, flips, some_inj (by decide), observables_cons (List.nodup_cons.2 ⟨new, nodup⟩)]
  have obs := room.obs j
  constructor
  · intro same
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_xor, Nat.zero_testBit]
    by_cases hi : i < X.k
    · rw [← same i hi, h.observable i hi, Bool.xor_self]
    · have up {x : Nat} (hx : x < 2 ^ X.k) : x.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right Nat.two_pos (Nat.not_lt.1 hi)))
      rw [up lt, up obs]; rfl
  · intro zero i hi
    have := congrArg (·.testBit i) zero
    simp only [Nat.testBit_xor, Nat.zero_testBit] at this
    rw [h.observable i hi]; revert this; cases (G.obsAt j).testBit i <;> simp

/-- The edge `j` is free, and it has exactly the detectors that are violated. -/
theorem last {M : Masks} (masks : X.Masked G M) (hV : V < 2 ^ X.m) {j : Nat} (hj : j < G.length)
    (e : T &&& (M.detectors + X.flag j) = 2 ^ 64 * G.detsAt j + X.flag j) : free j = true ∧ V = G.detsAt j := by
  obtain ⟨bits₁, flag₁⟩ := mask_bits room (Nat.sub_lt (Nat.two_pow_pos X.m) Nat.one_pos) j
  obtain ⟨bits₂, flag₂⟩ := mask_bits room (room.dets j) j
  rw [masks.detectors] at e
  constructor
  · rw [← h.free_bit room hj, ← flag₂, ← e, Nat.testBit_and, flag₁, Bool.and_true]
  · refine Nat.eq_of_testBit_eq fun c => ?_
    by_cases hc : c < X.m
    · rw [← bits₂ c hc, ← e, Nat.testBit_and, bits₁ c hc, h.detector c hc, Nat.testBit_two_pow_sub_one]; simp [hc]
    · have up {x : Nat} (hx : x < 2 ^ X.m) : x.testBit c = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right Nat.two_pos (Nat.not_lt.1 hc)))
      rw [up hV, up (room.dets j)]

end

/-- **One addition compares all edges.**  The test of the program shows that the number of violated detectors, together with
`a`, reaches `2 ^ 15`, and that all fields are below 16. -/
theorem test {a : Nat} {x : Nat → Nat} (h : X.Reads G T V U free a x) (hx : ∀ j, x j ≤ 16) {M : Masks} (masks : X.Masked G M)
    (e : T &&& M.test = 2 ^ 15) : 2 ^ 15 ≤ ones X.m V + a ∧ ∀ j < G.length, X.field G V free j + x j < 16 := by
  have wide : 2 ^ 5 ≤ 2 ^ X.w := Nat.pow_le_pow_right Nat.two_pos room.wide
  have start : 16 ≤ X.pe := by have := room.observables; have := room.edges; omega
  have mask : M.test = 2 ^ 15 + row X.pe X.w G.length fun _ => 16 := by
    rw [masks.test, masks.ones, ← tot_scale]; rfl
  obtain ⟨-, below, inside⟩ := row_spec (p := X.pe) (w := X.w) (n := G.length) (low := 2 ^ 15) (f := fun _ => 16)
    (Nat.pow_lt_pow_right (by decide) (by omega)) fun _ _ => by omega
  rw [← mask] at below inside
  constructor
  · have bit : (T &&& 65535).testBit 15 = true := by
      have := congrArg (·.testBit 15) e
      simp only [Nat.testBit_and, below 15 (by omega), Nat.testBit_two_pow_self, Bool.and_true] at this
      rw [Nat.testBit_and, this]; decide
    rw [h.count] at bit
    exact Nat.ge_two_pow_of_testBit bit
  · intro j hj
    have bit := congrArg (·.testBit (X.place j + 4)) e
    have four : 4 < X.w := room.wide
    have above := room.above j
    have sixteen : M.test.testBit (X.place j + 4) = Nat.testBit 16 4 := inside j hj 4 four
    rw [Nat.testBit_and, h.edge j hj 4 four, sixteen, Nat.testBit_two_pow, decide_eq_false (by omega)] at bit
    have := hits_le room V j; have := Bool.toNat_le (free j); have := hx j
    have small : ∀ z < 32, (z.testBit 4 && Nat.testBit 16 4) = false → z < 16 := by decide
    exact small _ (by simp only [field]; omega) bit

end Reads

/-! ## Locking and using edges -/

/-- The state `s` after the edge `j` was tried: `j` is not free any more. -/
abbrev skip (s : State) (j : Nat) : State := ⟨s.used, without s.free j⟩

/-- The state `s` after the edge `j` was used. -/
abbrev take (s : State) (j : Nat) : State := ⟨j :: s.used, without s.free j⟩

variable {T : Nat} {s : State}

/-- The number after an edge was locked. -/
theorem Stores.lock (h : X.Stores G T s) {j : Nat} (hj : s.free j = true) : X.Stores G (T - X.flag j) (skip s j) where
  code := by
    have e := number_lock (X := X) (G := G) (V := G.syndrome (picked s.used)) (U := s.used) (h.free j hj).1 hj
    have := h.code
    simp only [Layout.code, number] at *; omega
  nodup := h.nodup
  used := h.used
  free i hi := h.free i (Bool.and_eq_true_iff.1 hi).1

/-- The number after an edge was used, before the detectors that were violated are corrected. -/
theorem Stores.taken (h : X.Stores G T s) {j : Nat} (hj : s.free j = true) :
    T - X.flag j + (X.flips G j + X.units G (G.detsAt j)) = X.code G (take s j)
      + 2 * X.units G (G.syndrome (picked s.used) &&& G.detsAt j) := by
  have e := number_use (X := X) (G := G) (V := G.syndrome (picked s.used)) (U := s.used) (h.free j hj).1 hj
  rw [h.code]
  refine e.trans ?_
  rw [Layout.code, syndrome_cons (List.nodup_cons.2 ⟨(h.free j hj).2, h.nodup⟩), Nat.xor_comm]; rfl

/-- A state after an edge was used. -/
theorem Stores.of_code (h : X.Stores G T s) {j : Nat} (hj : s.free j = true) :
    X.Stores G (X.code G (take s j)) (take s j) where
  code := rfl
  nodup := List.nodup_cons.2 ⟨(h.free j hj).2, h.nodup⟩
  used i hi := (List.mem_cons.1 hi).elim (· ▸ (h.free j hj).1) (h.used i)
  free i hi := by
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
    exact ⟨(h.free i hi.1).1, fun mem => (List.mem_cons.1 mem).elim hi.2 (h.free i hi.1).2⟩

end Layout
end Forest
end LerProof
