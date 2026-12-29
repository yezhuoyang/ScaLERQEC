import LerProof.Rated
/-!
# The sum over all syndromes of two layers of detectors

No fault flips detectors of both layers.  So the kernel needs a table of probabilities for each layer alone, and none for both together.  What is possible for a syndrome
depends only on the kind of its two parts: `code c c'` has bit 0 if the answer 0 is possible for the kinds `c` and `c'`, and bit 1 if 1 is.
-/
namespace LerProof
open DecoderProof

namespace Syndromes

/-! ## The faults of each layer -/

/-- What is looked at, without the `m` detectors of the first layer. -/
noncomputable def narrow (m v : Nat) : Nat := Nat.add (Nat.mod v 2) (Nat.mul 2 (Nat.div v (Nat.pow 2 (Nat.succ m))))

/-- The way back. -/
noncomputable def widen (m u : Nat) : Nat := Nat.add (Nat.mod u 2) (Nat.mul (Nat.pow 2 (Nat.succ m)) (Nat.div u 2))

/-- The faults of an operation that flips no detector of the first layer. -/
noncomputable def second (m : Nat) : Kind → (Kind → Bool) → Bool :=
  List.rec (fun k => k []) fun a _ ih k => force (narrow m a.2) fun u => Nat.beq (widen m u) a.2 &&! ih fun c => k ((a.1, u) :: c)

/-- The operations of both layers, each list sorted by the highest bit. -/
noncomputable def parts (m : Nat) (S : List Kind) : (List Kind → List Kind → Bool) → Bool :=
  List.rec (fun k => k [] []) (fun c _ ih k => ih fun M N => if! (Nat.blt (top c) (Nat.succ m)) then (insert top c M fun M => k M N) else (second m c fun c => insert top c N fun N => k M N)) S

/-! ## The sum for each kind -/

/-- For each syndrome its kind, and its two entries of `P`. -/
noncomputable def entries (w : Nat) : List Nat → Nat → (List (Nat × Nat × Nat) → Bool) → Bool :=
  List.rec (fun _ k => k []) fun i _ ih P k => force (Nat.mod P (Nat.pow 2 w)) fun x => force (Nat.mod (Nat.shiftRight P w) (Nat.pow 2 w)) fun y =>
    force (Nat.shiftRight P (Nat.mul 2 w)) fun P => ih P fun l => k ((i, x, y) :: l)

/-- The sum over the syndromes of kind `j`. -/
noncomputable def ofKind (f : Nat × Nat → Nat) (j : Nat) : List (Nat × Nat × Nat) → Nat :=
  List.rec 0 fun z _ ih => Bool.rec ih (Nat.add (f z.2) ih) (Nat.beq z.1 j)

variable {κ : Type}

/-- Each kind with its two sums. -/
noncomputable def everyGroup (Z : List (Nat × Nat × Nat)) : List κ → Nat → (List (κ × Nat × Nat) → Bool) → Bool :=
  List.rec (fun _ k => k []) fun c _ ih j k => force (ofKind Prod.fst j Z) fun x => force (ofKind Prod.snd j Z) fun y => force (Nat.succ j) fun j => ih j fun l => k ((c, x, y) :: l)

/-- One kind of the second layer with all of the first one: `A` is for the syndromes where only the other answer is possible, and `B` for those where only this one is. -/
noncomputable def against (code : κ → κ → Nat) (z' : κ × Nat × Nat) : List (κ × Nat × Nat) → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun A B k => k A B) fun z _ ih A B k => force (Nat.mod (code z.1 z'.1) 4) fun q =>
    Bool.rec (Bool.rec (ih A B k)
        (force (Nat.add A (Nat.add (Nat.mul z.2.1 z'.2.1) (Nat.mul z.2.2 z'.2.2))) fun A => force (Nat.add B (Nat.add (Nat.mul z.2.1 z'.2.2) (Nat.mul z.2.2 z'.2.1))) fun B => ih A B k) (Nat.beq q 2))
      (force (Nat.add A (Nat.add (Nat.mul z.2.1 z'.2.2) (Nat.mul z.2.2 z'.2.1))) fun A => force (Nat.add B (Nat.add (Nat.mul z.2.1 z'.2.1) (Nat.mul z.2.2 z'.2.2))) fun B => ih A B k) (Nat.beq q 1)

/-- All kinds of both layers. -/
noncomputable def meets (code : κ → κ → Nat) (G : List (κ × Nat × Nat)) : List (κ × Nat × Nat) → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun A B k => k A B) fun z' _ ih A B k => against code z' G A B fun A B => ih A B k

/-- **The check** for the detectors `one` and `two`: syndrome `i` of the first layer is of the kind `kinds[which[i]]`. -/
noncomputable def ratedLayers (code : κ → κ → Nat) (L : Sizes) (C : Circuit) (hints : List (List Nat)) (one two : List Nat) (kinds kinds' : List κ) (which which' : List Nat) (low high unit : Nat) : Bool :=
  fits L L.d (Nat.succ (one ++ two).length) &&! Nat.ble 8 L.d &&! Nat.blt 0 C.den &&! Nat.blt 0 unit &&! Nat.beq C.observables.length 1 &&!
    which.all (Nat.blt · kinds.length) &&! which'.all (Nat.blt · kinds'.length) &&! Nat.beq which.length (Nat.pow 2 one.length) &&! Nat.beq which'.length (Nat.pow 2 two.length) &&!
    pass L.q (turned C (one ++ two)) C.ops fun _ _ S => shorten L.d C.den hints S fun F O l => Nat.blt l L.d &&! parts one.length (F.map ([·]) ++ O) fun M N =>
    spread L L.d M 0 (Nat.pow 2 L.s) fun n P => Nat.ble n (Nat.succ one.length) &&! spread L L.d N 0 (Nat.pow 2 L.s) fun n' P' => Nat.ble n' (Nat.succ two.length) &&!
    entries L.w which P fun Z => entries L.w which' P' fun Z' => everyGroup Z kinds 0 fun G => everyGroup Z' kinds' 0 fun G' => meets code G G' 0 0 fun less more =>
      force (Nat.mul L.d (Nat.mul (Nat.pow 2 (Nat.add L.s L.s)) (Nat.pow (Nat.mul L.c L.d) (Nat.add M.length N.length)))) fun a =>
      force (Nat.mul (Nat.sub L.d l) (Nat.mul unit (Nat.pow 2 (Nat.mul L.r (Nat.add M.length N.length))))) fun b =>
        Nat.ble (Nat.mul low a) (Nat.mul less b) &&! Nat.ble (Nat.mul (Nat.sub unit high) a) (Nat.mul more b)

/-- The table of the possible answers: `v % 2` is the answer, and `v / 2` has the detectors of both layers. -/
def layered (d : κ) (code : κ → κ → Nat) (m : Nat) (kinds kinds' : List κ) (which which' : List Nat) (v : Nat) : Bool :=
  (code (kinds.getD (which.getD (v / 2 % 2 ^ m) 0) d) (kinds'.getD (which'.getD (v / 2 / 2 ^ m) 0) d)).testBit (v % 2)

/-! ## What the parts of the check mean -/

theorem widen_xor (m u v : Nat) : widen m (u ^^^ v) = widen m u ^^^ widen m v := by
  have bit (u i : Nat) : (widen m u).testBit i = if i = 0 then u.testBit 0 else if i ≤ m then false else u.testBit (i - m) := by
    show (u % 2 + 2 ^ (m + 1) * (u / 2)).testBit i = _
    have small : u % 2 < 2 ^ (m + 1) := Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by rw [Nat.pow_succ]; have := Nat.two_pow_pos m; omega)
    rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ small]
    split
    · rename_i lt
      cases i with
      | zero => rw [if_pos rfl]; simp [Nat.testBit_zero]
      | succ i => rw [if_neg (by omega), if_pos (by omega)]; exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Nat.mod_lt u (by decide)) (Nat.le_self_pow (by omega) 2))
    · rw [if_neg (by omega), if_neg (by omega), ← Nat.testBit_succ]; congr 1; omega
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, bit, bit, bit]
  split
  · rw [Nat.testBit_xor]
  · split
    · rfl
    · rw [Nat.testBit_xor]

/-- The faults, as seen with both layers. -/
noncomputable def wide (m : Nat) (c : Kind) : Kind := c.map fun a => (a.1, widen m a.2)

theorem second_sound {m : Nat} : ∀ {c : Kind} {k : Kind → Bool}, second m c k = true → ∃ c', wide m c' = c ∧ k c' = true
  | [], _, h => ⟨[], rfl, h⟩
  | a :: c, k, h => by
    have h : force (narrow m a.2) (fun u => Nat.beq (widen m u) a.2 &&! second m c fun c => k ((a.1, u) :: c)) = true := h
    obtain ⟨same, h⟩ := if_true'.1 (force_true.1 h)
    obtain ⟨c', e, h⟩ := second_sound h
    refine ⟨_, ?_, h⟩
    show (a.1, widen m (narrow m a.2)) :: wide m c' = _
    rw [Nat.eq_of_beq_eq_true same, e]

theorem parts_sound {m : Nat} : ∀ {S : List Kind} {k : List Kind → List Kind → Bool}, parts m S k = true → ∃ M N, (M ++ N.map (wide m)).Perm S ∧ k M N = true
  | [], _, h => ⟨[], [], .refl _, h⟩
  | c :: S, k, h => by
    obtain ⟨M, N, perm, h⟩ := parts_sound (S := S) h
    rw [sel_rec] at h
    split at h
    · obtain ⟨M', perm', h⟩ := insert_sound top c M h
      exact ⟨M', N, (perm'.append_right _).trans (perm.cons c), h⟩
    · obtain ⟨c', e, h⟩ := second_sound h
      obtain ⟨N', perm', h⟩ := insert_sound top c' N h
      refine ⟨M, N', ((perm'.map _).append_left M).trans ?_, h⟩
      rw [List.map_cons, e]
      exact List.perm_middle.trans (perm.cons c)

/-- The noise of the second layer, as seen with both layers. -/
theorem mean_wide (D m : Nat) (g : Nat → Rat) : ∀ (S : List Kind) (u : Nat), mean D S (fun u => g (widen m u)) u = mean D (S.map (wide m)) g (widen m u)
  | [], _ => rfl
  | c :: S, u => by
    have ih := mean_wide D m g S
    show mean D S _ u + rsum c _ = mean D _ g _ + rsum (c.map _) _
    rw [rsum_map, ih u]
    congr 1
    refine rsum_congr fun a _ => ?_
    rw [ih (u ^^^ a.2), widen_xor]

/-- What is flipped before can also be flipped after. -/
theorem mean_shift (D x : Nat) (g : Nat → Rat) : ∀ (S : List Kind) (v : Nat), mean D S (fun v => g (v ^^^ x)) v = mean D S g (v ^^^ x)
  | [], _ => rfl
  | c :: S, v => by
    have ih := mean_shift D x g S
    show mean D S _ v + rsum c _ = mean D S g _ + rsum c _
    rw [ih v]
    congr 1
    refine rsum_congr fun a _ => ?_
    rw [ih (v ^^^ a.2), Nat.xor_assoc, Nat.xor_comm a.2, ← Nat.xor_assoc]

/-! ### The kinds -/

/-- What `entries` gives. -/
def cells (w : Nat) : List Nat → Nat → List (Nat × Nat × Nat)
  | [], _ => []
  | i :: which, P => (i, lane w P 0, lane w P 1) :: cells w which (P >>> (2 * w))

theorem entries_true {w : Nat} : ∀ {which : List Nat} {P : Nat} {k : List (Nat × Nat × Nat) → Bool}, entries w which P k = true → k (cells w which P) = true
  | [], _, _, h => h
  | i :: which, P, k, h => by
    have h : force (Nat.mod P (Nat.pow 2 w)) (fun x => force (Nat.mod (Nat.shiftRight P w) (Nat.pow 2 w)) fun y => force (Nat.shiftRight P (Nat.mul 2 w)) fun P =>
      entries w which P fun l => k ((i, x, y) :: l)) = true := h
    rw [force_true, force_true, force_true] at h
    have h := entries_true h
    have e : (i, lane w P 0, lane w P 1) = (i, Nat.mod P (Nat.pow 2 w), Nat.mod (Nat.shiftRight P w) (Nat.pow 2 w)) := by
      simp only [lane, Nat.mul_zero, Nat.shiftRight_zero, Nat.mul_one]; rfl
    rw [cells, e]; exact h

theorem cells_lt {w K : Nat} : ∀ {which : List Nat} {P : Nat}, (∀ i ∈ which, i < K) → ∀ z ∈ cells w which P, z.1 < K
  | [], _, _, _, m => nomatch m
  | i :: which, P, h, z, m => by
    rcases List.mem_cons.1 m with rfl | m
    · exact h i (.head _)
    · exact cells_lt (fun j hj => h j (.tail _ hj)) z m

private theorem tot_head (m : Nat) (f : Nat → Nat) : tot (m + 1) f = f 0 + tot m fun i => f (i + 1) := by
  induction m with
  | zero => simp [tot]
  | succ m ih => rw [tot, ih, tot, Nat.add_left_comm]

theorem cells_sum {w : Nat} (H : Nat → Nat → Nat) : ∀ (which : List Nat) (P : Nat),
    ((cells w which P).map fun z => z.2.1 * H z.1 0 + z.2.2 * H z.1 1).sum = tot (2 * which.length) fun v => lane w P v * H (which.getD (v / 2) 0) (v % 2)
  | [], _ => rfl
  | i :: which, P => by
    rw [cells, List.map_cons, List.sum_cons, cells_sum H which, List.length_cons, Nat.mul_succ, tot_head, tot_head, ← Nat.add_assoc]
    congr 1
    refine tot_congr' fun v _ => ?_
    have : lane w (P >>> (2 * w)) v = lane w P (v + 1 + 1) := by
      simp only [lane]; rw [← Nat.shiftRight_add]; congr 2; rw [Nat.mul_add, Nat.mul_add]; omega
    rw [this, show (v + 1 + 1) / 2 = v / 2 + 1 by omega, show (v + 1 + 1) % 2 = v % 2 by omega]; rfl

/-- What `everyGroup` gives. -/
noncomputable def grouped (Z : List (Nat × Nat × Nat)) : List κ → Nat → List (κ × Nat × Nat)
  | [], _ => []
  | c :: kinds, j => (c, ofKind Prod.fst j Z, ofKind Prod.snd j Z) :: grouped Z kinds (j + 1)

theorem everyGroup_true {Z : List (Nat × Nat × Nat)} : ∀ {kinds : List κ} {j : Nat} {k : List (κ × Nat × Nat) → Bool}, everyGroup Z kinds j k = true → k (grouped Z kinds j) = true
  | [], _, _, h => h
  | c :: kinds, j, k, h => by
    have h : force (ofKind Prod.fst j Z) (fun x => force (ofKind Prod.snd j Z) fun y => force (Nat.succ j) fun j => everyGroup Z kinds j fun l => k ((c, x, y) :: l)) = true := h
    exact everyGroup_true (kinds := kinds) (k := fun l => k ((c, ofKind Prod.fst j Z, ofKind Prod.snd j Z) :: l)) (by rwa [force_true, force_true, force_true] at h)

private theorem sum_add {α : Type} (l : List α) (f g : α → Nat) : (l.map fun a => f a + g a).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem sum_congr {α : Type} {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a = g a) : (l.map f).sum = (l.map g).sum := by
  rw [List.map_congr_left h]

theorem ofKind_sum (Z : List (Nat × Nat × Nat)) (j a b : Nat) : ofKind Prod.fst j Z * a + ofKind Prod.snd j Z * b = (Z.map fun z => if z.1 = j then z.2.1 * a + z.2.2 * b else 0).sum := by
  induction Z with
  | nil => show 0 * a + 0 * b = 0; omega
  | cons z Z ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    show (Bool.rec _ _ (Nat.beq z.1 j) : Nat) * a + (Bool.rec _ _ (Nat.beq z.1 j) : Nat) * b = _
    rw [sel_rec, sel_rec]
    by_cases e : z.1 = j
    · rw [if_pos e, if_pos (by rw [e]; exact Nat.beq_refl j), if_pos (by rw [e]; exact Nat.beq_refl j)]
      show (z.2.1 + ofKind Prod.fst j Z) * a + (z.2.2 + ofKind Prod.snd j Z) * b = _
      grind
    · rw [if_neg e, if_neg (fun h => e (Nat.eq_of_beq_eq_true h)), if_neg (fun h => e (Nat.eq_of_beq_eq_true h)), Nat.zero_add]; rfl

theorem grouped_sum (d : κ) (H : κ → Nat → Nat) {Z : List (Nat × Nat × Nat)} : ∀ {kinds : List κ} {j : Nat}, (∀ z ∈ Z, z.1 < j + kinds.length) →
    ((grouped Z kinds j).map fun z => z.2.1 * H z.1 0 + z.2.2 * H z.1 1).sum =
      (Z.map fun z => if j ≤ z.1 then z.2.1 * H (kinds.getD (z.1 - j) d) 0 + z.2.2 * H (kinds.getD (z.1 - j) d) 1 else 0).sum
  | [], j, h => by
    rw [sum_congr (g := fun _ => 0) fun z m => if_neg (by have := h z m; simp only [List.length_nil] at this; omega)]
    show 0 = _
    induction Z with
    | nil => rfl
    | cons z Z ih => rw [List.map_cons, List.sum_cons, ← ih fun z m => h z (.tail _ m)]; rfl
  | c :: kinds, j, h => by
    rw [grouped, List.map_cons, List.sum_cons, grouped_sum d H (fun z m => by have := h z m; rw [List.length_cons] at this; omega)]
    show ofKind Prod.fst j Z * H c 0 + ofKind Prod.snd j Z * H c 1 + _ = _
    rw [ofKind_sum, ← sum_add]
    refine sum_congr fun z _ => ?_
    by_cases e : z.1 = j
    · rw [if_pos e, if_neg (by omega), if_pos (by omega), e, Nat.sub_self]; rfl
    · by_cases lt : j ≤ z.1
      · rw [if_neg e, if_pos (by omega), if_pos lt, show z.1 - j = z.1 - (j + 1) + 1 by omega, Nat.zero_add]; rfl
      · rw [if_neg e, if_neg (by omega), if_neg lt]

/-- The sum over all syndromes of a layer, kind by kind. -/
theorem layer_sum (d : κ) (H : κ → Nat → Nat) {w P : Nat} {kinds : List κ} {which : List Nat} (inside : ∀ i ∈ which, i < kinds.length) :
    ((grouped (cells w which P) kinds 0).map fun z => z.2.1 * H z.1 0 + z.2.2 * H z.1 1).sum = tot (2 * which.length) fun v => lane w P v * H (kinds.getD (which.getD (v / 2) 0) d) (v % 2) := by
  rw [grouped_sum d H (fun z m => by rw [Nat.zero_add]; exact cells_lt inside z m), ← cells_sum fun i => H (kinds.getD i d)]
  exact sum_congr fun z _ => if_pos (Nat.zero_le _)

/-- 1 if only the other answer than `o` is possible. -/
def onlyOther (q o : Nat) : Nat := bif !q.testBit o && q.testBit (o ^^^ 1) then 1 else 0

/-- 1 if only the answer `o` is possible. -/
def onlyThis (q o : Nat) : Nat := bif q.testBit o && !q.testBit (o ^^^ 1) then 1 else 0

/-- What two kinds bring to a sum, where `δ q o` is 0 or 1. -/
def brings (δ : Nat → Nat → Nat) (code : κ → κ → Nat) (z z' : κ × Nat × Nat) : Nat :=
  z.2.1 * (z'.2.1 * δ (code z.1 z'.1) 0 + z'.2.2 * δ (code z.1 z'.1) 1) + z.2.2 * (z'.2.1 * δ (code z.1 z'.1) 1 + z'.2.2 * δ (code z.1 z'.1) 0)

theorem against_true {code : κ → κ → Nat} {z' : κ × Nat × Nat} : ∀ {G : List (κ × Nat × Nat)} {A B : Nat} {k : Nat → Nat → Bool}, against code z' G A B k = true →
    k (A + (G.map fun z => brings onlyOther code z z').sum) (B + (G.map fun z => brings onlyThis code z z').sum) = true
  | [], _, _, _, h => h
  | z :: G, A, B, k, h => by
    have bits (q : Nat) : q.testBit 0 = decide (q % 4 % 2 = 1) ∧ q.testBit 1 = decide (q % 4 / 2 = 1) := by
      constructor
      · rw [Nat.testBit_zero, show q % 4 % 2 = q % 2 by omega]
      · rw [Nat.testBit_succ, Nat.testBit_zero, show q % 4 / 2 = q / 2 % 2 by omega]
    have h : force (Nat.mod (code z.1 z'.1) 4) (fun q =>
        Bool.rec (Bool.rec (against code z' G A B k)
            (force (Nat.add A (Nat.add (Nat.mul z.2.1 z'.2.1) (Nat.mul z.2.2 z'.2.2))) fun A => force (Nat.add B (Nat.add (Nat.mul z.2.1 z'.2.2) (Nat.mul z.2.2 z'.2.1))) fun B => against code z' G A B k) (Nat.beq q 2))
          (force (Nat.add A (Nat.add (Nat.mul z.2.1 z'.2.2) (Nat.mul z.2.2 z'.2.1))) fun A => force (Nat.add B (Nat.add (Nat.mul z.2.1 z'.2.1) (Nat.mul z.2.2 z'.2.2))) fun B => against code z' G A B k) (Nat.beq q 1)) = true := h
    have h := force_true.1 h
    rw [sel_rec, sel_rec] at h
    rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ← Nat.add_assoc, ← Nat.add_assoc]
    generalize hx : z.2.1 = x at *; generalize hy : z.2.2 = y at *; generalize hx' : z'.2.1 = x' at *; generalize hy' : z'.2.2 = y' at *
    have other : brings onlyOther code z z' = x * (x' * onlyOther (code z.1 z'.1) 0 + y' * onlyOther (code z.1 z'.1) 1) + y * (x' * onlyOther (code z.1 z'.1) 1 + y' * onlyOther (code z.1 z'.1) 0) := by
      rw [← hx, ← hy, ← hx', ← hy']; rfl
    have this : brings onlyThis code z z' = x * (x' * onlyThis (code z.1 z'.1) 0 + y' * onlyThis (code z.1 z'.1) 1) + y * (x' * onlyThis (code z.1 z'.1) 1 + y' * onlyThis (code z.1 z'.1) 0) := by
      rw [← hx, ← hy, ← hx', ← hy']; rfl
    rw [other, this]
    obtain ⟨b0, b1⟩ := bits (code z.1 z'.1)
    have o0 : (0 ^^^ 1 : Nat) = 1 := rfl
    have o1 : (1 ^^^ 1 : Nat) = 0 := rfl
    simp only [onlyOther, onlyThis, o0, o1, b0, b1]
    change (if Nat.beq (code z.1 z'.1 % 4) 1 = true then _ else if Nat.beq (code z.1 z'.1 % 4) 2 = true then _ else _) = true at h
    have lt : code z.1 z'.1 % 4 < 4 := Nat.mod_lt _ (by decide)
    generalize code z.1 z'.1 % 4 = q at *
    rcases (by omega : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3) with rfl | rfl | rfl | rfl
    · simpa using against_true h
    · rw [if_pos (by decide), force_true, force_true] at h
      simpa using against_true h
    · rw [if_neg (by decide), if_pos (by decide), force_true, force_true] at h
      simpa using against_true h
    · simpa using against_true h

theorem meets_true {code : κ → κ → Nat} {G : List (κ × Nat × Nat)} : ∀ {G' : List (κ × Nat × Nat)} {A B : Nat} {k : Nat → Nat → Bool}, meets code G G' A B k = true →
    k (A + (G'.map fun z' => (G.map fun z => brings onlyOther code z z').sum).sum) (B + (G'.map fun z' => (G.map fun z => brings onlyThis code z z').sum).sum) = true
  | [], _, _, _, h => h
  | z' :: G', A, B, k, h => by
    have h := meets_true (against_true h)
    rwa [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ← Nat.add_assoc, ← Nat.add_assoc]

/-- **The sum over all pairs of kinds is the one over all pairs of syndromes.** -/
theorem meets_sum (d : κ) (δ : Nat → Nat → Nat) (code : κ → κ → Nat) {w P P' : Nat} {kinds kinds' : List κ} {which which' : List Nat} (inside : ∀ i ∈ which, i < kinds.length)
    (inside' : ∀ i ∈ which', i < kinds'.length) :
    ((grouped (cells w which' P') kinds' 0).map fun z' => ((grouped (cells w which P) kinds 0).map fun z => brings δ code z z').sum).sum =
      tot (2 * which'.length) fun v' => lane w P' v' * tot (2 * which.length) fun v => lane w P v *
        δ (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (v' / 2) 0) d)) (v % 2 ^^^ v' % 2) := by
  have inner (z' : κ × Nat × Nat) : ((grouped (cells w which P) kinds 0).map fun z => brings δ code z z').sum =
      z'.2.1 * (tot (2 * which.length) fun v => lane w P v * δ (code (kinds.getD (which.getD (v / 2) 0) d) z'.1) (v % 2 ^^^ 0)) +
        z'.2.2 * tot (2 * which.length) fun v => lane w P v * δ (code (kinds.getD (which.getD (v / 2) 0) d) z'.1) (v % 2 ^^^ 1) := by
    have := layer_sum d (fun c o => z'.2.1 * δ (code c z'.1) (o ^^^ 0) + z'.2.2 * δ (code c z'.1) (o ^^^ 1)) (w := w) (P := P) inside
    refine this.trans ?_
    generalize 2 * which.length = n
    induction n with
    | zero => rfl
    | succ n ih => simp only [tot, ih]; grind
  rw [sum_congr fun z' _ => inner z', layer_sum d (fun c' o' => tot (2 * which.length) fun v => lane w P v * δ (code (kinds.getD (which.getD (v / 2) 0) d) c') (v % 2 ^^^ o')) inside']

/-! ## The whole check -/

/-- Where a syndrome of both layers stands in the table. -/
theorem widen_parts {m v u : Nat} (hv : v < 2 ^ (m + 1)) : (v ^^^ widen m u) / 2 % 2 ^ m = v / 2 ∧ (v ^^^ widen m u) / 2 / 2 ^ m = u / 2 ∧ (v ^^^ widen m u) % 2 = v % 2 ^^^ u % 2 := by
  have half : widen m u / 2 = 2 ^ m * (u / 2) := by
    show (u % 2 + 2 ^ (m + 1) * (u / 2)) / 2 = _
    rw [Nat.pow_succ, Nat.mul_right_comm]; omega
  have low : widen m u % 2 = u % 2 := by
    show (u % 2 + 2 ^ (m + 1) * (u / 2)) % 2 = _
    rw [Nat.pow_succ, Nat.mul_right_comm]; omega
  have hv : v / 2 < 2 ^ m := by rw [Nat.pow_succ] at hv; omega
  refine ⟨?_, ?_, ?_⟩
  · rw [Nat.xor_div_two, half, Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero, Nat.mod_eq_of_lt hv]
  · rw [Nat.xor_div_two, half, Nat.xor_div_two_pow, Nat.div_eq_of_lt hv, Nat.zero_xor, Nat.mul_div_cancel_left _ (Nat.two_pow_pos m)]
  · rw [show (v ^^^ widen m u) % 2 = v % 2 ^^^ widen m u % 2 from Nat.xor_mod_two_pow (n := 1), low]

/-- The sum of two tables is at most the expected value for the operations of both layers. -/
theorem two_below {L : Sizes} {D m n n' P P' : Nat} {M N : List Kind} (fits : Fits L D) (h : Below L D M n P) (h' : Below L D N n' P') (hn : n ≤ m + 1) {b : Nat} (hb : n' ≤ b)
    {g : Nat → Rat} (g₀ : ∀ v, 0 ≤ g v) (M₀ : ∀ v, 0 ≤ mean D M g v) {δ : Nat → Nat → Nat} (is : ∀ v < 2 ^ (m + 1), ∀ u < 2 ^ b, (δ u v : Rat) = g (v ^^^ widen m u)) :
    ((tot (2 ^ b) fun u => lane L.w P' u * tot (2 ^ (m + 1)) fun v => lane L.w P v * δ u v : Nat) : Rat) ≤ scale L D M.length * scale L D N.length * mean D (M ++ N.map (wide m)) g 0 := by
  have s := scale_pos fits M.length
  have inner (u : Nat) (hu : u < 2 ^ b) : ((tot (2 ^ (m + 1)) fun v => lane L.w P v * δ u v : Nat) : Rat) ≤ scale L D M.length * mean D M g (widen m u) := by
    have := h.le _ hn (fun v => g (v ^^^ widen m u)) fun _ => g₀ _
    rw [mean_shift, Nat.zero_xor] at this
    refine Rat.le_trans ?_ this
    rw [← rsum_tot]
    exact rsum_le fun v hv => by rw [Rat.natCast_mul, is v (List.mem_range.1 hv) u hu]; exact Rat.le_refl
  have outer := h'.le _ hb (fun u => mean D M g (widen m u)) fun _ => M₀ _
  rw [mean_wide D m (mean D M g) N 0, show widen m 0 = 0 from Nat.mul_zero (2 ^ (m + 1))] at outer
  rw [mean_perm D (List.perm_append_comm (l₁ := M)), mean_append, ← rsum_tot]
  refine Rat.le_trans (rsum_le (g := fun u => scale L D M.length * ((lane L.w P' u : Rat) * mean D M g (widen m u))) fun u hu => ?_) ?_
  · rw [Rat.natCast_mul]
    have := Rat.mul_le_mul_of_nonneg_left (inner u (List.mem_range.1 hu)) (Rat.natCast_nonneg (a := lane L.w P' u))
    rw [← Rat.mul_assoc, Rat.mul_comm (lane L.w P' u : Rat) (scale L D M.length), Rat.mul_assoc] at this
    exact this
  · rw [rsum_mul, Rat.mul_assoc]
    exact Rat.mul_le_mul_of_nonneg_left outer (Rat.le_of_lt s)

private theorem of_blt {a b : Nat} (h : Nat.blt a b = true) : a < b := by rwa [Nat.blt_eq] at h

/-- **What the check means.** -/
theorem layers_sound (d : κ) {code : κ → κ → Nat} {L : Sizes} {C : Circuit} (proper : C.Proper) {hints : List (List Nat)} {one two : List Nat} {kinds kinds' : List κ} {which which' : List Nat} {low high unit : Nat}
    (h : ratedLayers code L C hints one two kinds kinds' which which' low high unit = true) :
    Rated C (one ++ two) (layered d code one.length kinds kinds' which which') (low / unit) (high / unit) := by
  obtain ⟨fits, h⟩ := if_true'.1 h
  obtain ⟨fits, room⟩ := fits_sound fits
  obtain ⟨eight, h⟩ := if_true'.1 h
  have eight : 8 ≤ L.d := Nat.le_of_ble_eq_true eight
  obtain ⟨den₀, h⟩ := if_true'.1 h
  have den₀ : 0 < C.den := of_blt den₀
  obtain ⟨positive, h⟩ := if_true'.1 h
  have unit₀ : 0 < unit := of_blt positive
  obtain ⟨single, h⟩ := if_true'.1 h
  have single : C.observables.length = 1 := Nat.eq_of_beq_eq_true single
  obtain ⟨in1, h⟩ := if_true'.1 h
  obtain ⟨in2, h⟩ := if_true'.1 h
  obtain ⟨len, h⟩ := if_true'.1 h
  obtain ⟨len', h⟩ := if_true'.1 h
  have in1 : ∀ i ∈ which, i < kinds.length := fun i m => of_blt (List.all_eq_true.1 in1 i m)
  have in2 : ∀ i ∈ which', i < kinds'.length := fun i m => of_blt (List.all_eq_true.1 in2 i m)
  have len : which.length = 2 ^ one.length := Nat.eq_of_beq_eq_true len
  have len' : which'.length = 2 ^ two.length := Nat.eq_of_beq_eq_true len'
  obtain ⟨X, Z, S, seen, h⟩ := pass_sound (turned_views C (one ++ two)) (fun i => Nat.lt_of_lt_of_le (look_lt _ _) (Nat.pow_le_pow_right (by decide) room)) C.ops h
  have d₀ : 0 < L.d := Nat.lt_of_lt_of_le (by decide) eight
  obtain ⟨-, F, O, l, under, h⟩ := shorten_sound d₀ den₀ eight S h
  obtain ⟨small_loss, h⟩ := if_true'.1 h
  have small_loss : l < L.d := of_blt small_loss
  obtain ⟨M, N, perm, h⟩ := parts_sound h
  obtain ⟨M', n, P, pM, below, h⟩ := spread_sound fits M (below_start fits) h
  rw [List.append_nil] at pM
  obtain ⟨hn, h⟩ := if_true'.1 h
  obtain ⟨N', n', P', pN, below', h⟩ := spread_sound fits N (below_start fits) h
  rw [List.append_nil] at pN
  obtain ⟨hn', h⟩ := if_true'.1 h
  have hn : n ≤ one.length + 1 := Nat.le_of_ble_eq_true hn
  have hn' : n' ≤ two.length + 1 := Nat.le_of_ble_eq_true hn'
  have h := meets_true (everyGroup_true (everyGroup_true (entries_true (entries_true h))))
  rw [Nat.zero_add, Nat.zero_add, meets_sum d onlyOther code in1 in2, meets_sum d onlyThis code in1 in2, len, len', ← Nat.pow_succ', ← Nat.pow_succ', force_true, force_true] at h
  obtain ⟨hl, hu⟩ := if_true'.1 h
  have hl := Nat.le_of_ble_eq_true hl
  have hu := Nat.le_of_ble_eq_true hu
  have lens : M.length = M'.length ∧ N.length = N'.length := ⟨pM.length_eq.symm, pN.length_eq.symm⟩
  rw [lens.1, lens.2] at hl hu
  have perm : (M' ++ N'.map (wide one.length)).Perm (rest F O) := ((pM.append_right _).trans ((pN.map _).append_left M)).trans perm
  have fair : ∀ c ∈ M', mass c ≤ L.d := fun c hc => by
    have m : c ∈ rest F O := perm.subset (List.mem_append_left _ hc)
    rcases List.mem_append.1 m with m | m
    · obtain ⟨a, ha, rfl⟩ := List.mem_map.1 m
      have := under.flips a ha
      show a.1 + 0 ≤ L.d; omega
    · exact under.others c m
  -- each of the two sums
  have sum (δ : Nat → Nat → Nat) {g : Nat → Rat} (g₀ : ∀ v, 0 ≤ g v)
      (is : ∀ v < 2 ^ (one.length + 1), ∀ u < 2 ^ (two.length + 1), (δ (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (u / 2) 0) d)) (v % 2 ^^^ u % 2) : Rat) = g (v ^^^ widen one.length u)) :
      ((tot (2 ^ (two.length + 1)) fun u => lane L.w P' u * tot (2 ^ (one.length + 1)) fun v => lane L.w P v *
        δ (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (u / 2) 0) d)) (v % 2 ^^^ u % 2) : Nat) : Rat)
          ≤ scale L L.d M'.length * scale L L.d N'.length * (L.d / ((L.d - l : Nat) : Rat)) * mean C.den S g 0 := by
    refine Rat.le_trans (two_below fits below below' hn hn' g₀ (mean_nonneg d₀ fair g₀) (δ := fun u v => δ (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (u / 2) 0) d)) (v % 2 ^^^ u % 2)) is) ?_
    rw [mean_perm _ perm, Rat.mul_assoc (_ * _)]
    exact Rat.mul_le_mul_of_nonneg_left (under.back d₀ small_loss g₀ 0) (Rat.le_of_lt (Rat.mul_pos (scale_pos fits _) (scale_pos fits _)))
  have t₀ : 0 < L.d - l := by omega
  have b₀ : 0 < unit * 2 ^ (L.r * (M'.length + N'.length)) := Nat.mul_pos unit₀ (Nat.two_pow_pos _)
  have scales : scale L L.d M'.length * scale L L.d N'.length * (L.d / ((L.d - l : Nat) : Rat)) * (((L.d - l) * (unit * 2 ^ (L.r * (M'.length + N'.length))) : Nat) : Rat)
      = ((L.d * (2 ^ (L.s + L.s) * (L.c * L.d) ^ (M'.length + N'.length)) : Nat) : Rat) * unit := by
    have inv := Rat.inv_mul_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 t₀))
    have e1 := scale_eq L L.d M'.length
    have e2 := scale_eq L L.d N'.length
    have pows : 2 ^ (L.s + L.s) * (L.c * L.d) ^ (M'.length + N'.length) = (2 ^ L.s * (L.c * L.d) ^ M'.length) * (2 ^ L.s * (L.c * L.d) ^ N'.length) := by rw [Nat.pow_add, Nat.pow_add]; grind
    rw [pows, Nat.mul_add, Nat.pow_add, Rat.natCast_mul L.d, Rat.natCast_mul (2 ^ L.s * _), ← e1, ← e2, Rat.natCast_mul, Rat.natCast_mul unit, Rat.natCast_mul (2 ^ (L.r * M'.length)), Rat.div_def]
    generalize ((L.d - l : Nat) : Rat) = t at *; grind
  have scale₀ : 0 < scale L L.d M'.length * scale L L.d N'.length * (L.d / ((L.d - l : Nat) : Rat)) :=
    Rat.mul_pos (Rat.mul_pos (scale_pos fits _) (scale_pos fits _)) (by rw [Rat.div_def]; exact Rat.mul_pos (Rat.natCast_pos.2 d₀) (Rat.inv_pos.2 (Rat.natCast_pos.2 t₀)))
  have table (v u : Nat) (hv : v < 2 ^ (one.length + 1)) : layered d code one.length kinds kinds' which which' (v ^^^ widen one.length u) =
      (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (u / 2) 0) d)).testBit (v % 2 ^^^ u % 2) ∧ layered d code one.length kinds kinds' which which' (v ^^^ widen one.length u ^^^ 1) =
      (code (kinds.getD (which.getD (v / 2) 0) d) (kinds'.getD (which'.getD (u / 2) 0) d)).testBit (v % 2 ^^^ u % 2 ^^^ 1) := by
    obtain ⟨e1, e2, e3⟩ := widen_parts (u := u) hv
    refine ⟨by rw [layered, e1, e2, e3], ?_⟩
    rw [layered, Nat.xor_div_two (b := 1), show 1 / 2 = 0 from rfl, Nat.xor_zero, e1, e2, show (v ^^^ widen one.length u ^^^ 1) % 2 = (v ^^^ widen one.length u) % 2 ^^^ 1 % 2 from Nat.xor_mod_two_pow (n := 1), e3]
  refine ends_sound proper single (S := S) (fun g => ?_) (rational scale₀ scales (Nat.mul_pos t₀ b₀) unit₀ hl (sum onlyOther (fun _ => ind_nonneg _) fun v hv u _ => ?_)) ?_
  · have := seen.law C.den g .none
    rw [Sweep.finish_none] at this
    exact this.trans (congrArg _ (view_none C (one ++ two)))
  · obtain ⟨e1, e2⟩ := table v u hv
    show _ = ind _
    unfold differs onlyOther
    rw [e1, e2]
    generalize Nat.testBit _ _ = a, Nat.testBit _ _ = b
    cases a <;> cases b <;> simp [ind] <;> rfl
  · have := rational scale₀ scales (Nat.mul_pos t₀ b₀) unit₀ hu (sum onlyThis (g := fun v => ind (agrees (layered d code one.length kinds kinds' which which') v)) (fun _ => ind_nonneg _) fun v hv u _ => by
      obtain ⟨e1, e2⟩ := table v u hv
      show _ = ind _
      unfold agrees onlyThis
      rw [e1, e2]
      generalize Nat.testBit _ _ = a, Nat.testBit _ _ = b
      cases a <;> cases b <;> simp [ind] <;> rfl)
    refine Rat.le_trans ?_ this
    have u₀ : (0 : Rat) < unit := Rat.natCast_pos.2 unit₀
    have big : (unit : Rat) - high ≤ ((unit - high : Nat) : Rat) := by
      have : unit ≤ unit - high + high := by omega
      have : (unit : Rat) ≤ ((unit - high : Nat) : Rat) + high := by exact_mod_cast this
      grind
    have := Rat.mul_le_mul_of_nonneg_right big (Rat.le_of_lt (Rat.inv_pos.2 u₀))
    have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt u₀)
    rw [Rat.div_def, Rat.div_def]
    grind
end Syndromes
end LerProof
