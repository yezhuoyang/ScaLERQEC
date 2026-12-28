import LerProof.Halves
import LerProof.Symmetry
import LerProof.Lanes
/-!
# Checking a list of classes of patterns in the kernel

The certificate lists the classes with rising syndromes, in each class the groups with rising observables, and in each group
the patterns in a rising order.  The kernel computes what each pattern flips from the table of the marks that `Symmetry`
has checked (`Symmetry.markOk`), and it adds up the four numbers of `Halves`.

A pattern is a list of *bundles*.  A bundle is a short list of symptoms, for which the kernel has computed two numbers once:
`x`, what the symptoms flip together, and `y`, a sum with lanes of four bits, in which each symptom adds one to its own lane,
one to the lane of its window, and one to the last lane.  For a pattern the kernel adds up the numbers of its bundles.  The
lanes of the sum say that no symptom occurs twice, that there are `h` symptoms, and that all of them lie in one window.
-/
namespace LerProof
open DecoderProof
open scoped LerProof
open Symmetry

namespace Halves

/-- The sum of `g i` over a list. -/
noncomputable def sumOver (F : List Nat) (g : Nat → Nat) : Nat := List.rec 0 (fun i _ s => Nat.add (g i) s) F

/-- What the symptom `i` adds to the lanes: one for itself, one for its window, and one in the last lane. -/
def unit (win : Nat → Nat) (n T i : Nat) : Nat :=
  Nat.add (Nat.shiftLeft 1 (Nat.mul 4 i))
    (Nat.add (Nat.shiftLeft 1 (Nat.mul 4 (Nat.add n (win i)))) (Nat.shiftLeft 1 (Nat.mul 4 (Nat.add n T))))

/-- A few symptoms, with what they flip together (`x`) and the sum of their lanes (`y`).  Symptoms have numbers below `n`
and windows below `T`. -/
structure Bundle (mark win : Nat → Nat) (n T : Nat) where
  F : List Nat
  x : Nat
  y : Nat
  inside : (F.all fun i => Nat.blt i n && Nat.blt (win i) T) = true
  flips : x = xorOver F mark
  lanes : y = sumOver F (unit win n T)

/-- A group in the certificate: what its patterns flip, and the patterns. -/
structure Group (β : Type) where
  key : Nat
  patterns : List (List β)

/-- A class in the certificate: its syndrome, and its groups. -/
structure Class (β : Type) where
  syndrome : Nat
  groups : List (Group β)

section check
variable {mark win : Nat → Nat} {n T : Nat}

/-- Add up the numbers of the bundles of a pattern, and go on with `k`. -/
noncomputable def sums (bs : List (Bundle mark win n T)) (X Y : Nat) (k : Nat → Nat → Bool) : Bool :=
  List.rec (fun X Y => k X Y) (fun b _ more X Y => more (Nat.xor X b.x) (Nat.add Y b.y)) bs X Y

/-- The patterns of a group: each flips `key`, its lanes above the symptoms are `W`, no symptom occurs twice (the mask `E`),
and the sums of the lanes rise.  Then go on with the number of patterns. -/
noncomputable def groupOk (W E n4 key : Nat) (ps : List (List (Bundle mark win n T))) (next cnt : Nat) (k : Nat → Bool) :
    Bool :=
  List.rec (fun _ cnt => k cnt)
    (fun bs _ go next cnt => sums bs 0 0 fun X Y => force Y fun Y =>
      if! (Nat.beq X key) then if! (Nat.beq (Nat.shiftRight Y n4) W) then if! (Nat.beq (Nat.land Y E) 0) then
        if! (Nat.ble next Y) then go (Nat.succ Y) (Nat.succ cnt) else false else false else false else false)
    ps next cnt

/-- The groups of a class: the keys rise and have the syndrome `s` in their first `m` bits (`P = 2 ^ m`).  Then go on with
the number of patterns, the sum of the squares of the sizes of the groups, and the largest and the smallest size. -/
noncomputable def groupsOk (W E n4 P s : Nat) (gs : List (Group (Bundle mark win n T))) (nextKey tot sq mx mn : Nat)
    (k : Nat → Nat → Nat → Nat → Bool) : Bool :=
  List.rec (fun _ tot sq mx mn => k tot sq mx mn)
    (fun g _ go nextKey tot sq mx mn => Group.rec (fun key ps =>
      if! (Nat.ble nextKey key) then if! (Nat.beq (Nat.mod key P) s) then
        groupOk W E n4 key ps 0 0 fun c => force c fun c =>
          go (Nat.succ key) (Nat.add tot c) (Nat.add sq (Nat.mul c c)) (if! (Nat.ble mx c) then c else mx)
            (if! (Nat.ble c mn) then c else mn)
      else false else false) g)
    gs nextKey tot sq mx mn

/-- **The test for the kernel**, for a list of classes in one window.  The syndromes of the classes rise from `next` and stay
below `hi`, and the four numbers of the list are `e₁`, `c₁`, `p₁` and `t₁`. -/
noncomputable def classesOk (P E n4 W hi e₁ c₁ p₁ t₁ : Nat) (cls : List (Class (Bundle mark win n T)))
    (next e c p t : Nat) : Bool :=
  List.rec (fun next e c p t => if! (Nat.ble next hi) then if! (Nat.beq e e₁) then if! (Nat.beq c c₁) then
      if! (Nat.beq p p₁) then Nat.beq t t₁ else false else false else false else false)
    (fun cl _ go next e c p t => Class.rec (fun s gs =>
      if! (Nat.ble next s) then
        groupsOk W E n4 P s gs 0 0 0 0 18446744073709551616 fun tot sq mx mn => force tot fun tot =>
          go (Nat.succ s) (Nat.add e (Nat.sub tot mx)) (Nat.add c (Nat.sub tot mn))
            (Nat.add p (Nat.sub (Nat.mul tot tot) sq)) (Nat.add t tot)
      else false) cl)
    cls next e c p t

end check

/-- The numbers that the test uses fit together: patterns have `h < 16` symptoms, the window `w` is one of `T`, there are `m`
detectors and `n` symptoms, `E` has the three upper bits of the lanes of the symptoms, and `W` is what the lanes of the
windows and the last lane have to be. -/
def constsOk (h m n T w P E n4 W : Nat) : Bool :=
  Nat.blt h 16 && Nat.blt w T && Nat.beq P (Nat.pow 2 m) && Nat.beq n4 (Nat.mul 4 n)
    && Nat.beq (Nat.mul E 15) (Nat.mul 14 (Nat.sub (Nat.pow 2 n4) 1))
    && Nat.beq W (Nat.add (Nat.shiftLeft h (Nat.mul 4 w)) (Nat.shiftLeft h (Nat.mul 4 T)))

/-! ## What the lanes say -/

private theorem sumOver_cons (i : Nat) (F : List Nat) (g : Nat → Nat) : sumOver (i :: F) g = g i + sumOver F g := rfl

private theorem sumOver_append (F F' : List Nat) (g : Nat → Nat) : sumOver (F ++ F') g = sumOver F g + sumOver F' g := by
  induction F with
  | nil => exact (Nat.zero_add _).symm
  | cons i F ih => rw [List.cons_append, sumOver_cons, sumOver_cons, ih, Nat.add_assoc]

private theorem sumOver_perm {F F' : List Nat} (h : F.Perm F') (g : Nat → Nat) : sumOver F g = sumOver F' g := by
  induction h with
  | nil => rfl
  | cons i _ ih => rw [sumOver_cons, sumOver_cons, ih]
  | swap i j F => simp only [sumOver_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem xorOver_cons (i : Nat) (F : List Nat) (g : Nat → Nat) : xorOver (i :: F) g = g i ^^^ xorOver F g := rfl

private theorem xorOver_append (F F' : List Nat) (g : Nat → Nat) : xorOver (F ++ F') g = xorOver F g ^^^ xorOver F' g := by
  induction F with
  | nil => exact (Nat.zero_xor _).symm
  | cons i F ih => rw [List.cons_append, xorOver_cons, xorOver_cons, ih, Nat.xor_assoc]

private theorem sum_ite (p : Nat → Bool) (F : List Nat) : (F.map fun i => if p i then 1 else 0).sum =
    (F.filter p).length := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [List.map_cons, List.sum_cons, ih, List.filter_cons]; cases p i <;> simp; omega

private theorem nodup_of_filter {F : List Nat} (h : ∀ j, (F.filter fun i => decide (i = j)).length ≤ 1) : F.Nodup := by
  induction F with
  | nil => exact List.nodup_nil
  | cons i F ih =>
    refine List.nodup_cons.2 ⟨fun mem => ?_, ih fun j => ?_⟩
    · have := h i
      rw [List.filter_cons, if_pos (by simp), List.length_cons] at this
      have none : (F.filter fun x => decide (x = i)) = [] := List.length_eq_zero_iff.1 (by omega)
      exact absurd (List.mem_filter.2 ⟨mem, by simp⟩) (none ▸ List.not_mem_nil)
    · have := h j
      rw [List.filter_cons] at this
      split at this
      · rw [List.length_cons] at this; omega
      · exact this

section lanes
variable {win : Nat → Nat} {n T : Nat}

/-- The lanes of one symptom. -/
private theorem lane_unit (i j : Nat) : lane 4 (unit win n T i) j
    = (if j = i then 1 else 0) + ((if j = n + win i then 1 else 0) + if j = n + T then 1 else 0) := by
  have one (a j : Nat) : lane 4 (1 <<< (4 * a)) j = if j = a then 1 else 0 := lane_single (by decide) a j
  have two (j : Nat) : lane 4 (1 <<< (4 * (n + win i)) + 1 <<< (4 * (n + T))) j
      = (if j = n + win i then 1 else 0) + if j = n + T then 1 else 0 :=
    (lane_add (fun j => by rw [one (n + win i), one (n + T)]; split <;> split <;> omega) j).trans
      (by rw [one (n + win i), one (n + T)])
  show lane 4 (1 <<< (4 * i) + (1 <<< (4 * (n + win i)) + 1 <<< (4 * (n + T)))) j = _
  rw [lane_add (fun j => by rw [one i, two]; split <;> split <;> split <;> omega) j, one i, two]

/-- The lanes of a short list of symptoms count the symptoms. -/
private theorem lane_sum {F : List Nat} (inside : ∀ i ∈ F, i < n ∧ win i < T) (short : F.length < 16) (j : Nat) :
    lane 4 (sumOver F (unit win n T)) j = (F.map fun i => lane 4 (unit win n T i) j).sum ∧
      lane 4 (sumOver F (unit win n T)) j ≤ F.length := by
  induction F generalizing j with
  | nil => exact ⟨by simp [sumOver, lane], by simp [sumOver, lane]⟩
  | cons i F ih =>
    obtain ⟨hi, hw⟩ := inside i List.mem_cons_self
    have ih := ih (fun a ha => inside a (List.mem_cons_of_mem i ha)) (by rw [List.length_cons] at short; omega)
    have small (j : Nat) : lane 4 (unit win n T i) j ≤ 1 := by rw [lane_unit]; split <;> split <;> split <;> omega
    rw [List.length_cons] at short ⊢
    rw [sumOver_cons, lane_add (fun j => by have := small j; have := (ih j).2; omega) j, (ih j).1, List.map_cons,
      List.sum_cons]
    have := small j; have := (ih j).2; have := (ih j).1
    exact ⟨rfl, by omega⟩

/-- **What the lanes of a pattern say.**  If the lanes of the windows and the last lane are right, and no lane of a symptom
has more than one, then the pattern has `h` different symptoms, all in the window `w`. -/
private theorem of_lanes {F : List Nat} {h w : Nat} (inside : ∀ i ∈ F, i < n ∧ win i < T) (hh : h < 16) (hw : w < T)
    (top : sumOver F (unit win n T) >>> (4 * n) = h <<< (4 * w) + h <<< (4 * T))
    (mask : sumOver F (unit win n T) &&& fill 4 14 n = 0) : F.Nodup ∧ F.length = h ∧ ∀ i ∈ F, win i = w := by
  -- the lanes of the windows and the last lane
  have single (a j : Nat) : lane 4 (h <<< (4 * a)) j = if j = a then h else 0 := lane_single (by simpa using hh) a j
  have above (j : Nat) : lane 4 (sumOver F (unit win n T)) (j + n) = (if j = w then h else 0) + if j = T then h else 0 := by
    rw [← lane_shiftRight, top, lane_add (fun j => by rw [single, single]; split <;> split <;> omega) j, single, single]
  -- there are few symptoms
  have size : F.length * 2 ^ (4 * (n + T)) ≤ sumOver F (unit win n T) := by
    clear inside top mask above
    induction F with
    | nil => simp
    | cons i F ih =>
      have : 2 ^ (4 * (n + T)) ≤ unit win n T i := by
        show _ ≤ 1 <<< (4 * i) + (1 <<< (4 * (n + win i)) + 1 <<< (4 * (n + T)))
        rw [Nat.one_shiftLeft (4 * (n + T))]
        exact Nat.le_trans (Nat.le_add_left _ _) (Nat.le_add_left _ _)
      rw [List.length_cons, Nat.succ_mul, sumOver_cons]; omega
  have last : sumOver F (unit win n T) >>> (4 * (n + T)) = h := by
    have small : h * 2 ^ (4 * w) < 2 ^ (4 * T) := by
      have : h * 2 ^ (4 * w) < 2 ^ 4 * 2 ^ (4 * w) := Nat.mul_lt_mul_of_pos_right (by simpa using hh) (Nat.two_pow_pos _)
      rw [← Nat.pow_add] at this
      exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right Nat.two_pos (by omega))
    rw [Nat.mul_add, Nat.shiftRight_add, top, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq, Nat.shiftLeft_eq,
      Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, Nat.zero_add]
  have few : F.length ≤ h := by
    rw [← last, Nat.shiftRight_eq_div_pow]; exact (Nat.le_div_iff_mul_le (Nat.two_pow_pos _)).2 size
  have lanes := lane_sum inside (by omega : F.length < 16)
  -- the last lane has the number of symptoms
  have len : F.length = h := by
    have all : (F.map fun i => lane 4 (unit win n T i) (T + n)).sum = F.length := by
      clear top mask above size last few lanes
      induction F with
      | nil => rfl
      | cons i F ih =>
        obtain ⟨hi, hw⟩ := inside i List.mem_cons_self
        rw [List.map_cons, List.sum_cons, ih fun a ha => inside a (List.mem_cons_of_mem i ha), lane_unit,
          List.length_cons]
        split <;> split <;> split <;> omega
    have := above T
    rw [(lanes (T + n)).1, all, if_neg (by omega), if_pos rfl] at this
    omega
  -- the lane of the window has all of them
  have window : (F.filter fun i => win i == w).length = F.length := by
    have count : (F.map fun i => lane 4 (unit win n T i) (w + n)).sum = (F.filter fun i => win i == w).length := by
      rw [← sum_ite]
      refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
      obtain ⟨hi, hw'⟩ := inside i hi
      rw [lane_unit, if_neg (by omega : ¬ w + n = i), if_neg (by omega : ¬ w + n = n + T)]
      by_cases e : win i = w
      · rw [if_pos (by omega : w + n = n + win i), if_pos (by simpa using e)]
      · rw [if_neg (by omega : ¬ w + n = n + win i), if_neg (by simpa using e)]
    have := above w
    rw [(lanes (w + n)).1, count, if_pos rfl, if_neg (by omega)] at this
    omega
  have every : ∀ i ∈ F, win i = w := fun i hi => by
    have := List.filter_eq_self.1 (List.filter_sublist.eq_of_length window) i hi
    simpa using this
  refine ⟨nodup_of_filter fun j => ?_, len, every⟩
  -- no symptom occurs twice
  by_cases hj : j < n
  · have count : (F.map fun i => lane 4 (unit win n T i) j).sum = (F.filter fun i => decide (i = j)).length := by
      rw [← sum_ite]
      refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
      obtain ⟨hi, hw'⟩ := inside i hi
      rw [lane_unit, if_neg (by omega : ¬ j = n + win i), if_neg (by omega : ¬ j = n + T)]
      by_cases e : i = j
      · rw [if_pos e.symm, if_pos (by simpa using e)]
      · rw [if_neg (fun e' => e e'.symm), if_neg (by simpa using e)]
    have zero : lane 4 (sumOver F (unit win n T) &&& fill 4 14 n) j = 0 := by rw [mask]; simp [lane]
    rw [lane_and, (lanes j).1, count, lane_fill (by decide), if_pos hj] at zero
    have le := (lanes j).2
    rw [(lanes j).1, count] at le
    have small : (F.filter fun i => decide (i = j)).length < 16 := by omega
    have all : ∀ c < 16, c &&& 14 = 0 → c ≤ 1 := by decide
    exact all _ small zero
  · have none : (F.filter fun i => decide (i = j)) = [] := List.filter_eq_nil_iff.2 fun i hi => by
      have := (inside i hi).1
      simp; omega
    rw [none]; exact Nat.zero_le 1

end lanes

/-! ## What the test says -/

/-- What the numbers of the test are, see `constsOk`. -/
structure Consts (h m n T w P E n4 W : Nat) : Prop where
  few : h < 16
  window : w < T
  power : P = 2 ^ m
  four : n4 = 4 * n
  mask : E = fill 4 14 n
  lanes : W = h <<< (4 * w) + h <<< (4 * T)

theorem constsOk_sound {h m n T w P E n4 W : Nat} (ok : constsOk h m n T w P E n4 W = true) : Consts h m n T w P E n4 W := by
  simp only [constsOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ok
  obtain ⟨⟨⟨⟨⟨few, window⟩, power⟩, four⟩, mask⟩, lanes⟩ := ok
  subst four
  exact ⟨few, window, power, rfl, eq_fill (by decide) mask, lanes⟩

section sound
variable {mark win : Nat → Nat} {n T : Nat}

/-- The symptoms of a pattern. -/
def marksOf (bs : List (Bundle mark win n T)) : List Nat := bs.flatMap (·.F)

/-- The patterns of a class of the certificate. -/
def classOf (cl : Class (Bundle mark win n T)) : List (List (List Nat)) := cl.groups.map fun g => g.patterns.map marksOf

/-- The classes that the certificate stands for. -/
def meaning (cls : List (Class (Bundle mark win n T))) : List (List (List (List Nat))) := cls.map classOf

private theorem and_true {a b : Bool} (h : (if! a then b else false) = true) : a = true ∧ b = true := by
  cases a
  · cases h
  · exact ⟨rfl, h⟩

private theorem sums_eq (bs : List (Bundle mark win n T)) (X Y : Nat) (k : Nat → Nat → Bool) :
    sums bs X Y k = k (X ^^^ xorOver (marksOf bs) mark) (Y + sumOver (marksOf bs) (unit win n T)) := by
  induction bs generalizing X Y with
  | nil =>
    show k X Y = k (X ^^^ 0) (Y + 0)
    rw [Nat.xor_zero, Nat.add_zero]
  | cons b bs ih =>
    have step : sums (b :: bs) X Y k = sums bs (X ^^^ b.x) (Y + b.y) k := rfl
    have marks : marksOf (b :: bs) = b.F ++ marksOf bs := List.flatMap_cons ..
    rw [step, ih, marks, xorOver_append, sumOver_append, b.flips, b.lanes, Nat.xor_assoc, Nat.add_assoc]

private theorem inside_marks (bs : List (Bundle mark win n T)) : ∀ i ∈ marksOf bs, i < n ∧ win i < T := by
  intro i hi
  obtain ⟨b, -, hb⟩ := List.mem_flatMap.1 hi
  have := List.all_eq_true.1 b.inside i hb
  simpa using this

/-- What the test shows for one pattern: `h` different symptoms in the window `w`, which flip `key` together. -/
structure Fine (mark win : Nat → Nat) (n h w key : Nat) (F : List Nat) : Prop where
  nodup : F.Nodup
  length : F.length = h
  inside : ∀ i ∈ F, i < n ∧ win i = w
  flips : xorOver F mark = key

/-- The lanes of a pattern, as numbers. -/
private noncomputable abbrev tally (win : Nat → Nat) (n T : Nat) (bs : List (Bundle mark win n T)) : Nat :=
  sumOver (marksOf bs) (unit win n T)

variable {h m w P E n4 W : Nat}

private theorem groupOk_sound (C : Consts h m n T w P E n4 W) {key : Nat} {ps : List (List (Bundle mark win n T))}
    {next cnt : Nat} {k : Nat → Bool}
    (ok : groupOk W E n4 key ps next cnt k = true) :
    (∀ bs ∈ ps, Fine mark win n h w key (marksOf bs) ∧ next ≤ tally win n T bs) ∧
      (ps.map (tally win n T)).Pairwise (· < ·) ∧ k (cnt + ps.length) = true := by
  induction ps generalizing next cnt with
  | nil => exact ⟨nofun, .nil, ok⟩
  | cons bs ps ih =>
    have step : groupOk W E n4 key (bs :: ps) next cnt k = sums bs 0 0 fun X Y => force Y fun Y =>
        if! (Nat.beq X key) then if! (Nat.beq (Nat.shiftRight Y n4) W) then if! (Nat.beq (Nat.land Y E) 0) then
          if! (Nat.ble next Y) then groupOk W E n4 key ps (Nat.succ Y) (Nat.succ cnt) k
          else false else false else false else false := rfl
    rw [step, sums_eq, force_eq, Nat.zero_xor, Nat.zero_add] at ok
    obtain ⟨flips, ok⟩ := and_true ok
    obtain ⟨top, ok⟩ := and_true ok
    obtain ⟨mask, ok⟩ := and_true ok
    obtain ⟨le, ok⟩ := and_true ok
    have flips : xorOver (marksOf bs) mark = key := Nat.eq_of_beq_eq_true flips
    have top : tally win n T bs >>> (4 * n) = h <<< (4 * w) + h <<< (4 * T) := by
      rw [← C.lanes, ← C.four]; exact Nat.eq_of_beq_eq_true top
    have mask : tally win n T bs &&& fill 4 14 n = 0 := by rw [← C.mask]; exact Nat.eq_of_beq_eq_true mask
    have le : next ≤ tally win n T bs := Nat.le_of_ble_eq_true le
    obtain ⟨nodup, length, window⟩ := of_lanes (inside_marks bs) C.few C.window top mask
    obtain ⟨rest, rising, done⟩ := ih ok
    refine ⟨List.forall_mem_cons.2 ⟨⟨⟨nodup, length, fun i hi => ⟨(inside_marks bs i hi).1, window i hi⟩, flips⟩, le⟩,
      fun bs' h' => ⟨(rest bs' h').1, Nat.le_trans le (Nat.le_of_succ_le (rest bs' h').2)⟩⟩, ?_, ?_⟩
    · rw [List.map_cons, List.pairwise_cons]
      refine ⟨fun y hy => ?_, rising⟩
      obtain ⟨bs', h', rfl⟩ := List.mem_map.1 hy
      exact (rest bs' h').2
    · rw [List.length_cons]
      rwa [show cnt.succ + ps.length = cnt + (ps.length + 1) by omega] at done

private theorem if_max (a b : Nat) : (if! (Nat.ble a b) then b else a) = max a b := by
  by_cases h : a ≤ b
  · rw [Nat.ble_eq_true_of_le h, Nat.max_eq_right h]
  · have e : Nat.ble a b = false := Bool.eq_false_iff.2 fun t => h (Nat.le_of_ble_eq_true t)
    rw [e, Nat.max_eq_left (Nat.le_of_not_le h)]

private theorem if_min (a b : Nat) : (if! (Nat.ble a b) then a else b) = min a b := by
  by_cases h : a ≤ b
  · rw [Nat.ble_eq_true_of_le h, Nat.min_eq_left h]
  · have e : Nat.ble a b = false := Bool.eq_false_iff.2 fun t => h (Nat.le_of_ble_eq_true t)
    rw [e, Nat.min_eq_right (Nat.le_of_not_le h)]

/-- What the test shows for the groups of one class. -/
structure GroupsFine (mark win : Nat → Nat) (n T h w P s lo : Nat) (gs : List (Group (Bundle mark win n T))) : Prop where
  each : ∀ g ∈ gs, lo ≤ g.key ∧ g.key % P = s ∧ (∀ bs ∈ g.patterns, Fine mark win n h w g.key (marksOf bs)) ∧
    (g.patterns.map (tally win n T)).Pairwise (· < ·)
  rising : (gs.map (·.key)).Pairwise (· < ·)

private theorem groupsOk_sound (C : Consts h m n T w P E n4 W) {s : Nat} {gs : List (Group (Bundle mark win n T))}
    {nextKey tot sq mx mn : Nat}
    {k : Nat → Nat → Nat → Nat → Bool} (ok : groupsOk W E n4 P s gs nextKey tot sq mx mn k = true) :
    GroupsFine mark win n T h w P s nextKey gs ∧ ∃ mx' mn', mx' = max mx ((gs.map (·.patterns.length)).foldr max 0) ∧
      mn' ≤ mn ∧ (∀ g ∈ gs, mn' ≤ g.patterns.length) ∧
      k (tot + (gs.map (·.patterns.length)).sum) (sq + (gs.map fun g => g.patterns.length ^ 2).sum) mx' mn' = true := by
  induction gs generalizing nextKey tot sq mx mn with
  | nil => exact ⟨⟨nofun, .nil⟩, mx, mn, (Nat.max_eq_left (Nat.zero_le mx)).symm, Nat.le_refl _, nofun, ok⟩
  | cons g gs ih =>
    obtain ⟨key, ps⟩ := g
    have step : groupsOk W E n4 P s (⟨key, ps⟩ :: gs) nextKey tot sq mx mn k =
        if! (Nat.ble nextKey key) then if! (Nat.beq (Nat.mod key P) s) then
          groupOk W E n4 key ps 0 0 fun c => force c fun c =>
            groupsOk W E n4 P s gs (Nat.succ key) (Nat.add tot c) (Nat.add sq (Nat.mul c c))
              (if! (Nat.ble mx c) then c else mx) (if! (Nat.ble c mn) then c else mn) k
        else false else false := rfl
    rw [step] at ok
    obtain ⟨le, ok⟩ := and_true ok
    obtain ⟨part, ok⟩ := and_true ok
    obtain ⟨fine, rising, ok⟩ := groupOk_sound C ok
    rw [force_eq, Nat.zero_add, if_max, if_min] at ok
    obtain ⟨⟨each, keys⟩, mx', mn', hmx, hmn, least, done⟩ := ih ok
    refine ⟨⟨List.forall_mem_cons.2 ⟨⟨Nat.le_of_ble_eq_true le, Nat.eq_of_beq_eq_true part, fun bs hbs => (fine bs hbs).1,
      rising⟩, fun g hg => ⟨Nat.le_trans (Nat.le_of_ble_eq_true le) (Nat.le_of_succ_le (each g hg).1), (each g hg).2⟩⟩,
      ?_⟩, mx', mn', ?_, ?_, ?_, ?_⟩
    · rw [List.map_cons, List.pairwise_cons]
      refine ⟨fun y hy => ?_, keys⟩
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hy
      exact (each g hg).1
    · rw [hmx, List.map_cons, List.foldr_cons, Nat.max_assoc]
    · exact Nat.le_trans hmn (Nat.min_le_right ..)
    · exact List.forall_mem_cons.2 ⟨Nat.le_trans hmn (Nat.min_le_left ..), least⟩
    · rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, Nat.pow_two, ← Nat.add_assoc, ← Nat.add_assoc]
      exact done

/-- What the test shows for a list of classes: their syndromes rise from `lo`. -/
structure ClassesFine (mark win : Nat → Nat) (n T h w P lo hi : Nat) (cls : List (Class (Bundle mark win n T))) :
    Prop where
  each : ∀ cl ∈ cls, lo ≤ cl.syndrome ∧ cl.syndrome < hi ∧ GroupsFine mark win n T h w P cl.syndrome 0 cl.groups
  rising : (cls.map (·.syndrome)).Pairwise (· < ·)

private theorem total_classOf (cl : Class (Bundle mark win n T)) :
    total (classOf cl) = (cl.groups.map (·.patterns.length)).sum := by
  simp [total, classOf, List.map_map, Function.comp_def]

private theorem largest_classOf (cl : Class (Bundle mark win n T)) :
    largest (classOf cl) = (cl.groups.map (·.patterns.length)).foldr max 0 := by
  simp [largest, classOf, List.map_map, Function.comp_def]

private theorem squares_classOf (cl : Class (Bundle mark win n T)) :
    ((classOf cl).map fun g => g.length ^ 2).sum = (cl.groups.map fun g => g.patterns.length ^ 2).sum := by
  simp [classOf, List.map_map, Function.comp_def]

/-- The smallest group is at least as large as a number that is at most the size of each group. -/
private theorem le_smallest {K : List (List (List Nat))} {a : Nat} (h : ∀ g ∈ K, a ≤ g.length) :
    total K - smallest K ≤ total K - a := by
  cases K with
  | nil => simp [total]
  | cons g K =>
    have first : a ≤ total (g :: K) := by rw [total_cons]; have := h g List.mem_cons_self; omega
    have all : ∀ (L : List (List (List Nat))) (b : Nat), a ≤ b → (∀ g ∈ L, a ≤ g.length) →
        a ≤ (L.map List.length).foldr min b := by
      intro L b hb hL
      induction L with
      | nil => exact hb
      | cons g L ih =>
        rw [List.map_cons, List.foldr_cons]
        exact Nat.le_min.2 ⟨hL g List.mem_cons_self, ih fun g' hg' => hL g' (List.mem_cons_of_mem g hg')⟩
    have := all (g :: K) (total (g :: K)) first h
    rw [smallest]; omega

private theorem classesOk_sound (C : Consts h m n T w P E n4 W) {hi e₁ c₁ p₁ t₁ : Nat} {cls : List (Class
    (Bundle mark win n T))} {next e c p t : Nat}
    (ok : classesOk P E n4 W hi e₁ c₁ p₁ t₁ cls next e c p t = true) :
    next ≤ hi ∧ ClassesFine mark win n T h w P next hi cls ∧ e + every (meaning cls) = e₁ ∧
      (∃ c', cheapest (meaning cls) ≤ c' ∧ c + c' = c₁) ∧ p + pairs (meaning cls) = p₁ ∧ t + count (meaning cls) = t₁ := by
  induction cls generalizing next e c p t with
  | nil =>
    have step : classesOk P E n4 W hi e₁ c₁ p₁ t₁ ([] : List (Class (Bundle mark win n T))) next e c p t =
        if! (Nat.ble next hi) then if! (Nat.beq e e₁) then if! (Nat.beq c c₁) then
          if! (Nat.beq p p₁) then Nat.beq t t₁ else false else false else false else false := rfl
    rw [step] at ok
    obtain ⟨le, ok⟩ := and_true ok
    obtain ⟨he, ok⟩ := and_true ok
    obtain ⟨hc, ok⟩ := and_true ok
    obtain ⟨hp, ht⟩ := and_true ok
    exact ⟨Nat.le_of_ble_eq_true le, ⟨nofun, .nil⟩, Nat.eq_of_beq_eq_true he, ⟨0, Nat.le_refl _, Nat.eq_of_beq_eq_true hc⟩,
      Nat.eq_of_beq_eq_true hp, Nat.eq_of_beq_eq_true ht⟩
  | cons cl cls ih =>
    obtain ⟨s, gs⟩ := cl
    have step : classesOk P E n4 W hi e₁ c₁ p₁ t₁ (⟨s, gs⟩ :: cls) next e c p t =
        if! (Nat.ble next s) then
          groupsOk W E n4 P s gs 0 0 0 0 18446744073709551616 fun tot sq mx mn => force tot fun tot =>
            classesOk P E n4 W hi e₁ c₁ p₁ t₁ cls (Nat.succ s) (Nat.add e (Nat.sub tot mx)) (Nat.add c (Nat.sub tot mn))
              (Nat.add p (Nat.sub (Nat.mul tot tot) sq)) (Nat.add t tot)
        else false := rfl
    rw [step] at ok
    obtain ⟨le, ok⟩ := and_true ok
    obtain ⟨fine, mx', mn', hmx, -, least, ok⟩ := groupsOk_sound C ok
    rw [force_eq, Nat.zero_add, Nat.zero_add] at ok
    obtain ⟨below, ⟨each, rising⟩, he, ⟨c', hc', hc⟩, hp, ht⟩ := ih ok
    have le : next ≤ s := Nat.le_of_ble_eq_true le
    have tot : total (classOf (mark := mark) ⟨s, gs⟩) = (gs.map (·.patterns.length)).sum := total_classOf _
    have large : largest (classOf (mark := mark) ⟨s, gs⟩) = (gs.map (·.patterns.length)).foldr max 0 := largest_classOf _
    have squares : ((classOf (mark := mark) ⟨s, gs⟩).map fun g => g.length ^ 2).sum =
        (gs.map fun g => g.patterns.length ^ 2).sum := squares_classOf _
    have cheap : total (classOf (mark := mark) ⟨s, gs⟩) - smallest (classOf ⟨s, gs⟩) ≤
        total (classOf (mark := mark) ⟨s, gs⟩) - mn' := le_smallest fun g hg => by
      obtain ⟨g', hg', rfl⟩ := List.mem_map.1 hg
      rw [List.length_map]; exact least g' hg'
    simp only [meaning, List.map_cons] at he hc' hp ht ⊢
    refine ⟨Nat.le_trans le (Nat.le_of_succ_le below), ⟨List.forall_mem_cons.2 ⟨⟨le, below, fine⟩, fun cl hcl =>
      ⟨Nat.le_trans le (Nat.le_of_succ_le (each cl hcl).1), (each cl hcl).2⟩⟩, ?_⟩, ?_,
      ⟨total (classOf (mark := mark) ⟨s, gs⟩) - mn' + c', ?_, ?_⟩, ?_, ?_⟩
    · rw [List.map_cons, List.pairwise_cons]
      refine ⟨fun y hy => ?_, rising⟩
      obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hy
      exact (each cl hcl).1
    · rw [every, List.map_cons, List.sum_cons, tot, large, ← he, every, hmx, Nat.max_eq_right (Nat.zero_le _)]
      show _ = Nat.add e (Nat.sub _ _) + _
      simp only [Nat.add_eq, Nat.sub_eq]; omega
    · rw [cheapest, List.map_cons, List.sum_cons]
      exact Nat.add_le_add cheap hc'
    · rw [← hc, tot]; show _ = Nat.add c (Nat.sub _ _) + _; simp only [Nat.add_eq, Nat.sub_eq]; omega
    · rw [pairs, List.map_cons, List.sum_cons, tot, squares, ← hp, pairs, Nat.pow_two]
      show _ = Nat.add p (Nat.sub (Nat.mul _ _) _) + _
      simp only [Nat.add_eq, Nat.sub_eq, Nat.mul_eq]; omega
    · rw [count, List.map_cons, List.sum_cons, tot, ← ht, count]
      show _ = Nat.add t _ + _
      simp only [Nat.add_eq]; omega

/-! ## From the test to the classes -/

variable {G : Graph}

private theorem reads (marked : eachOk (markOk mark m) n G 0 = true) {key : Nat} {F : List Nat}
    (f : Fine mark win n h w key F) : G.syndrome (picked F) = key % 2 ^ m ∧ G.observables (picked F) = key >>> m := by
  have inside : ∀ i ∈ F, i < G.length := fun i hi => by rw [length_of_each marked]; exact (f.inside i hi).1
  rw [syndrome_of_marks marked f.nodup inside, observables_of_marks marked f.nodup inside, f.flips]
  exact ⟨rfl, rfl⟩

private theorem facts (marked : eachOk (markOk mark m) n G 0 = true) (C : Consts h m n T w P E n4 W) {lo hi : Nat}
    {cls : List (Class (Bundle mark win n T))} (F : ClassesFine mark win n T h w P lo hi cls)
    {cl : Class (Bundle mark win n T)} (hcl : cl ∈ cls) {gr : Group (Bundle mark win n T)} (hgr : gr ∈ cl.groups)
    {a : List Nat} (ha : a ∈ gr.patterns.map marksOf) :
    Fine mark win n h w gr.key a ∧ G.syndrome (picked a) = cl.syndrome ∧ G.observables (picked a) = gr.key >>> m ∧
      gr.key % 2 ^ m = cl.syndrome := by
  obtain ⟨bs, hbs, rfl⟩ := List.mem_map.1 ha
  obtain ⟨-, part, fine, -⟩ := (F.each cl hcl).2.2.each gr hgr
  have f := fine bs hbs
  rw [C.power] at part
  exact ⟨f, (reads marked f).1.trans part, (reads marked f).2, part⟩

private theorem same_of_parts {a b m : Nat} (low : a % 2 ^ m = b % 2 ^ m) (high : a >>> m = b >>> m) : a = b := by
  rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow] at high
  rw [← Nat.div_add_mod a (2 ^ m), ← Nat.div_add_mod b (2 ^ m), low, high]

private theorem perm_of_picked {a b : List Nat} (na : a.Nodup) (nb : b.Nodup) (e : picked a = picked b) : a.Perm b := by
  refine (List.perm_ext_iff_of_nodup na nb).2 fun i => ?_
  have e' : a.contains i = b.contains i := congrFun e i
  rw [← List.contains_iff_mem, ← List.contains_iff_mem, e']

private theorem pairwise_of_map {α β : Type} {f : α → β} {R : β → β → Prop} {S : α → α → Prop} {l : List α}
    (h : (l.map f).Pairwise R) (to : ∀ a ∈ l, ∀ b ∈ l, R (f a) (f b) → S a b) : l.Pairwise S :=
  (List.pairwise_map.1 h).imp_of_mem fun ha hb r => to _ ha _ hb r

/-- **The classes that pass the test are classes.** -/
theorem classes_of_fine (marked : eachOk (markOk mark m) n G 0 = true) (C : Consts h m n T w P E n4 W) {lo hi : Nat}
    {cls : List (Class (Bundle mark win n T))} (F : ClassesFine mark win n T h w P lo hi cls) :
    G.Classes h win T lo hi (meaning cls) := by
  have group : ∀ {cl : Class (Bundle mark win n T)} {g : List (List Nat)}, g ∈ classOf cl →
      ∃ gr ∈ cl.groups, g = gr.patterns.map marksOf := fun hg => by
    obtain ⟨gr, hgr, rfl⟩ := List.mem_map.1 hg
    exact ⟨gr, hgr, rfl⟩
  have fact : ∀ {cl : Class (Bundle mark win n T)}, cl ∈ cls → ∀ {g : List (List Nat)}, g ∈ classOf cl →
      ∀ {a : List Nat}, a ∈ g → ∃ key, Fine mark win n h w key a ∧ G.syndrome (picked a) = cl.syndrome := by
    intro cl hcl g hg a ha
    obtain ⟨gr, hgr, rfl⟩ := group hg
    have := facts marked C F hcl hgr ha
    exact ⟨gr.key, this.1, this.2.1⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro K hK g hg a ha
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    obtain ⟨key, f, -⟩ := fact hcl hg ha
    exact ⟨f.nodup, f.length, fun i hi => by rw [length_of_each marked]; exact (f.inside i hi).1⟩
  · intro K hK
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    refine ⟨w, C.window, fun g hg a ha i hi => ?_⟩
    obtain ⟨key, f, -⟩ := fact hcl hg ha
    exact (f.inside i hi).2
  · intro K hK g hg a ha
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    obtain ⟨key, -, e⟩ := fact hcl hg ha
    rw [e]
    exact ⟨(F.each cl hcl).1, (F.each cl hcl).2.1⟩
  · refine List.pairwise_map.2 (pairwise_of_map F.rising fun cl hcl cl' hcl' lt g hg a ha g' hg' b hb => ?_)
    obtain ⟨-, -, e⟩ := fact hcl hg ha
    obtain ⟨-, -, e'⟩ := fact hcl' hg' hb
    rw [e, e']
    exact lt
  · intro K hK g hg a ha g' hg' b hb
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    obtain ⟨-, -, e⟩ := fact hcl hg ha
    obtain ⟨-, -, e'⟩ := fact hcl hg' hb
    rw [e, e']
  · intro K hK
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    refine List.pairwise_map.2 (pairwise_of_map (F.each cl hcl).2.2.rising fun gr hgr gr' hgr' lt a ha b hb e => ?_)
    obtain ⟨-, -, o, part⟩ := facts marked C F hcl hgr ha
    obtain ⟨-, -, o', part'⟩ := facts marked C F hcl hgr' hb
    rw [o, o'] at e
    exact absurd (same_of_parts (part.trans part'.symm) e) (Nat.ne_of_lt lt)
  · intro K hK g hg a ha b hb
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    obtain ⟨gr, hgr, rfl⟩ := group hg
    rw [(facts marked C F hcl hgr ha).2.2.1, (facts marked C F hcl hgr hb).2.2.1]
  · intro K hK g hg
    obtain ⟨cl, hcl, rfl⟩ := List.mem_map.1 hK
    obtain ⟨gr, hgr, rfl⟩ := group hg
    obtain ⟨-, -, fine, rising⟩ := (F.each cl hcl).2.2.each gr hgr
    refine List.pairwise_map.2 (pairwise_of_map rising fun bs hbs bs' hbs' lt e => ?_)
    have equal := sumOver_perm (perm_of_picked (fine bs hbs).nodup (fine bs' hbs').nodup e) (unit win n T)
    exact absurd equal (Nat.ne_of_lt lt)

end sound

/-! ## Pieces -/

/-- **What the kernel has checked** for a list of classes: they are classes with syndromes from `lo` up to `hi`, and their
four numbers are `e`, at most `c`, `p` and `t`. -/
structure Checked (G : Graph) (h : Nat) (win : Nat → Nat) (T lo hi : Nat) (𝓐 : List (List (List (List Nat))))
    (e c p t : Nat) : Prop where
  classes : G.Classes h win T lo hi 𝓐
  le : lo ≤ hi
  every_eq : every 𝓐 = e
  cheapest_le : cheapest 𝓐 ≤ c
  pairs_eq : pairs 𝓐 = p
  count_eq : count 𝓐 = t

/-- No classes. -/
theorem Checked.nil (G : Graph) (h : Nat) (win : Nat → Nat) (T lo : Nat) : Checked G h win T lo lo [] 0 0 0 0 :=
  ⟨⟨nofun, nofun, nofun, .nil, nofun, nofun, nofun, nofun⟩, Nat.le_refl _, rfl, Nat.le_refl _, rfl, rfl⟩

/-- **One piece of the certificate**, which lies in the window `w`. -/
theorem Checked.piece {G : Graph} {mark win : Nat → Nat} {h m n T w P E n4 W lo hi e c p t : Nat}
    {cls : List (Class (Bundle mark win n T))} (marked : eachOk (markOk mark m) n G 0 = true)
    (consts : constsOk h m n T w P E n4 W = true) (ok : classesOk P E n4 W hi e c p t cls lo 0 0 0 0 = true) :
    Checked G h win T lo hi (meaning cls) e c p t := by
  have C := constsOk_sound consts
  obtain ⟨le, fine, he, ⟨c', hc', hc⟩, hp, ht⟩ := classesOk_sound C ok
  exact ⟨classes_of_fine marked C fine, le, by omega, by omega, by omega, by omega⟩

/-- Two pieces after each other. -/
theorem Checked.append {G : Graph} {h : Nat} {win : Nat → Nat} {T lo mid hi : Nat} {𝓐 𝓑 : List (List (List (List Nat)))}
    {e c p t e' c' p' t' : Nat} (a : Checked G h win T lo mid 𝓐 e c p t) (b : Checked G h win T mid hi 𝓑 e' c' p' t') :
    Checked G h win T lo hi (𝓐 ++ 𝓑) (e + e') (c + c') (p + p') (t + t') := by
  have A := a.classes
  have B := b.classes
  have split : ∀ {q : List (List (List Nat)) → Prop}, (∀ K ∈ 𝓐, q K) → (∀ K ∈ 𝓑, q K) → ∀ K ∈ 𝓐 ++ 𝓑, q K :=
    fun ha hb K hK => (List.mem_append.1 hK).elim (ha K) (hb K)
  refine ⟨⟨split A.shape B.shape, split A.window B.window, split ?_ ?_, ?_, split A.same B.same, split A.groups B.groups,
    split A.alike B.alike, split A.different B.different⟩, Nat.le_trans a.le b.le, ?_, ?_, ?_, ?_⟩
  · exact fun K hK g hg x hx => ⟨(A.range K hK g hg x hx).1, Nat.lt_of_lt_of_le (A.range K hK g hg x hx).2 b.le⟩
  · exact fun K hK g hg x hx => ⟨Nat.le_trans a.le (B.range K hK g hg x hx).1, (B.range K hK g hg x hx).2⟩
  · refine List.pairwise_append.2 ⟨A.rising, B.rising, fun K hK K' hK' g hg x hx g' hg' y hy => ?_⟩
    exact Nat.lt_of_lt_of_le (A.range K hK g hg x hx).2 (B.range K' hK' g' hg' y hy).1
  · rw [← a.every_eq, ← b.every_eq, every, List.map_append, List.sum_append]; rfl
  · have := a.cheapest_le
    have := b.cheapest_le
    rw [cheapest, List.map_append, List.sum_append]
    exact Nat.add_le_add a.cheapest_le b.cheapest_le
  · rw [← a.pairs_eq, ← b.pairs_eq, pairs, List.map_append, List.sum_append]; rfl
  · rw [← a.count_eq, ← b.count_eq, count, List.map_append, List.sum_append]; rfl

end Halves
end LerProof
