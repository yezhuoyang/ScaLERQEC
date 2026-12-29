import LogicalQ.Fewest
/-!
# The first term of an error rate, from both sides

If `h` errors have the syndrome of `h` other ones and flip other observables, then no decoder has the right answer for both: it has one answer for one syndrome.  Here
such errors are put in groups with one syndrome, where each two errors flip different observables.

* `Derives.alike_twins`: for every decoder, the event happens for all errors of a group but one.  So `ℙ[E] ≥ Σ (|Y| − 1) · p^h·(1 − p)^(n − h)`.
* `Derives.fewest_first`: a decoder that finds the fewest errors has the answer of one of them.  So this is also its share of `ℙ[E]`, and all the rest needs `h + 1` errors.

The groups are a table, and the kernel of Lean looks only at the errors in it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-! ## A set of errors as a number -/

/-- The errors at the places that are the bits of `x`. -/
def fromBits (V : List ℕ) (x : ℕ) : Happened := chosen 0 V x.testBit

section
variable {V : List ℕ} {u : ℝ} {x y : ℕ}

theorem fromBits_flips : (fromBits V x).flips = flipBits V x := by rw [fromBits, chosen_flips, flipBits_eq]
theorem fromBits_count : (fromBits V x).count = manyBits V.length x := by rw [fromBits, chosen_count, manyBits_eq]
theorem fromBits_possible : Possible (same u (single V)) (fromBits V x) := possible_chosen

theorem fromBits_inj (hx : x < 2 ^ V.length) (hy : y < 2 ^ V.length) (h : fromBits V x = fromBits V y) : x = y := by
  refine Nat.eq_of_testBit_eq fun j => ?_
  by_cases hj : j < V.length
  · have a := chosen_at (i := 0) (x := x.testBit) hj
    have b := chosen_at (i := 0) (x := y.testBit) hj
    rw [← a, ← b]; exact congrArg (·.at (0 + j)) h
  · have le := Nat.pow_le_pow_right (n := 2) (by decide) (not_lt.1 hj)
    rw [Nat.testBit_lt_two_pow (hx.trans_le le), Nat.testBit_lt_two_pow (hy.trans_le le)]

/-- Everything that can happen has a number. -/
theorem Possible.number {T : Happened} (hT : Possible (same u (single V)) T) : ∃ x < 2 ^ V.length, T = fromBits V x ∧ ∀ j < V.length, x.testBit j = T.at j := by
  have bits : ∀ j < V.length, (Nat.ofBits fun i : Fin V.length => T.at i).testBit j = T.at j := fun j hj => by
    rw [Nat.testBit_ofBits_lt _ _ hj]
  refine ⟨Nat.ofBits fun i : Fin V.length => T.at i, Nat.ofBits_lt_two_pow _, ?_, bits⟩
  conv_lhs => rw [hT.form]
  exact chosen_congr fun j hj => (bits j hj).symm

/-- No other bits are flipped than those of the outputs. -/
theorem Possible.logical_lt {T : Happened} {D m : ℕ} (hT : Possible (same u (single V)) T) (low : ∀ v ∈ V, v < 2 ^ (D + m)) : T.logical D < 2 ^ m := by
  have all : ∀ {V : List ℕ} {x : ℕ}, (∀ v ∈ V, v < 2 ^ (D + m)) → flipBits V x < 2 ^ (D + m) := by
    intro V
    induction V with
    | nil => intro x _; exact Nat.two_pow_pos _
    | cons v V ih =>
      intro x low
      refine Nat.xor_lt_two_pow ?_ (ih fun w hw => low w (List.mem_cons_of_mem _ hw))
      split_ifs
      · exact low v List.mem_cons_self
      · exact Nat.two_pow_pos _
  obtain ⟨x, -, rfl, -⟩ := hT.number
  rw [Happened.logical, fromBits_flips, Nat.div_lt_iff_lt_mul (Nat.two_pow_pos D), Nat.mul_comm, ← Nat.pow_add]
  exact all low

theorem fromBits_prob : ℙ (same u (single V)) (· = fromBits V x) = u ^ manyBits V.length x * (1 - u) ^ (V.length - manyBits V.length x) := by
  rw [prob_this single_size fromBits_possible, chance, fromBits_count, single_length, Nat.cast_one, one_mul]
end

/-! ## The table -/

/-- Groups of errors in the order of their syndromes, to look them up: the syndrome of a group, and for each of its errors what it flips and its places as the bits of a
number. -/
inductive Alike
  | none : Alike
  | node (left : Alike) (syndrome : ℕ) (errors : List (ℕ × ℕ)) (right : Alike) : Alike

/-- Each error is a set of `w` places and has the syndrome `s`.  They flip different observables, in their order. -/
def alikeIn (V : List ℕ) (D w s : ℕ) : ℕ → List (ℕ × ℕ) → Bool
  | _, [] => true
  | least, (o, x) :: Y => Nat.ble least o && (Nat.blt x (2 ^ V.length) && (Nat.beq (manyBits V.length x) w && (Nat.beq (flipBits V x) (2 ^ D * o + s) && alikeIn V D w s (o + 1) Y)))

namespace Alike
/-- What is said about the errors is true, and the syndromes are in their order, from `lo` to `hi - 1`. -/
def fits (V : List ℕ) (D w : ℕ) : Alike → ℕ → ℕ → Bool
  | .none, _, _ => true
  | .node l s Y r, lo, hi => Nat.ble lo s && (Nat.blt s hi && (!Y.isEmpty && (alikeIn V D w s 0 Y && (l.fits V D w lo s && r.fits V D w (s + 1) hi))))

/-- The groups -/
def list : Alike → List (ℕ × List (ℕ × ℕ))
  | .none => []
  | .node l s Y r => l.list ++ (s, Y) :: r.list

/-- The group with the syndrome `a` -/
def look (a : ℕ) : Alike → List (ℕ × ℕ)
  | .none => []
  | .node l s Y r => if a = s then Y else if a < s then l.look a else r.look a

/-- How many errors, if `k` of `m` errors count. -/
def total (k : ℕ → ℕ) : Alike → ℕ
  | .none => 0
  | .node l _ Y r => l.total k + (k Y.length + r.total k)

theorem total_eq (k : ℕ → ℕ) : ∀ {t : Alike}, t.total k = (t.list.map fun y => k y.2.length).sum
  | .none => rfl
  | .node l s Y r => by simp [total, list, total_eq k (t := l), total_eq k (t := r)]

theorem look_mem {a : ℕ} {e : ℕ × ℕ} : ∀ {t : Alike}, e ∈ t.look a → ∃ y ∈ t.list, e ∈ y.2
  | .none, h => by simp [look] at h
  | .node l s Y r, h => by
    rw [look] at h
    split_ifs at h
    · exact ⟨(s, Y), by simp [list], h⟩
    · obtain ⟨y, hy, h⟩ := look_mem h; exact ⟨y, by simp [list, hy], h⟩
    · obtain ⟨y, hy, h⟩ := look_mem h; exact ⟨y, by simp [list, hy], h⟩
end Alike

section
variable {V : List ℕ} {D w : ℕ}

theorem alikeIn_right {s : ℕ} : ∀ {Y : List (ℕ × ℕ)} {least : ℕ}, alikeIn V D w s least Y = true →
    (∀ e ∈ Y, least ≤ e.1 ∧ e.2 < 2 ^ V.length ∧ manyBits V.length e.2 = w ∧ flipBits V e.2 = 2 ^ D * e.1 + s) ∧ Y.Pairwise (·.1 < ·.1)
  | [], _, _ => by simp
  | (o, x) :: Y, least, h => by
    simp only [alikeIn, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, Nat.beq_eq] at h
    obtain ⟨h1, h2, h3, h4, h⟩ := h
    obtain ⟨all, less⟩ := alikeIn_right h
    refine ⟨fun e he => ?_, List.pairwise_cons.2 ⟨fun e he => (all e he).1, less⟩⟩
    rcases List.mem_cons.1 he with rfl | he
    · exact ⟨h1, h2, h3, h4⟩
    · obtain ⟨a, b⟩ := all e he; exact ⟨by omega, b⟩

theorem Alike.fits_right : ∀ {t : Alike} {lo hi : ℕ}, t.fits V D w lo hi = true →
    (∀ y ∈ t.list, lo ≤ y.1 ∧ y.1 < hi ∧ y.2 ≠ [] ∧ alikeIn V D w y.1 0 y.2 = true) ∧ t.list.Pairwise (·.1 < ·.1)
  | .none, _, _, _ => by simp [list]
  | .node l s Y r, lo, hi, h => by
    simp only [fits, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff] at h
    obtain ⟨h1, h2, h3, h4, hl, hr⟩ := h
    obtain ⟨al, pl⟩ := fits_right hl
    obtain ⟨ar, pr⟩ := fits_right hr
    refine ⟨fun y hy => ?_, List.pairwise_append.2 ⟨pl, List.pairwise_cons.2 ⟨fun y hy => (ar y hy).1, pr⟩, fun a ha b hb => ?_⟩⟩
    · simp only [list, List.mem_append, List.mem_cons] at hy
      rcases hy with hy | rfl | hy
      · obtain ⟨a, b, c⟩ := al y hy; exact ⟨a, b.trans h2, c⟩
      · exact ⟨h1, h2, h3, h4⟩
      · obtain ⟨a, b, c⟩ := ar y hy; exact ⟨by omega, b, c⟩
    · have := (al a ha).2.1
      rcases List.mem_cons.1 hb with rfl | hb
      · exact this
      · have := (ar b hb).1; omega

/-! ### The same check, with fewer steps for the kernel -/

/-- What the error at each place flips, as a tree.  With a `two` stands how many places are on its left. -/
inductive Flips
  | one (v : ℕ) : Flips
  | two (size : ℕ) (left right : Flips) : Flips

namespace Flips
def list : Flips → List ℕ
  | .one v => [v]
  | .two _ l r => l.list ++ r.list
def fits : Flips → Bool
  | .one _ => true
  | .two n l r => Nat.beq l.list.length n && (l.fits && r.fits)
/-- What the error at the place `p` flips. -/
def look (p : ℕ) : Flips → ℕ
  | .one v => v
  | .two n l r => bif Nat.blt p n then l.look p else r.look (p - n)
/-- `x` has just `w` errors, and together they flip `a`. -/
def goes (F : Flips) : ℕ → ℕ → ℕ → Bool
  | 0, x, a => Nat.beq x 0 && Nat.beq a 0
  | w + 1, x, a => Nat.blt 0 x && F.goes w (x ^^^ 2 ^ x.log2) (a ^^^ F.look x.log2)

theorem look_right : ∀ {F : Flips} {p : ℕ}, F.fits = true → p < F.list.length → F.list[p]? = some (F.look p)
  | .one v, p, _, h => by obtain rfl : p = 0 := by simpa [list] using h
                          rfl
  | .two n l r, p, h, hp => by
    simp only [fits, Bool.and_eq_true, Nat.beq_eq] at h
    obtain ⟨h1, h2, h3⟩ := h
    rw [list, List.length_append] at hp
    rw [list, look, List.getElem?_append, h1]
    by_cases less : p < n
    · rw [if_pos less, look_right h2 (h1 ▸ less), (Nat.blt_eq ▸ less : Nat.blt p n = true), cond_true]
    · rw [if_neg less, look_right h3 (by omega), Bool.eq_false_iff.2 fun e => less (Nat.blt_eq ▸ e), cond_false]

theorem flipsAt_one : ∀ {V : List ℕ} {p v : ℕ}, V[p]? = some v → flipsAt V (fun j => decide (j = p)) = v
  | [], p, v, h => by simp at h
  | w :: V, 0, v, h => by
    obtain rfl : w = v := by simpa using h
    rw [flipsAt, flipsAt_congr (y := fun _ => false) fun j _ => by simp, flipsAt_none]; simp
  | w :: V, p + 1, v, h => by
    rw [flipsAt, flipsAt_congr (y := fun j => decide (j = p)) fun j _ => by simp, flipsAt_one (by simpa using h)]; simp

theorem goes_right {F : Flips} (fits : F.fits = true) : ∀ {w x a : ℕ}, x < 2 ^ F.list.length → F.goes w x a = true →
    manyBits F.list.length x = w ∧ flipBits F.list x = a
  | 0, x, a, _, h => by
    simp only [goes, Bool.and_eq_true, Nat.beq_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    have none : (0 : ℕ).testBit = fun _ => false := by funext j; simp
    have zero : ∀ n, many n (fun _ => false) = 0 := fun n => by induction n with
      | zero => rfl
      | succ n ih => rw [many, ih]; rfl
    rw [manyBits_eq, flipBits_eq, none, flipsAt_none]; exact ⟨zero _, rfl⟩
  | w + 1, x, a, hx, h => by
    simp only [goes, Bool.and_eq_true, Nat.blt_eq] at h
    obtain ⟨pos, h⟩ := h
    have low : x.log2 < F.list.length := (Nat.log2_lt (by omega)).2 hx
    have high : x.testBit x.log2 = true := Nat.testBit_log2 (by omega)
    have bits : (x ^^^ 2 ^ x.log2).testBit = fun j => x.testBit j ^^ decide (j = x.log2) := by
      funext j; rw [Nat.testBit_xor, Nat.testBit_two_pow]; simp only [eq_comm]
    obtain ⟨h1, h2⟩ := goes_right fits (Nat.xor_lt_two_pow hx (Nat.pow_lt_pow_right (by decide) low)) h
    rw [manyBits_eq, bits] at h1
    rw [flipBits_eq, bits, flipsAt_xor, flipsAt_one (look_right fits low)] at h2
    refine ⟨?_, ?_⟩
    · rw [manyBits_eq, ← size_without low high, ← h1]
      congr 1
      exact size_congr fun j _ => by
        by_cases e : j = x.log2
        · subst e; simp [high]
        · simp [e]
    · have := congrArg (· ^^^ F.look x.log2) h2
      simpa only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, ← flipBits_eq] using this
end Flips

/-- `alikeIn` with the tree -/
def alikeQuick (F : Flips) (D w n s : ℕ) : ℕ → List (ℕ × ℕ) → Bool
  | _, [] => true
  | least, (o, x) :: Y => Nat.ble least o && (Nat.blt x (2 ^ n) && (F.goes w x (2 ^ D * o + s) && alikeQuick F D w n s (o + 1) Y))
/-- `Alike.fits` with the tree -/
def Alike.quick (F : Flips) (D w n : ℕ) : Alike → ℕ → ℕ → Bool
  | .none, _, _ => true
  | .node l s Y r, lo, hi => Nat.ble lo s && (Nat.blt s hi && (!Y.isEmpty && (alikeQuick F D w n s 0 Y && (l.quick F D w n lo s && r.quick F D w n (s + 1) hi))))

theorem alikeQuick_right {F : Flips} (fits : F.fits = true) {s : ℕ} : ∀ {Y : List (ℕ × ℕ)} {least : ℕ}, alikeQuick F D w F.list.length s least Y = true →
    alikeIn F.list D w s least Y = true
  | [], _, _ => rfl
  | (o, x) :: Y, least, h => by
    simp only [alikeQuick, Bool.and_eq_true] at h
    obtain ⟨h1, h2, h3, h⟩ := h
    obtain ⟨h4, h5⟩ := Flips.goes_right fits (Nat.blt_eq ▸ h2) h3
    simp only [alikeIn, Bool.and_eq_true, Nat.beq_eq]
    exact ⟨h1, h2, h4, h5, alikeQuick_right fits h⟩

theorem Alike.quick_right {F : Flips} (fits : F.fits = true) : ∀ {t : Alike} {lo hi : ℕ}, t.quick F D w F.list.length lo hi = true → t.fits F.list D w lo hi = true
  | .none, _, _, _ => rfl
  | .node l s Y r, lo, hi, h => by
    simp only [quick, Bool.and_eq_true] at h
    obtain ⟨h1, h2, h3, h4, hl, hr⟩ := h
    simp only [Alike.fits, Bool.and_eq_true]
    exact ⟨h1, h2, h3, alikeQuick_right fits h4, quick_right fits hl, quick_right fits hr⟩

/-- The numbers of all errors in the table -/
def Alike.numbers (t : Alike) : List ℕ := t.list.flatMap fun y => y.2.map (·.2)

variable {t : Alike} (fits : t.fits V D w 0 (2 ^ D) = true)
include fits

theorem Alike.member {y : ℕ × List (ℕ × ℕ)} (hy : y ∈ t.list) {e : ℕ × ℕ} (he : e ∈ y.2) :
    e.2 < 2 ^ V.length ∧ manyBits V.length e.2 = w ∧ (fromBits V e.2).syndrome D = y.1 ∧ (fromBits V e.2).logical D = e.1 := by
  obtain ⟨-, less, -, h⟩ := (Alike.fits_right fits).1 y hy
  obtain ⟨-, h1, h2, h3⟩ := (alikeIn_right h).1 e he
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [Happened.syndrome, fromBits_flips, h3, Nat.mul_add_mod, Nat.mod_eq_of_lt less]
  · rw [Happened.logical, fromBits_flips, h3, Nat.mul_add_div (Nat.two_pow_pos D), Nat.div_eq_of_lt less, Nat.add_zero]

/-- There is one group for a syndrome. -/
theorem Alike.one_group {y z : ℕ × List (ℕ × ℕ)} (hy : y ∈ t.list) (hz : z ∈ t.list) (e : y.1 = z.1) : y = z := by
  by_contra ne
  have := List.Pairwise.forall_of_forall (R := fun a b : ℕ × List (ℕ × ℕ) => a.1 < b.1 ∨ b.1 < a.1 ∨ a = b)
    (fun a b h => by rcases h with h | h | h <;> simp [h]) (by simp) ((Alike.fits_right fits).2.imp fun h => Or.inl h) hy hz
  rcases this with h | h | h
  · omega
  · omega
  · exact ne h

/-- Each error stands in the table once. -/
theorem Alike.once : t.numbers.Nodup := by
  refine List.nodup_flatMap.2 ⟨fun y hy => ?_, (Alike.fits_right fits).2.imp_of_mem fun {y z} hy hz less => ?_⟩
  · obtain ⟨-, -, -, h⟩ := (Alike.fits_right fits).1 y hy
    refine List.pairwise_map.2 ((alikeIn_right h).2.imp_of_mem fun {a b} ha hb less e => ?_)
    have h1 := (Alike.member fits hy ha).2.2.2
    have h2 := (Alike.member fits hy hb).2.2.2
    rw [e, h2] at h1; omega
  · rw [Function.onFun, List.disjoint_left]
    intro x hx hx'
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
    obtain ⟨b, hb, e⟩ := List.mem_map.1 hx'
    have h1 := (Alike.member fits hy ha).2.2.1
    have h2 := (Alike.member fits hz hb).2.2.1
    rw [e, h1] at h2; omega

section
variable {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {u : ℝ}

theorem Alike.errors_once : (t.numbers.map (fromBits V)).Nodup := by
  refine (Alike.once fits).map_on fun x hx y hy e => ?_
  have low : ∀ x ∈ t.numbers, x < 2 ^ V.length := fun x hx => by
    obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx
    exact (Alike.member fits hy he).1
  exact fromBits_inj (low x hx) (low y hy) e

open Classical in
theorem Alike.count_one (x : Happened) : (t.list.map fun y => ((y.2.map fun e => fromBits V e.2).count x : ℝ)).sum = if x ∈ t.numbers.map (fromBits V) then 1 else 0 := by
  have e : t.numbers.map (fromBits V) = t.list.flatMap fun y => y.2.map fun e => fromBits V e.2 := by
    rw [Alike.numbers, List.map_flatMap]; simp only [List.map_map, Function.comp_def]
  have c : ((t.numbers.map (fromBits V)).count x : ℝ) = (t.list.map fun y => ((y.2.map fun e => fromBits V e.2).count x : ℝ)).sum := by
    rw [e, List.count_flatMap, Nat.cast_list_sum, List.map_map]; rfl
  rw [← c]
  split_ifs with h
  · rw [List.count_eq_one_of_mem (Alike.errors_once fits) h, Nat.cast_one]
  · rw [List.count_eq_zero_of_not_mem h, Nat.cast_zero]

/-- **H-groups** for the table: the event happens for `k m` of the `m` errors in a group. -/
theorem Derives.alike (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (k : ℕ → ℕ)
    (enough : ∀ y ∈ t.list, (∀ c, k y.2.length ≤ howMany B (y.2.map fun e => fromBits V e.2) c) ∨
      ∃ T ∈ y.2.map fun e => fromBits V e.2, Answer D C words T fun c => k y.2.length ≤ howMany B (y.2.map fun e => fromBits V e.2) (some c)) :
    Derives (same u (single V)) D C words B .ge (t.total k * (u ^ w * (1 - u) ^ (V.length - w))) := by
  classical
  have fair : Fair (same u (single V)) := same_fair single_size hu (by push_cast; linarith)
  set q := u ^ w * (1 - u) ^ (V.length - w) with hq
  have pos : 0 ≤ q := mul_nonneg (pow_nonneg hu _) (pow_nonneg (sub_nonneg.2 le) _)
  have rule := Derives.group (W := same u (single V)) (D := D) (C := C) (words := words) (B := B)
    (t.list.map fun y => (q, k y.2.length, y.2.map fun e => fromBits V e.2))
    (fun y hy => by obtain ⟨z, -, rfl⟩ := List.mem_map.1 hy; exact pos)
    (fun y hy => by
      obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
      refine ⟨fun T hT S hS => ?_, (enough z hz).imp_right fun ⟨T, hT, h⟩ => ⟨T, hT, h.gives⟩⟩
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hT
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hS
      rw [(Alike.member fits hz ha).2.2.1, (Alike.member fits hz hb).2.2.1])
    fun E => by
      rw [List.map_map]
      simp only [Function.comp_def]
      rw [List.sum_map_mul_left, Alike.count_one fits]
      split_ifs with h
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h
        obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
        obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx
        rw [mul_one, fromBits_prob, (Alike.member fits hy he).2.1]
      · rw [mul_zero]
        exact List.sum_nonneg fun x hx => by
          obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
          have := everyError_pos fair 0 c hc
          dsimp only; split_ifs <;> simp [this]
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [List.map_map, Alike.total_eq, Nat.cast_list_sum, List.map_map, mul_comm, ← List.sum_map_mul_left]
  rfl

/-- **A lower end for every decoder**: it has one answer for all errors of a group, and each two of them flip different observables. -/
theorem Derives.alike_twins (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop}
    (twin : ∀ T S, Possible (same u (single V)) T → Possible (same u (single V)) S → T.logical D ≠ S.logical D → ∀ c, B ⟨T, c⟩ ∨ B ⟨S, c⟩) :
    Derives (same u (single V)) D C words B .ge (t.total (· - 1) * (u ^ w * (1 - u) ^ (V.length - w))) := by
  refine .alike fits hu le (· - 1) fun y hy => .inl fun c => ?_
  rw [← List.length_map (as := y.2) fun e => fromBits V e.2]
  refine howMany_twins (List.pairwise_map.2 ?_)
  obtain ⟨-, -, -, h⟩ := (Alike.fits_right fits).1 y hy
  refine (alikeIn_right h).2.imp_of_mem fun {a b} ha hb less => twin _ _ fromBits_possible fromBits_possible ?_ c
  rw [(Alike.member fits hy ha).2.2.2, (Alike.member fits hy hb).2.2.2]; omega
end
end

/-! ## All halves of the smallest sets are in the table -/

/-- The places as the bits of a number -/
def bitsOf : List (ℕ × ℕ) → ℕ
  | [] => 0
  | (p, _) :: l => 2 ^ p ^^^ bitsOf l

/-- The places of `z` are below `n`, and in their order. -/
def ordered (n : ℕ) : ℕ → List (ℕ × ℕ) → Bool
  | _, [] => true
  | least, (p, _) :: l => Nat.ble least p && (Nat.blt p n && ordered n (p + 1) l)

/-- All sets of `k` of these places are in the table, together with `x`.  With each place stands what it flips, to find the group. -/
def Alike.covers (t : Alike) : List (ℕ × ℕ) → ℕ → ℕ → ℕ → Bool
  | [], 0, x, a => (t.look a).any fun e => Nat.beq e.2 x
  | [], _ + 1, _, _ => true
  | _ :: _, 0, x, a => (t.look a).any fun e => Nat.beq e.2 x
  | (p, v) :: l, k + 1, x, a => t.covers l k (x ^^^ 2 ^ p) (a ^^^ v) && t.covers l (k + 1) x a

/-- All halves of these sets are in the table. -/
def Alike.halves (t : Alike) (n h : ℕ) (Z : List (List (ℕ × ℕ))) : Bool := Z.all fun z => ordered n 0 z && t.covers z h 0 0

theorem ordered_right {n : ℕ} : ∀ {l : List (ℕ × ℕ)} {least : ℕ}, ordered n least l = true → (∀ e ∈ l, least ≤ e.1 ∧ e.1 < n) ∧ (l.map (·.1)).Pairwise (· < ·)
  | [], _, _ => by simp
  | (p, v) :: l, least, h => by
    simp only [ordered, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at h
    obtain ⟨h1, h2, h⟩ := h
    obtain ⟨a, b⟩ := ordered_right h
    refine ⟨fun e he => ?_, List.pairwise_cons.2 ⟨fun q hq => ?_, b⟩⟩
    · rcases List.mem_cons.1 he with rfl | he
      · exact ⟨h1, h2⟩
      · have := a e he; omega
    · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hq; exact (a e he).1

theorem Alike.covers_right {t : Alike} (m : ℕ → Bool) : ∀ {l : List (ℕ × ℕ)} {k x a : ℕ}, t.covers l k x a = true → l.countP (fun e => m e.1) = k →
    x ^^^ bitsOf (l.filter fun e => m e.1) ∈ t.numbers := by
  have here {x a : ℕ} (h : ((t.look a).any fun e => Nat.beq e.2 x) = true) : x ∈ t.numbers := by
    obtain ⟨e, he, h⟩ := List.any_eq_true.1 h
    obtain rfl := Nat.beq_eq ▸ h
    obtain ⟨y, hy, he⟩ := Alike.look_mem he
    exact List.mem_flatMap.2 ⟨y, hy, List.mem_map_of_mem he⟩
  intro l
  induction l with
  | nil =>
    intro k x a h size
    obtain rfl : 0 = k := size
    simpa [bitsOf] using here h
  | cons e l ih =>
    obtain ⟨p, v⟩ := e
    intro k x a h size
    cases k with
    | zero =>
      have none : ((p, v) :: l).filter (fun e => m e.1) = [] := List.filter_eq_nil_iff.2 (List.countP_eq_zero.1 size)
      rw [none, bitsOf, Nat.xor_zero]
      exact here h
    | succ k =>
      simp only [covers, Bool.and_eq_true] at h
      rw [List.countP_cons] at size
      cases hp : m p with
      | true =>
        have := ih h.1 (by simpa [hp] using size)
        rw [List.filter_cons, if_pos hp, bitsOf, ← Nat.xor_assoc]; exact this
      | false =>
        have := ih h.2 (by simpa [hp] using size)
        rw [List.filter_cons, if_neg (by simp [hp])]; exact this

theorem bitsOf_testBit {j : ℕ} : ∀ {l : List (ℕ × ℕ)}, (l.map (·.1)).Pairwise (· < ·) → (bitsOf l).testBit j = decide (j ∈ l.map (·.1))
  | [], _ => by simp [bitsOf]
  | (p, v) :: l, h => by
    obtain ⟨h1, h2⟩ := List.pairwise_cons.1 h
    rw [bitsOf, Nat.testBit_xor, bitsOf_testBit h2, Nat.testBit_two_pow]
    by_cases e : p = j
    · subst e
      have : p ∉ l.map (·.1) := fun m => absurd (h1 p m) (lt_irrefl _)
      simp only [List.map_cons, List.mem_cons, this, decide_true, decide_false, Bool.xor_false, true_or]
    · simp only [List.map_cons, List.mem_cons, e, Ne.symm e, decide_false, Bool.false_xor, false_or]

theorem many_range : ∀ {n : ℕ} {x : ℕ → Bool}, many n x = ((List.range n).filter x).length := by
  intro n
  induction n with
  | zero => intro x; rfl
  | succ n ih =>
    intro x
    rw [many, ih, List.range_succ_eq_map, List.filter_cons, List.filter_map]
    cases h : x 0 <;> simp [Function.comp_def, Nat.add_comm]

/-- If all of `x` is in `z`: where. -/
theorem inside_of_many : ∀ {n : ℕ} {x z : ℕ → Bool}, many n x ≤ many n (fun j => x j && z j) → ∀ j < n, x j = true → z j = true := by
  have most : ∀ {n : ℕ} {x z : ℕ → Bool}, many n (fun j => x j && z j) ≤ many n x := by
    intro n
    induction n with
    | zero => exact fun {_ _} => le_rfl
    | succ n ih =>
      intro x z
      have := @ih (fun j => x (j + 1)) fun j => z (j + 1)
      simp only [many]; cases x 0 <;> cases z 0 <;> simp <;> omega
  intro n
  induction n with
  | zero => intro x z _ j h; omega
  | succ n ih =>
    intro x z h j hj yes
    have le := @most n (fun j => x (j + 1)) fun j => z (j + 1)
    simp only [many] at h
    have less : ((x 0 && z 0).toNat) ≤ (x 0).toNat := by cases x 0 <;> cases z 0 <;> simp
    cases j with
    | zero =>
      rw [yes] at h less
      cases z0 : z 0 with
      | true => rfl
      | false => rw [z0] at h; simp at h; omega
    | succ j => exact ih (x := fun j => x (j + 1)) (z := fun j => z (j + 1)) (by beta_reduce; omega) j (by omega) yes

section
variable {V : List ℕ} {D h : ℕ} {u : ℝ} {t : Alike} {Z : List (List (ℕ × ℕ))}

/-- **Nothing is missed**: half of one of these sets, and nothing else, is in the table. -/
theorem Alike.halves_right (all : t.halves V.length h Z = true) {z : List (ℕ × ℕ)} (hz : z ∈ Z) {T : Happened} (hT : Possible (same u (single V)) T)
    (size : T.count = h) (half : h ≤ T.hits (bitsOf z).testBit) : T ∈ t.numbers.map (fromBits V) := by
  have all := List.all_eq_true.1 all z hz
  simp only [Bool.and_eq_true] at all
  obtain ⟨low, less⟩ := ordered_right all.1
  obtain ⟨x, hx, rfl, bits⟩ := hT.number
  rw [fromBits_count, manyBits_eq] at size
  rw [hT.hits, size_congr (y := fun j => x.testBit j && (bitsOf z).testBit j) fun j hj => by simp only [bits j hj]] at half
  have sub := inside_of_many (size.le.trans half)
  have inside : ∀ j, x.testBit j = true → j ∈ z.map (·.1) := fun j hj => by
    have hn : j < V.length := by
      by_contra no
      rw [Nat.testBit_lt_two_pow (hx.trans_le (Nat.pow_le_pow_right (by decide) (not_lt.1 no)))] at hj; cases hj
    simpa [bitsOf_testBit less] using sub j hn hj
  have part : (z.filter fun e => x.testBit e.1).map (·.1) = (z.map (·.1)).filter x.testBit := by rw [List.filter_map]; rfl
  have e : bitsOf (z.filter fun e => x.testBit e.1) = x := Nat.eq_of_testBit_eq fun j => by
    rw [bitsOf_testBit (by rw [part]; exact less.filter _), part, Bool.eq_iff_iff, decide_eq_true_iff, List.mem_filter]
    exact ⟨And.right, fun h => ⟨inside j h, h⟩⟩
  have count : z.countP (fun e => x.testBit e.1) = h := by
    rw [← size, many_range, List.countP_eq_length_filter, ← List.length_map (as := z.filter _) (·.1), part]
    refine List.Perm.length_eq ((List.perm_ext_iff_of_nodup ((less.filter _).imp ne_of_lt) (List.nodup_range.filter _)).2 fun j => ?_)
    rw [List.mem_filter, List.mem_filter, List.mem_range]
    refine ⟨fun ⟨m, h⟩ => ⟨?_, h⟩, fun ⟨_, h⟩ => ⟨inside j h, h⟩⟩
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 m
    exact (low e he).2
  have := Alike.covers_right x.testBit all.2 count
  rw [e, Nat.zero_xor] at this
  exact List.mem_map_of_mem this
end

/-- **So these are all of them**: the kernel has counted `a` sets, and here are `a` different ones. -/
theorem Small.given {G : Graph} {most h₁ h₂ a b : ℕ} {Z₁ Z₂ Z : List ℕ} (S : Small G most h₁ h₂ a b Z₁ Z₂) (less : Z.Pairwise (· < ·))
    (are : ∀ z ∈ Z, z < 2 ^ G.length ∧ G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * h₁)
    (ne : h₁ ≠ h₂) (small : 2 * h₁ ≤ most) (count : Z.length = a) : Small G most h₁ h₂ a b Z Z₂ := by
  have cut {x y : ℕ} (h : ∀ j < G.length, x.testBit j = y.testBit j) : x % 2 ^ G.length = y % 2 ^ G.length := Nat.eq_of_testBit_eq fun j => by
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hj : j < G.length
    · rw [h j hj]
    · simp [hj]
  have sub : Z.toFinset ⊆ (Z₁.map (· % 2 ^ G.length)).toFinset := fun z hz => by
    have hz := List.mem_toFinset.1 hz
    obtain ⟨low, h1, h2, h3⟩ := are z hz
    obtain ⟨y, hy, same⟩ := S.all z.testBit h1 h2 (by omega)
    rcases List.mem_append.1 hy with hy | hy
    · refine List.mem_toFinset.2 (List.mem_map.2 ⟨y, hy, ?_⟩)
      show y % 2 ^ G.length = z
      rw [cut same, Nat.mod_eq_of_lt low]
    · have := (S.second y hy).2.2
      rw [size_congr same, h3] at this; omega
  have eq := Finset.eq_of_subset_of_card_le sub ((List.toFinset_card_le _).trans (by
    rw [List.length_map, S.one, ← count, List.toFinset_card_of_nodup (less.imp ne_of_lt)]))
  refine ⟨fun x closed flips few => ?_, fun z hz => (are z hz).2, S.second, count, S.two⟩
  obtain ⟨y, hy, same⟩ := S.all x closed flips few
  rcases List.mem_append.1 hy with hy | hy
  · refine ⟨y % 2 ^ G.length, List.mem_append_left _ (List.mem_toFinset.1 (eq ▸ List.mem_toFinset.2 (List.mem_map_of_mem hy))), fun j hj => ?_⟩
    rw [Nat.testBit_mod_two_pow, decide_eq_true hj, Bool.true_and, same j hj]
  · exact ⟨y, List.mem_append_right _ hy, same⟩

/-! ## The upper end with the same first term -/

section
variable {D K h₁ h₂ a b : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {u : ℝ}

/-- Errors that cannot happen do not count. -/
theorem Derives.only {W : Sources} {A B : Run → Prop} {q : ℝ} (h : ∀ r : Run, Possible W r.errors → B r → A r) (d : Derives W D C words A .le q) :
    Derives W D C words B .le q := by
  classical
  have none : ℙ W (fun T => ¬ Possible W T) = 0 := by
    unfold ℙ
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
    exact if_neg (not_not.2 ⟨c.2, hc⟩)
  refine .upper (by simp) (fun r b => ?_) (.union d (.upper (by simp) (fun _ => id) (.sum fun T => ¬ Possible W T) none.le)) (add_zero q).le
  by_cases p : Possible W r.errors
  · exact .inl (h r p b)
  · exact .inr p

variable {V : List ℕ} {h : ℕ} {t : Alike}

/-- **H-sum**: the errors in the table -/
theorem Derives.in_table (fits : t.fits V D h 0 (2 ^ D) = true) :
    Derives (same u (single V)) D C words (fun r => r.errors ∈ t.numbers.map (fromBits V)) .le (t.total id * (u ^ h * (1 - u) ^ (V.length - h))) := by
  have each := Derives.any (D := D) (C := C) (words := words) (W := same u (single V)) (E := fun x r => r.errors = fromBits V x)
    (f := fun _ => u ^ h * (1 - u) ^ (V.length - h)) (l := t.numbers) fun x hx => by
      obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx
      refine .upper (by simp) (fun _ => id) (.sum (· = fromBits V e.2)) (le_of_eq ?_)
      rw [fromBits_prob, (Alike.member fits hy he).2.1]
  refine .upper (by simp) (fun r m => ?_) each (le_of_eq ?_)
  · obtain ⟨x, hx, e⟩ := List.mem_map.1 m; exact ⟨x, hx, e.symm⟩
  · rw [same_sum, Alike.total_eq, Alike.numbers, List.length_flatMap]
    simp only [List.length_map, id]

theorem Alike.total_less (fits : t.fits V D h 0 (2 ^ D) = true) : t.total (· - 1) + t.total (fun _ => 1) = t.total id := by
  rw [Alike.total_eq, Alike.total_eq, Alike.total_eq, ← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun y hy => ?_)
  have := List.length_pos_iff.2 ((Alike.fits_right fits).1 y hy).2.2.1
  simp only [id]; omega

variable {G : Graph} {Z : List (List (ℕ × ℕ))} {Z₂ : List ℕ}

/-- **The errors in the table**: the answer is what one of the group flips, so the event does not happen for one of them. -/
theorem Derives.first_term (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) (dets : ∀ e ∈ G, e.dets < 2 ^ D)
    (S : Small G (2 * K) h₁ h₂ a b (Z.map bitsOf) Z₂) (fits : t.fits (outputs G D) D h₁ 0 (2 ^ D) = true) (halves : t.halves G.length h₁ Z = true)
    (less : h₁ < h₂) (few : h₁ ≤ K) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => r.errors ∈ t.numbers.map (fromBits (outputs G D)) ∧ r.out ≠ some (r.errors.logical D)) .le
      (t.total (· - 1) * (u ^ h₁ * (1 - u) ^ (G.length - h₁))) := by
  classical
  have len : (outputs G D).length = G.length := List.length_map _
  have one : Derives (same u (single (outputs G D))) D C words
      (fun r => r.errors ∈ t.numbers.map (fromBits (outputs G D)) ∧ ¬ r.out ≠ some (r.errors.logical D)) .ge
      (t.total (fun _ => 1) * (u ^ h₁ * (1 - u) ^ ((outputs G D).length - h₁))) := by
    refine .alike fits hu le _ fun y hy => .inr ?_
    obtain ⟨e, Y, hY⟩ := List.exists_cons_of_ne_nil ((Alike.fits_right fits).1 y hy).2.2.1
    have he : e ∈ y.2 := by simp [hY]
    obtain ⟨-, size, syndrome, -⟩ := Alike.member fits hy he
    have can : Possible (same u (single (outputs G D))) (fromBits (outputs G D) e.2) := fromBits_possible
    have size : (fromBits (outputs G D) e.2).count = h₁ := fromBits_count.trans size
    refine ⟨_, List.mem_map_of_mem he, (Answer.least least answers dets S can (size.trans_le few)).weaken fun c h => ?_⟩
    -- one error of the group with this answer is enough
    suffices ∃ e' ∈ y.2, c = (fromBits (outputs G D) e'.2).logical D by
      obtain ⟨e', he', is⟩ := this
      refine Nat.succ_le_of_lt (List.countP_pos_iff.2 ⟨_, List.mem_map_of_mem he', ?_⟩)
      simp only [decide_eq_true_eq]
      exact ⟨List.mem_map_of_mem (List.mem_flatMap.2 ⟨y, hy, List.mem_map_of_mem he'⟩), by rw [is, not_not]⟩
    rcases h with h | ⟨z, hz, half, out⟩
    · exact ⟨e, he, h⟩
    have out : c = _ := Option.some.inj out
    rcases List.mem_append.1 hz with hz' | hz'
    · obtain ⟨z', hz'', rfl⟩ := List.mem_map.1 hz'
      obtain ⟨closed, -, even⟩ := S.first _ hz'
      have flips : flipsAt (outputs G D) (bitsOf z').testBit = 2 ^ D * G.observables (bitsOf z').testBit := by
        have ⟨h1, h2⟩ := outputs_flip (x := (bitsOf z').testBit) dets
        have := Nat.mod_add_div (flipsAt (outputs G D) (bitsOf z').testBit) (2 ^ D)
        rw [h1, h2, closed, Nat.zero_add] at this; exact this.symm
      obtain ⟨can', s', l', hits, count⟩ := turned_right flips (by rwa [len]) can
      have half : h₁ ≤ (fromBits (outputs G D) e.2).hits (bitsOf z').testBit := by
        have : middle G.length (bitsOf z') = h₁ := by rw [middle, even, Nat.mul_div_cancel_left _ (by decide)]
        exact this ▸ half
      have most : (fromBits (outputs G D) e.2).hits (bitsOf z').testBit ≤ (fromBits (outputs G D) e.2).count := List.countP_le_length
      have inside := Alike.halves_right (by rwa [len]) hz'' can' (by omega) (by omega)
      obtain ⟨x, hx, same⟩ := List.mem_map.1 inside
      obtain ⟨y', hy', hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨e', he', rfl⟩ := List.mem_map.1 hx
      have here := Alike.member fits hy' he'
      rw [same, s', syndrome] at here
      obtain rfl := Alike.one_group fits hy hy' here.2.2.1
      exact ⟨e', he', by rw [same, l']; exact out⟩
    · have : middle G.length z = h₂ := by rw [middle, (S.second z hz').2.2, Nat.mul_div_cancel_left _ (by decide)]
      have half : h₂ ≤ (fromBits (outputs G D) e.2).hits z.testBit := this ▸ half
      have most : (fromBits (outputs G D) e.2).hits z.testBit ≤ (fromBits (outputs G D) e.2).count := List.countP_le_length
      omega
  refine .upper (by simp) (fun _ => id) (.minus (Derives.in_table fits) one) (le_of_eq ?_)
  rw [← Alike.total_less fits, len]; push_cast; ring

/-- **H-ties** outside of the table: an error more than half of `z` -/
theorem Derives.tied_more (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Small G (2 * K) h₁ h₂ a b (Z.map bitsOf) Z₂) (halves : t.halves G.length h₁ Z = true)
    {z : ℕ} (hz : z ∈ Z.map bitsOf) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => Tie G D z r ∧ r.errors ∉ t.numbers.map (fromBits (outputs G D))) .le
      (((2 * h₁ - 1).choose h₁ * (G.length - 2 * h₁ : ℕ) + (2 * h₁).choose (h₁ + 1)) * u ^ (h₁ + 1)) := by
  have len : (outputs G D).length = G.length := List.length_map _
  obtain ⟨closed, ne, even⟩ := S.first z hz
  have ⟨h1, h2⟩ := outputs_flip (x := z.testBit) dets
  have flips : flipsAt (outputs G D) z.testBit = 2 ^ D * G.observables z.testBit := by
    have := Nat.mod_add_div (flipsAt (outputs G D) z.testBit) (2 ^ D)
    rw [h1, h2, closed, Nat.zero_add] at this; exact this.symm
  obtain ⟨a, ha, za⟩ : ∃ a < G.length, z.testBit a = true := by
    by_contra none
    push Not at none
    refine ne ?_
    rw [← h2, flipsAt_congr (y := fun _ => false) fun j hj => by simpa using none j (by rwa [len] at hj)]
    rw [flipsAt_none, Nat.zero_div]
  have outside := Derives.tie_outside (C := C) (words := words) flips ne (by rwa [len]) (by rwa [len]) za hu le
  have more := Derives.meets (D := D) (C := C) (words := words) (V := outputs G D) hu le z.testBit (h₁ + 1)
  refine .only (fun r can ⟨⟨half, out⟩, no⟩ => ?_) (.upper (by simp) (fun _ => id) (.union outside more) (le_of_eq ?_))
  · rw [len, even]; ring
  · have half : h₁ ≤ r.errors.hits z.testBit := by
      have : middle G.length z = h₁ := by rw [middle, even, Nat.mul_div_cancel_left _ (by decide)]
      exact this ▸ half
    by_cases big : h₁ + 1 ≤ r.errors.hits z.testBit
    · exact .inr big
    refine .inl ⟨?_, half, out⟩
    by_contra none
    refine no ?_
    obtain ⟨z', hz', rfl⟩ := List.mem_map.1 hz
    refine Alike.halves_right (by rwa [len]) hz' can ?_ half
    have split : r.errors.count = r.errors.hits (bitsOf z').testBit + r.errors.hits fun j => !(bitsOf z').testBit j := by
      rw [Happened.count, Happened.hits, Happened.hits, List.length_eq_countP_add_countP fun e => (bitsOf z').testBit e.1]
      congr 1
      exact List.countP_congr fun e _ => by simp
    omega

/-- **The fewest errors, with the first term of the lower end.** -/
theorem Derives.fewest_first (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) (dets : ∀ e ∈ G, e.dets < 2 ^ D)
    (S : Small G (2 * K) h₁ h₂ a b (Z.map bitsOf) Z₂) (fits : t.fits (outputs G D) D h₁ 0 (2 ^ D) = true) (halves : t.halves G.length h₁ Z = true)
    (less : h₁ < h₂) (few : h₁ ≤ K) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => r.out ≠ some (r.errors.logical D)) .le
      (t.total (· - 1) * (u ^ h₁ * (1 - u) ^ (G.length - h₁)) + (a * (((2 * h₁ - 1).choose h₁ * (G.length - 2 * h₁ : ℕ) + (2 * h₁).choose (h₁ + 1)) * u ^ (h₁ + 1)) +
        (b * ((2 * h₂ - 1).choose h₂ * u ^ h₂) + G.length.choose (K + 1) * u ^ (K + 1)))) := by
  have first := Derives.first_term (words := words) least answers dets S fits halves less few hu le
  have more := Derives.any (D := D) (C := C) (words := words) (l := Z.map bitsOf) fun z hz => Derives.tied_more (t := t) dets S halves hz hu le
  have others := Derives.any (D := D) (C := C) (words := words) (l := Z₂) (E := fun z => Tie G D z) (f := fun _ => (2 * h₂ - 1).choose h₂ * u ^ h₂) fun z hz => by
    obtain ⟨h1, h2, h3⟩ := S.second z hz; exact .tied dets h1 h2 h3 hu le
  rw [same_sum, S.one] at more
  rw [same_sum, S.two] at others
  refine .upper (by simp) (fun r h => ?_) (.union first (.union more (.union others (.no_tie least answers dets S hu le)))) le_rfl
  by_cases m : r.errors ∈ t.numbers.map (fromBits (outputs G D))
  · exact .inl ⟨m, h⟩
  by_cases some : ∃ z ∈ Z.map bitsOf ++ Z₂, Tie G D z r
  · obtain ⟨z, hz, tie⟩ := some
    rcases List.mem_append.1 hz with hz | hz
    · exact .inr (.inl ⟨z, hz, tie, m⟩)
    · exact .inr (.inr (.inl ⟨z, hz, tie⟩))
  · exact .inr (.inr (.inr ⟨h, some⟩))
end
end LogicalQ.Noise
