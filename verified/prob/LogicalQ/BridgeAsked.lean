import LogicalQ.BridgeStored
/-!
# What the decoder gets from a memory, for every number of rounds
-/
namespace LogicalQ
open Noise (Asked Unequal Reading)
variable {n : ℕ}

theorem list_range {α : Type} (l : List α) (d : α) {m : ℕ} (h : l.length = m) : l = (List.range m).map fun j => l.getD j d := by
  subst h
  refine List.ext_getElem (by simp) fun i h1 h2 => ?_
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1]
theorem get_rounds {α : Type} {f : ℕ → List α} {c : ℕ} (len : ∀ t, (f t).length = c) {i : ℕ} (hi : i < c) : ∀ {m t : ℕ}, t < m → ((List.range m).flatMap f)[c * t + i]? = (f t)[i]?
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | m + 1, t, h => by
    have all : ((List.range m).flatMap f).length = c * m := by simp [List.length_flatMap, len, Nat.mul_comm]
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    rcases Nat.lt_or_ge t m with less | more
    · have : c * t + i < c * m := by
        have : c * (t + 1) ≤ c * m := Nat.mul_le_mul_left _ less
        rw [Nat.mul_succ] at this; omega
      rw [List.getElem?_append_left (by rw [all]; exact this), get_rounds len hi less]
    · obtain rfl : t = m := by omega
      rw [List.getElem?_append_right (by rw [all]; omega), all, Nat.add_sub_cancel_left]

theorem xors_or {x : ℕ} : (Cond.or (.sum x) (.sum 0)).xors = some (x, false) := rfl

/-- One more bit at the end: the answer of the decoder -/
theorem ones_above {l : List ℕ} (sorted : l.Pairwise (· < ·)) {N : ℕ} (small : ∀ i ∈ l, i < N) : onesOf (2 ^ N ^^^ sumOf l) N = l ∧ (2 ^ N ^^^ sumOf l) >>> N = 1 := by
  have nodup : l.Nodup := sorted.imp fun h => Nat.ne_of_lt h
  constructor
  · refine Eq.trans ?_ (ones_sumOf sorted small)
    rw [onesOf_eq, onesOf_eq]
    refine List.filter_congr fun i hi => ?_
    have := List.mem_range.1 hi
    rw [Nat.testBit_xor, Nat.testBit_two_pow_of_ne (by omega), Bool.false_xor]
  · refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_shiftRight, Nat.testBit_xor, testBit_sumOf nodup, Nat.testBit_two_pow, decide_eq_false (p := N + i ∈ l) fun h => by have := small _ h; omega, Bool.xor_false]
    rw [show (1 : ℕ) = 2 ^ 0 from rfl, Nat.testBit_two_pow]
    exact decide_eq_decide.2 ⟨fun h => by omega, fun h => by omega⟩

namespace Stored
variable {S : Stored n} {w : Local} {k : ℕ}

/-- These numbers, as `BridgeMemory` has them -/
def Local.reading (w : Local) (first more : ℕ) : Reading := ⟨w.b.size, (List.range (more + 1)).map fun j => (w.checks.getD (first + j) (0, 0)).2, w.last.map (·.2.tail), w.row⟩

/-- **What the kernel checks about the numbers that the decoder gets** -/
structure Gets (S : Stored n) (w : Local) : Prop where
  many : S.first + S.more < w.checks.length
  last : w.last.length = S.more + 1
  small : w.b.size ≤ w.c.size
  ends : (w.last.zipIdx.all fun x => decide (x.1.2.Pairwise (· < ·) ∧ (∀ i ∈ x.1.2, i < w.c.size) ∧ x.1.2.head? = some (w.checks.getD (S.first + x.2) (0, 0)).2)) = true
  row : w.row.Pairwise (· < ·) ∧ ∀ i ∈ w.row, i < w.c.size

/-- The bits of `s`, `L` and `e` -/
def Local.s (w : Local) (k : ℕ) : List Cond := (List.range (k + 1)).flatMap fun t => w.checks.map fun x => .sum (sumOf [w.at_ t + x.2])
def Local.l (w : Local) (k : ℕ) : List Cond := [.sum (sumOf (w.row.map (w.at_ k + ·)))]
def Local.e (w : Local) (k : ℕ) : List Cond := w.last.map fun x => .sum (sumOf (x.2.map (w.at_ k + ·)))

/-- What the calls return -/
def outs (S : Stored n) (w : Local) (k : ℕ) : List (Port n) := [{ name := "L", bits := w.l k }, { name := "s", columns := S.memory.checks, bits := w.s k }, { name := "e", bits := w.e k }]

theorem outputs_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).outputs = S.outs w k := by
  rw [Experiment.outputs, course_eq h]; rfl
theorem size_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).size = w.size k := by
  rw [Experiment.size, course_eq h]; rfl

theorem at_less (w : Local) (t m : ℕ) (hm : m < w.b.size) (small : w.b.size ≤ w.c.size) (ht : t ≤ k) : w.at_ t + m < w.size k := by
  have : t * w.b.size ≤ k * w.b.size := Nat.mul_le_mul_right _ ht
  simp only [Local.size, Local.at_]; omega

/-- The number of the result of check `i` in round `t` -/
def Local.number (w : Local) (t i : ℕ) : ℕ := w.at_ t + (w.checks.getD i (0, 0)).2

theorem place_s (h : S.Fits w) {t i : ℕ} (ht : t ≤ k) (hi : i < w.checks.length) :
    (Bit.is (.part 1 (S.memory.checks * t + i))).there (S.outs w k) = true ∧ (Bit.is (.part 1 (S.memory.checks * t + i))).cond (S.outs w k) = .or (.sum (sumOf [w.number t i])) (.sum 0) := by
  have all : S.memory.checks = w.checks.length := by rw [Memory.checks, h.checks, List.length_map]
  have get : (w.s k)[S.memory.checks * t + i]? = some (.sum (sumOf [w.number t i])) := by
    rw [Local.s, all, get_rounds (fun t => List.length_map ..) hi (Nat.lt_succ_of_le ht), List.getElem?_map]
    simp [Local.number, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  constructor
  · have : S.memory.checks * t + i < (w.s k).length := (List.getElem?_eq_some_iff.1 get).1
    simp only [Bit.there, Place.there, port, outs, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, Bool.or_eq_true, decide_eq_true_eq]
    exact .inr this
  · simp only [Bit.cond, Place.bits, port, outs, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, get, Option.toList_some, List.foldr_cons, List.foldr_nil]

theorem place_e {i : ℕ} (hi : i < w.last.length) :
    (Bit.is (.part 2 i)).there (S.outs w k) = true ∧ (Bit.is (.part 2 i)).cond (S.outs w k) = .or (.sum (sumOf ((w.last.getD i ((0, 0), [])).2.map (w.at_ k + ·)))) (.sum 0) := by
  have get : (w.e k)[i]? = some (.sum (sumOf ((w.last.getD i ((0, 0), [])).2.map (w.at_ k + ·)))) := by
    rw [Local.e, List.getElem?_map]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  constructor
  · have : i < (w.e k).length := (List.getElem?_eq_some_iff.1 get).1
    simp only [Bit.there, Place.there, port, outs, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, Bool.or_eq_true, decide_eq_true_eq]
    exact .inr this
  · simp only [Bit.cond, Place.bits, port, outs, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some, get, Option.toList_some, List.foldr_cons, List.foldr_nil]

/-- The bits that the decoder gets, as the program has them -/
def conds (S : Stored n) (w : Local) (k : ℕ) : List Cond :=
  ((List.range (S.more + 1)).map fun j => .or (.sum (sumOf [w.number 0 (S.first + j)])) (.sum 0)) ++
  (((List.range k).flatMap fun t => (List.range (S.more + 1)).map fun j => .xor (.or (.sum (sumOf [w.number t (S.first + j)])) (.sum 0)) (.or (.sum (sumOf [w.number (t + 1) (S.first + j)])) (.sum 0))) ++
  (List.range (S.more + 1)).map fun j => .or (.sum (sumOf ((w.last.getD j ((0, 0), [])).2.map (w.at_ k + ·)))) (.sum 0))

theorem rows_eq (S : Stored n) (k : ℕ) : (S.rows k).flatMap Row.bits = ((List.range (S.more + 1)).map fun j => .is (.part 1 (S.memory.checks * 0 + (S.first + j)))) ++
    (((List.range k).flatMap fun t => (List.range (S.more + 1)).map fun j => .xor (.is (.part 1 (S.memory.checks * t + (S.first + j)))) (.is (.part 1 (S.memory.checks * (t + 1) + (S.first + j))))) ++
    (List.range (S.more + 1)).map fun j => .is (.part 2 j)) := by
  cases k with
  | zero => simp [rows, Row.bits]
  | succ k => simp [rows, Row.bits]

theorem given_eq (h : S.Fits w) (g : S.Gets w) (k : ℕ) : (S.at_ k).given = some (S.conds w k) := by
  have many := g.many
  show ((S.rows k).flatMap Row.bits).mapM _ = _
  rw [outputs_eq h, rows_eq, List.mapM_append, List.mapM_append]
  rw [mapM_all (h := fun j => Cond.or (.sum (sumOf [w.number 0 (S.first + j)])) (.sum 0)) fun j hj => by
    have := List.mem_range.1 hj
    obtain ⟨a, b⟩ := place_s h (k := k) (t := 0) (i := S.first + j) (by omega) (by omega)
    rw [a, b]; rfl]
  rw [mapM_flatMap (h := fun t => (List.range (S.more + 1)).map fun j => Cond.xor (.or (.sum (sumOf [w.number t (S.first + j)])) (.sum 0)) (.or (.sum (sumOf [w.number (t + 1) (S.first + j)])) (.sum 0))) fun t ht =>
    mapM_all fun j hj => by
      have := List.mem_range.1 hj
      have := List.mem_range.1 ht
      obtain ⟨a, b⟩ := place_s h (k := k) (t := t) (i := S.first + j) (by omega) (by omega)
      obtain ⟨a', b'⟩ := place_s h (k := k) (t := t + 1) (i := S.first + j) (by omega) (by omega)
      rw [Bit.there, Bit.cond, a, b, a', b']; rfl]
  rw [mapM_all (h := fun j => Cond.or (.sum (sumOf ((w.last.getD j ((0, 0), [])).2.map (w.at_ k + ·)))) (.sum 0)) fun j hj => by
    have := List.mem_range.1 hj
    have := g.last
    obtain ⟨a, b⟩ := place_e (S := S) (k := k) (w := w) (i := j) (by omega)
    rw [a, b]; rfl]
  rfl

/-! ## What is asked -/

theorem before_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).before = [] := by
  obtain ⟨name, inputs⟩ := h.inputs
  have : (S.at_ k).inputs = [] := by
    show (called ["0"] (S.memory.program (k + 1)).inputs).filter (·.name ≠ "0") = []
    rw [show (S.memory.program (k + 1)).inputs = _ from inputs]; rfl
  rw [Experiment.before, this]; rfl
theorem lines_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).lines = [some ⟨[], 0, false⟩] := by
  rw [Experiment.lines, before_eq h]; rfl
theorem start_eq (h : S.Fits w) (k : ℕ) : (S.at_ k).start [] = some [([], false)] := by
  rw [Experiment.start, lines_eq h]; rfl

/-- `ones` of the bits, one after the other -/
theorem bits_eq (h : S.Fits w) (g : S.Gets w) (k : ℕ) :
    (S.conds w k).mapM (fun b => b.xors.bind fun x => if x.2 then none else some ((onesOf x.1 (w.size k)).map (1 + ·))) = some ((w.reading S.first S.more).bits (1 + w.a.size) k) := by
  have many := g.many
  have numbers := h.numbers
  simp only [List.all_eq_true, decide_eq_true_eq] at numbers
  have less : ∀ i < w.checks.length, (w.checks.getD i (0, 0)).2 < w.b.size := fun i hi => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; exact (numbers _ (List.getElem_mem hi)).2.2
  have ends := g.ends
  simp only [List.all_eq_true, decide_eq_true_eq] at ends
  have round := h.sizes.2.2.2
  have e : (w.reading S.first S.more).bits (1 + w.a.size) k = ((List.range (S.more + 1)).map fun j => [1 + w.number 0 (S.first + j)]) ++
      (((List.range k).flatMap fun t => (List.range (S.more + 1)).map fun j => [1 + w.number t (S.first + j), 1 + w.number (t + 1) (S.first + j)]) ++
      (List.range (S.more + 1)).map fun j => ((w.last.getD j ((0, 0), [])).2.map (w.at_ k + ·)).map (1 + ·)) := by
    simp only [Reading.bits, Local.reading, List.map_map, Function.comp_def, Local.number, Local.at_]
    refine congrArg₂ _ (List.map_congr_left fun j _ => by simp [Nat.add_assoc]) (congrArg₂ _ (List.flatMap_congr fun t _ => List.map_congr_left fun j _ => by simp [Nat.add_assoc]) ?_)
    refine List.ext_getElem (by simp [g.last]) fun i h1 h2 => ?_
    have hi : i < w.last.length := by simpa [g.last] using h2
    have := ends (w.last[i], i) (by rw [List.mem_zipIdx_iff_getElem?]; exact List.getElem?_eq_getElem hi)
    obtain ⟨-, -, first⟩ := this
    simp only [List.getElem_map, List.getElem_zip, List.getElem_range, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    cases hl : w.last[i].2 with
    | nil => rw [hl] at first; cases first
    | cons x l =>
      rw [hl] at first
      obtain rfl := Option.some.inj first
      simp [Nat.add_assoc, List.getD_eq_getElem?_getD]
  rw [e, conds, List.mapM_append, List.mapM_append]
  rw [mapM_all (h := fun j => [1 + w.number 0 (S.first + j)]) fun j hj => by
    have := List.mem_range.1 hj
    simp only [xors_or, Option.bind_some, Bool.false_eq_true, if_false]
    rw [ones_sumOf (List.pairwise_singleton ..) (by simpa using at_less w 0 _ (less _ (by omega)) g.small (Nat.zero_le k))]; rfl]
  rw [mapM_flatMap (h := fun t => (List.range (S.more + 1)).map fun j => [1 + w.number t (S.first + j), 1 + w.number (t + 1) (S.first + j)]) fun t ht =>
    mapM_all fun j hj => by
      have := List.mem_range.1 hj
      have ht := List.mem_range.1 ht
      have l1 := at_less (k := k) w t _ (less (S.first + j) (by omega)) g.small (by omega)
      have l2 := at_less (k := k) w (t + 1) _ (less (S.first + j) (by omega)) g.small (by omega)
      have up : w.number t (S.first + j) < w.number (t + 1) (S.first + j) := by simp only [Local.number, Local.at_, Nat.succ_mul]; omega
      simp only [Cond.xors, Option.bind_some, Option.map_some, Bool.xor_false, Bool.false_eq_true, if_false, ← sumOf_append, List.singleton_append]
      rw [ones_sumOf (by simpa using up) (by simpa using ⟨l1, l2⟩)]; rfl]
  rw [mapM_all (h := fun j => ((w.last.getD j ((0, 0), [])).2.map (w.at_ k + ·)).map (1 + ·)) fun j hj => by
    have hj : j < w.last.length := by have := List.mem_range.1 hj; rw [g.last]; exact this
    obtain ⟨sorted, small, -⟩ := ends (w.last[j], j) (by rw [List.mem_zipIdx_iff_getElem?]; exact List.getElem?_eq_getElem hj)
    simp only [xors_or, Option.bind_some, Bool.false_eq_true, if_false, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
    rw [ones_sumOf (List.pairwise_map.2 (sorted.imp fun h => by omega)) fun i hi => by
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hi
      have := small x hx
      simp only [Local.size]; omega]]
  rfl

/-- **What is asked**, for every number of rounds -/
def told_ (S : Stored n) (w : Local) (k : ℕ) : Asked :=
  { bits := (w.reading S.first S.more).bits (1 + w.a.size) k, parts := [⟨[], (w.row.map (w.at_ k + ·)).map (1 + ·), [0]⟩], event := .unequal 0, minus := [] }
theorem asked_eq (h : S.Fits w) (g : S.Gets w) (k : ℕ) : (S.at_ k).asked = some (S.told_ w k, []) := by
  have after : (S.at_ k).after = (S.outs w k).map (·.up 0) ++ [{ name := "c", bits := [.sum (2 ^ w.size k)] }] := by
    rw [Experiment.after, outputs_eq h, size_eq h]; rfl
  have parts : (S.at_ k).event.parts (S.at_ k).after = [some ⟨[], 2 ^ w.size k ^^^ sumOf (w.row.map (w.at_ k + ·)), false⟩] := by
    rw [after]; rfl
  obtain ⟨low, high⟩ := ones_above (l := w.row.map (w.at_ k + ·)) (N := w.size k) (List.pairwise_map.2 (g.row.1.imp fun h => by omega)) fun i hi => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hi
    have := g.row.2 x hx
    simp only [Local.size]; omega
  have one : (S.at_ k).partsFrom (w.size k) 0 ((S.at_ k).event.parts (S.at_ k).after) = some ([⟨[], (w.row.map (w.at_ k + ·)).map (1 + ·), [0]⟩], []) := by
    rw [parts]
    show Option.bind (Option.bind ((onesOf ((2 ^ w.size k ^^^ sumOf (w.row.map (w.at_ k + ·))) >>> w.size k) 0).mapM _) _) _ = _
    rw [high]
    show some (([({ operators := [], results := (onesOf (2 ^ w.size k ^^^ sumOf (w.row.map (w.at_ k + ·))) (w.size k)).map ((S.at_ k).lines.length + ·) ++ [], answer := onesOf ((2 ^ w.size k ^^^ sumOf (w.row.map (w.at_ k + ·))) >>> (w.size k + 0)) 1 } : Unequal)], [])) = _
    rw [low, Nat.add_zero, high, lines_eq h, List.append_nil]; rfl
  rw [Experiment.asked, course_eq h]
  show Option.bind (S.at_ k).given _ = _
  rw [given_eq h g, Option.bind_some]
  show Option.bind ((S.conds w k).mapM fun b => b.xors.bind fun x => if x.2 then none else some ((onesOf x.1 (w.size k)).map ((S.at_ k).lines.length + ·))) _ = _
  rw [lines_eq h]
  show Option.bind ((S.conds w k).mapM fun b => b.xors.bind fun x => if x.2 then none else some ((onesOf x.1 (w.size k)).map (1 + ·))) _ = _
  rw [bits_eq h g, Option.bind_some]
  show Option.bind ((S.at_ k).partsFrom (w.size k) 0 ((S.at_ k).event.parts (S.at_ k).after)) _ = _
  rw [one, Option.bind_some, parts]; rfl
end Stored
end LogicalQ
