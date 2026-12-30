import LogicalQ.Leading
/-!
# Every set of errors, for a small code

For a code with few places the sets of errors can stand in the text, in rows with one syndrome each.  A decoder that finds the fewest errors answers what one of the smallest
sets of the row flips.  So for each row the kernel counts for how many of its sets the event happens, with each of these answers.

* `rows_all`, `sureIn_le`: every set is in a row, and what the counted numbers say about all sets.
* `Answer.smallest`: the two promises of such a decoder, for one row.
* `Derives.rows_least`, `Derives.rows_most`: both ends of `ℙ[B]`, from H-groups: a row has one answer.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- The sets of errors with one syndrome. -/
structure SetRow where
  syndrome : ℕ
  /-- so many errors have the smallest ones -/
  fewest : ℕ
  /-- and this is what they flip that the event compares -/
  answers : List ℕ
  /-- All of them: the number of errors, what they flip that the event compares, and the places as the bits of a number -/
  sets : List (ℕ × ℕ × ℕ)

/-- The smallest number that `f` has on the list -/
def leastOf (f : ℕ → ℕ) : List ℕ → ℕ
  | [] => 0
  | [a] => f a
  | a :: b :: l => min (f a) (leastOf f (b :: l))

theorem leastOf_le {f : ℕ → ℕ} : ∀ {l : List ℕ} {a : ℕ}, a ∈ l → leastOf f l ≤ f a
  | [b], a, h => by rw [List.mem_singleton.1 h, leastOf]
  | b :: c :: l, a, h => by
    rw [leastOf]
    rcases List.mem_cons.1 h with rfl | h
    · exact min_le_left _ _
    · exact (min_le_right _ _).trans (leastOf_le h)

theorem manyBits_le : ∀ {n y : ℕ}, manyBits n y ≤ n
  | 0, _ => le_rfl
  | n + 1, y => by
    have := manyBits_le (n := n) (y := y / 2)
    rw [manyBits]; omega

/-- `y` is a set of at most `t` errors in the row `r`, and it is as small as the row says. -/
def SetRow.has (V : List ℕ) (D t : ℕ) (r : SetRow) (y : ℕ × ℕ × ℕ) : Bool :=
  Nat.blt y.2.2 (2 ^ V.length) && flipBits V y.2.2 == r.syndrome + 2 ^ D * y.2.1 && manyBits V.length y.2.2 == y.1 && Nat.ble y.1 t && Nat.ble r.fewest y.1 &&
    (y.1 != r.fewest || r.answers.contains y.2.1)

/-- The numbers of a row are different, each is a set of this row, and one of them has as few errors as the row says, at most `K`. -/
def SetRow.fits (V : List ℕ) (D t K : ℕ) (r : SetRow) : Bool :=
  r.sets.all (r.has V D t) && r.sets.any (fun y => y.1 == r.fewest) && Nat.ble r.fewest K && Nat.blt r.syndrome (2 ^ D) && decide (r.sets.map fun y => y.2.2).Nodup

/-- **All sets with at most `t` errors are in the rows.**  The kernel counts them. -/
def rowsFit (V : List ℕ) (D t K : ℕ) (rows : List SetRow) : Bool :=
  rows.all (fun r => r.fits V D t K) && decide (rows.map (·.syndrome)).Nodup &&
    (rows.map (·.sets.length)).sum == (List.range (2 ^ V.length)).countP fun x => Nat.ble (manyBits V.length x) t

section
variable {V : List ℕ} {D t K : ℕ} {rows : List SetRow} {u : ℝ}

theorem SetRow.has_iff {r : SetRow} {y : ℕ × ℕ × ℕ} : r.has V D t y = true ↔ y.2.2 < 2 ^ V.length ∧ flipBits V y.2.2 = r.syndrome + 2 ^ D * y.2.1 ∧
    manyBits V.length y.2.2 = y.1 ∧ y.1 ≤ t ∧ r.fewest ≤ y.1 ∧ (y.1 = r.fewest → y.2.1 ∈ r.answers) := by
  simp only [has, Bool.and_eq_true, Nat.blt_eq, beq_iff_eq, Nat.ble_eq, Bool.or_eq_true, bne_iff_ne, List.contains_iff_mem, and_assoc, Classical.or_iff_not_imp_left, not_not, ne_eq]

theorem SetRow.fits_iff {r : SetRow} : r.fits V D t K = true ↔ (∀ y ∈ r.sets, r.has V D t y = true) ∧ (∃ y ∈ r.sets, y.1 = r.fewest) ∧ r.fewest ≤ K ∧ r.syndrome < 2 ^ D ∧
    (r.sets.map fun y => y.2.2).Nodup := by
  simp only [fits, Bool.and_eq_true, List.all_eq_true, List.any_eq_true, beq_iff_eq, Nat.ble_eq, Nat.blt_eq, decide_eq_true_eq, and_assoc]

theorem rowsFit_iff : rowsFit V D t K rows = true ↔ (∀ r ∈ rows, r.fits V D t K = true) ∧ (rows.map (·.syndrome)).Nodup ∧
    (rows.map (·.sets.length)).sum = (List.range (2 ^ V.length)).countP fun x => Nat.ble (manyBits V.length x) t := by
  simp only [rowsFit, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc]

variable (fit : rowsFit V D t K rows = true)
include fit

theorem SetRow.member {r : SetRow} (hr : r ∈ rows) {y : ℕ × ℕ × ℕ} (hy : y ∈ r.sets) : y.2.2 < 2 ^ V.length ∧ flipBits V y.2.2 = r.syndrome + 2 ^ D * y.2.1 ∧
    manyBits V.length y.2.2 = y.1 ∧ y.1 ≤ t ∧ r.fewest ≤ y.1 ∧ (y.1 = r.fewest → y.2.1 ∈ r.answers) :=
  SetRow.has_iff.1 ((SetRow.fits_iff.1 ((rowsFit_iff.1 fit).1 r hr)).1 y hy)

theorem SetRow.flips {r : SetRow} (hr : r ∈ rows) {y : ℕ × ℕ × ℕ} (hy : y ∈ r.sets) :
    (fromBits V y.2.2).syndrome D = r.syndrome ∧ (fromBits V y.2.2).logical D = y.2.1 := by
  have low := (SetRow.fits_iff.1 ((rowsFit_iff.1 fit).1 r hr)).2.2.2.1
  rw [Happened.syndrome, Happened.logical, fromBits_flips, (SetRow.member fit hr hy).2.1]
  exact ⟨by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low], by rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos D), Nat.div_eq_of_lt low, Nat.zero_add]⟩

/-- Rows with one syndrome are the same row. -/
theorem SetRow.one {r r' : SetRow} (hr : r ∈ rows) (hr' : r' ∈ rows) (h : r.syndrome = r'.syndrome) : r = r' :=
  List.inj_on_of_nodup_map (rowsFit_iff.1 fit).2.1 hr hr' h

/-- No set is there twice. -/
theorem rows_once : (rows.flatMap fun r => r.sets.map fun y => y.2.2).Nodup := by
  refine List.nodup_flatMap.2 ⟨fun r hr => (SetRow.fits_iff.1 ((rowsFit_iff.1 fit).1 r hr)).2.2.2.2, ?_⟩
  refine (List.pairwise_map.1 (rowsFit_iff.1 fit).2.1).imp_of_mem fun {r r'} hr hr' ne x hx hx' => ne ?_
  obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
  obtain ⟨y', hy', e⟩ := List.mem_map.1 hx'
  rw [← (SetRow.flips fit hr hy).1, ← (SetRow.flips fit hr' hy').1, e]

/-- **Every set with at most `t` errors is in a row.** -/
theorem rows_all {x : ℕ} (hx : x < 2 ^ V.length) (few : manyBits V.length x ≤ t) : ∃ r ∈ rows, ∃ y ∈ r.sets, y.2.2 = x := by
  set all := (List.range (2 ^ V.length)).filter fun x => Nat.ble (manyBits V.length x) t with h
  have into : (rows.flatMap fun r => r.sets.map fun y => y.2.2) ⊆ all := fun x hx => by
    obtain ⟨r, hr, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨h1, -, h3, h4, -⟩ := SetRow.member fit hr hy
    exact List.mem_filter.2 ⟨List.mem_range.2 h1, by rw [h3]; exact Nat.ble_eq_true_of_le h4⟩
  have size : all.length ≤ (rows.flatMap fun r => r.sets.map fun y => y.2.2).length := by
    rw [List.length_flatMap, h, ← List.countP_eq_length_filter, ← (rowsFit_iff.1 fit).2.2]
    simp only [List.length_map, le_refl]
  have perm := (List.subperm_of_subset (rows_once fit) into).perm_of_length_le size
  obtain ⟨r, hr, m⟩ := List.mem_flatMap.1 (perm.mem_iff.2 (List.mem_filter.2 ⟨List.mem_range.2 hx, Nat.ble_eq_true_of_le few⟩))
  obtain ⟨y, hy, e⟩ := List.mem_map.1 m
  exact ⟨r, hr, y, hy, e⟩
end

/-! ## What the decoder answers -/

section
variable {G : Graph} {D t K : ℕ} {rows : List SetRow} {u : ℝ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X}

/-- `c = L(C)` for a smallest set `C` with the syndrome `s`. -/
def Smallest (G : Graph) (s c : ℕ) : Prop := ∃ x : ℕ → Bool, G.syndrome x = s ∧ G.observables x = c ∧ ∀ y, G.syndrome y = s → G.count x ≤ G.count y

/-- **What the two promises say about the answer**, if a set with this syndrome has at most `K` errors: it is what one of the smallest ones flips. -/
theorem Answer.smallest (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) {x : ℕ → Bool} (low : G.syndrome x < 2 ^ D) (few : G.count x ≤ K)
    {T : Happened} (syndrome : T.syndrome D = G.syndrome x) : Answer D C words T (Smallest G (T.syndrome D)) := by
  obtain ⟨o, a⟩ := answers x few words
  have small := least _ low words o a
  obtain ⟨e, ends, is⟩ := a
  refine DecoderProof.IR.ends_iff.1 fun s h => ⟨e, by rw [h, syndrome]; exact ends, ?_⟩
  rw [syndrome, is]
  obtain ⟨y, h1, h2, h3⟩ := small
  exact ⟨y, h1, h2, h3⟩

variable (dets : ∀ e ∈ G, e.dets < 2 ^ D) (fit : rowsFit (outputs G D) D t K rows = true)
include dets fit

/-- A set of a row as a choice of edges -/
theorem SetRow.choice {r : SetRow} (hr : r ∈ rows) {y : ℕ × ℕ × ℕ} (hy : y ∈ r.sets) :
    G.syndrome y.2.2.testBit = r.syndrome ∧ G.observables y.2.2.testBit = y.2.1 ∧ G.count y.2.2.testBit = y.1 := by
  have ⟨h1, h2⟩ := outputs_flip (x := y.2.2.testBit) dets
  have ⟨f1, f2⟩ := SetRow.flips fit hr hy
  rw [Happened.syndrome, fromBits_flips, flipBits_eq] at f1
  rw [Happened.logical, fromBits_flips, flipBits_eq] at f2
  refine ⟨h1.symm.trans f1, h2.symm.trans f2, ?_⟩
  rw [count_size, ← manyBits_eq, ← (SetRow.member fit hr hy).2.2.1, outputs, List.length_map]

/-- What a smallest set flips stands in the row. -/
theorem SetRow.smallest {r : SetRow} (hr : r ∈ rows) {c : ℕ} (h : Smallest G r.syndrome c) : c ∈ r.answers := by
  obtain ⟨x, h1, h2, h3⟩ := h
  obtain ⟨y, hy, size⟩ := (SetRow.fits_iff.1 ((rowsFit_iff.1 fit).1 r hr)).2.1
  have len : (outputs G D).length = G.length := List.length_map _
  obtain ⟨c1, -, c3⟩ := SetRow.choice dets fit hr hy
  have few : G.count x ≤ r.fewest := (h3 _ c1).trans (c3.trans size).le
  set z := Nat.ofBits fun i : Fin (outputs G D).length => x i with hz
  have bits : ∀ j < (outputs G D).length, z.testBit j = x j := fun j hj => by rw [hz, Nat.testBit_ofBits_lt _ _ hj]
  have many : manyBits (outputs G D).length z = G.count x := by rw [manyBits_eq, count_size, len]; exact size_congr fun j hj => bits j (by rwa [len])
  obtain ⟨r', hr', y', hy', e⟩ := rows_all fit (Nat.ofBits_lt_two_pow _) (many.trans_le (few.trans (size ▸ (SetRow.member fit hr hy).2.2.2.1)))
  have flips : flipsAt (outputs G D) z.testBit = flipsAt (outputs G D) x := flipsAt_congr bits
  have ⟨f1, f2⟩ := outputs_flip (x := x) dets
  have ⟨g1, g2⟩ := outputs_flip (x := z.testBit) dets
  have ⟨d1, d2, d3⟩ := SetRow.choice dets fit hr' hy'
  rw [e] at d1 d2 d3
  obtain rfl := SetRow.one fit hr' hr (by rw [← d1, ← g1, flips, f1, h1])
  obtain ⟨-, -, m, -, more, is⟩ := SetRow.member fit hr' hy'
  have : y'.2.1 = c := by rw [← d2, ← g2, flips, f2, h2]
  rw [← this]
  refine is (le_antisymm ?_ more)
  rw [← m, e, many]; exact few

/-- Each `T` with at most `t` errors has a set with the same syndrome and at most `K` errors. -/
theorem rows_few {T : Happened} (hT : Possible (same u (single (outputs G D))) T) (few : T.count ≤ t) :
    ∃ r ∈ rows, T.syndrome D = r.syndrome ∧ ∃ x : ℕ → Bool, G.syndrome x = T.syndrome D ∧ G.syndrome x < 2 ^ D ∧ G.count x ≤ K := by
  obtain ⟨x, hx, rfl, -⟩ := hT.number
  obtain ⟨r, hr, y, hy, rfl⟩ := rows_all fit hx (fromBits_count.symm.trans_le few)
  obtain ⟨-, ⟨z, hz, size⟩, le, low, -⟩ := SetRow.fits_iff.1 ((rowsFit_iff.1 fit).1 r hr)
  obtain ⟨c1, -, c3⟩ := SetRow.choice dets fit hr hz
  have s := (SetRow.flips fit hr hy).1
  exact ⟨r, hr, s, _, c1.trans s.symm, c1.trans_lt low, (c3.trans size).trans_le le⟩
end

/-! ## Groups of sets with some numbers of errors -/

section
variable {V : List ℕ} {D t K : ℕ} {rows : List SetRow} {u : ℝ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X}

/-- **H-groups** for sets as numbers: `(k, m, Y)` is a group `Y` of sets with `k` errors each, and `B` holds for `m` of them. -/
theorem Derives.numbers (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (l : List (ℕ × ℕ × List ℕ)) (once : (l.flatMap (·.2.2)).Nodup)
    (size : ∀ y ∈ l, ∀ x ∈ y.2.2, x < 2 ^ V.length ∧ manyBits V.length x = y.1)
    (alike : ∀ y ∈ l, (∀ x ∈ y.2.2, ∀ z ∈ y.2.2, (fromBits V z).syndrome D = (fromBits V x).syndrome D) ∧
      (y.2.1 = 0 ∨ ∃ x ∈ y.2.2, Answer D C words (fromBits V x) fun c => y.2.1 ≤ howMany B (y.2.2.map (fromBits V)) (some c))) :
    Derives (same u (single V)) D C words B .ge (l.map fun y => (y.2.1 : ℝ) * (u ^ y.1 * (1 - u) ^ (V.length - y.1))).sum := by
  classical
  have fair : Fair (same u (single V)) := same_fair single_size hu (by push_cast; linarith)
  have pos (k : ℕ) : 0 ≤ u ^ k * (1 - u) ^ (V.length - k) := mul_nonneg (pow_nonneg hu _) (pow_nonneg (sub_nonneg.2 le) _)
  have rule := Derives.group (W := same u (single V)) (D := D) (C := C) (words := words) (B := B)
    (l.map fun y => (u ^ y.1 * (1 - u) ^ (V.length - y.1), y.2.1, y.2.2.map (fromBits V)))
    (fun y hy => by obtain ⟨z, -, rfl⟩ := List.mem_map.1 hy; exact pos _)
    (fun y hy => by
      obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
      obtain ⟨h1, h2⟩ := alike z hz
      refine ⟨fun T hT S hS => ?_, h2.imp (fun h c => by simp [h]) fun ⟨x, hx, a⟩ => ⟨_, List.mem_map_of_mem hx, a.gives⟩⟩
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hT
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hS
      exact h1 a ha b hb)
    fun E => by
      rw [List.map_map]
      simp only [Function.comp_def]
      clear alike
      induction l with
      | nil => simpa using ℙ_nonneg fair _
      | cons y l ih =>
        rw [List.flatMap_cons, List.nodup_append] at once
        obtain ⟨here, there, apart⟩ := once
        have size' : ∀ z ∈ l, ∀ x ∈ z.2.2, x < 2 ^ V.length ∧ manyBits V.length x = z.1 := fun z hz => size z (List.mem_cons_of_mem _ hz)
        rw [List.map_cons, List.sum_cons]
        by_cases h : E ∈ y.2.2.map (fromBits V)
        · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h
          have hx' := size y List.mem_cons_self x hx
          rw [List.sum_eq_zero fun q hq => ?_, add_zero, List.count_eq_one_of_mem ?_ h, Nat.cast_one, mul_one, fromBits_prob, hx'.2]
          · exact here.map_on fun a ha b hb e => fromBits_inj (size y List.mem_cons_self a ha).1 (size y List.mem_cons_self b hb).1 e
          · obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hq
            rw [List.count_eq_zero_of_not_mem fun m => ?_, Nat.cast_zero, mul_zero]
            obtain ⟨b, hb, e⟩ := List.mem_map.1 m
            have : b = x := fromBits_inj (size' z hz b hb).1 hx'.1 e
            exact apart x hx b (List.mem_flatMap.2 ⟨z, hz, hb⟩) this.symm
        · rw [List.count_eq_zero_of_not_mem h, Nat.cast_zero, mul_zero, zero_add]
          exact ih there size'
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [List.map_map]
  exact congrArg List.sum (List.map_congr_left fun y _ => mul_comm _ _)

/-- For so many sets of the row with `k` errors `g` holds, with each answer that is there. -/
def SetRow.sure (g : ℕ → ℕ → Bool) (k : ℕ) (r : SetRow) : ℕ := leastOf (fun a => r.sets.countP fun y => y.1 == k && g y.2.1 a) r.answers
/-- And in all rows together. -/
def sureIn (g : ℕ → ℕ → Bool) (rows : List SetRow) (k : ℕ) : ℕ := (rows.map (·.sure g k)).sum
/-- `Σ mₖ·uᵏ·(1 − u)ⁿ⁻ᵏ` for the numbers `m₀, m₁, …` -/
noncomputable def poly (n : ℕ) (u : ℝ) (m : ℕ → ℕ) (t : ℕ) : ℝ := ((List.range (t + 1)).map fun k => (m k : ℝ) * (u ^ k * (1 - u) ^ (n - k))).sum

/-- **What these numbers say**: let `pick s` be an answer that stands in the row of `s`.  Then at least so many of all sets with `k` errors have `g`, with the answer for their
own syndrome. -/
theorem sureIn_le (fit : rowsFit V D t K rows = true) (g : ℕ → ℕ → Bool) (k : ℕ) {pick : ℕ → ℕ} (is : ∀ r ∈ rows, pick r.syndrome ∈ r.answers) :
    sureIn g rows k ≤ (List.range (2 ^ V.length)).countP fun x => manyBits V.length x == k && g (flipBits V x / 2 ^ D) (pick (flipBits V x % 2 ^ D)) := by
  have into : (rows.flatMap fun r => r.sets.map fun y => y.2.2) ⊆ List.range (2 ^ V.length) := fun x hx => by
    obtain ⟨r, hr, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    exact List.mem_range.2 (SetRow.member fit hr hy).1
  refine le_trans ?_ (List.Subperm.countP_le _ (List.subperm_of_subset (rows_once fit) into))
  rw [List.countP_flatMap]
  refine List.sum_le_sum fun r hr => (leastOf_le (is r hr)).trans ?_
  rw [Function.comp_apply, List.countP_map]
  refine List.countP_mono_left fun y hy h => ?_
  have flips := SetRow.flips fit hr hy
  rw [Happened.syndrome, Happened.logical, fromBits_flips] at flips
  rw [Function.comp_apply, flips.1, flips.2, (SetRow.member fit hr hy).2.2.1]
  exact h

theorem sum_flat {α β : Type*} (l : List α) (f : α → List β) (g : β → ℝ) : ((l.flatMap f).map g).sum = (l.map fun a => ((f a).map g).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

/-- **A lower end from the rows.**  `B` is an event for which `g` says whether it happens, for the sets in the rows. -/
theorem Derives.rows_least (fit : rowsFit V D t K rows = true) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (g : ℕ → ℕ → Bool)
    (each : ∀ r ∈ rows, ∀ y ∈ r.sets, ∀ a, g y.2.1 a = true → B ⟨fromBits V y.2.2, some a⟩)
    (answer : ∀ r ∈ rows, ∀ T, Possible (same u (single V)) T → T.syndrome D = r.syndrome → T.count ≤ t → Answer D C words T (· ∈ r.answers)) :
    Derives (same u (single V)) D C words B .ge (poly V.length u (sureIn g rows) t) := by
  classical
  set at' : SetRow → ℕ → List ℕ := fun r k => (r.sets.filter fun y => y.1 == k).map fun y => y.2.2
  set l : List (ℕ × ℕ × List ℕ) := (List.range (t + 1)).flatMap fun k => rows.map fun r => (k, r.sure g k, at' r k) with hl
  have mem {y} (hy : y ∈ l) : ∃ k, ∃ r ∈ rows, y = (k, r.sure g k, at' r k) := by
    obtain ⟨k, -, hy⟩ := List.mem_flatMap.1 hy
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy
    exact ⟨k, r, hr, rfl⟩
  have inside {r k x} (hx : x ∈ at' r k) : ∃ y ∈ r.sets, y.1 = k ∧ y.2.2 = x := by
    obtain ⟨y, hy, e⟩ := List.mem_map.1 hx
    obtain ⟨hy, k'⟩ := List.mem_filter.1 hy
    exact ⟨y, hy, by simpa using k', e⟩
  have rule := Derives.numbers (D := D) (C := C) (words := words) (B := B) (V := V) hu le l ?_ ?_ ?_
  · refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
    rw [hl, sum_flat, poly]
    refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
    rw [List.map_map, sureIn, Nat.cast_list_sum, List.map_map, ← List.sum_map_mul_right]
    rfl
  · -- each set is in one group
    rw [hl, List.flatMap_assoc]
    refine List.nodup_flatMap.2 ⟨fun k _ => ?_, ?_⟩
    · rw [List.flatMap_map]
      refine List.Nodup.sublist ?_ (rows_once fit)
      exact List.Sublist.flatMap_right _ fun r _ => (List.filter_sublist).map _
    · refine (List.nodup_range (n := t + 1)).imp_of_mem fun {k k'} _ _ ne x hx hx' => ne ?_
      obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy
      obtain ⟨y', hy', hx'⟩ := List.mem_flatMap.1 hx'
      obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hy'
      obtain ⟨z, hz, rfl, e⟩ := inside hx
      obtain ⟨z', hz', rfl, e'⟩ := inside hx'
      rw [← (SetRow.member fit hr hz).2.2.1, ← (SetRow.member fit hr' hz').2.2.1, e, e']
  · intro y hy x hx
    obtain ⟨k, r, hr, rfl⟩ := mem hy
    obtain ⟨z, hz, rfl, rfl⟩ := inside hx
    exact ⟨(SetRow.member fit hr hz).1, (SetRow.member fit hr hz).2.2.1⟩
  · intro y hy
    obtain ⟨k, r, hr, rfl⟩ := mem hy
    refine ⟨fun x hx z hz => ?_, ?_⟩
    · obtain ⟨a, ha, -, rfl⟩ := inside hx
      obtain ⟨b, hb, -, rfl⟩ := inside hz
      rw [(SetRow.flips fit hr ha).1, (SetRow.flips fit hr hb).1]
    · match h : at' r k with
      | [] =>
        refine .inl ?_
        -- no set of the row has `k` errors
        have none : ∀ a, (r.sets.countP fun y => y.1 == k && g y.2.1 a) = 0 := fun a => List.countP_eq_zero.2 fun y hy both => by
          have : y.2.2 ∈ at' r k := List.mem_map_of_mem (f := fun y : ℕ × ℕ × ℕ => y.2.2) (List.mem_filter.2 ⟨hy, (Bool.and_eq_true _ _ ▸ both).1⟩)
          rw [h] at this; exact absurd this List.not_mem_nil
        show r.sure g k = 0
        match e : r.answers with
        | [] => simp [SetRow.sure, e, leastOf]
        | a :: A => exact Nat.le_zero.1 ((leastOf_le (e ▸ List.mem_cons_self : a ∈ r.answers)).trans (none a).le)
      | x :: Y =>
        have hx : x ∈ at' r k := by rw [h]; exact List.mem_cons_self
        obtain ⟨z, hz, size, rfl⟩ := inside hx
        refine .inr ⟨_, by rw [← h]; exact hx, (answer r hr _ fromBits_possible (SetRow.flips fit hr hz).1 ?_).weaken fun a ha => ?_⟩
        · rw [fromBits_count, (SetRow.member fit hr hz).2.2.1]; exact (SetRow.member fit hr hz).2.2.2.1
        · rw [← h]
          refine (leastOf_le ha).trans ?_
          show _ ≤ List.countP _ _
          rw [List.countP_map, List.countP_map, List.countP_filter]
          refine List.countP_mono_left fun y hy both => ?_
          simp only [Bool.and_eq_true, Function.comp_apply, decide_eq_true_eq] at both ⊢
          exact ⟨each r hr y hy a both.2, both.1⟩

/-- **H-sum**: at most `t` errors -/
theorem Derives.at_most (V : List ℕ) (t : ℕ) : Derives (same u (single V)) D C words (fun r => r.errors.count ≤ t) .le (poly V.length u (V.length.choose ·) t) := by
  have each := Derives.any (D := D) (C := C) (words := words) (W := same u (single V)) (E := fun k r => r.errors.count = k) (l := List.range (t + 1))
    (f := fun k => (V.length.choose k : ℝ) * (u ^ k * (1 - u) ^ (V.length - k))) fun k _ => by
      refine .upper (by simp) (fun _ => id) (.sum fun T => T.count = k) (le_of_eq ?_)
      rw [prob_at single_size k, single_length, Nat.cast_one, one_mul, mul_assoc]
  exact .upper (by simp) (fun r h => ⟨_, List.mem_range.2 (Nat.lt_succ_of_le h), rfl⟩) each le_rfl

/-- **An upper end from the rows**: all sets with at most `t` errors but those for which `B` does not happen. -/
theorem Derives.rows_most (fit : rowsFit V D t K rows = true) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (g : ℕ → ℕ → Bool)
    (each : ∀ r ∈ rows, ∀ y ∈ r.sets, ∀ a, g y.2.1 a = true → ¬ B ⟨fromBits V y.2.2, some a⟩)
    (answer : ∀ r ∈ rows, ∀ T, Possible (same u (single V)) T → T.syndrome D = r.syndrome → T.count ≤ t → Answer D C words T (· ∈ r.answers)) :
    Derives (same u (single V)) D C words (fun r => r.errors.count ≤ t ∧ B r) .le (poly V.length u (V.length.choose ·) t - poly V.length u (sureIn g rows) t) :=
  .minus (.at_most V t) (.rows_least fit hu le g (fun r hr y hy a h => ⟨by
    show (fromBits V y.2.2).count ≤ t
    rw [fromBits_count, (SetRow.member fit hr hy).2.2.1]; exact (SetRow.member fit hr hy).2.2.2.1, each r hr y hy a h⟩) answer)
end
end LogicalQ.Noise
