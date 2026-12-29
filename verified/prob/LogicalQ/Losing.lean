import LogicalQ.LongSum
/-!
# For which errors a smallest set flips something else

The answer of a decoder that finds the fewest errors is what a smallest set `C` with the syndrome of `T` flips.  So the event happens for `T` if this is not what `T` flips.  For few
checks the kernel knows this for each `T`.

`Names` gives what is flipped a shorter number: `w < 2^(E + L)` instead of `v < 2^(D + L)`.  The checks that no error flips have no bit in it, and neither have checks that follow
from others.  The bits can be chosen so that most errors flip few of them, and then the kernel needs less memory.

* `loses_bit`, `losesAll_bit`: one smallest set with this syndrome flips something else, or each one does.
* `reaches_all`: each syndrome is that of a set of at most `K` errors.
* `counted_prob`: how likely this is, from the numbers of sets.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- A smallest set `C` with `∂C = ∂T` has `L(C) ≠ L(T)`. -/
def Loses (G : Graph) (D : ℕ) (T : Happened) : Prop := ∃ c, Smallest G (T.syndrome D) c ∧ c ≠ T.logical D
/-- Each smallest set `C` with `∂C = ∂T` has `L(C) ≠ L(T)`. -/
def LosesAll (G : Graph) (D : ℕ) (T : Happened) : Prop := ∀ c, Smallest G (T.syndrome D) c → c ≠ T.logical D

/-- Shorter names for what is flipped -/
structure Names where
  /-- so many bits for the checks -/
  bits : ℕ
  /-- What each error flips, in the short names -/
  columns : List ℕ
  /-- What each bit of a short name is -/
  up : List ℕ
  /-- For each bit that can be flipped its short name -/
  down : List ℕ

/-- The errors flip the numbers `V`, `down` takes back `up`, and the last bits are the logical operators. -/
def Names.fits (N : Names) (V : List ℕ) (D L : ℕ) : Bool :=
  decide (N.columns.map (flipBits N.up) = V) && decide (N.up.map (flipBits N.down) = (List.range' 0 (N.bits + L)).map (2 ^ ·)) &&
    (List.range (2 ^ L)).all (fun o => Nat.beq (flipBits N.up (Nat.mul (Nat.pow 2 N.bits) o)) (Nat.mul (Nat.pow 2 D) o)) && N.columns.all fun w => Nat.blt w (2 ^ (N.bits + L))

/-- What at most `K + 1` errors flip has the checks of at most `K` errors. -/
def reaches (W : List ℕ) (E L K : ℕ) : Bool := Nat.beq (apart (near W (E + L) (K + 1)) (Nat.lor (near W (E + L) K) (elsewhere W E L K))) 0

section
variable {G : Graph} {D L K t o c c' s w : ℕ} {u : ℝ} {T : Happened} {N : Names}

theorem smallest_there {x : ℕ → Bool} (h : G.syndrome x = s) : ∃ c, Smallest G s c := by
  classical
  have some' : ∃ k, ∃ y, G.syndrome y = s ∧ G.count y = k := ⟨_, x, h, rfl⟩
  obtain ⟨y, h1, h2⟩ := Nat.find_spec some'
  exact ⟨_, y, h1, rfl, fun z hz => h2 ▸ Nat.find_min' some' ⟨z, hz, rfl⟩⟩

theorem shift_mod {v : ℕ} : (v ^^^ 2 ^ D * o) % 2 ^ D = v % 2 ^ D := by rw [Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero]
theorem shift_div {v : ℕ} : (v ^^^ 2 ^ D * o) / 2 ^ D = v / 2 ^ D ^^^ o := by rw [Nat.xor_div_two_pow, Nat.mul_div_cancel_left _ (Nat.two_pow_pos D)]

theorem mul_xor {a b : ℕ} : 2 ^ D * a ^^^ 2 ^ D * b = 2 ^ D * (a ^^^ b) := by
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_xor, Nat.testBit_two_pow_mul, Bool.and_xor_distrib_left]

theorem eq_of_xor {a b : ℕ} (h : a ^^^ b = 0) : a = b := by
  have := congrArg (a ^^^ ·) h
  simp only [Nat.xor_zero] at this
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
  exact this.symm

theorem Names.fits_iff {V : List ℕ} (h : N.fits V D L = true) : N.columns.map (flipBits N.up) = V ∧ (∀ w < 2 ^ (N.bits + L), flipBits N.down (flipBits N.up w) = w) ∧
    (∀ o < 2 ^ L, flipBits N.up (2 ^ N.bits * o) = 2 ^ D * o) ∧ ∀ w ∈ N.columns, w < 2 ^ (N.bits + L) := by
  simp only [Names.fits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Nat.beq_eq, Nat.blt_eq, List.mem_range] at h
  exact ⟨h.1.1.1, fun w hw => flipBits_back h.1.1.2 hw, h.1.2, h.2⟩

theorem small_shift (hw : w < 2 ^ (N.bits + L)) (ho : o < 2 ^ L) : w ^^^ 2 ^ N.bits * o < 2 ^ (N.bits + L) :=
  Nat.xor_lt_two_pow hw (by rw [pow_add]; exact Nat.mul_lt_mul_of_pos_left ho (Nat.two_pow_pos _))

variable (dets : ∀ e ∈ G, e.dets < 2 ^ D) (names : N.fits (outputs G D) D L = true)
include names

theorem up_flips (x : ℕ → Bool) : flipsAt (outputs G D) x = flipBits N.up (flipsAt N.columns x) := by rw [← (Names.fits_iff names).1, flipsAt_map]
theorem same_length : N.columns.length = G.length := by
  rw [← List.length_map (flipBits N.up), (Names.fits_iff names).1, outputs, List.length_map]

include dets

theorem within_iff (hw : w < 2 ^ (N.bits + L)) :
    Within N.columns t w ↔ ∃ x, G.count x ≤ t ∧ G.syndrome x = flipBits N.up w % 2 ^ D ∧ G.observables x = flipBits N.up w / 2 ^ D := by
  refine exists_congr fun x => ?_
  rw [count_size, same_length names, ← (outputs_flip dets).1, ← (outputs_flip dets).2, up_flips names]
  refine and_congr_right fun _ => ⟨fun h => by rw [h]; exact ⟨rfl, rfl⟩, fun ⟨a, b⟩ => ?_⟩
  obtain ⟨-, back, -, low⟩ := Names.fits_iff names
  rw [← back w hw, ← back _ (flipsAt_lt low (x := x))]
  congr 1
  rw [← Nat.div_add_mod (flipBits N.up (flipsAt N.columns x)) (2 ^ D), a, b, Nat.div_add_mod]

theorem within_shift (hw : w < 2 ^ (N.bits + L)) (ho : o < 2 ^ L) :
    Within N.columns t (w ^^^ 2 ^ N.bits * o) ↔ ∃ x, G.count x ≤ t ∧ G.syndrome x = flipBits N.up w % 2 ^ D ∧ G.observables x = flipBits N.up w / 2 ^ D ^^^ o := by
  rw [within_iff dets names (small_shift hw ho), flipBits_xor, (Names.fits_iff names).2.2.1 o ho, shift_mod, shift_div]

/-- **Each syndrome that is there is that of at most `K` errors.** -/
theorem reaches_all (h : reaches N.columns N.bits L K = true) (x : ℕ → Bool) : ∃ y, G.syndrome y = G.syndrome x ∧ G.count y ≤ K := by
  have low := (Names.fits_iff names).2.2.2
  have step : ∀ v, Within N.columns (K + 1) v → ∃ o < 2 ^ L, Within N.columns K (v ^^^ 2 ^ N.bits * o) := by
    intro v hv
    have none := congrArg (·.testBit v) (Nat.eq_of_beq_eq_true h)
    simp only [Nat.zero_testBit] at none
    rw [apart_bit, ((near_bit low).2 v).2 hv, Bool.true_and, Bool.not_eq_false'] at none
    change Nat.testBit (_ ||| _) v = true at none
    rw [Nat.testBit_or, Bool.or_eq_true, (near_bit low).2, (elsewhere_bit low).2] at none
    rcases none with h | ⟨o, a, -, b⟩
    · exact ⟨0, Nat.two_pow_pos L, by rwa [Nat.mul_zero, Nat.xor_zero]⟩
    · exact ⟨o, a, b⟩
  have all : ∀ t v, Within N.columns t v → ∃ o < 2 ^ L, Within N.columns K (v ^^^ 2 ^ N.bits * o) := by
    intro t
    induction t with
    | zero => exact fun v ⟨x, a, b⟩ => ⟨0, Nat.two_pow_pos L, x, by omega, by rw [b, Nat.mul_zero, Nat.xor_zero]⟩
    | succ t ih =>
      intro v hv
      rcases within_succ.1 hv with h | ⟨c, hc, h⟩
      · exact ih v h
      · obtain ⟨o, ho, h⟩ := ih _ h
        obtain ⟨o', ho', h⟩ := step (v ^^^ 2 ^ N.bits * o) (within_succ.2 (.inr ⟨c, hc, by rwa [Nat.xor_assoc, Nat.xor_comm c, ← Nat.xor_assoc] at h⟩))
        refine ⟨o ^^^ o', Nat.xor_lt_two_pow ho ho', ?_⟩
        rwa [Nat.xor_assoc, mul_xor] at h
  obtain ⟨o, ho, h⟩ := all _ _ (⟨x, le_rfl, rfl⟩ : Within N.columns _ (flipsAt N.columns x))
  obtain ⟨y, a, b, -⟩ := (within_shift dets names (flipsAt_lt low) ho).1 h
  exact ⟨y, by rw [b, ← up_flips names, (outputs_flip dets).1], a⟩

variable (low : ∀ v ∈ outputs G D, v < 2 ^ (D + L))
include low

omit names in
theorem observables_lt (x : ℕ → Bool) : G.observables x < 2 ^ L := by
  rw [← (outputs_flip dets).2, Nat.div_lt_iff_lt_mul (Nat.two_pow_pos D), Nat.mul_comm, ← pow_add]; exact flipsAt_lt low

/-- The short name of what `T` flips, and what it says. -/
theorem Possible.named (hT : Possible (same u (single (outputs G D))) T) : ∃ w < 2 ^ (N.bits + L), flipBits N.down T.flips = w ∧ T.syndrome D = flipBits N.up w % 2 ^ D ∧
    T.logical D = flipBits N.up w / 2 ^ D ∧ T.logical D < 2 ^ L ∧ ∃ x, G.syndrome x = T.syndrome D ∧ G.observables x = T.logical D := by
  obtain ⟨x, -, rfl, -⟩ := hT.number
  obtain ⟨-, back, -, small⟩ := Names.fits_iff names
  have is : (fromBits (outputs G D) x).flips = flipBits N.up (flipsAt N.columns x.testBit) := by rw [fromBits_flips, flipBits_eq, up_flips names]
  refine ⟨_, flipsAt_lt small (x := x.testBit), by rw [is, back _ (flipsAt_lt small)], by rw [Happened.syndrome, is], by rw [Happened.logical, is], hT.logical_lt low, x.testBit, ?_, ?_⟩
  · rw [Happened.syndrome, is, ← up_flips names, (outputs_flip dets).1]
  · rw [Happened.logical, is, ← up_flips names, (outputs_flip dets).2]

variable (short : ∀ x, ∃ y, G.syndrome y = G.syndrome x ∧ G.count y ≤ K)
include short

omit dets names low in
theorem small_size (h : Smallest G s c) : ∃ x, G.syndrome x = s ∧ G.observables x = c ∧ G.count x ≤ K ∧ ∀ y, G.syndrome y = s → G.count x ≤ G.count y := by
  obtain ⟨x, h1, h2, h3⟩ := h
  obtain ⟨y, a, b⟩ := short x
  exact ⟨x, h1, h2, (h3 y (a.trans h1)).trans b, h3⟩

theorem loses_bit (hT : Possible (same u (single (outputs G D))) T) : Loses G D T ↔ (perhaps N.columns N.bits L K).testBit (flipBits N.down T.flips) = true := by
  obtain ⟨w, hw, rfl, hs, hl, small, -⟩ := Possible.named dets names low hT
  rw [perhaps_bit (Names.fits_iff names).2.2.2]
  constructor
  · rintro ⟨c, small', ne⟩
    obtain ⟨x, h1, h2, h3, h4⟩ := small_size short small'
    have lt : T.logical D ^^^ c < 2 ^ L := Nat.xor_lt_two_pow small (h2 ▸ observables_lt dets low x)
    refine ⟨G.count x, h3, ⟨T.logical D ^^^ c, lt, fun h => ne (eq_of_xor h).symm, (within_shift dets names hw lt).2 ⟨x, le_rfl, h1.trans hs, ?_⟩⟩, fun s lt h => ?_⟩
    · rw [h2, ← hl, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · obtain ⟨y, a, b, -⟩ := (within_iff dets names hw).1 h
      exact absurd (h4 y (b.trans hs.symm)) (by omega)
  · rintro ⟨t, -, ⟨o, ho, no, h⟩, none⟩
    obtain ⟨x, a, b, c⟩ := (within_shift dets names hw ho).1 h
    rw [← hs] at b
    rw [← hl] at c
    obtain ⟨c', small'⟩ := smallest_there b
    by_cases e : c' = T.logical D
    · obtain ⟨y, h1, h2, h3⟩ := small'
      have ge : t ≤ G.count y := by
        by_contra lt
        exact none _ (not_le.1 lt) ((within_iff dets names hw).2 ⟨y, le_rfl, h1.trans hs, (h2.trans e).trans hl⟩)
      refine ⟨_, ⟨x, b, c, fun z hz => a.trans (ge.trans (h3 z hz))⟩, fun h => no ?_⟩
      have := congrArg (T.logical D ^^^ ·) h
      simp only [Nat.xor_self] at this
      rwa [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
    · exact ⟨c', small', e⟩

theorem losesAll_bit (hT : Possible (same u (single (outputs G D))) T) : LosesAll G D T ↔ (surely N.columns N.bits L K).testBit (flipBits N.down T.flips) = true := by
  obtain ⟨w, hw, rfl, hs, hl, small, x, at', -⟩ := Possible.named dets names low hT
  rw [surely_bit (Names.fits_iff names).2.2.2]
  constructor
  · intro all
    obtain ⟨c, small'⟩ := smallest_there at'
    have ne := all c small'
    obtain ⟨y, h1, h2, h3, h4⟩ := small_size short small'
    have lt : T.logical D ^^^ c < 2 ^ L := Nat.xor_lt_two_pow small (h2 ▸ observables_lt dets low y)
    refine ⟨G.count y, h3, ⟨T.logical D ^^^ c, lt, fun h => ne (eq_of_xor h).symm, (within_shift dets names hw lt).2 ⟨y, le_rfl, h1.trans hs, ?_⟩⟩, fun h => ?_⟩
    · rw [h2, ← hl, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · obtain ⟨z, a, b, e⟩ := (within_iff dets names hw).1 h
      exact all _ ⟨z, b.trans hs.symm, rfl, fun w hw => a.trans (h4 w hw)⟩ (e.trans hl.symm)
  · rintro ⟨t, -, ⟨o, ho, -, h⟩, none⟩ c ⟨y, h1, h2, h3⟩ e
    obtain ⟨x, a, b, -⟩ := (within_shift dets names hw ho).1 h
    exact none ((within_iff dets names hw).2 ⟨y, (h3 x (b.trans hs.symm)).trans a, h1.trans hs, (h2.trans e).trans hl⟩)

/-- Two smallest sets with one syndrome flip the same, if the two numbers are the same. -/
theorem no_ties (same' : surely N.columns N.bits L K = perhaps N.columns N.bits L K) (h : Smallest G s c) (h' : Smallest G s c') : c = c' := by
  by_contra ne
  obtain ⟨x, a, b, d⟩ := h
  have hT : Possible (same (0 : ℝ) (single (outputs G D))) (chosen 0 (outputs G D) x) := possible_chosen
  have e1 : (chosen 0 (outputs G D) x).syndrome D = s := by rw [Happened.syndrome, chosen_flips, (outputs_flip dets).1, a]
  have e2 : (chosen 0 (outputs G D) x).logical D = c := by rw [Happened.logical, chosen_flips, (outputs_flip dets).2, b]
  have loses : Loses G D (chosen 0 (outputs G D) x) := ⟨c', e1.symm ▸ h', fun e => ne (e2 ▸ e.symm)⟩
  rw [loses_bit dets names low short hT, ← same', ← losesAll_bit dets names low short hT] at loses
  exact loses c (e1.symm ▸ ⟨x, a, b, d⟩) e2.symm
end

/-! ## How likely it is -/

theorem counted_prob {V W : List ℕ} {N : Names} {D L M : ℕ} {u : ℝ} {counts : List ℕ} {A : Happened → Prop} (names : N.fits V D L = true) (perm : N.columns.Perm W)
    (h : countedIs W M counts = true) (is : ∀ T, Possible (same u (single V)) T → (A T ↔ M.testBit (flipBits N.down T.flips) = true)) :
    ℙ (same u (single V)) A = poly V.length u (fun k => counts.getD k 0) V.length := by
  obtain ⟨up, back, -, low⟩ := Names.fits_iff names
  have len : V.length = N.columns.length := by rw [← up, List.length_map]
  rw [prob_count (g := fun x => M.testBit (flipBits N.columns x)) fun x _ => by
    rw [is _ fromBits_possible, fromBits_flips, ← up, flipBits_map, back _ (by rw [flipBits_eq]; exact flipsAt_lt low)]]
  exact congrArg List.sum (List.map_congr_left fun k hk => by
    show ((List.countP (fun x => manyBits V.length x == k && M.testBit (flipBits N.columns x)) (List.range (2 ^ V.length)) : ℕ) : ℝ) * _ = ((counts.getD k 0 : ℕ) : ℝ) * _
    rw [← counted_right perm h k (by rw [← len]; exact Nat.lt_succ_iff.1 (List.mem_range.1 hk)), setsWith, len])
end LogicalQ.Noise
