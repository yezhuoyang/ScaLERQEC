import LerProof.Interval
import LerProof.Several
/-!
# The interval of a specification of a small model

For a small model the kernel computes the probability of everything that a decoder can see, see `Exact`.  This file gets the
interval of a specification from these probabilities.  The specification enters as a bit table `A`, which says for each
view which answers are allowed (`Allows`).  Then every syndrome is settled on its own.

From inside, the interval is bounded by the error rates of two decoders that are given as tables.  They choose the most
likely and the least likely of the allowed answers.  From outside it is bounded by a table of lane-wise minima, which hold
for every decoder that gives allowed answers only (`gainOk`).  Both bounds differ by the rounding of the probabilities.
-/
namespace LerProof
open DecoderProof

/-- What `properOk` says, in the words of `Circuit.Proper`. -/
theorem Circuit.proper_of_properOk {C : Circuit} (h : C.properOk = true) : C.Proper := by
  obtain ⟨pos, _, small⟩ := Exact.properOk_sound h
  refine ⟨pos, fun l hl => ?_⟩
  rw [List.sum_eq_foldr, List.foldr_map]
  exact small l hl

namespace Exact
open Weigh (swap testBit_swap seen_lt)

variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {L : Layout} {P : Nat} {sel : List Nat} {Q Q' : Spec}

/-! ## The allowed answers as a table -/

/-- The bit table `A` says which answers `Q` allows: for the view of `s` with the answer `b` its bit is one exactly if `b` is
allowed.  Other answers than zero and one are not allowed. -/
structure Allows (sel : List Nat) (S : Nat → Nat → Prop) (Q : Spec) (A : Nat) : Prop where
  lt : A < 2 ^ 2 ^ (sel.length + 1)
  iff : ∀ {s l}, S s l → ∀ b, Q s b ↔ b < 2 ∧ A.testBit (seen sel s b) = true

/-- The answers that two specifications allow together. -/
theorem Allows.both {A A' : Nat} (h : Allows sel S Q A) (h' : Allows sel S Q' A') :
    Allows sel S (Q.both Q') (Nat.land A A') := by
  refine ⟨Nat.lt_of_le_of_lt Nat.and_le_left h.lt, fun hs b => ?_⟩
  show Q _ b ∧ Q' _ b ↔ _ ∧ (A &&& A').testBit _ = true
  rw [h.iff hs, h'.iff hs, Nat.testBit_and, Bool.and_eq_true]
  exact ⟨fun ⟨a, b⟩ => ⟨a.1, a.2, b.2⟩, fun ⟨a, b, c⟩ => ⟨⟨a, b⟩, a, c⟩⟩

/-- Fewer syndromes. -/
theorem Allows.mono {S' : Nat → Nat → Prop} {A : Nat} (h : Allows sel S Q A) (le : ∀ s l, S' s l → S s l) :
    Allows sel S' Q A := ⟨h.lt, fun hs => h.iff (le _ _ hs)⟩

/-- A decoder keeps the specification if the table allows its answers.  For a concrete decoder the kernel tries all
syndromes with `n` bits. -/
theorem Allows.keeps {A n : Nat} (h : Allows sel S Q A) (hS : ∀ s l, S s l → s < 2 ^ n) {D : Nat → Nat}
    (hD : ∀ s < 2 ^ n, D s < 2 ∧ A.testBit (seen sel s (D s)) = true) : (Q.on S).Kept D :=
  Spec.on_kept.2 fun s l hs => (h.iff hs _).2 (hD s (hS s l hs))

/-- A decoder that is given as a table keeps the specification if all of its answers are allowed. -/
theorem Allows.table {A T n : Nat} (h : Allows sel S Q A) (hn : sel.length = n)
    (hT : Nat.blt T (Nat.pow 2 (Nat.pow 2 n)) = true) (inside : Nat.land (meets n T) A = meets n T) :
    (Q.on S).Kept (look sel T) := by
  refine Spec.on_kept.2 fun s l hs => ?_
  have bit : look sel T s < 2 := Nat.mod_lt _ (by decide)
  have met : (meets n T).testBit (seen sel s (look sel T s)) = true := by
    rw [((marks_exact hn (Nat.blt_eq.mp hT)).2.2 s _ bit).2]; exact beq_self_eq_true _
  have both : meets n T &&& A = meets n T := inside
  rw [← both, Nat.testBit_and, Bool.and_eq_true] at met
  exact (h.iff hs _).2 ⟨bit, met.2⟩

/-- It leaves the specification if one of its answers is not allowed. -/
theorem Allows.table_leaves {A T s l : Nat} (h : Allows sel S Q A) (hs : S s l)
    (heavy : A.testBit (seen sel s (look sel T s)) = false) : ¬Q.Kept (look sel T) := fun kept => by
  have := ((h.iff hs _).1 (kept s)).2
  rw [heavy] at this
  cases this

/-- No decoder keeps the specification if some syndrome has no allowed answer. -/
theorem Allows.none {A s l : Nat} (h : Allows sel S Q A) (hs : S s l) (h₀ : A.testBit (seen sel s 0) = false)
    (h₁ : A.testBit (seen sel s 1) = false) : ¬∃ D, Q.Kept D := by
  rintro ⟨D, hD⟩
  obtain ⟨bit, on⟩ := (h.iff hs (D s)).1 (hD s)
  rcases (by omega : D s = 0 ∨ D s = 1) with e | e <;> simp [e, h₀, h₁] at on

/-- Both answers are allowed for each view. -/
theorem Allows.bits {n : Nat} (hn : sel.length = n) : Allows sel S (Spec.bits 1) (other (n + 1) 0) := by
  subst hn
  obtain ⟨lt, bits⟩ := testBit_other (k := sel.length + 1) (Nat.two_pow_pos _)
  refine ⟨lt, fun {s _} _ b => ?_⟩
  rw [bits _ (seen_lt sel s b), Nat.zero_testBit]
  exact (and_iff_left rfl).symm

/-- `F` marks the answers that are too heavy for the matching contract with the tolerance `κ`.  All others are allowed. -/
theorem Allows.cheapest {n k κ : Nat} (hn : sel.length = n) {G₁ G₂ : Graph} {es : List Weigh.Step} {W A F : Nat}
    (h₁ : Weigh.stepsOk sel k G₁ es = true) (h₂ : Weigh.restOk sel G₂ = true)
    (h₃ : Weigh.tableOk n k es.length W A = true) (h₄ : Weigh.Reached n k W es A)
    (hF : Nat.blt F (Nat.pow 2 (Nat.pow 2 (n + 1))) = true) (h₅ : Weigh.markOk n k κ W F = true)
    (hR : ∀ s l, S s l → Reaches (G₁ ++ G₂) s) : Allows sel S (Spec.cheapest (G₁ ++ G₂) κ) (other (n + 1) F) := by
  have hF := Nat.blt_eq.mp hF
  subst hn
  obtain ⟨lt, bits⟩ := testBit_other hF
  refine ⟨lt, fun {s l} hs b => ?_⟩
  have reached := hR s l hs
  rw [bits _ (seen_lt sel s b), Bool.not_eq_true', ← Weigh.allowed_iff rfl h₁ h₂ h₃ h₄ hF h₅ reached b]
  exact ⟨fun h => h reached, fun h _ => h⟩

/-! ## Every choice of allowed answers -/

/-- Each view has an allowed answer, and `Q` is at most the probability of each allowed answer.  The table `A` has one bit
for each view and answer, and `P` has one lane. -/
def gainOk (L : Layout) (P A Q : Nat) : Bool :=
  let N := Nat.pow 2 L.n
  let H := rep L.k (Nat.pow 2 (Nat.sub L.k 1)) L.n
  let A₀ := Nat.mod A (Nat.pow 2 N)
  let A₁ := Nat.shiftRight A N
  Nat.blt Q (Nat.pow 2 (Nat.mul L.k N)) && Nat.beq (Nat.lor A₀ A₁) (Nat.sub (Nat.pow 2 N) 1)
    && lanesLe L.k N H (Vec.keep L.k L.n A₀ Q) P
    && lanesLe L.k N H (Vec.keep L.k L.n A₁ Q) (Nat.shiftRight P (Nat.mul L.k N))

/-- What `gainOk` says, view by view. -/
private theorem gainOk_lanes (hk : 0 < L.k) {A Q : Nat} (hA : A < 2 ^ 2 ^ (L.n + 1)) (h : gainOk L P A Q = true) :
    Q < 2 ^ (L.k * 2 ^ L.n) ∧ ∀ y < 2 ^ L.n, (A.testBit y = true ∨ A.testBit (y + 2 ^ L.n) = true) ∧
      (A.testBit y = true → lane L.k Q y ≤ lane L.k P y) ∧
      (A.testBit (y + 2 ^ L.n) = true → lane L.k Q y ≤ lane L.k P (y + 2 ^ L.n)) := by
  simp only [gainOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rep_eq] at h
  obtain ⟨⟨⟨hQ, full⟩, low⟩, high⟩ := h
  have full : A % 2 ^ 2 ^ L.n ||| A >>> 2 ^ L.n = 2 ^ 2 ^ L.n - 1 := full
  have half : A >>> 2 ^ L.n < 2 ^ 2 ^ L.n := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.div_lt_of_lt_mul (by rwa [← Nat.pow_add, ← Nat.mul_two, ← Nat.pow_succ])
  have keep₀ := (Vec.lane_keep hk (Nat.mod_lt A (Nat.two_pow_pos (2 ^ L.n))) hQ).2
  have keep₁ := (Vec.lane_keep hk half hQ).2
  refine ⟨hQ, fun y hy => ?_⟩
  have bit₀ : (A % 2 ^ 2 ^ L.n).testBit y = A.testBit y := by
    rw [Nat.testBit_mod_two_pow, decide_eq_true hy, Bool.true_and]
  have bit₁ : (A >>> 2 ^ L.n).testBit y = A.testBit (y + 2 ^ L.n) := by rw [Nat.testBit_shiftRight, Nat.add_comm]
  refine ⟨?_, fun a => ?_, fun a => ?_⟩
  · have := congrArg (Nat.testBit · y) full
    simpa only [Nat.testBit_or, bit₀, bit₁, Nat.testBit_two_pow_sub_one, hy, decide_true, Bool.or_eq_true] using this
  · have : lane L.k (Vec.keep L.k L.n (A % 2 ^ 2 ^ L.n) Q) y ≤ lane L.k P y := lanesLe_sound hk low y hy
    rwa [keep₀ y hy, bit₀, if_pos a] at this
  · have : lane L.k (Vec.keep L.k L.n (A >>> 2 ^ L.n) Q) y ≤ lane L.k (P >>> (L.k * 2 ^ L.n)) y :=
      lanesLe_sound hk high y hy
    rwa [keep₁ y hy, bit₁, if_pos a, lane_shiftRight] at this

/-- **Every choice.**  A decoder that gives allowed answers only is right with probability `Q` or more. -/
theorem gain_sound (hL : layoutOk L = true) (hE : Trial E S) (h₁ : ∀ s l, S s l → l < 2)
    (hS : ∀ s l, S s l → s &&& scope L.sel = s) (hP : Covers L E P) {A Q : Nat} (hA : A < 2 ^ 2 ^ (L.n + 1))
    (hQ : gainOk L P A Q = true) {D : Nat → Nat}
    (hD : ∀ s l, S s l → D s < 2 ∧ A.testBit (seen L.sel s (D s)) = true) :
    (Vec.total L.k Q : Rat) / 2 ^ L.s ≤ E fun s l => ind (D s = l) := by
  have hk := lane_pos hL
  have hn := (layoutOk_sound hL).2
  have pos := Nat.two_pow_pos L.n
  obtain ⟨hQ, low⟩ := gainOk_lanes hk hA hQ
  -- the answer for each view, where views that never occur get some allowed answer
  let fits (y a : Nat) : Prop := (∀ s l, S s l → select L.sel s = y → D s = a) ∧
    (a = 0 ∧ A.testBit y = true ∨ a = 1 ∧ A.testBit (y + 2 ^ L.n) = true)
  have each (y : Nat) (hy : y < 2 ^ L.n) : ∃ a, fits y a := by
    by_cases occurs : ∃ s l, S s l ∧ select L.sel s = y
    · obtain ⟨s, l, hs, rfl⟩ := occurs
      obtain ⟨small, bit⟩ := hD s l hs
      refine ⟨D s, fun s' l' hs' e => congrArg D (select_inj (hS _ _ hs') (hS _ _ hs) e), ?_⟩
      rw [seen_eq_add, hn, Nat.mod_eq_of_lt small] at bit
      rcases (by omega : D s = 0 ∨ D s = 1) with e | e <;> rw [e] at bit ⊢
      · exact .inl ⟨rfl, by rwa [Nat.mul_zero, Nat.zero_add] at bit⟩
      · exact .inr ⟨rfl, by rwa [Nat.mul_one, Nat.add_comm] at bit⟩
    · have never (a s l : Nat) (hs : S s l) (e : select L.sel s = y) : D s = a := absurd ⟨s, l, hs, e⟩ occurs
      rcases (low y hy).1 with h | h
      · exact ⟨0, never 0, .inl ⟨rfl, h⟩⟩
      · exact ⟨1, never 1, .inr ⟨rfl, h⟩⟩
  obtain ⟨a, ha⟩ : ∃ a : Nat → Nat, ∀ y < 2 ^ L.n, fits y (a y) :=
    ⟨fun y => Classical.epsilon (fits y), fun y hy => Classical.epsilon_spec (each y hy)⟩
  have right := hP.le_event hE (A := fun s l => D s = l) (B := fun x => a (x % 2 ^ L.n) = x / 2 ^ L.n) fun s l hs h => by
    have lt := hn ▸ select_lt L.sel s
    rw [seen_eq_add, hn, Nat.mul_add_mod, Nat.mod_eq_of_lt lt, Nat.mul_add_div pos, Nat.div_eq_of_lt lt, Nat.add_zero,
      Nat.mod_eq_of_lt (h₁ s l hs)] at h
    exact ((ha _ lt).1 s l hs rfl).trans h
  rw [rsum_views] at right
  refine Rat.le_trans (total_le_rsum hk hQ fun y hy => ?_) right
  rw [Nat.add_mod_right, Nat.mod_eq_of_lt hy, Nat.add_div_right y pos, Nat.div_eq_of_lt hy]
  have nonneg (x : Nat) (p : Prop) : 0 ≤ (lane L.k P x : Rat) / 2 ^ L.s * ind p := by
    have := scale_le (Nat.zero_le (lane L.k P x)) L.s
    rw [Rat.natCast_ofNat, Rat.div_def, Rat.zero_mul] at this
    exact Rat.mul_nonneg this (ind_nonneg p)
  rcases (ha y hy).2 with ⟨e, bit⟩ | ⟨e, bit⟩
  · have le := scale_le ((low y hy).2.1 bit) L.s
    have := nonneg (y + 2 ^ L.n) (a y = Nat.succ 0)
    rw [ind_true e, Rat.mul_one]
    grind
  · have le := scale_le ((low y hy).2.2 bit) L.s
    have := nonneg y (a y = 0)
    rw [ind_true (show a y = Nat.succ 0 from e), Rat.mul_one]
    grind

/-! ## The interval -/

/-- The table `T` gives allowed answers only, and its error rate lies between `a / ten` and `b / ten`. -/
def choiceOk (L : Layout) (P A T a b ten : Nat) : Bool :=
  Nat.blt T (Nat.pow 2 (Nat.pow 2 L.n)) && Nat.beq (Nat.land (meets L.n T) A) (meets L.n T)
    && boundsOk L P (misses L.n T) (meets L.n T) a b ten

/-- However a decoder chooses from `A`, it is right with probability `a / ten` or more. -/
def everyOk (L : Layout) (P A Q a ten : Nat) : Bool := gainOk L P A Q && floorAt L Q a ten

/-- What `choiceOk` says. -/
theorem Small.choice (h : Small E S L P) {A T a b ten : Nat} (hA : Allows L.sel S Q A)
    (hT : choiceOk L P A T a b ten = true) : (Q.on S).Kept (look L.sel T) ∧
      (a : Rat) / ten ≤ failure E (look L.sel T) ∧ failure E (look L.sel T) ≤ (b : Rat) / ten := by
  simp only [choiceOk, Bool.and_eq_true, Nat.beq_eq] at hT
  obtain ⟨⟨small, inside⟩, bounds⟩ := hT
  exact ⟨hA.table (layoutOk_sound h.layout).2 small inside, h.table small bounds⟩

/-- What `floorAt` says about the opposite event. -/
private theorem ceiling {Q b ten : Nat} (h : floorAt L Q (Nat.sub ten b) ten = true) :
    1 - (Vec.total L.k Q : Rat) / 2 ^ L.s ≤ (b : Rat) / ten := by
  have low := floorAt_sound h
  simp only [floorAt, Bool.and_eq_true, Nat.blt_eq] at h
  have one : (ten : Rat) / ten = 1 := by
    rw [Rat.div_def]; exact Rat.mul_inv_cancel _ (Rat.ne_of_gt (by exact_mod_cast h.1))
  have sum : (ten : Rat) ≤ ((ten - b : Nat) : Rat) + b := by exact_mod_cast (by omega : ten ≤ ten - b + b)
  have := Rat.mul_le_mul_of_nonneg_right sum (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h.1 : (0 : Rat) < ten)))
  rw [Rat.add_mul, ← Rat.div_def, ← Rat.div_def, ← Rat.div_def, one] at this
  have low : ((ten - b : Nat) : Rat) / ten ≤ (Vec.total L.k Q : Rat) / 2 ^ L.s := low
  grind

/-- **The interval of a specification.**  The decoders `T₁` and `T₂` keep it, and bound the interval from inside.  From
outside it is bounded by what holds for every choice of allowed answers. -/
theorem Small.interval (h : Small E S L P) {count A : Nat} (hS : ∀ s l, S s l → s < 2 ^ count)
    (all : seesAll L count = true) (hA : Allows L.sel S Q A) (ex : Q.Total → ∃ lo hi, Range E Q lo hi)
    (rest : ∀ s, (∀ l, ¬S s l) → ∃ b, Q s b) {T₁ T₂ Q₁ Q₂ a a' b' b ten : Nat}
    (best : choiceOk L P A T₁ a a' ten = true) (worst : choiceOk L P A T₂ b' b ten = true)
    (low : everyOk L P (swap L.n A) Q₁ a ten = true) (high : everyOk L P A Q₂ (Nat.sub ten b) ten = true) :
    ∃ lo hi, Range E Q lo hi ∧ ((a : Rat) / ten ≤ lo ∧ lo ≤ (a' : Rat) / ten) ∧
      (b' : Rat) / ten ≤ hi ∧ hi ≤ (b : Rat) / ten := by
  have hn := (layoutOk_sound h.layout).2
  simp only [everyOk, Bool.and_eq_true] at low high
  obtain ⟨kept, _, above⟩ := h.choice hA best
  obtain ⟨kept', below, _⟩ := h.choice hA worst
  have total : Q.Total := fun s => Classical.byContradiction fun none =>
    none (rest s fun l hs => none ⟨_, Spec.on_kept.1 kept s l hs⟩)
  obtain ⟨lo, hi, r⟩ := ex total
  have r' := (Range.on_iff h.trial total).2 r
  have inside (s l : Nat) (hs : S s l) : s &&& scope L.sel = s := by
    have all : (2 ^ count - 1) &&& scope L.sel = 2 ^ count - 1 := Nat.eq_of_beq_eq_true all
    rw [← Nat.and_two_pow_sub_one_of_lt_two_pow (hS s l hs), Nat.and_assoc, all]
  have opposite := testBit_swap hA.lt
  rw [hn] at opposite
  refine ⟨lo, hi, r, ⟨r.le_iff.2 fun {D} hD => ?_, Rat.le_trans (r'.within kept).1 above⟩,
    Rat.le_trans below (r'.within kept').2, r.ge_iff.2 fun {D} hD => ?_⟩
  · -- the opposite decoder is right exactly if `D` is wrong
    have answer (s l : Nat) (hs : S s l) := (hA.iff hs _).1 (hD s)
    have := gain_sound h.layout h.trial h.single inside h.covers opposite.1 low.1 (D := fun s => 1 - D s)
      fun s l hs => by
        obtain ⟨small, bit⟩ := answer s l hs
        refine ⟨by omega, ?_⟩
        rw [opposite.2 s _ (by omega), Nat.sub_sub_self (Nat.le_of_lt_succ small)]; exact bit
    refine Rat.le_trans (floorAt_sound low.2) (Rat.le_trans this ?_)
    rw [failure_eq]
    exact h.trial.mono fun s l hs => ind_mono fun e same => by
      have := (answer s l hs).1; have := h.single s l hs; omega
  · have := gain_sound h.layout h.trial h.single inside h.covers (hn ▸ hA.lt) high.1 fun s l hs => (hA.iff hs _).1 (hD s)
    refine Rat.le_trans ?_ (ceiling high.2)
    rw [failure_eq, h.trial.not]
    grind

/-! ## Consequences for circuits -/

/-- **No demands.**  The best decoder at all has the error rate `lo`.  Decoders that answer with a bit reach every bound
between `lo` and `1 - lo`, other decoders can always be wrong, and a likeliest answer leads to `lo`. -/
theorem free_ranges {C : Circuit} (hC : C.properOk = true) {a a' b' b : Rat} (h : ∃ lo hi,
    Range C.expect (Spec.bits 1) lo hi ∧ (a ≤ lo ∧ lo ≤ a') ∧ b' ≤ hi ∧ hi ≤ b) :
    ∃ lo, (Range C.expect Spec.anything lo 1 ∧ Range C.expect (Spec.bits 1) lo (1 - lo) ∧
      Range C.expect (Spec.likeliest C.expect) lo lo) ∧ a ≤ lo ∧ lo ≤ a' := by
  have T := C.finite (C.proper_of_properOk hC)
  have single := (properOk_sound hC).2.1
  have small (s l : Nat) (hs : C.Yields s l) : l < 2 ^ 1 := by have := hs.2; rwa [single] at this
  obtain ⟨lo, hi, r, ends, -⟩ := h
  have all := Spec.anything_range T small r
  exact ⟨lo, ⟨all, Spec.bits_high T.toTrial small r ▸ r, Spec.likeliest_range T all⟩, ends⟩

/-- The specification that allows the answers of one decoder only has the error rate of this decoder at both ends. -/
theorem just_ler {C : Circuit} (hC : C.properOk = true) (D : Nat → Nat) :
    Range C.expect (Spec.just C.Yields D) (C.ler D) (C.ler D) :=
  Spec.just_range (C.finite (C.proper_of_properOk hC)).toTrial D

/-- Demands with a number that get weaker as the number grows: a decoder that keeps the one for `m + 1`, but not the one for
`m`, keeps exactly those from `m + 1` on. -/
theorem least_iff {Q : Nat → Spec} {D : Nat → Nat} {m : Nat} (weaker : ∀ {i j}, i ≤ j → (Q i).Refines (Q j))
    (keeps : (Q (m + 1)).Kept D) (leaves : ¬(Q m).Kept D) (i : Nat) : (Q i).Kept D ↔ m + 1 ≤ i :=
  ⟨fun h => Nat.lt_of_not_le fun le => leaves fun s => weaker le s _ (h s), fun le s => weaker le s _ (keeps s)⟩

end Exact

/-! ## Decoders that see a part of the detectors -/

/-- Bit `d` of a syndrome is the parity of the set `d` of results. -/
private theorem parities_shift (m : Nat → Bool) (sets : List (List Nat)) (d : Nat) :
    parities m sets >>> d % 2 = if (sets.getD d []).foldr (fun i b => m i ^^ b) false then 1 else 0 := by
  induction sets generalizing d with
  | nil => simp [parities]
  | cons l sets ih =>
    rw [parities]
    cases d with
    | zero => simp only [Nat.shiftRight_zero, List.getD_cons_zero]; split <;> omega
    | succ d =>
      rw [List.getD_cons_succ, ← ih, Nat.shiftRight_succ_inside]
      congr 2
      split <;> omega

/-- The same noisy circuit with some of its detectors only. -/
def Circuit.only (C : Circuit) (look : List Nat) : Circuit := { C with detectors := look.map (C.detectors.getD · []) }

/-- Its syndromes are what a decoder sees that looks at these detectors only. -/
theorem Circuit.only_expect (C : Circuit) (look : List Nat) (f : Nat → Nat → Rat) :
    (C.only look).expect f = C.expect fun s l => f (select look s) l := by
  have same (m : Nat → Bool) (sets : List (List Nat)) :
      parities m (look.map (sets.getD · [])) = select look (parities m sets) := by
    induction look with
    | nil => rfl
    | cons d look ih =>
      show _ = parities m sets >>> d % 2 + 2 * select look (parities m sets)
      rw [List.map_cons, parities, ih, parities_shift]
  simp only [Circuit.expect, Circuit.only, same]

/-- **Decoders that look at some detectors.**  The interval for the circuit with the detectors `look` also holds for the
whole circuit and all decoders that look at these detectors only and keep the specification. -/
theorem Range.only {C : Circuit} {look : List Nat} {Q : Spec} {lo hi : Rat} (r : Range (C.only look).expect Q lo hi)
    {D : Nat → Nat} (hD : Q.Kept D) :
    lo ≤ C.ler (fun s => D (select look s)) ∧ C.ler (fun s => D (select look s)) ≤ hi := by
  have := r.within hD
  rwa [failure, Circuit.only_expect] at this

end LerProof
