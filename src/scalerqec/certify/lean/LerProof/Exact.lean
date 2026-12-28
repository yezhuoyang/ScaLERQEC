import LerProof.Table
/-!
# Exact logical error rates of small models

If a decoder looks at `n` detectors only and `n` is small, the kernel can compute the joint distribution of these
detectors and the observable as one table with `2^(n+1)` lanes, rounded down.  The detectors may be any list `sel`.  A
decoder is then nothing but a bit table, whatever algorithm produced it, and its logical error rate is a sum over the
table.  The rounding is accounted for: what the table misses is at most one minus its total.
-/
namespace LerProof
open DecoderProof

/-! ## Views -/

/-- The selected detectors of a syndrome: bit `j` of the result is bit `sel[j]` of `s`. -/
noncomputable def select (sel : List Nat) (s : Nat) : Nat :=
  List.rec 0 (fun d _ ih => Nat.add (Nat.mod (Nat.shiftRight s d) 2) (Nat.mul 2 ih)) sel

/-- `select` for compiled code, which does not support recursors. -/
def selectCode : List Nat → Nat → Nat
  | [], _ => 0
  | d :: sel, s => s >>> d % 2 + 2 * selectCode sel s

/-- Both forms of `select` agree. -/
@[csimp] theorem select_code : @select = @selectCode := by
  funext sel s
  induction sel with
  | nil => rfl
  | cons d sel ih => rw [selectCode, ← ih]; rfl

/-- What a decoder that looks at the detectors `sel` sees: these detectors, and the observable as the next bit. -/
def seen (sel : List Nat) (s l : Nat) : Nat := Nat.lor (select sel s) (Nat.shiftLeft (Nat.mod l 2) sel.length)

/-- The mask of the detectors `sel`. -/
def scope : List Nat → Nat
  | [] => 0
  | d :: sel => Nat.lor (Nat.shiftLeft 1 d) (scope sel)

/-- Bits of a selection. -/
theorem testBit_select (sel : List Nat) (s j : Nat) : (select sel s).testBit j = sel[j]?.any s.testBit := by
  induction sel generalizing j with
  | nil => exact Nat.zero_testBit j
  | cons d sel ih =>
    show (s >>> d % 2 + 2 * select sel s).testBit j = _
    cases j with
    | zero => simp [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
    | succ j => rw [Nat.testBit_succ, show (s >>> d % 2 + 2 * select sel s) / 2 = select sel s by omega, ih]; rfl

/-- A selection has one bit for each detector. -/
theorem select_lt (sel : List Nat) (s : Nat) : select sel s < 2 ^ sel.length :=
  Nat.lt_pow_two_of_testBit _ fun j hj => by rw [testBit_select, List.getElem?_eq_none hj]; rfl

/-- Two syndromes look the same if they agree on the selected detectors. -/
theorem select_eq_iff {sel : List Nat} {s t : Nat} :
    select sel s = select sel t ↔ ∀ d ∈ sel, s.testBit d = t.testBit d := by
  constructor
  · intro h d hd
    obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hd
    simpa [testBit_select, hj] using congrArg (Nat.testBit · j) h
  · intro h
    apply Nat.eq_of_testBit_eq; intro j
    rw [testBit_select, testBit_select]
    cases e : sel[j]? with
    | none => rfl
    | some d => exact h d (List.mem_of_getElem? e)

/-- Bits of a scope. -/
theorem testBit_scope {sel : List Nat} {d : Nat} : (scope sel).testBit d = true ↔ d ∈ sel := by
  induction sel with
  | nil => simp [scope]
  | cons c sel ih =>
    show (1 <<< c ||| scope sel).testBit d = true ↔ _
    rw [Nat.testBit_or, Bool.or_eq_true, ih, List.mem_cons, Nat.one_shiftLeft, Nat.testBit_two_pow, decide_eq_true_eq,
      eq_comm]

/-- Detectors out of scope do not matter. -/
theorem select_scope (sel : List Nat) (s : Nat) : select sel (s &&& scope sel) = select sel s :=
  select_eq_iff.2 fun d hd => by rw [Nat.testBit_and, testBit_scope.2 hd, Bool.and_true]

/-- If all detectors are in scope, the selection determines the syndrome. -/
theorem select_inj {sel : List Nat} {s t : Nat} (hs : s &&& scope sel = s) (ht : t &&& scope sel = t)
    (h : select sel s = select sel t) : s = t := by
  rw [← hs, ← ht]
  apply Nat.eq_of_testBit_eq; intro d
  rw [Nat.testBit_and, Nat.testBit_and]
  cases hd : (scope sel).testBit d with
  | false => rw [Bool.and_false, Bool.and_false]
  | true => rw [select_eq_iff.1 h d (testBit_scope.1 hd)]

/-- Bits of a view: the selected detectors, then the observable. -/
theorem testBit_seen (sel : List Nat) (s l j : Nat) :
    (seen sel s l).testBit j = ((select sel s).testBit j || (decide (j = sel.length) && l.testBit 0)) := by
  show (select sel s ||| (l % 2 ^ 1) <<< sel.length).testBit j = _
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_mod_two_pow]
  grind

/-- Flips add up in a selection. -/
theorem select_xor (sel : List Nat) (s t : Nat) : select sel (s ^^^ t) = select sel s ^^^ select sel t := by
  apply Nat.eq_of_testBit_eq; intro j
  simp only [testBit_select, Nat.testBit_xor]; cases sel[j]? <;> simp

/-- Nothing is selected from nothing. -/
theorem select_zero (sel : List Nat) : select sel 0 = 0 := by
  have := select_xor sel 0 0
  rwa [Nat.xor_self, Nat.xor_self] at this

/-- Flips add up in what is seen. -/
theorem seen_xor (sel : List Nat) (s t l o : Nat) : seen sel (s ^^^ t) (l ^^^ o) = seen sel s l ^^^ seen sel t o := by
  apply Nat.eq_of_testBit_eq; intro j
  rw [Nat.testBit_xor, testBit_seen, testBit_seen, testBit_seen, select_xor, Nat.testBit_xor, Nat.testBit_xor]
  by_cases h : j = sel.length
  · have top (s : Nat) : (select sel s).testBit j = false := h ▸ Nat.testBit_lt_two_pow (select_lt sel s)
    rw [top, top]; simp [h]
  · simp [h]

/-- Without flips nothing is seen. -/
theorem seen_zero (sel : List Nat) : seen sel 0 0 = 0 := by
  have := seen_xor sel 0 0 0 0
  rwa [Nat.xor_self, Nat.xor_self] at this

namespace Exact

/-- The detectors that are looked at, their number, lane width, scale of the probabilities, scale of the factors. -/
structure Layout where
  sel : List Nat
  n : Nat
  k : Nat
  s : Nat
  r : Nat

/-- A group of mechanisms that look the same: they flip the listed bits.  `a / 2^r` and `b / 2^r` are lower bounds for
the probabilities that an even and an odd number of them occurs. -/
structure Group where
  count : Nat
  bits : List Nat
  a : Nat
  b : Nat

/-- `P` holds lower bounds, scaled by `2^s`, for the distribution of what the decoder sees, where `E` is the expectation
for the syndrome and the observables. -/
def Covers (L : Layout) (E : (Nat → Nat → Rat) → Rat) (P : Nat) : Prop :=
  P < 2 ^ (L.k * 2 ^ (L.n + 1)) ∧ (∀ x, lane L.k P x ≤ 2 ^ L.s) ∧
    ∀ f : Nat → Rat, (∀ x, 0 ≤ f x) → rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k P x : Rat) / 2 ^ L.s * f x)
      ≤ E fun s l => f (seen L.sel s l)

/-- The same for the mechanisms `ms`. -/
abbrev Under (L : Layout) (den : Nat) (ms : List Mech) (P : Nat) : Prop := Covers L (expect den ms) P

/-- Numerator and denominator of `odds`. -/
def oddsOf (den : Nat) : List Mech → Nat × Nat
  | [] => (0, 1)
  | m :: ms =>
    let o := oddsOf den ms
    (Nat.add (Nat.mul m.p (Nat.sub o.2 o.1)) (Nat.mul (Nat.sub den m.p) o.1), Nat.mul den o.2)

def groupOk (L : Layout) (den : Nat) (g : Group) (ms : List Mech) : Bool :=
  let o := oddsOf den ms
  ms.all (fun m => Nat.ble m.p den && Nat.beq (seen L.sel m.dets m.obs) (Vec.mask g.bits))
    && g.bits.all (fun b => Nat.ble b L.n)
    && Nat.ble (Nat.mul g.b o.2) (Nat.mul o.1 (Nat.pow 2 L.r))
    && Nat.ble (Nat.mul g.a o.2) (Nat.mul (Nat.sub o.2 o.1) (Nat.pow 2 L.r))

/-- The distribution after one more group, rounded down. -/
def blend (L : Layout) (g : Group) (P : Nat) : Nat :=
  Nat.land (Nat.shiftRight (Nat.add (Nat.mul g.a P) (Nat.mul g.b (Vec.perm L.k (L.n + 1) g.bits P))) L.r)
    (rep L.k (Nat.sub (Nat.pow 2 (Nat.sub L.k L.r)) 1) (L.n + 1))

/-- Add the mechanisms `ms`, group by group. -/
def run (L : Layout) (den : Nat) : List Group → List Mech → Nat → Option Nat
  | [], [], P => some P
  | [], _ :: _, _ => none
  | g :: gs, ms, P =>
    cond (groupOk L den g (ms.take g.count)) (run L den gs (ms.drop g.count) (blend L g P)) none

/-- Room for one multiplication in each lane, and the right number of detectors. -/
def layoutOk (L : Layout) : Bool := Nat.blt (Nat.add L.s L.r) L.k && Nat.beq L.sel.length L.n

/-- One stage of the computation: mechanisms `i … i+c-1` take the table `P` to the table `P'`. -/
def stageOk (L : Layout) (M : Dem) (i c : Nat) (gs : List Group) (P P' : Nat) : Bool :=
  match run L M.den gs ((M.mechs.drop i).take c) P with
  | some Q => Nat.beq Q P'
  | none => false

/-! ## What the mechanisms do to a view -/

/-- The order of the mechanisms does not matter. -/
private theorem expect_perm (den : Nat) {l k : List Mech} (h : l.Perm k) (f : Nat → Nat → Rat) :
    expect den l f = expect den k f := by
  induction h generalizing f with
  | nil => rfl
  | cons m _ ih => simp only [expect, ih]
  | swap m m' l => simp only [expect, Nat.xor_assoc, Nat.xor_comm m.dets, Nat.xor_comm m.obs]; grind
  | trans _ _ h₁ h₂ => exact (h₁ f).trans (h₂ f)

/-- Mechanisms that look the same act like one mechanism that occurs with their odds. -/
private theorem expect_same (den : Nat) {sel : List Nat} {d : Nat} {ms : List Mech}
    (h : ∀ m ∈ ms, seen sel m.dets m.obs = d) (l : List Mech) (f : Nat → Rat) :
    expect den (ms ++ l) (fun s o => f (seen sel s o)) =
      (1 - odds den ms) * expect den l (fun s o => f (seen sel s o))
        + odds den ms * expect den l fun s o => f (seen sel s o ^^^ d) := by
  induction ms generalizing f with
  | nil => simp only [List.nil_append, odds]; grind
  | cons m ms ih =>
    have ih := ih fun k hk => h k (by simp [hk])
    simp only [List.cons_append, expect, seen_xor, h m (by simp), odds]
    rw [ih f, ih fun x => f (x ^^^ d)]
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    clear ih h; grind

/-- `oddsOf` is `odds` as a fraction. -/
private theorem oddsOf_eq {den : Nat} (h0 : 0 < den) {ms : List Mech} (h : ∀ m ∈ ms, m.p ≤ den) :
    0 < (oddsOf den ms).2 ∧ (oddsOf den ms).1 ≤ (oddsOf den ms).2 ∧
      odds den ms * (oddsOf den ms).2 = (oddsOf den ms).1 := by
  induction ms with
  | nil => simp [oddsOf, odds]
  | cons m ms ih =>
    obtain ⟨pos, le, eq⟩ := ih fun k hk => h k (by simp [hk])
    have hm := h m (by simp)
    simp only [oddsOf, odds, Nat.add_eq, Nat.mul_eq, Nat.sub_eq]
    clear ih h
    generalize oddsOf den ms = o, odds den ms = c at *
    obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le hm
    obtain ⟨e, he⟩ := Nat.exists_eq_add_of_le le
    have hd : ((m.p + q : Nat) : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt h0
    rw [he, Nat.add_sub_cancel_left, Nat.add_sub_cancel_left]
    rw [he] at eq
    refine ⟨Nat.mul_pos h0 (he ▸ pos), ?_, ?_⟩
    · rw [Nat.add_mul]
      exact Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.le_add_left _ _)) (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))
    · simp only [Rat.natCast_add, Rat.natCast_mul] at *
      grind

/-- What `groupOk` says. -/
private theorem groupOk_sound {L : Layout} {den : Nat} (h0 : 0 < den) {g : Group} {ms : List Mech}
    (h : groupOk L den g ms = true) :
    (∀ m ∈ ms, m.p ≤ den) ∧ (∀ m ∈ ms, seen L.sel m.dets m.obs = Vec.mask g.bits) ∧ (∀ b ∈ g.bits, b < L.n + 1) ∧
      (g.a : Rat) ≤ (1 - odds den ms) * 2 ^ L.r ∧ (g.b : Rat) ≤ odds den ms * 2 ^ L.r := by
  simp only [groupOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨hm, hb⟩, h₁⟩, h₂⟩ := h
  have hp : ∀ m ∈ ms, m.p ≤ den := fun m h => (hm m h).1
  obtain ⟨pos, le, eq⟩ := oddsOf_eq h0 hp
  have pos : (0 : Rat) < (oddsOf den ms).2 := Rat.natCast_pos.2 pos
  obtain ⟨e, he⟩ := Nat.exists_eq_add_of_le le
  rw [Nat.sub_eq, show (oddsOf den ms).2 - (oddsOf den ms).1 = e by omega] at h₂
  have he : ((oddsOf den ms).2 : Rat) = (oddsOf den ms).1 + e := by exact_mod_cast he
  have h₁ : (g.b : Rat) * (oddsOf den ms).2 ≤ (oddsOf den ms).1 * 2 ^ L.r := by exact_mod_cast h₁
  have h₂ : (g.a : Rat) * (oddsOf den ms).2 ≤ e * 2 ^ L.r := by exact_mod_cast h₂
  refine ⟨hp, fun m h => (hm m h).2, fun b h => Nat.lt_succ_of_le (hb b h), ?_, ?_⟩
  · refine Rat.le_of_mul_le_mul_right ?_ pos
    rwa [show (1 - odds den ms) * 2 ^ L.r * (oddsOf den ms).2 = e * 2 ^ L.r by grind]
  · refine Rat.le_of_mul_le_mul_right ?_ pos
    rwa [show odds den ms * 2 ^ L.r * (oddsOf den ms).2 = (oddsOf den ms).1 * 2 ^ L.r by grind]

/-! ## One group -/

/-- A row of `n` lanes is a number with `n` lanes. -/
theorem fill_lt {k c : Nat} (hk : 0 < k) (h : c < 2 ^ k) (n : Nat) : fill k c n < 2 ^ (k * n) := by
  rw [← fill_mod hk h (Nat.le_refl n)]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-- Bits below `n` make a mask below `2^n`. -/
theorem mask_lt {n : Nat} {bs : List Nat} (h : ∀ b ∈ bs, b < n) : Vec.mask bs < 2 ^ n := by
  induction bs with
  | nil => exact Nat.two_pow_pos n
  | cons b bs ih =>
    exact Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by decide) (h b (by simp))) (ih fun c hc => h c (by simp [hc]))

/-- Lanes of a weighted sum, if there is room for it. -/
private theorem lane_mix {k a b c P Q : Nat} (hP : ∀ j, lane k P j ≤ c) (hQ : ∀ j, lane k Q j ≤ c)
    (h : (a + b) * c < 2 ^ k) (j : Nat) :
    lane k (a * P + b * Q) j = a * lane k P j + b * lane k Q j ∧ a * lane k P j + b * lane k Q j ≤ (a + b) * c := by
  have le (i : Nat) : a * lane k P i + b * lane k Q i ≤ (a + b) * c := by
    rw [Nat.add_mul]; exact Nat.add_le_add (Nat.mul_le_mul_left a (hP i)) (Nat.mul_le_mul_left b (hQ i))
  have room (i : Nat) := Nat.lt_of_le_of_lt (le i) h
  have l₁ := lane_mul fun i => Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (room i)
  have l₂ := lane_mul fun i => Nat.lt_of_le_of_lt (Nat.le_add_left _ _) (room i)
  exact ⟨by rw [lane_add fun i => by rw [l₁, l₂]; exact room i, l₁, l₂], le j⟩

/-- Lanes of a table that was shifted right, when a mask removes what came in from the next lane. -/
theorem lane_shift_mask {k r : Nat} (hr : r ≤ k) (N x j : Nat) :
    lane k (x >>> r &&& fill k (2 ^ (k - r) - 1) N) j = if j < N then lane k x j / 2 ^ r else 0 := by
  have := Nat.pow_le_pow_right Nat.zero_lt_two (Nat.sub_le k r)
  have := Nat.two_pow_pos (k - r)
  rw [lane_and, lane_fill (by omega)]
  split
  · apply Nat.eq_of_testBit_eq; intro i
    rw [← Nat.shiftRight_eq_div_pow, Nat.testBit_and, Nat.testBit_two_pow_sub_one, Nat.testBit_shiftRight,
      testBit_lane, testBit_lane, Nat.testBit_shiftRight, Nat.add_left_comm r]
    by_cases hi : r + i < k
    · simp [hi, show i < k by omega, show i < k - r by omega]
    · simp [hi, show ¬ i < k - r by omega]
  · exact Nat.and_zero _

/-- The new table, lane by lane. -/
private theorem lane_blend {L : Layout} (hL : L.s + L.r < L.k) {g : Group} (hb : ∀ b ∈ g.bits, b < L.n + 1)
    (hg : g.a + g.b ≤ 2 ^ L.r) {P : Nat} (hP : P < 2 ^ (L.k * 2 ^ (L.n + 1))) (hs : ∀ x, lane L.k P x ≤ 2 ^ L.s) :
    blend L g P < 2 ^ (L.k * 2 ^ (L.n + 1)) ∧ (∀ x, lane L.k (blend L g P) x ≤ 2 ^ L.s) ∧
      ∀ x < 2 ^ (L.n + 1), lane L.k (blend L g P) x =
        (g.a * lane L.k P x + g.b * lane L.k P (x ^^^ Vec.mask g.bits)) / 2 ^ L.r := by
  have hk : 0 < L.k := by omega
  obtain ⟨hQ, lQ⟩ := Vec.lane_perm hk hb hP
  generalize hq : Vec.perm L.k (L.n + 1) g.bits P = Q at hQ lQ
  have e : blend L g P = (g.a * P + g.b * Q) >>> L.r &&& fill L.k (2 ^ (L.k - L.r) - 1) (2 ^ (L.n + 1)) := by
    rw [← rep_eq, ← hq]; rfl
  have hQs (x : Nat) : lane L.k Q x ≤ 2 ^ L.s := by
    by_cases hx : x < 2 ^ (L.n + 1)
    · rw [lQ x hx]; exact hs _
    · rw [lane_eq_zero hQ (Nat.le_of_not_lt hx)]; exact Nat.zero_le _
  have room : (g.a + g.b) * 2 ^ L.s ≤ 2 ^ L.r * 2 ^ L.s := Nat.mul_le_mul_right _ hg
  have fit : 2 ^ L.r * 2 ^ L.s < 2 ^ L.k := by
    rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by decide) (by omega)
  have mix := lane_mix hs hQs (Nat.lt_of_le_of_lt room fit)
  have lanes (x : Nat) : lane L.k (blend L g P) x =
      if x < 2 ^ (L.n + 1) then (g.a * lane L.k P x + g.b * lane L.k Q x) / 2 ^ L.r else 0 := by
    rw [e, lane_shift_mask (by omega), (mix x).1]
  refine ⟨?_, fun x => ?_, fun x hx => by rw [lanes, if_pos hx, lQ x hx]⟩
  · have := Nat.pow_le_pow_right Nat.zero_lt_two (Nat.sub_le L.k L.r)
    have := Nat.two_pow_pos L.k
    rw [e]; exact Nat.and_lt_two_pow _ (fill_lt hk (by omega) _)
  · rw [lanes]
    split
    · exact Nat.div_le_of_le_mul (Nat.le_trans (mix x).2 room)
    · exact Nat.zero_le _

/-- One unit in the last place is positive. -/
private theorem ulp_pos (s : Nat) : (0 : Rat) < (2 ^ s)⁻¹ := Rat.inv_pos.2 (Rat.pow_pos (by decide))

/-- The step for one entry: rounding down only loses probability. -/
private theorem round_le {a b x y r s : Nat} {q : Rat} (ha : (a : Rat) ≤ (1 - q) * 2 ^ r) (hb : (b : Rat) ≤ q * 2 ^ r) :
    (((a * x + b * y) / 2 ^ r : Nat) : Rat) / 2 ^ s ≤ (1 - q) * ((x : Rat) / 2 ^ s) + q * ((y : Rat) / 2 ^ s) := by
  have h := Nat.div_mul_le_self (a * x + b * y) (2 ^ r)
  generalize (a * x + b * y) / 2 ^ r = z at *
  have h : (z : Rat) * 2 ^ r ≤ a * x + b * y := by exact_mod_cast h
  have h₁ : (a : Rat) * x ≤ (1 - q) * 2 ^ r * x := Rat.mul_le_mul_of_nonneg_right ha Rat.natCast_nonneg
  have h₂ : (b : Rat) * y ≤ q * 2 ^ r * y := Rat.mul_le_mul_of_nonneg_right hb Rat.natCast_nonneg
  have h₃ : (z : Rat) ≤ (1 - q) * x + q * y :=
    Rat.le_of_mul_le_mul_right (c := 2 ^ r) (by grind) (Rat.pow_pos (by decide))
  have := Rat.mul_le_mul_of_nonneg_right h₃ (Rat.le_of_lt (ulp_pos s))
  simp only [Rat.div_def]; grind

/-- The step for all entries: exchanging entries of the table amounts to exchanging values of `f`. -/
private theorem rsum_mix {n d : Nat} (hd : d < 2 ^ n) {q : Rat} {V W f : Nat → Rat} (hW : ∀ x, 0 ≤ W x)
    (hf : ∀ x, 0 ≤ f x) (h : ∀ x < 2 ^ n, V x ≤ (1 - q) * W x + q * W (x ^^^ d)) :
    rsum (List.range (2 ^ n)) (fun x => V x * f x) ≤ (1 - q) * rsum (List.range (2 ^ n)) (fun x => W x * f x)
      + q * rsum (List.range (2 ^ n)) fun x => W x * f (x ^^^ d) := by
  have move := Vec.rsum_xor hd (f := fun x => W x * f (x ^^^ d)) fun x => Rat.mul_nonneg (hW x) (hf _)
  simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at move
  rw [← move, ← rsum_mul, ← rsum_mul, ← rsum_add]
  refine rsum_le fun x hx => ?_
  have := Rat.mul_le_mul_of_nonneg_right (h x (List.mem_range.1 hx)) (hf x)
  grind

/-- One more group of mechanisms: they act like one mechanism that occurs with their odds. -/
private theorem Under.group {L : Layout} (hL : L.s + L.r < L.k) {den : Nat} (h0 : 0 < den) {l ms : List Mech}
    {g : Group} {P : Nat} (h : Under L den l P) (hg : groupOk L den g ms = true) :
    Under L den (l ++ ms) (blend L g P) := by
  obtain ⟨hP, hs, hf⟩ := h
  obtain ⟨hp, hm, bits, ha, hb⟩ := groupOk_sound h0 hg
  obtain ⟨o₀, o₁, _⟩ := odds_le den h0 hp
  have hab : g.a + g.b ≤ 2 ^ L.r := by
    have : (g.a : Rat) + g.b ≤ 2 ^ L.r := by grind
    exact_mod_cast this
  obtain ⟨hQ, le, lQ⟩ := lane_blend hL bits hab hP hs
  refine ⟨hQ, le, fun f f0 => ?_⟩
  rw [expect_perm den List.perm_append_comm, expect_same den hm]
  have h₁ := Rat.mul_le_mul_of_nonneg_left (hf f f0) (c := 1 - odds den ms) (by grind)
  have h₂ := Rat.mul_le_mul_of_nonneg_left (hf (fun x => f (x ^^^ Vec.mask g.bits)) fun _ => f0 _) o₀
  refine Rat.le_trans (rsum_mix (mask_lt bits) (fun x => ?_) f0 fun x hx => ?_)
    (Rat.le_trans (Rat.add_le_add_left.2 h₂) (Rat.add_le_add_right.2 h₁))
  · exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (ulp_pos L.s))
  · rw [lQ x hx]; exact round_le ha hb

/-! ## The computation -/

/-- What `layoutOk` says. -/
theorem layoutOk_sound {L : Layout} (h : layoutOk L = true) : L.s + L.r < L.k ∧ L.sel.length = L.n := by
  simpa only [layoutOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, Nat.add_eq] using h

/-- Without mechanisms the decoder sees nothing. -/
theorem Under.start (L : Layout) (hL : layoutOk L = true) (den : Nat) : Under L den [] (2 ^ L.s) := by
  have hL := (layoutOk_sound hL).1
  have lanes (x : Nat) : lane L.k (2 ^ L.s) x = if x = 0 then 2 ^ L.s else 0 := by
    simpa using lane_single (Nat.pow_lt_pow_right (by decide) (by omega) : 2 ^ L.s < 2 ^ L.k) 0 x
  have pos := Nat.two_pow_pos (L.n + 1)
  refine ⟨?_, fun x => ?_, fun f _ => ?_⟩
  · exact Nat.pow_lt_pow_right (by decide) (Nat.lt_of_lt_of_le (by omega) (Nat.le_mul_of_pos_right _ pos))
  · rw [lanes]; split
    · exact Nat.le_refl _
    · exact Nat.zero_le _
  · have one : ((2 ^ L.s : Nat) : Rat) / 2 ^ L.s = 1 := by
      rw [Rat.natCast_pow, Rat.div_def]; exact Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.pow_pos (by decide)))
    have rest (x : Nat) : (lane L.k (2 ^ L.s) (x + 1) : Rat) / 2 ^ L.s * f (x + 1) = 0 := by
      rw [lanes, if_neg x.succ_ne_zero]; simp [Rat.div_def, Rat.zero_mul]
    obtain ⟨m, hm⟩ : ∃ m, 2 ^ (L.n + 1) = m + 1 := ⟨2 ^ (L.n + 1) - 1, by omega⟩
    rw [hm, List.range_succ_eq_map, rsum_cons, rsum_map, rsum_congr fun x _ => rest x, rsum_zero, lanes, if_pos rfl,
      one, expect, seen_zero, Rat.one_mul, Rat.add_zero]
    exact Rat.le_refl

/-- All groups of a stage. -/
private theorem Under.run {L : Layout} (hL : L.s + L.r < L.k) {den : Nat} (h0 : 0 < den) {gs : List Group}
    {l ms : List Mech} {P Q : Nat} (h : Under L den l P) (hr : run L den gs ms P = some Q) :
    Under L den (l ++ ms) Q := by
  induction gs generalizing l ms P with
  | nil =>
    cases ms with
    | nil => cases hr; rwa [List.append_nil]
    | cons => cases hr
  | cons g gs ih =>
    rw [Exact.run, Bool.cond_eq_ite] at hr
    split at hr
    · rename_i hg
      have := ih (h.group hL h0 hg) hr
      rwa [List.append_assoc, List.take_append_drop] at this
    · cases hr

/-- A checked stage takes a table for the mechanisms before it to a table that includes its own. -/
theorem Under.stage {L : Layout} (hL : layoutOk L = true) {M : Dem} (hM : 0 < M.den) {i c : Nat} {gs : List Group}
    {P P' : Nat} (h : Under L M.den (M.mechs.take i) P) (hs : stageOk L M i c gs P P' = true) :
    Under L M.den (M.mechs.take (i + c)) P' := by
  rw [stageOk] at hs
  split at hs
  · rename_i hr
    rw [List.take_add, ← Nat.eq_of_beq_eq_true hs]; exact h.run (layoutOk_sound hL).1 hM hr
  · cases hs

end Exact
end LerProof
