import ScalerProb.Engine
import ScalerProb.Sweep

/-!
# An example

A sampler with one stage of every kind, a sampler for long shots, an event sampler, a step of the ladder, and a noisy circuit
with its fault table and its sampler, to which the main theorem applies. So the structures that describe the objects of the
program do not ask for anything impossible, and the theorems about them are not about nothing.
-/

namespace ScalerProb.Example

open Finset ScalerCore
open scoped ENNReal NNReal

/-- Outcome 0 with probability 1/4, outcome 1 with probability 3/4. -/
def quarter : Alias where
  k := 1
  slots := #[0x8000000000000001, 1]
  shift := 63
  lo := 0
  one_le := le_rfl
  le_max := by decide
  size := rfl
  shift_eq := rfl
  no_wrap := by decide

theorem weight_quarter (c : ℕ) : weight quarter.slots c = if c = 0 then 2 ^ 39 else if c = 1 then 3 * 2 ^ 39 else 0 := by
  have h0 : threshold (quarter.slots.getD 0 0) = 2 ^ 39 := by decide
  have h1 : aliasOf (quarter.slots.getD 0 0) = 1 := by decide
  have h2 : threshold (quarter.slots.getD 1 0) = 0 := by decide
  have h3 : aliasOf (quarter.slots.getD 1 0) = 1 := by decide
  rw [weight, show quarter.slots.size = 2 from rfl, sum_range_succ, sum_range_one, h0, h1, h2, h3]
  rcases c with _ | _ | c <;> simp

/-- Two columns, which flip the bits 0 and 1, with the rates 1 and 3, and the null column. -/
def columns : Model.Columns := ⟨1, #[0, 0, 0], #[1, 2, 0]⟩

theorem packed : Packed columns 3 1 where
  has c hc := by interval_cases c <;> exact ⟨by decide, by decide⟩
  fits w hw := by simp only [columns, List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false, or_self] at hw; subst hw; decide
  word_size := by decide
  mask_size := by decide
  words_lt := by decide

theorem drawn (c : ℕ) (h : weight quarter.slots c ≠ 0) : ∃ h : c < 2, (![1, 3] : Fin 2 → ℝ≥0) ⟨c, h⟩ ≠ 0 := by
  rw [weight_quarter] at h
  have hc : c < 2 := by
    by_contra hc
    exact h (by rw [if_neg (by omega), if_neg (by omega)])
  exact ⟨hc, by interval_cases c <;> simp⟩

theorem some_rate : ∑ c, (![1, 3] : Fin 2 → ℝ≥0) c ≠ 0 := by rw [Fin.sum_univ_two]; simp

noncomputable def block : Block 1 1 where
  count := quarter
  event := quarter
  columns := columns
  size := 2
  rate := ![1, 3]
  event_lo := rfl
  bits := by decide
  packed := { packed with has := fun c hc => packed.has c (by omega) }
  drawn := drawn
  some_rate := some_rate

/-- The two columns exclude each other. The last entry of `group` is for the null column. -/
noncomputable def table (group : Array UInt64) (h : group = #[1, 1] ∨ group = #[1, 1, 0]) : EventTable 1 where
  event := quarter
  columns := columns
  size := 2
  rate := ![1, 3]
  group := group
  groups := 1
  event_lo := rfl
  packed := packed
  null j := by simp [Model.Columns.flips, columns]
  size_lt := by decide
  size_le := by rcases h with rfl | rfl <;> decide
  group_size := by rcases h with rfl | rfl <;> decide
  group_le c := by rcases h with rfl | rfl <;> rcases c with _ | _ | _ | c <;> simp
  groups_lt := by decide
  drawn := drawn
  some_rate := some_rate

noncomputable def grouped : Grouped 1 where
  toEventTable := table #[1, 1] (.inl rfl)
  count := quarter
  group_eq := rfl
  some_group := one_ne_zero
  count_small := by decide

/-- Two outcomes of probability 1/2. -/
def half : Alias where
  k := 1
  slots := #[0, 1]
  shift := 63
  lo := 0
  one_le := le_rfl
  le_max := by decide
  size := rfl
  shift_eq := rfl
  no_wrap := by decide

/-- One coin, which flips bit 2. -/
def coins : Coins 1 where
  table := half
  columns := ⟨1, #[0, 0], #[0, 4]⟩
  coin _ j := j == 2
  table_lo := rfl
  equal c := by
    have h0 : threshold (half.slots.getD 0 0) = 0 := by decide
    have h1 : aliasOf (half.slots.getD 0 0) = 0 := by decide
    have h2 : threshold (half.slots.getD 1 0) = 0 := by decide
    have h3 : aliasOf (half.slots.getD 1 0) = 1 := by decide
    rw [weight, show half.slots.size = 2 from rfl, show half.k = 1 from rfl, sum_range_succ, sum_range_one, h0, h1, h2, h3]
    rcases c with _ | _ | c <;> simp
  packed := {
    has := fun c hc => by
      have hc : c < 2 := hc
      interval_cases c <;> exact ⟨by decide, by decide⟩
    fits := fun w hw => by simp only [List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false, or_self] at hw; subst hw; decide
    word_size := by decide
    mask_size := by decide
    words_lt := by decide }
  subset c hc j := by
    have hc : c < 2 := hc
    apply sgn_injective
    rw [sgn_xorAll]
    show _ = ∏ i : Fin 1, sgn (c.testBit i && j == 2)
    rw [Fin.prod_univ_one]
    congr 1
    interval_cases c
    · simp [Model.Columns.flips]
    · simp only [Model.Columns.flips]
      rw [Bool.eq_iff_iff]
      simp [show ∀ b, Nat.testBit 4 b = decide (2 = b) from fun b => Nat.testBit_two_pow (n := 2)]
      omega

/-- The coin, and bit 3, which is always flipped. -/
def background : Background 1 := ⟨[coins], #[8]⟩

noncomputable def sampler : Sampler 1 1 := [.block block, .grouped grouped, .background background]

noncomputable def eventSampler : EventSampler 1 where
  toEventTable := table #[1, 1, 0] (.inr rfl)
  background := background
  group_eq := rfl

/-- The code theorem applies to it: whatever the state of the generator, a chunk runs to its end. -/
example (st : Array UInt64) (hst : st.size = 4) : ∃ t, sampler.chunk st ⟨#[], #[], #[], #[], #[], 0⟩ = some t :=
  let ⟨t, ht, _⟩ := chunk_code (D := 4) sampler (by decide) (by decide) (by decide) le_rfl hst 0 (by simp)
    (by simp [sampler])
  ⟨t, ht⟩

/-- Two columns that touch two words each. -/
def pair (a b c d : UInt64) : Model.Columns := ⟨2, #[a, b, c, d], #[1, 1, 2, 1]⟩

/-- A block of a long sampler with four words per shot and three words in the window. -/
noncomputable def longBlock (columns stored : Model.Columns) (h : Packed columns 2 4) (h' : Packed stored 2 3) :
    LongBlock 1 4 3 where
  count := quarter
  event := quarter
  columns := columns
  size := 2
  rate := ![1, 3]
  event_lo := rfl
  bits := by decide
  packed := h
  drawn := drawn
  some_rate := some_rate
  stored := stored
  stored_packed := h'

theorem packed_pair {a b c d : UInt64} {n : ℕ} (h : (a.toNat < n ∧ b.toNat < n) ∧ c.toNat < n ∧ d.toNat < n) (hn : n < 2 ^ 32) :
    Packed (pair a b c d) 2 n where
  has c hc := by interval_cases c <;> exact ⟨by simp [pair], by simp [pair]⟩
  fits w hw := by
    simp only [pair, List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false] at hw
    obtain rfl | rfl | rfl | rfl := hw
    exacts [h.1.1, h.1.2, h.2.1, h.2.2]
  word_size := by simp [pair]
  mask_size := by simp [pair]
  words_lt := hn

/-- Three words of detectors and one of observables. The columns of each of the three steps flip bits in the first word of the
step and in the next one, or in the observables. The first two steps have the same tables. -/
noncomputable def longSampler : LongSampler 1 where
  body := 3
  tail := 1
  step := 1
  width := 2
  steps := [[longBlock (pair 0 1 0 3) (pair 0 1 0 2) (packed_pair (by decide) (by decide)) (packed_pair (by decide) (by decide))],
    [longBlock (pair 1 2 1 3) (pair 0 1 0 2) (packed_pair (by decide) (by decide)) (packed_pair (by decide) (by decide))],
    [longBlock (pair 2 3 2 3) (pair 0 2 0 2) (packed_pair (by decide) (by decide)) (packed_pair (by decide) (by decide))]]
  step_le := by decide
  starts t ht := by have : t < 3 := ht; omega
  ends := by decide
  some_step := by simp
  moved t ht b hb := by
    have : t < 3 := ht
    interval_cases t <;> obtain rfl := List.mem_singleton.1 hb <;> refine ⟨rfl, rfl, fun c hc i hi => ?_⟩ <;>
      (have hc : c < 2 := hc; have hi : i < 2 := hi; interval_cases c <;> interval_cases i <;> exact .inr (by decide))

example (st out : Array UInt64) (hst : st.size = 4) (hout : out.size = 2 ^ 1 * 4) : ∃ rows, longSampler.chunk st out = some rows :=
  let ⟨rows, h, _⟩ := longSampler.chunk_code (D := 193) (by decide) (by decide) (by decide) le_rfl hst hout
  ⟨rows, h⟩

/-- A step of an island of `N` lists to a shorter length, with independent children, weights that are functions of the children,
and new lists that are picked independently of each other. -/
noncomputable def step {β γ : Type*} {N C : ℕ} [NeZero N] [NeZero C] (x : Fin N → γ) (D : γ → PMF β) (m : β → ℕ) :
    Step x C D fun y => m y where
  children := indep fun j => D (x j.1)
  weigh y := PMF.pure fun j => m (y j)
  pick v := if h : ∑ k, v k = 0 then PMF.pure fun _ => 0 else
    indep fun _ => PMF.ofFintype (fun j => v j * ((∑ k, v k : ℕ) : ℝ≥0∞)⁻¹) (by
      rw [← sum_mul, ← Nat.cast_sum, ENNReal.mul_inv_cancel (by exact_mod_cast h) (ENNReal.natCast_ne_top _)])
  children_law i c := indep_marginal _ (i, c)
  weigh_mean y j := by
    rw [expect, tsum_eq_single (fun j => m (y j)) fun v hv => by simp [hv]]
    simp
  pick_mean v j := by
    split_ifs with h
    · rw [h, Nat.cast_zero, mul_zero, sum_eq_zero_iff.1 h j (mem_univ j), Nat.cast_zero, mul_zero]
    · simp only [indep_marginal, PMF.ofFintype_apply, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [mul_assoc, mul_assoc, ENNReal.inv_mul_cancel (by exact_mod_cast h) (ENNReal.natCast_ne_top _), mul_one]

/-! ### A noisy circuit -/

section Circuit

open ScalerCore.Clifford

/-- `R 0`, `DEPOLARIZE1(p) 0`, `M 0`, `DETECTOR rec[-1]`. The channel applies an X error, a Z error, or both (that is Y). -/
def noisy : List Op := [.reset ⟨0, false, true⟩, .error [⟨0, true, false⟩], .error [⟨0, false, true⟩],
  .measure false [⟨0, false, true⟩], .detector [1]]

/-- The faults 0 and 1 of the circuit are the basis errors of its only channel. -/
def place : Fin (faults noisy) ≃ (Unit ⊕ Fin 0) × Fin 2 where
  toFun f := (.inl (), f)
  invFun a := a.2
  left_inv _ := rfl
  right_inv | (.inl _, _) => rfl

/-- X flips the detector, Z does not, so the errors in `b` flip it if X is one of them. -/
theorem flips_noisy (b : Fin 2 → Bool) (i : Fin 1) : (xorAll fun k => b k && symptoms noisy k i) = b 0 := by
  have h : ∀ (k : Fin 2) (i : Fin 1), symptoms noisy k i = decide (k = 0) := fun k i => by
    fin_cases k <;> fin_cases i <;> decide +kernel
  refine Eq.trans (congrArg xorAll (funext fun k => by rw [h k i])) ?_
  revert b
  decide

/-- Its fault table has one column, which stands for X and for Y, with the sum of their rates. -/
def noisyTable (rate : ℝ≥0) : FaultTable 1 0 (Fin 1) := ⟨![2 * rate], ![0], fun _ _ => true⟩

/-- `circuit_law` applies to it. -/
theorem describes {p : ℝ} (hp : p < 3 / 4) (P : PMF (Fin 2 → Bool)) (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = p / 3)
    (rate : ℝ≥0) (hrate : (rate : ℝ) = -(1 / 4) * Real.log (1 - 4 * p / 3)) {o : ℕ → Bool} (ho : Possible 1 (ideal noisy) o) :
    Describes (K := 0) (noisyTable rate) Fin.elim0 (fun _ => false) id o 1 noisy (faultLaw place fun _ => P) := by
  intro y
  have one : ∀ s : Fin 1 → Bool, s ≠ (fun _ => false) → s = fun _ => true := by decide
  refine circuit_law (cert := (ideal noisy).map .op) (by decide +kernel) rfl (by decide +kernel) ho
    (rate := fun _ s => if s 0 then 2 * rate else 0) (channelCoin := fun _ => (Fin.elim0 : Fin 0 → Fin 1 → Bool))
    (always := fun _ _ => false) ⟨fun _ => ?_, fun s hs => ?_, fun g => g.elim0⟩ _
    (coins_span _ _ (fun k => k.elim0) fun k => k.elim (fun k => k.elim0) fun a => a.2.elim0) _ (by simp [xorAll]) y
  · have h := channel_symptoms P _ (depolarize1 hp P hP rate hrate) fun k (i : Fin 1) => symptoms noisy k i
    simp only [flips_noisy] at h
    refine Eq.trans (congrArg P.map (funext fun x => funext fun i => flips_noisy x i)) (h.trans ?_)
    refine (noise_merge _ _ (fun s : Fin 1 → Bool => if s 0 then 2 * rate else 0) (fun s => s) fun s hs => ?_).trans
      (char_injective fun a => by simp [char_conv, char_coins, char_pure])
    rw [one s hs, sum_const, show #{b : Fin 2 → Bool | (fun _ : Fin 1 => b 0) = fun _ => true} = 2 by decide]
    simp [filter_eq']
  · rw [one s hs]; simp [FaultTable.total, FaultTable.at, noisyTable]

/-- An alias table with the only outcome 0. -/
def only : Alias where
  k := 1
  slots := #[0, 0]
  shift := 63
  lo := 0
  one_le := le_rfl
  le_max := by decide
  size := rfl
  shift_eq := rfl
  no_wrap := by decide

/-- The block of `Sampler` with the only column, for chunks of two shots. The table for the number of events is any table. -/
noncomputable def noisyBlock (rate : ℝ≥0) (h : rate ≠ 0) : Block 1 1 where
  count := quarter
  event := only
  columns := ⟨1, #[0, 0], #[1, 0]⟩
  size := 1
  rate := ![2 * rate]
  event_lo := rfl
  bits := by decide
  packed := {
    has := fun c hc => by interval_cases c; exact ⟨by decide, by decide⟩
    fits := fun w hw => by simp only [List.mem_toArray, List.mem_cons, List.not_mem_nil, or_false, or_self] at hw; subst hw; decide
    word_size := by decide
    mask_size := by decide
    words_lt := by decide }
  drawn c hc := by
    have h0 : threshold (only.slots.getD 0 0) = 0 := by decide
    have h1 : aliasOf (only.slots.getD 0 0) = 0 := by decide
    have h2 : threshold (only.slots.getD 1 0) = 0 := by decide
    have h3 : aliasOf (only.slots.getD 1 0) = 0 := by decide
    rw [weight, show only.slots.size = 2 from rfl, sum_range_succ, sum_range_one, h0, h1, h2, h3] at hc
    rcases c with _ | c
    · exact ⟨by decide, by simpa using h⟩
    · simp at hc
  some_rate := by simpa using h

/-- `Sampler.noise_eq` applies to it. -/
theorem stages (rate : ℝ≥0) (h : rate ≠ 0) :
    Sampler.noise 1 [.block (noisyBlock rate h), .background ⟨[], #[]⟩] =
      (noisyTable rate).shot (K := 0) Fin.elim0 fun _ => false :=
  Sampler.noise_eq (noisyTable rate) Fin.elim0 (fun _ => false) [noisyBlock rate h] none ⟨[], #[]⟩
    (fun s hs => by
      have one : ∀ s : Fin 1 → Bool, s ≠ (fun _ => false) → s = fun _ => true := by decide
      have flips : (noisyBlock rate h).symptoms 1 = fun _ _ => true := by
        funext c j; fin_cases c; fin_cases j
        exact (by decide : Model.Columns.flips ⟨1, #[0, 0], #[1, 0]⟩ 0 0 = true)
      rw [one s hs]; simp [Block.total, flips, FaultTable.total, noisyTable]; exact Fin.sum_univ_one ![2 * rate])
    (by simp [noisyTable]) ⟨fun p => p.1.elim0, fun k => k.elim0⟩ (by simp [Model.bit])

/-- **The main theorem** applies to it: from Born's rule for `DEPOLARIZE1(p)` on a qubit to the rows that the printed code computes
in `N` chunks. (`Describes.exists_law` gives `Q`.) -/
example {p : ℝ} (hp : p < 3 / 4) (P : PMF (Fin 2 → Bool)) (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = p / 3)
    (rate : ℝ≥0) (hrate : (rate : ℝ) = -(1 / 4) * Real.log (1 - 4 * p / 3)) (h : rate ≠ 0) {o : ℕ → Bool}
    (ho : Possible 1 (ideal noisy) o) {Q : PMF (Fin 1 → Bool)}
    (hQ : ∀ y, (Q y).toReal = quantum 1 1 noisy (faultLaw place fun _ => P) y) (N : ℕ) :=
  Sampler.quantum_to_code (N := N) (describes hp P hP rate hrate ho) hQ _ (stages rate h) (by decide) (by decide) (by decide)
    le_rfl (fun _ => ⟨#[], #[], #[], #[], #[], 0⟩) (by simp) (fun _ => by norm_num)

end Circuit

end ScalerProb.Example
