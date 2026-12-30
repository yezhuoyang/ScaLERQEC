import LerProof.EveryTable
/-!
# What the program for all arcs has shown

`Plan.run` is a computation with large numbers.  `run_facts` says what its answer `true` means for the digits, and `run_ring` what it means for the arcs: there is a function
`H k m` that is enough for one more error (`tours_le`), and the arcs whose first error is not closer than `ρ` are the digits of one number.
-/
namespace LerProof.Memory
open DecoderProof
namespace Plan

variable {P : Plan} {W : Weights} {D : Nat} {fees : List Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- However `X` is found, it is some number. -/
theorem search_some (b n s win soft tail more K B : Nat) : ∃ Z, ∀ k, P.search (b := b) (n := n) (s := s) (win := win) (soft := soft) (tail := tail) (more := more) (K := K) (B := B) k = k Z := by
  suffices h : ∀ (t Z₀ : Nat), ∃ Z, ∀ k : Nat → Bool, t.rec (motive := fun _ => Nat → Bool) k (fun _ next Z => force (bend b n (Nat.mul K Z)) fun Y =>
      force (Nat.mul (Nat.add (Nat.land (Nat.add B (Nat.shiftRight Y s)) win) tail) P.num) fun A => force (Nat.add (Nat.land (Nat.shiftRight A P.shift) soft) more) next) Z₀ = k Z from h P.turns 0
  intro t
  induction t with
  | zero => exact fun Z₀ => ⟨Z₀, fun _ => rfl⟩
  | succ t ih =>
    intro Z₀
    obtain ⟨Z, h⟩ := ih (Nat.add (Nat.land (Nat.shiftRight (Nat.mul (Nat.add (Nat.land (Nat.add B (Nat.shiftRight (bend b n (Nat.mul K Z₀)) s)) win) tail) P.num) P.shift) soft) more)
    exact ⟨Z, fun k => (force_eq _ _).trans ((force_eq _ _).trans ((force_eq _ _).trans (h k)))⟩

private theorem of_blt {a b : Nat} (h : Nat.blt a b = true) : a < b := Nat.le_of_ble_eq_true h

theorem repeated_lt {E c : Nat} (large : 1 < E) (hc : c < E) (n : Nat) : repeated E n c < E ^ n := by
  have one : 1 ≤ E ^ n := Nat.pow_pos (by omega)
  have a := Nat.div_mul_le_self (E ^ n - 1) (E - 1)
  have b : (E ^ n - 1) / (E - 1) * c ≤ (E ^ n - 1) / (E - 1) * (E - 1) := Nat.mul_le_mul_left _ (by omega)
  unfold repeated; omega

/-- Digits with some bits to spare, on a circle that is not too long. -/
theorem bulk_small {b n A : Nat} (hb : 25 ≤ b) (hn : n < 2 ^ 21) (small : ∀ i, dig (2 ^ b) A i < 2 ^ (b - 22)) : bulk (2 ^ b) n A + 1 < 2 ^ b := by
  have a := bulk_le (n := n) fun i => Nat.le_of_lt (small i)
  have b' : n * 2 ^ (b - 22) ≤ 2 ^ 21 * 2 ^ (b - 22) := Nat.mul_le_mul_right _ (Nat.le_of_lt hn)
  have c : 2 ^ 21 * 2 ^ (b - 22) * 2 = 2 ^ b := by rw [← Nat.pow_add, ← Nat.pow_succ]; congr 1; omega
  have d : 2 ^ 2 ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)
  omega

section
variable {b len m cut size : Nat} (hb : 25 ≤ b) (pos : 0 < len) {f : Nat → Nat} (few : ∀ i < len, f i < 2 ^ (b - 22))
include hb pos few

theorem rows_all : repeated ((2 ^ b) ^ len) m (LerProof.value b ((List.range len).map f)) < (2 ^ b) ^ (len * m) ∧
    (∀ p < len * m, dig (2 ^ b) (repeated ((2 ^ b) ^ len) m (LerProof.value b ((List.range len).map f))) p = f (p % len)) ∧
    ∀ p, dig (2 ^ b) (repeated ((2 ^ b) ^ len) m (LerProof.value b ((List.range len).map f))) p < 2 ^ (b - 22) := by
  have le : 2 ^ (b - 22) ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)
  have small : ∀ i < len, f i < 2 ^ b := fun i hi => Nat.lt_of_lt_of_le (few i hi) le
  have lt := (value_dig (l := (List.range len).map f) fun a ha => by obtain ⟨i, hi, rfl⟩ := List.mem_map.1 ha; exact small i (List.mem_range.1 hi)).1
  rw [List.length_map, List.length_range] at lt
  have large : 1 < (2 ^ b) ^ len := Nat.one_lt_pow (by omega) (Nat.one_lt_two_pow (by omega))
  have short := repeated_lt large lt m
  rw [← Nat.pow_mul (2 ^ b) len m] at short
  have digits : ∀ p < len * m, _ := fun p hp => rows_dig (b := b) (len := len) (m := m) small pos hp
  refine ⟨short, digits, fun p => ?_⟩
  by_cases hp : p < len * m
  · rw [digits p hp]; exact few _ (Nat.mod_lt _ pos)
  · rw [dig_none short (by omega)]; exact Nat.two_pow_pos _
end

theorem land_dig (b X Y i : Nat) : dig (2 ^ b) (Nat.land X Y) i ≤ dig (2 ^ b) X i := by rw [dig_and]; exact Nat.and_le_left

/-- The numbers of a plan that fit together. -/
structure Small (P : Plan) (W : Weights) (D : Nat) (fees : List Nat) : Prop where
  bits : 25 ≤ P.frame.bits
  size : P.frame.len W * P.frame.m < 2 ^ 21
  den₀ : 0 < P.den
  den : P.den < 2 ^ 22
  fits : P.frame.Fits W D
  prices : 2 * nsum kinds (feeOf fees) < P.frame.E

/-- **What the answer `true` says about the digits.** -/
structure Facts (P : Plan) (W : Weights) (D : Nat) (fees : List Nat) (basis : Nat → Nat) (G S Z : Nat) : Prop where
  gaps : Over P.frame.E (P.frame.len W * P.frame.m) G (gapTerms W P.frame D 0)
  steps : Over P.frame.E (P.frame.len W * P.frame.m) S (stepTerms W P.frame fees)
  lt : Z < P.frame.E ^ (P.frame.len W * P.frame.m)
  once : bulk P.frame.E (P.frame.len W * P.frame.m) G + 1 < P.frame.E
  few : bulk P.frame.E (P.frame.len W * P.frame.m) G * bulk P.frame.E (P.frame.len W * P.frame.m) S + 1 < P.frame.E
  few' : bulk P.frame.E (P.frame.len W * P.frame.m) G * bulk P.frame.E (P.frame.len W * P.frame.m) S * bulk P.frame.E (P.frame.len W * P.frame.m) Z + 1 < P.frame.E
  band : ∀ p < P.frame.len W * P.frame.m, p % P.frame.len W < P.frame.cut ∨ P.frame.cut + P.frame.size ≤ p % P.frame.len W → P.edgeAt (p % P.frame.len W) ≤ dig P.frame.E Z p
  below : ∀ p < P.frame.len W * P.frame.m, dig P.frame.E Z p ≤ P.edgeAt (p % P.frame.len W)
  main : ∀ p < P.frame.len W * P.frame.m, P.frame.cut ≤ p % P.frame.len W → p % P.frame.len W < P.frame.cut + P.frame.size →
    dig P.frame.E (basis G) p + dig P.frame.E (turnMul P.frame.E (P.frame.len W * P.frame.m) (turnMul P.frame.E (P.frame.len W * P.frame.m) G S) Z) (p + (W.top + 1)) + P.tailAt (p % P.frame.len W) ≤
      P.den * dig P.frame.E Z p
  lower : histogram P.frame.bits (P.frame.len W) (G % (P.frame.E ^ P.frame.len W - 1)) (P.worthAt P.steep P.flat) ≤ P.lower
  upper : histogram P.frame.bits (P.frame.len W) (G % (P.frame.E ^ P.frame.len W - 1)) (P.worthAt P.rise P.fall) ≤ P.upper

variable (P W D) in
/-- The number of the gaps from `ρ` on. -/
noncomputable def gapsFrom (ρ : Nat) : Nat := Nat.land (gapNumber W P.frame D) (comb P.frame.E (P.frame.len W) P.frame.m (ρ + 1) (P.frame.cut + 2))

theorem run_facts (small : P.Small W D fees) {ρ : Nat} {basis : Nat → Nat} {k : Nat → Nat → Bool} (h : P.run W D fees ρ basis k = true) :
    ∃ S Z, P.Facts W D fees basis (gapNumber W P.frame D) S Z ∧ k (P.gapsFrom W D ρ) (turnMul P.frame.E (P.frame.len W * P.frame.m) (turnMul P.frame.E (P.frame.len W * P.frame.m) (P.gapsFrom W D ρ) S) Z) = true := by
  unfold gapsFrom
  have hG := gapNumber_over (W := W) small.fits
  have hS := stepNumber_over (W := W) (F := P.frame) (fees := fees) small.fits.m₀ (by have := small.fits.cut; simp only [Frame.len]; omega) small.prices
  unfold run at h
  simp only [force_eq] at h
  obtain ⟨Z, hZ⟩ := search_some (P := P) P.frame.bits (P.frame.len W * P.frame.m) (P.frame.bits * (W.top + 1)) (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m P.frame.cut (P.frame.cut + P.frame.size))
    (Nat.mul (Nat.div (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m P.frame.cut (P.frame.cut + P.frame.size)) (Nat.pred (2 ^ P.frame.bits))) (Nat.pred (2 ^ (P.frame.bits - P.shift))))
    (P.same (P.frame.len W) P.tailAt)
    (Nat.add (Nat.add (Nat.div (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m P.frame.cut (P.frame.cut + P.frame.size)) (Nat.pred (2 ^ P.frame.bits)))
      (Nat.div (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m P.frame.cut (P.frame.cut + P.frame.size)) (Nat.pred (2 ^ P.frame.bits))))
      (Nat.add (Nat.land (P.same (P.frame.len W) P.edgeAt) (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m 0 P.frame.cut))
        (Nat.land (P.same (P.frame.len W) P.edgeAt) (comb (2 ^ P.frame.bits) (P.frame.len W) P.frame.m (P.frame.cut + P.frame.size) (P.frame.len W)))))
    (bend P.frame.bits (P.frame.len W * P.frame.m) (Nat.mul (gapNumber W P.frame D) (stepNumber W P.frame fees))) (basis (gapNumber W P.frame D))
  rw [hZ] at h
  clear hZ
  refine ⟨stepNumber W P.frame fees, Z, ?_, ?_⟩
  all_goals generalize gapNumber W P.frame D = G at *
  all_goals generalize stepNumber W P.frame fees = S at *
  all_goals simp only [Bool.and_eq_true, bend_eq] at h
  · obtain ⟨⟨⟨⟨⟨⟨all, cLt, bLt⟩, ⟨⟨⟨zs, ys⟩, bs⟩, gs⟩, ss⟩, ⟨⟨u₁, u₂⟩, u₃⟩, u₄⟩, few, few'⟩, lo, up⟩, -⟩ := h
    have hb := small.bits
    have hn := small.size
    have hcut := small.fits.cut
    have hlen : 0 < P.frame.len W := by omega
    have n₀ : 0 < P.frame.len W * P.frame.m := Nat.mul_pos hlen small.fits.m₀
    have hsize : P.frame.cut + P.frame.size ≤ P.frame.len W := by simp only [Frame.len]; omega
    have d₀ := small.den₀
    have hden := small.den
    have pow : Nat.shiftLeft 1 (P.frame.bits * (P.frame.len W * P.frame.m)) = (2 ^ P.frame.bits) ^ (P.frame.len W * P.frame.m) := by
      show 1 <<< _ = _; rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.pow_mul]
    have pow' : (2 ^ (P.frame.bits * P.frame.len W)).pred = P.frame.E ^ P.frame.len W - 1 := by rw [Nat.pow_mul]; rfl
    rw [pow] at cLt bLt
    rw [pow'] at lo up
    have cLt := of_blt cLt
    have bLt := of_blt bLt
    have all := below_all all
    simp only [Bool.and_eq_true] at all
    have edges := rows_all (m := P.frame.m) hb hlen fun i hi => of_blt (all i hi).1
    have tails := rows_all (m := P.frame.m) hb hlen fun i hi => of_blt (all i hi).2
    have gLt := hG.1
    have sLt := hS.1
    unfold Frame.E at *
    unfold same at *
    generalize eb : P.frame.bits = b at *
    generalize el : P.frame.len W = len at *
    generalize em : P.frame.m = m at *
    generalize ec : P.frame.cut = cut at *
    generalize es : P.frame.size = size at *
    generalize repeated ((2 ^ b) ^ len) m (LerProof.value b ((List.range len).map P.edgeAt)) = edge at *
    generalize repeated ((2 ^ b) ^ len) m (LerProof.value b ((List.range len).map P.tailAt)) = tail at *
    generalize eB : basis G = B at *
    have half : 2 ^ (b - 22) * 2 ^ 21 = 2 ^ (b - 1) := by rw [← Nat.pow_add]; congr 1; omega
    have whole : 2 ^ (b - 1) * 2 = 2 ^ b := by rw [← Nat.pow_succ]; congr 1; omega
    have eighth : 2 ^ (b - 3) * 8 = 2 ^ b := by rw [show 8 = 2 ^ 3 from rfl, ← Nat.pow_add]; congr 1; omega
    have zLt : Z < (2 ^ b) ^ (len * m) := Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left Z d₀) cLt
    have zs := slight_lt (by omega) zLt zs
    have gs := slight_lt (by omega) gLt gs
    have ss := slight_lt (by omega) sLt ss
    have bs := slight_lt (by omega) bLt bs
    have few := of_blt few
    have few' := of_blt few'
    have mods {A : Nat} (lt : A < (2 ^ b) ^ (len * m)) (h : ∀ i, dig (2 ^ b) A i < 2 ^ (b - 22)) : A.mod (2 ^ b).pred = bulk (2 ^ b) (len * m) A := bulk_mod lt (bulk_small hb hn h)
    have once := bulk_small hb hn gs
    rw [mods gLt gs, mods sLt ss] at few few'
    rw [mods zLt zs] at few'
    have kLt := turnMul_lt gLt sLt few n₀
    have yLt := turnMul_lt kLt zLt (by rw [bulk_mul gLt sLt few]; exact few') n₀
    change slight (high b (len * m) (b - 3)) (turnMul (2 ^ b) (len * m) (turnMul (2 ^ b) (len * m) G S) Z) = true at ys
    change under (high b (len * m) (b - 1)) (Nat.land (B + turnMul (2 ^ b) (len * m) (turnMul (2 ^ b) (len * m) G S) Z >>> (b * (W.top + 1))) (comb (2 ^ b) len m cut (cut + size)) + tail) (P.den * Z) = true at u₄
    have ys := slight_lt (by omega) yLt ys
    generalize eY : turnMul (2 ^ b) (len * m) (turnMul (2 ^ b) (len * m) G S) Z = Y at *
    rw [Nat.shiftRight_eq_div_pow, Nat.pow_mul] at u₄
    have sum (i : Nat) : dig (2 ^ b) (B + Y / (2 ^ b) ^ (W.top + 1)) i = dig (2 ^ b) B i + dig (2 ^ b) Y (i + (W.top + 1)) := by
      rw [dig_add fun j => ?_, dig_shift]
      rw [dig_shift]; have := bs j; have := ys (j + (W.top + 1)); omega
    have more (i : Nat) : dig (2 ^ b) (Nat.land (B + Y / (2 ^ b) ^ (W.top + 1)) (comb (2 ^ b) len m cut (cut + size)) + tail) i =
        dig (2 ^ b) (Nat.land (B + Y / (2 ^ b) ^ (W.top + 1)) (comb (2 ^ b) len m cut (cut + size))) i + dig (2 ^ b) tail i := dig_add (fun j => by
      have a := land_dig b (B + Y / (2 ^ b) ^ (W.top + 1)) (comb (2 ^ b) len m cut (cut + size)) j
      rw [sum] at a
      have := bs j; have := ys (j + (W.top + 1)); have := tails.2.2 j; omega) i
    have times (i : Nat) : dig (2 ^ b) (P.den * Z) i = P.den * dig (2 ^ b) Z i := dig_times (fun j => by
      have a : P.den * dig (2 ^ b) Z j ≤ P.den * 2 ^ (b - 22) := Nat.mul_le_mul_left _ (Nat.le_of_lt (zs j))
      have c : P.den * 2 ^ (b - 22) < 2 ^ 22 * 2 ^ (b - 22) := Nat.mul_lt_mul_of_pos_right hden (Nat.two_pow_pos _)
      omega) i
    have r₁ : ∀ p < len * m, p % len < cut ∨ cut + size ≤ p % len → P.edgeAt (p % len) ≤ dig (2 ^ b) Z p := by
      intro p hp out
      have less (H : Nat) (i : Nat) : dig (2 ^ b) (Nat.land edge H) i < 2 ^ (b - 1) := Nat.lt_of_le_of_lt (land_dig ..) (Nat.lt_of_lt_of_le (edges.2.2 i) (by omega))
      rw [← edges.2.1 p hp]
      rcases out with h | h
      · have := under_le (by omega) (less _) zLt u₁ p
        rwa [mask_dig (by omega) _ (Nat.zero_le _) (by omega) hlen hp, if_pos ⟨Nat.zero_le _, h⟩] at this
      · have := under_le (by omega) (less _) zLt u₂ p
        rwa [mask_dig (by omega) _ hsize (Nat.le_refl _) hlen hp, if_pos ⟨h, Nat.mod_lt _ hlen⟩] at this
    have r₂ : ∀ p < len * m, dig (2 ^ b) Z p ≤ P.edgeAt (p % len) := by
      intro p hp
      have := under_le (by omega) (fun i => Nat.lt_of_lt_of_le (zs i) (by omega)) edges.1 u₃ p
      rwa [edges.2.1 p hp] at this
    have r₃ : ∀ p < len * m, cut ≤ p % len → p % len < cut + size → dig (2 ^ b) B p + dig (2 ^ b) Y (p + (W.top + 1)) + P.tailAt (p % len) ≤ P.den * dig (2 ^ b) Z p := by
      intro p hp low high
      have := under_le (by omega) (fun i => by
        rw [more]
        have a := land_dig b (B + Y / (2 ^ b) ^ (W.top + 1)) (comb (2 ^ b) len m cut (cut + size)) i
        rw [sum] at a
        have := bs i; have := ys (i + (W.top + 1)); have := tails.2.2 i; omega) cLt u₄ p
      rwa [more, mask_dig (by omega) _ (by omega) hsize hlen hp, if_pos ⟨low, high⟩, sum, tails.2.1 p hp, show P.den.mul Z = P.den * Z from rfl, times] at this
    have lo := Nat.le_of_ble_eq_true lo
    have up := Nat.le_of_ble_eq_true up
    subst eb el em ec es
    subst eB eY
    exact ⟨hG, hS, zLt, once, few, few', r₁, r₂, r₃, lo, up⟩
  · exact h.2

/-! ## The numbers of the plan -/

theorem histogram_eq (b len H : Nat) (f : Nat → Nat) : histogram b len H f = nsum (List.range len) fun i => dig (2 ^ b) H i * f i := by
  unfold histogram
  generalize List.range len = l
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [nsum_cons, ← ih]
    show Nat.land (H >>> (b * i)) (2 ^ b - 1) * f i + _ = _
    rw [show Nat.land (H >>> (b * i)) (2 ^ b - 1) = H >>> (b * i) &&& (2 ^ b - 1) from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.pow_mul]; rfl

/-- The sum over the gaps in the first rows, from the remainder. -/
theorem histogram_row {len G n : Nat} (b : Nat) (len₀ : 0 < len) (lt : G < (2 ^ b) ^ n) (once : bulk (2 ^ b) n G + 1 < 2 ^ b) (f : Nat → Nat) :
    histogram b len (G % ((2 ^ b) ^ len - 1)) f = row (2 ^ b) n G fun p => f (p % len) := by
  have a := row_adds (E := 2 ^ b) (n := n) G
  rw [histogram_eq, ← a.fold len₀]
  refine nsum_congr fun p _ => ?_
  have := a.wrapped_digit once len₀ p
  rw [row_number lt] at this
  rw [this]

theorem length_offsets (D Z : Nat) : (offsets D Z).length = (2 * D + 1) * (2 * D + 1) * (2 * Z + 1) := by
  have : (offsets D Z).length = nsum (offsets D Z) fun _ => 1 := by rw [nsum_const, Nat.mul_one]
  rw [this, nsum_offsets]
  simp only [nsum_const, List.length_range, Nat.mul_one, Nat.mul_assoc]

/-- **All gaps up to `cut` together**, each as a power of `f / s`. -/
theorem gaps_together {G S Z : Nat} {basis : Nat → Nat} (F : P.Facts W D fees basis G S Z) {s f low : Nat} (s₀ : 0 < s) (short : P.frame.cut + 1 < P.frame.len W)
    (h : histogram P.frame.bits (P.frame.len W) (G % (P.frame.E ^ P.frame.len W - 1)) (P.worthAt s f) ≤ low) :
    rsum (offsets D P.frame.layers) (fun v => if W.gapOf v ≤ P.frame.cut then ((f : Rat) / s) ^ W.gapOf v else 0) ≤ low / (s : Rat) ^ P.frame.cut := by
  have a := F.gaps.2 fun p => P.worthAt s f (p % P.frame.len W)
  unfold Frame.E at *
  rw [← histogram_row P.frame.bits (by omega) F.gaps.1 F.once] at a
  have b := Rat.natCast_le_natCast.2 (Nat.le_trans a h)
  have sq : (0 : Rat) < s := by exact_mod_cast s₀
  have pow₀ : (0 : Rat) < (s : Rat) ^ P.frame.cut := Rat.pow_pos sq
  have c := Rat.mul_le_mul_of_nonneg_right b (Rat.le_of_lt (Rat.inv_pos.2 pow₀))
  rw [Rat.div_def (low : Rat)]
  refine Rat.le_trans (le_of_same ?_) c
  rw [gapTerms, nsum_cast, Rat.mul_comm _ ((s : Rat) ^ P.frame.cut)⁻¹, ← rsum_mul]
  refine rsum_congr fun v _ => ?_
  by_cases g : W.gapOf v ≤ P.frame.cut
  · rw [if_pos g, if_pos ⟨Nat.zero_le _, g⟩]
    have : pos (P.frame.len W) P.frame.m (P.frame.num v) (W.gapOf v + 1) % P.frame.len W = W.gapOf v + 1 := by
      rw [pos, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    rw [this]
    show _ = _ * ((f ^ W.gapOf v * s ^ (P.frame.cut + 1 - (W.gapOf v + 1)) : Nat) : Rat)
    rw [Rat.natCast_mul, Rat.natCast_pow, Rat.natCast_pow, Nat.add_sub_add_right]
    obtain ⟨j, hj⟩ : ∃ j, P.frame.cut = W.gapOf v + j := ⟨_, (Nat.add_sub_cancel' g).symm⟩
    rw [hj] at pow₀ ⊢
    rw [Nat.add_sub_cancel_left]
    have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt pow₀)
    have one : ((f : Rat) / s) ^ W.gapOf v * (s : Rat) ^ W.gapOf v = (f : Rat) ^ W.gapOf v := by
      rw [← mul_pow, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt sq), Rat.mul_one]
    rw [LerProof.pow_add] at inv ⊢
    generalize (s : Rat) ^ j = B at *
    generalize (s : Rat) ^ W.gapOf v = A at *
    rw [← one]
    generalize ((f : Rat) / s) ^ W.gapOf v = C at *
    generalize (A * B)⁻¹ = I at *
    have : C * (A * B * I) = C := by rw [inv, Rat.mul_one]
    grind
  · rw [if_neg g, if_neg fun h => g h.2, show ((0 : Nat) : Rat) = 0 from rfl, Rat.mul_zero]

section
variable (P W D)
/-- The layers far away, for one displacement of the rows. -/
def beyond (s f : Nat) : Rat := ((f : Rat) / s) ^ (W.time * (P.frame.layers + 1)) / (1 - ((f : Rat) / s) ^ W.time)
/-- The gaps longer than `cut`. -/
def rest (s f : Nat) : Rat := ((f : Rat) / s) ^ (P.frame.cut + 1) * ((2 * D + 1) * (2 * D + 1) * (2 * P.frame.layers + 1) : Nat) + ((2 * D + 1) * (2 * D + 1) : Nat) * (2 * P.beyond W s f)
/-- All gaps. -/
def every (s f low : Nat) : Rat := low / (s : Rat) ^ P.frame.cut + P.rest W D s f
/-- The bound outside of the window, if nothing is lost. -/
def scale : Rat := (P.start : Rat) / P.starts / (2 ^ P.fine : Nat)
/-- The part of the long gaps. -/
def slack : Rat := (P.tail : Rat) / P.tails / (P.scale * (2 ^ P.fine : Nat))

variable (fees : List Nat) (c₀ : Rat)
/-- **The numbers of one slope are fine.** -/
def Steady (s f low : Nat) : Prop := 0 < f ∧ f < s ∧ 0 < W.time ∧
  c₀ + 1 / P.den * allSteps W fees ((s : Rat) / f) * P.scale * P.every W D s f low ≤ P.scale ∧ allSteps W fees ((s : Rat) / f) * P.rest W D s f ≤ P.slack

instance (s f low : Nat) : Decidable (P.Steady W D fees c₀ s f low) := by unfold Steady; infer_instance

/-- **The numbers of the plan are fine.** -/
def Firm : Prop := P.Steady W D fees c₀ P.steep P.flat P.lower ∧ P.Steady W D fees c₀ P.rise P.fall P.upper ∧ P.rise * P.flat ≤ P.steep * P.fall ∧
  0 < P.start ∧ 0 < P.starts ∧ 0 < P.tails ∧ (∀ δ ∈ kinds, W.kind δ ≤ W.top) ∧ P.frame.cut < W.time * (P.frame.layers + 1)

instance : Decidable (P.Firm W D fees c₀) := by unfold Firm; infer_instance
end

private theorem pow_small {τ : Rat} (τ₀ : 0 ≤ τ) (τ₁ : τ < 1) {n : Nat} (hn : 0 < n) : τ ^ n < 1 := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  have := pow_down τ₀ (Rat.le_of_lt τ₁) (Nat.zero_le k)
  rw [Rat.pow_zero] at this
  rw [Rat.pow_succ]
  have := Rat.mul_le_mul_of_nonneg_right this τ₀
  grind

theorem ratio {s f : Nat} (f₀ : 0 < f) (lt : f < s) : (0 : Rat) ≤ (f : Rat) / s ∧ (f : Rat) / s < 1 ∧ 1 ≤ (s : Rat) / f ∧ (s : Rat) / f * ((f : Rat) / s) = 1 := by
  have fq : (0 : Rat) < f := by exact_mod_cast f₀
  have lq : (f : Rat) < s := by exact_mod_cast lt
  have sq : (0 : Rat) < s := by exact_mod_cast Nat.lt_trans f₀ lt
  have a := Rat.mul_inv_cancel _ (Rat.ne_of_gt fq)
  have b := Rat.mul_inv_cancel _ (Rat.ne_of_gt sq)
  have i := Rat.inv_pos.2 fq
  have j := Rat.inv_pos.2 sq
  have c := Rat.mul_lt_mul_of_pos_right lq j
  have e := Rat.mul_lt_mul_of_pos_right lq i
  simp only [Rat.div_def]
  refine ⟨Rat.mul_nonneg (Rat.le_of_lt fq) (Rat.le_of_lt j), by rwa [b] at c, by rw [a] at e; exact Rat.le_of_lt e, by grind⟩

theorem scale₀ {c₀ : Rat} (firm : P.Firm W D fees c₀) : 0 < P.scale := by
  obtain ⟨-, -, -, a, b, -⟩ := firm
  have a : (0 : Rat) < P.start := by exact_mod_cast a
  have b : (0 : Rat) < P.starts := by exact_mod_cast b
  have c : (0 : Rat) < (2 ^ P.fine : Nat) := by exact_mod_cast Nat.two_pow_pos _
  unfold scale
  simp only [Rat.div_def]
  exact Rat.mul_pos (Rat.mul_pos a (Rat.inv_pos.2 b)) (Rat.inv_pos.2 c)

/-- **One slope of the bound outside of the window.** -/
theorem slope {G S Z : Nat} {basis : Nat → Nat} (F : P.Facts W D fees basis G S Z) {c₀ : Rat} {s f low : Nat} (steady : P.Steady W D fees c₀ s f low)
    (short : P.frame.cut + 1 < P.frame.len W) (h : histogram P.frame.bits (P.frame.len W) (G % (P.frame.E ^ P.frame.len W - 1)) (P.worthAt s f) ≤ low) :
    Slope W P.frame D fees P.den c₀ P.scale P.slack ((s : Rat) / f) ((f : Rat) / s) (P.every W D s f low) (P.beyond W s f) (P.rest W D s f) := by
  obtain ⟨f₀, lt, time₀, room, long⟩ := steady
  obtain ⟨τ₀, τ₁, σ₁, inv⟩ := ratio f₀ lt
  have low₁ : ((f : Rat) / s) ^ W.time < 1 := pow_small τ₀ τ₁ time₀
  have gap₀ : 0 < 1 - ((f : Rat) / s) ^ W.time := by grind
  have top₀ : 0 ≤ ((f : Rat) / s) ^ (W.time * (P.frame.layers + 1)) := Rat.pow_nonneg τ₀
  have same : P.beyond W s f * (1 - ((f : Rat) / s) ^ W.time) = ((f : Rat) / s) ^ (W.time * (P.frame.layers + 1)) := by
    unfold beyond; rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt gap₀), Rat.mul_one]
  refine ⟨τ₀, σ₁, inv, ?_, le_of_same same.symm, ?_, room, ?_, long⟩
  · unfold beyond; rw [Rat.div_def]; exact Rat.mul_nonneg top₀ (Rat.le_of_lt (Rat.inv_pos.2 gap₀))
  · unfold every rest
    rw [← Rat.add_assoc]
    refine add_le ?_ Rat.le_refl
    have a := gaps_together F (Nat.lt_trans f₀ lt) short h
    refine Rat.le_trans ?_ (add_le a (Rat.le_refl (a := ((f : Rat) / s) ^ (P.frame.cut + 1) * _)))
    rw [← length_offsets]
    generalize offsets D P.frame.layers = l
    have p₀ : 0 ≤ ((f : Rat) / s) ^ (P.frame.cut + 1) := Rat.pow_nonneg τ₀
    induction l with
    | nil => simp only [rsum_nil, List.length_nil]; rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.mul_zero, Rat.add_zero]; exact Rat.le_refl
    | cons v l ih =>
      rw [rsum_cons, rsum_cons, List.length_cons, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
      have : ((f : Rat) / s) ^ W.gapOf v ≤ (if W.gapOf v ≤ P.frame.cut then ((f : Rat) / s) ^ W.gapOf v else 0) + ((f : Rat) / s) ^ (P.frame.cut + 1) := by
        split
        · grind
        · have := pow_down τ₀ (Rat.le_of_lt τ₁) (show P.frame.cut + 1 ≤ W.gapOf v by omega); grind
      generalize ((f : Rat) / s) ^ (P.frame.cut + 1) = q at *
      generalize ((f : Rat) / s) ^ W.gapOf v = g at *
      grind
  · rw [length_offsets]; exact Rat.le_refl

/-- The digits of a power, rounded down. -/
theorem floor_spec {n s a b e : Nat} (s₀ : 0 < s) (b₀ : 0 < b) : ((n * a ^ e / (s * b ^ e) : Nat) : Rat) ≤ (n : Rat) / s * ((a : Rat) / b) ^ e ∧
    (n : Rat) / s * ((a : Rat) / b) ^ e ≤ ((n * a ^ e / (s * b ^ e) : Nat) : Rat) + 1 := by
  have pos : 0 < s * b ^ e := Nat.mul_pos s₀ (Nat.pow_pos b₀)
  have value : (n : Rat) / s * ((a : Rat) / b) ^ e * (s * b ^ e : Nat) = (n * a ^ e : Nat) := by
    have sq : (s : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt s₀
    have bq : (b : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt b₀
    have x := Rat.inv_mul_cancel _ sq
    have y : ((a : Rat) / b) ^ e * (b : Rat) ^ e = (a : Rat) ^ e := by rw [← mul_pow, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ bq, Rat.mul_one]
    rw [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_pow, Rat.natCast_pow, Rat.div_def, ← y]
    generalize ((a : Rat) / b) ^ e = A
    generalize (b : Rat) ^ e = B
    grind
  generalize (n : Rat) / s * ((a : Rat) / b) ^ e = q at *
  generalize s * b ^ e = z at *
  generalize n * a ^ e = y at *
  have zq : (0 : Rat) < z := by exact_mod_cast pos
  have lo : y / z * z ≤ y := Nat.div_mul_le_self y z
  have hi : y ≤ (y / z + 1) * z := by rw [Nat.mul_comm]; exact Nat.le_of_lt (Nat.lt_mul_div_succ y pos)
  have lo := Rat.natCast_le_natCast.2 lo
  have hi := Rat.natCast_le_natCast.2 hi
  rw [← value, Rat.natCast_mul] at lo hi
  rw [Rat.natCast_add] at hi
  exact ⟨Rat.le_of_mul_le_mul_right lo zq, Rat.le_of_mul_le_mul_right hi zq⟩

/-- The loss of a position. -/
def lossAt (P : Plan) (i : Nat) : Int := (i : Int) - P.frame.cut - P.frame.low

section
variable (P)
/-- The bound for each loss outside of the window, if the scale is `1`. -/
def bend₂ (m : Int) : Rat := cap ((P.steep : Rat) / P.flat) ((P.flat : Rat) / P.steep) ((P.rise : Rat) / P.fall) ((P.fall : Rat) / P.rise) m
end

theorem capAt_spec {n s : Nat} (s₀ : 0 < s) (steep₀ : 0 < P.steep) (fall₀ : 0 < P.fall) (i : Nat) :
    (P.capAt n s i : Rat) ≤ (n : Rat) / s * P.bend₂ (P.lossAt i) ∧ (n : Rat) / s * P.bend₂ (P.lossAt i) ≤ P.capAt n s i + 1 := by
  unfold capAt bend₂ lossAt cap
  rw [force_eq]
  show (((bif Nat.blt i (P.frame.cut + P.frame.low) then _ else _ : Nat)) : Rat) ≤ _ ∧ _ ≤ (((bif Nat.blt i (P.frame.cut + P.frame.low) then _ else _ : Nat)) : Rat) + 1
  by_cases h : i < P.frame.cut + P.frame.low
  · have : Nat.blt i (P.frame.cut + P.frame.low) = true := Nat.ble_eq_true_of_le h
    rw [this, if_pos (by omega)]
    unfold raise
    rw [if_neg (by omega), show (-((i : Int) - P.frame.cut - P.frame.low)).toNat = P.frame.cut + P.frame.low - i by omega]
    exact floor_spec s₀ steep₀
  · have : Nat.blt i (P.frame.cut + P.frame.low) = false := by
      cases e : Nat.blt i (P.frame.cut + P.frame.low)
      · rfl
      · exact absurd (of_blt e) h
    rw [this, if_neg (by omega)]
    unfold raise
    rw [if_pos (by omega), show ((i : Int) - P.frame.cut - P.frame.low).toNat = i - (P.frame.cut + P.frame.low) by omega]
    exact floor_spec s₀ fall₀

/-! ## What the arcs are worth -/

/-- The gaps from `ρ` on. -/
theorem gaps_from {F : Frame} {G ρ : Nat} (hb : 0 < F.bits) (short : F.cut + 1 < F.len W) (long : ρ ≤ F.cut) (hG : Over F.E (F.len W * F.m) G (gapTerms W F D 0)) :
    Over F.E (F.len W * F.m) (Nat.land G (comb F.E (F.len W) F.m (ρ + 1) (F.cut + 2))) (gapTerms W F D ρ) := by
  refine ⟨Nat.lt_of_le_of_lt (mask_le _ _) hG.1, fun f => ?_⟩
  refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans (hG.2 fun p => if ρ + 1 ≤ p % F.len W ∧ p % F.len W < F.cut + 2 then f p else 0) (Nat.le_of_eq ?_))
  · refine nsum_congr fun v _ => ?_
    by_cases b : W.gapOf v ≤ F.cut
    · have : pos (F.len W) F.m (F.num v) (W.gapOf v + 1) % F.len W = W.gapOf v + 1 := by rw [pos, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
      simp only [this]
      by_cases a : ρ ≤ W.gapOf v
      · rw [if_pos ⟨a, b⟩, if_pos ⟨Nat.zero_le _, b⟩, if_pos (by omega)]
      · rw [if_neg fun h => a h.1, if_pos ⟨Nat.zero_le _, b⟩, if_neg (by omega)]
    · rw [if_neg fun h => b h.2, if_neg fun h => b h.2]
  · refine nsum_congr fun p hp => ?_
    have := mask_dig (len := F.len W) (m := F.m) hb G (show ρ + 1 ≤ F.cut + 2 by omega) (by omega) (by omega) (List.mem_range.1 hp)
    show _ = dig (2 ^ F.bits) (Nat.land G (comb (2 ^ F.bits) (F.len W) F.m (ρ + 1) (F.cut + 2))) p * f p
    rw [this]
    by_cases h : ρ + 1 ≤ p % F.len W ∧ p % F.len W < F.cut + 2
    · simp only [if_pos h]; rfl
    · simp only [if_neg h, Nat.mul_zero, Nat.zero_mul]

theorem bulk_land {b n G C : Nat} : bulk (2 ^ b) n (Nat.land G C) ≤ bulk (2 ^ b) n G := by
  have h (i : Nat) := land_dig b G C i
  unfold bulk row
  generalize List.range n = l
  induction l with
  | nil => exact Nat.le_refl _
  | cons i l ih => rw [nsum_cons, nsum_cons]; exact Nat.add_le_add (Nat.mul_le_mul_right _ (h i)) ih

section
variable (P W D fees)

/-- What a goal says itself, `base k m`, and the program for it: digits that are not smaller, in units of `1 / (den · 2 ^ fine)`, and a bound for each loss outside of the window. -/
structure Based (c₀ : Rat) (base : Int → Int → Rat) (basis : Nat → Nat) : Prop where
  inside : ∀ (k : Int) (i : Nat), P.frame.cut ≤ i → i < P.frame.cut + P.frame.size →
    base k (P.lossAt i) * (P.den * (2 ^ P.fine : Nat)) ≤ dig P.frame.E (basis (gapNumber W P.frame D)) (pos (P.frame.len W) P.frame.m k i)
  outside : ∀ k m, base k m ≤ c₀ * P.bend₂ m

/-- **All gaps together**, each as a power, are not more than the plan says. -/
def Summed : Prop := (∀ J, P.frame.layers ≤ J → rsum (offsets D J) (fun v => ((P.flat : Rat) / P.steep) ^ W.gapOf v) ≤ P.every W D P.steep P.flat P.lower) ∧
  ∀ J, P.frame.layers ≤ J → rsum (offsets D J) (fun v => ((P.fall : Rat) / P.rise) ^ W.gapOf v) ≤ P.every W D P.rise P.fall P.upper

/-- **All arcs**: `H k m` is a bound for all arcs that lose at most `m` from a place with the number `k`, and the digits of `Y` are one for the arcs whose first gap is not shorter than `ρ`. -/
structure Rings (ρ : Nat) (base : Int → Int → Rat) (H : Int → Int → Rat) (Y : Nat) : Prop where
  pos₀ : ∀ k m, 0 ≤ H k m
  enough : ∀ J, P.frame.layers ≤ J → ∀ k m, base k m + rsum (offsets D J) (turn W P.frame fees (1 / P.den) H k m) ≤ H k m
  first : ∀ J, P.frame.layers ≤ J → ∀ (k : Int) (i : Nat), P.frame.cut ≤ i → i < P.frame.cut + P.frame.size →
    rsum (offsets D J) (fun v => if ρ ≤ W.gapOf v then turn W P.frame fees (1 / P.den) H k (P.lossAt i) v else 0) * (P.den * (2 ^ P.fine : Nat)) ≤
      dig P.frame.E Y (pos (P.frame.len W) P.frame.m k (i + W.top + 1)) + P.tailAt i
end

/-- **What the answer `true` means for the arcs.** -/
theorem run_ring (small : P.Small W D fees) {c₀ : Rat} (firm : P.Firm W D fees c₀) {ρ : Nat} (long : ρ ≤ P.frame.cut) {basis : Nat → Nat} {base : Int → Int → Rat}
    (goal : P.Summed W D → P.Based W D c₀ base basis) {k : Nat → Nat → Bool} (h : P.run W D fees ρ basis k = true) :
    ∃ H Y, P.Rings W D fees ρ base H Y ∧ k (P.gapsFrom W D ρ) Y = true := by
  obtain ⟨S, Z, F, last⟩ := run_facts small h
  unfold gapsFrom at last ⊢
  generalize hG : gapNumber W P.frame D = G at *
  have Λ₀ := scale₀ firm
  obtain ⟨lower, upper, steeper, start₀, starts₀, tails₀, tops, wide⟩ := firm
  have short := small.fits.cut
  have m₀ := small.fits.m₀
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  have len₀ : 0 < P.frame.len W := by omega
  have flat₀ := lower.1
  have steep₀ := Nat.lt_trans lower.1 lower.2.1
  have fall₀ := upper.1
  have rise₀ := Nat.lt_trans upper.1 upper.2.1
  have goal := goal ⟨fun J hJ => (slope F lower short F.lower).gaps hJ, fun J hJ => (slope F upper short F.upper).gaps hJ⟩
  have uq : (0 : Rat) < (2 ^ P.fine : Nat) := by exact_mod_cast Nat.two_pow_pos _
  have dq : (0 : Rat) < P.den := by exact_mod_cast small.den₀
  have scaled : P.scale * (2 ^ P.fine : Nat) = (P.start : Rat) / P.starts := by unfold scale; rw [Rat.div_def _ ((2 ^ P.fine : Nat) : Rat), Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt uq), Rat.mul_one]
  have tailed : P.slack * (P.scale * (2 ^ P.fine : Nat)) = (P.tail : Rat) / P.tails := by
    unfold slack; rw [Rat.div_def _ (P.scale * _), Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt (Rat.mul_pos Λ₀ uq)), Rat.mul_one]
  have mod (k : Int) {i : Nat} (hi : i < P.frame.len W) : pos (P.frame.len W) P.frame.m k i % P.frame.len W = i := by rw [pos, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
  have lt (k : Int) {i : Nat} (hi : i < P.frame.len W) := pos_lt m₀ k hi
  have edge (i : Nat) := capAt_spec (P := P) (n := P.start) starts₀ steep₀ fall₀ i
  have long' (i : Nat) := capAt_spec (P := P) (n := P.tail) tails₀ steep₀ fall₀ i
  have closed : Closed W P.frame D fees P.den (2 ^ P.fine) Z c₀ P.scale P.slack ((P.steep : Rat) / P.flat) ((P.flat : Rat) / P.steep) (P.every W D P.steep P.flat P.lower) (P.beyond W P.steep P.flat) (P.rest W D P.steep P.flat)
      ((P.rise : Rat) / P.fall) ((P.fall : Rat) / P.rise) (P.every W D P.rise P.fall P.upper) (P.beyond W P.rise P.fall) (P.rest W D P.rise P.fall) base := by
    refine ⟨slope F lower short F.lower, slope F upper short F.upper, ?_, small.den₀, Nat.two_pow_pos _, Rat.le_of_lt Λ₀, tops, wide, goal.outside, fun k i hi out => ?_, fun k i low high => ?_⟩
    · have a : (0 : Rat) < P.flat := by exact_mod_cast flat₀
      have b : (0 : Rat) < P.fall := by exact_mod_cast fall₀
      have c : (P.rise : Rat) * P.flat ≤ P.steep * P.fall := by exact_mod_cast steeper
      have x := Rat.mul_inv_cancel _ (Rat.ne_of_gt a)
      have y := Rat.mul_inv_cancel _ (Rat.ne_of_gt b)
      have := Rat.mul_le_mul_of_nonneg_right c (Rat.le_of_lt (Rat.mul_pos (Rat.inv_pos.2 a) (Rat.inv_pos.2 b)))
      simp only [Rat.div_def]
      generalize (P.flat : Rat)⁻¹ = f at *
      generalize (P.fall : Rat)⁻¹ = g at *
      have l : (P.rise : Rat) * P.flat * (f * g) = P.rise * g * (P.flat * f) := by grind
      have r : (P.steep : Rat) * P.fall * (f * g) = P.steep * f * (P.fall * g) := by grind
      rwa [l, r, x, y, Rat.mul_one, Rat.mul_one] at this
    · have := F.band _ (lt k hi) (by rw [mod k hi]; exact out)
      rw [mod k hi] at this
      have b := Rat.natCast_le_natCast.2 this
      have e : P.edgeAt i = P.capAt P.start P.starts i + 1 := by
        show P.capAt P.start P.starts i + (bif (Nat.ble P.frame.cut i && Nat.blt i (P.frame.cut + P.frame.size)) then 0 else 1) = _
        have : (Nat.ble P.frame.cut i && Nat.blt i (P.frame.cut + P.frame.size)) = false := by
          cases e : (Nat.ble P.frame.cut i && Nat.blt i (P.frame.cut + P.frame.size))
          · rfl
          · rw [Bool.and_eq_true] at e
            have := Nat.le_of_ble_eq_true e.1; have := of_blt e.2; omega
        rw [this]; rfl
      rw [e, Rat.natCast_add] at b
      refine Rat.le_trans (le_of_same ?_) (Rat.le_trans (edge i).2 b)
      rw [← scaled]; unfold bend₂ lossAt; grind
    · have hi : i < P.frame.len W := by omega
      have := F.below _ (lt k hi)
      rw [mod k hi] at this
      have b := Rat.natCast_le_natCast.2 this
      have e : P.edgeAt i = P.capAt P.start P.starts i := by
        show P.capAt P.start P.starts i + (bif (Nat.ble P.frame.cut i && Nat.blt i (P.frame.cut + P.frame.size)) then 0 else 1) = _
        rw [show Nat.ble P.frame.cut i = true from Nat.ble_eq_true_of_le low, show Nat.blt i (P.frame.cut + P.frame.size) = true from Nat.ble_eq_true_of_le high]; rfl
      rw [e] at b
      refine Rat.le_trans (Rat.le_trans b (edge i).1) (le_of_same ?_)
      rw [← scaled]; unfold bend₂ lossAt; grind
  have tail (i : Nat) : P.slack * (P.scale * cap ((P.steep : Rat) / P.flat) ((P.flat : Rat) / P.steep) ((P.rise : Rat) / P.fall) ((P.fall : Rat) / P.rise) ((i : Int) - P.frame.cut - P.frame.low)) * (2 ^ P.fine : Nat) ≤ P.tailAt i := by
    have : P.tailAt i = P.capAt P.tail P.tails i + 1 := rfl
    rw [this, Rat.natCast_add]
    refine Rat.le_trans (le_of_same ?_) (long' i).2
    rw [← tailed]; unfold bend₂ lossAt; grind
  have hG' := gaps_from (D := D) (by have := small.bits; omega) short long F.gaps
  have few : bulk P.frame.E (P.frame.len W * P.frame.m) (Nat.land G (comb P.frame.E (P.frame.len W) P.frame.m (ρ + 1) (P.frame.cut + 2))) ≤ bulk P.frame.E (P.frame.len W * P.frame.m) G := bulk_land
  have digits : ∀ (k : Int) {i : Nat}, P.frame.cut ≤ i → i + W.top + 1 < P.frame.len W → _ := fun k i a b => ring_digits (W := W) (D := D) (ρ := 0) m₀ tops F.gaps F.steps F.lt F.few F.few' k a b
  have digits' : ∀ (k : Int) {i : Nat}, P.frame.cut ≤ i → i + W.top + 1 < P.frame.len W → _ := fun k i a b => ring_digits (W := W) (D := D) (ρ := ρ) m₀ tops hG' F.steps F.lt
    (Nat.lt_of_le_of_lt (Nat.succ_le_succ (Nat.mul_le_mul_right _ few)) F.few) (Nat.lt_of_le_of_lt (Nat.succ_le_succ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ few))) F.few') k a b
  refine ⟨heed W P.frame Z (2 ^ P.fine : Nat) fun m => P.scale * P.bend₂ m, _, ⟨closed.look₀, fun J hJ => closed.enough hJ digits fun k i low high => ?_, fun J hJ k i low high => ?_⟩, last⟩
  · have := F.main _ (lt k (show i < P.frame.len W by omega)) (by rw [mod k (by omega)]; exact low) (by rw [mod k (by omega)]; exact high)
    rw [mod k (by omega)] at this
    rw [show pos (P.frame.len W) P.frame.m k i + (W.top + 1) = pos (P.frame.len W) P.frame.m k (i + W.top + 1) by unfold pos; omega] at this
    have := Rat.natCast_le_natCast.2 this
    rw [Rat.natCast_add, Rat.natCast_add, Rat.natCast_mul] at this
    exact Rat.le_trans (add_le (add_le (hG ▸ goal.inside k i low high) Rat.le_refl) (tail i)) this
  · have := closed.inside hJ digits' k (m := P.lossAt i) (i := i) (by unfold lossAt; omega) low high
    have b := Rat.mul_le_mul_of_nonneg_right this (Rat.le_of_lt (Rat.mul_pos dq uq))
    refine Rat.le_trans b (Rat.le_trans (le_of_same ?_) (Rat.add_le_add_left.2 (tail i)))
    have x := Rat.mul_inv_cancel _ (Rat.ne_of_gt dq)
    have y := Rat.mul_inv_cancel _ (Rat.ne_of_gt uq)
    simp only [Rat.div_def, Rat.one_mul]
    unfold lossAt
    generalize (P.den : Rat)⁻¹ = f at *
    generalize ((2 ^ P.fine : Nat) : Rat)⁻¹ = g at *
    generalize ((2 ^ P.fine : Nat) : Rat) = u at *
    generalize (P.den : Rat) = e at *
    generalize P.slack * (P.scale * _) = T
    generalize ((dig ..: Nat) : Rat) = Q
    have : (f * (Q * g) + f * T) * (e * u) = Q * (e * f) * (u * g) + T * u * (e * f) := by grind
    rw [this, x, y]; grind
end Plan
end LerProof.Memory
