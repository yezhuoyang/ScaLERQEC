import LogicalQ.WeighsFast
/-!
# The weights of the edges of a large circuit, if the rates have many digits

`rounded k w a b` says that `w` is `k·ln((b − a)/a)`, rounded.  If the rates have twelve digits, `a` and `b` have thousands of them.  Here `a/b` is cut off after `s`
binary digits, and the logarithm is between those for the two neighbours.  Edges with the same probability have the same digits, so the kernel computes each logarithm once.

`sharp_short` splits the edges into halves, again and again, and takes along only the errors with one of them.  Its loops are bare recursors, so that the kernel has
few steps to take.
-/
namespace LogicalQ

theorem lnTerms_mono {z y : ℚ} (h : z ≤ y) : ∀ n, lnTerms z n ≤ lnTerms y n
  | 0 => le_rfl
  | n + 1 => add_le_add (lnTerms_mono h n) (div_le_div_of_nonneg_right ((Odd.strictMono_pow ⟨n, rfl⟩).monotone h) (by positivity))

/-- A larger number has a larger logarithm, and so have both ends, if they come from the same power of 2. -/
theorem lnEnds_mono {a b c d : ℕ} (hc : 0 < c) (large : c ≤ d - c) (le : ((d - c : ℕ) : ℚ) / c ≤ ((b - a : ℕ) : ℚ) / a) (same : ((d - c) / c).log2 = ((b - a) / a).log2) :
    (lnEnds c d).1 ≤ (lnEnds a b).1 ∧ (lnEnds c d).2 ≤ (lnEnds a b).2 := by
  have pow : (2 : ℚ) ^ ((d - c) / c).log2 ≤ ((d - c : ℕ) : ℚ) / c := by
    have : 2 ^ ((d - c) / c).log2 ≤ (d - c) / c := Nat.log2_self_le (Nat.div_pos large hc).ne'
    rw [le_div_iff₀ (by exact_mod_cast hc)]
    exact_mod_cast (Nat.mul_le_mul_right c this).trans (Nat.div_mul_le_self _ c)
  unfold lnEnds
  rw [← same]
  generalize ((d - c) / c).log2 = j at pow
  generalize ((d - c : ℕ) : ℚ) / c = x at pow le
  generalize ((b - a : ℕ) : ℚ) / a = y at le
  have two : (0 : ℚ) < 2 ^ j := by positivity
  have z0 : 0 ≤ (x - 2 ^ j) / (x + 2 ^ j) := div_nonneg (by linarith) (by linarith)
  have zy : (x - 2 ^ j) / (x + 2 ^ j) ≤ (y - 2 ^ j) / (y + 2 ^ j) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  have y1 : (y - 2 ^ j) / (y + 2 ^ j) < 1 := by rw [div_lt_one (by linarith)]; linarith
  simp only
  generalize (x - 2 ^ j) / (x + 2 ^ j) = z at z0 zy
  generalize (y - 2 ^ j) / (y + 2 ^ j) = u at zy y1
  have terms := lnTerms_mono zy 12
  have rest : z ^ 25 / (1 - z ^ 2) ≤ u ^ 25 / (1 - u ^ 2) :=
    div_le_div₀ (pow_nonneg (z0.trans zy) _) (pow_le_pow_left₀ z0 zy _) (by nlinarith) (by nlinarith)
  constructor <;> linarith

/-- `|w − k·ln((b − a)/a)| ≤ 1/2` for each `a/b` from `c/2^s` to `(c + 1)/2^s` -/
def roundedShort (s k w c : ℕ) : Bool :=
  Nat.blt 0 c && Nat.ble (c + 1) (2 ^ s - (c + 1)) && Nat.beq ((2 ^ s - (c + 1)) / (c + 1)).log2 ((2 ^ s - c) / c).log2 &&
    decide (w ≤ k * (lnEnds (c + 1) (2 ^ s)).1 + 1 / 2) && decide (k * (lnEnds c (2 ^ s)).2 ≤ w + 1 / 2)

theorem rounded_short {s k w a b : ℕ} (ha : 0 < a) (hab : a < b) (h : roundedShort s k w (a * 2 ^ s / b) = true) : rounded k w a b = true := by
  simp only [roundedShort, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hc, half⟩, logs⟩, low⟩, high⟩ := h
  have hb : 0 < b := ha.trans hab
  have below : a * 2 ^ s / b * b ≤ a * 2 ^ s := Nat.div_mul_le_self _ _
  have above : a * 2 ^ s < (a * 2 ^ s / b + 1) * b := (Nat.div_lt_iff_lt_mul hb).1 (Nat.lt_succ_self _)
  generalize a * 2 ^ s / b = c at *
  generalize 2 ^ s = q at *
  have large : a ≤ b - a := by
    have : a * (2 * (c + 1)) < (c + 1) * b := (Nat.mul_le_mul_left a (by omega : 2 * (c + 1) ≤ q)).trans_lt above
    have : 2 * a < b := by by_contra no; nlinarith
    omega
  have aq : (0 : ℚ) < a := by exact_mod_cast ha
  have cq : (0 : ℚ) < c := by exact_mod_cast hc
  have below' : (c * b : ℚ) ≤ a * q := by exact_mod_cast below
  have above' : (a * q : ℚ) < (c + 1) * b := by exact_mod_cast above
  -- the three quotients, and so the powers of 2 below them
  have less {a b c d : ℕ} (hc : 0 < c) (ha : 0 < a) (le : ((d : ℚ) / c) ≤ (b : ℚ) / a) : (d / c).log2 ≤ (b / a).log2 := by
    rw [Nat.log2_eq_log_two, Nat.log2_eq_log_two]
    refine Nat.log_mono_right ((Nat.le_div_iff_mul_le ha).2 ?_)
    rw [div_le_div_iff₀ (by exact_mod_cast hc) (by exact_mod_cast ha)] at le
    have le : d * a ≤ b * c := by exact_mod_cast le
    refine Nat.le_of_mul_le_mul_right ((?_ : _ ≤ d * a).trans le) hc
    calc d / c * a * c = d / c * c * a := by ring
      _ ≤ d * a := Nat.mul_le_mul_right a (Nat.div_mul_le_self _ _)
  have one : ((q - (c + 1) : ℕ) : ℚ) / (c + 1 : ℕ) ≤ ((b - a : ℕ) : ℚ) / a := by
    rw [Nat.cast_sub (by omega : c + 1 ≤ q), Nat.cast_sub hab.le, div_le_div_iff₀ (by positivity) aq]; push_cast; linarith
  have two : ((b - a : ℕ) : ℚ) / a ≤ ((q - c : ℕ) : ℚ) / c := by
    rw [Nat.cast_sub (by omega : c ≤ q), Nat.cast_sub hab.le, div_le_div_iff₀ aq cq]; linarith
  have up := less (by omega : 0 < c + 1) ha one
  have down := less ha hc two
  have first := lnEnds_mono (by omega : 0 < c + 1) half one (by omega)
  have last := lnEnds_mono ha large two (by omega)
  have k0 : (0 : ℚ) ≤ k := Nat.cast_nonneg k
  simp only [rounded, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq]
  exact ⟨⟨⟨ha, hab⟩, large⟩, low.trans (by linarith [mul_le_mul_of_nonneg_left first.1 k0]), (mul_le_mul_of_nonneg_left last.2 k0).trans high⟩

namespace Weighs
open LerProof (force force_eq)
variable {den k s : ℕ} {M : Noise.Shares}

/-- `only`, for the kernel -/
noncomputable def keep (m : ℕ) (r : List (ℕ × ℕ)) : List (ℕ × ℕ) := List.rec [] (fun a _ ih => Bool.rec (a :: ih) ih (Nat.beq (Nat.land a.1 m) 0)) r
@[inherit_doc keep]
noncomputable def keeps (m : ℕ) (M : Noise.Shares) : Noise.Shares := List.rec [] (fun r _ ih => List.rec ih (fun a t _ => (a :: t) :: ih) (keep m r)) M
/-- The sum of the shares -/
noncomputable def total (r : List (ℕ × ℕ)) : ℕ := List.rec 0 (fun a _ ih => Nat.add a.2 ih) r
/-- `products` for an edge that is in all of these errors, times `x` and `y` -/
noncomputable def gather (den : ℕ) (M : Noise.Shares) : (x y : ℕ) → (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun x y next => next x y) (fun r _ ih x y next => force (total r) fun t =>
    Bool.rec (force (Nat.mul x (Nat.sub den (Nat.mul 2 t))) fun x => force (Nat.mul y den) fun y => ih x y next) (ih x y next) (Nat.beq t 0)) M

theorem keep_is (m : ℕ) (r : List (ℕ × ℕ)) : keep m r = r.filter fun a => !Nat.beq (a.1 &&& m) 0 := by
  induction r with
  | nil => rfl
  | cons a r ih =>
    rw [List.filter_cons, ← ih]
    show @Bool.rec (fun _ => List (ℕ × ℕ)) (a :: keep m r) (keep m r) (Nat.beq (a.1 &&& m) 0) = _
    cases Nat.beq (a.1 &&& m) 0 <;> rfl

theorem keeps_is (m : ℕ) (M : Noise.Shares) : keeps m M = only m M := by
  induction M with
  | nil => rfl
  | cons r M ih =>
    unfold only at ih ⊢
    rw [List.map_cons, List.filter_cons, ← ih, ← keep_is]
    show @List.rec (ℕ × ℕ) (fun _ => Noise.Shares) (keeps m M) (fun a t _ => (a :: t) :: keeps m M) (keep m r) = _
    cases keep m r <;> rfl

theorem gather_is {i : ℕ} {next : ℕ → ℕ → Bool} : ∀ {M : Noise.Shares}, (∀ r ∈ M, ∀ a ∈ r, a.1.testBit i = true) → ∀ x y,
    gather den M x y next = next (x * (products den i M).1) (y * (products den i M).2)
  | [], _, x, y => by simp [gather, products]
  | r :: M, h, x, y => by
    rw [List.forall_mem_cons] at h
    have sum : total r = (r.map fun a => if a.1.testBit i then a.2 else 0).sum := by
      have all := h.1
      clear h
      induction r with
      | nil => rfl
      | cons a r ih =>
        rw [List.forall_mem_cons] at all
        rw [List.map_cons, List.sum_cons, if_pos all.1, ← ih all.2]; rfl
    have step : products den i (r :: M) = if total r = 0 then products den i M else ((den - 2 * total r) * (products den i M).1, den * (products den i M).2) := by rw [sum]; rfl
    show force (total r) (fun t => @Bool.rec (fun _ => Bool) (force (Nat.mul x (Nat.sub den (Nat.mul 2 t))) fun x => force (Nat.mul y den) fun y => gather den M x y next)
      (gather den M x y next) (Nat.beq t 0)) = _
    rw [step, force_eq, LerProof.Syndromes.sel_rec, force_eq, force_eq]
    by_cases zero : total r = 0
    · rw [if_pos (by simp [zero]), if_pos zero, gather_is h.2]
    · rw [if_neg (by simp [zero]), if_neg zero, gather_is h.2]
      show next (x * (den - 2 * total r) * _) (y * den * _) = _
      rw [Nat.mul_assoc, Nat.mul_assoc]

/-- The edges `lo`, …, `lo + 2^d − 1`, where `l` has the weights from `lo` on, and then `next` for the other weights -/
noncomputable def shortIn (s den k : ℕ) : (d lo : ℕ) → Noise.Shares → List ℕ → (List ℕ → Bool) → Bool
  | 0, _, M, l, next => List.rec true (fun w t _ => gather den M 1 1 fun x y => force (Nat.sub y x) fun a => force (Nat.mul 2 y) fun b =>
      Bool.rec false (Bool.rec false (force (Nat.div (Nat.mul a (Nat.pow 2 s)) b) fun c => Bool.rec false (next t) (roundedShort s k w c)) (Nat.blt a b)) (Nat.blt 0 a)) l
  | d + 1, lo, M, l, next =>
    force (Nat.shiftLeft (Nat.sub (Nat.pow 2 (Nat.pow 2 d)) 1) lo) fun m => force (Nat.add lo (Nat.pow 2 d)) fun hi => force (Nat.shiftLeft (Nat.sub (Nat.pow 2 (Nat.pow 2 d)) 1) hi) fun m' =>
      shortIn s den k d lo (keeps m M) l fun l => shortIn s den k d hi (keeps m' M) l next

private theorem inside (d lo : ℕ) {j : ℕ} (hj : j < 2 ^ d) : ((2 ^ 2 ^ d - 1) <<< lo).testBit (lo + j) = true := by
  rw [Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]; simp [hj]

private theorem alone {lo : ℕ} : ∀ r ∈ only ((2 ^ 2 ^ 0 - 1) <<< lo) M, ∀ a ∈ r, a.1.testBit lo = true := by
  intro r hr a ha
  obtain ⟨r', _, rfl⟩ := List.mem_map.1 (List.mem_of_mem_filter hr)
  have := (List.mem_filter.1 ha).2
  by_contra no
  have : a.1 &&& 1 <<< lo ≠ 0 := fun e => by simp [e] at this
  refine this (Nat.eq_of_testBit_eq fun i => ?_)
  rw [Nat.testBit_and, Nat.one_shiftLeft, Nat.testBit_two_pow, Nat.zero_testBit]
  by_cases e : lo = i
  · subst e; simp [Bool.eq_false_iff.2 no]
  · simp [e]

theorem shortIn_right : ∀ {d lo : ℕ} {M : Noise.Shares} {l : List ℕ} {next : List ℕ → Bool}, (d = 0 → ∀ r ∈ M, ∀ a ∈ r, a.1.testBit lo = true) →
    shortIn s den k d lo M l next = true → (∀ i w, i < 2 ^ d → l[i]? = some w →
      rounded k w ((products den (lo + i) M).2 - (products den (lo + i) M).1) (2 * (products den (lo + i) M).2) = true) ∧ (l.drop (2 ^ d) = [] ∨ next (l.drop (2 ^ d)) = true)
  | 0, _, _, [], _, _, _ => ⟨fun _ _ _ h => by simp at h, .inl rfl⟩
  | 0, lo, M, w :: t, next, one, h => by
    change gather den M 1 1 _ = true at h
    rw [gather_is (one rfl), Nat.one_mul, Nat.one_mul, force_eq, force_eq] at h
    simp only [force_eq, LerProof.Syndromes.if_true', Nat.blt_eq] at h
    obtain ⟨pos, less, h, more⟩ := h
    refine ⟨fun i v hi hv => ?_, .inr more⟩
    obtain rfl : i = 0 := by simpa using hi
    cases hv
    exact rounded_short pos less h
  | d + 1, lo, M, l, next, _, h => by
    rw [shortIn, force_eq, force_eq, force_eq, keeps_is, keeps_is] at h
    change shortIn s den k d lo (only ((2 ^ 2 ^ d - 1) <<< lo) M) l (fun l => shortIn s den k d (lo + 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (lo + 2 ^ d)) M) l next) = true at h
    obtain ⟨low, h⟩ := shortIn_right (fun e => by subst e; exact alone) h
    have high : (∀ i w, i < 2 ^ d → (l.drop (2 ^ d))[i]? = some w →
        rounded k w ((products den (lo + 2 ^ d + i) M).2 - (products den (lo + 2 ^ d + i) M).1) (2 * (products den (lo + 2 ^ d + i) M).2) = true) ∧
        ((l.drop (2 ^ d)).drop (2 ^ d) = [] ∨ next ((l.drop (2 ^ d)).drop (2 ^ d)) = true) := by
      rcases h with none | h
      · rw [none]; exact ⟨fun i w _ h => by simp at h, .inl (by simp)⟩
      · obtain ⟨h, more⟩ := shortIn_right (fun e => by subst e; exact alone) h
        exact ⟨fun i w hi hw => by have := h i w hi hw; rwa [products_only (inside d _ hi)] at this, more⟩
    rw [List.drop_drop, ← two_mul, ← pow_succ'] at high
    refine ⟨fun i w hi hw => ?_, high.2⟩
    rw [pow_succ] at hi
    by_cases small : i < 2 ^ d
    · have := low i w small hw
      rwa [products_only (inside d _ small)] at this
    · have := high.1 (i - 2 ^ d) w (by omega) (by rw [List.getElem?_drop, show 2 ^ d + (i - 2 ^ d) = i by omega, hw])
      rwa [show lo + 2 ^ d + (i - 2 ^ d) = lo + i by omega] at this

/-- **All weights**, from the first `s` binary digits of the probability of each edge.  There can be `2^(d + 1)` edges. -/
theorem sharp_short (s d : ℕ) {l : List ℕ} (h : shortIn s den k (d + 1) 0 M l List.isEmpty = true) : sharp den M k l = true := by
  refine List.all_eq_true.2 fun e he => ?_
  have hi := List.mem_zipIdx_iff_getElem?.1 he
  have less : e.2 < l.length := (List.getElem?_eq_some_iff.1 hi).1
  obtain ⟨all, none⟩ := shortIn_right (by simp) h
  have many : l.length ≤ 2 ^ (d + 1) := List.drop_eq_nil_iff.1 (none.elim id List.isEmpty_iff.1)
  have := all e.2 e.1 (less.trans_le many) hi
  rwa [Nat.zero_add] at this
end Weighs

/-- `2^20·ln 999` -/
example : rounded 1048576 7242257 1 1000 = true := rounded_short (s := 100) (by decide) (by decide) (by decide +kernel)
/-- Here the logarithm times `2^20` is `8799585.498919`, and 10 binary digits are too few. -/
example : (roundedShort 100 1048576 8799585 (212471251 * 2 ^ 100 / 937500000000), roundedShort 10 1048576 8799585 (212471251 * 2 ^ 10 / 937500000000)) = (true, false) := by
  decide +kernel
end LogicalQ
