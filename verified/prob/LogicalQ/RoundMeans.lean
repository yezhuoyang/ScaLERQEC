import LogicalQ.SpectrumDigits
/-!
# Rounds with the same noise, and which of them have the same result

A round measures all checks, and all rounds have the same noise.  Bit `i` of `δ` says whether the round `i` has the same result as the one before it.  An error changes only two of these bits: that of its
own round, and that of the next one.  So what happens in a run of equal results has nothing to do with another run, if a round lies between them:

    ℙ[ δ₁ = δ₂ = 0 ∧ δ₄ = 0 ] = ℙ[ δ₁ = δ₂ = 0 ]·ℙ[ δ₁ = 0 ]

* `over f x W v` is the mean of `f` over what the errors at the places `W` flip, together with `v`.  With an event it is `likely`.
* `rounds D R N` are the places of `N` rounds, where `R` are those of one round: its first `D` bits are about this round, and the next `D` bits about the next one.
* `G` goes from one round to the next, and `over_rounds` says that it is the mean over all rounds.
* `allZero_runs`: a probability for some rounds is the product over their runs.  Each run has its own table `runTable`, and this one is short.
-/
namespace LogicalQ.Noise.RoundMeans
open Spectrum Curves

/-! ## Means -/
section
variable {R : Type*} [CommRing R]
/-- The mean of `f`: each place has one of its errors with the probability `share·x`, or none. -/
def over (f : ℕ → R) (x : R) : Shares → ℕ → R
  | [], v => f v
  | c :: W, v => over f x W v + x * (c.map fun a => (a.2 : R) * (over f x W (v ^^^ a.1) - over f x W v)).sum

variable {f g : ℕ → R} {x : R}
theorem likely_over (E : ℕ → Bool) (x : R) : ∀ (W : Shares) (v : ℕ), likely E x W v = over (fun v => if E v then 1 else 0) x W v
  | [], _ => rfl
  | c :: W, v => by simp only [likely, over, likely_over E x W]
theorem over_const (b : R) (x : R) : ∀ (W : Shares) (v : ℕ), over (fun _ => b) x W v = b
  | [], _ => rfl
  | c :: W, v => by simp [over, over_const b x W]
theorem over_add (f g : ℕ → R) (x : R) : ∀ (W : Shares) (v : ℕ), over (fun v => f v + g v) x W v = over f x W v + over g x W v
  | [], _ => rfl
  | c :: W, v => by
    have : ∀ c : List (ℕ × ℕ), (c.map fun a => (a.2 : R) * (over f x W (v ^^^ a.1) + over g x W (v ^^^ a.1) - (over f x W v + over g x W v))).sum =
        (c.map fun a => (a.2 : R) * (over f x W (v ^^^ a.1) - over f x W v)).sum + (c.map fun a => (a.2 : R) * (over g x W (v ^^^ a.1) - over g x W v)).sum := fun c => by
      rw [← List.sum_map_add]; exact congrArg _ (List.map_congr_left fun a _ => by ring)
    simp only [over, over_add f g x W, this]; ring
theorem over_mul (b : R) (f : ℕ → R) (x : R) : ∀ (W : Shares) (v : ℕ), over (fun v => b * f v) x W v = b * over f x W v
  | [], _ => rfl
  | c :: W, v => by
    have : ∀ c : List (ℕ × ℕ), (c.map fun a => (a.2 : R) * (b * over f x W (v ^^^ a.1) - b * over f x W v)).sum = b * (c.map fun a => (a.2 : R) * (over f x W (v ^^^ a.1) - over f x W v)).sum := fun c => by
      rw [← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun a _ => by ring)
    simp only [over, over_mul b f x W, this]; ring
theorem over_sum {α : Type*} (l : List α) (a : α → R) (f : α → ℕ → R) (x : R) (W : Shares) (v : ℕ) :
    over (fun v => (l.map fun i => a i * f i v).sum) x W v = (l.map fun i => a i * over (f i) x W v).sum := by
  induction l with
  | nil => simpa using over_const (0 : R) x W v
  | cons i l ih => simp only [List.map_cons, List.sum_cons]; rw [over_add, over_mul, ih]
/-- The places `W'` come first, and then `W`. -/
theorem over_append (f : ℕ → R) (x : R) (W' : Shares) : ∀ (W : Shares) (v : ℕ), over f x (W ++ W') v = over (over f x W') x W v
  | [], _ => rfl
  | c :: W, v => by simp only [List.cons_append, over, over_append f x W' W]
/-- What the errors flip is moved by `φ`. -/
def moved (φ : ℕ → ℕ) (W : Shares) : Shares := W.map fun c => c.map fun a => (φ a.1, a.2)
theorem over_moved {φ : ℕ → ℕ} (hφ : ∀ a b, φ (a ^^^ b) = φ a ^^^ φ b) (f : ℕ → R) (x : R) (w : ℕ) : ∀ (W : Shares) (v : ℕ), over f x (moved φ W) (φ v ^^^ w) = over (fun u => f (φ u ^^^ w)) x W v
  | [], _ => rfl
  | c :: W, v => by
    have ih := over_moved hφ f x w W
    have : ∀ a, φ v ^^^ w ^^^ φ a = φ (v ^^^ a) ^^^ w := fun a => by rw [hφ]; ac_rfl
    simp only [moved, List.map_cons, over, List.map_map, Function.comp_def, this] at ih ⊢
    simp only [ih]
/-- The mean from `w` on -/
theorem over_from (f : ℕ → R) (x : R) (W : Shares) (w : ℕ) : over f x W w = over (fun u => f (u ^^^ w)) x W 0 := by
  have := over_moved (φ := id) (fun _ _ => rfl) f x w W 0
  simpa [moved] using this
theorem over_congr (h : ∀ v, f v = g v) (W : Shares) (v : ℕ) : over f x W v = over g x W v := by rw [funext h]
end

/-- No error at the place `c`, or one of its errors -/
theorem over_cons (f : ℕ → ℝ) (x : ℝ) (c : List (ℕ × ℕ)) (W : Shares) (v : ℕ) : over f x (c :: W) v = (1 - rate c * x) * over f x W v + x * (c.map fun a => (a.2 : ℝ) * over f x W (v ^^^ a.1)).sum := by
  rw [over]
  induction c with
  | nil => simp [rate]
  | cons a c ih =>
    simp only [List.map_cons, List.sum_cons, rate, Nat.cast_add] at ih ⊢
    linear_combination ih

/-- **A larger function has a larger mean**, if the shares are probabilities. -/
theorem over_mono {f g : ℕ → ℝ} {x : ℝ} (x0 : 0 ≤ x) (h : ∀ v, f v ≤ g v) : ∀ {W : Shares}, (∀ c ∈ W, rate c * x ≤ 1) → ∀ v, over f x W v ≤ over g x W v
  | [], _, v => h v
  | c :: W, small, v => by
    have ih := over_mono x0 h (List.forall_mem_cons.1 small).2
    have one := (List.forall_mem_cons.1 small).1
    rw [over_cons, over_cons]
    refine add_le_add (mul_le_mul_of_nonneg_left (ih v) (by linarith)) (mul_le_mul_of_nonneg_left ?_ x0)
    exact List.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (ih _) (Nat.cast_nonneg _)

/-! ## The rounds -/

/-- `δ` for the first `N` rounds: is the part number `i` of `v` with `D` bits 0? -/
def zeroParts (D : ℕ) : ℕ → ℕ → List Bool
  | 0, _ => []
  | N + 1, v => Nat.beq (v % 2 ^ D) 0 :: zeroParts D N (v / 2 ^ D)
/-- The places of `N` rounds.  Only the first `D·N` bits are looked at. -/
def rounds (D : ℕ) (R : Shares) (N : ℕ) : Shares := (List.range N).flatMap fun u => moved (fun a => Nat.shiftLeft a (D * u) % 2 ^ (D * N)) R

variable {D : ℕ} {R : Shares} {x : ℝ}
/-- The mean of `F(δ)`, from one round to the next.  In `u`, the errors of the round before are there, too. -/
noncomputable def G (D : ℕ) (R : Shares) (x : ℝ) : ℕ → (List Bool → ℝ) → ℕ → ℝ
  | 0, F, _ => F []
  | N + 1, F, c => over (fun u => G D R x N (fun z => F (Nat.beq (u % 2 ^ D) 0 :: z)) (u / 2 ^ D)) x R c

theorem zeroParts_mod : ∀ (N v : ℕ), zeroParts D N (v % 2 ^ (D * N)) = zeroParts D N v
  | 0, _ => rfl
  | N + 1, v => by
    have e : 2 ^ (D * (N + 1)) = 2 ^ D * 2 ^ (D * N) := by rw [← pow_add]; congr 1; ring
    rw [zeroParts, zeroParts, e, Nat.mod_mul_right_mod, Nat.mod_mul_right_div_self, zeroParts_mod N]
theorem zeroParts_length : ∀ (N v : ℕ), (zeroParts D N v).length = N
  | 0, _ => rfl
  | N + 1, v => by rw [zeroParts, List.length_cons, zeroParts_length N]

/-- The same places without a limit -/
def free (D : ℕ) (R : Shares) (N : ℕ) : Shares := (List.range N).flatMap fun u => moved (fun a => Nat.shiftLeft a (D * u)) R
theorem moved_moved (φ χ : ℕ → ℕ) (W : Shares) : moved φ (moved χ W) = moved (fun a => φ (χ a)) W := by simp [moved, List.map_map, Function.comp_def]
theorem moved_append (φ : ℕ → ℕ) (W W' : Shares) : moved φ (W ++ W') = moved φ W ++ moved φ W' := by simp [moved]
theorem moved_flatMap {α : Type*} (φ : ℕ → ℕ) (l : List α) (W : α → Shares) : moved φ (l.flatMap W) = l.flatMap fun a => moved φ (W a) := by simp [moved, List.map_flatMap]
theorem rounds_free (N : ℕ) : rounds D R N = moved (· % 2 ^ (D * N)) (free D R N) := by simp only [rounds, free, moved_flatMap, moved_moved]
theorem free_succ (N : ℕ) : free D R (N + 1) = R ++ moved (fun a => Nat.shiftLeft a D) (free D R N) := by
  rw [free, List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map]
  congr 1
  · simp [moved]
  · rw [free, moved_flatMap]
    refine List.flatMap_congr fun u _ => ?_
    rw [moved_moved]
    refine congrArg (moved · R) (funext fun a => ?_)
    simp only [Nat.shiftLeft_eq', ← Nat.shiftLeft_add]
    rfl

theorem shift_div (a k : ℕ) : Nat.shiftRight a k = a / 2 ^ k := Nat.shiftRight_eq_div_pow a k
theorem div_xor (a b k : ℕ) : (a ^^^ b) / 2 ^ k = a / 2 ^ k ^^^ b / 2 ^ k := by simp only [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib]
theorem shift_xor (k a b : ℕ) : Nat.shiftLeft (a ^^^ b) k = Nat.shiftLeft a k ^^^ Nat.shiftLeft b k := by simp only [Nat.shiftLeft_eq', Nat.shiftLeft_xor_distrib]

/-- **The mean over all rounds, one round after the other** -/
theorem over_free (F : List Bool → ℝ) : ∀ (N c : ℕ), over (fun v => F (zeroParts D N v)) x (free D R N) c = G D R x N F c
  | 0, c => rfl
  | N + 1, c => by
    rw [free_succ, over_append, G]
    refine over_congr (fun u => ?_) R c
    have split : Nat.shiftLeft (u / 2 ^ D) D ^^^ u % 2 ^ D = u := by
      refine Nat.eq_of_testBit_eq fun i => ?_
      rw [Nat.testBit_xor, Nat.shiftLeft_eq', Nat.testBit_shiftLeft, Nat.testBit_div_two_pow, Nat.testBit_mod_two_pow]
      by_cases h : i < D
      · simp [h, show ¬ D ≤ i by omega]
      · simp [h, show D ≤ i by omega, show i - D + D = i by omega]
    have := over_moved (φ := fun a => Nat.shiftLeft a D) (shift_xor D) (fun v => F (zeroParts D (N + 1) v)) x (u % 2 ^ D) (free D R N) (u / 2 ^ D)
    simp only [split] at this
    rw [this, ← over_free]
    refine over_congr (fun w => ?_) _ _
    have low : (Nat.shiftLeft w D ^^^ u % 2 ^ D) % 2 ^ D = u % 2 ^ D := by
      rw [Nat.xor_mod_two_pow, Nat.shiftLeft_eq', Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.zero_xor, Nat.mod_mod]
    have high : (Nat.shiftLeft w D ^^^ u % 2 ^ D) / 2 ^ D = w := by
      rw [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib, Nat.shiftLeft_eq', Nat.shiftLeft_shiftRight, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (Nat.mod_lt _ (by positivity)), Nat.xor_zero]
    show F (zeroParts D (N + 1) _) = F (_ :: zeroParts D N w)
    rw [zeroParts, low, high]
theorem over_rounds (F : List Bool → ℝ) (N : ℕ) : over (fun v => F (zeroParts D N v)) x (rounds D R N) 0 = G D R x N F 0 := by
  rw [rounds_free, ← over_free]
  have := over_moved (φ := (· % 2 ^ (D * N))) (fun a b => Nat.xor_mod_two_pow) (fun v => F (zeroParts D N v)) x 0 (free D R N) 0
  simpa only [Nat.zero_mod, Nat.xor_zero, zeroParts_mod] using this

/-! ## From one round to the next -/

theorem G_congr {F F' : List Bool → ℝ} : ∀ {N c : ℕ}, (∀ z : List Bool, z.length = N → F z = F' z) → G D R x N F c = G D R x N F' c
  | 0, _, h => h [] rfl
  | N + 1, c, h => over_congr (fun u => G_congr fun z hz => h _ (by rw [List.length_cons, hz])) R c
theorem G_sum {α : Type*} (l : List α) (a : α → ℝ) (F : α → List Bool → ℝ) : ∀ (N c : ℕ), G D R x N (fun z => (l.map fun i => a i * F i z).sum) c = (l.map fun i => a i * G D R x N (F i) c).sum
  | 0, _ => rfl
  | N + 1, c => by simp only [G]; rw [← over_sum]; exact over_congr (fun u => G_sum l a _ N _) R c
theorem G_const (b : ℝ) : ∀ N c : ℕ, G D R x N (fun _ => b) c = b
  | 0, _ => rfl
  | N + 1, c => by simp only [G, G_const b N]; exact over_const b x R c
theorem G_mono {F F' : List Bool → ℝ} (x0 : 0 ≤ x) (small : ∀ c ∈ R, rate c * x ≤ 1) : ∀ {N c : ℕ}, (∀ z : List Bool, z.length = N → F z ≤ F' z) → G D R x N F c ≤ G D R x N F' c
  | 0, _, h => h [] rfl
  | N + 1, c, h => over_mono x0 (fun u => G_mono x0 small fun z hz => h _ (by rw [List.length_cons, hz])) small c
/-- Later rounds change nothing. -/
theorem G_take (F : List Bool → ℝ) : ∀ {M N : ℕ} (_ : M ≤ N) (c : ℕ), G D R x N (fun z => F (z.take M)) c = G D R x M F c
  | 0, N, _, c => by simp only [List.take_zero]; exact G_const _ N c
  | M + 1, 0, h, _ => absurd h (by omega)
  | M + 1, N + 1, h, c => by
    simp only [G, List.take_succ_cons]
    exact over_congr (fun u => G_take (fun z => F (_ :: z)) (Nat.le_of_succ_le_succ h) _) R c

/-! ## Runs -/

/-- `δᵢ = 0` for all `i` with `S[i]` -/
def allZero : List Bool → List Bool → Bool
  | [], _ => true
  | false :: S, _ :: z => allZero S z
  | true :: S, b :: z => b && allZero S z
  | _ :: S, [] => false && allZero S []
/-- Its probability, if the round before the first one has flipped `c` -/
noncomputable def V (D : ℕ) (R : Shares) (x : ℝ) (S : List Bool) (c : ℕ) : ℝ := G D R x S.length (fun z => if allZero S z then 1 else 0) c
theorem V_nil (c : ℕ) : V D R x [] c = 1 := by simp [V, G, allZero]
theorem V_true (S : List Bool) (c : ℕ) : V D R x (true :: S) c = over (fun u => if u % 2 ^ D = 0 then V D R x S (u / 2 ^ D) else 0) x R c := by
  refine over_congr (fun u => ?_) R c
  by_cases h : u % 2 ^ D = 0
  · simp only [h, if_true, V, allZero, Nat.beq_refl, Bool.true_and]
  · have : Nat.beq (u % 2 ^ D) 0 = false := by rw [Bool.eq_false_iff]; simpa using h
    simp only [h, if_false, allZero, this, Bool.false_and, Bool.false_eq_true]
    exact G_const 0 _ _
theorem V_false (S : List Bool) (c : ℕ) : V D R x (false :: S) c = over (fun u => V D R x S (u / 2 ^ D)) x R c := over_congr (fun _ => rfl) R c
/-- After a round that nobody asks for, what was before it does not matter. -/
theorem V_after (S : List Bool) {c : ℕ} (hc : c < 2 ^ D) : V D R x (false :: S) c = V D R x (false :: S) 0 := by
  rw [V_false, V_false, over_from]
  refine over_congr (fun u => ?_) R 0
  rw [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib, Nat.shiftRight_eq_div_pow c, Nat.div_eq_of_lt hc, Nat.xor_zero, Nat.shiftRight_eq_div_pow]
/-- Each error of a round is about this round and the next one. -/
def TwoRounds (D : ℕ) (R : Shares) : Prop := ∀ r ∈ R, ∀ a ∈ r, a.1 < 2 ^ (2 * D)
/-- Only what the errors can flip counts. -/
theorem over_below {x : ℝ} {f g : ℕ → ℝ} {k : ℕ} (h : ∀ v < 2 ^ k, f v = g v) : ∀ {W : Shares} (_ : ∀ r ∈ W, ∀ a ∈ r, a.1 < 2 ^ k) {v : ℕ} (_ : v < 2 ^ k), over f x W v = over g x W v
  | [], _, v, hv => h v hv
  | c :: W, low, v, hv => by
    obtain ⟨here, low⟩ := List.forall_mem_cons.1 low
    have ih := fun {v} (hv : v < 2 ^ k) => over_below (x := x) h low hv
    rw [over, over, ih hv]
    congr 2
    exact congrArg _ (List.map_congr_left fun a ha => by rw [ih (Nat.xor_lt_two_pow hv (here a ha))])
theorem next_small {u : ℕ} (hu : u < 2 ^ (2 * D)) : u / 2 ^ D < 2 ^ D := by
  rw [Nat.div_lt_iff_lt_mul (by positivity), ← pow_add]; rwa [two_mul] at hu
variable (two : TwoRounds D R)
include two
/-- A run ends where nobody asks for a round. -/
theorem V_run (S : List Bool) : ∀ (L : ℕ) {c : ℕ}, c < 2 ^ D → V D R x (List.replicate L true ++ false :: S) c = V D R x (List.replicate L true) c * V D R x (false :: S) 0
  | 0, c, hc => by simp only [List.replicate_zero, List.nil_append]; rw [V_nil, one_mul, V_after S hc]
  | L + 1, c, hc => by
    simp only [List.replicate_succ, List.cons_append]
    rw [V_true, V_true, mul_comm, ← over_mul]
    refine over_below (k := 2 * D) (fun u hu => ?_) two (hc.trans_le (Nat.pow_le_pow_right two_pos (by omega)))
    split_ifs
    · rw [V_run S L (next_small hu), mul_comm]
    · rw [mul_zero]
theorem V_run' (S : List Bool) (L : ℕ) : V D R x (false :: List.replicate L true ++ false :: S) 0 = V D R x (false :: List.replicate L true) 0 * V D R x (false :: S) 0 := by
  rw [List.cons_append, V_false, V_false, mul_comm, ← over_mul]
  refine over_below (k := 2 * D) (fun u hu => ?_) two (by positivity)
  rw [V_run two S L (next_small hu), mul_comm]
omit two

/-- The runs of a list: `(first, how long)`, where `first` says whether it begins with the first round of all.  One of the length 0 counts nothing. -/
def runs : Bool → ℕ → List Bool → List (Bool × ℕ)
  | b, L, [] => if L = 0 then [] else [(b, L)]
  | b, L, true :: S => runs b (L + 1) S
  | b, L, false :: S => if L = 0 then runs false 0 S else (b, L) :: runs false 0 S
/-- The probability for one run -/
noncomputable def P (D : ℕ) (R : Shares) (x : ℝ) (k : Bool × ℕ) : ℝ := V D R x (if k.1 then List.replicate k.2 true else false :: List.replicate k.2 true) 0
theorem P_none (b : Bool) : P D R x (b, 0) = 1 := by cases b <;> simp [P, V_nil, V_false, over_const]

include two in
theorem V_runs : ∀ (S : List Bool) (b : Bool) (L : ℕ), V D R x (if b then List.replicate L true ++ S else false :: List.replicate L true ++ S) 0 = ((runs b L S).map (P D R x)).prod
  | [], b, L => by
    rw [runs]; split_ifs with h h0 h0
    · simp [h0, V_nil]
    · simp [P, h]
    · simp [h0, V_false, V_nil, over_const]
    · have : b = false := by simpa using h
      simp [P, this]
  | true :: S, b, L => by
    have ih := V_runs S b (L + 1)
    rw [runs, ← ih, List.replicate_succ']
    simp
  | false :: S, b, L => by
    have ih := V_runs S false 0
    simp only [Bool.false_eq_true, if_false, List.replicate_zero, List.cons_append, List.nil_append] at ih
    have main : V D R x (if b then List.replicate L true ++ false :: S else false :: List.replicate L true ++ false :: S) 0 = P D R x (b, L) * ((runs false 0 S).map (P D R x)).prod := by
      rw [← ih, P]
      cases b
      · simpa using V_run' two S L
      · simpa using V_run two S L (Nat.two_pow_pos D)
    rw [main, runs]
    split_ifs with h
    · rw [h, P_none, one_mul]
    · rw [List.map_cons, List.prod_cons]
include two in
/-- **Runs with a round between them are independent.** -/
theorem allZero_runs (S : List Bool) : V D R x S 0 = ((runs true 0 S).map (P D R x)).prod := by simpa using V_runs two S true 0

/-! ## The table of a run -/

/-- The places for a run: its own rounds, and the one before it, if there is one -/
def runTable (D : ℕ) (R : Shares) (k : Bool × ℕ) : Shares :=
  (if k.1 then [] else moved (fun a => Nat.shiftRight a D % 2 ^ (D * k.2)) R) ++ rounds D R k.2

theorem all_replicate : ∀ (L v : ℕ), allZero (List.replicate L true) (zeroParts D L v) = quiet (D * L) v
  | 0, v => by simp [allZero, zeroParts, quiet, Nat.mod_one]
  | L + 1, v => by
    have e : 2 ^ (D * (L + 1)) = 2 ^ D * 2 ^ (D * L) := by rw [← pow_add]; congr 1; ring
    rw [List.replicate_succ, zeroParts, allZero, all_replicate L, quiet, quiet, Bool.eq_iff_iff, Bool.and_eq_true]
    simp only [Nat.beq_eq]
    rw [e, Nat.mod_mul]
    constructor
    · rintro ⟨h, h'⟩; rw [h, h', Nat.mul_zero]
    · intro h
      obtain ⟨h1, h2⟩ := Nat.add_eq_zero_iff.1 h
      exact ⟨h1, (Nat.mul_eq_zero.1 h2).resolve_left (by positivity)⟩

/-- **The probability for a run is that of its table**: none of its `D·L` bits is flipped. -/
theorem P_table (k : Bool × ℕ) : P D R x k = likely (quiet (D * k.2)) x (runTable D R k) 0 := by
  obtain ⟨b, L⟩ := k
  have own (c : ℕ) (hc : c % 2 ^ (D * L) = c) : over (fun v => if quiet (D * L) v then (1 : ℝ) else 0) x (rounds D R L) c = V D R x (List.replicate L true) c := by
    have := over_moved (φ := (· % 2 ^ (D * L))) (fun a b => Nat.xor_mod_two_pow) (fun v => if quiet (D * L) v then (1 : ℝ) else 0) x 0 (free D R L) c
    simp only [Nat.xor_zero, hc] at this
    rw [rounds_free, this, V, List.length_replicate, ← over_free]
    refine over_congr (fun v => ?_) _ _
    rw [all_replicate]; simp [quiet]
  rw [likely_over]
  cases b
  · simp only [runTable, P, Bool.false_eq_true, if_false]
    rw [over_append, V_false]
    have := over_moved (φ := fun a => Nat.shiftRight a D % 2 ^ (D * L)) (fun a b => by simp only [shift_div, div_xor, Nat.xor_mod_two_pow])
      (over (fun v => if quiet (D * L) v then (1 : ℝ) else 0) x (rounds D R L)) x 0 R 0
    simp only [Nat.xor_zero, shift_div, Nat.zero_div, Nat.zero_mod] at this ⊢
    rw [this]
    refine over_congr (fun u => ?_) R 0
    rw [own _ (Nat.mod_mod _ _)]
    -- only the first `D·L` bits of what comes before count
    rw [V, V, List.length_replicate, ← over_free, ← over_free, over_from, over_from (w := _ % _)]
    refine over_congr (fun w => ?_) _ 0
    rw [← zeroParts_mod L (w ^^^ _), ← zeroParts_mod L (w ^^^ _ % _), Nat.xor_mod_two_pow, Nat.xor_mod_two_pow, Nat.mod_mod]
  · simp only [runTable, P, if_true, List.nil_append]
    exact (own 0 (Nat.zero_mod _)).symm
end LogicalQ.Noise.RoundMeans
