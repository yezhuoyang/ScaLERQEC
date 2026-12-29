import LogicalQ.SpectrumCurve
/-!
# How often a shot is kept, for every p

    0 ≤ p ≤ 1/200
    { (1 − p)³⁷⁵·(1 + 49·p + 1868·p² + …) ≤ ℙ[ d = 0 ] ≤ (1 − p)³⁷⁵·(1 + 49.1·p + 1869·p² + … + 9.1·10⁸·p⁷) }

The parameter stays a variable.  Both ends are written as in `LogicalQ.Curve`: `P₀·Σ Hₖ·pᵏ`, where all numbers are at least 0.  The lines of the derivation are

1. the program with its noise: the errors `T` flip `∂T`;
2. the first numbers `Nₖ` of `ℙ[ ∂T = 0 ] = P₀·Σ Nₖ·(p/L)ᵏ`, from the digits of one sum;
3. one upper end at the largest p, from one more sum;
4. both ends for every p.

`Experiment.holds_curve` makes the assertion of them, and `Experiment.holds_at` is the same assertion at one p, with numbers as its ends.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves
variable {n : ℕ}

/-! ## The ends, as they are written -/

namespace Noise
def Rate.product : List Rate → Rate
  | [] => .num 1 0
  | a :: l => l.foldl .mul a
theorem Rate.product_at (V : Values) (l : List Rate) : (product l).at V = (l.map (·.at V)).prod := by
  cases l with
  | nil => simp [product, Rate.at]
  | cons a l =>
    rw [product, List.map_cons, List.prod_cons]
    induction l generalizing a with
    | nil => simp
    | cons b l ih => rw [List.foldl_cons, ih, Rate.at, List.map_cons, List.prod_cons, mul_assoc]

/-- `p`, `2·p`, `p/10` or `4·p/15` -/
def Rate.part (x : String) (a b : ℕ) : Rate := if b = 1 then .times a (.name x) else .div (.times a (.name x)) (.num b 0)
theorem Rate.part_at (V : Values) (x : String) (a b : ℕ) : (part x a b).at V = a * V.number x / b := by
  unfold part; split_ifs with h
  · rw [times_at, h, Nat.cast_one, div_one]; rfl
  · rw [Rate.at_div, times_at, Rate.at_num]; rfl
/-- `(1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·…`: each kind of places is `(a, b, how many)` with the rate `a·p/b`. -/
def Rate.none (x : String) (l : List (ℕ × ℕ × ℕ)) : Rate := product (l.map fun k => .pow (.sub (.num 1 0) (part x k.1 k.2.1)) (.num k.2.2 0))
/-- The same rates in the unit `1/L` -/
def kindsAre (L : ℕ) : List (ℕ × ℕ × ℕ) → List (ℕ × ℕ) → Bool
  | [], [] => true
  | (a, b, n) :: l, (ρ, m) :: ks => Nat.blt 0 b && Nat.beq (Nat.mul a L) (Nat.mul ρ b) && Nat.beq n m && kindsAre L l ks
  | _, _ => false
theorem Rate.none_at {V : Values} {x : String} {L : ℕ} (L₀ : 0 < L) : ∀ {l : List (ℕ × ℕ × ℕ)} {ks : List (ℕ × ℕ)}, kindsAre L l ks = true →
    (Rate.none x l).at V = noErrors ks (V.number x / L) := by
  have L' : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.2 L₀.ne'
  suffices h : ∀ {l : List (ℕ × ℕ × ℕ)} {ks : List (ℕ × ℕ)}, kindsAre L l ks = true →
      l.map (fun k => (Rate.pow (.sub (.num 1 0) (part x k.1 k.2.1)) (.num k.2.2 0)).at V) = ks.map fun k => (1 - (k.1 : ℝ) * (V.number x / L)) ^ k.2 by
    intro l ks is
    rw [Rate.none, product_at, List.map_map, noErrors]; exact congrArg _ (h is)
  intro l
  induction l with
  | nil => intro ks is; cases ks with
    | nil => rfl
    | cons _ _ => cases is
  | cons k l ih =>
    intro ks is
    cases ks with
    | nil => cases is
    | cons k' ks =>
      obtain ⟨a, b, n⟩ := k
      obtain ⟨ρ, m⟩ := k'
      simp only [kindsAre, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at is
      obtain ⟨⟨⟨b₀, e⟩, rfl⟩, rest⟩ := is
      rw [List.map_cons, List.map_cons, ih rest]
      have b' : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.2 b₀.ne'
      have e : (a : ℝ) * L = ρ * b := by exact_mod_cast (show a * L = ρ * b from e)
      refine congrArg (· :: _) ?_
      rw [Rate.at_pow, Rate.at_sub, Rate.at_num, part_at, Nat.cast_one]
      congr 2
      rw [← mul_div_assoc, div_eq_div_iff b' L']; linear_combination V.number x * e

/-- `c₀ + c₁·y + c₂·y² + …`, where `(n, d)` is the decimal `n/10^d` -/
def decimals {R : Type*} [DivisionRing R] : List (ℕ × ℕ) → R → R
  | [], _ => 0
  | c :: l, y => (c.1 : R) / 10 ^ c.2 + y * decimals l y
/-- `pᵏ` -/
def Rate.power (x : String) (k : ℕ) : Rate := if k = 1 then .name x else .pow (.name x) (.num k 0)
theorem Rate.power_at (V : Values) (x : String) (k : ℕ) : (power x k).at V = V.number x ^ k := by
  unfold power; split_ifs with h
  · rw [h, pow_one]; rfl
  · rw [Rate.at_pow]; rfl
/-- `c·pᵏ`, and `pᵏ` for c = 1 -/
def Rate.one (x : String) (k : ℕ) (c : ℕ × ℕ) : Rate := if k = 0 then .num c.1 c.2 else if c = (1, 0) then power x k else .mul (.num c.1 c.2) (power x k)
theorem Rate.one_at (V : Values) (x : String) (k : ℕ) (c : ℕ × ℕ) : (one x k c).at V = V.number x ^ k * ((c.1 : ℝ) / 10 ^ c.2) := by
  unfold one; split_ifs with h0 h1
  · rw [h0, pow_zero, one_mul]; rfl
  · rw [power_at, h1]; simp
  · rw [Rate.at_mul, power_at, mul_comm]; rfl
/-- The parts of the sum, without those that are 0 -/
def Rate.powers (x : String) : ℕ → List (ℕ × ℕ) → List Rate
  | _, [] => []
  | k, c :: l => if c.1 = 0 then powers x (k + 1) l else one x k c :: powers x (k + 1) l
theorem Rate.powers_at (V : Values) (x : String) : ∀ (k : ℕ) (l : List (ℕ × ℕ)), ((powers x k l).map (·.at V)).sum = V.number x ^ k * decimals l (V.number x)
  | k, [] => by simp [powers, decimals]
  | k, c :: l => by
    have ih := powers_at V x (k + 1) l
    rw [powers]; split_ifs with h
    · rw [ih, decimals, h, pow_succ]; simp only [Nat.cast_zero]; ring
    · rw [List.map_cons, List.sum_cons, ih, one_at, decimals, pow_succ, mul_add, ← mul_assoc]
/-- **`P₀·(1 + H₁·p + H₂·p² + …)`** -/
def Rate.curve (x : String) (kinds : List (ℕ × ℕ × ℕ)) (H : List (ℕ × ℕ)) : Rate := .mul (.none x kinds) (.total (powers x 0 H))
theorem Rate.curve_at {V : Values} {x : String} {L : ℕ} (L₀ : 0 < L) {l : List (ℕ × ℕ × ℕ)} {ks : List (ℕ × ℕ)} (h : kindsAre L l ks = true) (H : List (ℕ × ℕ)) :
    (Rate.curve x l H).at V = noErrors ks (V.number x / L) * decimals H (V.number x) := by
  rw [curve, Rate.at_mul, none_at L₀ h, total_at, powers_at, pow_zero, one_mul]

/-- The decimals are at most `T_k/L^k` … -/
def below (L : ℕ) : ℕ → List (ℕ × ℕ) → List ℕ → Bool
  | _, [], _ => true
  | k, c :: l, a :: T => Nat.ble (Nat.mul c.1 (Nat.pow L k)) (Nat.mul a (Nat.pow 10 c.2)) && below L (Nat.succ k) l T
  | _, _ :: _, [] => false
/-- … or at least this. -/
def above (L : ℕ) : ℕ → List (ℕ × ℕ) → List ℕ → Bool
  | _, _, [] => true
  | k, c :: l, a :: T => Nat.ble (Nat.mul a (Nat.pow 10 c.2)) (Nat.mul c.1 (Nat.pow L k)) && above L (Nat.succ k) l T
  | _, [], _ :: _ => false

theorem poly_nonneg {x : ℝ} (x0 : 0 ≤ x) : ∀ T : List ℕ, 0 ≤ poly T x
  | [] => le_rfl
  | a :: T => add_nonneg (Nat.cast_nonneg a) (mul_nonneg x0 (poly_nonneg x0 T))
theorem decimals_nonneg {y : ℝ} (y0 : 0 ≤ y) : ∀ l : List (ℕ × ℕ), 0 ≤ decimals l y
  | [] => le_rfl
  | c :: l => add_nonneg (by positivity) (mul_nonneg y0 (decimals_nonneg y0 l))
theorem decimals_le {L : ℕ} (L₀ : 0 < L) {y : ℝ} (y0 : 0 ≤ y) : ∀ {k : ℕ} {l : List (ℕ × ℕ)} {T : List ℕ}, below L k l T = true → y ^ k * decimals l y ≤ (y / L) ^ k * poly T (y / L)
  | k, [], T, _ => by rw [decimals, mul_zero]; exact mul_nonneg (by positivity) (poly_nonneg (by positivity) T)
  | k, c :: l, a :: T, h => by
    simp only [below, Bool.and_eq_true, Nat.ble_eq] at h
    have ih := decimals_le L₀ y0 h.2
    have L' : (0 : ℝ) < L := Nat.cast_pos.2 L₀
    have one : (c.1 : ℝ) / 10 ^ c.2 ≤ a / L ^ k := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      exact_mod_cast (show c.1 * L ^ k ≤ a * 10 ^ c.2 from h.1)
    have := mul_le_mul_of_nonneg_left one (pow_nonneg y0 k)
    rw [decimals, poly]
    calc _ = y ^ k * ((c.1 : ℝ) / 10 ^ c.2) + y ^ Nat.succ k * decimals l y := by rw [pow_succ]; ring
      _ ≤ y ^ k * (a / L ^ k) + (y / L) ^ Nat.succ k * poly T (y / L) := add_le_add this ih
      _ = _ := by rw [pow_succ, div_pow]; ring
theorem le_decimals {L : ℕ} (L₀ : 0 < L) {y : ℝ} (y0 : 0 ≤ y) : ∀ {k : ℕ} {l : List (ℕ × ℕ)} {T : List ℕ}, above L k l T = true → (y / L) ^ k * poly T (y / L) ≤ y ^ k * decimals l y
  | k, l, [], _ => by rw [poly, mul_zero]; exact mul_nonneg (by positivity) (decimals_nonneg y0 l)
  | k, c :: l, a :: T, h => by
    simp only [above, Bool.and_eq_true, Nat.ble_eq] at h
    have ih := le_decimals L₀ y0 h.2
    have L' : (0 : ℝ) < L := Nat.cast_pos.2 L₀
    have one : (a : ℝ) / L ^ k ≤ c.1 / 10 ^ c.2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      exact_mod_cast (show a * 10 ^ c.2 ≤ c.1 * L ^ k from h.1)
    have := mul_le_mul_of_nonneg_left one (pow_nonneg y0 k)
    rw [decimals, poly]
    calc _ = y ^ k * (a / L ^ k) + (y / L) ^ Nat.succ k * poly T (y / L) := by rw [pow_succ, div_pow]; ring
      _ ≤ y ^ k * ((c.1 : ℝ) / 10 ^ c.2) + y ^ Nat.succ k * decimals l y := add_le_add this ih
      _ = _ := by rw [pow_succ]; ring

/-- `P₀·(c₀ + c₁·q + c₂·q² + …)` at the fraction `q` -/
def curveAt (L : ℕ) (kinds H : List (ℕ × ℕ)) (q : ℚ) : ℚ := noErrors kinds (q / L) * decimals H q
theorem decimals_cast (q : ℚ) : ∀ H : List (ℕ × ℕ), ((decimals H q : ℚ) : ℝ) = decimals H (q : ℝ)
  | [] => Rat.cast_zero
  | c :: H => by simp only [decimals]; push_cast; rw [decimals_cast q H]
theorem curveAt_cast (L : ℕ) (kinds H : List (ℕ × ℕ)) (q : ℚ) : ((curveAt L kinds H q : ℚ) : ℝ) = noErrors kinds ((q : ℝ) / L) * decimals H (q : ℝ) := by
  rw [curveAt, Rat.cast_mul, decimals_cast, noErrors, noErrors, ← eq_ratCast (Rat.castHom ℝ), map_list_prod, List.map_map]
  refine congrArg (fun l : List ℝ => l.prod * _) (List.map_congr_left fun k _ => ?_)
  simp

theorem poly_more {x : ℝ} (K : ℕ) : ∀ T : List ℕ, poly (T ++ [K]) x = poly T x + K * x ^ T.length
  | [] => by simp [poly]
  | a :: T => by rw [List.cons_append, poly, poly_more K T, poly, List.length_cons, pow_succ]; ring
end Noise

/-! ## The lines of the derivation -/

/-- What a line of the derivation says. -/
inductive CurveFact
  /-- With the errors `T`, the bits are `∂T`. -/
  | flow
  /-- `ℙ[ ∂T = 0 ] = P₀·Σ Nₖ·(p/L)ᵏ`, and these are the first `Nₖ`. -/
  | numbers (T : List ℕ)
  /-- `ℙ[ ∂T = 0 ] ≤ q` at the largest p -/
  | top (q : Rate)
  /-- `ℙ[ ∂T = 0 ] ⋈ q` -/
  | often (s : Sign) (q : Rate)

/-- What the lines are about: the name of the parameter, the unit `1/L` of the shares, the largest value `1/P`, the kinds of places, and what the errors flip -/
structure Curved where
  x : String
  L : ℕ
  P : ℕ
  kinds : List (ℕ × ℕ × ℕ)
  units : List (ℕ × ℕ)
  shares : Shares

/-- `ℙ[ ∂T = 0 ]` for `D` bits -/
noncomputable def Curved.zeros (c : Curved) (D : ℕ) (p : ℝ) : ℝ := ℙ (c.shares.map (times (p / c.L))) fun T => quiet D T.flips = true

def CurveFact.Holds (e : Experiment n) (f : Found) (c : Curved) (V : Values) : CurveFact → Prop
  | flow => Fact.flow.Holds e f V
  | numbers T => ∃ N : ℕ → ℕ, (∀ k < T.length, N k = T.getD k 0) ∧ Curve (fun x => c.zeros f.asked.bits.length (c.L * x)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ))
  | top q => c.zeros f.asked.bits.length (1 / c.P) ≤ q.at V
  | often s q => s.Holds (c.zeros f.asked.bits.length (V.number c.x)) (q.at V)

/-! ## The rules -/

section
variable {e : Experiment n} {f : Found} {c : Curved} {V : Values} {s w t y v b N B Y K : ℕ} {steps : List Spectrum.Step} {ms T : List ℕ}

/-- From the shares of the table to the errors with their probabilities `kᵢ·t/L` -/
theorem sharesOf_rows {T : List Fault} {N : ℕ} {names : Terms} {L m α β : ℕ} {W : Shares} (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ}
    (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    0 < L ∧ (∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) ∧ (∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ N) ∧ (∀ r ∈ T, r.Fine V) ∧ T.map (Fault.row V) = rowsFor (W.map (times (t / L))) := by
  unfold sharesOf at is
  split_ifs at is with h
  obtain ⟨small, hL, hβ, i4⟩ := h
  obtain ⟨W', h2, rfl⟩ := Option.map_eq_some_iff.1 is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 h2
  have second : T.map (fun r => r.sets.map fun x => (x.1, x.2.at V)) = (W'.map (·.2)).map (times (t / L)) := by
    have := congrArg (List.map Prod.snd) rows
    simpa [List.map_map, Function.comp_def, Fault.row, times] using this
  refine ⟨hL, small, fun r hr x hx => ?_, fine, ?_⟩
  · have : times (t / L) r ∈ T.map fun r => r.sets.map fun x => (x.1, x.2.at V) := by rw [second]; exact List.mem_map_of_mem hr
    obtain ⟨u, hu, e⟩ := List.mem_map.1 this
    have : (x.1, (x.2 : ℝ) * (t / L)) ∈ u.sets.map fun x => (x.1, x.2.at V) := by rw [e]; exact List.mem_map.2 ⟨x, hx, rfl⟩
    obtain ⟨y, hy, e⟩ := List.mem_map.1 this
    exact (congrArg Prod.fst e) ▸ small u hu y hy
  · rw [← second, rowsFor, List.map_map]
    refine List.map_congr_left fun r _ => ?_
    simp [Fault.row, List.map_map, Function.comp_def]

/-- The numbers of the errors are small, and the unit is not 0. -/
theorem Found.shares_low {x : String} {L m α β : ℕ} {W : Shares} (shared : f.shared e [(x, 1, 1, 1)] L m α β W = true) :
    0 < L ∧ ∀ r ∈ W, ∀ a ∈ r, a.1 < 2 ^ (f.asked.bits.length + f.asked.parts.length) := by
  unfold Found.shared at shared
  split at shared <;> [rename_i W' found; cases shared]
  obtain rfl := of_decide_eq_true shared
  obtain ⟨start, -, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, -, is⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨L₀, -, low, -⟩ := sharesOf_rows is (V := ⟨fun _ => 0, fun _ _ => 0, fun _ => ∅, fun _ => id, fun _ => 0⟩) (t := 0) (by simp [Terms.Right]) le_rfl (by positivity)
  exact ⟨L₀, low⟩

/-- **From the program to the errors that happen**, for every value of the parameter: a probability at the end is one about the bits that the errors flip. -/
theorem Experiment.told_errors (e : Experiment n) (f : Found) {names : Terms} {L m α β : ℕ} {W : Shares} {t : ℝ} (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (h0 : 0 ≤ t) (h1 : t ≤ α / β) {V : Values} (value : names.Right (e.noise.values V) t) (fits_V : e.data.Fits V) (x : List Bool) :
    ∃ start, e.start x = Option.some start ∧ ∀ φ : ℕ → ℕ → Bool, e.noise.Ends e.resting (n + e.apart.length) start f.given (unroll e.circuit) V f.operators (f.asked.tells φ) .eq
      (ℙ (W.map (times (t / L))) fun T => f.asked.reads φ T.flips = true) := by
  unfold Found.shared at shared
  split at shared <;> [rename_i W' found; cases shared]
  obtain rfl := of_decide_eq_true shared
  obtain ⟨start, h2, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, table, shares⟩ := Option.bind_eq_some_iff.1 found
  unfold Found.known at known
  split at known <;> [rename_i signs c h3 h4; cases known]
  rw [e.start_signs, h3, Option.map_some, Option.some.injEq] at h2
  subst h2
  have table := Asked.quick_right table
  rw [Asked.table_signs _ _ _ _ [] x] at table
  refine ⟨signs.at e.bits.length x, by rw [e.start_signs, h3, Option.map_some], fun φ => ?_⟩
  obtain ⟨-, small, low, fine, rows⟩ := sharesOf_rows shares value h0 h1
  refine Model.ends_told fits table (fun c' hc => ?_) small φ fits_V fine ?_
  · obtain rfl := Option.some.inj (h4.symm.trans hc)
    rcases Bool.or_eq_true_iff.1 known with h | h
    · exact Asked.quiet (Asked.settledAll_right h _ _) _
    · exact Asked.known_right table h4 h
  · refine ((prob_flips (N := f.asked.bits.length + f.asked.parts.length) (fun l hl a ha => ?_) (f.asked.reads φ)).trans ?_).symm
    · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hl
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
      exact low r hr b hb
    · rw [rows]

theorem Curved.zeros_eq {D N : ℕ} (low : ∀ r ∈ c.shares, ∀ a ∈ r, a.1 < 2 ^ N) (p : ℝ) : c.zeros D p = likely (quiet D) (p / c.L) c.shares 0 := (likely_eq low _ _).symm

/-- **H-digits**, by the kernel: one sum with `p/L = −B` gives the first numbers. -/
theorem H_digits {m α β X : ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (places : matched c.shares steps ms = true)
    (counted : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true) (small : smaller X c.units = true) (unit : X = c.L * c.P)
    (inside : fitsAll f.asked.bits.length X t steps 0 = true) (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b T.length)) && Nat.beq B (Nat.pow 2 b)) = true)
    (room : (Nat.blt 0 N && Nat.blt N v && roomyAll v N B steps 0) = true) (digits : LeadsB v N B steps 0 1 0 Y) (are : reads b (halves steps) c.units T Y = true) :
    (CurveFact.numbers T).Holds e f c V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  refine ⟨_, zeros_numbers places counted inside sizes room digits are, ?_⟩
  have := zeros_series (D := f.asked.bits.length) counted small
  refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp this
  rw [Curved.zeros_eq low, mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')]

/-- **H-top**, by the kernel: one sum at the largest value of the parameter -/
theorem H_top {m α β X : ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (places : matched c.shares steps ms = true) (unit : X = c.L * c.P)
    (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll f.asked.bits.length X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    (CurveFact.top (.num q.1 q.2)).Holds e f c V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  show c.zeros _ _ ≤ (q.1 : ℝ) / 10 ^ q.2
  rw [Curved.zeros_eq low, div_div, show (c.P : ℝ) * c.L = (c.L * c.P : ℕ) by push_cast; ring]
  refine (zeros_at places numbers value).trans ?_
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast Nat.le_of_ble_eq_true le

/-- What the last two lines need: the ends are written in decimals, and the last number is large enough. -/
def Curved.closes (c : Curved) (T : List ℕ) (K : ℕ) (top : ℕ × ℕ) (low high : List (ℕ × ℕ)) : Bool :=
  Nat.blt 0 c.L && kindsAre c.L c.kinds c.units && below c.L 0 low T && above c.L 0 high (T ++ [K]) && covers (Nat.mul c.L c.P) (Nat.pow 10 top.2) c.units T K top.1

/-- **H-curve**: from the first numbers and one upper end to both ends for every p.  All other numbers are at least 0. -/
theorem H_curve {T : List ℕ} {K : ℕ} {top : ℕ × ℕ} {low high : List (ℕ × ℕ)} (numbers : (CurveFact.numbers T).Holds e f c V) (one : (CurveFact.top (.num top.1 top.2)).Holds e f c V)
    (closes : c.closes T K top low high = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) :
    (CurveFact.often .ge (.curve c.x c.kinds low)).Holds e f c V ∧ (CurveFact.often .le (.curve c.x c.kinds high)).Holds e f c V := by
  simp only [Curved.closes, Bool.and_eq_true, Nat.blt_eq] at closes
  obtain ⟨⟨⟨⟨L₀, kinds⟩, low_le⟩, le_high⟩, last⟩ := closes
  have L' : (0 : ℝ) < c.L := Nat.cast_pos.2 L₀
  obtain ⟨N, first, curve⟩ := numbers
  obtain ⟨p0, p1⟩ := inside
  have X₀ : 0 < c.L * c.P := by
    have := last
    simp only [covers, Bool.and_eq_true, Nat.blt_eq] at this
    exact this.1.1.1
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 (Nat.pos_of_mul_pos_left X₀)
  have := zeros_ends_for curve first (most := top.1) (den := 10 ^ top.2) (by
    have one : c.zeros f.asked.bits.length (1 / c.P) ≤ (top.1 : ℝ) / 10 ^ top.2 := one
    rwa [show (c.L : ℝ) * (1 / (c.L * c.P : ℕ)) = 1 / c.P by push_cast; field_simp, Nat.cast_pow, Nat.cast_ofNat]) last (x := V.number c.x / c.L) (by positivity) (by
      rw [show (1 : ℝ) / (c.L * c.P : ℕ) = 1 / c.P / c.L by push_cast; field_simp]
      gcongr)
  rw [mul_div_cancel₀ _ L'.ne', ← poly_more] at this
  have none₀ := curve.none_nonneg (V.number c.x / c.L) (by positivity) (by
      rw [show (1 : ℝ) / (c.L * c.P : ℕ) = 1 / c.P / c.L by push_cast; field_simp]
      gcongr)
  constructor
  · show (Rate.curve _ _ _).at V ≤ _
    rw [Rate.curve_at L₀ kinds]
    refine (mul_le_mul_of_nonneg_left ?_ none₀).trans this.1
    simpa using decimals_le L₀ p0 low_le
  · show _ ≤ (Rate.curve _ _ _).at V
    rw [Rate.curve_at L₀ kinds]
    refine this.2.trans (mul_le_mul_of_nonneg_left ?_ none₀)
    simpa using le_decimals L₀ p0 le_high
end

/-! ## The assertion -/

/-- **Born's rule**, for every value of the parameter -/
theorem Experiment.holds_curve (e : Experiment n) (f : Found) (c : Curved) {m α β : ℕ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (only : e.ends = []) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = [])
    (inside : ∀ V, e.InRange V → 0 ≤ V.number c.x ∧ V.number c.x ≤ α / β) (value : ∀ V, e.InRange V → (e.noise.values V).number c.x = V.number c.x) (told : often ≠ [])
    (much : ∀ V, e.InRange V → ∀ b ∈ often, (CurveFact.often b.1 b.2).Holds e f c V) (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V range x hx => ?_⟩
  obtain ⟨start, is, prob⟩ := e.told_errors f known shared fits (inside V range).1 (inside V range).2 (by simpa [Terms.Right] using value V range) fits_V x
  have zero := prob fun d _ => decide (d = 0)
  rw [show f.asked.tells (fun d _ => decide (d = 0)) = fun r _ => f.asked.word r = 0 by funext r v; simp [Asked.tells],
    show f.asked.reads (fun d _ => decide (d = 0)) = quiet f.asked.bits.length by funext v; rw [Asked.reads, quiet, Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq]] at zero
  refine ⟨start, is, ?_⟩
  dsimp only
  rw [kept, only]
  exact ⟨told, fun v hv => by rw [one] at hv; obtain rfl := List.mem_singleton.1 hv; exact plain, fun b hb => zero.of_eq (much V range b hb), fun _ h => by cases h⟩

/-- An end that says less -/
theorem Noise.Model.Ends.less {M : Model} {resting : List ℕ} {start : Start} {given : List (List _)} {circuit : List Noisy} {V : Values} {Ps : List _}
    {φ : (ℕ → Bool) → List Bool → Prop} {s : Sign} {a b : ℝ} (is : M.Ends resting n start given circuit V Ps φ s a) (h : s = .ge ∧ b ≤ a ∨ s = .le ∧ a ≤ b) :
    M.Ends resting n start given circuit V Ps φ s b := by
  obtain ⟨c, hc, ht, is⟩ := is
  refine ⟨c, hc, ht, fun ψ hψ results => ?_⟩
  have is := is ψ hψ results
  rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans is
  · exact is.trans h

/-- `0 ≤ p ≤ 1/P` -/
theorem Experiment.inside {e : Experiment n} {x : String} {P : ℕ} (range : e.range = [[.num 0 0, .name x, .div (.num 1 0) (.num P 0)]]) (V : Values) :
    e.InRange V ↔ 0 ≤ V.number x ∧ V.number x ≤ 1 / P := by
  simp [Experiment.InRange, range, Rate.at]

/-- The same assertion for another range and with other ends -/
def Experiment.with (e : Experiment n) (name : String) (range : List (List Rate)) (often : List (Sign × Rate)) : Experiment n := { e with name, range, whose := .kept often }

theorem Experiment.with_parts (e : Experiment n) (name : String) (range : List (List Rate)) (often : List (Sign × Rate)) (size : ℕ) :
    ∀ (k : ℕ) (l : List (Option Compared)), (e.with name range often).partsFrom size k l = e.partsFrom size k l
  | _, [] => rfl
  | k, c :: l => by
    unfold Experiment.partsFrom
    simp only [with_parts e name range often size]
    rfl
theorem Experiment.with_asked (e : Experiment n) (name : String) (range : List (List Rate)) (often : List (Sign × Rate)) : (e.with name range often).asked = e.asked := by
  unfold Experiment.asked
  simp only [with_parts]
  rfl

/-- **One value of the parameter, or fewer of them**: the ends of the curve are at least as good as these. -/
theorem Experiment.holds_at {e : Experiment n} (h : e.Holds) {name : String} {range : List (List Rate)} {often often' : List (Sign × Rate)} (kept : e.whose = .kept often) (only : e.ends = [])
    (allowed : (e.with name range often').allowed = true) (told : often' ≠ [])
    (less : ∀ V, (e.with name range often').InRange V → e.InRange V ∧ ∀ b ∈ often', ∃ a ∈ often, a.1 = b.1 ∧ (b.1 = .ge ∧ b.2.at V ≤ a.2.at V ∨ b.1 = .le ∧ a.2.at V ≤ b.2.at V)) :
    (e.with name range often').Holds := by
  obtain ⟨right, given, asked, operators, same, is, h⟩ := h
  refine ⟨right, given, asked, operators, ?_, (e.with_asked name range often').trans is, fun V fits_V range x hx => ?_⟩
  · simp only [Experiment.same, Bool.and_eq_true] at same ⊢
    exact ⟨⟨⟨⟨⟨same.1.1.1.1.1, same.1.1.1.1.2⟩, allowed⟩, same.1.1.2⟩, same.1.2⟩, same.2⟩
  · obtain ⟨inside, less⟩ := less V range
    obtain ⟨start, begins, h⟩ := h V fits_V inside x hx
    refine ⟨start, begins, ?_⟩
    dsimp only at h ⊢
    rw [kept, only] at h
    obtain ⟨-, plain, ends, -⟩ := h
    rw [show (e.with name _ often').ends = [] from only]
    refine ⟨told, plain, fun b hb => ?_, fun _ h => by cases h⟩
    obtain ⟨a, ha, sign, le⟩ := less b hb
    exact (sign ▸ ends a ha).less le

/-- The ends of the curve at the fraction `a/b` are at least as good as these decimals. -/
def Curved.point (c : Curved) (low high : List (ℕ × ℕ)) (a b : ℕ) (few many : ℕ × ℕ) : Bool :=
  Nat.ble (Nat.mul a c.P) b && Nat.blt 0 b && Nat.blt 0 c.L && Nat.blt 0 c.P && kindsAre c.L c.kinds c.units &&
    decide ((few.1 : ℚ) / 10 ^ few.2 ≤ curveAt c.L c.units low (a / b)) && decide (curveAt c.L c.units high (a / b) ≤ (many.1 : ℚ) / 10 ^ many.2)

/-- **One published value of p**, from the curve -/
theorem Experiment.holds_point {e : Experiment n} (h : e.Holds) (c : Curved) {low high : List (ℕ × ℕ)} (kept : e.whose = .kept [(.ge, .curve c.x c.kinds low), (.le, .curve c.x c.kinds high)])
    (only : e.ends = []) (range : e.range = [[.num 0 0, .name c.x, .div (.num 1 0) (.num c.P 0)]]) {name : String} {a b : ℕ} {few d many d' : ℕ}
    (allowed : (e.with name [[.div (.num a 0) (.num b 0), .name c.x, .div (.num a 0) (.num b 0)]] [(.ge, .num few d), (.le, .num many d')]).allowed = true)
    (point : c.point low high a b (few, d) (many, d') = true) :
    (e.with name [[.div (.num a 0) (.num b 0), .name c.x, .div (.num a 0) (.num b 0)]] [(.ge, .num few d), (.le, .num many d')]).Holds := by
  simp only [Curved.point, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at point
  obtain ⟨⟨⟨⟨⟨⟨small, b₀⟩, L₀⟩, P₀⟩, kinds⟩, low_le⟩, le_high⟩ := point
  refine e.holds_at h kept only allowed (List.cons_ne_nil _ _) fun V inside => ?_
  have p : V.number c.x = ((a / b : ℚ) : ℝ) := by
    have := inside _ (List.mem_singleton.2 rfl)
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_div, Rate.at_num, Rate.at_name] at this
    rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
    exact le_antisymm this.2.1 this.1.1
  have b' : (0 : ℝ) < b := Nat.cast_pos.2 b₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 P₀
  refine ⟨(Experiment.inside range V).2 ⟨by rw [p]; positivity, ?_⟩, ?_⟩
  · rw [p, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_le_div_iff₀ b' P', one_mul]; exact_mod_cast (show a * c.P ≤ b from small)
  · have low_le := (Rat.cast_le (K := ℝ)).2 low_le
    have le_high := (Rat.cast_le (K := ℝ)).2 le_high
    rw [curveAt_cast, ← p, ← Rate.curve_at L₀ kinds] at low_le le_high
    refine List.forall_mem_cons.2 ⟨⟨_, List.mem_cons_self, rfl, .inl ⟨rfl, ?_⟩⟩, List.forall_mem_cons.2 ⟨⟨_, List.mem_cons_of_mem _ (List.mem_singleton.2 rfl), rfl, .inr ⟨rfl, ?_⟩⟩, List.forall_mem_nil _⟩⟩
    · simpa [Rate.at] using low_le
    · simpa [Rate.at] using le_high

/-! ## The text of the lines -/

/-- **The assertion that people read.**  Each end has its own line. -/
def Experiment.curveText (e : Experiment n) : List String := match e.whose, e.ends with
  | .kept [(.ge, a), (.le, b)], [] => e.text.take 3 ++ ["{ " ++ a.text, s!"  ≤ ℙ[ {e.gets} = 0 ] ≤", "  " ++ b.text ++ " }"] ++ e.programs.dropLast ++ ["no decoder"]
  | _, _ => ["?"]

/-- The lines of the derivation -/
def CurveFact.text (e : Experiment n) (c : Curved) : CurveFact → String
  | flow => Fact.flowText e []
  | numbers T =>
    let y := if c.L = 1 then c.x else s!"({c.x}/{c.L})"
    s!"ℙ[ ∂T = 0 ] = P₀·(N₀ + N₁·{y} + N₂·{y}² + …),  all Nₖ ≥ 0,  N₀, …, N{lowered (T.length - 1)} = {comma (T.map toString)}"
  | top q => s!"ℙ[ ∂T = 0 ] ≤ {q.short}  for {c.x} = 1/{c.P}"
  | often s q => s!"ℙ[ ∂T = 0 ] {Fact.sign s} {q.text}"
where
  lowered (n : ℕ) : String := String.ofList ((toString n).toList.map fun c => ("₀₁₂₃₄₅₆₇₈₉".toList).getD (c.toNat - '0'.toNat) '?')
/-- What `T`, `∂T` and `P₀` are -/
def Experiment.curveAbout (e : Experiment n) (c : Curved) : List String := e.shareAbout ++ [s!"P₀ ≔ {(Rate.none c.x c.kinds).text}"]
end LogicalQ
