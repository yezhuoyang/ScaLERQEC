import LogicalQ.Spectrum
/-!
# The table of `Spectrum` as one number

The entries are lanes of one number, and all of them are rounded down after each step.  `δ` counts how much an entry may have lost: at most 2 in each step.  So the last entry is the
lower end, and with `δ` it is the upper one.

A long sum is divided: each part is a theorem of its own, whose table is the next one.  So the kernel never has all tables at the same time.
-/
namespace LogicalQ.Noise.Spectrum
open LerProof LerProof.Syndromes

/-! ## The steps on numbers -/

/-- All bits in the entries whose bit `b` is 1 -/
def odds (w n b : ℕ) : ℕ := Vec.flip w n b (Vec.evens w n b)
/-- All bits in the entries that have an odd number of these bits -/
def line (w n : ℕ) : List ℕ → ℕ
  | [] => 0
  | [b] => odds w n b
  | b :: b' :: g => Nat.xor (odds w n b) (line w n (b' :: g))
/-- All bits in the entries that are odd for one of these sets -/
def lines (w n : ℕ) : List (List ℕ) → ℕ
  | [] => 0
  | [g] => line w n g
  | g :: g' :: l => Nat.lor (line w n g) (lines w n (g' :: l))
/-- Entries that are divided by `2 ^ r` and rounded down -/
def halved (w n r A : ℕ) : ℕ := Nat.land (Nat.shiftRight A r) (rep w (Nat.sub (Nat.pow 2 (Nat.sub w r)) 1) n)

/-- One step.  The table has `n` slots. -/
def go (w t : ℕ) : Step → ℕ × ℕ → ℕ × ℕ
  | .times C gens _, (n, A) => (n, Nat.add (Nat.xor A (Nat.land A (lines w n gens))) (halved w n t (Nat.mul (Nat.land A (lines w n gens)) C)))
  | .next j _ _, (n, A) => (n, halved w n 1 (Nat.add A (Vec.flip w n j A)))
  | .grow _, (n, A) => (Nat.add n 1, Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n))))
  | .cut, (n, A) => (Nat.sub n 1, Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 (Nat.sub n 1)))) 1))
  | .drop _, (n, A) => (Nat.sub n 1, halved w (Nat.sub n 1) 1 (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 (Nat.sub n 1))))))

/-- The numbers of a step are right: `C / 2 ^ t` is the factor, rounded down, and all bits are there. -/
def fits (D den t n : ℕ) : Step → Bool
  | .times C gens places => gens.all (·.all (Nat.blt · n)) && Nat.blt C (Nat.pow 2 t) && places.all (fun p => Nat.ble (Nat.mul 2 (share p 1)) den) &&
      Nat.ble (Nat.mul C (Nat.pow den places.length)) (Nat.mul (Nat.pow 2 t) (places.map fun p => Nat.sub den (Nat.mul 2 (share p 1))).prod) &&
      Nat.ble (Nat.mul (Nat.pow 2 t) (places.map fun p => Nat.sub den (Nat.mul 2 (share p 1))).prod) (Nat.mul (Nat.succ C) (Nat.pow den places.length))
  | .next j _ φ => Nat.blt j n && φ.all (Nat.blt · D)
  | .grow _ => true
  | .cut => Nat.blt 0 n
  | .drop φ => Nat.blt 0 n && φ.all (Nat.blt · D)
/-- How many slots there are after a step -/
def slots : Step → ℕ → ℕ
  | .grow _, n => n + 1
  | .drop _, n => n - 1
  | .cut, n => n - 1
  | _, n => n
def fitsAll (D den t : ℕ) : List Step → ℕ → Bool
  | [], _ => true
  | s :: l, n => fits D den t n s && fitsAll D den t l (slots s n)

/-! ## What the table holds -/

/-- The entries are the exact ones times `2 ^ s`, rounded down, and they have lost at most `δ`. -/
structure Holds (w s δ : ℕ) (x : ℕ × ℕ) (y : ℕ × (ℕ → ℚ)) : Prop where
  size : y.1 = x.1
  lt : x.2 < 2 ^ (w * 2 ^ x.1)
  cap : ∀ u, lane w x.2 u ≤ 2 ^ s
  below : ∀ u < 2 ^ x.1, (lane w x.2 u : ℚ) ≤ 2 ^ s * y.2 u
  above : ∀ u < 2 ^ x.1, 2 ^ s * y.2 u ≤ lane w x.2 u + δ

theorem lane_xor (k x y j : ℕ) : lane k (x ^^^ y) j = lane k x j ^^^ lane k y j := Nat.eq_of_testBit_eq fun i => by
  simp only [testBit_lane, Nat.testBit_xor, Bool.and_xor_distrib_left]

section lanes
variable {w n : ℕ}
theorem lane_odds (hw : 0 < w) {b : ℕ} (hb : b < n) : odds w n b < 2 ^ (w * 2 ^ n) ∧ ∀ u < 2 ^ n, lane w (odds w n b) u = if u.testBit b then 2 ^ w - 1 else 0 := by
  have small : Vec.evens w n b < 2 ^ (w * 2 ^ n) := Vec.lt_of_lanes hw fun j hj => by rw [Vec.lane_evens hw hb, if_neg fun h => Nat.not_lt.2 hj h.1]
  obtain ⟨lt, lanes⟩ := Vec.lane_flip hw hb small
  refine ⟨lt, fun u hu => ?_⟩
  have hu' : u ^^^ 2 ^ b < 2 ^ n := Nat.xor_lt_two_pow hu (Nat.pow_lt_pow_right (by decide) hb)
  rw [odds, lanes u hu, Vec.lane_evens hw hb, Nat.testBit_xor, Nat.testBit_two_pow_self]
  cases u.testBit b <;> simp [hu']
theorem lane_line (hw : 0 < w) : ∀ {g : List ℕ}, (∀ b ∈ g, b < n) → line w n g < 2 ^ (w * 2 ^ n) ∧ ∀ u < 2 ^ n, lane w (line w n g) u = if Kept.odd g u then 2 ^ w - 1 else 0
  | [], _ => ⟨Nat.two_pow_pos _, fun u _ => by simp [line, lane, Kept.odd]⟩
  | [b], h => by
    obtain ⟨lt, lanes⟩ := lane_odds hw (h b List.mem_cons_self)
    exact ⟨lt, fun u hu => by rw [line, lanes u hu]; simp [Kept.odd]⟩
  | b :: b' :: g, h => by
    obtain ⟨lt, lanes⟩ := lane_odds hw (h b List.mem_cons_self)
    obtain ⟨lt', lanes'⟩ := lane_line hw fun a ha => h a (List.mem_cons_of_mem _ ha)
    refine ⟨Nat.xor_lt_two_pow lt lt', fun u hu => ?_⟩
    show lane w (odds w n b ^^^ line w n (b' :: g)) u = _
    rw [lane_xor, lanes u hu, lanes' u hu, show Kept.odd (b :: b' :: g) u = (u.testBit b ^^ Kept.odd (b' :: g) u) from rfl]
    cases u.testBit b <;> cases Kept.odd (b' :: g) u <;> simp
theorem lane_lines (hw : 0 < w) : ∀ {l : List (List ℕ)}, (∀ g ∈ l, ∀ b ∈ g, b < n) → lines w n l < 2 ^ (w * 2 ^ n) ∧ ∀ u < 2 ^ n, lane w (lines w n l) u = if some l u then 2 ^ w - 1 else 0
  | [], _ => ⟨Nat.two_pow_pos _, fun u _ => by simp [lines, lane, some]⟩
  | [g], h => by
    obtain ⟨lt, lanes⟩ := lane_line hw (h g List.mem_cons_self)
    exact ⟨lt, fun u hu => by rw [lines, lanes u hu]; simp [some]⟩
  | g :: g' :: l, h => by
    obtain ⟨lt, lanes⟩ := lane_line hw (h g List.mem_cons_self)
    obtain ⟨lt', lanes'⟩ := lane_lines hw fun a ha => h a (List.mem_cons_of_mem _ ha)
    refine ⟨Nat.or_lt_two_pow lt lt', fun u hu => ?_⟩
    show lane w (line w n g ||| lines w n (g' :: l)) u = _
    rw [lane_or, lanes u hu, lanes' u hu, show some (g :: g' :: l) u = (Kept.odd g u || some (g' :: l) u) from rfl]
    cases Kept.odd g u <;> cases some (g' :: l) u <;> simp

theorem lane_halved {r : ℕ} (hr : r ≤ w) (A u : ℕ) : lane w (halved w n r A) u = if u < 2 ^ n then lane w A u / 2 ^ r else 0 := by
  show lane w (A >>> r &&& rep w (2 ^ (w - r) - 1) n) u = _
  rw [rep_eq, Exact.lane_shift_mask hr]
theorem halved_lt (hw : 0 < w) {r : ℕ} (hr : r ≤ w) (A : ℕ) : halved w n r A < 2 ^ (w * 2 ^ n) :=
  Vec.lt_of_lanes hw fun j hj => by rw [lane_halved hr, if_neg (Nat.not_lt.2 hj)]
end lanes

/-- The factor of a step, between `C / 2 ^ t` and `(C + 1) / 2 ^ t` -/
theorem together_ends {den t C : ℕ} (den₀ : 0 < den) {places : List Even} (half : ∀ p ∈ places, 2 * share p 1 ≤ den)
    (low : C * den ^ places.length ≤ 2 ^ t * (places.map fun p => den - 2 * share p 1).prod)
    (high : 2 ^ t * (places.map fun p => den - 2 * share p 1).prod ≤ (C + 1) * den ^ places.length) :
    (C : ℚ) ≤ 2 ^ t * together den places ∧ 2 ^ t * together den places ≤ C + 1 := by
  have pos : (0 : ℚ) < den := Nat.cast_pos.2 den₀
  have whole : ∀ l : List Even, (∀ p ∈ l, 2 * share p 1 ≤ den) → together den l * den ^ l.length = ((l.map fun p => den - 2 * share p 1).prod : ℕ) := by
    intro l hl
    induction l with
    | nil => simp [together]
    | cons p l ih =>
      have ih := ih fun q hq => hl q (List.mem_cons_of_mem _ hq)
      have one : ((1 : ℚ) - 2 * share p 1 / den) * den = ((den - 2 * share p 1 : ℕ) : ℚ) := by
        rw [Nat.cast_sub (hl p List.mem_cons_self)]; push_cast; field_simp
      simp only [together, List.map_cons, List.prod_cons, List.length_cons, pow_succ] at ih ⊢
      rw [Nat.cast_mul, ← ih, ← one]; ring
  have whole := whole places half
  have pow : (0 : ℚ) < den ^ places.length := by positivity
  have low : (C : ℚ) * den ^ places.length ≤ 2 ^ t * ((places.map fun p => den - 2 * share p 1).prod : ℕ) := by exact_mod_cast low
  have high : (2 : ℚ) ^ t * ((places.map fun p => den - 2 * share p 1).prod : ℕ) ≤ (C + 1) * den ^ places.length := by exact_mod_cast high
  rw [← whole] at low high
  exact ⟨le_of_mul_le_mul_right (by linarith) pow, le_of_mul_le_mul_right (by linarith) pow⟩

variable {w s t D den δ : ℕ}

theorem Holds.start (hs : s < w) : Holds w s 0 (0, 2 ^ s) (0, fun _ => 1) := by
  have one (u : ℕ) : lane w (2 ^ s) u = if u = 0 then 2 ^ s else 0 := by
    have := lane_single (Nat.pow_lt_pow_right (by decide) hs) 0 u
    rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
  refine ⟨rfl, by simpa using Nat.pow_lt_pow_right (by decide) hs, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
  · rw [one]; split <;> simp
  all_goals
    obtain rfl : u = 0 := by simpa using hu
    rw [one]; simp

/-- A value `x` that has lost at most `δ`, times a factor between `C / 2 ^ t` and `(C + 1) / 2 ^ t`, rounded down -/
private theorem times_bound {T C δ : ℕ} {x c : ℚ} (hT : T ≤ 2 ^ s) (hs : s ≤ t) (hC : C < 2 ^ t) (low : (C : ℚ) ≤ 2 ^ t * c) (high : 2 ^ t * c ≤ C + 1) (below : (T : ℚ) ≤ x) (above : x ≤ T + δ) :
    ((T * C / 2 ^ t : ℕ) : ℚ) ≤ x * c ∧ x * c ≤ (T * C / 2 ^ t : ℕ) + (δ + 2 : ℕ) := by
  have two : (0 : ℚ) < 2 ^ t := by positivity
  have c₀ : 0 ≤ c := by
    have : (0 : ℚ) ≤ 2 ^ t * c := le_trans (Nat.cast_nonneg C) low
    exact nonneg_of_mul_nonneg_right this two
  have c₁ : c ≤ 1 := by
    have : (C : ℚ) + 1 ≤ 2 ^ t := by exact_mod_cast hC
    exact le_of_mul_le_mul_left (by linarith) two
  have down : ((T * C / 2 ^ t : ℕ) : ℚ) * 2 ^ t ≤ T * C := by exact_mod_cast Nat.div_mul_le_self (T * C) (2 ^ t)
  have up : (T : ℚ) * C ≤ ((T * C / 2 ^ t : ℕ) + 1) * 2 ^ t := by
    have := Nat.lt_div_mul_add (a := T * C) (Nat.two_pow_pos t)
    have : T * C ≤ (T * C / 2 ^ t + 1) * 2 ^ t := by rw [Nat.add_mul]; omega
    exact_mod_cast this
  have T₀ : (0 : ℚ) ≤ T := Nat.cast_nonneg T
  have T₁ : (T : ℚ) ≤ 2 ^ t := by exact_mod_cast hT.trans (Nat.pow_le_pow_right (by decide) hs)
  constructor
  · refine le_of_mul_le_mul_right (down.trans ?_) two
    calc (T : ℚ) * C ≤ T * (2 ^ t * c) := mul_le_mul_of_nonneg_left low T₀
      _ ≤ x * (2 ^ t * c) := mul_le_mul_of_nonneg_right below (by positivity)
      _ = x * c * 2 ^ t := by ring
  · have first : x * c ≤ T * c + δ := by
      have a := mul_le_mul_of_nonneg_right above c₀
      have b := mul_le_mul_of_nonneg_left c₁ (Nat.cast_nonneg δ : (0 : ℚ) ≤ δ)
      linarith
    have second : (T : ℚ) * c ≤ (T * C / 2 ^ t : ℕ) + 2 := by
      refine le_of_mul_le_mul_right ?_ two
      have a := mul_le_mul_of_nonneg_left high T₀
      linarith
    push_cast; linarith

/-- The entries of the last slot are gone. -/
theorem Holds.cut (hw : 0 < w) {n A : ℕ} {f : ℕ → ℚ} (h : Holds w s δ (n + 1, A) (n + 1, f)) : Holds w s (δ + 2) (go w t .cut (n + 1, A)) (n, f) := by
  obtain ⟨-, lt, cap, below, above⟩ := h
  have lanes (u : ℕ) : lane w (go w t .cut (n + 1, A)).2 u = if u < 2 ^ n then lane w A u else 0 := by
    show lane w (A &&& (2 ^ (w * 2 ^ n) - 1)) u = _
    rw [Nat.and_two_pow_sub_one_eq_mod, lane_mod]
  refine ⟨rfl, Vec.lt_of_lanes hw fun j hj => ?_, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
  · have hj : 2 ^ n ≤ j := hj
    rw [lanes, if_neg (Nat.not_lt.2 hj)]
  · rw [lanes]; split
    · exact cap u
    · exact Nat.zero_le _
  all_goals
    have hu : u < 2 ^ n := hu
    have hu' : u < 2 ^ (n + 1) := by rw [pow_succ]; omega
    have down := below u hu'
    have up := above u hu'
    rw [lanes, if_pos hu]
    first | exact down | (push_cast; dsimp only at up ⊢; linarith)

theorem Holds.step (hw : s + t < w) (hs : s ≤ t) (ht : 0 < t) (den₀ : 0 < den) {x : ℕ × ℕ} {y : ℕ × (ℕ → ℚ)} (h : Holds w s δ x y) {p : Step} (ok : fits D den t x.1 p = true) :
    Holds w s (δ + 2) (go w t p x) (exact den p y) := by
  obtain ⟨n, A⟩ := x
  obtain ⟨n', f⟩ := y
  obtain ⟨rfl, lt, cap, below, above⟩ := h
  dsimp only at lt cap below above ok
  have w₀ : 0 < w := by omega
  have full (a : ℕ) : lane w A a &&& (2 ^ w - 1) = lane w A a := Nat.and_two_pow_sub_one_of_lt_two_pow (lane_lt w A a)
  have double : ∀ {a b : ℕ}, a ≤ 2 ^ s → b ≤ 2 ^ s → a + b < 2 ^ w ∧ (a + b) / 2 ^ 1 ≤ 2 ^ s := fun {a b} ha hb => by
    have : 2 ^ s * 2 < 2 ^ w := by rw [← pow_succ]; exact Nat.pow_lt_pow_right (by decide) (by omega)
    omega
  have half : ∀ {a b : ℕ} {x y : ℚ}, (a : ℚ) ≤ 2 ^ s * x → 2 ^ s * x ≤ a + δ → (b : ℚ) ≤ 2 ^ s * y → 2 ^ s * y ≤ b + δ →
      (((a + b) / 2 ^ 1 : ℕ) : ℚ) ≤ 2 ^ s * ((x + y) / 2) ∧ 2 ^ s * ((x + y) / 2) ≤ ((a + b) / 2 ^ 1 : ℕ) + (δ + 2 : ℕ) := fun {a b x y} h₁ h₂ h₃ h₄ => by
    have down : (((a + b) / 2 ^ 1 : ℕ) : ℚ) * 2 ≤ a + b := by exact_mod_cast (by omega : (a + b) / 2 ^ 1 * 2 ≤ a + b)
    have up : (a : ℚ) + b ≤ ((a + b) / 2 ^ 1 : ℕ) * 2 + 1 := by exact_mod_cast (by omega : a + b ≤ (a + b) / 2 ^ 1 * 2 + 1)
    push_cast at down up ⊢
    constructor <;> linarith
  cases p with
  | times C gens places =>
    simp only [fits, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at ok
    obtain ⟨⟨⟨⟨inside, hC⟩, small⟩, low⟩, high⟩ := ok
    obtain ⟨low, high⟩ := together_ends den₀ small low high
    obtain ⟨-, mask⟩ := lane_lines (w := w) w₀ inside
    have part (u : ℕ) : lane w (A &&& lines w n' gens) u = if u < 2 ^ n' ∧ some gens u = true then lane w A u else 0 := by
      rw [lane_and]
      by_cases hu : u < 2 ^ n'
      · rw [mask u hu]; cases some gens u <;> simp [hu, full]
      · rw [lane_eq_zero lt (Nat.not_lt.1 hu)]; simp [hu]
    have scaled (u : ℕ) : lane w ((A &&& lines w n' gens) * C) u = lane w (A &&& lines w n' gens) u * C := by
      rw [Nat.mul_comm, lane_mul fun j => ?_, Nat.mul_comm]
      have : lane w (A &&& lines w n' gens) j ≤ 2 ^ s := by
        rw [part]; split
        · exact cap j
        · exact Nat.zero_le _
      calc C * _ ≤ 2 ^ t * 2 ^ s := Nat.mul_le_mul (Nat.le_of_lt hC) this
        _ < 2 ^ w := by rw [← pow_add]; exact Nat.pow_lt_pow_right (by decide) (by omega)
    have old (u : ℕ) : lane w (A ^^^ (A &&& lines w n' gens)) u = if u < 2 ^ n' ∧ some gens u = true then 0 else lane w A u := by
      rw [lane_xor, part]; split <;> simp
    have new (u : ℕ) : lane w (halved w n' t ((A &&& lines w n' gens) * C)) u = if u < 2 ^ n' ∧ some gens u = true then lane w A u * C / 2 ^ t else 0 := by
      rw [lane_halved (by omega), scaled, part]
      by_cases hu : u < 2 ^ n'
      · cases some gens u <;> simp [hu]
      · simp [hu]
    have less (u : ℕ) : lane w A u * C / 2 ^ t ≤ 2 ^ s := by
      refine le_trans (Nat.div_le_div_right (Nat.mul_le_mul (cap u) (Nat.le_of_lt hC))) ?_
      show 2 ^ s * 2 ^ t / 2 ^ t ≤ 2 ^ s
      rw [Nat.mul_div_cancel _ (Nat.two_pow_pos t)]
    have small : 2 ^ s < 2 ^ w := Nat.pow_lt_pow_right (by decide) (by omega)
    have lanes (u : ℕ) : lane w (go w t (.times C gens places) (n', A)).2 u = if u < 2 ^ n' ∧ some gens u = true then lane w A u * C / 2 ^ t else lane w A u := by
      show lane w ((A ^^^ (A &&& lines w n' gens)) + halved w n' t ((A &&& lines w n' gens) * C)) u = _
      rw [lane_add fun j => ?_, old, new]
      · split <;> simp
      · rw [old, new]
        have := less j; have := cap j
        split <;> omega
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
    · rw [lanes, if_neg fun h => Nat.not_lt.2 hj h.1, lane_eq_zero lt hj]
    · rw [lanes]; split
      · exact less u
      · exact cap u
    all_goals
      have hu : u < 2 ^ n' := hu
      rw [lanes]
      have both := times_bound (cap u) hs hC low high (below u hu) (above u hu)
      have down := below u hu
      have up := above u hu
      simp only [exact, hu, true_and]
      cases some gens u with
      | true =>
        simp only [if_true]; rw [← mul_assoc]
        first | exact both.1 | exact both.2
      | false =>
        simp only [Bool.false_eq_true, if_false]
        first | exact down | (push_cast; linarith)
  | next j a φ =>
    simp only [fits, Bool.and_eq_true, Nat.blt_eq] at ok
    obtain ⟨small, flip⟩ := Vec.lane_flip w₀ ok.1 lt
    have there {u : ℕ} (hu : u < 2 ^ n') : u ^^^ 2 ^ j < 2 ^ n' := Nat.xor_lt_two_pow hu (Nat.pow_lt_pow_right (by decide) ok.1)
    have cap' (u : ℕ) : lane w (Vec.flip w n' j A) u ≤ 2 ^ s := by
      by_cases hu : u < 2 ^ n'
      · rw [flip u hu]; exact cap _
      · rw [lane_eq_zero small (Nat.not_lt.1 hu)]; exact Nat.zero_le _
    have lanes (u : ℕ) : lane w (go w t (.next j a φ) (n', A)).2 u = if u < 2 ^ n' then (lane w A u + lane w (Vec.flip w n' j A) u) / 2 ^ 1 else 0 := by
      show lane w (halved w n' 1 (A + Vec.flip w n' j A)) u = _
      rw [lane_halved (by omega), lane_add fun i => (double (cap i) (cap' i)).1]
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun i hi => ?_, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
    · have hi : 2 ^ n' ≤ i := hi
      rw [lanes, if_neg (Nat.not_lt.2 hi)]
    · rw [lanes]; split
      · exact (double (cap u) (cap' u)).2
      · exact Nat.zero_le _
    all_goals
      have hu : u < 2 ^ n' := hu
      rw [lanes, if_pos hu, flip u hu]
      have both := half (below u hu) (above u hu) (below _ (there hu)) (above _ (there hu))
      first | exact both.1 | exact both.2
  | grow a =>
    have lanes (u : ℕ) : lane w (go w t (.grow a) (n', A)).2 u = if u < 2 ^ n' then lane w A u else lane w A (u - 2 ^ n') := by
      show lane w (A + A <<< (w * 2 ^ n')) u = _
      have (j : ℕ) : lane w A j + lane w (A <<< (w * 2 ^ n')) j = if j < 2 ^ n' then lane w A j else lane w A (j - 2 ^ n') := by
        rw [lane_shiftLeft]; split
        · rfl
        · next h => rw [lane_eq_zero lt (Nat.not_lt.1 h), Nat.zero_add]
      rw [lane_add fun j => ?_, this]
      rw [this]; split <;> exact lane_lt _ _ _
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
    · have hj : 2 ^ n' * 2 ≤ j := by rw [← pow_succ]; exact hj
      rw [lanes, if_neg (by omega), lane_eq_zero lt (by omega)]
    · rw [lanes]; split <;> exact cap _
    all_goals
      have hu : u < 2 ^ n' * 2 := by rw [← pow_succ]; exact hu
      rw [lanes]
      have rest : (if u < 2 ^ n' then lane w A u else lane w A (u - 2 ^ n')) = lane w A (u % 2 ^ n') := by
        split
        · next h => rw [Nat.mod_eq_of_lt h]
        · next h => rw [Nat.mod_eq_sub_mod (Nat.not_lt.1 h), Nat.mod_eq_of_lt (by omega)]
      rw [rest]
      have lt := Nat.mod_lt u (Nat.two_pow_pos n')
      have down := below _ lt
      have up := above _ lt
      first | exact down | (show 2 ^ s * f (u % 2 ^ n') ≤ _; push_cast; linarith)
  | drop φ =>
    simp only [fits, Bool.and_eq_true, Nat.blt_eq] at ok
    obtain ⟨m, rfl⟩ : ∃ m, n' = m + 1 := ⟨n' - 1, by omega⟩
    have lanes (u : ℕ) : lane w (go w t (.drop φ) (m + 1, A)).2 u = if u < 2 ^ m then (lane w A u + lane w A (u + 2 ^ m)) / 2 ^ 1 else 0 := by
      show lane w (halved w m 1 (A + A >>> (w * 2 ^ m))) u = _
      have (j : ℕ) : lane w (A >>> (w * 2 ^ m)) j = lane w A (j + 2 ^ m) := lane_shiftRight ..
      rw [lane_halved (by omega), lane_add fun j => ?_, this]
      rw [this]; exact (double (cap j) (cap _)).1
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun i hi => ?_, fun u => ?_, fun u hu => ?_, fun u hu => ?_⟩
    · have hi : 2 ^ m ≤ i := hi
      rw [lanes, if_neg (Nat.not_lt.2 hi)]
    · rw [lanes]; split
      · exact (double (cap u) (cap _)).2
      · exact Nat.zero_le _
    all_goals
      have hu : u < 2 ^ m := hu
      have hu₁ : u < 2 ^ (m + 1) := by rw [pow_succ]; omega
      have hu₂ : u + 2 ^ m < 2 ^ (m + 1) := by rw [pow_succ]; omega
      rw [lanes, if_pos hu]
      have both := half (below u hu₁) (above u hu₁) (below _ hu₂) (above _ hu₂)
      first | exact both.1 | exact both.2
  | cut =>
    simp only [fits, Nat.blt_eq] at ok
    obtain ⟨m, rfl⟩ : ∃ m, n' = m + 1 := ⟨n' - 1, by omega⟩
    exact Holds.cut w₀ ⟨rfl, lt, cap, below, above⟩

theorem slots_go (w t : ℕ) (p : Step) (x : ℕ × ℕ) : (go w t p x).1 = slots p x.1 := by cases p <;> rfl

theorem Holds.all (hw : s + t < w) (hs : s ≤ t) (ht : 0 < t) (den₀ : 0 < den) : ∀ {l : List Step} {δ : ℕ} {x : ℕ × ℕ} {y : ℕ × (ℕ → ℚ)}, Holds w s δ x y → fitsAll D den t l x.1 = true →
    Holds w s (δ + 2 * l.length) (l.foldl (fun x p => go w t p x) x) (l.foldl (fun y p => exact den p y) y)
  | [], _, _, _, h, _ => h
  | p :: l, δ, x, y, h, ok => by
    rw [fitsAll, Bool.and_eq_true] at ok
    have := Holds.all hw hs ht den₀ (l := l) (h.step hw hs ht den₀ ok.1) (by rw [slots_go]; exact ok.2)
    rw [List.length_cons, show δ + 2 * (l.length + 1) = δ + 2 + 2 * l.length by ring]
    exact this

/-! ## For the kernel -/

/-- All steps.  Every number is evaluated when it is there. -/
noncomputable def run (w t : ℕ) (l : List Step) : ℕ → ℕ → (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun n A K => K n A) (fun p _ ih n A K => Step.rec (motive := fun _ => Bool)
    (fun C gens _ => force (lines w n gens) fun M => force (Nat.land A M) fun B => force (Nat.add (Nat.xor A B) (halved w n t (Nat.mul B C))) fun A => ih n A K)
    (fun j _ _ => force (halved w n 1 (Nat.add A (Vec.flip w n j A))) fun A => ih n A K)
    (fun _ => force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => ih n A K)
    (fun _ => force (Nat.sub n 1) fun n => force (halved w n 1 (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n))))) fun A => ih n A K)
    (force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => ih n A K) p) l

theorem run_true (w t : ℕ) (K : ℕ → ℕ → Bool) : ∀ (l : List Step) (n A : ℕ), run w t l n A K = true ↔ K (l.foldl (fun x p => go w t p x) (n, A)).1 (l.foldl (fun x p => go w t p x) (n, A)).2 = true
  | [], n, A => Iff.rfl
  | .times C gens places :: l, n, A => by
    rw [show run w t (.times C gens places :: l) n A K = force (lines w n gens) fun M => force (Nat.land A M) fun B =>
      force (Nat.add (Nat.xor A B) (halved w n t (Nat.mul B C))) fun A => run w t l n A K from rfl, force_true, force_true, force_true]
    exact run_true w t K l n _
  | .next j a φ :: l, n, A => by
    rw [show run w t (.next j a φ :: l) n A K = force (halved w n 1 (Nat.add A (Vec.flip w n j A))) fun A => run w t l n A K from rfl, force_true]
    exact run_true w t K l n _
  | .grow a :: l, n, A => by
    rw [show run w t (.grow a :: l) n A K = force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => run w t l n A K from rfl,
      force_true, force_true]
    exact run_true w t K l (n + 1) _
  | .drop φ :: l, n, A => by
    rw [show run w t (.drop φ :: l) n A K = force (Nat.sub n 1) fun n => force (halved w n 1 (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n))))) fun A => run w t l n A K from rfl,
      force_true, force_true]
    exact run_true w t K l (n - 1) _
  | .cut :: l, n, A => by
    rw [show run w t (.cut :: l) n A K = force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => run w t l n A K from rfl,
      force_true, force_true]
    exact run_true w t K l (n - 1) _

/-- **The steps lead from one table to the other one.** -/
def Leads (w t : ℕ) (l : List Step) (n A n' A' : ℕ) : Prop := l.foldl (fun x p => go w t p x) (n, A) = (n', A')
theorem Leads.of {w t : ℕ} {l : List Step} {n A n' A' : ℕ} (h : run w t l n A (fun m B => Nat.beq m n' && Nat.beq B A') = true) : Leads w t l n A n' A' := by
  rw [run_true, Bool.and_eq_true] at h
  exact Prod.ext (Nat.eq_of_beq_eq_true h.1) (Nat.eq_of_beq_eq_true h.2)
theorem Leads.nil (w t n A : ℕ) : Leads w t [] n A n A := rfl
theorem Leads.append {w t : ℕ} {l l' : List Step} {n A n' A' n'' A'' : ℕ} (h : Leads w t l n A n' A') (h' : Leads w t l' n' A' n'' A'') : Leads w t (l ++ l') n A n'' A'' := by
  rw [Leads, List.foldl_append, h]; exact h'

/-! ## The order of the places

The circuit has the places in the order of time, and the sum in another one.  Cards are sorted by dealing them: once for each bit of the new position.
-/

/-- A list is dealt to two, by the bits of `m`: `x` is one hand, and what comes later is behind the other one. -/
noncomputable def deal {α : Type} (l : List α) : ℕ → (List α → List α → Bool) → Bool :=
  List.rec (fun _ k => k [] []) (fun a _ ih m k => force (Nat.div m 2) fun m' => ih m' fun x y => Bool.rec (k (a :: x) y) (k x (a :: y)) (Nat.beq (Nat.mod m 2) 1)) l
/-- The list is dealt once for each of these numbers, and both hands are put together again. -/
noncomputable def dealt {α : Type} (ms : List ℕ) : List α → (List α → Bool) → Bool :=
  List.rec (fun l k => k l) (fun m _ ih l k => deal l m fun x y => ih (x ++ y) k) ms

theorem deal_perm {α : Type} : ∀ (l : List α) (m : ℕ) {k : List α → List α → Bool}, deal l m k = true → ∃ x y, List.Perm (x ++ y) l ∧ k x y = true
  | [], _, _, h => ⟨[], [], .nil, h⟩
  | a :: l, m, k, h => by
    rw [show deal (a :: l) m k = force (Nat.div m 2) fun m' => deal l m' fun x y => Bool.rec (k (a :: x) y) (k x (a :: y)) (Nat.beq (Nat.mod m 2) 1) from rfl, force_true] at h
    obtain ⟨x, y, perm, h⟩ := deal_perm l _ h
    revert h
    cases Nat.beq (Nat.mod m 2) 1 with
    | false => exact fun h => ⟨a :: x, y, perm.cons a, h⟩
    | true => exact fun h => ⟨x, a :: y, List.perm_middle.trans (perm.cons a), h⟩
theorem dealt_perm {α : Type} : ∀ (ms : List ℕ) (l : List α) {k : List α → Bool}, dealt ms l k = true → ∃ l', List.Perm l' l ∧ k l' = true
  | [], l, _, h => ⟨l, .refl _, h⟩
  | m :: ms, l, _, h => by
    obtain ⟨x, y, perm, h⟩ := deal_perm l m h
    obtain ⟨l', perm', h⟩ := dealt_perm ms (x ++ y) h
    exact ⟨l', perm'.trans perm, h⟩

/-- The same places, by numbers -/
def same : List Errors → List Errors → Bool
  | [], [] => true
  | c :: S, c' :: S' => one c c' && same S S'
  | _, _ => false
where one : Errors → Errors → Bool
  | [], [] => true
  | a :: c, a' :: c' => Nat.beq a.1 a'.1 && (Nat.beq a.2 a'.2 && one c c')
  | _, _ => false
theorem same_one : ∀ {c c' : Errors}, same.one c c' = true → c = c'
  | [], [], _ => rfl
  | a :: c, a' :: c', h => by
    simp only [same.one, Bool.and_eq_true] at h
    rw [same_one h.2.2, Prod.ext (Nat.eq_of_beq_eq_true h.1) (Nat.eq_of_beq_eq_true h.2.1)]
theorem same_eq : ∀ {S S' : List Errors}, same S S' = true → S = S'
  | [], [], _ => rfl
  | c :: S, c' :: S', h => by
    simp only [same, Bool.and_eq_true] at h
    rw [same_one h.1, same_eq h.2]

/-- The places of the circuit, dealt with `ms`, are those of the steps, and all numbers of the steps are right. -/
noncomputable def ready (w s t : ℕ) (C : LerProof.Circuit) (steps : List Step) (ms : List ℕ) : Bool :=
  Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 C.den && fitsAll C.detectors.length C.den t steps 0 &&
    force (Nat.add C.detectors.length C.observables.length) fun q => pass q C.turns C.ops fun _ _ S =>
      Option.rec (motive := fun _ => Bool) false (fun r => dealt ms (S.filter fun c => !c.isEmpty) fun S => same S r.1) (about steps [])

theorem within_of_fits {D den t : ℕ} : ∀ {l : List Step} {n : ℕ}, fitsAll D den t l n = true → ∀ p ∈ l, match p with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True
  | [], _, _ => List.forall_mem_nil _
  | p :: l, n, h => by
    rw [fitsAll, Bool.and_eq_true] at h
    refine List.forall_mem_cons.2 ⟨?_, within_of_fits h.2⟩
    cases p with
    | times | grow | cut => trivial
    | next j a φ =>
      have h := h.1; simp only [fits, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at h; exact h.2
    | drop φ =>
      have h := h.1; simp only [fits, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at h; exact h.2

/-- **Both ends of the probability that no output is flipped**, from the last entry of the table -/
theorem zeros_ends {w s t : ℕ} {C : LerProof.Circuit} {steps : List Step} {ms : List ℕ} (is : ready w s t C steps ms = true) {y : ℕ} (last : Leads w t steps 0 (2 ^ s) 0 y) {few many : ℚ}
    (low : few * 2 ^ s ≤ y) (high : (y + 2 * steps.length : ℕ) ≤ many * 2 ^ s) : few ≤ zeros C ∧ zeros C ≤ many := by
  simp only [ready, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, force_true] at is
  obtain ⟨⟨⟨⟨⟨hw, hs⟩, ht⟩, den₀⟩, numbers⟩, h⟩ := is
  obtain ⟨_, _, S, law, h⟩ := C.expect_mean h
  revert h
  cases known : about steps [] with
  | none => intro h; cases h
  | some r =>
  intro h
  obtain ⟨_, perm, h⟩ := dealt_perm ms _ h
  have perm := perm.symm
  rw [same_eq h] at perm
  have one : zeros C = mean C.den r.1 (fun v => ind (v % 2 ^ C.detectors.length = 0)) 0 := by
    show C.expect (fun s _ => ind (s = 0)) = _
    rw [law, ← Kept.mean_filter, mean_perm _ perm]
  have two : (0 : ℚ) < 2 ^ C.detectors.length := by positivity
  have all := total_exact (D := C.detectors.length) C.den known (within_of_fits numbers) fun _ => 1
  have value : zeros C = (steps.foldl (fun y p => exact C.den p y) (0, fun _ => 1)).2 0 := by
    rw [one, mean_none, div_eq_iff (ne_of_gt two), mul_comm]
    refine Eq.trans ?_ all
    exact Finset.sum_congr rfl fun χ _ => (one_mul _).symm
  have holds := Holds.all (D := C.detectors.length) hw hs ht den₀ (.start (by have : s + t < w := hw; omega)) numbers
  rw [show steps.foldl (fun x p => go w t p x) (0, 2 ^ s) = (0, y) from last] at holds
  have lt : y < 2 ^ w := by simpa using holds.lt
  have entry : lane w y 0 = y := by rw [lane_zero, Nat.mod_eq_of_lt lt]
  have below := holds.below 0 (by simp)
  have above := holds.above 0 (by simp)
  rw [entry, ← value] at below above
  have pos : (0 : ℚ) < 2 ^ s := by positivity
  push_cast at high below above
  constructor
  · exact le_of_mul_le_mul_right (by linarith) pos
  · exact le_of_mul_le_mul_right (by linarith) pos

end LogicalQ.Noise.Spectrum
