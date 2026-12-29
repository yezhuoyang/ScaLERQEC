import LogicalQ.CurveShare
import LogicalQ.StepsKept
/-!
# The rate of the kept shots, for every p

Without a decoder, only the shots with `d = 0` count.  `CurveShare` has both ends of `ℙ[ d = 0 ]` for every `p`, and here is the rate of an event in these shots, too:

    0 ≤ p ≤ 1/100
    { P₀(p)·k(p) ≤ ℙ[ d = 0 ] ≤ P₀(p)·K(p),
      f(p)/K(p) ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ F(p)/k(p) }

`k` and `f` are polynomials without negative numbers, and `K` and `F` have one more term.

Two sums over sets of outputs are enough, those of `SpectrumDigits`.  One is about `d` alone, and the other one about `d` and the event together, as if the event were one more bit of `d`.  So the first
numbers `Nₖ` of `ℙ[ ∂T = 0 ]` and `N′ₖ` of `ℙ[ ∂T = 0, L(T) = 0 ]` are known, and `Aₖ = Nₖ − N′ₖ` are those of `ℙ[ ∂T = 0, L(T) = 1 ]`.  As `Aₖ ≤ Nₖ` for all k, the last term of `K` is enough for `F`, too.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Finset
variable {n : ℕ}

/-! ## Two events with the same places -/
namespace Noise.Spectrum

/-- The first `D` outputs are not flipped, and the next one is. -/
def only (D v : ℕ) : Bool := quiet D v && !quiet (D + 1) v
/-- Only the first `D` outputs -/
def cut (D : ℕ) (W : Shares) : Shares := W.map fun c => c.map fun a => (a.1 % 2 ^ D, a.2)

theorem quiet_iff (D v : ℕ) : quiet D v = true ↔ v % 2 ^ D = 0 := by rw [quiet, Nat.beq_eq]
theorem quiet_less {D v : ℕ} (h : quiet (D + 1) v = true) : quiet D v = true := by
  rw [quiet_iff] at h ⊢
  exact Nat.mod_eq_zero_of_dvd ((pow_dvd_pow 2 (Nat.le_succ D)).trans (Nat.dvd_of_mod_eq_zero h))
theorem only_eq (D v : ℕ) : only D v = (decide (v / 2 ^ D % 2 = 1) && decide (v % 2 ^ D = 0)) := by
  rw [only, quiet, quiet, Nat.mod_pow_succ, Bool.eq_iff_iff]
  simp only [Bool.and_eq_true, Bool.not_eq_true', Nat.beq_eq, decide_eq_true_eq, ← Bool.not_eq_true]
  have : 0 < 2 ^ D := by positivity
  rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ D) with h | h <;> rw [h] <;> constructor <;> intro is <;> simp_all

theorem likely_cut {R : Type*} [CommRing R] (D : ℕ) (x : R) : ∀ (W : Shares) (v : ℕ), likely (quiet D) x (cut D W) (v % 2 ^ D) = likely (quiet D) x W v
  | [], v => by simp [cut, likely, quiet]
  | c :: W, v => by
    have ih := likely_cut D x W
    unfold cut at ih ⊢
    simp only [List.map_cons, likely, List.map_map, ih v]
    congr 2
    refine congrArg _ (List.map_congr_left fun a _ => ?_)
    simp only [Function.comp_apply]
    rw [← Nat.xor_mod_two_pow, ih]

theorem later_add (κ : ℕ) (f g : ℕ → ℕ) : ∀ k, later κ (fun j => f j + g j) k = later κ f k + later κ g k
  | 0 => rfl
  | k + 1 => by simp only [later, later_add κ f g k]; ring
theorem counts_split (D : ℕ) (κ : List (ℕ × ℕ) → ℕ) : ∀ (W : Shares) (v k : ℕ), counts (quiet D) κ W v k = counts (quiet (D + 1)) κ W v k + counts (only D) κ W v k
  | [], v, k => by
    by_cases h : quiet (D + 1) v = true
    · simp [counts, only, h, quiet_less h]
    · simp [counts, only, h]
  | c :: W, v, k => by
    have ih := counts_split D κ W
    simp only [counts, ih]
    rw [show (fun j => (κ c - rate c) * (counts (quiet (D + 1)) κ W v j + counts (only D) κ W v j) + (c.map fun a => a.2 * (counts (quiet (D + 1)) κ W (v ^^^ a.1) j + counts (only D) κ W (v ^^^ a.1) j)).sum) =
      fun j => ((κ c - rate c) * counts (quiet (D + 1)) κ W v j + (c.map fun a => a.2 * counts (quiet (D + 1)) κ W (v ^^^ a.1) j).sum) +
        ((κ c - rate c) * counts (only D) κ W v j + (c.map fun a => a.2 * counts (only D) κ W (v ^^^ a.1) j).sum) by
      funext j; simp only [Nat.mul_add, List.sum_map_add]; ring, later_add]
    ring

/-- **The numbers belong to the probability**: other places with the same probabilities, for every `x`, have the same numbers. -/
theorem counts_unique {E E' : ℕ → Bool} {κ κ' : List (ℕ × ℕ) → ℕ} {W W' : Shares} (h : ∀ c ∈ W, rate c ≤ κ c) (h' : ∀ c ∈ W', rate c ≤ κ' c)
    (same : ∀ x : ℤ, likely E x W 0 = likely E' x W' 0) (none : ∀ x : ℤ, noError κ x W = noError κ' x W') (k : ℕ) : counts E κ W 0 k = counts E' κ' W' 0 k := by
  set B := ∑ j ∈ range (k + 1), ((W.map κ).sum ^ j + counts E' κ' W' 0 j) + 1
  have large : ∀ j < k + 1, (W.map κ).sum ^ j < B ∧ counts E' κ' W' 0 j < B := fun j hj => by
    have := single_le_sum (f := fun j => (W.map κ).sum ^ j + counts E' κ' W' 0 j) (fun _ _ => Nat.zero_le _) (mem_range.2 hj)
    dsimp only at this; omega
  obtain ⟨z, series⟩ := likely_mod (E := E') (κ := κ') (-B : ℤ) (k + 1) h' 0
  refine counts_of_mod (B := B) (m := k + 1) (T := fun j => counts E' κ' W' 0 j) (y := noError κ (-B : ℤ) W * ∑ j ∈ range (k + 1), (counts E' κ' W' 0 j : ℤ) * (-B) ^ j)
    h (fun j hj => (large j hj).1) (fun j hj => (large j hj).2) ?_ (by rw [sub_self]; exact dvd_zero _) k (Nat.lt_succ_self k)
  rw [same, series, none, add_sub_cancel_left]
  exact ⟨(-1) ^ (k + 1) * z, by rw [neg_pow]; ring⟩

/-- Any event is a curve with these places. -/
theorem event_series {X : ℕ} {W : Shares} {kinds : List (ℕ × ℕ)} (E : ℕ → Bool) (counted : tally kinds ((seen W).map (kindOf (kinds.map (·.1)))) = true) (small : smaller X kinds = true) :
    Curve (fun x => likely E x W 0) (noErrors kinds) id (fun k => counts E (kindOf (kinds.map (·.1))) (seen W) 0 k) (1 / X) := by
  simp only [smaller, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at small
  obtain ⟨X₀, below⟩ := small
  set κ := kindOf (kinds.map (·.1)) with hκ
  have all : ∀ c ∈ seen W, Curves.rate c ≤ κ c ∧ κ c * (1 / X : ℝ) < 1 := fun c hc => ⟨rate_le_kindOf _ c, by
    have mem : κ c ∈ kinds.map (·.1) := by
      by_contra no
      have e := tally_prod (R := ℕ) (fun ρ => if ρ ∈ kinds.map (·.1) then 1 else 0) counted
      rw [List.prod_eq_one (l := kinds.map _) fun a ha => by
        obtain ⟨k, hk, rfl⟩ := List.mem_map.1 ha
        show (if k.1 ∈ kinds.map (·.1) then 1 else 0) ^ k.2 = 1
        rw [if_pos (List.mem_map_of_mem hk), one_pow]] at e
      refine absurd (List.prod_eq_zero (List.mem_map.2 ⟨κ c, List.mem_map_of_mem hc, if_neg no⟩)) (by rw [e]; exact one_ne_zero)
    obtain ⟨k, hk, e⟩ := List.mem_map.1 mem
    rw [mul_one_div, div_lt_one (Nat.cast_pos.2 X₀), ← e]
    exact_mod_cast below k hk⟩
  have curve := Curve.of_places E all
  rw [show (fun x : ℝ => noError κ x (seen W)) = noErrors kinds from funext fun x => noErrors_eq counted x] at curve
  simpa only [likely_seen] using curve

/-- `T = T' + A`, number by number -/
def splits : List ℕ → List ℕ → List ℕ → Bool
  | [], [], [] => true
  | t :: T, u :: U, a :: A => Nat.beq t (Nat.add u a) && splits T U A
  | _, _, _ => false
theorem splits_right : ∀ {T U A : List ℕ}, splits T U A = true → T.length = U.length ∧ T.length = A.length ∧ ∀ k, T.getD k 0 = U.getD k 0 + A.getD k 0
  | [], [], [], _ => ⟨rfl, rfl, fun k => by simp⟩
  | t :: T, u :: U, a :: A, h => by
    simp only [splits, Bool.and_eq_true, Nat.beq_eq] at h
    obtain ⟨e, h⟩ := h
    obtain ⟨h1, h2, h3⟩ := splits_right h
    exact ⟨by simp [h1], by simp [h2], fun k => by
      cases k with
      | zero => simpa using e
      | succ k => simpa using h3 k⟩
end Noise.Spectrum

namespace Noise.Curves.Curve
/-- **A part of an event has the same last term**: if `M_k ≤ N_k`, then what is left after `m` numbers is not larger. -/
theorem part {f g Q o : ℝ → ℝ} {N M : ℕ → ℝ} {x₀ x C : ℝ} {m : ℕ} (hf : Curve f Q o N x₀) (hg : Curve g Q o M x₀) (le : ∀ k, M k ≤ N k) (x0 : 0 ≤ x) (x1 : x ≤ x₀) (some : 0 < Q x)
    (up : f x ≤ Q x * (∑ k ∈ range m, N k * o x ^ k + C)) : g x ≤ Q x * (∑ k ∈ range m, M k * o x ^ k + C) := by
  obtain ⟨y, sum, is⟩ := hf.series x x0 x1
  obtain ⟨z, sum', is'⟩ := hg.series x x0 x1
  rw [is] at up
  have up := le_of_mul_le_mul_left up some
  rw [is']
  refine mul_le_mul_of_nonneg_left ?_ some.le
  have o₀ : 0 ≤ o x := hf.odds_nonneg x x0 x1
  have rest := (hasSum_nat_add_iff' m).2 sum
  have rest' := (hasSum_nat_add_iff' m).2 sum'
  have less (k : ℕ) : M (k + m) * o x ^ (k + m) ≤ N (k + m) * o x ^ (k + m) := mul_le_mul_of_nonneg_right (le _) (pow_nonneg o₀ _)
  have := hasSum_le less rest' rest
  linarith
end Noise.Curves.Curve

namespace Noise
theorem noErrors_pos {y : ℝ} : ∀ {kinds : List (ℕ × ℕ)}, (∀ k ∈ kinds, (k.1 : ℝ) * y < 1) → 0 < noErrors kinds y
  | [], _ => by simp [noErrors]
  | k :: ks, h => by
    obtain ⟨one, rest⟩ := List.forall_mem_cons.1 h
    have := noErrors_pos rest
    unfold noErrors at this ⊢
    rw [List.map_cons, List.prod_cons]
    exact mul_pos (pow_pos (sub_pos.2 one) _) this
/-- `c₀ + c₁·p + c₂·p² + …` as it is written -/
def Rate.sums (x : String) (H : List (ℕ × ℕ)) : Rate := .total (powers x 0 H)
theorem Rate.sums_at (V : Values) (x : String) (H : List (ℕ × ℕ)) : (sums x H).at V = decimals H (V.number x) := by rw [sums, total_at, powers_at, pow_zero, one_mul]
/-- The first number is not 0. -/
def begins (H : List (ℕ × ℕ)) : Bool := Nat.blt 0 (H.headD (0, 0)).1
theorem begins_pos {y : ℝ} (y0 : 0 ≤ y) : ∀ {H : List (ℕ × ℕ)}, begins H = true → 0 < decimals H y
  | [], h => by simp [begins] at h
  | c :: H, h => by
    have : 0 < c.1 := by simpa [begins] using h
    rw [decimals]
    exact add_pos_of_pos_of_nonneg (by positivity) (mul_nonneg y0 (decimals_nonneg y0 H))
end Noise

/-! ## The lines of the derivation -/

/-- What a line of the derivation says. -/
inductive RateFact
  /-- With the errors `T`, the bits are `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ T: E ⇔ L(T) = 1` -/
  | decided
  /-- `ℙ[ ∂T = 0 ] = P₀·Σ Nₖ·(p/L)ᵏ` and `ℙ[ ∂T = 0, L(T) = 1 ] = P₀·Σ Aₖ·(p/L)ᵏ` with `Aₖ ≤ Nₖ`, and these are the first numbers. -/
  | numbers (T A : List ℕ)
  /-- `ℙ[ ∂T = 0 ] ≤ q` at the largest p -/
  | top (q : Rate)
  /-- `ℙ[ ∂T = 0 ] ⋈ q` -/
  | often (s : Sign) (q : Rate)
  /-- `ℙ[ L(T) = 1 | ∂T = 0 ] ⋈ q` -/
  | given (s : Sign) (q : Rate)

/-- `ℙ[ ∂T = 0, L(T) = 1 ]`, where `L(T)` comes after `D` bits -/
noncomputable def Curved.ones (c : Curved) (D : ℕ) (p : ℝ) : ℝ := ℙ (c.shares.map (times (p / c.L))) fun T => only D T.flips = true

def RateFact.Holds (e : Experiment n) (f : Found) (c : Curved) (V : Values) : RateFact → Prop
  | flow => Fact.flow.Holds e f V
  | decided => ∀ l, f.asked.at l none = decide (l % 2 = 1)
  | numbers T A => ∃ N M : ℕ → ℕ, (∀ k < T.length, N k = T.getD k 0) ∧ (∀ k < T.length, M k = A.getD k 0) ∧ T.length = A.length ∧ (∀ k, M k ≤ N k) ∧
      Curve (fun x => c.zeros f.asked.bits.length (c.L * x)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ)) ∧
      Curve (fun x => c.ones f.asked.bits.length (c.L * x)) (noErrors c.units) id (fun k => M k) (1 / (c.L * c.P : ℕ))
  | top q => c.zeros f.asked.bits.length (1 / c.P) ≤ q.at V
  | often s q => s.Holds (c.zeros f.asked.bits.length (V.number c.x)) (q.at V)
  | given s q => 0 < c.zeros f.asked.bits.length (V.number c.x) ∧ s.Holds (c.ones f.asked.bits.length (V.number c.x) / c.zeros f.asked.bits.length (V.number c.x)) (q.at V)

section
variable {e : Experiment n} {f : Found} {c : Curved} {V : Values}

/-- The event is `L(T) = 1`. -/
theorem H_decided {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = []) (event : f.asked.event = .unequal 0) : RateFact.decided.Holds e f c V := fun l => by
  simp only [Asked.at, event, one, Asked.Event.at, List.getElem?_cons_zero, Unequal.at, plain, Nat.testBit_zero]

theorem Curved.ones_eq {D N : ℕ} (low : ∀ r ∈ c.shares, ∀ a ∈ r, a.1 < 2 ^ N) (p : ℝ) : c.ones D p = likely (only D) (p / c.L) c.shares 0 := (likely_eq low _ _).symm

/-- **H-numbers**: two lists that the kernel has read as digits, one for `d` alone, and one for `d` and the event together -/
theorem H_numbers {m α β X : ℕ} {T U A : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (all : ∀ k < T.length, counts (quiet f.asked.bits.length) (kindOf (c.units.map (·.1))) (seen (cut f.asked.bits.length c.shares)) 0 k = T.getD k 0)
    (rest : ∀ k < U.length, counts (quiet (f.asked.bits.length + 1)) (kindOf (c.units.map (·.1))) (seen c.shares) 0 k = U.getD k 0)
    (counted : tally c.units ((seen (cut f.asked.bits.length c.shares)).map (kindOf (c.units.map (·.1)))) = true) (counted' : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true)
    (small : smaller X c.units = true) (unit : X = c.L * c.P) (minus : splits T U A = true) : (RateFact.numbers T A).Holds e f c V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  obtain ⟨h1, h2, h3⟩ := splits_right minus
  set D := f.asked.bits.length
  set κ := kindOf (c.units.map (·.1))
  have sum := counts_split D κ (seen c.shares) 0
  have first (k : ℕ) (hk : k < T.length) : counts (quiet D) κ (seen c.shares) 0 k = T.getD k 0 := by
    rw [← all k hk]
    refine counts_unique (fun c _ => rate_le_kindOf _ c) (fun c _ => rate_le_kindOf _ c) (fun x => ?_) (fun x => by rw [noErrors_eq counted, noErrors_eq counted']) k
    rw [likely_seen, likely_seen]
    simpa using (likely_cut D x c.shares 0).symm
  have back (x : ℝ) : (c.L : ℝ) * x / c.L = x := mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')
  refine ⟨_, _, first, fun k hk => ?_, h2, fun k => (sum k).symm ▸ Nat.le_add_left _ _, ?_, ?_⟩
  · have := sum k
    rw [first k hk, rest k (h1 ▸ hk), h3 k] at this
    exact (Nat.add_left_cancel this).symm
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (quiet D) counted' small)
    rw [Curved.zeros_eq low, back]
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (only D) counted' small)
    rw [Curved.ones_eq low, back]

/-- **H-top**, by the kernel: one sum at the largest value of the parameter -/
theorem H_most {m α β X s t w y : ℕ} {steps : List Spectrum.Step} {ms : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (places : matched (cut f.asked.bits.length c.shares) steps ms = true)
    (unit : X = c.L * c.P) (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll f.asked.bits.length X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    (RateFact.top (.num q.1 q.2)).Holds e f c V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  show c.zeros _ _ ≤ (q.1 : ℝ) / 10 ^ q.2
  rw [Curved.zeros_eq low, div_div, show (c.P : ℝ) * c.L = (c.L * c.P : ℕ) by push_cast; ring, ← likely_cut, Nat.zero_mod]
  refine (zeros_at places numbers value).trans ?_
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast Nat.le_of_ble_eq_true le

/-- What the last four lines need: the ends are written in decimals, and the last number `C` is large enough. -/
def Curved.rates (c : Curved) (T A : List ℕ) (C : ℕ) (top : ℕ × ℕ) (k K g G : List (ℕ × ℕ)) : Bool :=
  Nat.blt 0 c.L && kindsAre c.L c.kinds c.units && below c.L 0 k T && above c.L 0 K (T ++ [C]) && below c.L 0 g A && above c.L 0 G (A ++ [C]) && begins k && begins K && covers (Nat.mul c.L c.P) (Nat.pow 10 top.2) c.units T C top.1

/-- **H-rates**: from the first numbers and one upper end to both ends of both numbers, for every p -/
theorem H_rates {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)} (numbers : (RateFact.numbers T A).Holds e f c V) (one : (RateFact.top (.num top.1 top.2)).Holds e f c V)
    (ok : c.rates T A C top k K g G = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) :
    ((RateFact.often .ge (.curve c.x c.kinds k)).Holds e f c V ∧ (RateFact.often .le (.curve c.x c.kinds K)).Holds e f c V) ∧
      (RateFact.given .ge (.div (.sums c.x g) (.sums c.x K))).Holds e f c V ∧ (RateFact.given .le (.div (.sums c.x G) (.sums c.x k))).Holds e f c V := by
  simp only [Curved.rates, Bool.and_eq_true, Nat.blt_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨L₀, kinds⟩, hk⟩, hK⟩, hg⟩, hG⟩, k₀⟩, K₀⟩, last⟩ := ok
  have L' : (0 : ℝ) < c.L := Nat.cast_pos.2 L₀
  obtain ⟨N, M, first, second, long, le, curve, curve'⟩ := numbers
  obtain ⟨p0, p1⟩ := inside
  have := last
  simp only [covers, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at this
  obtain ⟨⟨⟨X₀, -⟩, below⟩, -⟩ := this
  replace X₀ : 0 < c.L * c.P := X₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 (Nat.pos_of_mul_pos_left X₀)
  set y := V.number c.x / c.L with hy
  have y0 : 0 ≤ y := by positivity
  have y1 : y ≤ 1 / (c.L * c.P : ℕ) := by
    rw [show (1 : ℝ) / (c.L * c.P : ℕ) = 1 / c.P / c.L by push_cast; field_simp]; exact div_le_div_of_nonneg_right p1 L'.le
  have back : (c.L : ℝ) * y = V.number c.x := mul_div_cancel₀ _ L'.ne'
  have some : 0 < noErrors c.units y := noErrors_pos fun a ha => by
    have X' : (0 : ℝ) < (c.L * c.P : ℕ) := Nat.cast_pos.2 X₀
    have : (a.1 : ℝ) < (c.L * c.P : ℕ) := Nat.cast_lt.2 (below a ha)
    calc (a.1 : ℝ) * y ≤ a.1 * (1 / (c.L * c.P : ℕ)) := mul_le_mul_of_nonneg_left y1 (Nat.cast_nonneg _)
      _ < 1 := by rwa [mul_one_div, div_lt_one X']
  have both := zeros_ends_for curve first (most := top.1) (den := 10 ^ top.2) (by
    have one : c.zeros f.asked.bits.length (1 / c.P) ≤ (top.1 : ℝ) / 10 ^ top.2 := one
    rwa [show (c.L : ℝ) * (1 / (c.L * c.P : ℕ)) = 1 / c.P by push_cast; field_simp, Nat.cast_pow, Nat.cast_ofNat]) last y0 y1
  have sums (T : List ℕ) {N : ℕ → ℕ} (h : ∀ k < T.length, N k = T.getD k 0) : ∑ k ∈ range T.length, (N k : ℝ) * id y ^ k = poly T y := by
    rw [poly_eq]; exact sum_congr rfl fun k hk => by rw [h k (mem_range.1 hk)]; rfl
  have low' := curve'.lower (m := T.length) (c := fun k => (M k : ℝ)) (fun _ _ => le_rfl) y0 y1
  have high' := curve.part curve' (m := T.length) (C := C * y ^ T.length) (fun k => Nat.cast_le.2 (le k)) y0 y1 some (by rw [sums T first]; exact both.2)
  rw [long, sums A (long ▸ second)] at low' high'
  try dsimp only at both low' high'
  rw [back] at both low' high'
  rw [← poly_more] at both high'
  have e₁ : decimals k (V.number c.x) ≤ poly T y := by simpa using decimals_le L₀ p0 hk
  have e₂ : poly (T ++ [C]) y ≤ decimals K (V.number c.x) := by simpa using le_decimals L₀ p0 hK
  have e₃ : decimals g (V.number c.x) ≤ poly A y := by simpa using decimals_le L₀ p0 hg
  have e₄ : poly (A ++ [C]) y ≤ decimals G (V.number c.x) := by simpa using le_decimals L₀ p0 hG
  have pk := begins_pos p0 k₀
  have pK := begins_pos p0 K₀
  set z := c.zeros f.asked.bits.length (V.number c.x)
  set o := c.ones f.asked.bits.length (V.number c.x)
  set Q := noErrors c.units y
  have z₁ : Q * decimals k (V.number c.x) ≤ z := (mul_le_mul_of_nonneg_left e₁ some.le).trans both.1
  have z₂ : z ≤ Q * decimals K (V.number c.x) := both.2.trans (mul_le_mul_of_nonneg_left e₂ some.le)
  have o₁ : Q * decimals g (V.number c.x) ≤ o := (mul_le_mul_of_nonneg_left e₃ some.le).trans low'
  have o₂ : o ≤ Q * decimals G (V.number c.x) := high'.trans (mul_le_mul_of_nonneg_left e₄ some.le)
  have pos : 0 < z := (mul_pos some pk).trans_le z₁
  have g₀ := decimals_nonneg p0 g
  have G₀ := decimals_nonneg p0 G
  refine ⟨⟨?_, ?_⟩, ⟨pos, ?_⟩, ⟨pos, ?_⟩⟩
  · show (Rate.curve _ _ _).at V ≤ _
    rw [Rate.curve_at L₀ kinds]; exact z₁
  · show _ ≤ (Rate.curve _ _ _).at V
    rw [Rate.curve_at L₀ kinds]; exact z₂
  · show (Rate.div _ _).at V ≤ _
    rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pK pos]
    calc _ ≤ decimals g (V.number c.x) * (Q * decimals K (V.number c.x)) := mul_le_mul_of_nonneg_left z₂ g₀
      _ = Q * decimals g (V.number c.x) * decimals K (V.number c.x) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right o₁ pK.le
  · show _ ≤ (Rate.div _ _).at V
    rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pos pk]
    calc _ ≤ Q * decimals G (V.number c.x) * decimals k (V.number c.x) := mul_le_mul_of_nonneg_right o₂ pk.le
      _ = decimals G (V.number c.x) * (Q * decimals k (V.number c.x)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left z₁ G₀
variable {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)}
/-- Each of the four ends as a line of its own -/
theorem H_often_low (numbers : (RateFact.numbers T A).Holds e f c V) (one : (RateFact.top (.num top.1 top.2)).Holds e f c V) (ok : c.rates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) : (RateFact.often .ge (.curve c.x c.kinds k)).Holds e f c V := (H_rates numbers one ok inside).1.1
theorem H_often_high (numbers : (RateFact.numbers T A).Holds e f c V) (one : (RateFact.top (.num top.1 top.2)).Holds e f c V) (ok : c.rates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) : (RateFact.often .le (.curve c.x c.kinds K)).Holds e f c V := (H_rates numbers one ok inside).1.2
theorem H_given_low (numbers : (RateFact.numbers T A).Holds e f c V) (one : (RateFact.top (.num top.1 top.2)).Holds e f c V) (ok : c.rates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) : (RateFact.given .ge (.div (.sums c.x g) (.sums c.x K))).Holds e f c V := (H_rates numbers one ok inside).2.1
theorem H_given_high (numbers : (RateFact.numbers T A).Holds e f c V) (one : (RateFact.top (.num top.1 top.2)).Holds e f c V) (ok : c.rates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) : (RateFact.given .le (.div (.sums c.x G) (.sums c.x k))).Holds e f c V := (H_rates numbers one ok inside).2.2
end

/-! ## The assertion -/

/-- **Born's rule**, for every value of the parameter: how often a shot is kept, and the rate of the event in these shots -/
theorem Experiment.holds_rates (e : Experiment n) (f : Found) (c : Curved) {m α β : ℕ} {often : List (Sign × Rate)}
    (kept : e.whose = .kept often) (same : f.same e = true) (known : f.known e = true) (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {u : Unequal} (one : f.asked.parts = [u]) (plain : u.answer = [])
    (inside : ∀ V, e.InRange V → 0 ≤ V.number c.x ∧ V.number c.x ≤ α / β) (value : ∀ V, e.InRange V → (e.noise.values V).number c.x = V.number c.x) (told : often ≠ [])
    (decided : ∀ V, e.InRange V → RateFact.decided.Holds e f c V) (much : ∀ V, e.InRange V → ∀ b ∈ often, (RateFact.often b.1 b.2).Holds e f c V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (RateFact.given b.1 b.2).Holds e f c V) (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V range x hx => ?_⟩
  obtain ⟨start, is, prob⟩ := e.told_errors f known shared fits (inside V range).1 (inside V range).2 (by simpa [Terms.Right] using value V range) fits_V x
  have zero := prob fun d _ => decide (d = 0)
  have two := prob fun d a => f.asked.at a none && decide (d = 0)
  rw [show f.asked.tells (fun d _ => decide (d = 0)) = fun r _ => f.asked.word r = 0 by funext r v; simp [Asked.tells],
    show f.asked.reads (fun d _ => decide (d = 0)) = quiet f.asked.bits.length by funext v; rw [Asked.reads, quiet, Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq]] at zero
  rw [show f.asked.tells (fun d a => f.asked.at a none && decide (d = 0)) = fun r v => f.asked.holds (fun _ => none) r v ∧ f.asked.word r = 0 by
      funext r v; simp [Asked.tells, Asked.holds],
    show f.asked.reads (fun d a => f.asked.at a none && decide (d = 0)) = only f.asked.bits.length by funext v; rw [Asked.reads, only_eq, decided V range]] at two
  refine ⟨start, is, ?_⟩
  dsimp only
  rw [kept]
  refine ⟨told, fun v hv => by rw [one] at hv; obtain rfl := List.mem_singleton.1 hv; exact plain, fun b hb => zero.of_eq (much V range b hb), fun b hb => ?_⟩
  obtain ⟨pos, h⟩ := ends V range b hb
  exact Model.ends_if two zero pos h

/-- An end that says less, for the rate in the kept shots -/
theorem Noise.Model.EndsIf.less {M : Model} {resting : List ℕ} {start : Start} {given : List (List _)} {circuit : List Noisy} {V : Values} {Ps : List _}
    {φ χ : (ℕ → Bool) → List Bool → Prop} {s : Sign} {a b : ℝ} (is : M.EndsIf resting n start given circuit V Ps φ χ s a) (h : s = .ge ∧ b ≤ a ∨ s = .le ∧ a ≤ b) :
    M.EndsIf resting n start given circuit V Ps φ χ s b := by
  obtain ⟨c, hc, ht, is⟩ := is
  refine ⟨c, hc, ht, fun ψ hψ results => ?_⟩
  obtain ⟨pos, is⟩ := is ψ hψ results
  refine ⟨pos, ?_⟩
  rcases h with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans is
  · exact is.trans h

/-- The same assertion at `p = a/b`, with other ends -/
def Experiment.rateAt (e : Experiment n) (name x : String) (p few many low high : ℕ × ℕ) : Experiment n :=
  { e with
    name := name
    range := [[.div (.num p.1 0) (.num p.2 0), .name x, .div (.num p.1 0) (.num p.2 0)]]
    whose := .kept [(.ge, .num few.1 few.2), (.le, .num many.1 many.2)]
    ends := [(.ge, .num low.1 low.2), (.le, .num high.1 high.2)] }
theorem Experiment.rateAt_parts (e : Experiment n) {name x : String} {p few many low high : ℕ × ℕ} (size : ℕ) :
    ∀ (k : ℕ) (l : List (Option Compared)), (e.rateAt name x p few many low high).partsFrom size k l = e.partsFrom size k l
  | _, [] => rfl
  | k, c :: l => by
    unfold Experiment.partsFrom
    simp only [rateAt_parts e size]
    rfl
theorem Experiment.rateAt_asked (e : Experiment n) {name x : String} {p few many low high : ℕ × ℕ} : (e.rateAt name x p few many low high).asked = e.asked := by
  unfold Experiment.asked
  simp only [rateAt_parts]
  rfl

/-- The ends of the curve at the fraction `a/b` are at least as good as these decimals. -/
def Curved.ratePoint (c : Curved) (k K g G : List (ℕ × ℕ)) (p few many low high : ℕ × ℕ) : Bool :=
  let q : ℚ := p.1 / p.2
  Nat.ble (Nat.mul p.1 c.P) p.2 && Nat.blt 0 p.2 && Nat.blt 0 c.L && Nat.blt 0 c.P && kindsAre c.L c.kinds c.units &&
    decide ((few.1 : ℚ) / 10 ^ few.2 ≤ curveAt c.L c.units k q) && decide (curveAt c.L c.units K q ≤ (many.1 : ℚ) / 10 ^ many.2) &&
    decide ((low.1 : ℚ) / 10 ^ low.2 ≤ decimals g q / decimals K q) && decide (decimals G q / decimals k q ≤ (high.1 : ℚ) / 10 ^ high.2)

/-- **One published value of p**, from the curve -/
theorem Experiment.holds_rate_at {e : Experiment n} (h : e.Holds) (c : Curved) {k K g G : List (ℕ × ℕ)} (kept : e.whose = .kept [(.ge, .curve c.x c.kinds k), (.le, .curve c.x c.kinds K)])
    (ends : e.ends = [(.ge, .div (.sums c.x g) (.sums c.x K)), (.le, .div (.sums c.x G) (.sums c.x k))]) (range : e.range = [[.num 0 0, .name c.x, .div (.num 1 0) (.num c.P 0)]])
    {name : String} {p few many low high : ℕ × ℕ} (allowed : (e.rateAt name c.x p few many low high).allowed = true) (point : c.ratePoint k K g G p few many low high = true) :
    (e.rateAt name c.x p few many low high).Holds := by
  simp only [Curved.ratePoint, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at point
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨small, b₀⟩, L₀⟩, P₀⟩, kinds⟩, h1⟩, h2⟩, h3⟩, h4⟩ := point
  obtain ⟨right, given, asked, operators, same, is, h⟩ := h
  refine ⟨right, given, asked, operators, ?_, e.rateAt_asked.trans is, fun V fits_V inside x hx => ?_⟩
  · simp only [Experiment.same, Bool.and_eq_true] at same ⊢
    exact ⟨⟨⟨⟨⟨same.1.1.1.1.1, same.1.1.1.1.2⟩, allowed⟩, same.1.1.2⟩, same.1.2⟩, same.2⟩
  have is : V.number c.x = ((p.1 / p.2 : ℚ) : ℝ) := by
    have := inside _ (List.mem_singleton.2 rfl)
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_div, Rate.at_num, Rate.at_name] at this
    rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
    exact le_antisymm this.2.1 this.1.1
  have b' : (0 : ℝ) < p.2 := Nat.cast_pos.2 b₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 P₀
  have range : e.InRange V := (Experiment.inside range V).2 ⟨by rw [is]; positivity, by
    rw [is, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_le_div_iff₀ b' P', one_mul]; exact_mod_cast (show p.1 * c.P ≤ p.2 from small)⟩
  replace h1 := (Rat.cast_le (K := ℝ)).2 h1
  replace h2 := (Rat.cast_le (K := ℝ)).2 h2
  replace h3 := (Rat.cast_le (K := ℝ)).2 h3
  replace h4 := (Rat.cast_le (K := ℝ)).2 h4
  rw [curveAt_cast, ← is, ← Rate.curve_at L₀ kinds] at h1 h2
  have cast (a b : List (ℕ × ℕ)) : ((decimals a (p.1 / p.2 : ℚ) / decimals b (p.1 / p.2 : ℚ) : ℚ) : ℝ) = (Rate.div (.sums c.x a) (.sums c.x b)).at V := by
    rw [Rate.at_div, Rate.sums_at, Rate.sums_at, is, ← decimals_cast, ← decimals_cast, ← Rat.cast_div]
  rw [cast] at h3 h4
  obtain ⟨start, begins, h⟩ := h V fits_V range x hx
  refine ⟨start, begins, ?_⟩
  dsimp only at h ⊢
  rw [kept, ends] at h
  obtain ⟨-, plain, often, rate⟩ := h
  refine ⟨List.cons_ne_nil _ _, plain, List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩, List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩⟩
  · exact (often _ (.head _)).less (.inl ⟨rfl, by simpa [Rate.at] using h1⟩)
  · exact (often _ (.tail _ (.head _))).less (.inr ⟨rfl, by simpa [Rate.at] using h2⟩)
  · exact (rate _ (.head _)).less (.inl ⟨rfl, by simpa [Rate.at] using h3⟩)
  · exact (rate _ (.tail _ (.head _))).less (.inr ⟨rfl, by simpa [Rate.at] using h4⟩)

/-! ## The text -/

/-- **The assertion that people read.**  The polynomials have names, and their lines follow. -/
def Experiment.rateText (e : Experiment n) : List String :=
  let x := Noise.given e.numbers
  match e.whose, e.ends with
  | .kept [(.ge, .mul P k), (.le, .mul P' K)], [(.ge, .div g K'), (.le, .div G k')] =>
    if P' = P ∧ K' = K ∧ k' = k then e.text.take 3 ++ ["{ " ++ s!"P₀{x}·k{x} ≤ ℙ[ {e.gets} = 0 ] ≤ P₀{x}·K{x},", s!"  f{x}/K{x} ≤ {e.asks} ≤ F{x}/k{x}" ++ " }",
      s!"  P₀{x} ≔ {P.text}", s!"  k{x} ≔ {k.text}", s!"  K{x} ≔ {K.text}", s!"  f{x} ≔ {g.text}", s!"  F{x} ≔ {G.text}"] ++ e.programs else ["?"]
  | _, _ => ["?"]

/-- The lines of the derivation.  The ends of the last four lines have the names of the assertion. -/
def RateFact.text (e : Experiment n) (c : Curved) : RateFact → String
  | flow => Fact.flowText e [e.flipped]
  | decided => "∀ T: E ⇔ L(T) = 1"
  | numbers T A => s!"ℙ[ ∂T = 0 ] = P₀{x}·Σ Nₖ·{y}ᵏ,  ℙ[ ∂T = 0, L(T) = 1 ] = P₀{x}·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  N₀, N₁, … = {comma (T.map toString)}, …,  A₀, A₁, … = {comma (A.map toString)}, …"
  | top q => s!"ℙ[ ∂T = 0 ] ≤ {q.short}  for {c.x} = 1/{c.P}"
  | often s q => s!"ℙ[ ∂T = 0 ] {Fact.sign s} {match e.whose with | .kept l => named q s!"P₀{x}·k{x}" s!"P₀{x}·K{x}" l | _ => q.text}"
  | given s q => s!"ℙ[ L(T) = 1 | ∂T = 0 ] {Fact.sign s} {named q s!"f{x}/K{x}" s!"F{x}/k{x}" e.ends}"
where
  x : String := Noise.given e.numbers
  y : String := if c.L = 1 then c.x else s!"({c.x}/{c.L})"
  /-- The name of an end of the assertion.  Another number has no name. -/
  named (q : Rate) (low high : String) : List (Sign × Rate) → String
    | [(_, a), (_, b)] => if q = a then low else if q = b then high else q.text
    | _ => q.text
end LogicalQ
