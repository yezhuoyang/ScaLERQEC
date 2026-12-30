import LogicalQ.FewAnswers
/-!
# The shots that are kept, for every p, from the cases with one and two errors

`KeptRange` has a sum over all sets of bits, and it asks for the answer to each value of the last bits.  With 12 or 24 of them this is too much.  But few errors happen, so the numbers `Aₖ` of

    ℙ[ d₀ = 0, L(T) ≠ a(∂T) ] = P₀·Σ Aₖ·pᵏ,          0 ≤ Aₖ ≤ Nₖ

are only needed for one and two errors, see `FewTimes`.  The lower end leaves out all others, and the upper end counts all of them:

    f = A₁·p + A₂·p²          F = A₁·p + A₂·p² + N₃·p³ + … + K·pᵐ

`a(s)` is what every decoder close to a lightest set answers for `s`.  It is known for the values of `s` that one or two errors give (`FewAnswers`), and `?` for all others.  An `s` where two sets that are
about as light give two answers is `?`, too: then the two ends count it in two ways.

The assertion is the one of `KeptRange`.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves
open DecoderProof (Graph)
variable {n : ℕ}

/-! ## The event -/
namespace FewTimes
/-- `v` has the first bits 0, and for the last bits `a` is known and not `L`.  If nothing is known about them, it is `x`. -/
def misses (first D : ℕ) (t : Tree) (x : Bool) (v : ℕ) : Bool := Nat.beq (v % 2 ^ first) 0 && match t.look (v / 2 ^ first % 2 ^ (D - first)) with
  | none => x
  | Option.some a => !Nat.beq (a % 2) (v / 2 ^ D)
/-- The same for the kernel, with `M = 2^first`, `R = 2^(D − first)` and `P = 2^D` -/
noncomputable def missK (M R P : ℕ) (t : Tree) (x : Bool) (v : ℕ) : Bool := Bool.rec (motive := fun _ => Bool) false
  (force (Nat.mod (Nat.div v M) R) fun w => force (Nat.div v P) fun l => t.find (fun a => Bool.rec (motive := fun _ => Bool) true false (Nat.beq (Nat.mod a 2) l)) x w) (Nat.beq (Nat.mod v M) 0)
theorem missK_eq (first D : ℕ) (t : Tree) (x : Bool) : missK (2 ^ first) (2 ^ (D - first)) (2 ^ D) t x = misses first D t x := by
  funext v
  rw [missK, misses, force_eq, force_eq, Tree.find_eq]
  change Bool.rec (motive := fun _ => Bool) false (match t.look (v / 2 ^ first % 2 ^ (D - first)) with | none => x | Option.some a => Bool.rec (motive := fun _ => Bool) true false (Nat.beq (a % 2) (v / 2 ^ D))) (Nat.beq (v % 2 ^ first) 0) = _
  cases Nat.beq (v % 2 ^ first) 0 <;> cases t.look (v / 2 ^ first % 2 ^ (D - first)) <;> try rfl
  rename_i a
  show Bool.rec (motive := fun _ => Bool) true false _ = !_
  cases Nat.beq (a % 2) (v / 2 ^ D) <;> rfl
theorem misses_only {first D : ℕ} {t : Tree} {x : Bool} (v : ℕ) (h : misses first D t x v = true) : v % 2 ^ first = 0 := by
  rw [misses, Bool.and_eq_true] at h; exact Nat.eq_of_beq_eq_true h.1

/-- **The check of the kernel** for one of the two events -/
noncomputable def eventK (first D : ℕ) (t : Tree) (x : Bool) (units : List (ℕ × ℕ)) (ms : List ℕ) (W : Shares) (A B : ℕ) : Bool :=
  force (Nat.pow 2 first) fun M => force (Nat.pow 2 (Nat.sub D first)) fun R => force (Nat.pow 2 D) fun P => Bool.rec (motive := fun _ => Bool) (twoK (missK M R P t x) first units ms (seen W) A B) false (missK M R P t x 0)
theorem eventK_right {first D : ℕ} {t : Tree} {x : Bool} {units : List (ℕ × ℕ)} {ms : List ℕ} {W : Shares} {A B : ℕ} (tallied : tally units ((seen W).map (kindOf (units.map (·.1)))) = true)
    (ok : eventK first D t x units ms W A B = true) : ∀ k < 3, counts (misses first D t x) (kindOf (units.map (·.1))) (seen W) 0 k = [0, A, B].getD k 0 := by
  simp only [eventK, force_eq] at ok
  rw [show missK (Nat.pow 2 first) (Nat.pow 2 (Nat.sub D first)) (Nat.pow 2 D) t x = misses first D t x from missK_eq ..] at ok
  cases e : misses first D t x 0 with
  | true => rw [e] at ok; cases ok
  | false => rw [e] at ok; exact two_right misses_only e tallied ok
end FewTimes

/-! ## The lines of the derivation -/

/-- What a line of the derivation says.  `x` is `false` for the event `a(∂T) ≠ ?, L(T) ≠ a(∂T)`, and `true` for `L(T) ≠ a(∂T)`, where `?` is no value of `L(T)`. -/
inductive KeptFewFact
  /-- A line of `KeptRange` -/
  | of (φ : KeptRangeFact)
  /-- `∀ s with s₀ = 0, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s) if a(s) ≠ ?` -/
  | known
  /-- `ℙ[ ∂T₀ = 0 ] = P₀·Σ Nₖ·(p/L)ᵏ` and `ℙ[ ∂T₀ = 0, … ] = P₀·Σ Aₖ·(p/L)ᵏ` with `Aₖ ≤ Nₖ`, and these are the first numbers. -/
  | numbers (x : Bool) (T A : List ℕ)
  /-- `ℙ[ … | ∂T₀ = 0 ] ⋈ q` -/
  | given (x : Bool) (s : Sign) (q : Rate)

/-- `ℙ[ ∂T₀ = 0, … ]` for one of the two events -/
noncomputable def Curved.misses (c : Curved) (first D : ℕ) (t : Tree) (x : Bool) (p : ℝ) : ℝ := ℙ (c.shares.map (times (p / c.L))) fun T => FewTimes.misses first D t x T.flips = true

section
variable (e : Experiment n) (f : Found) (S : Priced) (c : Curved) (like : List (List Rate)) (first : ℕ) (t : Tree)
def KeptFewFact.Holds (V : Values) : KeptFewFact → Prop
  | of φ => φ.Holds e f S c like first V
  | known => ∀ T, S.Table f T → ∀ s < 2 ^ f.asked.bits.length, s % 2 ^ first = 0 → ∀ V', e.MadeFor like V' → ∀ C, S.Near e V' T s C → ∀ a, t.look (s / 2 ^ first) = Option.some a → S.weighs.graph.observables C = a % 2
  | numbers x T A => ∃ N M : ℕ → ℕ, (∀ k < T.length, N k = T.getD k 0) ∧ (∀ k < A.length, M k = A.getD k 0) ∧ (∀ k, M k ≤ N k) ∧
      Curve (fun y => c.zeros first (c.L * y)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ)) ∧
      Curve (fun y => c.misses first f.asked.bits.length t x (c.L * y)) (noErrors c.units) id (fun k => M k) (1 / (c.L * c.P : ℕ))
  | given x s q => 0 < c.zeros first (V.number c.x) ∧ s.Holds (c.misses first f.asked.bits.length t x (V.number c.x) / c.zeros first (V.number c.x)) (q.at V)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Priced} {c : Curved} {like : List (List Rate)} {first : ℕ} {t : Tree} {V : Values}

/-- **By the kernel**, for every `p′` at once: a set that gives the answer, and a search in the graph that finds none with the other answer that is about as light -/
theorem H_few_known {r m g κ K D fuel : ℕ} {l : List (ℕ × ℕ)} {R : List LerProof.Syndromes.Kind} {Q : Shares} {x : String}
    (ok : FewTimes.answersK D first r m fuel κ g S.weighs.graph l R t = true) (bits : f.asked.bits.length = D)
    (fitted : S.weighs.fits S.den D S.shares Q = true) (ranged : Weighs.ranged S.den Q K l = true) (unit : S.den * S.α = S.L * S.β) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true)
    (hα : 0 < S.α) (room : ∀ V', e.MadeFor like V' → K * S.δ.at (e.noise.values V') ≤ κ) (made : ∀ V', e.MadeFor like V' → S.Value e V' (V'.number x) ∧ 0 < V'.number x) :
    KeptFewFact.known.Holds e f S c like first t V := by
  subst bits
  intro T is s hs zero V' hV' C near a known
  obtain ⟨value, pos⟩ := made V' hV'
  obtain ⟨μ, μ0, between⟩ := Weighs.ranged_right fitted is unit hα ranged value.value pos value.high
  have back : s / 2 ^ first * 2 ^ first = s := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero zero)
  exact FewTimes.answers_right ok μ0 between (Nat.cast_nonneg K) (room V' hV') known (by rw [back]; exact near.1) (observables_small small C) (by rw [back]; exact near.2)

theorem Curved.misses_eq {N : ℕ} {x : Bool} {D : ℕ} (low : ∀ r ∈ c.shares, ∀ a ∈ r, a.1 < 2 ^ N) (p : ℝ) : c.misses first D t x p = likely (FewTimes.misses first D t x) (p / c.L) c.shares 0 := (likely_eq low _ _).symm

/-- **H-numbers**: the kernel has read the numbers for `d₀` alone as digits, and those for one and two errors are a sum over errors and pairs of errors. -/
theorem H_few_numbers {m α β X b D A B : ℕ} {x : Bool} {kinds : List (ℕ × ℕ)} {T T' ms : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (all : ∀ k < T.length, counts (quiet first) (kindOf (kinds.map (·.1))) (seen (cut first c.shares)) 0 k = T.getD k 0) (bits : f.asked.bits.length = D)
    (counted : tally kinds ((seen (cut first c.shares)).map (kindOf (kinds.map (·.1)))) = true) (counted' : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true)
    (change : changes b kinds c.units T T' = true) (small : smaller X c.units = true) (unit : X = c.L * c.P) (ok : FewTimes.eventK first D t x c.units ms c.shares A B = true) :
    (KeptFewFact.numbers x T' [0, A, B]).Holds e f S c like first t V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit bits
  have back (y : ℝ) : (c.L : ℝ) * y / c.L = y := mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')
  refine ⟨_, _, (counts_changed counted counted' change all).2, FewTimes.eventK_right counted' ok, fun k => counts_mono (fun v h => ?_) _ _ _ _, ?_, ?_⟩
  · rw [quiet, Nat.beq_eq]; exact FewTimes.misses_only v h
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun y => ?_)).mp (event_series (quiet first) counted' small)
    rw [Curved.zeros_eq low, back]
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun y => ?_)).mp (event_series (FewTimes.misses first f.asked.bits.length t x) counted' small)
    rw [Curved.misses_eq low, back]

/-- What the lines about both ends need: they are written in decimals, `f` has only the numbers `A`, and `F` has the numbers `T` after them. -/
def Curved.fewRates (c : Curved) (T A : List ℕ) (C : ℕ) (top : ℕ × ℕ) (k K g G : List (ℕ × ℕ)) : Bool :=
  (Nat.blt 0 c.L && kindsAre c.L c.kinds c.units && below c.L 0 k T && above c.L 0 K (T ++ [C]) && below c.L 0 g A && above c.L 0 G (A ++ (T ++ [C]).drop A.length) && begins k && begins K &&
    covers (Nat.mul c.L c.P) (Nat.pow 10 top.2) c.units T C top.1) && Nat.ble A.length T.length

theorem poly_append {x : ℝ} : ∀ A B : List ℕ, poly (A ++ B) x = poly A x + x ^ A.length * poly B x
  | [], B => by simp [poly]
  | a :: A, B => by rw [List.cons_append, poly, poly_append A B, poly, List.length_cons, pow_succ]; ring

/-- **From the first numbers to both ends of both numbers** -/
theorem Curved.few_right {z o : ℝ → ℝ} {N M : ℕ → ℕ} {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)} (first : ∀ k < T.length, N k = T.getD k 0) (second : ∀ k < A.length, M k = A.getD k 0)
    (le : ∀ k, M k ≤ N k) (curve : Curve (fun x => z (c.L * x)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ)))
    (curve' : Curve (fun x => o (c.L * x)) (noErrors c.units) id (fun k => M k) (1 / (c.L * c.P : ℕ))) (one : z (1 / c.P) ≤ (top.1 : ℝ) / 10 ^ top.2) (ok : c.fewRates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) :
    ((Rate.curve c.x c.kinds k).at V ≤ z (V.number c.x) ∧ z (V.number c.x) ≤ (Rate.curve c.x c.kinds K).at V) ∧ 0 < z (V.number c.x) ∧
      (Rate.div (.sums c.x g) (.sums c.x K)).at V ≤ o (V.number c.x) / z (V.number c.x) ∧ o (V.number c.x) / z (V.number c.x) ≤ (Rate.div (.sums c.x G) (.sums c.x k)).at V := by
  simp only [Curved.fewRates, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨L₀, kinds⟩, hk⟩, hK⟩, hg⟩, hG⟩, k₀⟩, K₀⟩, last⟩, short⟩ := ok
  have L' : (0 : ℝ) < c.L := Nat.cast_pos.2 L₀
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
    rwa [show (c.L : ℝ) * (1 / (c.L * c.P : ℕ)) = 1 / c.P by push_cast; field_simp, Nat.cast_pow, Nat.cast_ofNat]) last y0 y1
  have sums (T : List ℕ) {N : ℕ → ℕ} (h : ∀ k < T.length, N k = T.getD k 0) : ∑ k ∈ Finset.range T.length, (N k : ℝ) * id y ^ k = poly T y := by
    rw [poly_eq]; exact Finset.sum_congr rfl fun k hk => by rw [h k (Finset.mem_range.1 hk)]; rfl
  -- the numbers of all ways, those with at most as many errors as `A` has first
  set rest := (T ++ [C]).drop A.length with hrest
  have parts : poly (T ++ [C]) y = ∑ k ∈ Finset.range A.length, (N k : ℝ) * id y ^ k + y ^ A.length * poly rest y := by
    have cut : (T ++ [C]).take A.length = T.take A.length := by rw [List.take_append_of_le_length short]
    conv_lhs => rw [← List.take_append_drop A.length (T ++ [C]), poly_append, cut, List.length_take, Nat.min_eq_left short]
    congr 1
    have := sums (T.take A.length) (N := N) fun k hk => by
      rw [List.length_take, Nat.min_eq_left short] at hk
      rw [first k (hk.trans_le short), List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_take_of_lt hk]
    rwa [List.length_take, Nat.min_eq_left short, eq_comm] at this
  have low' := curve'.lower (m := A.length) (c := fun k => (M k : ℝ)) (fun _ _ => le_rfl) y0 y1
  have total : z (c.L * y) ≤ noErrors c.units y * poly (T ++ [C]) y := by
    have := both.2; rw [← poly_more] at this; exact this
  have high' := curve.part curve' (m := A.length) (C := y ^ A.length * poly rest y) (fun k => Nat.cast_le.2 (le k)) y0 y1 some (by rw [← parts]; exact total)
  rw [sums A second] at low' high'
  rw [← poly_append] at high'
  replace both := And.intro both.1 total
  try dsimp only at both low' high'
  rw [back] at both low' high'
  have e₁ : decimals k (V.number c.x) ≤ poly T y := by simpa using decimals_le L₀ p0 hk
  have e₂ : poly (T ++ [C]) y ≤ decimals K (V.number c.x) := by simpa using le_decimals L₀ p0 hK
  have e₃ : decimals g (V.number c.x) ≤ poly A y := by simpa using decimals_le L₀ p0 hg
  have e₄ : poly (A ++ rest) y ≤ decimals G (V.number c.x) := by simpa using le_decimals L₀ p0 hG
  have pk := begins_pos p0 k₀
  have pK := begins_pos p0 K₀
  set z := z (V.number c.x)
  set o := o (V.number c.x)
  set Q := noErrors c.units y
  have z₁ : Q * decimals k (V.number c.x) ≤ z := (mul_le_mul_of_nonneg_left e₁ some.le).trans both.1
  have z₂ : z ≤ Q * decimals K (V.number c.x) := both.2.trans (mul_le_mul_of_nonneg_left e₂ some.le)
  have o₁ : Q * decimals g (V.number c.x) ≤ o := (mul_le_mul_of_nonneg_left e₃ some.le).trans low'
  have o₂ : o ≤ Q * decimals G (V.number c.x) := high'.trans (mul_le_mul_of_nonneg_left e₄ some.le)
  have pos : 0 < z := (mul_pos some pk).trans_le z₁
  have g₀ := decimals_nonneg p0 g
  have G₀ := decimals_nonneg p0 G
  refine ⟨⟨?_, ?_⟩, pos, ?_, ?_⟩
  · rw [Rate.curve_at L₀ kinds]; exact z₁
  · rw [Rate.curve_at L₀ kinds]; exact z₂
  · rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pK pos]
    calc _ ≤ decimals g (V.number c.x) * (Q * decimals K (V.number c.x)) := mul_le_mul_of_nonneg_left z₂ g₀
      _ = Q * decimals g (V.number c.x) * decimals K (V.number c.x) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right o₁ pK.le
  · rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pos pk]
    calc _ ≤ Q * decimals G (V.number c.x) * decimals k (V.number c.x) := mul_le_mul_of_nonneg_right o₂ pk.le
      _ = decimals G (V.number c.x) * (Q * decimals k (V.number c.x)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left z₁ G₀

section
variable {x : Bool} {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)} (numbers : (KeptFewFact.numbers x T A).Holds e f S c like first t V)
  (one : (KeptFewFact.of (.top (.num top.1 top.2))).Holds e f S c like first t V) (ok : c.fewRates T A C top k K g G = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P)
include numbers one ok inside
theorem H_few_often_low : (KeptFewFact.of (.often .ge (.curve c.x c.kinds k))).Holds e f S c like first t V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5⟩ := numbers; exact (Curved.few_right h1 h2 h3 h4 h5 one ok inside).1.1
theorem H_few_often_high : (KeptFewFact.of (.often .le (.curve c.x c.kinds K))).Holds e f S c like first t V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5⟩ := numbers; exact (Curved.few_right h1 h2 h3 h4 h5 one ok inside).1.2
theorem H_few_given_low : (KeptFewFact.given x .ge (.div (.sums c.x g) (.sums c.x K))).Holds e f S c like first t V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5⟩ := numbers; have := Curved.few_right h1 h2 h3 h4 h5 one ok inside; exact ⟨this.2.1, this.2.2.1⟩
theorem H_few_given_high : (KeptFewFact.given x .le (.div (.sums c.x G) (.sums c.x k))).Holds e f S c like first t V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5⟩ := numbers; have := Curved.few_right h1 h2 h3 h4 h5 one ok inside; exact ⟨this.2.1, this.2.2.2⟩
end

/-! ### From the answers to the event -/

/-- The last bits of what is flipped -/
theorem last_of {D v : ℕ} (less : first ≤ D) : v / 2 ^ first % 2 ^ (D - first) = v % 2 ^ D / 2 ^ first ∧ v % 2 ^ D % 2 ^ first = v % 2 ^ first := by
  have split : 2 ^ D = 2 ^ first * 2 ^ (D - first) := by rw [← pow_add, Nat.add_sub_cancel' less]
  exact ⟨by rw [split, Nat.mod_mul_right_div_self], Nat.mod_mod_of_dvd _ (pow_dvd_pow 2 less)⟩

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true) (less : first ≤ f.asked.bits.length)
  {m α β : ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (value : (e.noise.values V).number c.x = V.number c.x) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ α / β) {q : Rate}
include each one small less shared value inside

/-- **H-weaken**: `E` happens if the answer is known and not `L(T)`. -/
theorem H_few_weaken_low (takes : (KeptFewFact.of .takes).Holds e f S c like first t V) (known : KeptFewFact.known.Holds e f S c like first t V)
    (given : (KeptFewFact.given false .ge q).Holds e f S c like first t V) : (KeptFewFact.of (.bound .ge q)).Holds e f S c like first t V := fun T is decoder kept => by
  obtain ⟨V', made, takes⟩ := takes T is decoder kept
  refine ⟨given.1, given.2.trans (div_le_div_of_nonneg_right (Found.likely_mono shared (by simpa [Terms.Right] using value) inside.1 inside.2 fun v hv on => ?_) given.1.le)⟩
  rw [one] at hv
  obtain ⟨last, zeros⟩ := last_of (v := v) less
  rw [FewTimes.misses, Bool.and_eq_true, Nat.beq_eq, last, ← zeros] at on
  have hs := Nat.mod_lt v (Nat.two_pow_pos f.asked.bits.length)
  have hl : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (by rwa [← pow_succ])
  obtain ⟨C, near, answer⟩ := takes _ hs on.1
  simp only [Asked.reads, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨?_, on.1⟩
  rw [answer, Asked.one_at each one _ hl _ (observables_small small C)]
  obtain ⟨zero, on⟩ := on
  cases h : t.look (v % 2 ^ f.asked.bits.length / 2 ^ first) with
  | none => rw [h] at on; cases on
  | some a =>
    rw [h] at on
    change (!Nat.beq (a % 2) (v / 2 ^ f.asked.bits.length)) = true at on
    rw [known T is _ hs zero V' made C near a h]
    exact decide_eq_true fun is => by rw [is, show Nat.beq _ _ = true from Nat.beq_refl _] at on; cases on
/-- **H-weaken**: if `E` happens, the answer is not known, or not `L(T)`. -/
theorem H_few_weaken_high (takes : (KeptFewFact.of .takes).Holds e f S c like first t V) (known : KeptFewFact.known.Holds e f S c like first t V)
    (given : (KeptFewFact.given true .le q).Holds e f S c like first t V) : (KeptFewFact.of (.bound .le q)).Holds e f S c like first t V := fun T is decoder kept => by
  obtain ⟨V', made, takes⟩ := takes T is decoder kept
  refine ⟨given.1, (div_le_div_of_nonneg_right (Found.likely_mono shared (by simpa [Terms.Right] using value) inside.1 inside.2 fun v hv on => ?_) given.1.le).trans given.2⟩
  rw [one] at hv
  obtain ⟨last, zeros⟩ := last_of (v := v) less
  have hs := Nat.mod_lt v (Nat.two_pow_pos f.asked.bits.length)
  have hl : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (by rwa [← pow_succ])
  simp only [Asked.reads, Bool.and_eq_true, decide_eq_true_eq] at on
  obtain ⟨C, near, answer⟩ := takes _ hs on.2
  rw [answer, Asked.one_at each one _ hl _ (observables_small small C)] at on
  rw [FewTimes.misses, Bool.and_eq_true, Nat.beq_eq, last, ← zeros]
  refine ⟨on.2, ?_⟩
  cases h : t.look (v % 2 ^ f.asked.bits.length / 2 ^ first) with
  | none => rfl
  | some a =>
    have ne := of_decide_eq_true on.1
    rw [known T is _ hs on.2 V' made C near a h] at ne
    show (!Nat.beq (a % 2) (v / 2 ^ f.asked.bits.length)) = true
    rw [Bool.not_eq_true', Bool.eq_false_iff]
    exact fun h => ne (Nat.eq_of_beq_eq_true h)
end
end

/-! ## The text -/
namespace KeptFewFact
variable (e : Experiment n) (f : Found) (c : Curved) (first : ℕ) (t : Tree)
/-- How many entries of the tree have the answer `a` -/
def entries (a : ℕ) : Tree → ℕ
  | .leaf => 0
  | .node l _ v r => entries a l + (if v % 2 = a then 1 else 0) + entries a r
/-- **`a(s)`**: what every decoder answers for the values of `s` in the tree, and `?` for all others -/
def answers : String :=
  let D := f.asked.bits.length
  s!"a(s) ≔ 1 for {entries 1 t} values of {if first + 1 = D then s!"s[{first}]" else s!"s[{first}..{D - 1}]"}, 0 for {entries 0 t} others, and ? for the rest"
/-- `L(T) ≠ a(∂T)` -/
def event (x : Bool) : String := if x then "L(T) ≠ a(∂T)" else "a(∂T) ≠ ?, L(T) ≠ a(∂T)"
/-- The numbers of `A` have their names one by one. -/
def names (N : String) (k : ℕ) : String := comma ((List.range k).map fun i => N ++ String.ofList ((toString i).toList.map fun d => Char.ofNat (d.toNat - 48 + 0x2080)))
def text : KeptFewFact → String
  | of φ => φ.text e f c first 0 0
  | known => s!"∀ s with {(firstBits first).replace "∂T" "s"}, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s) if a(s) ≠ ?"
  | numbers x T A => s!"ℙ[ {firstBits first} ] = P₀{p}·Σ Nₖ·{y}ᵏ,  ℙ[ {firstBits first}, {event x} ] = P₀{p}·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  {names "N" T.length} = {comma (T.map toString)},  {names "A" A.length} = {comma (A.map toString)}"
  | given x s q => s!"ℙ[ {event x} | {firstBits first} ] {Fact.sign s} {KeptRangeFact.text.named q s!"f{p}/K{p}" s!"F{p}/k{p}" e.ends}"
where
  p : String := Noise.given e.numbers
  y : String := if c.L = 1 then c.x else s!"({c.x}/{c.L})"
end KeptFewFact

/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)`, `C`, `near(s, p′)` and `a(s)` are -/
def Priced.textForKeptFew (e : Experiment n) (f : Found) (S : Priced) (like : List (List Rate)) (first : ℕ) (t : Tree) : List String :=
  S.textForRange e like ++ [KeptFewFact.answers f first t]
end LogicalQ
