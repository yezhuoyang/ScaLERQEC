import LogicalQ.AsCircuit
import LogicalQ.BackwardsFast
import LerProof.SyndromesEnds
import DecoderProof.Blossom
import LogicalQ.Logarithms
/-!
# Both ends from a sum over all syndromes

For a circuit with few detectors the kernel can add up how likely each syndrome is, for each value of `L(T)`.  With the promise of a decoder that
its answer belongs to a lightest set of edges, this is the rate:

    { s = ∂T }  c ← D(s)  { c = L(C) }          for a lightest C with ∂C = ∂T
    low ≤ ℙ[ L(C) ≠ L(T) for every lightest C with ∂C = ∂T ]
    ℙ[ L(C) ≠ L(T) for some lightest C with ∂C = ∂T ] ≤ high
    ─────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

If two lightest sets flip different things, the promise does not say which one the decoder takes.  So both ends hold for each order of such ties.

The errors and their probabilities are those that the kernel finds in the program with its noise (`Asked.quick`).
-/
namespace LogicalQ
open DecoderProof (Graph Choice)
open DecoderProof.IR (Tabled)
open LerProof (ind)
variable {n : ℕ}

/-- **`{ s = ∂T } c ← D(s) { c = L(C) }`** for a lightest set `C` of edges with `∂C = ∂T`, for all syndromes of `D` detectors.  There is always an answer. -/
def Experiment.Lightest (e : Experiment n) (G : Graph) (D : ℕ) : Prop := ∀ s < 2 ^ D, ∃ C, G.Best s C ∧ e.decoder.decoder s = some (G.observables C)

/-- The two promises of a decoder, one about its answers and one that there is an answer, if they hold for edges with each syndrome. -/
theorem Experiment.lightest_of {e : Experiment n} {G : Graph} {D : ℕ} {P : Choice → Prop} (lightest : e.decoder.promising.Lightest G D)
    (answered : e.decoder.promising.Answered G P) (sound : e.decoder.sound = true) (sized : e.decoder.sized = true)
    (every : ∀ s < 2 ^ D, ∃ T, G.syndrome T = s ∧ P T) : e.Lightest G D := by
  intro s hs
  obtain ⟨T, rfl, hT⟩ := every s hs
  obtain ⟨o, a⟩ := answered T hT ()
  obtain ⟨C, best, same⟩ := lightest _ hs () o a
  exact ⟨C, best, by rw [(Tabled.answers_iff sound sized).1 a, same]⟩

private theorem reaches_of {G G' : Graph} (h : ∀ g ∈ G', g ∈ G) (x : Choice) : LerProof.Reaches G (G'.syndrome x) := by
  induction G' generalizing x with
  | nil => exact ⟨DecoderProof.quiet, by rw [Graph.syndrome_eq, DecoderProof.pick_quiet]; rfl⟩
  | cons g G' ih =>
    rw [List.forall_mem_cons] at h
    show LerProof.Reaches G ((if x 0 then g.dets else 0) ^^^ _)
    split
    · exact (LerProof.Reaches.edge h.1).xor (ih h.2 _)
    · rw [Nat.zero_xor]; exact ih h.2 _

/-- Edges from a forest that leads from every detector to a boundary: `order` has the edges in the order of the forest. -/
theorem reached {G G' : Graph} (order : G.Perm G') {forest : List ℕ} {D : ℕ} (h : LerProof.spread G' forest 0 = some (2 ^ D - 1)) :
    ∀ s < 2 ^ D, ∃ T, G.syndrome T = s := fun s low => by
  obtain ⟨x, rfl⟩ := LerProof.spread_sound h s (by rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt low])
  exact reaches_of (fun _ => order.mem_iff.2) x

/-! ## The weights -/

namespace Weighs
variable {w : Weighs}

/-- `W` with the edges in the place of the outputs -/
def within (w : Weighs) (W : Noise.Shares) : Noise.Shares := (W.zip w.split).map fun r => (r.1.zip r.2).map fun x => (x.2, x.1.2)
/-- `∏ (den − 2·k)` for the edge number `i`, and `∏ den`, over the places where it is in an error -/
def products (den i : ℕ) (M : Noise.Shares) : ℕ × ℕ := M.foldr (fun r x =>
  let k := (r.map fun a => if a.1.testBit i then a.2 else 0).sum
  if k = 0 then x else ((den - 2 * k) * x.1, den * x.2)) (1, 1)
/-- **The check of the edges.**  `M` is `within W`. -/
def fits (w : Weighs) (den D : ℕ) (W M : Noise.Shares) : Bool :=
  Nat.blt 0 den && decide (w.within W = M) && (decide (W.length = w.split.length) && (W.zip w.split).all fun r => decide (r.1.length = r.2.length) &&
    (r.1.zip r.2).all fun x => x.1.1 = w.flips D x.2) && M.all fun r => Nat.ble (2 * (r.map (·.2)).sum) den
/-- **The check of the weights**: the number `i` of the list is `k·ln((1 − P)/P)`, rounded, for the edge number `i`. -/
def sharp (den : ℕ) (M : Noise.Shares) (k : ℕ) (l : List ℕ) : Bool := l.zipIdx.all fun e => let x := products den e.2 M; rounded k e.1 (x.2 - x.1) (2 * x.2)

theorem products_right {den i : ℕ} (hd : 0 < den) {M : Noise.Shares} (small : ∀ r ∈ M, 2 * (r.map (·.2)).sum ≤ den) :
    0 < (products den i M).2 ∧ (products den i M).1 ≤ (products den i M).2 ∧
      ((products den i M).1 : ℝ) / (products den i M).2 = (M.map fun r => 1 - 2 * ((r.map fun a => if a.1.testBit i then (a.2 : ℝ) / den else 0).sum)).prod := by
  induction M with
  | nil => simp [products]
  | cons r M ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    obtain ⟨h1, h2, h3⟩ := ih small.2
    have hd' : (den : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
    have cast : (r.map fun a => if a.1.testBit i then (a.2 : ℝ) / den else 0).sum = ((r.map fun a => if a.1.testBit i then a.2 else 0).sum : ℕ) / den := by
      clear small
      induction r with
      | nil => simp
      | cons a r ih => rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ih]; push_cast; split_ifs <;> ring
    have less : (r.map fun a => if a.1.testBit i then a.2 else 0).sum ≤ (r.map (·.2)).sum := List.sum_le_sum fun a _ => by split_ifs <;> omega
    have step : products den i (r :: M) = if (r.map fun a => if a.1.testBit i then a.2 else 0).sum = 0 then products den i M else
      ((den - 2 * (r.map fun a => if a.1.testBit i then a.2 else 0).sum) * (products den i M).1, den * (products den i M).2) := rfl
    rw [step, List.map_cons, List.prod_cons, cast, ← h3]
    generalize (r.map fun a => if a.1.testBit i then a.2 else 0).sum = k at less
    split_ifs with z
    · subst z; exact ⟨h1, h2, by simp⟩
    · refine ⟨Nat.mul_pos hd h1, Nat.mul_le_mul (Nat.sub_le _ _) h2, ?_⟩
      have h1' : ((products den i M).2 : ℝ) ≠ 0 := by exact_mod_cast h1.ne'
      rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_sub (by omega)]
      push_cast
      field_simp

end Weighs

namespace Noise

theorem observables_small {G : Graph} (h : (G.all fun g => decide (g.obs < 2)) = true) : ∀ x : DecoderProof.Choice, G.observables x < 2 := by
  induction G with
  | nil => exact fun _ => Nat.zero_lt_two
  | cons g G ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    intro x
    show (if x 0 then g.obs else 0) ^^^ Graph.observables G _ < 2 ^ 1
    exact Nat.xor_lt_two_pow (by split <;> [exact h.1; exact Nat.zero_lt_two]) (ih h.2 _)

/-- For one comparison of the answer: no answer, or another value. -/
theorem Asked.one_at {A : Asked} (each : A.each = true) (one : A.parts.length = 1) (l : ℕ) (hl : l < 2) (o : ℕ) (ho : o < 2) : A.at l (some o) = decide (o ≠ l) := by
  rw [Asked.each_at each, one]
  rcases Nat.lt_succ_iff_lt_or_eq.1 hl with h | rfl <;> rcases Nat.lt_succ_iff_lt_or_eq.1 ho with h' | rfl <;>
    (try obtain rfl := Nat.lt_one_iff.1 h) <;> (try obtain rfl := Nat.lt_one_iff.1 h') <;> decide

/-- Only the values of the observables count. -/
theorem expect_low {C : LerProof.Circuit} (f : ℕ → ℕ → ℚ) : C.expect f = C.expect fun s l => f s (l % 2 ^ C.observables.length) := by
  unfold LerProof.Circuit.expect
  congr 1; funext s
  show f _ _ = f _ (_ % _)
  rw [Nat.mod_eq_of_lt (LerProof.Tables.parities_lt s.m C.observables)]

theorem expect_congr {C : LerProof.Circuit} {f g : ℕ → ℕ → ℚ} (same : ∀ s, ∀ l < 2 ^ C.observables.length, f s l = g s l) : C.expect f = C.expect g := by
  rw [expect_low f, expect_low g]
  congr 1; funext s l; exact same s _ (Nat.mod_lt _ (Nat.two_pow_pos _))

/-- What is not greater for each syndrome and each value of the observables has no greater mean. -/
theorem expect_mono {C : LerProof.Circuit} (proper : C.Proper) {f g : ℕ → ℕ → ℚ}
    (le : ∀ s < 2 ^ C.detectors.length, ∀ l < 2 ^ C.observables.length, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
  rw [expect_low f, expect_low g, ← LerProof.Circuit.withNoise_law proper, ← LerProof.Circuit.withNoise_law proper]
  exact (C.withNoise proper).mono fun T => le _ ((LerProof.Circuit.shows_all proper).small T) _ (Nat.mod_lt _ (Nat.two_pow_pos _))

/-- The rate of the decoder `d`: the errors flip the detectors `s` and the parts `l` of the event. -/
def Asked.rate (A : Asked) (C : LerProof.Circuit) (d : ℕ → Option ℕ) : ℚ := C.expect fun s l => if A.at l (d s) then 1 else 0
/-- The answer of `d` belongs to a set of edges that weighs at most `κ` more than a lightest one, for all `s` of `D` bits. -/
def CloseTo (G : Graph) (D κ : ℕ) (d : ℕ → Option ℕ) : Prop := ∀ s < 2 ^ D, ∃ C, G.Best s C κ ∧ d s = some (G.observables C)

section
variable {A : Asked} (each : A.each = true) (one : A.parts.length = 1) {C : LerProof.Circuit} {G : Graph} {κ : ℕ} {q : ℚ} (proper : C.Proper)
  (detectors : C.detectors.length = A.bits.length) (observables : C.observables.length = 1) (small : (G.all fun g => decide (g.obs < 2)) = true) {d : ℕ → Option ℕ}
include each one proper detectors observables small

/-- **The lower end**: the errors for which all these sets give another value than theirs. -/
theorem least_of (lower : q ≤ C.expect fun s l => ind (∀ x, G.Best s x κ → G.observables x ≠ l)) (is : CloseTo G A.bits.length κ d) : q ≤ A.rate C d := by
  refine le_trans lower (expect_mono proper fun s hs l hl => ?_)
  rw [observables] at hl
  obtain ⟨C, best, answer⟩ := is s (detectors ▸ hs)
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
  by_cases h : ∀ x, G.Best s x κ → G.observables x ≠ l
  · rw [LerProof.ind_true h, if_pos (decide_eq_true (h C best))]
  · rw [LerProof.ind_false h]; split <;> norm_num
/-- **The upper end**: the errors for which not all these sets give their value. -/
theorem most_of (upper : (C.expect fun s l => ind (¬ ∀ x, G.Best s x κ → G.observables x = l)) ≤ q) (is : CloseTo G A.bits.length κ d) : A.rate C d ≤ q := by
  refine le_trans (expect_mono proper fun s hs l hl => ?_) upper
  rw [observables] at hl
  obtain ⟨C, best, answer⟩ := is s (detectors ▸ hs)
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
  by_cases h : ∀ x, G.Best s x κ → G.observables x = l
  · rw [if_neg (by simp [h C best])]; exact LerProof.ind_nonneg _
  · rw [LerProof.ind_true h]; split <;> norm_num
end

/-- **A lower end for every decoder**: if every function to an answer or `⊥` gives another value than `l` at least this often, or no value. -/
theorem every_of {A : Asked} (each : A.each = true) (some : 0 < A.parts.length) {C : LerProof.Circuit} {q : ℚ} (proper : C.Proper)
    (observables : C.observables.length = A.parts.length) (lower : ∀ D : ℕ → Option ℕ, q ≤ C.expect fun s l => ind (D s ≠ .some l)) (d : ℕ → Option ℕ) :
    q ≤ A.rate C d := by
  refine le_trans (lower fun s => (d s).map (· % 2 ^ A.parts.length)) (expect_mono proper fun s _ l hl => ?_)
  rw [observables] at hl
  rw [Asked.each_at each]
  cases hd : d s with
  | none => rw [if_pos (List.any_eq_true.2 ⟨0, List.mem_range.2 some, rfl⟩)]; exact LerProof.ind_le_one _
  | some o =>
    dsimp only
    by_cases h : o % 2 ^ A.parts.length = l
    · rw [LerProof.ind_false (by simp [h])]; split <;> norm_num
    · rw [if_pos]
      · exact LerProof.ind_le_one _
      · by_contra none
        simp only [List.any_eq_true, List.mem_range, not_exists, not_and, Bool.not_eq_true] at none
        refine h (Nat.eq_of_testBit_eq fun k => ?_)
        rw [Nat.testBit_mod_two_pow]
        by_cases hk : k < A.parts.length
        · have := none k hk
          simp only [hk, decide_true, Bool.true_and]
          revert this; cases o.testBit k <;> cases l.testBit k <;> decide
        · rw [Nat.testBit_lt_two_pow (hl.trans_le (Nat.pow_le_pow_right (by norm_num) (by omega)))]; simp [hk]

theorem asCircuit_detectors {den D K : ℕ} {W : Shares} : (asCircuit den D K W).detectors.length = D := by simp [asCircuit]
theorem asCircuit_observables {den D K : ℕ} {W : Shares} : (asCircuit den D K W).observables.length = K := by simp [asCircuit]

end Noise
open Noise

/-- The errors that the kernel finds in the program with its noise, with the shares of their probabilities, are `W`. -/
def Found.shared (f : Found) (e : Experiment n) (names : Terms) (L m α β : ℕ) (W : Shares) : Bool :=
  match (e.start []).bind fun start => (f.asked.quick (n + e.apart.length) start f.given (unroll e.circuit) f.operators).bind fun T =>
      sharesOf T (f.asked.bits.length + f.asked.parts.length) names L m α β with
  | some W' => decide (W' = W)
  | none => false

/-- **The edges and the weights are those of the noise**: from the shares of the table to the probabilities of the edges. -/
theorem Weighs.fitted {w : Weighs} {D N : ℕ} {T : List Fault} {names : Terms} {L m α β den : ℕ} {W M : Shares}
    (fits : w.fits den D W M = true) (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ} (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) :
    w.Whole T D ∧ ∀ {k : ℕ} {l : List ℕ}, Weighs.sharp den M k l = true → ∀ e ∈ l.zipIdx, |(e.1 : ℝ) - k * w.exact V T e.2| ≤ 1 / 2 := by
  simp only [Weighs.fits, Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at fits
  obtain ⟨⟨⟨hd, rfl⟩, size, whole⟩, small⟩ := fits
  obtain ⟨-, -, -, rows⟩ := sharesOf_right is hn h0 h1 unit
  have sets : (T.map fun f => f.sets.map fun x => (x.1, x.2.at V)) = W.map fun r => r.map fun x => (x.1, (x.2 : ℝ) / den) := by
    have := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2) rows
    simp only [List.map_map, Function.comp_def, Fault.row, Shares.rows] at this
    refine this.trans (List.map_congr_left fun r _ => List.map_congr_left fun x _ => ?_)
    push_cast; rfl
  have both : ((T.zip w.split).map fun f => (f.1.sets.map fun x => (x.1, x.2.at V), f.2)) = (W.zip w.split).map fun r => (r.1.map fun x => (x.1, (x.2 : ℝ) / den), r.2) := by
    have := congrArg (·.zip w.split) sets
    simpa only [List.zip_map_left, Prod.map, id] using this
  have chance (i : ℕ) : w.chance V T i = (1 - ((w.within W).map fun r => 1 - 2 * ((r.map fun a => if a.1.testBit i then (a.2 : ℝ) / den else 0).sum)).prod) / 2 := by
    have := congrArg (List.map fun f : List (ℕ × ℝ) × List ℕ => 1 - 2 * ((f.1.zip f.2).map fun x => if x.2.testBit i then x.1.2 else 0).sum) both
    simp only [List.map_map, Function.comp_def, List.zip_map_left, Prod.map, id] at this
    rw [Weighs.chance, this]
    simp only [Weighs.within, List.map_map, Function.comp_def]
  refine ⟨⟨by simpa using (congrArg List.length sets).trans (by simpa using size), fun f hf => ?_⟩, fun {k l} rounds g hg => ?_⟩
  · have : (f.1.sets.map (fun x => (x.1, x.2.at V)), f.2) ∈ (W.zip w.split).map fun r => (r.1.map fun x => (x.1, (x.2 : ℝ) / den), r.2) := both ▸ List.mem_map_of_mem hf
    obtain ⟨r, hr, e⟩ := List.mem_map.1 this
    obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
    obtain ⟨long, all⟩ := whole r hr
    refine ⟨by have := congrArg List.length e₁; simp only [List.length_map] at this; rw [← this, long, e₂], fun x hx => ?_⟩
    have : ((x.1.1, x.1.2.at V), x.2) ∈ (r.1.map fun x => (x.1, (x.2 : ℝ) / den)).zip r.2 := by
      rw [e₁, e₂, List.zip_map_left]; exact List.mem_map_of_mem hx
    rw [List.zip_map_left] at this
    obtain ⟨y, hy, e⟩ := List.mem_map.1 this
    have e₁ : y.1.1 = x.1.1 := congrArg (·.1.1) e
    have e₂ : y.2 = x.2 := congrArg (·.2) e
    rw [← e₁, ← e₂]; exact all y hy
  · obtain ⟨h1, h2, h3⟩ := Weighs.products_right (i := g.2) hd small
    have := rounded_right (List.all_eq_true.1 rounds g hg)
    rw [Weighs.exact, chance, ← h3]
    have h1' : ((Weighs.products den g.2 (w.within W)).2 : ℝ) ≠ 0 := by exact_mod_cast h1.ne'
    have same : (((Weighs.products den g.2 (w.within W)).2 - (Weighs.products den g.2 (w.within W)).1 : ℕ) : ℝ) / ((2 * (Weighs.products den g.2 (w.within W)).2 : ℕ) : ℝ) =
        (1 - ((Weighs.products den g.2 (w.within W)).1 : ℝ) / (Weighs.products den g.2 (w.within W)).2) / 2 := by
      rw [Nat.cast_sub h2]; push_cast; field_simp
    rwa [same] at this

/-- The decoders that the assertion is about, for the errors `T` of the circuit. -/
def Experiment.About (e : Experiment n) (V : Values) (T : List Fault) (D : ℕ) (decoder : ℕ → Option ℕ) : Prop := match e.whose with
  | .own => decoder = e.decoder.decoder
  | .sets w => w.About (e.noise.values V) T D e.decoder.decoder decoder
  | .every => True
  | .kept _ => False
  | .keptSets w first _ => ∃ one, w.About (e.noise.values V) T D e.decoder.decoder one ∧ ∀ s, s % 2 ^ first = 0 → decoder s = one s

/-- **Every event about the bits of the decoder and the parts** has the probability that it has for the table `W`, for one value of the parameters: `den·t = L`, where every
rate is a multiple of `t/L`. -/
theorem Experiment.told (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ}
    (known : f.known e = true) (shared : f.shared e names L m α β W = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    {V : Values} (fits_V : e.data.Fits V) (inside : e.InRange V) (x : List Bool) :
    ∃ start T, e.start x = some start ∧ f.asked.table (n + e.apart.length) start f.given (unroll e.circuit) f.operators = some T ∧
      sharesOf T (f.asked.bits.length + f.asked.parts.length) names L m α β = some W ∧ ∀ φ : ℕ → ℕ → Bool,
        e.noise.Ends e.resting (n + e.apart.length) start f.given (unroll e.circuit) V f.operators (f.asked.tells φ) .eq
          (((asCircuit den f.asked.bits.length f.asked.parts.length W).expect fun d a => if φ d a then 1 else 0 : ℚ) : ℝ) := by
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
  refine ⟨signs.at e.bits.length x, T, by rw [e.start_signs, h3, Option.map_some], table, shares, fun φ => ?_⟩
  refine Model.told_certified fits table (fun c' hc => ?_) shares fits_V (value V inside) h0 h1 unit rfl
  obtain rfl := Option.some.inj (h4.symm.trans hc)
  rcases Bool.or_eq_true_iff.1 known with h | h
  · exact Asked.quiet (Asked.settledAll_right h _ _) _
  · exact Asked.known_right table h4 h

/-- **H-flow**: the program and the noise.  Each error flips the results and the operators that do not commute with it. -/
theorem H_flow_known {e : Experiment n} {f : Found} {V : Values} {names : Terms} {L m α β : ℕ} {W : Shares} (known : f.known e = true)
    (shared : f.shared e names L m α β W = true) : Fact.flow.Holds e f V := by
  intro x hx
  unfold Found.shared at shared
  split at shared <;> [skip; cases shared]
  rename_i found
  obtain ⟨start, h2, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, table, -⟩ := Option.bind_eq_some_iff.1 found
  unfold Found.known at known
  split at known <;> [rename_i signs c h3 h4; cases known]
  rw [e.start_signs, h3, Option.map_some, Option.some.injEq] at h2
  subst h2
  have table := Asked.quick_right table
  rw [Asked.table_signs _ _ _ _ [] x] at table
  refine ⟨signs.at e.bits.length x, c, by rw [e.start_signs, h3, Option.map_some], h4, fun φ decoder ψ E hψ => ?_⟩
  have quiet : f.asked.Quiet (n + e.apart.length) (signs.at e.bits.length x) c f.operators := by
    rcases Bool.or_eq_true_iff.1 known with h | h
    · exact Asked.quiet (Asked.settledAll_right h _ _) _
    · exact Asked.known_right table h4 h
  exact Asked.flipped (A := { f.asked with event := φ }) (T := T) table h4 quiet decoder hψ E

/-- **From a rate of the table to the assertion**, for one value of the parameters: `den·t = L`, where every rate is a multiple of `t/L`. -/
theorem Experiment.holds_shared (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ T, sharesOf T (f.asked.bits.length + f.asked.parts.length) names L m α β = some W →
      ∀ decoder, e.About V T f.asked.bits.length decoder → ∀ b ∈ e.ends, b.1.Holds (f.asked.rate (asCircuit den f.asked.bits.length f.asked.parts.length W) decoder : ℝ) (b.2.at V))
    (right : e.Right := by exact Experiment.right_none rfl)
    (weighs : ∀ w, e.whose = .sets w → ∀ V, e.InRange V → ∀ T, sharesOf T (f.asked.bits.length + f.asked.parts.length) names L m α β = some W →
      w.Right (e.noise.values V) T f.asked.bits.length e.decoder.decoder := by exact fun _ h => nomatch h)
    (lower : e.whose = .every → ∀ b ∈ e.ends, b.1 = .ge := by exact fun h => nomatch h) (some : ∀ l, e.whose ≠ .kept l := by exact fun _ h => nomatch h)
    (all : ∀ w k l, e.whose ≠ .keptSets w k l := by exact fun _ _ _ h => nomatch h) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, T, is, table, shares, told⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  have these : ∀ decoder, e.About V T f.asked.bits.length decoder → ∀ b ∈ e.ends, e.noise.Ends e.resting (n + e.apart.length) start f.given
      (unroll e.circuit) V f.operators (f.asked.holds decoder) b.1 (b.2.at V) := fun decoder hd b hb =>
    (told fun d a => f.asked.at a (decoder d)).of_eq (ends V inside T shares decoder hd b hb)
  refine ⟨start, is, ?_⟩
  dsimp only
  split
  · rename_i hw; exact these _ (by rw [Experiment.About, hw])
  · rename_i w hw; exact ⟨T, table, weighs w hw V inside T shares, fun decoder hd => these decoder (by rw [Experiment.About, hw]; exact hd)⟩
  · rename_i hw; exact ⟨lower hw, fun decoder => these decoder (by rw [Experiment.About, hw]; trivial)⟩
  · rename_i l hw; exact (some l hw).elim
  · rename_i w k l hw; exact (all w k l hw).elim

/-- **For every decoder**: every function from the bits to an answer or `⊥` has at least this rate. -/
theorem Experiment.holds_every (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ} {low : ℚ} (every : e.whose = .every)
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (least : ∀ decoder : ℕ → Option ℕ, low ≤ f.asked.rate (asCircuit den f.asked.bits.length f.asked.parts.length W) decoder)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.2.at V ≤ low) (lower : ∀ b ∈ e.ends, b.1 = .ge)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T _ decoder _ b hb => ?_)
    (weighs := fun w hw => by rw [every] at hw; cases hw) (lower := fun _ => lower) (some := fun l hl => by rw [every] at hl; cases hl)
    (all := fun w k l hl => by rw [every] at hl; cases hl)
  rw [lower b hb]
  exact (ends V inside b hb).trans (by exact_mod_cast least decoder)

/-- **From the sum over all syndromes to the assertion.** -/
theorem Experiment.holds_sum (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {sel : List ℕ} {low high : ℚ} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (each : f.asked.each = true) (one : f.asked.parts.length = 1)
    (lightest : e.Lightest f.graph f.asked.bits.length) (small : (f.graph.all fun g => decide (g.obs < 2)) = true)
    (sum : LerProof.Syndromes.Sum (asCircuit den f.asked.bits.length f.asked.parts.length W) sel f.graph low high)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl)
    (weighs : ∀ w, e.whose = .sets w → ∃ scale, w.takes = .lightest scale ∧ w.graph = f.graph ∧ ∃ M, w.fits den f.asked.bits.length W M = true ∧
      Weighs.sharp den M scale (w.graph.map (·.w)) = true := by exact fun _ h => nomatch h)
    (some : e.whose ≠ .every ∧ ∀ l, e.whose ≠ .kept l := by exact ⟨fun h => nomatch h, fun _ h => nomatch h⟩)
    (all : ∀ w k l, e.whose ≠ .keptSets w k l := by exact fun _ _ _ h => nomatch h) : e.Holds := by
  have least := least_of each one sum.proper asCircuit_detectors (asCircuit_observables.trans one) small (sum.lower id fun _ => rfl) lightest
  have most := most_of each one sum.proper asCircuit_detectors (asCircuit_observables.trans one) small (sum.upper id fun _ => rfl) lightest
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T _ decoder hd b hb => ?_) (weighs := fun w hw V inside T is => ?_) (lower := fun h => (some.1 h).elim)
    (some := some.2) (all := all)
  · obtain rfl : decoder = e.decoder.decoder := by
      unfold Experiment.About at hd
      split at hd
      · exact hd
      · rename_i w hw; obtain ⟨_, takes, -⟩ := weighs w hw; rwa [Weighs.About, takes] at hd
      · rename_i hw; exact (some.1 hw).elim
      · exact hd.elim
      · rename_i w k l hw; exact (all w k l hw).elim
    obtain ⟨s, q⟩ := b
    rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact h.trans (by exact_mod_cast least)
    · exact le_trans (by exact_mod_cast most) h
  · obtain ⟨_, takes, graph, M, fitted, sharp⟩ := weighs w hw
    obtain ⟨whole, round⟩ := Weighs.fitted fitted is (value V inside) h0 h1 unit
    rw [Weighs.Right, takes]
    refine ⟨whole, fun g hg => ?_, fun s hs => graph ▸ lightest s hs⟩
    exact round sharp (g.1.w, g.2) (by rw [List.zipIdx_map]; exact List.mem_map.2 ⟨g, hg, rfl⟩)

end LogicalQ
