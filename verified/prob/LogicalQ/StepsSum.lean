import LogicalQ.AsCircuit
import LogicalQ.Backwards
import LerProof.SyndromesEnds
import DecoderProof.Blossom
import Mathlib.Analysis.Complex.ExponentialBounds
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

private theorem weight_all (G : Graph) (T : Choice) : G.weight T ≤ (G.map DecoderProof.Edge.w).sum := by
  induction G generalizing T with
  | nil => exact le_rfl
  | cons g G ih =>
    show (if T 0 then g.w else 0) + Graph.weight G _ ≤ _
    rw [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (by split <;> omega) (ih _)

/-- **`Blossom` has a lightest answer for every syndrome** of at most 64 detectors, if all edges together weigh less than 2²³. -/
theorem Experiment.lightest_blossom {e : Experiment n} {B : DecoderProof.IR.Named.Board} (lightest : e.decoder.promising.Lightest B.graph B.detectors)
    (answered : e.decoder.promising.Answered B.graph (DecoderProof.IR.Named.Blossom.Few B)) (sound : e.decoder.sound = true) (sized : e.decoder.sized = true)
    (every : ∀ s < 2 ^ B.detectors, ∃ T, B.graph.syndrome T = s) (size : B.detectors ≤ 64) (light : (B.graph.map DecoderProof.Edge.w).sum < 8388608) :
    e.Lightest B.graph B.detectors := by
  refine Experiment.lightest_of lightest answered sound sized fun s hs => (every s hs).imp fun T is => ⟨is, ?_, ?_⟩
  · have : ∀ n s, _root_.DecoderProof.tot n (fun v => (Nat.testBit s v).toNat) ≤ n := fun n s => by
      induction n with
      | zero => exact le_rfl
      | succ n ih => rw [DecoderProof.tot]; have := Bool.toNat_le (s.testBit n); omega
    exact (this _ _).trans size
  · exact (weight_all _ T).trans_lt light

/-! ## The weights -/

/-- `|w − k·ln((b − a)/a)| ≤ 1/2`, in whole numbers: `2.7182818283 < e < 2.7182818286` -/
def rounded (k w a b : ℕ) : Bool :=
  Nat.blt 0 a && Nat.blt a b && Nat.blt 0 w && Nat.ble (27182818286 ^ (2 * w - 1) * a ^ (2 * k)) (10000000000 ^ (2 * w - 1) * (b - a) ^ (2 * k)) &&
    Nat.ble (10000000000 ^ (2 * w + 1) * (b - a) ^ (2 * k)) (27182818283 ^ (2 * w + 1) * a ^ (2 * k))

theorem rounded_right {k w a b : ℕ} (h : rounded k w a b = true) : |(w : ℝ) - k * Real.log ((1 - (a / b : ℝ)) / (a / b))| ≤ 1 / 2 := by
  simp only [rounded, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨ha, hab⟩, hw⟩, low⟩, high⟩ := h
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hb' : (0 : ℝ) < b := by exact_mod_cast ha.trans hab
  have d : ((b - a : ℕ) : ℝ) = b - a := by push_cast [hab.le]; ring
  have hd : (0 : ℝ) < b - a := by rw [← d]; exact_mod_cast Nat.sub_pos_of_lt hab
  have same : (1 - (a / b : ℝ)) / (a / b) = (b - a) / a := by field_simp
  rw [same]
  have hx : (0 : ℝ) < (b - a) / a := div_pos hd ha'
  have ha2 : (0 : ℝ) < (a : ℝ) ^ (2 * k) := pow_pos ha' _
  have power : (2 * k : ℝ) * Real.log ((b - a) / a) = Real.log (((b - a) / a : ℝ) ^ (2 * k)) := by rw [Real.log_pow]; push_cast; ring
  have exp_nat (m : ℕ) : Real.exp (m : ℝ) = Real.exp 1 ^ m := by rw [← Real.exp_nat_mul, mul_one]
  have low' : ((2 * w - 1 : ℕ) : ℝ) ≤ Real.log (((b - a) / a : ℝ) ^ (2 * k)) := by
    rw [Real.le_log_iff_exp_le (pow_pos hx _), exp_nat]
    have : (27182818286 : ℝ) ^ (2 * w - 1) * a ^ (2 * k) ≤ 10000000000 ^ (2 * w - 1) * (b - a) ^ (2 * k) := by rw [← d]; exact_mod_cast low
    calc Real.exp 1 ^ (2 * w - 1) ≤ (27182818286 / 10000000000 : ℝ) ^ (2 * w - 1) :=
          pow_le_pow_left₀ (Real.exp_pos 1).le (Real.exp_one_lt_d9.le.trans (by norm_num)) _
      _ ≤ _ := by rw [div_pow, div_pow, div_le_div_iff₀ (by positivity) ha2]; linarith
  have high' : Real.log (((b - a) / a : ℝ) ^ (2 * k)) ≤ ((2 * w + 1 : ℕ) : ℝ) := by
    rw [Real.log_le_iff_le_exp (pow_pos hx _), exp_nat]
    have : (10000000000 : ℝ) ^ (2 * w + 1) * (b - a) ^ (2 * k) ≤ 27182818283 ^ (2 * w + 1) * a ^ (2 * k) := by rw [← d]; exact_mod_cast high
    calc _ ≤ (27182818283 / 10000000000 : ℝ) ^ (2 * w + 1) := by rw [div_pow, div_pow, div_le_div_iff₀ ha2 (by positivity)]; linarith
      _ ≤ _ := pow_le_pow_left₀ (by positivity) (le_trans (by norm_num) Real.exp_one_gt_d9.le) _
  rw [← power] at low' high'
  have one : ((2 * w - 1 : ℕ) : ℝ) = 2 * w - 1 := by rw [Nat.cast_sub (by omega)]; push_cast; ring
  rw [one] at low'
  push_cast at high'
  rw [abs_le]; constructor <;> linarith

namespace Weighs
variable {w : Weighs}

/-- `W` with the edges in the place of the outputs -/
def within (w : Weighs) (W : Noise.Shares) : Noise.Shares := (W.zip w.split).map fun r => (r.1.zip r.2).map fun x => (x.2, x.1.2)
/-- `∏ (den − 2·k)` for the edge number `i`, and `∏ den`, over the places where it is in an error -/
def products (den i : ℕ) (M : Noise.Shares) : ℕ × ℕ := M.foldr (fun r x =>
  let k := (r.map fun a => if a.1.testBit i then a.2 else 0).sum
  if k = 0 then x else ((den - 2 * k) * x.1, den * x.2)) (1, 1)
/-- **The check of the weights.**  `M` is `within W`. -/
def fits (w : Weighs) (den D : ℕ) (W M : Noise.Shares) : Bool :=
  Nat.blt 0 den && decide (w.within W = M) && (decide (W.length = w.split.length) && (W.zip w.split).all fun r => decide (r.1.length = r.2.length) &&
    (r.1.zip r.2).all fun x => x.1.1 = w.flips D x.2) &&
    (M.all fun r => Nat.ble (2 * (r.map (·.2)).sum) den) && w.graph.zipIdx.all fun e => let x := products den e.2 M; rounded w.scale e.1.w (x.2 - x.1) (2 * x.2)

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

/-- What is not greater for each syndrome and each value of the observable has no greater mean. -/
theorem expect_mono {C : LerProof.Circuit} (proper : C.Proper) (one : C.observables.length = 1) {f g : ℕ → ℕ → ℚ}
    (le : ∀ s < 2 ^ C.detectors.length, ∀ l < 2, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
  have low (f : ℕ → ℕ → ℚ) : C.expect f = C.expect fun s l => f s (l % 2) := by
    unfold LerProof.Circuit.expect
    congr 1; funext s
    have := LerProof.Tables.parities_lt s.m C.observables
    rw [one] at this
    show f _ _ = f _ (_ % 2)
    rw [Nat.mod_eq_of_lt (show _ < 2 from this)]
  rw [low f, low g, ← LerProof.Circuit.withNoise_law proper, ← LerProof.Circuit.withNoise_law proper]
  exact (C.withNoise proper).mono fun T => le _ ((LerProof.Circuit.shows_all proper).small T) _ (Nat.mod_lt _ (by norm_num))

/-- **The rate is between the two sums**, whichever of the lightest sets the decoder takes. -/
theorem sum_ends {A : Asked} (each : A.each = true) (one : A.parts.length = 1) {den : ℕ} {W : Shares} {sel : List ℕ} {G : Graph} {low high : ℚ}
    (sum : LerProof.Syndromes.Sum (asCircuit den A.bits.length A.parts.length W) sel G low high) (small : (G.all fun g => decide (g.obs < 2)) = true)
    {d : ℕ → Option ℕ} (is : ∀ s < 2 ^ A.bits.length, ∃ C, G.Best s C ∧ d s = some (G.observables C)) :
    low ≤ (asCircuit den A.bits.length A.parts.length W).expect (fun s l => if A.at l (d s) then 1 else 0) ∧
      (asCircuit den A.bits.length A.parts.length W).expect (fun s l => if A.at l (d s) then 1 else 0) ≤ high := by
  have detectors : (asCircuit den A.bits.length A.parts.length W).detectors.length = A.bits.length := by simp [asCircuit]
  have observables : (asCircuit den A.bits.length A.parts.length W).observables.length = 1 := by simp [asCircuit, one]
  constructor
  · refine le_trans (sum.lower id fun _ => rfl) (expect_mono sum.proper observables fun s hs l hl => ?_)
    obtain ⟨C, best, answer⟩ := is s (detectors ▸ hs)
    rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
    by_cases h : ∀ x, G.Best (id s) x 0 → G.observables x ≠ l
    · rw [LerProof.ind_true h, if_pos (decide_eq_true (h C best))]
    · rw [LerProof.ind_false h]; split <;> norm_num
  · refine le_trans (expect_mono sum.proper observables fun s hs l hl => ?_) (sum.upper id fun _ => rfl)
    obtain ⟨C, best, answer⟩ := is s (detectors ▸ hs)
    rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
    by_cases h : ∀ x, G.Best (id s) x 0 → G.observables x = l
    · rw [if_neg (by simp [h C best])]; exact LerProof.ind_nonneg _
    · rw [LerProof.ind_true h]; split <;> norm_num

end Noise
open Noise

/-- The errors that the kernel finds in the program with its noise, with the shares of their probabilities, are `W`. -/
def Found.shared (f : Found) (e : Experiment n) (names : Terms) (L m α β : ℕ) (W : Shares) : Bool :=
  match (e.start []).bind fun start => (f.asked.quick (n + e.apart.length) start f.given (unroll e.circuit) f.operators).bind fun T =>
      sharesOf T (f.asked.bits.length + f.asked.parts.length) names L m α β with
  | some W' => decide (W' = W)
  | none => false

/-- **The weights are those of the noise**: from the shares of the table to the probabilities of the edges. -/
theorem Weighs.right_of {e : Experiment n} {w : Weighs} {D N : ℕ} (lightest : e.Lightest w.graph D) {T : List Fault} {names : Terms} {L m α β den : ℕ} {W M : Shares}
    (fits : w.fits den D W M = true) (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ} (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) :
    w.Right V T D e.decoder.decoder := by
  simp only [Weighs.fits, Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at fits
  obtain ⟨⟨⟨⟨hd, rfl⟩, size, whole⟩, small⟩, rounds⟩ := fits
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
  refine ⟨⟨by simpa using (congrArg List.length sets).trans (by simpa using size), fun f hf => ?_⟩, fun g hg => ?_, lightest⟩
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
    have := rounded_right (rounds g hg)
    rw [Weighs.exact, chance, ← h3]
    have h1' : ((Weighs.products den g.2 (w.within W)).2 : ℝ) ≠ 0 := by exact_mod_cast h1.ne'
    have same : (((Weighs.products den g.2 (w.within W)).2 - (Weighs.products den g.2 (w.within W)).1 : ℕ) : ℝ) / ((2 * (Weighs.products den g.2 (w.within W)).2 : ℕ) : ℝ) =
        (1 - ((Weighs.products den g.2 (w.within W)).1 : ℝ) / (Weighs.products den g.2 (w.within W)).2) / 2 := by
      rw [Nat.cast_sub h2]; push_cast; field_simp
    rwa [same] at this

/-- Without errors all bits that the decoder gets, and all parts of the event, have the value 0, whatever `x` is.  The results can be random. -/
def Found.known (f : Found) (e : Experiment n) : Bool := match e.signs, steps f.given (clean (unroll e.circuit)) with
  | some start, some c => f.asked.settledAll start c f.operators || f.asked.known start c f.operators
  | _, _ => false

/-- **From a rate of the table to the assertion**, for one value of the parameters: `den·t = L`, where every rate is a multiple of `t/L`. -/
theorem Experiment.holds_shared (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1.Holds
      (((asCircuit den f.asked.bits.length f.asked.parts.length W).expect fun s l => if f.asked.at l (e.decoder.decoder s) then 1 else 0 : ℚ) : ℝ) (b.2.at V))
    (right : e.Right := by exact Experiment.right_none rfl)
    (weighs : ∀ w ∈ e.weighs, e.Lightest w.graph f.asked.bits.length ∧ ∃ M, w.fits den f.asked.bits.length W M = true := by exact fun _ h => nomatch h) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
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
  refine ⟨signs.at e.bits.length x, by rw [e.start_signs, h3, Option.map_some], fun w hw => ⟨T, table, ?_⟩, fun b hb => ?_⟩
  · obtain ⟨lightest, M, fits⟩ := weighs w hw
    exact Weighs.right_of lightest fits shares (value V inside) h0 h1 unit
  refine Model.ends_certified fits table (fun c' hc => ?_) shares fits_V (value V inside) h0 h1 unit (ends V inside b hb)
  obtain rfl := Option.some.inj (h4.symm.trans hc)
  rcases Bool.or_eq_true_iff.1 known with h | h
  · exact Asked.quiet (Asked.settledAll_right h _ _) _
  · exact Asked.known_right table h4 h

/-- **From the sum over all syndromes to the assertion.** -/
theorem Experiment.holds_sum (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {sel : List ℕ} {low high : ℚ} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (each : f.asked.each = true) (one : f.asked.parts.length = 1)
    (lightest : e.Lightest f.graph f.asked.bits.length) (small : (f.graph.all fun g => decide (g.obs < 2)) = true)
    (sum : LerProof.Syndromes.Sum (asCircuit den f.asked.bits.length f.asked.parts.length W) sel f.graph low high)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl)
    (weighs : ∀ w ∈ e.weighs, w.graph = f.graph ∧ ∃ M, w.fits den f.asked.bits.length W M = true := by exact fun _ h => nomatch h) : e.Holds := by
  obtain ⟨least, most⟩ := sum_ends each one sum small lightest
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (weighs := fun w hw => ⟨(weighs w hw).1 ▸ lightest, (weighs w hw).2⟩) fun V inside b hb => ?_
  obtain ⟨s, q⟩ := b
  rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans (by exact_mod_cast least)
  · exact le_trans (by exact_mod_cast most) h

end LogicalQ
