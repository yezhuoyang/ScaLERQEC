import LogicalQ.RangeEnds
import LogicalQ.RangeWeights
/-!
# The derivation for all small `p`

`near(s, p′)` are the sets of edges `C` with `∂C = s` that are at most `δ` heavier than any other one, with the weights for `p′`.

    for one p′, ∀ s: { s = d } D { c = L(C) for a C ∈ near(s, p′) }
    ℙ[ L(C) ≠ L(T) for every p′ and every C ∈ near(∂T, p′) ] ≥ a(p)      ℙ[ L(C) ≠ L(T) for a p′ and a C ∈ near(∂T, p′) ] ≤ b(p)
    ────────────────────────────────────────────────────────────────────────────────────────────────
    ℙ[E] ≥ a(p)                                                          ℙ[E] ≤ b(p)

One check by the kernel gives both lines in the middle, for every `p ≤ p₀`.
-/
namespace LogicalQ
open DecoderProof (Graph)
open Noise
variable {n : ℕ}

/-- What a line of the derivation says. -/
inductive RangeFact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `for one p′, ∀ s: { s = d } D { c = L(C) for a C ∈ near(s, p′) }`: these are the decoders `D`. -/
  | takes
  /-- The decoder that the assertion names is one of them. -/
  | own
  /-- `ℙ[ L(C) ≠ L(T) for every p′ and every C ∈ near(∂T, p′) ] ≥ q` -/
  | every (q : Rate)
  /-- `ℙ[ L(C) ≠ L(T) for a p′ and a C ∈ near(∂T, p′) ] ≤ q` -/
  | some (q : Rate)
  /-- `ℙ[E] ⋈ q` -/
  | bound (s : Sign) (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Priced) (like : List (List Rate))

open Classical in
/-- **`ℙ[φ(∂T, L(T))]`** for the errors at the places `T`: the sum over all that they can flip together -/
noncomputable def Experiment.chance (V : Values) (T : List Fault) (φ : ℕ → ℕ → Prop) : ℝ := ∑ v ∈ Finset.range (2 ^ (f.asked.bits.length + f.asked.parts.length)),
  if φ (v % 2 ^ f.asked.bits.length) (v / 2 ^ f.asked.bits.length) then Noise.weight (T.map (Fault.row (e.noise.values V))) v else 0

/-- **What `D` is**, for one `p′` -/
def Priced.TakesFor (T : List Fault) (decoder : ℕ → Option ℕ) : Prop := ∃ V', e.MadeFor like V' ∧ S.Takes e f V' T decoder

def RangeFact.Holds (V : Values) : RangeFact → Prop
  | flow => Fact.flow.Holds e f V
  | takes => ∀ T, S.Table f T → ∀ decoder, e.CloseFor like S.weighs S.δ T f.asked.bits.length decoder → S.TakesFor e f like T decoder
  | own => ∀ T, S.Table f T → S.TakesFor e f like T e.decoder.decoder
  | every q => ∀ T, S.Table f T → q.at V ≤ e.chance f V T fun s l => ∀ V', e.MadeFor like V' → ∀ C, S.Near e V' T s C → S.weighs.graph.observables C ≠ l
  | some q => ∀ T, S.Table f T → (e.chance f V T fun s l => ∃ V', e.MadeFor like V' ∧ ∃ C, S.Near e V' T s C ∧ S.weighs.graph.observables C ≠ l) ≤ q.at V
  | bound s q => ∀ T, S.Table f T → ∀ decoder, e.CloseFor like S.weighs S.δ T f.asked.bits.length decoder → s.Holds (e.chance f V T fun s l => f.asked.at l (decoder s) = true) (q.at V)
end

/-! ## The table of the errors, for every `p` -/

theorem weights_placed {names : Terms} {L m α β : ℕ} : ∀ {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))}, weights names L m α β T = some W → W = Digits.placed m (W.map (·.2))
  | [], W, h => by simp only [weights, Option.some.injEq] at h; subst h; rfl
  | r :: T, W, h => by
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, -, W', h, is⟩ := h
    split_ifs at is
    simp only [Option.some.injEq] at is; subst is
    have := weights_placed h
    rw [List.map_cons, Digits.placed, List.map_cons]
    exact congrArg _ this

theorem weight_nonneg : ∀ {T : List (ℝ × List (ℕ × ℝ))}, (∀ r ∈ T, 0 ≤ r.1 ∧ ∀ a ∈ r.2, 0 ≤ a.2) → ∀ v, 0 ≤ Noise.weight T v
  | [], _, v => by rw [Noise.weight]; split <;> norm_num
  | (q, l) :: T, h, v => by
    obtain ⟨⟨q0, l0⟩, h⟩ := List.forall_mem_cons.1 h
    rw [Noise.weight]
    refine add_nonneg (mul_nonneg q0 (weight_nonneg h v)) (List.sum_nonneg fun x hx => ?_)
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
    exact mul_nonneg (l0 a ha) (weight_nonneg h _)

section
variable {e : Experiment n} {f : Found} {S : Priced} {like : List (List Rate)} {V : Values}

/-- The value `t` of the parameter, in the range for which the shares are probabilities -/
structure Priced.Value (S : Priced) (e : Experiment n) (V : Values) (t : ℝ) : Prop where
  value : S.names.Right (e.noise.values V) t
  low : 0 ≤ t
  high : t ≤ S.α / S.β

theorem Priced.Table.rows {T : List Fault} (is : S.Table f T) {t : ℝ} (h : S.Value e V t) :
    (∀ r ∈ T, r.Fine (e.noise.values V)) ∧ (∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ (f.asked.bits.length + f.asked.parts.length)) ∧
      T.map (Fault.row (e.noise.values V)) = Digits.rates S.m (t / S.L) (Digits.placed S.m S.shares) := by
  unfold Priced.Table sharesOf at is
  split_ifs at is with ok
  obtain ⟨small, hL, hβ, room⟩ := ok
  obtain ⟨W, is, shares⟩ := Option.map_eq_some_iff.1 is
  obtain ⟨fine, rows⟩ := weights_right h.value hL hβ room h.low h.high is
  refine ⟨fine, small, rows.trans ?_⟩
  rw [← shares, ← weights_placed is]; rfl

/-- What each error flips stands in both tables. -/
theorem Priced.Table.sets {T : List Fault} (is : S.Table f T) {t : ℝ} (h : S.Value e V t) : (T.map fun r => r.sets.map (·.1)) = S.shares.map fun r => r.map (·.1) := by
  have := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2.map (·.1)) (is.rows h).2.2
  simpa only [Digits.rates, Digits.placed, List.map_map, Function.comp_def, Fault.row] using this
theorem Priced.Table.small {T : List Fault} (is : S.Table f T) {t : ℝ} (h : S.Value e V t) : ∀ r ∈ S.shares, ∀ x ∈ r, x.1 < 2 ^ (f.asked.bits.length + f.asked.parts.length) := fun r hr x hx => by
  have : r.map (·.1) ∈ T.map fun r => r.sets.map (·.1) := by rw [is.sets h]; exact List.mem_map_of_mem hr
  obtain ⟨u, hu, same⟩ := List.mem_map.1 this
  have : x.1 ∈ u.sets.map (·.1) := by rw [same]; exact List.mem_map_of_mem hx
  obtain ⟨y, hy, same⟩ := List.mem_map.1 this
  exact same ▸ (is.rows h).2.1 u hu y hy
/-- **The edges are those of the errors**: together, the edges of an error flip what the error flips. -/
theorem Priced.Table.whole {T : List Fault} (is : S.Table f T) {t : ℝ} (h : S.Value e V t) {Q : Shares} (fitted : S.weighs.fits S.den f.asked.bits.length S.shares Q = true) :
    S.weighs.Whole T f.asked.bits.length := by
  simp only [Weighs.fits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at fitted
  obtain ⟨⟨-, size, whole⟩, -⟩ := fitted
  have sets := is.sets h
  refine ⟨by simpa using (congrArg List.length sets).trans (by simpa using size), fun g hg => ?_⟩
  have both : ((T.zip S.weighs.split).map fun f => (f.1.sets.map (·.1), f.2)) = (S.shares.zip S.weighs.split).map fun r => (r.1.map (·.1), r.2) := by
    have := congrArg (·.zip S.weighs.split) sets
    simpa only [List.zip_map_left, Prod.map, id] using this
  have : (g.1.sets.map (·.1), g.2) ∈ (S.shares.zip S.weighs.split).map fun r => (r.1.map (·.1), r.2) := both ▸ List.mem_map_of_mem hg
  obtain ⟨r, hr, e⟩ := List.mem_map.1 this
  obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
  obtain ⟨long, all⟩ := whole r hr
  refine ⟨by have := congrArg List.length e₁; simp only [List.length_map] at this; rw [← this, long, e₂], fun x hx => ?_⟩
  have : (x.1.1, x.2) ∈ (r.1.map (·.1)).zip r.2 := by rw [e₁, e₂, List.zip_map_left]; exact List.mem_map_of_mem (f := Prod.map (·.1) id) hx
  rw [List.zip_map_left] at this
  obtain ⟨y, hy, e⟩ := List.mem_map.1 this
  have e₁ : y.1.1 = x.1.1 := congrArg (·.1) e
  have e₂ : y.2 = x.2 := congrArg (·.2) e
  rw [← e₁, ← e₂]; exact all y hy

theorem Experiment.chance_mono {T : List Fault} (fine : ∀ r ∈ T, r.Fine (e.noise.values V)) {φ ψ : ℕ → ℕ → Prop}
    (h : ∀ s < 2 ^ f.asked.bits.length, ∀ l < 2 ^ f.asked.parts.length, φ s l → ψ s l) : e.chance f V T φ ≤ e.chance f V T ψ := by
  have pos : ∀ v, 0 ≤ Noise.weight (T.map (Fault.row (e.noise.values V))) v := weight_nonneg fun r hr => by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hr
    obtain ⟨h1, h2, -⟩ := fine g hg
    exact ⟨sub_nonneg.2 h2, fun a ha => by obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ha; exact h1 x hx⟩
  refine Finset.sum_le_sum fun v hv => ?_
  have hs := Nat.mod_lt v (Nat.two_pow_pos f.asked.bits.length)
  have hl : v / 2 ^ f.asked.bits.length < 2 ^ f.asked.parts.length := Nat.div_lt_of_lt_mul (by rw [← pow_add]; exact Finset.mem_range.1 hv)
  split_ifs with h1 h2
  · exact le_rfl
  · exact absurd (h _ hs _ hl h1) h2
  · exact pos v
  · exact le_rfl

/-! ## The rules -/

/-- **What `D` is**: the text says it. -/
theorem H_range_class : RangeFact.takes.Holds e f S like V := fun _ _ _ ⟨V', made, near⟩ => ⟨V', made, fun s hs => by
  obtain ⟨C, same, answer, least⟩ := near s hs
  exact ⟨C, ⟨same, least⟩, answer⟩⟩

/-- **The decoder of the text**, from a line about the `p′` that it was made for -/
theorem H_range_own (V' : Values) (made : e.MadeFor like V') (own : NearFact.own.Holds e f S V') : RangeFact.own.Holds e f S like V := fun T is => ⟨V', made, own T is⟩

/-- **By the kernel**, for every `p ≤ α/β` at once: `lo` and `hi` count the patterns for which every decoder of the class, and one of them, gives another value than `L(T)`. -/
theorem Priced.counted {w b κ K M D k : ℕ} {sel : List ℕ} {l : List (ℕ × ℕ)} {Q : Shares} {lo hi : List ℕ} {x : String} {low high : List (ℕ × ℕ)} (n : ℕ)
    (ok : Digits.curves w b κ M S.m D n sel S.weighs.graph l S.shares lo hi = true) (bits : f.asked.bits.length = D) (one : f.asked.parts.length = 1)
    (fitted : S.weighs.fits S.den D S.shares Q = true) (ranged : Weighs.ranged S.den Q K l = true) (unit : S.den * S.α = S.L * S.β) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true)
    (whole : S.m = S.L) (hL : 0 < S.L) (hα : 0 < S.α) (less : S.α < S.β) (room : ∀ V', e.MadeFor like V' → K * S.δ.at (e.noise.values V') ≤ κ)
    (made : ∀ V', e.MadeFor like V' → S.Value e V' (V'.number x) ∧ 0 < V'.number x) (here : S.Value e V (V.number x))
    (lows : Digits.lowEnds S.L n M lo k low = true) (highs : Digits.highEnds S.L n M S.α S.β hi k high = true) :
    (RangeFact.every (.series x n low k)).Holds e f S like V ∧ (RangeFact.some (.series x n high k)).Holds e f S like V := by
  subst bits
  have hL' : (0 : ℝ) < S.L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < S.β := by exact_mod_cast hα.trans less
  have p₀ : (0 : ℝ) < S.α / S.β := div_pos (by exact_mod_cast hα) hβ'
  have p₁ : (S.α : ℝ) / S.β < 1 := (div_lt_one hβ').2 (by exact_mod_cast less)
  have at_L (t : ℝ) : (S.m : ℝ) * (t / S.L) = t := by rw [whole]; field_simp
  suffices main : ∀ T, S.Table f T → (Rate.series x n low k).at V ≤ (e.chance f V T fun s l => ∀ V', e.MadeFor like V' → ∀ C, S.Near e V' T s C → S.weighs.graph.observables C ≠ l) ∧
      (e.chance f V T fun s l => ∃ V', e.MadeFor like V' ∧ ∃ C, S.Near e V' T s C ∧ S.weighs.graph.observables C ≠ l) ≤ (Rate.series x n high k).at V from
    ⟨fun T is => (main T is).1, fun T is => (main T is).2⟩
  intro T is
  obtain ⟨fine, -, rows⟩ := is.rows here
  have small' : ∀ r ∈ S.shares, ∀ a ∈ r, a.1 < 2 ^ (f.asked.bits.length + 1) := one ▸ is.small here
  obtain ⟨S', dec, means, ends⟩ := Digits.curves_sound (K := K) small' ok (x₀ := S.α / S.β / S.L) (div_pos p₀ hL') (by rw [at_L]; exact p₁)
  obtain ⟨ge, le⟩ := ends (V.number x / S.L) (div_nonneg here.low hL'.le) (div_le_div_of_nonneg_right here.high hL'.le)
  simp only [at_L] at ge le
  rw [show (S.m : ℝ) = S.L by rw [whole]] at le
  have p1 := here.high.trans_lt p₁
  have ge := (Digits.lowEnds_right lows hL here.low p1).trans ge
  have le := le.trans (Digits.highEnds_right highs hL here.low p1)
  rw [← Rate.series_at] at ge le
  -- what a decoder of the class answers for `s`, if this is sure
  have sure : ∀ V', e.MadeFor like V' → ∀ s c C, c < 2 → S' (LerProof.Syndromes.look sel s c) → S.Near e V' T s C → S.weighs.graph.observables C = c := fun V' hV' s c C hc hS near => by
    obtain ⟨value, pos⟩ := made V' hV'
    obtain ⟨μ, μ0, between⟩ := Weighs.ranged_right fitted is unit hα ranged value.value pos value.high
    exact means _ μ _ μ0 between (room V' hV') s c hc hS C near.1 (observables_small small C) near.2
  have as_chance (P : ℕ → Prop) [DecidablePred P] : Digits.chanceOf sel S.m f.asked.bits.length S.shares P (V.number x / S.L) = e.chance f V T fun s l => P (LerProof.Syndromes.look sel s l) := by
    rw [Digits.chanceOf, Experiment.chance, rows, one]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Digits.glimpse_eq]; congr
  rw [as_chance] at ge le
  constructor
  · refine ge.trans (Experiment.chance_mono fine fun s _ l hl hS V' hV' C near same => ?_)
    rw [one, pow_one] at hl
    have other : l ^^^ 1 < 2 := Nat.xor_lt_two_pow (n := 1) hl (by norm_num)
    have flip : LerProof.Syndromes.look sel s (l ^^^ 1) = LerProof.Syndromes.look sel s l ^^^ 1 := LerProof.Syndromes.other hl other (by rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> decide) sel s
    have := sure V' hV' s (l ^^^ 1) C other (flip ▸ hS) near
    rw [same] at this
    rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> revert this <;> decide
  · refine le_trans (Experiment.chance_mono fine fun s _ l hl ⟨V', hV', C, near, no⟩ hS => ?_) le
    rw [one, pow_one] at hl
    exact no (sure V' hV' s l C hl hS near)

/-- **By the kernel**: what it counts for `every` -/
theorem H_range_every {q r : Rate} (counted : (RangeFact.every q).Holds e f S like V ∧ (RangeFact.some r).Holds e f S like V) : (RangeFact.every q).Holds e f S like V := counted.1
/-- **By the kernel**: what it counts for `some` -/
theorem H_range_some {q r : Rate} (counted : (RangeFact.every q).Holds e f S like V ∧ (RangeFact.some r).Holds e f S like V) : (RangeFact.some r).Holds e f S like V := counted.2

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true) {t : ℝ} (here : S.Value e V t) {q : Rate}
include each one small here

/-- **H-weaken**: if every set in every `near(∂T, p′)` gives another value, then `E` happens. -/
theorem H_range_weaken_every (takes : RangeFact.takes.Holds e f S like V) (every : (RangeFact.every q).Holds e f S like V) : (RangeFact.bound .ge q).Holds e f S like V := fun T is decoder close => by
  obtain ⟨V', made, takes⟩ := takes T is decoder close
  refine (every T is).trans (Experiment.chance_mono (is.rows here).1 fun s hs l hl h => ?_)
  obtain ⟨C, near, answer⟩ := takes s hs
  rw [answer, Asked.one_at each one l (by simpa [one] using hl) _ (observables_small small C)]
  exact decide_eq_true (h V' made C near)
/-- **H-weaken**: if `E` happens, then a set in one `near(∂T, p′)` gives another value. -/
theorem H_range_weaken_some (takes : RangeFact.takes.Holds e f S like V) (some : (RangeFact.some q).Holds e f S like V) : (RangeFact.bound .le q).Holds e f S like V := fun T is decoder close => by
  obtain ⟨V', made, takes⟩ := takes T is decoder close
  refine le_trans (Experiment.chance_mono (is.rows here).1 fun s hs l hl h => ?_) (some T is)
  obtain ⟨C, near, answer⟩ := takes s hs
  rw [answer, Asked.one_at each one l (by simpa [one] using hl) _ (observables_small small C)] at h
  exact ⟨V', made, C, near, of_decide_eq_true h⟩
end
end

/-- A program that was made for one `p′ = c` of the range -/
theorem Experiment.made_at {e : Experiment n} {like : List (List Rate)} {V : Values} (fits : e.data.Fits V) {c : ℝ} (pos : 0 < c) {x : String} {a b : Rate} (is : like = [[a, .name x, b]])
    (low : ∀ V, a.at V ≤ c) (high : ∀ V, c ≤ b.at V) : e.MadeFor like { V with number := fun _ => c } := by
  subst is
  refine ⟨fits, fun r hr => ?_, fun _ _ => pos⟩
  obtain rfl := List.mem_singleton.1 hr
  simpa using ⟨⟨low _, (low _).trans (high _)⟩, high _⟩

/-- **Born's rule**: from the lines to the assertion about the final state, for all values of the parameters in the range -/
theorem Experiment.holds_range (e : Experiment n) (f : Found) (S : Priced) (like : List (List Rate)) (weighs : e.whose = .sets S.weighs) (near : S.weighs.takes = .near S.δ)
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    {Q : Shares} (fitted : S.weighs.fits S.den f.asked.bits.length S.shares Q = true) (here : ∀ V, e.InRange V → ∃ t, S.Value e V t)
    (own : ∀ V, e.data.Fits V → e.InRange V → RangeFact.own.Holds e f S like V) (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (RangeFact.bound b.1 b.2).Holds e f S like V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.HoldsForRange like := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, S.weighs, S.δ, weighs, near, fun V fits_V inside x hx => ?_⟩
  obtain ⟨t, here⟩ := here V inside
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
  have is : S.Table f T := shares
  refine ⟨signs.at e.bits.length x, by rw [e.start_signs, h3, Option.map_some], T, table, is.whole here fitted, ?_, fun decoder close b hb => ?_⟩
  · obtain ⟨V', made, all⟩ := own V fits_V inside T is
    exact ⟨V', made, fun s hs => by obtain ⟨C, close, answer⟩ := all s hs; exact ⟨C, close.1, answer, close.2⟩⟩
  · obtain ⟨fine, small, -⟩ := is.rows here
    refine Model.ends_sum fits table (fun c' hc => ?_) small decoder fits_V fine ?_
    · obtain rfl := Option.some.inj (h4.symm.trans hc)
      rcases Bool.or_eq_true_iff.1 known with h | h
      · exact Asked.quiet (Asked.settledAll_right h _ _) _
      · exact Asked.known_right table h4 h
    · have := ends V inside b hb T is decoder close
      refine (congrArg (b.1.Holds · _) (Finset.sum_congr rfl fun v _ => ?_)).mp this
      by_cases h : f.asked.at (v / 2 ^ f.asked.bits.length) (decoder (v % 2 ^ f.asked.bits.length)) = true
      · rw [if_pos h, if_pos (by exact h)]
      · rw [if_neg h, if_neg (by exact h)]

/-! ## The text of the lines -/
namespace RangeFact
variable (e : Experiment n) (f : Found) (S : Priced)
/-- An end of the assertion has the name that it has there, and another one stands as it is. -/
def endText (q : Rate) : String := match e.ends with
  | [(_, a), (_, b)] => if q = a then (e.endNamed "a" a).1 else if q = b then (e.endNamed "b" b).1 else q.text
  | _ => q.text
def text : RangeFact → String
  | flow => Fact.flow.text e f
  | takes => s!"for one p′, ∀ s: \{ s = {e.gets} } D \{ {e.answer.1} = L(C) for a C ∈ near(s, p′) }"
  | own => s!"for one p′, ∀ s: \{ s = {e.gets} } {e.decoded} \{ {e.answer.1} = L(C) for a C ∈ near(s, p′) }"
  | every q => s!"ℙ[ L(C) ≠ L(T) for every p′ and every C ∈ near(∂T, p′) ] ≥ {endText e q}"
  | some q => s!"ℙ[ L(C) ≠ L(T) for a p′ and a C ∈ near(∂T, p′) ] ≤ {endText e q}"
  | bound .ge q => s!"ℙ[E] ≥ {endText e q}"
  | bound .le q => s!"ℙ[E] ≤ {endText e q}"
  | bound .eq q => s!"ℙ[E] = {q.short}"
end RangeFact

/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)`, `C` and `near(s, p′)` are. -/
def Priced.textForRange (e : Experiment n) (S : Priced) (like : List (List Rate)) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}", "T ≔ the errors that happen", s!"∂T ≔ the bits of {e.gets} that T flips"] ++
  e.event.rows e.after (e.event.count = 1) 0 ++
  ["C ≔ a set of edges; ∂C and L(C) are what its edges flip together",
    s!"near(s, p′) ≔ the sets C with ∂C = s that are at most {S.δ.text} heavier than any other such set, with the weights for p′",
    s!"p′ ≔ a value with {Experiment.likeText like}"]
end LogicalQ
