import LogicalQ.CurveFew
import LogicalQ.ForNear
/-!
# The edges of a program with noise, for every `p`

`Weighs.chance` is the probability of an edge under the noise of a program, and `Weighs.exact` its weight `ln((1 − P)/P)`.  Here are bounds for them in whole numbers for all `p` of a range
(`Weighs.between`, `prices_sound`), so that `LightestForAll.lean` is about the decoders of `ForNear.lean`: `Settled.answers`.

There is a decoder that is close to a lightest set for every `p`, if each syndrome belongs to a set of edges at all: `Weighs.some_near`.
-/
namespace LogicalQ
open Noise DecoderProof LerProof.Syndromes
open DecoderProof (Graph)

namespace Weighs
variable {w : Weighs}

/-- The numbers of all errors with the edge `i`, together -/
def number (M : Noise.Shares) (i : ℕ) : ℕ := (M.map fun r => (r.map fun a => if a.1.testBit i then a.2 else 0).sum).sum

/-- **The edges are those of the noise, for every `u`**: `K·u·(1 − K·u) ≤ P ≤ K·u`, where `K` is `number M i`. -/
theorem between {D N : ℕ} {T : List Fault} {names : Terms} {L m α β den : ℕ} {W M : Shares} (fits : w.fits den D W M = true) (is : sharesOf T N names L m α β = some W)
    (range : α * den ≤ β * L) {V : Values} {t : ℝ} (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    w.Whole T D ∧ ∀ i, number M i * (t / L) * (1 - number M i * (t / L)) ≤ w.chance V T i ∧ w.chance V T i ≤ number M i * (t / L) := by
  simp only [Weighs.fits, Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at fits
  obtain ⟨⟨⟨hd, rfl⟩, size, whole⟩, small⟩ := fits
  have hL : 0 < L := by unfold sharesOf at is; split_ifs at is with h; exact h.2.1
  have hβ : 0 < β := by unfold sharesOf at is; split_ifs at is with h; exact h.2.2.1
  obtain ⟨-, -, -, rows⟩ := sharesOf_at is hn h0 h1
  generalize hu : t / L = u at rows ⊢
  have u0 : 0 ≤ u := hu ▸ div_nonneg h0 (Nat.cast_nonneg _)
  have u1 : u * den ≤ 1 := by
    have hL : (0 : ℝ) < L := by exact_mod_cast hL
    have hβ : (0 : ℝ) < β := by exact_mod_cast hβ
    have range : (α : ℝ) * den ≤ β * L := by exact_mod_cast range
    rw [← hu, div_mul_eq_mul_div, div_le_one hL]
    calc t * den ≤ α / β * den := mul_le_mul_of_nonneg_right h1 (Nat.cast_nonneg _)
      _ ≤ L := by rw [div_mul_eq_mul_div, div_le_iff₀ hβ]; linarith
  have sets : (T.map fun f => f.sets.map fun x => (x.1, x.2.at V)) = W.map fun r => r.map fun x => (x.1, (x.2 : ℝ) * u) := by
    have := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2) rows
    simp only [List.map_map, Function.comp_def, Fault.row, Shares.at] at this
    exact this
  have both : ((T.zip w.split).map fun f => (f.1.sets.map fun x => (x.1, x.2.at V), f.2)) = (W.zip w.split).map fun r => (r.1.map fun x => (x.1, (x.2 : ℝ) * u), r.2) := by
    have := congrArg (·.zip w.split) sets
    simpa only [List.zip_map_left, Prod.map, id] using this
  have chance (i : ℕ) : w.chance V T i = (1 - (((w.within W).map fun r => (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * u else 0).sum).map fun q => 1 - 2 * q).prod) / 2 := by
    have := congrArg (List.map fun f : List (ℕ × ℝ) × List ℕ => 1 - 2 * ((f.1.zip f.2).map fun x => if x.2.testBit i then x.1.2 else 0).sum) both
    simp only [List.map_map, Function.comp_def, List.zip_map_left, Prod.map, id] at this
    rw [Weighs.chance, this]
    simp only [Weighs.within, List.map_map, Function.comp_def]
  refine ⟨⟨by simpa using (congrArg List.length sets).trans (by simpa using size), fun f hf => ?_⟩, fun i => ?_⟩
  · have : (f.1.sets.map (fun x => (x.1, x.2.at V)), f.2) ∈ (W.zip w.split).map fun r => (r.1.map fun x => (x.1, (x.2 : ℝ) * u), r.2) := both ▸ List.mem_map_of_mem hf
    obtain ⟨r, hr, e⟩ := List.mem_map.1 this
    obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
    obtain ⟨long, all⟩ := whole r hr
    refine ⟨by have := congrArg List.length e₁; simp only [List.length_map] at this; rw [← this, long, e₂], fun x hx => ?_⟩
    have : ((x.1.1, x.1.2.at V), x.2) ∈ (r.1.map fun x => (x.1, (x.2 : ℝ) * u)).zip r.2 := by
      rw [e₁, e₂, List.zip_map_left]; exact List.mem_map_of_mem hx
    rw [List.zip_map_left] at this
    obtain ⟨y, hy, e⟩ := List.mem_map.1 this
    have e₁ : y.1.1 = x.1.1 := congrArg (·.1.1) e
    have e₂ : y.2 = x.2 := congrArg (·.2) e
    rw [← e₁, ← e₂]; exact all y hy
  · have inner (r : List (ℕ × ℕ)) : (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * u else 0).sum = ((r.map fun a => if a.1.testBit i then a.2 else 0).sum : ℕ) * u := by
      induction r with
      | nil => simp
      | cons a r ih => rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ih]; push_cast; split_ifs <;> ring
    have sum : ((w.within W).map fun r => (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * u else 0).sum).sum = number (w.within W) i * u := by
      simp only [inner]
      rw [List.sum_map_mul_right, number, Nat.cast_list_sum, List.map_map]; rfl
    have fair : ∀ q ∈ (w.within W).map fun r => (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * u else 0).sum, 0 ≤ q ∧ 2 * q ≤ 1 := by
      intro q hq
      obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hq
      rw [inner]
      refine ⟨by positivity, ?_⟩
      have less : (r.map fun a => if a.1.testBit i then a.2 else 0).sum ≤ (r.map (·.2)).sum := List.sum_le_sum fun a _ => by split_ifs <;> omega
      have : ((2 * (r.map fun a => if a.1.testBit i then a.2 else 0).sum : ℕ) : ℝ) ≤ den := by exact_mod_cast (Nat.mul_le_mul_left 2 less).trans (small r hr)
      push_cast at this ⊢
      nlinarith [mul_le_mul_of_nonneg_right this u0]
    obtain ⟨low, high, -⟩ := Few.odd_between fair
    rw [sum] at low high
    rw [chance]
    constructor <;> linarith

/-- **There is a decoder that takes a lightest set**, if each syndrome belongs to a set of edges. -/
theorem some_near {D : ℕ} (reaches : ∀ s < 2 ^ D, ∃ C, w.graph.syndrome C = s) (V : Values) (T : List Fault) {δ : ℝ} (hδ : 0 ≤ δ) : ∃ decoder, w.Near V T D δ decoder := by
  classical
  have each : ∀ s < 2 ^ D, ∃ C, w.graph.syndrome C = s ∧ ∀ C', w.graph.syndrome C' = s → w.heavy V T C ≤ w.heavy V T C' := fun s hs => by
    let F := (Finset.range w.graph.length).powerset.filter fun A => ∃ C, w.graph.syndrome C = s ∧ used w.graph C = A
    have mem {C : DecoderProof.Choice} (h : w.graph.syndrome C = s) : used w.graph C ∈ F :=
      Finset.mem_filter.2 ⟨Finset.mem_powerset.2 (Finset.filter_subset _ _), C, h, rfl⟩
    obtain ⟨C₀, h₀⟩ := reaches s hs
    obtain ⟨A, hA, least⟩ := F.exists_min_image (fun A => ∑ i ∈ A, w.exact V T i) ⟨_, mem h₀⟩
    obtain ⟨-, C, hC, rfl⟩ := Finset.mem_filter.1 hA
    exact ⟨C, hC, fun C' h' => by rw [heavy_sum, heavy_sum]; exact least _ (mem h')⟩
  choose! f h₁ h₂ using each
  exact ⟨fun s => some (w.graph.observables (f s)), fun s hs => ⟨f s, h₁ s hs, rfl, fun C' h' => (h₂ s hs C' h').trans (le_add_of_nonneg_right hδ)⟩⟩
end Weighs

namespace Few
variable {sel : List ℕ}

/-- The two numbers for each edge that counts, where `n/d` is the end of the range of `u`. -/
noncomputable def prices (sel : List ℕ) (S n d : ℕ) (M : Noise.Shares) : ℕ → List Row → Bool
  | _, [] => true
  | i, r :: R => (Nat.beq (bitsOf sel r.1) 0 || (pricedRow S n d (Weighs.number M i) r.2.1 r.2.2 && Nat.ble r.2.1 r.2.2)) && prices sel S n d M (i + 1) R

theorem prices_sound {S n d : ℕ} (hS : 0 < S) {M : Noise.Shares} {u : ℝ} (h0 : 0 < u) (h1 : u ≤ n / d) {P : ℕ → ℝ}
    (between : ∀ i, Weighs.number M i * u * (1 - Weighs.number M i * u) ≤ P i ∧ P i ≤ Weighs.number M i * u) : ∀ {R : List Row} {i : ℕ}, prices sel S n d M i R = true →
    Bounds sel (Real.log (n / d / u)) (S / Real.log 2) R fun j => Real.log ((1 - P (i + j)) / P (i + j))
  | [], _, _ => trivial
  | r :: R, i, h => by
    simp only [prices, Bool.and_eq_true, Bool.or_eq_true] at h
    refine ⟨fun counts => ?_, ?_⟩
    · rcases h.1 with zero | ⟨priced', -⟩
      · exact absurd (Nat.eq_of_beq_eq_true zero) counts
      · exact priced hS priced' h0 h1 (between i).1 (between i).2
    · have := prices_sound hS h0 h1 between h.2
      simpa only [Nat.add_assoc, Nat.add_comm 1] using this

/-- The lower number is at most the higher one. -/
theorem prices_order {S n d : ℕ} {M : Noise.Shares} : ∀ {R : List Row} {i : ℕ}, prices sel S n d M i R = true → ∀ {v c : ℕ}, Sub (side sel counted R) v c → ∃ w ≤ c / 256, Sub (side sel (·.1) R) v w
  | [], _, _, _, _, .nil => ⟨0, Nat.zero_le _, .nil⟩
  | r :: R, i, h, v, c, s => by
    simp only [prices, Bool.and_eq_true, Bool.or_eq_true] at h
    simp only [side] at s ⊢
    by_cases z : bitsOf sel r.1 = 0
    · rw [if_pos z] at s ⊢; exact prices_order h.2 s
    · rw [if_neg z] at s ⊢
      have le : r.2.1 ≤ r.2.2 := by
        rcases h.1 with zero | ⟨-, le⟩
        · exact absurd (Nat.eq_of_beq_eq_true zero) z
        · exact Nat.le_of_ble_eq_true le
      cases s with
      | skip s => obtain ⟨w, less, s⟩ := prices_order h.2 s; exact ⟨w, less, s.skip⟩
      | take s =>
        obtain ⟨w, less, s⟩ := prices_order h.2 s
        exact ⟨_, by simp only [counted]; omega, s.take⟩

theorem total_sum : ∀ (R : List Row) (ω : ℕ → ℝ) (x : DecoderProof.Choice), total R ω x = ∑ i ∈ Finset.range R.length, if x i then ω i else 0
  | [], _, _ => rfl
  | r :: R, ω, x => by rw [total, total_sum R, List.length_cons, Finset.sum_range_succ', add_comm]

theorem total_heavy {w : Weighs} {R : List Row} (rows : R.map (·.1) = w.graph) (V : Values) (T : List Fault) (x : DecoderProof.Choice) : total R (fun i => w.exact V T i) x = w.heavy V T x := by
  rw [total_sum, Weighs.heavy, sum_zipIdx fun i => if x i then w.exact V T i else 0, ← rows, List.length_map]
  simp only [Nat.zero_add]

/-- **A decoder that is close to a lightest set gives the value of the observable that is settled.** -/
theorem Settled.answers {w : Weighs} {R : List Row} (rows : R.map (·.1) = w.graph) {a s δ : ℝ} (hs : 0 < s) (ha : 0 ≤ a) {V : Values} {T : List Fault} (ok : sided sel R = true)
    (bounds : Bounds sel a s R fun i => w.exact V T i) (short : R.length < 256) {κ : ℕ} (room : δ * s ≤ κ) {v : ℕ}
    (settled : Settled (side sel counted R) (side sel (·.1) R) (side sel (fun _ => 1) R) κ v) {z : ℕ} {C : DecoderProof.Choice} (close : w.Close V T δ z C) {l : ℕ} (half : look sel z l / 2 = v / 2) :
    look sel z (w.graph.observables C) = v := by
  obtain ⟨c, found, heavier, more⟩ := settled
  obtain ⟨syndrome, least⟩ := close
  have := only hs ha ok bounds short room found heavier more (x := C) (fun y same => by
    rw [total_heavy rows, total_heavy rows]
    rw [rows] at same
    exact least y (same.trans syndrome)) (by
      rw [rows, glance, syndrome]
      rw [look_eq] at half ⊢; omega)
  rwa [rows, glance, syndrome] at this
end Few
end LogicalQ
