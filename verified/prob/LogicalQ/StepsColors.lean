import LogicalQ.ForColors
import LogicalQ.StepsTable
import LerProof.ColorRate
import DecoderProof.ColorSteps
/-!
# Both ends for every decoder for color codes with the same promise

    { any d }  c ← D(d)  { c is an answer that the promise allows }          for D, and for ColorMatching by its derivation
    low ≤ ℙ[ c ≠ L(T) for every c that is allowed for ∂T ]
    ℙ[ c ≠ L(T) for some c that is allowed for ∂T ] ≤ high
    ─────────────────────────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

The kernel goes through all `d` and finds the answers that the graph of the program allows (`LerProof.Layers`).  `DecoderProof.ColorSteps` proves that these are the
answers that the errors allow.
-/
namespace LogicalQ
open LerProof (scope Layers)
open LerProof.Syndromes (Rated allowed still)
open Noise
open DecoderProof.IR.Named (Board)
open DecoderProof.IR.Named.Color (DrawnFrom Chosen stands)
variable {n : ℕ}

/-! ## The errors without a color -/

namespace Noise
variable {names : Terms} {L m α β N : ℕ} (g : ℕ → ℕ)

/-- The table with `g v` in the place of `v` -/
def Shares.through (W : Shares) : Shares := W.map fun r => r.map fun x => (g x.1, x.2)

theorem setWeights_through : ∀ s : List (ℕ × Rate), setWeights names L (s.map fun x => (g x.1, x.2)) = (setWeights names L s).map fun l => l.map fun x => (g x.1, x.2)
  | [] => rfl
  | x :: s => by
    simp only [List.map_cons, setWeights, setWeights_through s]
    cases x.2.term names with
    | none => rfl
    | some y => cases setWeights names L s with
      | none => rfl
      | some l => simp only [Option.bind_some, Option.map_some]; split_ifs <;> rfl

theorem weights_through : ∀ T : List Fault, weights names L m α β (T.map fun f => { f with sets := f.sets.map fun x => (g x.1, x.2) }) =
    (weights names L m α β T).map fun W => W.map fun r => (r.1, r.2.map fun x => (g x.1, x.2))
  | [] => rfl
  | f :: T => by
    simp only [List.map_cons, weights, setWeights_through, weights_through T]
    cases setWeights names L f.sets with
    | none => rfl
    | some l => cases weights names L m α β T with
      | none => rfl
      | some W =>
        simp only [Option.map_some, Option.bind_some, List.map_map, Function.comp_def]
        split_ifs <;> simp

theorem sharesOf_through {T : List Fault} {W : Shares} (low : ∀ v < 2 ^ N, g v < 2 ^ N) (is : sharesOf T N names L m α β = some W) :
    sharesOf (T.map fun f => { f with sets := f.sets.map fun x => (g x.1, x.2) }) N names L m α β = some (W.through g) := by
  unfold sharesOf at is ⊢
  split_ifs at is with h
  have inside : ∀ r ∈ T.map (fun f => ({ f with sets := f.sets.map fun x => (g x.1, x.2) } : Fault)), ∀ x ∈ r.sets, x.1 < 2 ^ N := by
    intro r hr x hx
    obtain ⟨f, hf, rfl⟩ := List.mem_map.1 hr
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    exact low _ (h.1 f hf y hy)
  obtain ⟨W', hW, rfl⟩ := Option.map_eq_some_iff.1 is
  rw [if_pos ⟨inside, h.2⟩, weights_through, hW]
  simp [Shares.through, Function.comp_def]
end Noise

namespace Colored
variable (w : Colored)

/-- **The check of one part**: the outcomes, what they flip, and the weights, for the table `W` of the errors.  `M` is the table with the edges in the place of what they flip. -/
def partly (g : DecoderProof.Graph × List (List ℕ)) (den D : ℕ) (W M : Shares) : Bool :=
  (w.weighs g).fits den D W M && Weighs.sharp den M w.scale (g.1.map (·.w)) && (g.2.all fun r => r.all fun m => m == 0 || (m == 2 ^ m.log2 && Nat.blt m.log2 g.1.length)) &&
    ((List.range g.1.length).all fun i => g.2.any fun r => r.contains (2 ^ i)) && decide (g.1.map fun e => (e.dets, e.obs)).Nodup

theorem partly_right {w : Colored} {g : DecoderProof.Graph × List (List ℕ)} {den D : ℕ} {W M : Shares} (h : w.partly g den D W M = true) {T : List Fault} {names : Terms} {N L m α β : ℕ}
    (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ} (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) :
    Single g ∧ (w.weighs g).Whole T D ∧ (w.weighs g).Rounded V T w.scale := by
  simp only [partly, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨fits, sharp⟩, one⟩, each⟩, once⟩ := h
  obtain ⟨whole, round⟩ := Weighs.fitted fits is hn h0 h1 unit
  refine ⟨⟨fun r hr m hm => ?_, fun i hi => ?_, of_decide_eq_true once⟩, whole, fun x hx => ?_⟩
  · have := List.all_eq_true.1 (List.all_eq_true.1 one r hr) m hm
    simp only [Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, Nat.blt_eq] at this
    exact this.imp id fun ⟨e, l⟩ => ⟨_, l, e⟩
  · obtain ⟨r, hr, h⟩ := List.any_eq_true.1 (List.all_eq_true.1 each i (List.mem_range.2 hi))
    exact ⟨r, hr, List.contains_iff_mem.1 h⟩
  · exact round sharp (x.1.w, x.2) (by rw [List.zipIdx_map]; exact List.mem_map.2 ⟨x, hx, rfl⟩)
end Colored

/-- **From the table of the answers that are allowed to the assertion, for every decoder with this promise.** -/
theorem Experiment.holds_colored (e : Experiment n) (w : Colored) (f : Found) {names : Terms} {L m α β den : ℕ} {W M : Shares} {Ms : ℕ → Shares} {sel : List ℕ} {T : ℕ → Bool}
    {low high : ℚ} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (each : f.asked.each = true) (one : f.asked.parts.length = 1)
    (own : w.About f.asked.bits.length e.decoder.decoder)
    (errors : w.partly w.errors den f.asked.bits.length W M = true)
    (pairs : ∀ a < 3, w.partly (w.pairs a) den f.asked.bits.length (W.through ((w.rule f.asked.bits.length).without a)) (Ms a) = true)
    (is : ∀ d < 2 ^ f.asked.bits.length, ∀ c, (w.rule f.asked.bits.length).Answer d c → LerProof.Syndromes.allowed sel T d (some c)) (all : scope sel < 2 ^ f.asked.bits.length)
    (rated : Rated (asCircuit den f.asked.bits.length f.asked.parts.length W) sel T low high)
    (rest : ((List.range (asCircuit den f.asked.bits.length f.asked.parts.length W).detectors.length).filter fun d => !sel.contains d).all
      (fun d => still (asCircuit den f.asked.bits.length f.asked.parts.length W) [d]) = true)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.HoldsForColors w := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, F, starts, table, shares, told⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  refine ⟨start, starts, F, table, ⟨Colored.partly_right errors shares (value V inside) h0 h1 unit, fun a ha => Colored.partly_right (pairs a ha)
    (sharesOf_through _ (fun v hv => Nat.lt_of_le_of_lt Nat.and_le_left hv) shares) (value V inside) h0 h1 unit, own⟩, fun decoder keeps b hb => ?_⟩
  refine (told fun d a => f.asked.at a (decoder d)).of_eq ?_
  have is : ∀ s, s &&& scope sel = s → LerProof.Syndromes.allowed sel T s (decoder s) := fun s hs => by
    have low : s < 2 ^ f.asked.bits.length := hs ▸ Nat.lt_of_le_of_lt Nat.and_le_right all
    obtain ⟨c, h, answer⟩ := keeps s low
    rw [h]; exact is s low c answer
  obtain ⟨s, q⟩ := b
  rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · have := least_rated each one rated (asCircuit_observables.trans one) rest is
    unfold Asked.rate at this; exact h.trans (by exact_mod_cast this)
  · have := most_rated each one rated (asCircuit_observables.trans one) rest is
    unfold Asked.rate at this; exact le_trans (by exact_mod_cast this) h
end LogicalQ
