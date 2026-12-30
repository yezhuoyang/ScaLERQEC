import LogicalQ.StepsNear
/-!
# An assertion for every `p`, about every decoder that is close to a lightest set at this `p`

The weights `ln((1 − P)/P)` of the edges are other numbers for every `p`.  A decoder with fixed whole numbers as weights is close to a lightest set for one `p`, but not for a whole range.  So an
assertion for all `p` of a range names no decoder.  Its last lines are:

    c ← D(d), for every decoder D with
      c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
      an edge with the probability P under ColorNoise(p) weighs ln((1 − P)/P)

`Experiment.HoldsForNear` is the meaning of the whole assertion: for each `p` of the range, `D` is any decoder that does this for the weights at this `p`.  There is one, and the assertion says so.
`Experiment.HoldsForNear.at` gives the same for a part of the range, for example `p = 1/1000`.
-/
namespace LogicalQ
open Noise
open ScalerCore.Clifford (Op)
variable {n : ℕ}

namespace Experiment
variable (e : Experiment n) (w : Weighs) (δ : Rate)

/-- **What the assertion means**: as `Experiment.Holds`, for every decoder whose sets of edges are close to a lightest one, for the weights at these values of the parameters. -/
def HoldsForNear : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
      w.Whole T asked.bits.length ∧ (∃ decoder, w.Near (e.noise.values V) T asked.bits.length (δ.at (e.noise.values V)) decoder) ∧
      ∀ decoder, w.Near (e.noise.values V) T asked.bits.length (δ.at (e.noise.values V)) decoder → ∀ b ∈ e.ends,
        e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-- **The assertion that people read.**  The weights are about the edges of `w`. -/
def textForNear : List String := match e.whose with
  | .own => e.text.dropLast ++ [s!"{e.answer.1} ← D({e.gets}), for every decoder D with",
      s!"  {e.answer.1} = L(C), where ∂C = {e.gets}, and C is at most {δ.text} heavier than a lightest such set of edges",
      s!"  an edge with the probability P under {e.noiseText} weighs ln((1 − P)/P)"]
  | _ => ["?"]

variable {e w δ}

/-- The noise model allows the smaller range, too, and nothing else about the circuit changes. -/
theorem same_at {given : List (List Op)} (h : e.same given = true) {range : List (List Rate)} {ends : List (Sign × Rate)} {name : String}
    (allowed : ({ e with range, ends, name } : Experiment n).allowed = true) : ({ e with range, ends, name } : Experiment n).same given = true := by
  have h : (e.named && e.complete && e.allowed && (!e.partly || e.marked) && e.resting = List.range n && match e.course, Noise.steps given (Noise.clean (Noise.unroll e.circuit)) with
    | some w, some s => fits (n := n) e.marks w.done ((Noise.clean (Noise.unroll e.circuit)).zip s) && (!e.rests || sameTime (n := n) w.done ((Noise.clean (Noise.unroll e.circuit)).zip s))
    | _, _ => false) = true := h
  show (e.named && e.complete && ({ e with range, ends, name } : Experiment n).allowed && (!e.partly || e.marked) && e.resting = List.range n &&
    match e.course, Noise.steps given (Noise.clean (Noise.unroll e.circuit)) with
    | some w, some s => fits (n := n) e.marks w.done ((Noise.clean (Noise.unroll e.circuit)).zip s) && (!e.rests || sameTime (n := n) w.done ((Noise.clean (Noise.unroll e.circuit)).zip s))
    | _, _ => false) = true
  simp only [Bool.and_eq_true] at h ⊢
  exact ⟨⟨⟨⟨h.1.1.1.1, allowed⟩, h.1.1.2⟩, h.1.2⟩, h.2⟩

theorem partsFrom_at {range : List (List Rate)} {ends : List (Sign × Rate)} {name : String} (size : ℕ) : ∀ (l : List (Option Compared)) (k : ℕ),
    ({ e with range, ends, name } : Experiment n).partsFrom size k l = e.partsFrom size k l
  | [], _ => rfl
  | c :: l, k => by
    unfold partsFrom
    simp only [partsFrom_at size l]
    rfl
theorem asked_at {range : List (List Rate)} {ends : List (Sign × Rate)} {name : String} : ({ e with range, ends, name } : Experiment n).asked = e.asked := by
  unfold asked
  simp only [partsFrom_at]
  rfl

/-- **H-weaken**: the same for a smaller range, with ends that follow from the old ones there.  So a theorem for all `p ≤ p₀` gives one for each `p`. -/
theorem HoldsForNear.at (h : e.HoldsForNear w δ) (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) (allowed : ({ e with range, ends, name } : Experiment n).allowed = true)
    (inside : ∀ V, ({ e with range, ends, name } : Experiment n).InRange V → e.InRange V)
    (weaker : ∀ V, ({ e with range, ends, name } : Experiment n).InRange V → ∀ b ∈ ends, ∃ a ∈ e.ends, (b.1 = .ge ∧ a.1 = .ge ∧ b.2.at V ≤ a.2.at V) ∨ (b.1 = .le ∧ a.1 = .le ∧ a.2.at V ≤ b.2.at V)) :
    ({ e with range, ends, name } : Experiment n).HoldsForNear w δ := by
  obtain ⟨right, given, asked, operators, same, found, all⟩ := h
  refine ⟨right, given, asked, operators, same_at same allowed, asked_at.trans found, fun V fits is x hx => ?_⟩
  obtain ⟨start, starts, T, table, whole, some, every⟩ := all V fits (inside V is) x hx
  refine ⟨start, starts, T, table, whole, some, fun decoder near b hb => ?_⟩
  obtain ⟨a, ha, h⟩ := weaker V is b hb
  obtain ⟨c, hc, ht, old⟩ := every decoder near a ha
  refine ⟨c, hc, ht, fun ψ hψ results => ?_⟩
  have old := old ψ hψ results
  obtain ⟨s, q⟩ := b
  obtain ⟨s', q'⟩ := a
  rcases h with ⟨rfl, rfl, le⟩ | ⟨rfl, rfl, le⟩
  · exact le.trans old
  · exact le_trans old le
end Experiment
end LogicalQ
