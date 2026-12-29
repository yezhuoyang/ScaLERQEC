import LogicalQ.BridgeRate
import LerProof.EveryLightest
/-!
# Both ends for a memory in LogicalQ, for every number of rounds and every `p`

The final theorem is `Stored.holds_lightest`.  As people read it, for one distance `d`:

    theorem MemoryCurve (r : ℕ) (p : ℝ)
    1 ≤ r, 0 ≤ p ≤ p₀
    { any state }
    { (1 − (1 − 2·A(p))^⌊(r + 1)/(s + 1)⌋)/2 ≤ ℙ[ c ≠ L ] ≤ (r + 1)·p^h·(a₀ + a₁·p + …) }
    L, s, e ← Memory(d, r)(0)
    SD6(p)
    c ← D(d), for every decoder D with
      c = L(C), where C is a lightest set of edges with ∂C = d, and an edge weighs W

with `h = (d + 1)/2` and `A(p) = (1 − 4p/15)^m·(1 − 10p/15)^n·p^h·(u − v·p)`.  The lower end holds for every decoder at all.

**What is left to do for one distance.**  The kernel has to look at three parts of the program only, whatever `r` is:

1. the program: `Fits` and `Gets`, from what the preparation, one round and the end do alone; `Runs`, that the operations of the noise model are those of the program;
   `Calm`, that without errors no bit of the decoder is 1 and nothing is flipped;
2. the circuit: `Matches`, that these three parts are those of `LerProof.memory d`, after a change of the names of the qubits and of the order of the results, and `can`;
3. the noise: `fitsAll` for the programs with one, two and three rounds.

The numbers in the two ends come from `Memory.Counted` and `Memory.Ways.Windowed`, one computation for each distance (`src/scalerqec/certify/_curves.py` finds them).
What is missing for the first use is the program for the rotated code as a `Stored` with the order of the CNOTs of `LerProof.memory`, and a Python function that writes it.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Asked Values Terms Laps ReadsAs Matches Sign)
open ScalerCore.Clifford (Op)
open LerProof (otherBit)
variable {n : ℕ}

/-- **What the assertion means**: as `Experiment.Holds`, for every decoder that answers with a lightest set of edges of the graph `G`, whatever it does if there are several. -/
def Experiment.HoldsForLightest (e : Experiment n) (G : DecoderProof.Graph) : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    (∃ decoder, LerProof.Memory.Lightest G decoder) ∧
    ∀ decoder, LerProof.Memory.Lightest G decoder → ∀ b ∈ e.ends,
      e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-! ## Both ends as real functions of `p` -/

/-- `a₀ + a₁·p + a₂·p² + …` -/
def poly : List ℚ → ℝ → ℝ
  | [], _ => 0
  | a :: as, p => a + p * poly as p
theorem poly_continuous : ∀ as, Continuous (poly as)
  | [] => continuous_const
  | _ :: as => continuous_const.add (continuous_id.mul (poly_continuous as))
theorem poly_cast (as : List ℚ) (p : ℚ) : ((LerProof.Memory.poly as p : ℚ) : ℝ) = poly as p := by
  induction as with
  | nil => simp [LerProof.Memory.poly, poly]
  | cons a as ih => simp only [LerProof.Memory.poly, poly]; push_cast; rw [ih]

/-- `(r + 1)·p^h·(a₀ + a₁·p + …)` -/
noncomputable def curveHigh (h : ℕ) (as : List ℚ) (r : ℕ) (p : ℝ) : ℝ := (r + 1) * (p ^ h * poly as p)
/-- `(1 − (1 − 2·A(p))^⌊(r + 1)/(s + 1)⌋)/2` with `A(p) = (1 − 4p/15)^m·(1 − 10p/15)^n·p^h·(u − v·p)` -/
noncomputable def curveLow (h m n s : ℕ) (u v : ℚ) (r : ℕ) (p : ℝ) : ℝ :=
  (1 - (1 - 2 * ((1 - 4 * p / 15) ^ m * (1 - 10 * p / 15) ^ n * (p ^ h * (u - v * p)))) ^ ((r + 1) / (s + 1))) / 2
theorem curveHigh_continuous (h : ℕ) (as : List ℚ) (r : ℕ) : Continuous (curveHigh h as r) :=
  continuous_const.mul ((continuous_id.pow h).mul (poly_continuous as))
theorem curveLow_continuous (h m n s : ℕ) (u v : ℚ) (r : ℕ) : Continuous (curveLow h m n s u v r) := by unfold curveLow; fun_prop

namespace Stored
variable {S : Stored n} {w : Local}

/-- The event `c ≠ L` is that the answer is not there, or that its bit 0 is another one than that of the flips. -/
theorem at_other (S : Stored n) (w : Local) (k y : ℕ) : ∀ c : Option ℕ, (S.told_ w k).at y c = otherBit y c
  | none => rfl
  | some c => by simp [Asked.at, Asked.Event.at, told_, Noise.Unequal.at, otherBit, Noise.xorOf]

/-- **A memory with any number of rounds, for every `p` up to `α / β`**: from the three finite checks and the two computations of LerProof to the assertion.  `top` says that the
ends in the assertion are these two functions. -/
theorem holds_lightest (h : S.Fits w) (g : S.Gets w) (r : S.Runs w) (c : S.Calm w) {names : Terms} {d m α β : ℕ} {qubits results : List ℕ}
    (same : Matches S.laps names d (w.reading S.first S.more) qubits results) (ok : S.laps.can names 15 m α β = true) (range : 0 < 15 ∧ 0 < β ∧ m * α ≤ β * 15) (pos : 0 < α) (one : α ≤ β)
    (tick : S.laps.round.lines.contains (.line .tick) = true) (fits0 : S.noise.fitsAll S.data S.resting (S.laps.circuit 0) = true)
    (fits1 : S.noise.fitsAll S.data S.resting (S.laps.circuit 1) = true) (fits2 : S.noise.fitsAll S.data S.resting (S.laps.circuit 2) = true)
    {W : LerProof.Memory.Weights} {E : LerProof.Memory.Reach} {as : List ℚ} {s m' n' : ℕ} {u v : ℚ} (odd : d % 2 = 1) (hd : 3 ≤ d)
    (H : LerProof.Memory.Counted W d E (LerProof.Memory.Curve E.errors ((d + 1) / 2) (((E.den : ℚ) / E.num) ^ W.top) ((α : ℚ) / β) as) = true)
    (H' : LerProof.Memory.Ways.Windowed d s (LerProof.Memory.Ways.Least d m' n' u v ((α : ℚ) / β)) = true)
    (right : ∀ k, (S.at_ k).Right)
    (value : ∀ k V, (S.at_ k).InRange V → ∃ t : ℝ, names.Right (S.noise.values V) t ∧ 0 ≤ t ∧ t ≤ α / β ∧ ∀ b ∈ S.ends (k + 1),
      (b.1 = .ge ∧ b.2.at V ≤ curveLow ((d + 1) / 2) m' n' s u v (k + 1) t) ∨ (b.1 = .le ∧ curveHigh ((d + 1) / 2) as (k + 1) t ≤ b.2.at V))
    (k : ℕ) : (S.at_ k).HoldsForLightest (LerProof.Memory.heavy W d (k + 1)).graph := by
  refine ⟨right k, S.laps.given k, S.told_ w k, [], same_eq h r k, asked_eq h g k, fun V fits inside x hx => ?_⟩
  obtain rfl : x = [] := List.length_eq_zero_iff.1 hx
  refine ⟨_, start_eq h k, LerProof.Memory.Lightest.exists _, fun D hD b hb => ?_⟩
  obtain ⟨t, right, h0, h1, ends⟩ := value k V inside
  have noise : S.noise.IsNoiseOf S.data S.resting (Noise.unroll (S.laps.circuit k)) := Laps.noise tick fits0 fits1 fits2
  have β₀ : (0 : ℚ) < β := by exact_mod_cast range.2.1
  have low (a b : ℕ) (le : (a : ℝ) / b ≤ α / β) : (a : ℚ) / b ≤ α / β := (Rat.cast_le (K := ℝ)).1 (by push_cast; exact le)
  have small (a b : ℕ) (hb : 0 < b) (le : (a : ℝ) / b ≤ α / β) : a ≤ b := by
    have b₀ : (0 : ℚ) < b := by exact_mod_cast hb
    have : (α : ℚ) / β ≤ 1 := (div_le_one β₀).2 (by exact_mod_cast one)
    exact_mod_cast (div_le_one b₀).1 ((low a b le).trans this)
  have both (a b : ℕ) (hb : 0 < b) (le : (a : ℝ) / b ≤ α / β) := LerProof.memory_curve_both H H' (k + 1) a b odd hd (Nat.le_add_left 1 k) hb (small a b hb le)
    (div_pos (by exact_mod_cast pos) β₀) (low a b le) hD
  have event : (S.told_ w k).holds D = (S.told_ w k).tells fun x y => otherBit y (D x) := by
    funext r v; simp only [Asked.holds, Asked.tells, at_other]
  show S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).holds D) b.1 (b.2.at V)
  rw [event]
  have weaken {s : Sign} {q q' : ℝ} (e : S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).tells fun x y => otherBit y (D x)) s q)
      (le : ∀ a, s.Holds a q → s.Holds a q') : S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).tells fun x y => otherBit y (D x)) s q' := by
    obtain ⟨c, hc, ht, is⟩ := e
    exact ⟨c, hc, ht, fun ψ hψ results => le _ (is ψ hψ results)⟩
  rcases ends b hb with ⟨sign, le⟩ | ⟨sign, le⟩
  · rw [sign]
    refine weaken (law h g r c same ok range pos noise _ (curveLow_continuous ((d + 1) / 2) m' n' s u v (k + 1)) (s := .ge) (fun a b hb hle => ?_) fits right h0 h1) fun a ha => le.trans ha
    have := (both a b hb hle).1
    show curveLow _ _ _ _ _ _ _ _ ≤ _
    refine le_trans (le_of_eq ?_) (Rat.cast_le (K := ℝ).2 this)
    rw [curveLow, LerProof.Memory.Ways.least]; push_cast; rfl
  · rw [sign]
    refine weaken (law h g r c same ok range pos noise _ (curveHigh_continuous ((d + 1) / 2) as (k + 1)) (s := .le) (fun a b hb hle => ?_) fits right h0 h1) fun a ha => ha.trans le
    have := (both a b hb hle).2
    show _ ≤ curveHigh _ _ _ _
    refine le_trans (Rat.cast_le (K := ℝ).2 this) (le_of_eq ?_)
    rw [curveHigh]; push_cast; rw [poly_cast]; push_cast; rfl
end Stored
end LogicalQ
