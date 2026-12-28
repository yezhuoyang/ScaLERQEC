import LerProof.Strip
import LerProof.Prob
/-!
# Decoders that choose at random

A decoder may toss coins: with probability `wᵢ` it answers like the function `Dᵢ`.  Its logical error rate is the
probability, over the noise and its own choice, that its answer is wrong (`Circuit.lerMixed`).  This is the mean of the rates
of the functions (`Circuit.lerMixed_eq`), so a floor for every function is a floor for every such decoder
(`Circuit.floor_mixed`), and the same holds for the decoders that read only the detectors of a mask
(`Circuit.floor_strip_mixed`).
-/
namespace LerProof
open DecoderProof

private theorem oneOf_add (den : Nat) (f g : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den (fun s => f s + g s) s l rest = oneOf den f s l rest + oneOf den g s l rest := by
  induction l generalizing rest with
  | nil => simp only [oneOf]; grind
  | cons a l ih => simp only [oneOf, ih]; grind

private theorem oneOf_mul (den : Nat) (c : Rat) (f : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den (fun s => c * f s) s l rest = c * oneOf den f s l rest := by
  induction l generalizing rest with
  | nil => simp only [oneOf]; grind
  | cons a l ih => simp only [oneOf, ih]; grind

theorem outcome_add (den : Nat) (f g : PauliFrame → Rat) (ops : List Op) :
    outcome den (fun s => f s + g s) ops = fun s => outcome den f ops s + outcome den g ops s := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    funext s
    cases op with
    | noise l => simp only [outcome, ih]; exact oneOf_add ..
    | _ => simp only [outcome, ih]

theorem outcome_mul (den : Nat) (c : Rat) (f : PauliFrame → Rat) (ops : List Op) :
    outcome den (fun s => c * f s) ops = fun s => c * outcome den f ops s := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    funext s
    cases op with
    | noise l => simp only [outcome, ih]; exact oneOf_mul ..
    | _ => simp only [outcome, ih]

namespace Circuit

/-- The logical error rate of a decoder that answers like the function `d.2` with probability `d.1`, for each `d` in the list. -/
def lerMixed (C : Circuit) (ds : List (Rat × (Nat → Nat))) : Rat :=
  outcome C.den (fun s => rsum ds fun d => d.1 * if d.2 (parities s.m C.detectors) = parities s.m C.observables then 0 else 1)
    C.ops .none

/-- It is the mean of the rates of the functions. -/
theorem lerMixed_eq (C : Circuit) (ds : List (Rat × (Nat → Nat))) : C.lerMixed ds = rsum ds fun d => d.1 * C.ler d.2 := by
  induction ds with
  | nil =>
    have := congrFun (outcome_mul C.den 0 (fun _ => 0) C.ops) .none
    simp only [Rat.zero_mul] at this
    exact this
  | cons d ds ih =>
    simp only [lerMixed, rsum_cons] at ih ⊢
    rw [congrFun (outcome_add ..) _, congrFun (outcome_mul ..) _, ih]; rfl

/-- **A floor for every function is a floor for every decoder that chooses at random.** -/
theorem floor_mixed {C : Circuit} {low : Rat} (h : ∀ D, low ≤ C.ler D) {ds : List (Rat × (Nat → Nat))} (pos : ∀ d ∈ ds, 0 ≤ d.1)
    (one : rsum ds (·.1) = 1) : low ≤ C.lerMixed ds := by
  rw [lerMixed_eq]
  have : rsum ds (fun d => low * d.1) ≤ rsum ds fun d => d.1 * C.ler d.2 := rsum_le fun d hd => by
    rw [Rat.mul_comm]; exact Rat.mul_le_mul_of_nonneg_left (h d.2) (pos d hd)
  rwa [rsum_mul, one, Rat.mul_one] at this

/-- The same for the decoders that read only the detectors of a mask. -/
theorem floor_strip_mixed {C : Circuit} {mask : Nat} {low : Rat} (h : ∀ D, (∀ s, D s = D (s &&& mask)) → low ≤ C.ler D)
    {ds : List (Rat × (Nat → Nat))} (reads : ∀ d ∈ ds, ∀ s, d.2 s = d.2 (s &&& mask)) (pos : ∀ d ∈ ds, 0 ≤ d.1)
    (one : rsum ds (·.1) = 1) : low ≤ C.lerMixed ds := by
  rw [lerMixed_eq]
  have : rsum ds (fun d => low * d.1) ≤ rsum ds fun d => d.1 * C.ler d.2 := rsum_le fun d hd => by
    rw [Rat.mul_comm]; exact Rat.mul_le_mul_of_nonneg_left (h d.2 (reads d hd)) (pos d hd)
  rwa [rsum_mul, one, Rat.mul_one] at this

end Circuit
end LerProof
