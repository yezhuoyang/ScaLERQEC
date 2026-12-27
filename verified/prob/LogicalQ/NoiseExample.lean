import LogicalQ.NoiseProof
import LogicalQ.NoiseFits
/-!
# Right and wrong noise models

SI1000 keeps its promises for every circuit and every real `p` with `0 ≤ p ≤ 1/5`.  With `each ≤ 4·p` it does not: for `p = 1/10`, the circuit `M 0`
has an error with the probability 1/2, and that is more than 2/5.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Example

def right : Model where
  name := "SI1000"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.div (.num 1 0) (.num 5 0)), .independent, .local, .each (.mul (.num 5 0) (.name "p")), .pauli, .ideal ["p"]]
  rules := [
    ⟨.op [.all .gate₂], [], none, [⟨.depolarize₂ (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₁], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .after, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, [⟨.flip (.mul (.num 2 0) (.name "p")), .after, ""⟩]⟩,
    ⟨.op [.all .measure], [], none, [⟨.flip (.mul (.num 5 0) (.name "p")), .before, ""⟩]⟩,
    ⟨.idle [], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .there, ""⟩]⟩,
    ⟨.wait, [], none, [⟨.depolarize (.mul (.num 2 0) (.name "p")), .there, ""⟩]⟩]

theorem right_promised : right.Promised := by prove_noise right

/-- The same rules, and a promise that is too good. -/
def wrong : Model where
  name := "SI1000"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.div (.num 1 0) (.num 5 0)), .independent, .local, .each (.mul (.num 4 0) (.name "p")), .pauli, .ideal ["p"]]
  rules := [
    ⟨.op [.all .gate₂], [], none, [⟨.depolarize₂ (.name "p"), .after, ""⟩]⟩,
    ⟨.op [.all .gate₁], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .after, ""⟩]⟩,
    ⟨.op [.all .reset], [], none, [⟨.flip (.mul (.num 2 0) (.name "p")), .after, ""⟩]⟩,
    ⟨.op [.all .measure], [], none, [⟨.flip (.mul (.num 5 0) (.name "p")), .before, ""⟩]⟩,
    ⟨.idle [], [], none, [⟨.depolarize (.div (.name "p") (.num 10 0)), .there, ""⟩]⟩,
    ⟨.wait, [], none, [⟨.depolarize (.mul (.num 2 0) (.name "p")), .there, ""⟩]⟩]

/-- `p = 1/10` -/
noncomputable def values : Values := ⟨fun x => if x = "p" then 1 / 10 else 0, fun _ _ => 0, fun _ => ∅, fun _ q => q, fun _ => 0⟩

theorem wrong_broken : ¬wrong.Promised := by
  have h1 : wrong.first values [0] (.op .M .whole) = some ⟨.op [.all .measure], [], none, [⟨.flip (.mul (.num 5 0) (.name "p")), .before, ""⟩]⟩ := by
    simp [Model.first, wrong, Model.Fits, Rule.about, called, Gate.kind]
  refine Model.refuted values ?_ [] [.op .M [[0]]] ⟨[.op .M .whole], [0]⟩ (by decide) ?_ (.mul (.num 4 0) (.name "p")) (by decide) ?_
  · refine ⟨?_, ?_, ?_⟩ <;> noise_simp wrong <;> simp [values] <;> norm_num
  · intro s hs
    have hs : s = ⟨[.op .M .whole], [0]⟩ := by simpa [sites, Line.sites, Gate.halves, Gate.kind] using hs
    subst hs
    refine ⟨by simp, fun a ha => ?_⟩
    obtain rfl := List.mem_singleton.1 ha
    rw [h1]
    refine ⟨fun g h hg => ?_, ?_⟩
    · cases hg; exact ⟨rfl, rfl⟩
    · intro r hr h hh _
      cases hr
      obtain rfl := List.mem_singleton.1 hh
      rfl
  · simp only [Model.found, Model.asked, List.flatMap_cons, List.flatMap_nil, h1, doing, Option.map, Option.getD, Rule.does]
    simp [Happens.counts, Does.hit]
    noise_simp wrong
    simp [values]
    norm_num

/-! A circuit with this noise, and one where a number is wrong. -/

/-- `R 0 1`, `X_ERROR(2·p) 0 1`, `TICK`, `CX 0 1`, `DEPOLARIZE2(p) 0 1`, `TICK`, `X_ERROR(5·p) 0 1`, `M 0 1` -/
def circuit (measured : Rate) : List Noisy := [
  .line (.op .R [[0], [1]]),
  .noise (.X_ERROR (.mul (.num 2 0) (.name "p"))) [[0], [1]],
  .line .tick,
  .line (.op .CX [[0, 1]]),
  .noise (.DEPOLARIZE2 (.name "p")) [[0, 1]],
  .line .tick,
  .noise (.X_ERROR measured) [[0], [1]],
  .line (.op .M [[0], [1]])]

theorem circuit_right : right.IsNoiseOf {} [0, 1] (circuit (.mul (.num 5 0) (.name "p"))) := Model.fits_right (by decide +kernel)
example : right.fits {} [0, 1] (circuit (.mul (.num 4 0) (.name "p"))) = false := by decide +kernel

end LogicalQ.Noise.Example
