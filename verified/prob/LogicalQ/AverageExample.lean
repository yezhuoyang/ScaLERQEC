import LogicalQ.Average
import LogicalQ.DecisionsExample
/-!
# A loop, line by line

    @program
    def Pair(q):
        rounds, again ← 0, 1
        while again = 1 max 3 then go on {
          rounds ← rounds + 1
          q[0], q[1] ← |0⟩, |0⟩
          again ← M(Z(q[0])·Z(q[1]))
        }

The assertion about the mean of `rounds`, as it is printed, and each line of its derivation with the theorem behind it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Repeat

/-- `(p : ℝ), 0 ≤ p ≤ 1 : { any state } rounds ← Pair(q) ∥ FlipPrepared(p) { 𝔼[ rounds ] = 1 + u + u² }` -/
def assertion : Average 2 where
  name := "PairRounds"
  numbers := ["p"]
  range := [[.num 0 0, .name "p", .num 1 0]]
  lets := [("u", u)]
  ends := [(.eq, .add (.add (.num 1 0) (.name "u")) (.pow (.name "u") (.num 2 0)))]
  calls := "Pair"
  program := Pair
  loop := loop
  beside := beside

#guard assertion.text = [
  "theorem PairRounds (p : ℝ)",
  "0 ≤ p ≤ 1, let u ≔ 2·p·(1 − p)",
  "{ any state }",
  "{ 𝔼[ rounds ] = 1 + u + u² }",
  "rounds ← Pair(q)",
  "  q : 𝒬^2",
  "  rounds counts the turns, at most 3: then the loop ends, also with again = 1",
  "FlipPrepared(p)"]

/-! ## The derivation -/

def fact1 : LoopFact := .still 0 .eq (.name "u")
def fact2 : LoopFact := .still 1 .eq (.pow (.name "u") (.num 2 0))
def fact3 : LoopFact := .split
def fact4 : LoopFact := .mean .eq (.add (.add (.num 1 0) (.name "u")) (.pow (.name "u") (.num 2 0)))

#guard [fact1, fact2, fact3, fact4].map assertion.line = [
  "ℙ[ again = 1 after turn 1 ] = u",
  "ℙ[ ∀ t ∈ {1..2}, again = 1 after turn t ] = u²",
  "𝔼[ rounds ] = 1 + ℙ[ again = 1 after turn 1 ] + ℙ[ ∀ t ∈ {1..2}, again = 1 after turn t ]",
  "𝔼[ rounds ] = 1 + u + u²"]

theorem range {V : Values} (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 := by simpa [Average.InRange, assertion, Rate.at] using h

theorem line1 (V : Values) (h : assertion.InRange V) : (assertion.fact fact1).Holds beside loop V :=
  H_still (φ := one.tells fun d _ => decide (d = 1)) (fun r _ => by simp [Asked.tells, Deciding.still, loop, again, word_one])
    (by simpa [assertion, Average.whole, Rate.replace, u, Rate.at] using once (range h).1 (range h).2)

theorem line2 (V : Values) (h : assertion.InRange V) : (assertion.fact fact2).Holds beside loop V :=
  H_still (φ := two.tells fun d _ => decide (d = 3)) (fun r _ => by simp [Asked.tells, Deciding.still, loop, again, word_two])
    (by simpa [assertion, Average.whole, Rate.replace, u, Rate.at] using twice (range h).1 (range h).2)

theorem line3 (V : Values) : (assertion.fact fact3).Holds beside loop V :=
  H_split rfl right

theorem line4 (V : Values) (h : assertion.InRange V) : (assertion.fact fact4).Holds beside loop V :=
  H_mean (q := fun | 0 => u | _ => .pow u (.num 2 0)) (line3 V)
    (fun | 0, _ => (line1 V h) | 1, _ => (line2 V h) | _ + 2, hk => absurd hk (by simp [loop]))
    (by simp [Sign.Holds, loop, assertion, Average.whole, Rate.replace, u, Finset.sum_range_succ, Rate.at, add_assoc])

/-- **The assertion**, from the last line -/
theorem pair_rounds : assertion.Holds :=
  assertion.holds (by simp [assertion]) rfl rfl pair_loop fun V _ h => List.forall_mem_cons.2 ⟨line4 V h, List.forall_mem_nil _⟩

end LogicalQ.Noise.Repeat
