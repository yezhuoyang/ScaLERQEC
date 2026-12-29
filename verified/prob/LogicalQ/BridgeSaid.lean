import LogicalQ.BridgeEvery
/-!
# The theorem as people read it

`Every.said` writes `Every.holds` with the letter `n` for the number of rounds.  The lines about the program, the noise and the bits of the decoder come from `Every.programs`, which
also writes them for a number instead of `n`.  A file compares them for some numbers with the lines of the assertion `stored.at_ k`, which are written without knowing about this file.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Rate)
open LerProof.Memory (Weights)
variable {n : ℕ}

/-- A number of rounds: a numeral, or the letter `n` -/
inductive Rounds
  | num (r : ℕ)
  | n
/-- `n − 2` -/
def Rounds.less : Rounds → ℕ → String
  | .num r, j => toString (r - j)
  | .n, 0 => "n"
  | .n, j => s!"n − {j}"

namespace Every
variable (M : Every n)

/-- `{0..7}` -/
def upTo (last : String) : String := s!"\{0..{last}}"
/-- **The call, what the memory does, the noise, and what the decoder gets** -/
def programs (r : Rounds) : List String :=
  let block := port M.memory.round.inputs 0
  let bar := s!"{if M.memory.X then "X̄" else "Z̄"}({block.name})"
  let i := if M.first = 0 then "i" else s!"i + {M.first}"
  let some := s!"i ∈ {upTo (toString M.more)}"
  let those := s!"i ∈ \{{M.first}..{M.first + M.more}}"
  [s!"L, s, e ← {M.title (r.less 0)}(0)",
    s!"  {block.name} : {(block.code.map (·.name)).getD "?"}, one logical qubit, prepared with {bar} = 1",
    s!"  (−1)^s[r, i] ≔ S[i]({block.name}), measured in round r | r ∈ {upTo (r.less 1)}, i ∈ {upTo (toString (M.memory.checks - 1))}",
    s!"  (−1)^L ≔ {bar}, measured at the end",
    s!"  (−1)^e[i] ≔ (−1)^s[{r.less 1}, {i}] · S[{i}]({block.name}), measured at the end | {some}",
    s!"{M.noise.name}{Noise.given (M.noise.parameters.flatMap (·.1))}"] ++
  commas "d ≔ " [s!"s[0, i] | {those}", s!"s[r, i] ⊕ s[r + 1, i] | r ∈ {upTo (r.less 2)}, {those}", s!"e[i] | {some}"]

/-- What an edge weighs, if there is one weight for all steps between two levels -/
def _root_.LerProof.Memory.Weights.text (W : Weights) : String := match W.mid with
  | [a, b, c, d, time, level] => if a = b ∧ a = c ∧ a = d then s!"{a} from a level to the next one, {level} in a level, {time} in time, and {W.side} if it flips one bit alone" else "?"
  | _ => "?"
/-- **For which decoders it is** -/
def decoders : List String := [
  "c ← D(d), for every decoder D with",
  "  c = L(C), where ∂C = d, and C is a lightest such set of edges",
  s!"  an edge is what one error of {M.noise.name}{Noise.given (M.noise.parameters.flatMap (·.1))} flips: one or two bits of d, and maybe L",
  s!"  it weighs {M.weights.text}",
  "  a check on the columns l − 1 and l of the qubits has the level l"]
/-- `(1 − (1 − 2·A)^m)/2 ≤ ℙ[ c ≠ L ] ≤ (n + 1)·p^h·U`, and both ends for more rounds -/
def endsText : List String := [
  "{ " ++ s!"{Ends.low.text} ≤ ℙ[ c ≠ L ] ≤ {M.ends.high.text}" ++ " }",
  "{ " ++ s!"ℙ[ c ≠ L ] ≤ {M.ends.inside.text}, if n ≥ {M.ends.short}" ++ " }",
  "{ " ++ s!"{M.ends.sure.text} ≤ ℙ[ c ≠ L ], if n ≥ {M.ends.distance}" ++ " }",
  s!"  U ≔ {M.ends.U.text}",
  s!"  V ≔ {M.ends.V.text}",
  s!"  A ≔ {M.ends.A.text}",
  s!"  m ≔ ⌊{Ends.layers.text}/{M.ends.window + 1}⌋" |>.replace "⌊n + 1/" "⌊(n + 1)/",
  s!"  Q ≔ {M.ends.Q.text}"]
/-- **The theorem that people read** -/
def said : List String := [s!"theorem {M.name} (n : ℕ) (p : ℝ)", s!"n ≥ 1, 0 ≤ p ≤ {(Rate.div (whole M.ends.top.1) (whole M.ends.top.2)).text}", "{ any state }"] ++ M.endsText ++ M.programs .n ++ M.decoders

/-- The lines of the assertion for `k + 1` rounds, without the one about the decoder -/
def linesAt (k : ℕ) : List String := (M.stored.at_ k).programs.dropLast

/-- The edges of the graph for `k + 1` rounds, each as a number: the bits of `d` that it flips, and then the bit for `L` -/
def edges (k : ℕ) : List ℕ := (M.graph k).map fun e => e.dets ||| e.obs <<< (M.stored.told_ M.stored.found k).bits.length
/-- **The edges are what single errors flip**, for `k + 1` rounds: `T` is the table of the program and its noise, and `f.sets` has what each error of a line `f` flips. -/
structure EdgesAre (k : ℕ) : Prop where
  ends : ∀ e ∈ M.graph k, e.D.length = 1 ∨ e.D.length = 2
  flips : ∃ T, (M.stored.told_ M.stored.found k).table n [([], false)] (M.laps.given k) (Noise.unroll (M.laps.circuit k)) [] = some T ∧
    ∀ v, v ∈ M.edges k ↔ v ≠ 0 ∧ v ∈ T.flatMap fun f => f.sets.map (·.1)

/-- **The levels of the checks**: `D` is the distance, and qubit `q` of the code is in the column `q % D`.  Check `first + order[i]` acts on the columns `l − 1` and `l`, where `l` is the level
that the weights are about. -/
def Levels (code : Rows) : Bool :=
  (List.range (M.more + 1)).all fun i => match code.S[M.first + M.order.getD i 0]? with
    | none => false
    | some row =>
      let l := ((Noise.Surface.cells M.ends.distance).getD i (0, 0)).1 / 2
      (List.range (M.ends.distance * M.ends.distance)).all fun q => !row.z.getLsbD q || q % M.ends.distance + 1 = l || q % M.ends.distance = l
end Every
end LogicalQ
