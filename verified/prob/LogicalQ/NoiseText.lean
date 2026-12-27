import LogicalQ.NoiseStim
/-!
# The text of a noise model, and of a circuit with noise

`Model.text` prints a model as people write it, and `Noisy.text` a line of a circuit as Stim writes it.  Lean compares this with the text, so
nobody has to trust the program that wrote the model for Lean, but this page.  It has to be read.

`a + b + c` is `add (add a b) c`.  Parentheses that change nothing, as in `(a + b) + c`, are `same`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise

deriving instance Repr for Gate

def Gate.text (g : Gate) : String := ((reprStr g).splitOn ".").getLast!

def Kind.text : Kind → String
  | gate₁ => "gate₁" | gate₂ => "gate₂" | reset => "reset" | measure => "measure" | joint => "joint"
  | rotation | both => "?"

def Name.text : Name → String
  | all k => k.text
  | only g => g.text

def list (xs : List String) : String := ", ".intercalate xs
def given (xs : List String) : String := if xs = [] then "" else s!"({list xs})"

def Qubit.text : Qubit → String
  | name x => x
  | num n => toString n
  | entry t q => s!"{t}({q.text})"

/-- How strongly a sign binds. -/
def Rate.level : Rate → ℕ
  | add .. | sub .. => 5
  | mul .. | div .. => 6
  | neg .. => 7
  | pow .. => 8
  | _ => 9

def raised (n : ℕ) : String := String.ofList ((toString n).toList.map fun c => ("⁰¹²³⁴⁵⁶⁷⁸⁹".toList).getD (c.toNat - '0'.toNat) '?')

def Rate.text : Rate → String
  | num n 0 => toString n
  | num n d => s!"{n / 10 ^ d}.{"".pushn '0' (d - (toString (n % 10 ^ d)).length)}{n % 10 ^ d}"
  | name x => x
  | entry t qs => t ++ given (qs.map (·.text))
  | neg a => "−" ++ into 7 a a.text
  | add a b => s!"{into 5 a a.text} + {into 6 b b.text}"
  | sub a b => s!"{into 5 a a.text} − {into 6 b b.text}"
  | mul a b => s!"{into 6 a a.text}·{into 7 b b.text}"
  | div a b => s!"{into 6 a a.text}/{into 7 b b.text}"
  | pow a (num n 0) => into 9 a a.text ++ raised n
  | pow a b => s!"{into 9 a a.text}^{into 9 b b.text}"
  | sqrt a => s!"√({a.text})"
  | exp a => s!"exp({a.text})"
  | max a b => s!"max({several a a.text}, {b.text})"
  | min a b => s!"min({several a a.text}, {b.text})"
  | same a => s!"({a.text})"
where
  into (level : ℕ) (a : Rate) (text : String) : String := if a.level < level then s!"({text})" else text
  /-- `max a b c` is `max (max a b) c` -/
  several (a : Rate) (text : String) : String := match a with
    | max .. | min .. => ((text.drop 4).dropEnd 1).toString
    | _ => text

def Cond.text : Cond → String
  | le a b => s!"{a.text} ≤ {b.text}"
  | ge a b => s!"{a.text} ≥ {b.text}"
  | eq a b => s!"{a.text} = {b.text}"
  | ne a b => s!"{a.text} ≠ {b.text}"
  | is a b => s!"{a.text} = {b.text}"
  | isnt a b => s!"{a.text} ≠ {b.text}"
  | mem [q] s => s!"{q.text} ∈ {s}"
  | mem qs s => s!"{given (qs.map (·.text))} ∈ {s}"
  | out [q] s => s!"{q.text} ∉ {s}"
  | out qs s => s!"{given (qs.map (·.text))} ∉ {s}"
  | not c => "¬" ++ match c with | same _ | not _ => c.text | _ => s!"({c.text})"
  | and a b => s!"{part a a.text false} ∧ {part b b.text true}"
  | or a b => s!"{part a a.text true} ∨ {part b b.text true}"
  | same c => s!"({c.text})"
where
  /-- `a ∧ b ∧ c` is `and (and a b) c`; every other sign inside of a sign has parentheses -/
  part (a : Cond) (text : String) (all : Bool) : String := match a, all with
    | and .., true | or .., _ => s!"({text})"
    | _, _ => text

def Letter.text : Letter → String | I => "I" | X => "X" | Y => "Y" | Z => "Z"

def Operator.text (p : Operator) : String := "·".intercalate (p.map fun x => x.1.text ++ if x.2 = "" then "" else s!"({x.2})")

def Happens.text (h : Happens) : String :=
  let tag := if h.tag = "" then "" else s!"[{h.tag}]"
  let one := fun name (r : Rate) => s!"{name}{tag}({r.text})"
  (match h.channel with
    | .depolarize r => one "depolarize" r
    | .depolarize₂ r => one "depolarize₂" r
    | .flip r => one "flip" r
    | .wrong r => one "wrong" r
    | .uniform r => one "uniform" r
    | .choice parts others => "{" ++ list (parts.map (fun x => s!"{x.1.text} : {x.2.text}") ++
        others.toList.map fun r => s!"others : {r.text}") ++ "}" ++ tag) ++
  match h.side with | .before => " before" | .after => " after" | .there => ""

def Rule.text (r : Rule) : String :=
  (match r.spot with
    | .op names => list (names.map (·.text)) ++ given r.qubits
    | .idle names => "idle" ++ given r.qubits ++ if names = [] then "" else " during " ++ list (names.map (·.text))
    | .wait => "wait" ++ given r.qubits
    | .mark x => s!"at {x}" ++ given r.qubits) ++
  (match r.cond with | some c => s!" if {c.text}" | none => "") ++ " ↦ " ++
  if r.happens = [] then "nothing" else list (r.happens.map (·.text))

def Promise.text : Promise → String
  | range a b => s!"{a.text} ≤ {b.text}"
  | independent => "independent"
  | «local» => "local"
  | pauli => "Pauli"
  | each e => s!"each ≤ {e.text}"
  | total e => s!"total ≤ {e.text}"
  | ideal zero => "ideal if " ++ " ∧ ".intercalate (zero.map (· ++ " = 0"))
  | assumed p => s!"assume {p.text}"

def Kinds.text : Kinds → String
  | number => "ℝ" | table => "𝒬 → ℝ" | table₂ => "𝒬 × 𝒬 → ℝ" | set => "Set 𝒬" | set₂ => "Set (𝒬 × 𝒬)" | turn => "𝒬 → 𝒬"

/-- The first line, the promises, the abbreviations and the rules. -/
def Model.text (M : Model) : List String :=
  (if M.parameters = [] then M.name else s!"{M.name} ({list (M.parameters.map fun x => s!"{" ".intercalate x.1} : {x.2.text}")})") ::
  M.promises.map (·.text) ++ M.lets.map (fun x => s!"let {x.1} ≔ {x.2.text}") ++ M.rules.map (·.text)

/-! ## Circuits -/

def qubits (groups : List (List ℕ)) (sign := " ") : String := " ".intercalate (groups.map fun qs => sign.intercalate (qs.map toString))

/-- `E` has a line for each group. -/
def Instruction.text (groups : List (List ℕ)) : Instruction → List String
  | X_ERROR p => [s!"X_ERROR({p.text}) {qubits groups}"]
  | Y_ERROR p => [s!"Y_ERROR({p.text}) {qubits groups}"]
  | Z_ERROR p => [s!"Z_ERROR({p.text}) {qubits groups}"]
  | DEPOLARIZE1 p => [s!"DEPOLARIZE1({p.text}) {qubits groups}"]
  | DEPOLARIZE2 p => [s!"DEPOLARIZE2({p.text}) {qubits groups}"]
  | PAULI_CHANNEL_1 ps => [s!"PAULI_CHANNEL_1({list (ps.map (·.text))}) {qubits groups}"]
  | PAULI_CHANNEL_2 ps => [s!"PAULI_CHANNEL_2({list (ps.map (·.text))}) {qubits groups}"]
  | E word p => groups.map fun qs => s!"E({p.text}) {" ".intercalate ((word.zip qs).map fun x => x.1.text ++ toString x.2)}"

/-- `MRX` as `MX` and `RX`. -/
def Gate.parts (g : Gate) : String × String := ("M" ++ (g.text.drop 2).toString, (g.text.drop 1).toString)

/-- A note has no text here.  Of `MPP X0*Z1` only the qubits are there. -/
def Noisy.text : Noisy → List String
  | .line (.op g groups ideal) =>
      [g.text ++ (if ideal then "[ideal] " else " ") ++ qubits groups (if g ∈ [.MPP, .SPP, .SPP_DAG] then "*" else " ")]
  | .line .tick => ["TICK"]
  | .line (.mark x groups) => [(if groups.any (·.length = 2) then "II_ERROR[" else "I_ERROR[") ++ x ++ "] " ++ qubits groups]
  | .line .note => []
  | .noise what groups => what.text groups
  | .reads p g groups inside =>
      let wrong := match p with | some p => s!"({p.text})" | none => ""
      if inside = [] then [s!"{g.text}{wrong} {qubits groups (if g = .MPP then "*" else " ")}"]
      else s!"{g.parts.1}{wrong} {qubits groups}" :: inside.flatMap (fun x => x.1.text x.2) ++ [s!"{g.parts.2} {qubits groups}"]

/-! ## Examples -/
section
open Rate
#guard (add (add (name "a") (name "b")) (sub (name "c") (num 5 0))).text = "a + b + (c − 5)"
#guard (add (same (add (name "a") (name "b"))) (mul (name "c") (num 35 3))).text = "(a + b) + c·0.035"
#guard (mul (div (num 3 0) (num 4 0)) (sub (num 1 0) (exp (div (neg (num 600 0)) (name "T"))))).text = "3/4·(1 − exp(−600/T))"
#guard (pow (mul (name "p") (name "q")) (num 12 0)).text = "(p·q)¹²"
#guard (pow (pow (name "p") (num 2 0)) (neg (num 1 0))).text = "(p²)^(−1)"
#guard (max (max (name "p") (name "q")) (num 0 1)).text = "max(p, q, 0.0)"
#guard (Cond.and (.and (.is (.name "q") (.num 3)) (.or (.mem [.name "a", .name "b"] "near") (.le (name "p") (num 1 1)))) (.not (.is (.name "a") (.name "b")))).text
  = "q = 3 ∧ ((a, b) ∈ near ∨ p ≤ 0.1) ∧ ¬(a = b)"
#guard (Rule.mk (.op [.all .gate₂]) ["a", "b"] (some (.out [.name "a"] "data")) [⟨.choice [([(.Z, "a"), (.X, "b")], name "p")] (some (num 1 2)), .after, "x y"⟩,
  ⟨.flip (name "p"), .before, ""⟩]).text = "gate₂(a, b) if a ∉ data ↦ {Z(a)·X(b) : p, others : 0.01}[x y] after, flip(p) before"
#guard [Gate.H, .CX, .SQRT_XX_DAG, .MPP].map Gate.text = ["H", "CX", "SQRT_XX_DAG", "MPP"]
#guard (Noisy.reads (some (name "q")) .MRX [[0], [1]] [(.E [.X, .Z] (name "p"), [[0, 1], [2, 3]]), (.PAULI_CHANNEL_1 [num 0 0, name "p", num 1 1], [[0]])]).text
  = ["MX(q) 0 1", "E(p) X0 Z1", "E(p) X2 Z3", "PAULI_CHANNEL_1(0, p, 0.1) 0", "RX 0 1"]
#guard [Noisy.line (.op .MPP [[0, 1], [2]]), .line (.op .R [[0]] true), .line (.mark "round" [[4], [5]]), .line .note, .noise (.DEPOLARIZE2 (name "p")) [[0, 1], [2, 3]]].flatMap
  Noisy.text = ["MPP 0*1 2", "R[ideal] 0", "I_ERROR[round] 4 5", "DEPOLARIZE2(p) 0 1 2 3"]
end
end LogicalQ.Noise
