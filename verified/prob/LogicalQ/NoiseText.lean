import LogicalQ.NoiseStim
import LogicalQ.NoiseShort
import LogicalQ.NoiseWrong
/-!
# The text of a noise model, of its table, and of a circuit with noise

`Model.text` prints a model as people write it, `Model.tableText` its table, and `Noisy.text` a line of a circuit as Stim writes it.  Lean compares
this with the text, so nobody has to trust the program that wrote the model for Lean, but this page.  It has to be read.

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
    | .wrong r => one "flip_result" r
    | .uniform r => one "uniform" r
    | .choice parts others => "{" ++ list (words parts others) ++ "}" ++ tag
    | .erase r [] none => one "erase" r
    | .erase r parts others => "{" ++ list (s!"erased : {r.text}" :: words parts others) ++ "}" ++ tag) ++
  match h.side with | .before => " before" | .after => " after" | .there => ""
where
  words (parts : List (Operator × Rate)) (others : Option Rate) : List String :=
    parts.map (fun x => s!"{x.1.text} : {x.2.text}") ++ others.toList.map fun r => s!"others : {r.text}"

/-- What stands before the arrow. -/
def Rule.left (r : Rule) : String :=
  (match r.spot with
    | .op names => list (names.map (·.text)) ++ given r.qubits
    | .idle names => "idle" ++ given r.qubits ++ if names = [] then "" else " during " ++ list (names.map (·.text))
    | .wait => "wait" ++ given r.qubits
    | .mark x => s!"at {x}" ++ given r.qubits) ++
  match r.cond with | some c => s!" if {c.text}" | none => ""

def Rule.text (r : Rule) : String := r.left ++ " ↦ " ++ if r.happens = [] then "nothing" else list (r.happens.map (·.text))

def Promise.text : Promise → String
  | range a b => s!"{a.text} ≤ {b.text}"
  | independent => "independent"
  | «local» => "local"
  | pauli => "Pauli"
  | each e => s!"each ≤ {e.text}"
  | unreported e => s!"unreported ≤ {e.text}"
  | total e => s!"total ≤ {e.text}"
  | ideal zero => "ideal if " ++ " ∧ ".intercalate (zero.map (· ++ " = 0"))
  | assumed p => s!"assume {p.text}"

def Kinds.text : Kinds → String
  | number => "ℝ" | table => "𝒬 → ℝ" | table₂ => "𝒬 × 𝒬 → ℝ" | set => "Set 𝒬" | set₂ => "Set (𝒬 × 𝒬)" | turn => "𝒬 → 𝒬"

/-- The first line, the promises, the abbreviations and the rules. -/
def Model.text (M : Model) : List String :=
  (if M.parameters = [] then M.name else s!"{M.name} ({list (M.parameters.map fun x => s!"{" ".intercalate x.1} : {x.2.text}")})") ::
  M.promises.map (·.text) ++ M.lets.map (fun x => s!"let {x.1} ≔ {x.2.text}") ++ M.rules.map (·.text)

/-! ## The table -/

def Row.title (r : Row) : String :=
  " and ".intercalate (r.rules.map (·.1.left)) ++ match r.half with | .whole => "" | .measure => " (measurement)" | .reset => " (reset)"

/-- Is a title only a list of names, such as `RX` or `gate₁, idle`? -/
def simple (title : String) : Bool := ["(", " if ", " on ", " and ", " during "].all fun w => (title.splitOn w).length = 1

/-- The number of qubits is there if it matters.  Places without a rule are not there: nothing happens.  Rows with the same number are one
if their titles are only names.  If a number has a short form, this comes first (`Model.ShortRight` says that it is right). -/
def tableText (table : List Row) (short : List (Rate × Rate) := []) : List (String × String) :=
  let rows := (table.filter (·.rules ≠ [])).map fun r => (r, r.title, r.some)
  let named := (rows.map fun (r, title, p) =>
    if rows.all fun x => x.2.1 ≠ title || x.2.2 = p then (title, p)
    else (title ++ if r.more then " on w qubits" else if r.size = 1 then " on 1 qubit" else s!" on {r.size} qubits", p)).eraseDups
  let alike := fun x : String × Rate => if simple x.1 then named.filter fun y => simple y.1 && y.2 = x.2 else [x]
  (named.map fun x => ((alike x).map (·.1), x.2)).eraseDups.map fun (titles, p) => (", ".intercalate titles, match short.lookup p with
    | some s => s!"{s.text}   (= {p.text})"
    | none => p.text)

/-! ## An example against a promise -/

/-- What is wrong in a circuit with these values: the promise, the probability that it is about, at one place, and what the promise says.  Or a
number that is no probability: how it is written, its value, and the largest one that is allowed. -/
def Model.findings (M : Model) (E : Exact) (resting : List ℕ) (c : List Line) : List (String × ℚ × ℚ) := match M.exact E with
  | none => []
  | some W => (sites resting c).flatMap fun s => match M.siteExact W s with
    | none => []
    | some ds =>
      let hits := ds.map (·.hit s.qubits.length)
      hits.flatMap (fun h => (h.sum :: h.rates).filterMap fun r => match r.exact (W.bind h.names s.qubits) with
        | some x => if x < 0 || 1 < x || (h.most.1 / h.most.2 : ℚ) < x then some (r.text, x, (h.most.1 / h.most.2 : ℚ)) else none
        | none => none) ++
      match anyExact W s.qubits hits with
      | none => []
      | some x => M.promises.filterMap fun p : Promise => match p with
        | .each e => match e.exact (E.let_ "w" s.qubits.length) with
          | some y => if y < x then some ((Promise.each e).text, x, y) else none
          | none => none
        | .ideal zero => if zero.all (fun y => E.number y = 0) && x ≠ 0 then some ((Promise.ideal zero).text, x, 0) else none
        | .unreported e => match e.exact (E.let_ "w" s.qubits.length), silentExact W s.qubits hits with
          | some y, some x => if y < x then some ((Promise.unreported e).text, x, y) else none
          | _, _ => none
        | _ => none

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
  | .uniform p g groups => [s!"{g.text}[uniform({p.text})] {qubits groups (if g = .MPP then "*" else " ")}"]
  | .erase p parts others groups heralds =>
      let size := (groups.map (·.length)).foldl max 1
      let rest := parts.map (fun x => s!"{"".intercalate (x.1.map (·.text))} : {x.2.text}") ++ others.toList.map fun r => s!"others : {r.text}"
      s!"HERALDED_ERASE{if size = 1 && rest = [] then "" else toString size}{if rest = [] then "" else s!"[{list rest}]"}({p.text}) {qubits groups}" ::
        heralds.map fun k => s!"DETECTOR[herald] rec[-{groups.length - k}]"

def Part.text (p : Part) : List String :=
  let own := p.lines.flatMap (·.text)
  if p.times = 1 then own else ("REPEAT " ++ toString p.times ++ " {") :: own.map ("    " ++ ·) ++ ["}"]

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
#guard tableText (Model.table ⟨"A", [], [], [], [
    ⟨.op [.all .gate₂], [], none, [⟨.depolarize₂ (name "p"), .after, ""⟩]⟩,
    ⟨.op [.only .MRX], [], none, [⟨.flip (name "p"), .before, ""⟩, ⟨.depolarize (name "q"), .after, ""⟩]⟩,
    ⟨.op [.all .measure, .all .joint], [], none, [⟨.depolarize (name "p"), .after, ""⟩, ⟨.wrong (name "q"), .there, ""⟩]⟩,
    ⟨.idle [], [], none, [⟨.choice [([(.X, "")], name "p"), ([(.Y, "")], name "q")] (some (num 1 1)), .there, ""⟩]⟩,
    ⟨.wait, [], none, [⟨.depolarize (name "q"), .there, ""⟩]⟩]⟩) [(name "q", mul (num 2 0) (div (name "q") (num 2 0)))] =
  [("gate₂", "p"), ("MRX (measurement)", "p"), ("MRX (reset)", "2·(q/2)   (= q)"), ("measure, joint on 1 qubit", "1 − (1 − p)·(1 − q)"),
    ("measure, joint on 2 qubits", "1 − (1 − p)²·(1 − q)"), ("measure, joint on w qubits", "1 − (1 − p)^w·(1 − q)"),
    ("idle", "p + q + 0.1"), ("idle and wait", "1 − (1 − (p + q + 0.1))·(1 − q)"), ("wait", "2·(q/2)   (= q)")]
#guard tableText (Model.table ⟨"A", [], [], [], [⟨.op [.only .RX], [], none, [⟨.flip (name "p"), .after, ""⟩]⟩, ⟨.op [.all .reset, .all .gate₁], [], none, []⟩,
    ⟨.op [.all .measure], ["q"], none, []⟩, ⟨.idle [], [], none, [⟨.choice [([(.X, "")], name "p")] none, .there, ""⟩]⟩, ⟨.mark "round", [], none, []⟩]⟩) =
  [("RX, idle", "p"), ("reset, gate₁, at round", "0"), ("measure(q)", "0")]
#guard [Gate.H, .CX, .SQRT_XX_DAG, .MPP].map Gate.text = ["H", "CX", "SQRT_XX_DAG", "MPP"]
#guard (Noisy.reads (some (name "q")) .MRX [[0], [1]] [(.E [.X, .Z] (name "p"), [[0, 1], [2, 3]]), (.PAULI_CHANNEL_1 [num 0 0, name "p", num 1 1], [[0]])]).text
  = ["MX(q) 0 1", "E(p) X0 Z1", "E(p) X2 Z3", "PAULI_CHANNEL_1(0, p, 0.1) 0", "RX 0 1"]
#guard [Noisy.uniform (name "p") .MPP [[0, 1], [2]], .uniform (num 1 1) .MXX [[0, 1]]].flatMap Noisy.text = ["MPP[uniform(p)] 0*1 2", "MXX[uniform(0.1)] 0 1"]
#guard (Noisy.erase (name "p") [] none [[3], [4]] [0, 1]).text = ["HERALDED_ERASE(p) 3 4", "DETECTOR[herald] rec[-2]", "DETECTOR[herald] rec[-1]"]
#guard (Noisy.erase (name "p") [([.Z, .I], name "q")] (some (num 1 2)) [[3, 4]] [0]).text =
  ["HERALDED_ERASE2[ZI : q, others : 0.01](p) 3 4", "DETECTOR[herald] rec[-1]"]
#guard [Channel.erase (name "p") [] none, .erase (name "p") [([(.Z, "a")], name "q")] (some (num 1 2))].map (fun c => (Happens.mk c .after "x").text) =
  ["erase[x](p) after", "{erased : p, Z(a) : q, others : 0.01}[x] after"]
#guard [Part.mk 1 [.line .tick], ⟨3, [.line (.op .R [[0]]), .line .tick]⟩].flatMap Part.text = ["TICK", "REPEAT 3 {", "    R 0", "    TICK", "}"]
#guard [Noisy.line (.op .MPP [[0, 1], [2]]), .line (.op .R [[0]] true), .line (.mark "round" [[4], [5]]), .line .note, .noise (.DEPOLARIZE2 (name "p")) [[0, 1], [2, 3]]].flatMap
  Noisy.text = ["MPP 0*1 2", "R[ideal] 0", "I_ERROR[round] 4 5", "DEPOLARIZE2(p) 0 1 2 3"]
end
end LogicalQ.Noise
