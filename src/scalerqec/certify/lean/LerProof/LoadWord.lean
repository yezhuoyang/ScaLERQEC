import LerProof.Load
import LerProof.Word
/-!
# Loading word programs

The command `word_decoder name "file"` reads a program, runs it on all syndromes, and has the kernel repeat the run stage
by stage.  The theorem `name.sound` says which bit table the program computes and how long it runs.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command Word

/-- One line of a program file, `op d a b c` with decimal numbers. -/
def instr (l : String) : Option Instr :=
  match (l.splitOn " ").filter (· ≠ "") with
  | op :: args => match op, (args.mapM String.toNat?).getD [] with
    | "imm", [d, c] => some (.imm d c)
    | "add", [d, a, b] => some (.add d a b)
    | "sub", [d, a, b] => some (.sub d a b)
    | "xor", [d, a, b] => some (.xor d a b)
    | "or", [d, a, b] => some (.or d a b)
    | "and", [d, a, b] => some (.and d a b)
    | "ltu", [d, a, b] => some (.ltu d a b)
    | "lt", [d, a, b] => some (.lt d a b)
    | "srl", [d, a, k] => some (.srl d a k)
    | "sra", [d, a, k] => some (.sra d a k)
    | "sel", [d, c, a, b] => some (.sel d c a b)
    | _, _ => .none
  | [] => .none

/-- The instruction as a term, its destination, and the registers it reads. -/
def Instr.parts : Instr → Expr × Nat × List Nat
  | .imm d c => (mkApp2 (mkConst ``Instr.imm) (lit d) (lit c), d, [])
  | .add d a b => (three ``Instr.add d a b, d, [a, b])
  | .sub d a b => (three ``Instr.sub d a b, d, [a, b])
  | .xor d a b => (three ``Instr.xor d a b, d, [a, b])
  | .or d a b => (three ``Instr.or d a b, d, [a, b])
  | .and d a b => (three ``Instr.and d a b, d, [a, b])
  | .ltu d a b => (three ``Instr.ltu d a b, d, [a, b])
  | .lt d a b => (three ``Instr.lt d a b, d, [a, b])
  | .srl d a k => (three ``Instr.srl d a k, d, [a])
  | .sra d a k => (three ``Instr.sra d a k, d, [a])
  | .sel d c a b => (mkAppN (mkConst ``Instr.sel) #[lit d, lit c, lit a, lit b], d, [c, a, b])
where three (c : Name) (d a b : Nat) : Expr := mkApp3 (mkConst c) (lit d) (lit a) (lit b)

/-- One instruction on tables, in compiled code. -/
def advance (L : Lanes) (r : Array Nat) (i : Instr) : Array Nat :=
  let x (j : Nat) : Nat := r[j]!
  match i with
  | .imm d c => r.set! d (L.one * c)
  | .add d a b => r.set! d (L.plus (x a) (x b))
  | .sub d a b => r.set! d (L.minus (x a) (x b))
  | .xor d a b => r.set! d (x a ^^^ x b)
  | .or d a b => r.set! d (x a ||| x b)
  | .and d a b => r.set! d (x a &&& x b)
  | .ltu d a b => r.set! d (L.less (x a) (x b))
  | .lt d a b => r.set! d (L.less (L.turn (x a)) (L.turn (x b)))
  | .srl d a k => r.set! d (L.down (x a) k)
  | .sra d a k => r.set! d (L.minus (L.down (L.turn (x a)) k) (L.one <<< (31 - k)))
  | .sel d c a b => r.set! d (L.choose (x c) (x a) (x b))

/-- Lane `x` of the result is bit `x` of `T`, read backwards: the bits of the lanes of `v`, packed. -/
partial def packed (n v : Nat) : Nat :=
  if n = 0 then v % 2 else
    let half := 33 * 2 ^ (n - 1)
    packed (n - 1) (v % 2 ^ half) + packed (n - 1) (v >>> half) <<< 2 ^ (n - 1)

def optNat : Expr := mkApp (mkConst ``Option [0]) nat

def regsExpr (r : Array (Option Expr)) : Expr :=
  treeOf optNat (r.map fun
    | some v => mkApp2 (mkConst ``Option.some [0]) nat v
    | .none => mkApp (mkConst ``Option.none [0]) nat) 0 r.size

elab "word_decoder " name:ident path:str size:num : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let lines := ((← IO.FS.readFile path.getString).splitOn "\n").toArray
  let [n, count, out] := ((lines[0]!.splitOn " ").filterMap String.toNat?) | throwError "bad header"
  let mut prog := #[]
  for l in lines.extract 1 lines.size do
    if l.trimAscii.toString ≠ "" then
      let some i := instr l.trimAscii.toString | throwErrorAt path "bad instruction {l}"
      prog := prog.push i
  let L : Lanes := ⟨rep 33 1 n⟩
  let lanes := mkConst (base ++ `lanes)
  define (base ++ `lanes) (mkConst ``Lanes) (mkApp (mkConst ``Lanes.mk) (lit L.one))
  let regs := mkConst ``Regs
  let list := mkApp (mkConst ``List [0]) (mkConst ``Instr)
  let step := size.getNat
  let stages := (prog.size + step - 1) / step
  -- registers that are read before they are written, from the end of each stage on
  let mut live : Array (Array Bool) := #[(Array.replicate count false).set! out true]
  for j in (List.range stages).reverse do
    let mut l := live.back!
    for i in (prog.extract (j * step) ((j + 1) * step)).reverse do
      let (_, d, args) := Instr.parts i
      l := l.set! d false
      for a in args do l := l.set! a true
    live := live.push l
  live := live.reverse
  let mut r := (Array.replicate count 0).set! 0 (ramp n)
  let shown (r : Array Nat) (l : Array Bool) : Expr :=
    regsExpr (r.mapIdx fun i v => if l[i]! then some (lit v) else .none)
  define (base ++ `regs0) regs (shown r live[0]!)
  let mut costs : Array Nat := #[]
  for j in [0:stages] do
    let P := (prog.extract (j * step) ((j + 1) * step))
    r := P.foldl (advance L) r
    let c := time P.toList
    costs := costs.push c
    define (item base "prog" j) list (listOf (mkConst ``Instr) (P.toList.map fun i => (Instr.parts i).1))
    define (item base "regs" (j + 1)) regs (shown r live[j + 1]!)
    evaluate (item base "stage" j) (mkAppN (mkConst ``stageOk)
      #[lanes, mkConst (item base "prog" j), mkConst (item base "regs" j), mkConst (item base "regs" (j + 1)), lit c])
  let T := packed n (r[out]! &&& L.one)
  let last := mkConst (item base "regs" stages)
  define (base ++ `table) nat (lit T)
  evaluate (base ++ `start) (mkAppN (mkConst ``startOk) #[lit n, lit count, lanes, mkConst (base ++ `regs0)])
  evaluate (base ++ `answer) (mkAppN (mkConst ``answerOk) #[lit n, lanes, last, lit out, mkConst (base ++ `table)])
  -- put the stages together
  let mut code := nil (mkConst ``Instr)
  let mut proof := mkApp2 (mkConst ``Runs.done) lanes last
  let mut total := lit 0
  for j in (List.range stages).reverse do
    let mine := mkConst (item base "prog" j)
    let cost := lit costs[j]!
    proof := mkAppN (mkConst ``Runs.more) #[lanes, mine, code, mkConst (item base "regs" j),
      mkConst (item base "regs" (j + 1)), last, cost, total, mkConst (item base "stage" j), proof]
    code := append (mkConst ``Instr) mine code
    total := mkApp2 (mkConst ``Nat.add) cost total
  define (base ++ `program) list code
  define (base ++ `out) nat (lit out)
  define (base ++ `time) nat (lit (costs.foldl (· + ·) 0))
  prove (base ++ `runs) (mkAppN (mkConst ``Runs)
    #[lanes, mkConst (base ++ `program), mkConst (base ++ `regs0), last, mkConst (base ++ `time)]) proof
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  elabCommand <| ← `(/-- What the program computes, and how long it takes. -/
    theorem $(id `sound) {sel : List Nat} (h : sel.length = $(Syntax.mkNatLit n)) :
        Word.decoder sel $(id `program) $(id `out) = Exact.look sel $(id `table) ∧
          Word.time $(id `program) = $(id `time) :=
      Word.Runs.sound $(id `start) $(id `runs) $(id `answer) h)
  logInfo m!"{prog.size} instructions in {stages} stages, time {costs.foldl (· + ·) 0}, table with {
    ((List.range (2 ^ n)).filter T.testBit).length} ones, {(← IO.monoMsNow) - start} ms"

end LerProof.Load
