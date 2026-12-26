import ScalerCore.Kernel

/-!
# Printing MiniC as C99

The printer is part of the trusted base (it is not verified), so it is kept small and literal: every
expression is fully parenthesised, every local starts at 0, and a loop gets its own fresh counter and
a bound evaluated once, which is exactly what `Stmt.exec` does.
-/

namespace ScalerCore.Print

open ScalerCore.MiniC

/-- How a kernel's variables and arrays are written in C. -/
structure Names (V A : Type) where
  var : V → String
  arr : A → String
  ty : A → Ty

variable {V A : Type} [DecidableEq V] [DecidableEq A]

def exp (N : Names V A) : Exp V → String
  | .lit n => s!"UINT64_C({n.toNat})"
  | .var x => N.var x
  | .bin .add a b => s!"({exp N a} + {exp N b})"
  | .bin .sub a b => s!"({exp N a} - {exp N b})"
  | .bin .mul a b => s!"({exp N a} * {exp N b})"
  | .bin .xor a b => s!"({exp N a} ^ {exp N b})"
  | .bin .and a b => s!"({exp N a} & {exp N b})"
  | .bin .or a b => s!"({exp N a} | {exp N b})"
  | .bin .shl a b => s!"({exp N a} << {exp N b})"
  | .bin .shr a b => s!"({exp N a} >> {exp N b})"
  | .bin .lt a b => s!"(uint64_t)({exp N a} < {exp N b})"

/-- Print a statement at loop depth `d`. -/
def stmt (N : Names V A) (d : Nat) : Stmt V A → String
  | .skip => ""
  | .asgn x e => s!"{pad d}{N.var x} = {exp N e};\n"
  | .load x a i => s!"{pad d}{N.var x} = {N.arr a}[{exp N i}];\n"
  | .store a i e => match N.ty a with
    | .u32 => s!"{pad d}{N.arr a}[{exp N i}] = (uint32_t){exp N e};\n"
    | .u64 => s!"{pad d}{N.arr a}[{exp N i}] = {exp N e};\n"
  | .seq p q => stmt N d p ++ stmt N d q
  | .loop i n b =>
    s!"{pad d}\{\n{pad d}  const uint64_t n{d} = {exp N n};\n" ++
    s!"{pad d}  uint64_t k{d};\n{pad d}  for (k{d} = 0; k{d} < n{d}; ++k{d}) \{\n" ++
    s!"{pad (d + 2)}{N.var i} = k{d};\n" ++ stmt N (d + 2) b ++ s!"{pad d}  }\n{pad d}}\n"
where pad (d : Nat) : String := String.ofList (List.replicate (2 * d + 2) ' ')

/-- Variables assigned or read. -/
def expVars : Exp V → List V
  | .lit _ => []
  | .var x => [x]
  | .bin _ a b => expVars a ++ expVars b

def stmtVars : Stmt V A → List V
  | .skip => []
  | .asgn x e => x :: expVars e
  | .load x _ i => x :: expVars i
  | .store _ i e => expVars i ++ expVars e
  | .seq p q => stmtVars p ++ stmtVars q
  | .loop i n b => i :: expVars n ++ stmtVars b

/-- Loop variables. -/
def stmtLoops : Stmt V A → List V
  | .seq p q => stmtLoops p ++ stmtLoops q
  | .loop i _ b => i :: stmtLoops b
  | _ => []

def stmtStores : Stmt V A → List A
  | .store a _ _ => [a]
  | .seq p q => stmtStores p ++ stmtStores q
  | .loop _ _ b => stmtStores b
  | _ => []

/-- A C function: array parameters, then scalar parameters, then the body. -/
def function (N : Names V A) (name doc : String) (arrays : List A) (scalars : List V) (body : Stmt V A) :
    String :=
  let written := stmtStores body
  let ctype (a : A) := match N.ty a with | .u32 => "uint32_t" | .u64 => "uint64_t"
  let arrayParam (a : A) :=
    s!"{if written.contains a then "" else "const "}{ctype a} *SCALER_RESTRICT {N.arr a}"
  let params := arrays.map arrayParam ++ scalars.map fun x => s!"uint64_t {N.var x}"
  let locals := ((stmtVars body).filter fun x => !scalars.contains x).eraseDups
  s!"/* {doc} */\nSCALER_FN void {name}(\n    " ++ String.intercalate ",\n    " params ++ ") {\n" ++
  s!"  uint64_t " ++ String.intercalate ", " (locals.map fun x => s!"{N.var x} = 0") ++ ";\n" ++
  stmt N 0 body ++
  String.join ((stmtLoops body).eraseDups.map fun x => s!"  (void){N.var x};\n") ++ "}\n"

end ScalerCore.Print
