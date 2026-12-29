import LogicalQ.Counter
/-!
# Where a program counts

The text of a program has its circuit, and beside it one entry for each line: what this line adds to the counter.  `Counted.of` puts both together.  Without the counter it is
the circuit again, `Counted.of_plain`, so what is proved about the circuit is true for the program that counts.  `shown` is what people compare with the program.
-/
namespace LogicalQ
variable {n : ℕ}

/-- One entry for each line of a circuit -/
inductive Adds
  | done
  /-- This line does not count. -/
  | pass (next : Adds)
  /-- `rounds ← rounds + k` -/
  | add (k : ℕ) (next : Adds)
  /-- `if`, with the entries for its two blocks -/
  | decide (yes no next : Adds)

namespace Counted

/-- The circuit with its counter.  A line that counts does nothing else. -/
def of : Circuit n → Adds → Counted n
  | .seq a b, .pass r => .seq (.run a) (of b r)
  | .seq .skip b, .add k r => .seq (.add k) (of b r)
  | .seq (.ite e a b) c, .decide y z r => .seq (.ite e (of a y) (of b z)) (of c r)
  | c, _ => .run c

/-- Without the counter it is this circuit. -/
theorem of_plain (c : Circuit n) (a : Adds) : (of c a).plain = c := by
  fun_induction of c a <;> simp_all [plain]

/-- Several lines without the counter are one `…`. -/
def short : List String → List String
  | "…" :: "…" :: l => short ("…" :: l)
  | s :: l => s :: short l
  | [] => []

/-- What the program does to the counter `name`.  All that has nothing to do with it is `…`. -/
def shown (name : String) : Counted n → List String
  | run .skip => []
  | run _ => ["…"]
  | add k => [s!"{name} ← {name} + {k}"]
  | seq a b => short (a.shown name ++ b.shown name)
  | ite _ a b =>
    let inside := List.map ("  " ++ ·)
    "if … {" :: inside (a.shown name) ++ (if b.shown name = [] then [] else "} else {" :: inside (b.shown name)) ++ ["}"]

end Counted
end LogicalQ
