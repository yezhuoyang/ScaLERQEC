import DecoderProof.Placed
/-!
# Plans that are refused

Two variables that are needed at the same time have the same register: `Cmd.need` finds it in the inner and in the outer loop, also if a value is needed only in
the next turn.  With a register for each variable the same programs are fine.
-/
namespace DecoderProof.IR.Named
namespace PlacedExample

/-- Variable `i` is in the register `r[i]`. -/
def plan (r : List Nat) : Plan := ⟨[], [], r.map .var⟩
/-- `a ← a - 1` -/
def down (a : Nat) : Cmd := .set a (.op .sub (.var a) (.num 1))
/-- `a ← b` -/
def copy (a b : Nat) : Cmd := .set a (.var b)
def fine (p : Cmd) (r : List Nat) (V : List Nat := [0]) : Bool := (p.need (plan r) [] V).isSome

/-- `while 1 { while 2 { 3 ← 0 ; 4 ← 1 ; 0 ← 3 ; 0 ← 4 ; 2 ← 2 - 1 } ; 1 ← 1 - 1 }`: in the inner loop, 3 is needed after 4 has got its value. -/
def inner : Cmd := .loop (.var 1) (.seq (.loop (.var 2) (.seq (copy 3 0) (.seq (copy 4 1) (.seq (copy 0 3) (.seq (copy 0 4) (down 2)))))) (down 1))
example : fine inner [0, 1, 2, 3, 4] = true := by decide +kernel
example : fine inner [0, 1, 2, 3, 3] = false := by decide +kernel

/-- `while 1 { while 2 { 0 ← 3 ; 4 ← 1 ; 0 ← 4 ; 2 ← 2 - 1 } ; 1 ← 1 - 1 }`: only the next turn of the inner loop needs 3. -/
def nextInner : Cmd := .loop (.var 1) (.seq (.loop (.var 2) (.seq (copy 0 3) (.seq (copy 4 1) (.seq (copy 0 4) (down 2))))) (down 1))
example : fine nextInner [0, 1, 2, 3, 4] = true := by decide +kernel
example : fine nextInner [0, 1, 2, 3, 3] = false := by decide +kernel

/-- `while 1 { 3 ← 0 ; while 2 { 4 ← 1 ; 0 ← 4 ; 2 ← 2 - 1 } ; 0 ← 3 ; 1 ← 1 - 1 }`: the outer loop needs 3 after the inner one, which changes 4. -/
def outer : Cmd := .loop (.var 1) (.seq (copy 3 0) (.seq (.loop (.var 2) (.seq (copy 4 1) (.seq (copy 0 4) (down 2)))) (.seq (copy 0 3) (down 1))))
example : fine outer [0, 1, 2, 3, 4] = true := by decide +kernel
example : fine outer [0, 1, 2, 3, 3] = false := by decide +kernel

/-- `while 1 { 0 ← 3 ; while 2 { 4 ← 1 ; 0 ← 4 ; 2 ← 2 - 1 } ; 1 ← 1 - 1 }`: only the next turn of the outer loop needs 3. -/
def nextOuter : Cmd := .loop (.var 1) (.seq (copy 0 3) (.seq (.loop (.var 2) (.seq (copy 4 1) (.seq (copy 0 4) (down 2)))) (down 1)))
example : fine nextOuter [0, 1, 2, 3, 4] = true := by decide +kernel
example : fine nextOuter [0, 1, 2, 3, 3] = false := by decide +kernel

/-- The condition of the outer loop is in the register of a variable of the inner one. -/
example : fine nextOuter [0, 4, 2, 3, 4] = false := by decide +kernel

/-- `for 7 ∈ g.near[1] { for 8 ∈ g.ends[7] { 0 ← 0 + 8 } }`, where a loop has its place and its end in two more variables: 3 and 4, 5 and 6. -/
def lists : Cmd := .each 3 4 7 true (.var 1) (.each 5 6 8 false (.var 7) (.set 0 (.op .add (.var 0) (.var 8))))
example : fine lists [0, 1, 2, 3, 4, 5, 6, 7, 8] = true := by decide +kernel
-- the place or the end of the outer loop is in a register of the inner one
example : fine lists [0, 1, 2, 3, 4, 3, 6, 7, 8] = false := by decide +kernel
example : fine lists [0, 1, 2, 3, 4, 5, 4, 7, 8] = false := by decide +kernel
example : fine lists [0, 1, 2, 3, 4, 5, 6, 7, 3] = false := by decide +kernel
-- the place and the end of the inner loop are in one register, or its variable is in that of the sum
example : fine lists [0, 1, 2, 3, 4, 5, 5, 7, 8] = false := by decide +kernel
example : fine lists [0, 1, 2, 3, 4, 5, 6, 7, 0] = false := by decide +kernel

end PlacedExample
end DecoderProof.IR.Named
