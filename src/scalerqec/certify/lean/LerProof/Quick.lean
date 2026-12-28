import LerProof.Classes
/-!
# The rows of gaps for the kernel

`Ruler.early` and `Ruler.late` in the operations that the kernel knows.  To find these behind the usual notation takes the kernel more
time than the numbers themselves.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Ruler
variable (Q : Ruler)

/-- The highest bit of each lane, and all bits of one lane. -/
def quickHigh : Nat := Nat.mul (Nat.pow 2 (Nat.sub Q.wide 1)) Q.ones
def quickFull : Nat := Nat.sub (Nat.pow 2 Q.wide) 1

/-- `Q.cmp x y`. -/
def quickCmp (x y : Nat) : Nat := Nat.shiftRight (Nat.land (Nat.sub (Nat.lor y Q.quickHigh) x) Q.quickHigh) (Nat.sub Q.wide 1)

/-- `Q.low x y`. -/
def quickLow (x y : Nat) : Nat :=
  (fun c => Nat.add (Nat.land x (Nat.mul Q.quickFull c)) (Nat.land y (Nat.mul Q.quickFull (Nat.sub Q.ones c)))) (Q.quickCmp x y)

/-- A coordinate of a place. -/
def quickPos (x i : Nat) : Nat := Nat.mod (Nat.shiftRight Q.sheet.spots (Nat.mul 16 (Nat.add (Nat.mul 3 x) i))) 65536

/-- The sideways arcs for one coordinate, from the levels and the coordinates of two places. -/
def quickSide (l l' a a' : Nat) : Nat := Nat.add (Nat.sub a a') (Nat.sub (Nat.add a' l) (Nat.add a l'))

/-- The sideways arcs between two places. -/
def quickNeed (x y : Nat) : Nat :=
  bif Nat.beq x (Nat.succ Q.sheet.n) || Nat.beq y Q.sheet.n then 0
  else bif Nat.beq x Q.sheet.n || Nat.beq y (Nat.succ Q.sheet.n) then 1000000
  else (fun l l' => Nat.add (Nat.add (Nat.mul 1000000 (Nat.sub l l')) (quickSide l l' (Q.quickPos x 1) (Q.quickPos y 1)))
    (quickSide l l' (Q.quickPos x 2) (Q.quickPos y 2))) (Q.quickPos x 0) (Q.quickPos y 0)

/-- What a gap needs beside an arc, from the need of the gap, its row at this end, the spare arcs, and the rows at both ends. -/
def quickRow (need spare x tails heads : Nat) : Nat := Nat.add (Nat.add x (Nat.mul (Nat.sub spare need) Q.ones))
  (Nat.mul 8 (Q.quickCmp (Nat.add tails heads) (Nat.add (Nat.mul need Q.ones) Q.lifts)))

noncomputable def quickTails (g : Gap) : Nat := Gap.rec (fun start back _ _ => Q.quickLow (Q.froms.get start) (Q.froms.get back)) g
noncomputable def quickHeads (g : Gap) : Nat := Gap.rec (fun _ _ stop ahead => Q.quickLow (Q.tos.get stop) (Q.tos.get ahead)) g
noncomputable def quickGap (g : Gap) : Nat := Gap.rec (fun start _ stop _ => Q.quickNeed start stop) g

/-- `Q.early g` and `Q.late g`. -/
noncomputable def quickEarly (g : Gap) : Nat := Q.quickRow (Q.quickGap g) 2 (Q.quickTails g) (Q.quickTails g) (Q.quickHeads g)
noncomputable def quickLate (g : Gap) : Nat := Q.quickRow (Q.quickGap g) 1 (Q.quickHeads g) (Q.quickTails g) (Q.quickHeads g)

/-- `Q.least g l`. -/
noncomputable def quickLeast (g : Nat × Nat → Nat) (l : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun p l r => List.rec (g p) (fun _ _ _ => Q.quickLow (g p) r) l) l

theorem quick_least (g : Nat × Nat → Nat) (l : List (Nat × Nat)) : Q.quickLeast g l = Q.least g l := rfl

theorem quick_need (x y : Nat) : Q.quickNeed x y = Q.sheet.grid.need x y := by
  have near : Q.sheet.grid.near = Q.sheet.n + 1 := rfl
  have far : Q.sheet.grid.far = Q.sheet.n := rfl
  rw [quickNeed, Grid.need, near, far]
  cases a : Nat.beq x (Nat.succ Q.sheet.n) with
  | true => rw [if_pos (Or.inl (Nat.eq_of_beq_eq_true a))]; rfl
  | false =>
    have a := Sheet.beq_false a
    cases b : Nat.beq y Q.sheet.n with
    | true => rw [if_pos (Or.inr (Nat.eq_of_beq_eq_true b))]; rfl
    | false =>
      have b := Sheet.beq_false b
      rw [if_neg (by rintro (h | h); exact a h; exact b h)]
      cases c : Nat.beq x Q.sheet.n with
      | true => rw [if_pos (Or.inl (Nat.eq_of_beq_eq_true c))]; rfl
      | false =>
        have c := Sheet.beq_false c
        cases d : Nat.beq y (Nat.succ Q.sheet.n) with
        | true => rw [if_pos (Or.inr (Nat.eq_of_beq_eq_true d))]; rfl
        | false =>
          have d := Sheet.beq_false d
          rw [if_neg (by rintro (h | h); exact c h; exact d h)]; rfl

theorem quick_early (g : Gap) : Q.quickEarly g = Q.early g := by
  rw [quickEarly, show Q.quickGap g = Q.sheet.grid.gapNeed g from Q.quick_need _ _]; rfl

theorem quick_late (g : Gap) : Q.quickLate g = Q.late g := by
  rw [quickLate, show Q.quickGap g = Q.sheet.grid.gapNeed g from Q.quick_need _ _]; rfl

end Ruler
end Grid
end LerProof
