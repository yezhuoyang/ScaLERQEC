import LerProof.EveryLower
open LerProof

/-- For every odd distance from 3 on, every number of rounds and every decoder: at `p = 1 / 1000`. -/
theorem least (d r : Nat) (hd : 3 ≤ d) (odd : d % 2 = 1) (hr : 1 ≤ r) (D : Nat → Option Nat)
    (law : Law (List.replicate ((2 * d - 1) * r) (1 / 1000))) :
    (1 + d * (r - 1)) * choose d ((d + 1) / 2) * ((1 / 1000) ^ ((d + 1) / 2) * (1 - 1 / 1000) ^ ((2 * d - 1) * r - (d + 1) / 2)) ≤
      ((repetition (d - 1) r).experiment law).risk D ((repetition (d - 1) r).experiment law).noneOrOther :=
  (repetition_least d r ((d + 1) / 2) (by omega) (by omega) hr (by grind) (by grind) law
    (fun i hi => by rw [List.getD_eq_getElem?_getD, List.getElem?_replicate, if_pos hi]; rfl) D).sound

#print axioms least

def graph (N : Net) : List Nat := N.n :: (List.range N.m).flatMap fun i => [N.u i, N.v i]
#eval graph (repetition 2 1)
#eval graph (repetition 2 3)
#eval graph (repetition 4 1)
#eval [choose 3 2, choose 5 3, choose 11 6]
