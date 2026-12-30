import LerProof.EveryDecoder
open LerProof

/-- SD6 at `p = 1 / 1000`: for every odd distance from 3 on, every number of rounds and every decoder of the changes of the checks `Z`. -/
theorem least (d r : Nat) (hd : 3 ≤ d) (odd : d % 2 = 1) (hr : 1 ≤ r) (D : Nat → Option Nat) (proper : (memory d r 1 1000).Proper) :
    (1 - (1 - 2 * (choose d ((d + 1) / 2) * ((1 / 1500) ^ ((d + 1) / 2) * (1 - 1 / 1500) ^ ((d - 1) / 2)))) ^ ((r + 1) * d)) / 2 ≤
      ((memory d r 1 1000).withNoise proper).risk D ((memory d r 1 1000).withNoise proper).noneOrOther := by
  have := (memory_least d r 1 1000 ((d + 1) / 2) odd hd hr (by omega) (by decide) (by decide) D).sound
  rwa [show (2 / 3 * (((1 : Nat) : Rat) / (1000 : Nat))) = 1 / 1500 by decide +kernel, show (d + 1) / 2 - 1 = (d - 1) / 2 by omega] at this

#print axioms least
