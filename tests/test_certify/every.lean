import LerProof.EveryMatching
open LerProof

/-- For every odd distance, every number of rounds, and every decoder with the promise. -/
theorem every (d r : Nat) (odd : d % 2 = 1) (D : DecoderProof.Choice → Option Bool)
    (promise : (surface (d / 2) r).Fewest D) {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ 1 / 1000) :
    Pr ps (fun e => ∃ c, D ((surface (d / 2) r).changes e) = some c ∧
      c ≠ (surface (d / 2) r).odd e (surface (d / 2) r).near) ≤
        4 / 13 * r * d * (169 / 1000) ^ ((d + 1) / 2) / 2 ^ d := by
  have := surface_every_distance d r ((d + 1) / 2) odd (by omega) (p := 1 / 1000) (by grind) (by grind) law hps promise
  rwa [show (169 : Rat) * (1 / 1000) = 169 / 1000 by grind] at this

#print axioms every

/-- The same for the program `matching`, which keeps `2 ^ 24` words of its memory for proposals: a line of the logic, and
so a statement about how likely this end is. -/
theorem program (d : Nat) (hd : 2 ≤ d) (odd : d % 2 = 1) (small : d ≤ 363) (propose : Nat → List Nat) {ps : List Rat}
    (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ 1 / 1000) :
    ((surface (d / 2) d).experiment law).risk
      (matching (surface (d / 2) d).graph (surface (d / 2) d).n (2 ^ 24) propose) ((surface (d / 2) d).experiment law).otherAnswer ≤
        4 / 13 * d * d * (169 * (1 / 1000)) ^ ((d + 1) / 2) / 2 ^ d := by
  refine (surface_matching d d ((d + 1) / 2) (2 ^ 24) hd odd (by omega) (by grind) (by grind) law hps ?_ propose).sound
  have a : d ^ 2 ≤ 363 ^ 2 := Nat.pow_le_pow_left small 2
  have b : (3 * d ^ 2 - 1) / 2 * d ≤ 197653 * 363 := Nat.mul_le_mul (by omega) small
  have c : (d ^ 2 - 1) / 2 * (d + 1) ≤ 65884 * 364 := Nat.mul_le_mul (by omega) (by omega)
  omega

/-- `d = 365` does not fit into the memory of the program any more. -/
example : ¬ 13 * ((3 * 365 ^ 2 - 1) / 2 * 365) + 5 * ((365 ^ 2 - 1) / 2 * (365 + 1)) + 2 ^ 24 + 11 < 2 ^ 30 := by decide

#print axioms program
#print axioms repetition_matching

def graph (N : Net) : List Nat := N.n :: (List.range N.m).flatMap fun i => [N.u i, N.v i]
#eval graph (surface 1 2)
#eval graph (surface 2 3)
