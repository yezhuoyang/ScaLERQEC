import LerProof.EveryStrip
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

def graph (N : Net) : List Nat := N.n :: (List.range N.m).flatMap fun i => [N.u i, N.v i]
#eval graph (surface 1 2)
#eval graph (surface 2 3)
