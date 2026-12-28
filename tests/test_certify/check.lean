import LerProof.EveryCheck
open LerProof.Memory

/-- For every distance, every number of rounds, every check of the patch and every layer. -/
theorem check (d r t : Nat) (x₀ y₀ : Int) (w : CheckZ d x₀ y₀) : Follows d r x₀ y₀ t (Changes d r x₀ y₀ t) := changes_follows w

#print axioms check

/-- All errors `X` that change a check: the check with its layer, the moment and the qubit. -/
def all (d r : Nat) : List (List Int) := Id.run do
  let places := (List.range (2 * d + 1)).map fun i => Int.ofNat i - 1
  let mut out := []
  for x₀ in places do
    for y₀ in places do
      if CheckZ d x₀ y₀ then
        for t in List.range (r + 1) do
          for n in List.range (5 * r) do
            for x in places do
              for y in places do
                if Changes d r x₀ y₀ t n x y then out := [x₀, y₀, t, n, x, y] :: out
  return out
#eval all 3 1
#eval all 3 2
#eval all 5 3
