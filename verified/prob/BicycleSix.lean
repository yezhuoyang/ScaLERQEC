import BicycleSix.Fewest
import BicycleSix.Lower
/-!
# Six rounds of the bicycle code [[72,12,6]], with flipped results

The numbers for both ends of the logical error rate: `lower_end` (`Lower.lean`) and `upper_end` (`Fewest.lean`).  They hold in each logic that has the rules of
`LogicalQ/SetRules.lean`: H-sum, H-union, H-weaken and H-groups.  `for_every_answer` and `for_fewest` are the same as sums over sets of the 648 places.
Both begin with `4464·p³`, so they are 16 % apart at p = 1/1000 and 0.8 % at p = 1/10000.
`BicycleSix/Graph.lean`, `Tree1.lean` to `Tree3.lean`, `Rounds.lean` and `Groups.lean` are written by `verified/prob/bicycle_six.py`.
-/
