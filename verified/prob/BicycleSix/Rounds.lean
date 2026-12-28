import BicycleSix.Tree1
import BicycleSix.Tree2
import BicycleSix.Tree3
import LogicalQ.RoundErrors
/-!
# Six rounds of the bicycle code [[72,12,6]]: all sets that no check sees

Written by `verified/prob/bicycle_six.py`.  `counts` puts the parts of the search together, and `six_rounds` is the sum over all smallest sets of errors **and** flipped results of
six rounds.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
set_option Elab.async false
namespace LogicalQ.Layers.Bicycle
open Finset
theorem all : Portion 72 12 36 col 16 (2 ^ 96) classes (6 ^ levels.depth * 300350611456) 0 72 (pack (2 ^ 96) found) :=
  .is (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join (.join part0 part1 (by decide)) part2 (by decide)) part3 (by decide)) part4 (by decide)) part5 (by decide)) part6 (by decide)) part7 (by decide)) part8 (by decide)) part9 (by decide)) part10 (by decide)) part11 (by decide)) part12 (by decide)) part13 (by decide)) part14 (by decide)) part16 (by decide)) part18 (by decide)) part22 (by decide)) (by decide +kernel)
/-- What the checks see, and which logical operators change. -/
abbrev d := act (lights 12 36 col : Fin 72 → Bits 36)
abbrev l := act (changes 12 col : Fin 72 → Bits 12)
open Classical in
/-- **One round**: so many sets of each class at most are not made of two. -/
theorem counts : ∀ p ∈ classes.zip found, (univ.filter fun z : Bits 72 => Piece d z ∧ InClass 12 col p.1 z).card ≤ p.2 :=
  all.counts (by decide +kernel) rfl (by decide +kernel) small
/-- How many smallest unseen sets with 0, …, 16 errors and flipped results six rounds have at most. -/
def sizes : List ℕ := [0, 0, 0, 0, 0, 0, 504, 0, 5940, 26880, 1604628, 3041280, 156320616, 1508040960, 7051416816, 621625987072, 344142687864]
theorem sizes_right : ∀ N < 17, allRounds 72 6 3 a e N = sizes.getD N 0 := by decide +kernel
open Classical in
/-- **Six rounds**: the sum over all smallest sets of errors and flipped results that no check sees and that change a logical operator. -/
theorem six_rounds {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) (down : Antitone g) :
    ∑ z ∈ univ.filter (fun z : Errors 72 36 6 => SmallestAll d l z ∧ many z ≤ 16), g (many z) ≤
      ∑ N ∈ range 17, allRounds 72 6 3 a e N * g N :=
  (sum_errors pos).trans (sum_all (r := 6) (C := classes) (A := found) (δ := 6) pos down (sparse_right graph).1 (three_or_none relations) counts
    (by decide +kernel) (by decide))
end LogicalQ.Layers.Bicycle
