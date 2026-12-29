import LogicalQ.SpectrumDigits
import LogicalQ.SpectrumRun
/-!
# The numbers of a curve, in several theorems

    digit_tables digits 118 96 20 steps1 steps2

finds the table after each part of the steps with `x = −2^20`, modulo `2^96`, in lanes of 118 bits, and makes a theorem for each part and then one for all of them, as `sum_tables` does.
-/
namespace LogicalQ.Noise.Spectrum
open Lean Elab Command Meta LerProof Curves

/-- `goB` with masks that are known already -/
private def nextB (w N B : ℕ) (x : ℕ × ℕ) : Step → StateM Masks (ℕ × ℕ)
  | .times _ gens places => do
    let part := x.2 &&& (← linesOf w x.1 gens)
    return (x.1, (x.2 ^^^ part) + cutTo w N x.1 (part * big B places))
  | p => return goB w N B p x

/-- `digit_tables name w N b steps1 steps2 …` -/
elab "digit_tables " name:ident w:num N:num b:num parts:ident+ : command => liftTermElabM do
  let (w, N, b) := (w.getNat, N.getNat, b.getNat)
  tablesOf ((← getCurrNamespace) ++ name.getId) ``runB ``LeadsB ``LeadsB.of ``LeadsB.append #[mkNatLit w, mkNatLit N, mkNatLit (2 ^ b)] (mkNatLit 1) 1 (fun p x => nextB w N (2 ^ b) x p) parts

/-! ## The smallest example

Three qubits with the checks `ZZI` and `IZZ`, and each qubit is flipped with probability p.  No check sees it if no qubit is flipped or all are: `(1 − p)³ + p³ = (1 − p)³·(1 + p³ + 3p⁴ + …)`.
-/
namespace Example
/-- What each qubit flips, and its share of p -/
def places : Shares := [[(1, 1)], [(3, 1)], [(2, 1)]]
def first : List Step := [.grow 1, .times 13421772 [[0]] [[(1, [0])]], .grow 2, .times 13421772 [[0, 1]] [[(1, [0])]]]
def second : List Step := [.next 0 0 [0], .times 13421772 [[1]] [[(1, [0])]], .drop [1], .cut]
-- The value at p = 1/10
sum_tables value 60 24 24 first second
-- The digits, from p = −2⁹
digit_tables digits 49 38 9 first second
/-- **The numbers are 1, 0, 0, 1**, and 4 is enough for all others: both ends for every `p ≤ 1/10`. -/
theorem curve {p : ℝ} (p0 : 0 ≤ p) (p1 : p ≤ 1 / 10) : (1 - p) ^ 3 * (1 + p ^ 3) ≤ likely (quiet 2) p places 0 ∧ likely (quiet 2) p places 0 ≤ (1 - p) ^ 3 * (1 + p ^ 3 + 4 * p ^ 4) := by
  have there : matched places (first ++ second) [] = true := by decide +kernel
  have counted : tally [(1, 3)] ((seen places).map (kindOf [1])) = true := by decide +kernel
  have := zeros_ends_for (T := [1, 0, 0, 1]) (K := 4) (zeros_series (D := 2) (X := 10) (kinds := [(1, 3)]) counted (by decide))
    (zeros_numbers (D := 2) (b := 9) (X := 10) (t := 24) there counted (by decide +kernel) (by decide +kernel) (by decide +kernel) digits (by decide +kernel))
    (most := 12247366 + 2 * (first ++ second).length) (den := 2 ^ 24) (by rw [Nat.cast_pow, Nat.cast_ofNat]; exact zeros_at (D := 2) (X := 10) there (by decide +kernel) value) (by decide +kernel) p0 (by norm_num; linarith)
  simp [noErrors, poly] at this
  exact ⟨by linear_combination this.1, by linear_combination this.2⟩
/-- With another number in the list, Lean refuses the digits. -/
theorem not_two_there : ∀ Y, LeadsB 49 38 512 (first ++ second) 0 1 0 Y → reads 9 2 [(1, 3)] [1, 0, 0, 2] Y = false := fun Y h => by
  obtain rfl : _ = Y := congrArg Prod.snd (digits.symm.trans h)
  decide +kernel
/-- The same with a smaller last number. -/
theorem not_less : ∀ y, Leads 60 24 (first ++ second) 0 (2 ^ 24) 0 y → covers 10 (2 ^ 24) [(1, 3)] [1, 0, 0, 1] 3 (y + 16) = false := fun y h => by
  obtain rfl : _ = y := congrArg Prod.snd (value.symm.trans h)
  decide +kernel
#print axioms curve
end Example
end LogicalQ.Noise.Spectrum
