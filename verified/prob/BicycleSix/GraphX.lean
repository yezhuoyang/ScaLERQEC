import BicycleSix.Rounds
import LogicalQ.PieceSame
/-!
# One round of the bicycle code [[72,12,6]]: the checks that are products of X

Written by `verified/prob/bicycle_noise.py`.  This is the graph of `BicycleSix/Graph.lean` with other names (`same`), so the numbers of its search are also those of this graph (`counts`).
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
set_option Elab.async false
namespace LogicalQ.Layers.BicycleX
open Finset
/-- What each of the 72 errors of one round flips: 12 logical operators, and then 36 checks. -/
def cols : List ℕ := [0x40030a3b, 0x80021414, 0x10000300a, 0x200006160, 0x40000c600, 0x800018000, 0x1000c00118, 0x2000840490, 0x40000c0000, 0x8000180100, 0x10000300080, 0x20000600800, 0x40030000000, 0x80021000000, 0x1000030000c0, 0x200006000000, 0x40000c0004c0, 0x800018000000, 0xc00001000, 0x840002180, 0xc0004080, 0x180008000, 0x300010980, 0x600020080, 0x30000040000, 0x21000080000, 0x3000100800, 0x6000200040, 0xc000400f19, 0x18000800a46, 0xc00001000000, 0x8400020000c0, 0xc0004000828, 0x180008000873, 0x30001000066d, 0x6000200001d4, 0x41000008000, 0x82000010000, 0x104000020040, 0x208000001000, 0x4100000027a0, 0x8200000047e8, 0x40000201000, 0x80000402000, 0x100000804800, 0x200000048000, 0x400000090d69, 0x800000120476, 0x8041000, 0x10082000, 0x20104000, 0x1208000, 0x2410633, 0x482040e, 0x201040128, 0x402080128, 0x804100028, 0x48200248, 0x90400d20, 0x120800c38, 0x8041000224, 0x10082000022, 0x20104000022, 0x120800000b, 0x2410000cfd, 0x4820000cbd, 0x20104000091e, 0x40208000004a, 0x80410000000a, 0x48200000060, 0x90400000680, 0x120800000ef3]
def col (q : ℕ) : ℕ := cols.getD q 0
/-- The names of the qubits and of the checks in the other graph, and which logical operators follow from each bit there. -/
def qubits : List ℕ := [36, 41, 40, 39, 38, 37, 66, 71, 70, 69, 68, 67, 60, 65, 64, 63, 62, 61, 54, 59, 58, 57, 56, 55, 48, 53, 52, 51, 50, 49, 42, 47, 46, 45, 44, 43, 0, 5, 4, 3, 2, 1, 30, 35, 34, 33, 32, 31, 24, 29, 28, 27, 26, 25, 18, 23, 22, 21, 20, 19, 12, 17, 16, 15, 14, 13, 6, 11, 10, 9, 8, 7]
def checks : List ℕ := [0, 5, 4, 3, 2, 1, 30, 35, 34, 33, 32, 31, 24, 29, 28, 27, 26, 25, 18, 23, 22, 21, 20, 19, 12, 17, 16, 15, 14, 13, 6, 11, 10, 9, 8, 7]
def follow : List ℕ := [3192, 1704, 3824, 1587, 3085, 2063, 1797, 1542, 2112, 206, 223, 309, 1873, 999, 1587, 1563, 307, 3947, 1873, 1937, 394, 322, 2733, 4006, 2836, 2799, 128, 3024, 1481, 1874, 4079, 40, 296, 3525, 2765, 162, 1563, 284, 3458, 3495, 0, 0, 2806, 2025, 0, 0, 0, 0]
theorem same : renamed 72 12 36 Bicycle.col col (qubits.getD · 0) (checks.getD · 0) (follow.getD · 0) = true := by decide +kernel
/-- In which of 6 relations each check is. -/
def rels : List ℕ := [47, 17, 34, 11, 13, 26, 3, 29, 58, 59, 57, 38, 48, 52, 60, 44, 12, 24, 23, 53, 62, 51, 41, 6, 31, 37, 30, 39, 1, 2, 20, 40, 4, 8, 16, 32]
def rel (i : ℕ) : ℕ := rels.getD i 0
theorem graph : sparse 72 12 36 6 col = true := by decide +kernel
theorem relations : related 72 12 36 6 col rel = true := by decide +kernel
abbrev classes := Bicycle.classes
abbrev found := Bicycle.found
abbrev a := Bicycle.a
abbrev e := Bicycle.e
open Classical in
/-- **One round**: so many sets of each class at most are not made of two. -/
theorem counts : ∀ p ∈ classes.zip found, (univ.filter fun z : Bits 72 => Piece (act (lights 12 36 col)) z ∧ InClass 12 col p.1 z).card ≤ p.2 :=
  fun p h => (counts_renamed same p.1).trans (Bicycle.counts p h)
end LogicalQ.Layers.BicycleX
