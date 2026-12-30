import LogicalQ.SpectrumCurve
/-!
# The numbers of a curve, if the tables are very long

    wide_digit_tables digits 465 344 55 steps1 steps2

is `digit_tables` for tables with more than 2²⁵ bits.  Such a table is cut into two halves with the number `2 ^ e − 1`, and here `e` is more than 2²⁴.  The kernel has a quick way for
`2 ^ e` only up to there; for a larger `e` it goes down one by one, and stops with "deep recursion".  A shift has no such limit, so here the number is `(1 <<< e) − 1`.
-/
namespace LogicalQ.Noise.Spectrum
open Lean Elab Command Meta LerProof Curves

/-- `runB`, where a table is cut with a shift -/
noncomputable def runW (w N B : ℕ) (l : List Step) : ℕ → ℕ → (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun n A K => K n A) (fun p _ ih n A K => Step.rec (motive := fun _ => Bool)
    (fun _ gens places => force (lines w n gens) fun M => force (Nat.land A M) fun a => force (Nat.mul a (big B places)) fun b => force (Nat.add (Nat.xor A a) (cutTo w N n b)) fun A => ih n A K)
    (fun j _ _ => force (Nat.add A (Vec.flip w n j A)) fun A => force (cutTo w N n A) fun A => ih n A K)
    (fun _ => force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => ih n A K)
    (fun _ => force (Nat.sub n 1) fun n => force (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n)))) fun A => force (cutTo w N n A) fun A => ih n A K)
    (force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.shiftLeft 1 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => ih n A K) p) l

theorem runW_eq (w N B : ℕ) (K : ℕ → ℕ → Bool) : ∀ (l : List Step) (n A : ℕ), runW w N B l n A K = runB w N B l n A K
  | [], _, _ => rfl
  | p :: l, n, A => by
    have ih : (fun n A => runW w N B l n A K) = fun n A => runB w N B l n A K := funext fun n => funext (runW_eq w N B K l n)
    have one (e : ℕ) : Nat.shiftLeft 1 e = Nat.pow 2 e := Nat.one_shiftLeft e
    cases p with
    | cut =>
      show (force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.shiftLeft 1 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => (fun n A => runW w N B l n A K) n A) = _
      rw [ih]
      simp only [one]
      rfl
    | times c gens places =>
      show (force (lines w n gens) fun M => force (Nat.land A M) fun a => force (Nat.mul a (big B places)) fun b => force (Nat.add (Nat.xor A a) (cutTo w N n b)) fun A => (fun n A => runW w N B l n A K) n A) = _
      rw [ih]; rfl
    | next j a φ =>
      show (force (Nat.add A (Vec.flip w n j A)) fun A => force (cutTo w N n A) fun A => (fun n A => runW w N B l n A K) n A) = _
      rw [ih]; rfl
    | grow a =>
      show (force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => (fun n A => runW w N B l n A K) n A) = _
      rw [ih]; rfl
    | drop φ =>
      show (force (Nat.sub n 1) fun n => force (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n)))) fun A => force (cutTo w N n A) fun A => (fun n A => runW w N B l n A K) n A) = _
      rw [ih]; rfl

theorem LeadsB.of_wide {w N B : ℕ} {l : List Step} {n A n' A' : ℕ} (h : runW w N B l n A (fun m b => Nat.beq m n' && Nat.beq b A') = true) : LeadsB w N B l n A n' A' :=
  .of (runW_eq w N B _ l n A ▸ h)

/-- `goB` with masks that are known already -/
private def nextB (w N B : ℕ) (x : ℕ × ℕ) : Step → StateM Masks (ℕ × ℕ)
  | .times _ gens places => do
    let part := x.2 &&& (← linesOf w x.1 gens)
    return (x.1, (x.2 ^^^ part) + cutTo w N x.1 (part * big B places))
  | p => return goB w N B p x

/-- `wide_digit_tables name w N b steps1 steps2 …` -/
elab "wide_digit_tables " name:ident w:num N:num b:num parts:ident+ : command => liftTermElabM do
  let (w, N, b) := (w.getNat, N.getNat, b.getNat)
  tablesOf ((← getCurrNamespace) ++ name.getId) ``runW ``LeadsB ``LeadsB.of_wide ``LeadsB.append #[mkNatLit w, mkNatLit N, mkNatLit (2 ^ b)] (mkNatLit 1) 1 (fun p x => nextB w N (2 ^ b) x p) parts

namespace Example
/-! The example of `SpectrumCurve`, with the same tables -/
wide_digit_tables wide 49 38 9 first second
theorem same : wide.table1 = digits.table1 := by decide +kernel
/-- The largest power for that the kernel has a quick way, and a shift that is longer -/
theorem power : Nat.beq (Nat.mod (Nat.pow 2 (2 ^ 24)) 3) 1 = true := by decide +kernel
theorem shift : Nat.beq (Nat.mod (Nat.shiftLeft 1 (2 ^ 25)) 3) 1 = true := by decide +kernel
#print axioms wide
end Example
end LogicalQ.Noise.Spectrum
