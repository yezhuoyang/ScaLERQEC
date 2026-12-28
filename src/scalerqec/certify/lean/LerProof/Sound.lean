import LerProof.SoundPrices
import LerProof.SoundStatement
/-!
# Soundness of the checker

If the kernel evaluates every check to `true`, the potential of the start, read from the row of the near side, bounds the
failure probability of every decoder within the contract.
-/
namespace LerProof
open DecoderProof

/-- A property of all numbers from `lo` to `hi - 1`, assembled from its instances. -/
inductive All (p : Nat → Prop) : Nat → Nat → Prop where
  | one {i : Nat} (h : p i) : All p i (i + 1)
  | join {lo mid hi : Nat} (h₁ : All p lo mid) (h₂ : All p mid hi) : All p lo hi

theorem All.get {p : Nat → Prop} {lo hi : Nat} (h : All p lo hi) : ∀ i, lo ≤ i → i < hi → p i := by
  induction h with
  | @one k h =>
    intro i h₁ h₂
    have : i = k := by omega
    exact this ▸ h
  | @join lo mid hi _ _ ih₁ ih₂ =>
    intro i h₁ h₂
    rcases Nat.lt_or_ge i mid with h | h
    · exact ih₁ i h₁ h
    · exact ih₂ i h h₂

namespace Tables
variable {C : Tables}

/-- The bound that the tables establish. -/
def bound (C : Tables) (near : Row) : Rat := (cut C.shape.k near.x C.shape.z : Rat) / 2 ^ C.shape.s

theorem nodes_of {n : Nat} (hn : C.shape.n + 2 = n) (sizes : C.sizesOk = true) (links : C.linksOk = true)
    (node : All (fun a => C.nodeOk a = true) 0 n) (run : All (fun a => C.runPart a = true) 0 n)
    (gap : All (fun a => C.gapPart a = true) 0 n) : C.Nodes where
  sizes := sizes
  links := links
  node := fun a ha => node.get a (Nat.zero_le a) (by omega)
  run := fun a ha => run.get a (Nat.zero_le a) (by omega)
  gap := fun a ha => gap.get a (Nat.zero_le a) (by omega)

variable {F : Frame} {G₁ G₂ : Graph} {ms : List Mech} {forest : List Nat}

/-- **Soundness of the chain certificate.** -/
theorem certify (h : C.Nodes) (hF : C.frameOk F G₁ G₂ forest = true) (hs : C.Pieces F 0 G₁ ms) {M : Dem}
    (weak : M.Below ⟨F.den, ms⟩) :
    M.Proper ∧ Pr M.probs (fun e => ∃ D, MinWeight (G₁ ++ G₂) D C.shape.κ ∧ M.Fails D e)
      ≤ C.bound (C.row (C.shape.n + 1)) := by
  have sizes := sizes_sound h.sizes
  obtain ⟨hM, ps, law, hq, le⟩ := statement_sound sizes hF hs weak
  have tab := (dist_ok h).table (net_ok sizes h.links) sizes.δ_pos C.shape.κ C.gap C.gain (fun _ _ => Nat.le_refl _)
    (fun _ _ => Nat.le_refl _)
  refine ⟨hM, Rat.le_trans le (Rat.le_trans ((prices h).bound (net_ok sizes h.links) tab law hq) ?_)⟩
  simp only [pot, bound, cut_eq, Int.zero_add, Int.toNat_natCast]
  exact Rat.le_refl

/-- The model of the statement is no noisier than itself. -/
theorem frame_self (hF : C.frameOk F G₁ G₂ forest = true) : Dem.Below ⟨F.den, ms⟩ ⟨F.den, ms⟩ := by
  simp only [frameOk, Bool.and_eq_true, Nat.blt_eq] at hF
  exact below_self hF.1.1.1

/-- The obligations of minimum-weight decoding, filled by a certificate. -/
def obligations (h : C.Nodes) (hF : C.frameOk F G₁ G₂ forest = true) (hs : C.Pieces F 0 G₁ ms) {near : Row}
    (hn : C.row (C.shape.n + 1) = near) {lo hi : Rat} (hhi : C.bound near ≤ hi)
    (floor : ∀ D, MinWeight (G₁ ++ G₂) D C.shape.κ → lo ≤ ler ⟨F.den, ms⟩ D) :
    Obligations ⟨F.den, ms⟩ (fun D => MinWeight (G₁ ++ G₂) D C.shape.κ) lo hi where
  proper := (certify h hF hs (frame_self hF)).1
  Bad := fun e => ∃ D, MinWeight (G₁ ++ G₂) D C.shape.κ ∧ Dem.Fails ⟨F.den, ms⟩ D e
  safe := fun D hD _ he => ⟨D, hD, he⟩
  risk := Rat.le_trans (certify h hF hs (frame_self hF)).2 (hn ▸ hhi)
  floor := floor

/-- The upper bound, for the model of the statement and for all weaker noise. -/
theorem ler_le (h : C.Nodes) (hF : C.frameOk F G₁ G₂ forest = true) (hs : C.Pieces F 0 G₁ ms) {near : Row}
    (hn : C.row (C.shape.n + 1) = near) {hi : Rat} (hhi : C.bound near ≤ hi) {M : Dem} (weak : M.Below ⟨F.den, ms⟩)
    {D : Nat → Nat} (hD : MinWeight (G₁ ++ G₂) D C.shape.κ) : ler M D ≤ hi := by
  have sound := certify h hF hs weak
  rw [ler_eq]
  exact Rat.le_trans (Pr_mono sound.1.law fun _ he => ⟨D, hD, he⟩) (Rat.le_trans sound.2 (hn ▸ hhi))

end Tables
end LerProof
