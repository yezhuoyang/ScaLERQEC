import LerProof.LocalCount
import LerProof.Sound
import LerProof.SoundBackward
/-!
# Bounds from local tables, for error models and for circuits

The checks of the statement are those of `LerProof.SoundStatement` for error models and of `LerProof.SoundBackward` for
circuits.  They only look at the links and at the detectors of the nodes.
-/
namespace LerProof.LocalTables
open DecoderProof
open Tables (Frame Pieces Lines frameOk pricesOk keepOk)
variable {C : LocalTables} {near far : C.Ref}

/-- The checks of all nodes, as one statement. -/
theorem sites_of {n : Nat} (hn : C.n + 2 = n) (base : C.base.sizesOk = true) (links : C.base.linksOk = true)
    (sizes : C.sizesOk = true) (near_eq : near.a = C.n + 1) (far_eq : far.a = C.n)
    (site : All (C.Checked near far) 0 n) : C.Sites near far :=
  ⟨base, links, sizes, near_eq, far_eq, fun b hb => site.get b (Nat.zero_le b) (by omega)⟩

theorem counted_of {caps : Nat} {levels : List Level} {n : Nat} (hn : C.n + 2 = n) (sites : C.Sites near far)
    (sizes : levelsOk C near far caps levels = true) (node : All (C.Numbered near far caps levels) 0 n) :
    C.Counted near far caps levels :=
  ⟨sites, sizes, fun b hb => node.get b (Nat.zero_le b) (by omega)⟩

/-! ## Detector error models -/

section
variable {F : Frame} {G₁ G₂ : Graph} {ms : List Mech} {forest : List Nat}

/-- **Soundness for error models.**  The bound holds for the model of the statement and for all weaker noise. -/
theorem certify (h : C.Sites near far) (hF : C.base.frameOk F G₁ G₂ forest = true) (hs : C.base.Pieces F 0 G₁ ms)
    {M : Dem} (weak : M.Below ⟨F.den, ms⟩) :
    M.Proper ∧ Pr M.probs (fun e => ∃ D, MinWeight (G₁ ++ G₂) D C.base.shape.κ ∧ M.Fails D e) ≤ C.bound near := by
  obtain ⟨hM, ps, law, hq, le⟩ := Tables.statement_sound (Tables.sizes_sound h.base) hF hs weak
  exact ⟨hM, Rat.le_trans le (flips_le h law hq)⟩

/-- The obligations of minimum-weight decoding, filled by a certificate. -/
def obligations (h : C.Sites near far) (hF : C.base.frameOk F G₁ G₂ forest = true) (hs : C.base.Pieces F 0 G₁ ms)
    {hi : Rat} (hhi : C.bound near ≤ hi) :
    Obligations ⟨F.den, ms⟩ (fun D => MinWeight (G₁ ++ G₂) D C.base.shape.κ) 0 hi where
  proper := (certify h hF hs (Tables.frame_self hF)).1
  Bad := fun e => ∃ D, MinWeight (G₁ ++ G₂) D C.base.shape.κ ∧ Dem.Fails ⟨F.den, ms⟩ D e
  safe := fun D hD _ he => ⟨D, hD, he⟩
  risk := Rat.le_trans (certify h hF hs (Tables.frame_self hF)).2 hhi
  floor := fun D _ => ler_eq _ D ▸ Pr_nonneg (certify h hF hs (Tables.frame_self hF)).1.law _

theorem ler_le (h : C.Sites near far) (hF : C.base.frameOk F G₁ G₂ forest = true) (hs : C.base.Pieces F 0 G₁ ms)
    {hi : Rat} (hhi : C.bound near ≤ hi) {M : Dem} (weak : M.Below ⟨F.den, ms⟩) {D : Nat → Nat}
    (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) : ler M D ≤ hi := by
  have sound := certify h hF hs weak
  rw [ler_eq]
  exact Rat.le_trans (Pr_mono sound.1.law fun _ he => ⟨D, hD, he⟩) (Rat.le_trans sound.2 hhi)

end

/-! ## Circuits -/

section
variable {P : Backward} {F : Frame} {G₁ G₂ : Graph} {Ci Ci' : Circuit}

/-- **Soundness for circuits.**  The bound holds for the circuit and for the same circuit with weaker noise. -/
noncomputable def circuit_bound (h : C.Sites near far) (hC : P.Checked C.base F G₁ G₂ Ci) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1)
    (below : Ci'.Below r Ci) {hi : Rat} (hhi : C.bound near ≤ hi) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.base.shape.κ) 0 hi :=
  hC.obligations (Tables.sizes_sound h.base) h₀ h₁ below fun hc paid =>
    Rat.le_trans (channels_le h hc fun i => Rat.le_trans (paid i) (by
      have := Rat.mul_le_mul_of_nonneg_right h₁ (price_nonneg (C := C) i)
      rwa [Rat.one_mul] at this)) hhi

/-- **Soundness for circuits with weaker noise.**  If no fault is more than `r ≤ 1` times as likely as in the circuit of the
certificate, the bound falls by `r ^ t`, where `t` is the length of the list `levels`. -/
noncomputable def circuit_scaled {caps : Nat} {levels : List Level} (h : C.Counted near far caps levels) {t : Nat}
    (ht : levels.length = t) (hC : P.Checked C.base F G₁ G₂ Ci) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1)
    (below : Ci'.Below r Ci) {hi : Rat} (hhi : C.bound near ≤ hi) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.base.shape.κ) 0 (r ^ t * hi) :=
  hC.obligations (Tables.sizes_sound h.sites.base) h₀ h₁ below fun hc paid =>
    Rat.le_trans (h.power h₀ h₁ hc paid) (ht ▸ Rat.mul_le_mul_of_nonneg_left hhi (Rat.pow_nonneg h₀))

end

end LerProof.LocalTables
