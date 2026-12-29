import LerProof.SyndromesEnds
/-!
# Lightest for one graph, nearly lightest for another

Two decoders have the same edges and other weights: `G` has the rounded weights of one of them, and `F` has finer ones.  `near_of` says how much a
lightest correction of `G` weighs more than a lightest one of `F`, at most, for all syndromes at once.  With `Near` for `F` this gives the ends of a
rate that hold for both decoders.

The kernel makes three tables of lightest weights, for `M · g`, for `M · g - f` and for `f`, with the weights `g` of `G` and `f` of `F`.  If `C` is
lightest for `G`, then `f(C) = M · g(C) - (M · g - f)(C)` is at most the first entry minus the second one.  This holds for every `M` for which no weight is negative,
and it is close if `M · g` counts more than `f`.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- The weights `M` times as large. -/
def scaled (M : Nat) (G : Graph) : Graph := G.map fun g => ⟨M * g.w, g.D, []⟩

/-- The weights `M · g - f`. -/
def blend (M : Nat) : Graph → Graph → Graph
  | g :: G, f :: F => ⟨M * g.w - f.w, g.D, []⟩ :: blend M G F
  | _, _ => []

/-- Without the observables. -/
def bare (F : Graph) : Graph := F.map fun f => ⟨f.w, f.D, []⟩

/-- The same edges, inside of `mask`, and no weight of `F` is larger than `M` times that of `G`. -/
def alike (M mask : Nat) : Graph → Graph → Bool
  | [], [] => true
  | g :: G, f :: F => g.D == f.D && Nat.ble f.w (M * g.w) && Nat.beq (Nat.land g.dets mask) g.dets && alike M mask G F
  | _, _ => false

/-- **The check** for `near_of`.  The lanes have `w` bits. -/
noncomputable def nearly (w : Nat) (sel : List Nat) (G F : Graph) (M κ : Nat) : Bool :=
  let L : Sizes := ⟨0, w, 0, 0, 0, 0⟩
  force (scope sel) fun mask => Nat.ble 43 w &&! Nat.blt κ far &&! alike M mask G F &&! Nat.blt ((scaled M G).map Edge.w).sum far &&!
    gather sel mask (scaled M G) fun A => gather sel mask (blend M G F) fun B => gather sel mask (bare F) fun E =>
    light L A 0 0 fun n x => light L B 0 0 fun m y => light L E 0 0 fun k z => Nat.beq m n &&! Nat.beq k n &&!
      force (Nat.add (Nat.add y z) (rep w κ n)) fun u => lanesLe w (Nat.pow 2 n) (rep w (Nat.pow 2 (Nat.sub w 1)) n) x u

/-! ## What it means -/

private theorem weight_sum (G : Graph) (x : Choice) : G.weight x ≤ (G.map Edge.w).sum := by
  induction G generalizing x with
  | nil => exact Nat.le_refl _
  | cons g G ih =>
    have := ih fun i => x (i + 1)
    rw [Graph.weight, List.map_cons, List.sum_cons]
    split <;> omega

private theorem scaled_same (M : Nat) (G : Graph) (x : Choice) :
    (scaled M G).weight x = M * G.weight x ∧ (scaled M G).syndrome x = G.syndrome x ∧ (scaled M G).observables x = 0 := by
  induction G generalizing x with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons g G ih =>
    obtain ⟨h₁, h₂, h₃⟩ := ih fun i => x (i + 1)
    refine ⟨?_, ?_, ?_⟩
    · show (if x 0 then M * g.w else 0) + (scaled M G).weight _ = M * ((if x 0 then g.w else 0) + _)
      rw [h₁, Nat.mul_add]; split <;> rfl
    · show (if x 0 then _ else 0) ^^^ (scaled M G).syndrome _ = (if x 0 then _ else 0) ^^^ _
      rw [h₂]; rfl
    · show (if x 0 then 0 else 0) ^^^ (scaled M G).observables _ = 0
      rw [h₃]; split <;> rfl

private theorem bare_same (F : Graph) (x : Choice) : (bare F).weight x = F.weight x ∧ (bare F).syndrome x = F.syndrome x ∧ (bare F).observables x = 0 := by
  have := scaled_same 1 F x
  have e : scaled 1 F = bare F := by simp [scaled, bare]
  rwa [e, Nat.one_mul] at this

private theorem blend_same {M mask : Nat} {G F : Graph} (h : alike M mask G F = true) (x : Choice) :
    (blend M G F).weight x + F.weight x = M * G.weight x ∧ (blend M G F).syndrome x = G.syndrome x ∧ F.syndrome x = G.syndrome x ∧
    (blend M G F).observables x = 0 ∧ G.syndrome x &&& mask = G.syndrome x := by
  induction G generalizing F x with
  | nil => cases F with
    | nil => exact ⟨rfl, rfl, rfl, rfl, Nat.zero_and _⟩
    | cons f F => exact nomatch h
  | cons g G ih => cases F with
    | nil => exact nomatch h
    | cons f F =>
      simp only [alike, Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨same, le⟩, inside⟩, h⟩ := h
      have le : f.w ≤ M * g.w := Nat.ble_eq ▸ le
      have inside : g.dets &&& mask = g.dets := Nat.eq_of_beq_eq_true inside
      have dets : f.dets = g.dets := by rw [Edge.dets, Edge.dets, same]
      obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := ih h fun i => x (i + 1)
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · show (if x 0 then M * g.w - f.w else 0) + (blend M G F).weight _ + ((if x 0 then f.w else 0) + Graph.weight F _) = M * ((if x 0 then g.w else 0) + _)
        rw [Nat.mul_add, ← h₁]
        split
        · omega
        · rw [Nat.mul_zero]; omega
      · show (if x 0 then _ else 0) ^^^ (blend M G F).syndrome _ = (if x 0 then _ else 0) ^^^ _
        rw [h₂]; rfl
      · show (if x 0 then f.dets else 0) ^^^ Graph.syndrome F _ = (if x 0 then g.dets else 0) ^^^ _
        rw [h₃, dets]
      · show (if x 0 then 0 else 0) ^^^ (blend M G F).observables _ = 0
        rw [h₄]; split <;> rfl
      · show ((if x 0 then g.dets else 0) ^^^ _) &&& mask = (if x 0 then g.dets else 0) ^^^ _
        rw [Nat.and_xor_distrib_right, h₅]
        split
        · rw [inside]
        · rw [Nat.zero_and]

/-- No choice of edges weighs less than its entry. -/
private theorem below {L : Sizes} {sel : List Nat} {G : Graph} {E : Kind} {n W : Nat} (h : Edges sel G E) (l : Least L E n W) {x : Choice} {s : Nat}
    (syndrome : G.syndrome x = s) (zero : G.observables x = 0) : look sel s 0 < 2 ^ n ∧ lane L.w W (look sel s 0) ≤ G.weight x := by
  obtain ⟨w₁, w₂, part, weight, -⟩ := h.split x
  rw [glance, syndrome, zero] at part
  have := l.under part
  exact ⟨this.1, by omega⟩

/-- **A lightest correction of `G` is nearly one of `F`**: it weighs at most `κ` more, for every syndrome. -/
theorem near_of {w M κ : Nat} {sel : List Nat} {G F : Graph} (h : nearly w sel G F M κ = true) : ∀ s x, G.Best s x 0 → F.Best s x κ := by
  intro s x best
  simp only [nearly] at h
  rw [force_true] at h
  obtain ⟨wide, h⟩ := if_true'.1 h
  have wide : 43 ≤ w := Nat.ble_eq ▸ wide
  obtain ⟨tolerance, h⟩ := if_true'.1 h
  have tolerance : κ < far := Nat.blt_eq ▸ tolerance
  obtain ⟨alike, h⟩ := if_true'.1 h
  obtain ⟨small, h⟩ := if_true'.1 h
  have small : ((scaled M G).map Edge.w).sum < far := Nat.blt_eq ▸ small
  obtain ⟨A, hA, h⟩ := gather_sound sel _ h
  obtain ⟨B, hB, h⟩ := gather_sound sel _ h
  obtain ⟨E, hE, h⟩ := gather_sound sel _ h
  obtain ⟨n, a, lA, h⟩ := light_sound wide A least_start h
  obtain ⟨m, b, lB, h⟩ := light_sound wide B least_start h
  obtain ⟨k, e, lE, h⟩ := light_sound wide E least_start h
  rw [List.append_nil] at lA lB lE
  obtain ⟨same, h⟩ := if_true'.1 h
  obtain rfl : m = n := Nat.eq_of_beq_eq_true same
  obtain ⟨same, h⟩ := if_true'.1 h
  obtain rfl : k = m := Nat.eq_of_beq_eq_true same
  rw [force_true] at h
  have hw : 0 < w := by omega
  have f₀ : far = 1099511627776 := rfl
  have half : 4 * far ≤ 2 ^ (w - 1) := Nat.le_trans (by decide : 4 * far ≤ 2 ^ 42) (Nat.pow_le_pow_right (by decide) (by omega))
  have whole : 2 ^ (w - 1) < 2 ^ w := Nat.pow_lt_pow_right (by decide) (by omega)
  have hK : Packs w (2 ^ k) (rep w κ k) fun _ => κ := rep_eq .. ▸ Packs.const (by omega)
  have sum := ((packs_self (w := w) lB.lt).add (packs_self lE.lt) fun j _ => by
    have := lB.most j; have := lE.most j; show lane w b j + lane w e j < _; dsimp only at *; omega).add hK fun j _ => by
      have := lB.most j; have := lE.most j; show lane w b j + lane w e j + κ < _; dsimp only at *; omega
  rw [rep_eq] at h
  have le := Packs.le_of_cmp hw (packs_self (w := w) lA.lt) sum h
  -- the entry of the syndrome in the three tables
  obtain ⟨hx, blended, -, zero, inside⟩ := blend_same alike x
  obtain ⟨scale, scale', scale₀⟩ := scaled_same M G x
  obtain ⟨hv, over⟩ := below hA lA (scale'.trans best.1) scale₀
  have under : M * G.weight x ≤ lane w a (look sel s 0) := by
    rcases Nat.lt_or_ge (lane w a (look sel s 0)) far with less | large
    · obtain ⟨w₁, w₂, -, none, swap⟩ := hA.split fun _ => false
      have nothing (G : Graph) : G.weight (fun _ => false) = 0 ∧ G.syndrome (fun _ => false) = 0 := by
        induction G with
        | nil => exact ⟨rfl, rfl⟩
        | cons g G ih => exact ⟨by rw [Graph.weight, ih.1]; rfl, by rw [Graph.syndrome, ih.2]; simp⟩
      rw [(nothing _).1] at none
      obtain ⟨y, inner, glance, weight⟩ := swap _ _ (lA.attained hv less)
      obtain ⟨y₁, y₂, y₃⟩ := scaled_same M G y
      rw [(nothing _).2, Nat.xor_zero, y₂] at inner
      rw [Syndromes.glance, y₂, y₃] at glance
      have syndrome : G.syndrome y = s := by
        refine same_of_look (sel := sel) (l := 0) (o := 0) ?_ (by rw [glance])
        rw [Nat.and_xor_distrib_right, inner, ← best.1, inside]
      have := Nat.mul_le_mul_left M (best.2 y syndrome)
      rw [y₁] at weight; rw [Nat.add_zero] at this
      show _ ≤ lane w a _
      dsimp only at weight ⊢; omega
    · have := weight_sum (scaled M G) x
      dsimp only at over; omega
  refine ⟨(blend_same alike x).2.2.1.trans best.1, fun y hy => ?_⟩
  obtain ⟨-, over'⟩ := below hB lB (blended.trans best.1) zero
  obtain ⟨f₁, f₂, f₃⟩ := bare_same F y
  obtain ⟨-, over''⟩ := below hE lE (f₂.trans hy) f₃
  have := le _ hv
  rw [f₁] at over''
  dsimp only at over' over'' this; omega

end LerProof.Syndromes
