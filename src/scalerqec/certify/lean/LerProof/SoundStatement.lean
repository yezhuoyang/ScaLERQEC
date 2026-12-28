import LerProof.Eval
/-! # The statement and the tables talk about the same part -/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables} {F : Frame}

theorem mask_eq (l : List Nat) : mask l = flips l := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [flips, ← ih, ← Nat.one_shiftLeft]; rfl

/-! ## Weaker noise -/

/-- Weaker noise has the same mechanisms. -/
private theorem below_mem {den den' : Nat} {ms ms' : List Mech} (h : Below den' den ms' ms) :
    ∀ m' ∈ ms', ∃ m ∈ ms, m'.dets = m.dets ∧ m'.obs = m.obs ∧ m'.p * den ≤ m.p * den' := by
  induction ms' generalizing ms with
  | nil => simp
  | cons m' ms' ih =>
    cases ms with
    | nil => exact h.elim
    | cons m ms =>
      refine List.forall_mem_cons.2 ⟨⟨m, List.mem_cons_self, h.1⟩, fun k hk => ?_⟩
      obtain ⟨l, hl, e⟩ := ih h.2 k hk
      exact ⟨l, List.mem_cons_of_mem m hl, e⟩

/-- Weaker noise splits like the model. -/
private theorem below_append {den den' : Nat} {ms₁ ms₂ ms' : List Mech} (h : Below den' den ms' (ms₁ ++ ms₂)) :
    ∃ ms₁' ms₂', ms' = ms₁' ++ ms₂' ∧ Below den' den ms₁' ms₁ ∧ Below den' den ms₂' ms₂ := by
  induction ms₁ generalizing ms' with
  | nil => exact ⟨[], ms', rfl, trivial, h⟩
  | cons m ms₁ ih =>
    cases ms' with
    | nil => exact h.elim
    | cons m' ms' =>
      obtain ⟨a, b, rfl, ha, hb⟩ := ih h.2
      exact ⟨m' :: a, b, rfl, ⟨h.1, ha⟩, hb⟩

/-- A model is no noisier than itself. -/
theorem below_self {M : Dem} (h : 0 < M.den) : M.Below M := by
  have refl (den : Nat) (ms : List Mech) : Below den den ms ms := by
    induction ms with
    | nil => trivial
    | cons m ms ih => exact ⟨⟨rfl, rfl, Nat.le_refl _⟩, ih⟩
  exact ⟨h, refl _ _⟩

/-! ## One piece -/

/-- Ratios are compared by cross multiplication, as in `groupsOk`. -/
theorem le_price {p den i : Nat} (hd : 0 < den) (h : p * 2 ^ C.shape.t ≤ (C.link i).q * den) :
    (p : Rat) / den ≤ C.price i := by
  have hd : (0 : Rat) < den := Rat.natCast_pos.2 hd
  have ht : (0 : Rat) < 2 ^ C.shape.t := Rat.pow_pos (by decide)
  have h : (p : Rat) * 2 ^ C.shape.t ≤ (C.link i).q * den := by exact_mod_cast h
  have h₁ : (p : Rat) / den * (den * 2 ^ C.shape.t) = p * 2 ^ C.shape.t := by grind
  have h₂ : C.price i * (den * 2 ^ C.shape.t) = (C.link i).q * den := by rw [price]; grind
  exact Rat.le_of_mul_le_mul_right (by rwa [h₁, h₂]) (Rat.mul_pos hd ht)

/-- What `edgeOk` says about the edge `g` and link `i`. -/
structure Fits (C : Tables) (F : Frame) (g : Edge) (i : Nat) : Prop where
  weight : g.w = (C.link i).w
  dets : g.dets = C.bit (C.link i).u ^^^ C.bit (C.link i).v
  inside : g.dets &&& F.part = g.dets
  obs : g.obs = cond ((Nat.beq (C.link i).u (C.shape.n + 1) ^^ Nat.beq (C.link i).v (C.shape.n + 1))
    ^^ (C.side F.gauge (C.link i).u ^^ C.side F.gauge (C.link i).v)) 1 0

/-- What is known about mechanisms of weaker noise: they are probabilities, and their detectors can be flipped. -/
private def Known (F : Frame) (den : Nat) (m : Mech) : Prop := m.p ≤ den ∧ m.dets &&& F.reach = m.dets

/-- One step of `eat`. -/
private theorem eat_cons (D L : Nat) (k : Nat → List Mech → Bool) (m : Mech) (ms : List Mech) (c acc : Nat) :
    eat F D L k (m :: ms) c acc = cond (Nat.beq c 0) (k acc (m :: ms))
      (cond (Nat.beq (Nat.land (mask m.D) F.part) D && Nat.beq (mask m.L) L
        && Nat.beq (Nat.land (mask m.D) F.reach) (mask m.D)) (eat F D L k ms (Nat.pred c) (Nat.add acc m.p)) false) := rfl

/-- What `eat` finds: a group of mechanisms that flip the same edge.  Weaker noise has a group with a smaller total. -/
private theorem eat_sound {D L den : Nat} {k : Nat → List Mech → Bool} {c acc : Nat} {ms ms' : List Mech}
    (h : eat F D L k ms c acc = true) (weak : Below den F.den ms' ms) :
    ∃ grp rest₁ p rest, ms' = grp ++ rest₁ ∧ Below den F.den rest₁ rest ∧ k p rest = true ∧
      acc * den + (grp.map (·.p)).sum * F.den ≤ p * den ∧
      ∀ m ∈ grp, (m.dets &&& F.part = D ∧ m.obs = L) ∧ m.dets &&& F.reach = m.dets := by
  induction ms generalizing c acc ms' with
  | nil =>
    simp only [eat, Bool.cond_eq_ite] at h
    split at h
    · exact ⟨[], ms', acc, [], rfl, weak, h, by simp, by simp⟩
    · cases h
  | cons m ms ih =>
    simp only [eat_cons, Bool.cond_eq_ite, Bool.and_eq_true, Nat.beq_eq] at h
    split at h
    · exact ⟨[], ms', acc, m :: ms, rfl, weak, h, by simp, by simp⟩
    · split at h
      · rename_i hm
        cases ms' with
        | nil => exact weak.elim
        | cons m' ms' =>
          obtain ⟨⟨hd, ho, le⟩, weak⟩ := weak
          obtain ⟨grp, rest₁, p, rest, rfl, weak, hk, sum, hg⟩ := ih h weak
          rw [mask_eq, mask_eq] at hm
          refine ⟨m' :: grp, rest₁, p, rest, rfl, weak, hk, ?_, List.forall_mem_cons.2 ⟨?_, hg⟩⟩
          · simp only [Nat.add_eq, Nat.add_mul, List.map_cons, List.sum_cons] at sum ⊢; omega
          · rw [hd, ho]; exact hm
      · cases h

/-- Each member of a group is at most the total. -/
private theorem le_total {grp : List Mech} {m : Mech} (h : m ∈ grp) : m.p ≤ (grp.map (·.p)).sum := by
  induction grp with
  | nil => simp at h
  | cons k grp ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_add_right _ _
    · exact Nat.le_trans (ih h) (Nat.le_add_left _ _)

/-- What a piece says, in front of the rest of the statement. -/
private theorem piece_sound {den : Nat} (hd : 0 < F.den) (h0 : 0 < den) {j : Nat} {G G' : Graph} {counts : List Nat}
    {i : Nat} {ms ms' rest : List Mech} (h : C.pieceOk F j G counts i ms = true) (weak : Below den F.den ms' ms)
    (count : C.shape.m = j + G'.length) (fits : ∀ k (hk : k < G'.length), Fits C F G'[k] (j + k))
    {ps : List Rat} (grouped : Grouped F.part den G' rest ps) (cover : ∀ k, ps.getD k 0 ≤ C.price (j + k)) :
    (∀ m ∈ ms', Known F den m) ∧ C.shape.m = i + (G ++ G').length ∧
      (∀ k (hk : k < (G ++ G').length), Fits C F (G ++ G')[k] (i + k)) ∧
      ∃ ps, Grouped F.part den (G ++ G') (ms' ++ rest) ps ∧ ∀ k, ps.getD k 0 ≤ C.price (i + k) := by
  induction G generalizing i counts ms ms' with
  | nil =>
    cases counts <;> cases ms <;> simp only [pieceOk, Bool.false_eq_true, Nat.beq_eq] at h
    cases ms' with
    | cons => exact weak.elim
    | nil => subst h; exact ⟨by simp, count, fits, ps, grouped, cover⟩
  | cons g G ih =>
    cases counts with
    | nil => simp [pieceOk] at h
    | cons c counts =>
      simp only [pieceOk, Bool.and_eq_true] at h
      obtain ⟨edge, h⟩ := h
      obtain ⟨grp, ms₁, p, ms₀, rfl, weak, hk, sum, hg⟩ := eat_sound h weak
      simp only [Bool.and_eq_true, Nat.ble_eq] at hk
      obtain ⟨⟨small, price⟩, hk⟩ := hk
      obtain ⟨known, count, fits, ps, grouped, cover⟩ := ih hk weak
      rw [Nat.zero_mul, Nat.zero_add] at sum
      have unit : ∀ m ∈ grp, m.p ≤ den := fun m hm => Nat.le_of_mul_le_mul_right
        (Nat.le_trans (Nat.mul_le_mul_right F.den (le_total hm)) (Nat.le_trans sum
          (Nat.mul_comm den F.den ▸ Nat.mul_le_mul_right den small))) hd
      have flip : ∀ m ∈ grp, m.dets &&& F.part = g.dets ∧ m.obs = g.obs := fun m hm => by
        have := (hg m hm).1; rwa [mask_eq, mask_eq] at this
      refine ⟨List.forall_mem_append.2 ⟨fun m hm => ⟨unit m hm, (hg m hm).2⟩, known⟩,
        by rw [List.cons_append, List.length_cons, count]; omega, fun k hk => ?_, _,
        List.append_assoc grp ms₁ rest ▸ Grouped.cons flip grouped, fun k => ?_⟩
      · cases k with
        | zero =>
          simp only [edgeOk, Bool.and_eq_true, Nat.beq_eq, mask_eq] at edge
          obtain ⟨⟨⟨e₁, e₂⟩, e₃⟩, e₄⟩ := edge
          exact ⟨e₁, e₂, e₃, e₄⟩
        | succ k => exact Nat.succ_add_eq_add_succ i k ▸ fits k (Nat.lt_of_succ_lt_succ hk)
      · cases k with
        | zero =>
          refine Rat.le_trans (odds_le den h0 unit).2.2 (le_price h0 (Nat.le_of_mul_le_mul_right ?_ hd))
          have le := Nat.mul_le_mul_right den price
          have := Nat.mul_le_mul_right (2 ^ C.shape.t) sum
          simp only [Nat.mul_eq, Nat.pow_eq, Nat.add_zero, Nat.mul_right_comm _ (2 ^ C.shape.t) den,
            Nat.mul_right_comm _ F.den (2 ^ C.shape.t), Nat.mul_right_comm _ F.den den] at le this ⊢
          exact Nat.le_trans this le
        | succ k => exact Nat.succ_add_eq_add_succ i k ▸ cover k

/-! ## All pieces -/

/-- What the pieces say together, also for weaker noise. -/
private theorem pieces_sound {den : Nat} (hd : 0 < F.den) (h0 : 0 < den) {i : Nat} {G : Graph} {ms ms' : List Mech}
    (h : C.Pieces F i G ms) (weak : Below den F.den ms' ms) :
    (∀ m ∈ ms', Known F den m) ∧ C.shape.m = i + G.length ∧ (∀ k (hk : k < G.length), Fits C F G[k] (i + k)) ∧
      ∃ ps, Grouped F.part den G ms' ps ∧ ∀ k, ps.getD k 0 ≤ C.price (i + k) := by
  have none (i : Nat) : ∀ k, ([] : List Rat).getD k 0 ≤ C.price (i + k) := fun k => by
    simpa [Rat.div_def, Rat.zero_mul] using le_price (C := C) (p := 0) (i := i + k) h0 (by simp)
  induction h generalizing ms' with
  | done =>
    cases ms' with
    | cons => exact weak.elim
    | nil => exact ⟨by simp, rfl, by simp, [], .nil (by simp), none _⟩
  | outside h _ ih =>
    obtain ⟨a, b, rfl, wa, wb⟩ := below_append weak
    obtain ⟨known, count, fits, ps, grouped, -⟩ := ih wb
    cases grouped with
    | nil hb =>
      simp only [outsideOk, List.all_eq_true, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq, mask_eq] at h
      have ha : ∀ m ∈ a, Known F den m ∧ m.dets &&& F.part = 0 ∧ m.obs = 0 := fun m' hm' => by
        obtain ⟨m, hm, e, e', le⟩ := below_mem wa m' hm'
        obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h m hm
        refine ⟨⟨Nat.le_of_mul_le_mul_right (Nat.le_trans le (Nat.mul_comm den F.den ▸ Nat.mul_le_mul_right den h₁)) hd,
          e ▸ h₄⟩, e ▸ h₂, e' ▸ h₃⟩
      exact ⟨List.forall_mem_append.2 ⟨fun m hm => (ha m hm).1, known⟩, count, fits, [],
        .nil (List.forall_mem_append.2 ⟨fun m hm => (ha m hm).2, hb⟩), none _⟩
  | inside h _ ih =>
    obtain ⟨a, b, rfl, wa, wb⟩ := below_append weak
    obtain ⟨known, count, fits, ps, grouped, cover⟩ := ih wb
    obtain ⟨known', rest⟩ := piece_sound hd h0 h wa count fits grouped cover
    exact ⟨List.forall_mem_append.2 ⟨known', known⟩, rest⟩

/-- What `rising` says: the detector numbers increase along the rows. -/
private theorem rising_sound (hs : C.Sizes) (h : C.rising = true) :
    ∀ b < C.shape.n, ∀ a < b, (C.row a).det < (C.row b).det := by
  intro b hb a ha
  induction b with
  | zero => omega
  | succ b ih =>
    have step := Tree.all_get hs.rows h b (Nat.zero_le b) (by omega)
    simp only [Bool.or_eq_true, Nat.ble_eq, Nat.blt_eq] at step
    have step : (C.row b).det < (C.row (b + 1)).det := step.resolve_left (by omega)
    rcases Nat.lt_succ_iff_lt_or_eq.1 ha with e | rfl
    · exact Nat.lt_trans (ih (by omega) e) step
    · exact step

/-- The rows name the detectors of the part. -/
theorem names (hs : C.Sizes) (hr : C.rising = true) {G : Graph} (hm : C.shape.m = 0 + G.length)
    (fits : ∀ k (hk : k < G.length), Fits C F G[k] (0 + k)) :
    Names G C.net (fun a => (C.row a).det) F.gauge.testBit := by
  simp only [Nat.zero_add] at hm fits
  have beq (a b : Nat) : Nat.beq a b = (a == b) := by rw [Bool.eq_iff_iff]; simp
  have blt (a b : Nat) : Nat.blt a b = decide (a < b) := by rw [Bool.eq_iff_iff]; simp [Nat.blt_eq]
  refine ⟨hm, fun a ha b hb e => ?_, fun i hi => (fits i hi).weight.symm, fun i hi => ?_, fun i hi => ?_⟩
  · have := rising_sound hs hr b hb a; have := rising_sound hs hr a ha b; omega
  · rw [(fits i hi).dets]; simp only [bit, blt, Bool.cond_decide]; rfl
  · rw [(fits i hi).obs]; simp only [side, beq, blt, Bool.cond_eq_ite]; rfl

/-- Whatever decoder within the contract is used, it fails only where the part is bad, and the prices of the links cover
the noise on the part.  This also holds if the noise is weaker than in the model that was checked. -/
theorem statement_sound (hs : C.Sizes) {G₁ G₂ : Graph} {ms : List Mech} {forest : List Nat}
    (hF : C.frameOk F G₁ G₂ forest = true) (h : C.Pieces F 0 G₁ ms) {M : Dem} (weak : M.Below ⟨F.den, ms⟩) :
    M.Proper ∧ ∃ ps, Law ps ∧ (∀ i, ps.getD i 0 ≤ C.price i) ∧
      Pr M.probs (fun e => ∃ D, MinWeight (G₁ ++ G₂) D C.shape.κ ∧ M.Fails D e) ≤ Pr ps (C.net.Bad C.shape.κ) := by
  simp only [frameOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.beq_eq, mask_eq] at hF
  obtain ⟨⟨⟨hd, hr⟩, h₂⟩, hf⟩ := hF
  obtain ⟨h0, weak⟩ := weak
  obtain ⟨known, count, fits, ps, grouped, hq⟩ := pieces_sound hd h0 h weak
  have hp : ∀ m ∈ M.mechs, m.p ≤ M.den := fun m hm => (known m hm).1
  have reach (e : Choice) : Reaches (G₁ ++ G₂) (M.syndrome e) := by
    split at hf
    · rename_i R hR
      rw [Nat.beq_eq] at hf
      exact spread_sound (hf ▸ hR) _ (syndrome_within (fun m hm => (known m hm).2) e)
    · cases hf
  have h₁ : ∀ g ∈ G₁, g.dets &&& F.part = g.dets := fun g hg => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact (fits k hk).inside
  have law := grouped.law h0 hp
  exact ⟨⟨h0, hp⟩, ps, law, by simpa using hq, Rat.le_trans (project ⟨h0, hp⟩ ⟨h₁, h₂⟩ grouped reach _)
    (Pr_mono law (ambiguous_bad (names hs hr count fits)))⟩

end LerProof.Tables
