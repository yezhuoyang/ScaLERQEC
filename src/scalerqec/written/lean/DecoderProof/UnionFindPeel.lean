import DecoderProof.UnionFindLoops
/-!
# The last part of union-find: from leaf to leaf
-/
namespace DecoderProof.IR.Named.UnionFind
open Net
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
set_option linter.unusedSectionVars false

/-- What is true while the forest `F` loses its leaves: a part of `F` explains the bits `b` that are left of the syndrome `s`, and the edges `x`
that were taken from the forest `F₀` explain the rest. -/
structure Peeled (B : Board) [B.Good] (s : Nat → Bool) (F₀ F : Choice) (out : Nat) (word : Nat → Nat → Nat) (b x : Nat → Bool) : Prop where
  forest : B.net.Forest F
  sub : ∀ e < B.graph.length, F e = true → F₀ e = true
  degree : ∀ v ≤ B.detectors, word 7 v = B.net.degree F v
  link : ∀ v ≤ B.detectors, B.net.degree F v ≠ 0 → word 8 v = B.net.link F v
  explains : ∃ y : Choice, (∀ e < B.graph.length, y e = true → F e = true) ∧ B.net.Explains y b
  taken : ∀ v < B.detectors, (b v ^^ B.net.sees x v) = s v
  chosen : ∀ e < B.graph.length, x e = true → F₀ e = true ∧ F e = false
  answer : out = B.graph.observables x

/-- How many edges. -/
def count (B : Board) (F : Choice) : Nat := tot B.graph.length fun e => (F e).toNat

theorem count_drop {F : Choice} {e : Nat} (he : e < B.graph.length) (h : F e = true) : count B (drop F e) + 1 = count B F := by
  have := tot_one (m := B.graph.length) he (f := fun i => (F i).toNat) (g := fun i => (drop F e i).toNat) fun j hj => by simp [drop, hj.symm]
  simp only [h, drop, decide_true, Bool.not_true, Bool.and_false, Bool.toNat_false, Bool.toNat_true] at this
  exact this

/-- The number of the other end. -/
theorem xor_other {a b v w : Nat} (h : (a = v ∧ b = w) ∨ (a = w ∧ b = v)) : a ^^^ b ^^^ v = w := by
  rcases h with ⟨p, q⟩ | ⟨p, q⟩ <;> subst p <;> subst q
  · rw [Nat.xor_comm a b, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem observables_flip {x : Choice} {e : Nat} (he : e < B.graph.length) (new : x e = false) :
    B.graph.observables (fun i => x i ^^ only e i) = B.graph.observables x ^^^ B.flips e := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Board.observables_bit, Nat.testBit_xor, Board.observables_bit,
    par_put he (f := fun j => x j && (B.flips j).testBit i) fun j _ ne => by simp [only, ne.symm]]
  simp [new, only]

variable {s b b' : Nat → Bool} {F₀ F : Choice} {x x' : Nat → Bool} {out out' : Nat} {word word' : Nat → Nat → Nat}

/-- **The edge `e` of the leaf `v` leaves the forest.**  It is taken if `v` needs it. -/
theorem Peeled.step (h : Peeled B s F₀ F out word b x) {e v w : Nat} (he : e < B.graph.length) (t : F e = true) (one : B.net.degree F v = 1)
    (ends : (B.one e = v ∧ B.two e = w) ∨ (B.one e = w ∧ B.two e = v)) (hv : v < B.detectors) (hw : w ≤ B.detectors)
    (w7 : ∀ u ≤ B.detectors, word' 7 u = if u = w then word 7 w - 1 else if u = v then 0 else word 7 u)
    (w8 : ∀ u ≤ B.detectors, word' 8 u = if u = w then word 8 w ^^^ e else word 8 u)
    (bits : ∀ u < B.detectors, b' u = (b u ^^ (b v && (decide (B.one e = u) ^^ decide (B.two e = u)))))
    (xs : x' = fun i => x i ^^ (b v && only e i)) (o : out' = if b v then out ^^^ B.flips e else out) :
    Peeled B s F₀ (drop F e) out' word' b' x' := by
  have proper : B.one e ≠ B.two e := h.forest.proper he t
  have ne : v ≠ w := by rcases ends with p | p <;> rw [← p.1, ← p.2]; exact proper; exact proper.symm
  have at' (u : Nat) : (B.one e = u ∨ B.two e = u) ↔ (v = u ∨ w = u) := by
    rcases ends with p | p <;> rw [p.1, p.2]
    exact Or.comm
  have both (u : Nat) : (decide (B.one e = u) ^^ decide (B.two e = u)) = (decide (v = u) ^^ decide (w = u)) := by
    rcases ends with p | p <;> rw [p.1, p.2]
    exact Bool.xor_comm _ _
  have new : x e = false := by
    cases q : x e with
    | false => rfl
    | true => have := (h.chosen e he q).2; rw [t] at this; cases this
  have degree (u : Nat) : B.net.degree F u = B.net.degree (drop F e) u + if v = u ∨ w = u then 1 else 0 := by
    have := degree_drop (N := B.net) (v := u) he t
    rw [this]; simp only [show (B.net.one e = u ∨ B.net.two e = u) ↔ (v = u ∨ w = u) from at' u]
  have link (u : Nat) : B.net.link (drop F e) u = B.net.link F u ^^^ if v = u ∨ w = u then e else 0 := by
    have := link_drop (N := B.net) (v := u) he t
    rw [this]; simp only [show (B.net.one e = u ∨ B.net.two e = u) ↔ (v = u ∨ w = u) from at' u]
  refine ⟨h.forest.fewer fun i _ q => ?_, fun i hi q => h.sub i hi ?_, fun u hu => ?_, fun u hu some => ?_, ?_, fun u hu => ?_, fun i hi q => ?_, ?_⟩
  · exact (Bool.and_eq_true_iff.1 q).1
  · exact (Bool.and_eq_true_iff.1 q).1
  · have := degree u
    rw [w7 u hu]
    by_cases p : u = w
    · rw [if_pos p, h.degree w hw, ← p, this, if_pos (.inr p.symm)]; omega
    · by_cases q : u = v
      · rw [if_neg p, if_pos q]
        rw [q, one, if_pos (.inl rfl)] at this; rw [q]; omega
      · rw [if_neg p, if_neg q, h.degree u hu, this, if_neg fun o => o.elim (fun o => q o.symm) fun o => p o.symm]; rfl
  · have more := degree u
    rw [w8 u hu, link u]
    by_cases p : u = w
    · rw [if_pos p, if_pos (.inr p.symm), ← p, h.link u hu (by rw [more, if_pos (.inr p.symm)]; omega)]
    · by_cases q : u = v
      · rw [q, one, if_pos (.inl rfl)] at more; rw [q] at some; omega
      · have no : ¬ (v = u ∨ w = u) := fun o => o.elim (fun o => q o.symm) fun o => p o.symm
        rw [if_neg p, if_neg no, h.link u hu (by rw [more, if_neg no]; exact some), Nat.xor_zero]
  · obtain ⟨y, sub, ex⟩ := take_leaf (N := B.net) he one t ends ne hv h.explains
    exact ⟨y, sub, fun u hu => by rw [ex u hu, bits u hu, both]⟩
  · rw [xs, sees_xor, bits u hu, ← h.taken u hu]
    cases b v with
    | false => rw [show (fun i => false && only e i) = quiet from rfl, sees_none]; simp
    | true =>
      rw [show (fun i => true && only e i) = only e from by funext i; simp, sees_only he]
      show ((b u ^^ (true && (decide (B.one e = u) ^^ decide (B.two e = u)))) ^^ (_ ^^ (decide (B.one e = u) ^^ decide (B.two e = u)))) = _
      cases b u <;> cases (decide (B.one e = u) ^^ decide (B.two e = u)) <;> cases B.net.sees x u <;> rfl
  · rw [xs] at q
    by_cases p : e = i
    · subst p; exact ⟨h.sub e he t, by simp [drop]⟩
    · have : x i = true := by simpa [only, p] using q
      have := h.chosen i hi this
      exact ⟨this.1, by simp [drop, this.2]⟩
  · rw [o, xs, h.answer]
    cases b v with
    | false => simp
    | true => simp only [if_true, Bool.true_and]; exact (observables_flip he new).symm

theorem choose_right (fits : Fits B) {e v rest : Nat} (he : e < B.graph.length) (v30 : σ.var 30 = v) (v32 : σ.var 32 = e) (new : σ.bit 9 e = false)
    (enough : rest + wide B ≤ σ.turns)
    (h : ∀ τ, But choose.writes σ τ → (∀ u < B.detectors, τ.bit 0 u = (σ.bit 0 u ^^ (σ.bit 0 v && (decide (B.one e = u) ^^ decide (B.two e = u))))) →
      (τ.bit 9 = fun i => σ.bit 9 i ^^ (σ.bit 0 v && only e i)) → (τ.var 2 = if σ.bit 0 v then σ.var 2 ^^^ B.flips e else σ.var 2) → rest ≤ τ.turns → Q τ) :
    wlp B true choose Q σ := by
  suffices wlp B true choose (fun τ => (∀ u < B.detectors, τ.bit 0 u = (σ.bit 0 u ^^ (σ.bit 0 v && (decide (B.one e = u) ^^ decide (B.two e = u))))) ∧
      (τ.bit 9 = fun i => σ.bit 9 i ^^ (σ.bit 0 v && only e i)) ∧ (τ.var 2 = if σ.bit 0 v then σ.var 2 ^^^ B.flips e else σ.var 2) ∧ rest ≤ τ.turns) σ from
    wlp_mono (fun τ ⟨a, same⟩ => h τ same a.1 a.2.1 a.2.2.1 a.2.2.2) (wlp_frame this)
  unfold choose take
  straight
  simp only [v30, v32]
  cases q : σ.bit 0 v with
  | false => exact ⟨fun h => absurd rfl h, fun _ => ⟨fun u _ => by simp, by simp, by simp, by omega⟩⟩
  | true =>
    refine ⟨fun _ _ _ _ _ => ?_, fun h => nomatch h⟩
    refine toggle_right (e := e) (rest := rest) v32 enough fun τ same bits left => ⟨fun u hu => ?_, ?_, ?_, left⟩
    · rw [bits u, fits.pairs.ends hu]; simp [put]
    · rw [same.bit 9 (by decide)]
      funext i
      by_cases p : i = e
      · subst p; simp [put, only, new]
      · simp [put, only, p, Ne.symm p]
    · rw [same.var 2 (by decide)]; rfl

theorem count_pos {F : Choice} {e : Nat} (he : e < B.graph.length) (h : F e = true) : 0 < count B F := by
  have := count_drop he h; omega

theorem walk_right (fits : Fits B) {s : Nat → Bool} {F₀ : Choice} {d rest : Nat}
    (first : ∃ F, Peeled B s F₀ F (σ.var 2) σ.word (σ.bit 0) (σ.bit 9) ∧ σ.var 30 ≤ B.detectors ∧
      (σ.var 46 ≠ 0 ↔ σ.var 30 < B.detectors ∧ σ.word 7 (σ.var 30) = 1) ∧
      (∀ u < B.detectors, u ≤ d → u ≠ σ.var 30 → B.net.degree F u ≠ 1) ∧ count B F ≤ σ.var 45 ∧ σ.var 45 ≤ B.detectors ∧ rest + (wide B + 1) * count B F ≤ σ.turns)
    (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e)
    (h : ∀ τ, But walk.writes σ τ → ∀ F, Peeled B s F₀ F (τ.var 2) τ.word (τ.bit 0) (τ.bit 9) → (∀ u < B.detectors, u ≤ d → B.net.degree F u ≠ 1) →
      rest + (wide B + 1) * count B F ≤ τ.turns → Q τ) : wlp B true walk Q σ := by
  refine whiles (fun τ => ∃ F, Peeled B s F₀ F (τ.var 2) τ.word (τ.bit 0) (τ.bit 9) ∧ τ.var 30 ≤ B.detectors ∧
      (τ.var 46 ≠ 0 ↔ τ.var 30 < B.detectors ∧ τ.word 7 (τ.var 30) = 1) ∧
      (∀ u < B.detectors, u ≤ d → u ≠ τ.var 30 → B.net.degree F u ≠ 1) ∧ count B F ≤ τ.var 45 ∧ τ.var 45 ≤ B.detectors ∧ rest + (wide B + 1) * count B F ≤ τ.turns) first
    (fun τ same ⟨F, pe, inn, leaf', calm, count', most, left⟩ go => ?_) fun τ same ⟨F, pe, inn, leaf', calm, count', most, left⟩ stop => ?_
  · obtain ⟨hv, one⟩ := leaf'.1 go
    generalize v30 : τ.var 30 = v at *
    rw [pe.degree v inn] at one
    obtain ⟨he, t, at'⟩ := leaf (N := B.net) one
    have w8 := pe.link v inn (by omega)
    generalize B.net.link F v = e at *
    obtain ⟨w, hw, ends⟩ : ∃ w ≤ B.detectors, (B.one e = v ∧ B.two e = w) ∨ (B.one e = w ∧ B.two e = v) := by
      rcases at' with p | p
      · exact ⟨B.two e, good.two_le e, .inl ⟨p, rfl⟩⟩
      · exact ⟨B.one e, good.one_le e, .inr ⟨rfl, p⟩⟩
    have less := count_drop he t
    have : (wide B + 1) * count B F = (wide B + 1) * count B (drop F e) + (wide B + 1) := by rw [← less, Nat.mul_succ]
    have := fits.detectors
    have := fits.edges
    have s₁ : τ.word 1 e = B.one e := by rw [same.word 1 (by decide)]; exact (w12 e he).1
    have s₂ : τ.word 2 e = B.two e := by rw [same.word 2 (by decide)]; exact (w12 e he).2
    refine ⟨by omega, ?_⟩
    unfold cut
    straight
    simp only [v30, w8, s₁, s₂, xor_other ends]
    have ne : w ≠ v := fun p => pe.forest.proper he t (by
      show B.one e = B.two e
      rcases ends with q | q <;> rw [q.1, q.2, p])
    have some : 1 ≤ τ.word 7 w := by
      have := degree_drop (N := B.net) (v := w) he t
      rw [if_pos (ends.elim (fun p => .inr p.2) fun p => .inl p.1)] at this
      rw [pe.degree w hw]; omega
    have bound : τ.word 7 w < size := by rw [pe.degree w hw]; exact Nat.lt_of_le_of_lt degree_le ‹_›
    have new : τ.bit 9 e = false := by
      cases q : τ.bit 9 e with
      | false => rfl
      | true => have := (pe.chosen e he q).2; rw [t] at this; cases this
    rw [if_neg ne, sub_small some bound, sub_small (show 1 ≤ τ.var 45 by omega) (by omega)]
    refine ⟨by omega, inn, he, fun _ _ => ⟨hw, fun _ _ _ => ⟨hv, choose_right fits (e := e) (v := v) (rest := rest + (wide B + 1) * count B (drop F e)) he v30 rfl new
      (by show _ ≤ τ.turns - 1; omega) fun υ same' bits xs out left' => ?_⟩⟩⟩
    rw [wlp_seq, wlp_set]
    have u33 : υ.var 33 = w := (same'.var 33 (by decide)).trans rfl
    have u45 : υ.var 45 = τ.var 45 - 1 := (same'.var 45 (by decide)).trans rfl
    refine isLeaf_right (by show υ.var 33 ≤ _; omega) fun ω same'' leaf'' => ?_
    have o30 : ω.var 30 = w := (same''.var 30 (by decide)).trans u33
    have o45 : ω.var 45 = τ.var 45 - 1 := (same''.var 45 (by decide)).trans u45
    have o7 : ω.word 7 = υ.word 7 := same''.word 7 (by decide)
    have w7' : ∀ u, ω.word 7 u = if u = w then τ.word 7 w - 1 else if u = v then 0 else τ.word 7 u := fun u => by
      rw [same''.word 7 (by decide)]
      show υ.word 7 u = _
      rw [same'.word 7 (by decide)]; simp [put]
    have w8' : ∀ u, ω.word 8 u = if u = w then τ.word 8 w ^^^ e else τ.word 8 u := fun u => by
      rw [same''.word 8 (by decide)]
      show υ.word 8 u = _
      rw [same'.word 8 (by decide)]; simp [put]
    refine ⟨drop F e, pe.step he t one ends hv hw (fun u _ => w7' u) (fun u _ => w8' u) (by rw [same''.bit 0 (by decide)]; exact bits)
      (by rw [same''.bit 9 (by decide)]; exact xs) (by rw [same''.var 2 (by decide)]; exact out), by omega, ?_, fun u hu le no => ?_, by omega, by omega,
      by rw [same''.turns (by decide)]; exact left'⟩
    · rw [leaf'', o30, o7]
      show υ.var 33 < _ ∧ υ.word 7 (υ.var 33) = 1 ↔ _
      rw [u33]
    · rw [o30] at no
      have := degree_drop (N := B.net) (v := u) he t
      by_cases p : u = v
      · rw [p] at this ⊢; rw [one, if_pos (ends.elim (fun p => .inl p.1) fun p => .inr p.2)] at this; omega
      · have old := calm u hu le p
        rw [if_neg fun o => by rcases ends with q | q <;> rcases o with o | o <;> first | exact p (o.symm.trans q.1) | exact p (o.symm.trans q.2) | exact no (o.symm.trans q.1) | exact no (o.symm.trans q.2)] at this
        omega
  · refine h τ same F pe (fun u hu le one => ?_) left
    by_cases p : u = τ.var 30
    · have := leaf'.2 ⟨by omega, by rw [← p, pe.degree u (by omega)]; exact one⟩
      exact this stop
    · exact calm u hu le p one

end DecoderProof.IR.Named.UnionFind
