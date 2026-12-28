import LerProof.SoundJoins
/-!
# Soundness of the backward pass

If all checks for a circuit succeed, they fill its proof obligations, and also those of every circuit with weaker noise.
The marks of the coupling are the edges of the matching graph.  What is seen of a run is what the edges that were
flipped by exclusive faults flip together.  This contains the part and the observable, so a decoder within the contract
is wrong only if these edges are bad.
-/
namespace LerProof.Backward
open DecoderProof
open Tables Track
variable {P : Backward} {C : Tables} {F : Frame} {G₁ G₂ : Graph} {Ci : Circuit}

/-- What an edge flips, in the plain form: bit `0` for the observable, bit `d + 2` for detector `d`. -/
def code (g : Edge) : Nat := g.obs ^^^ g.dets <<< 2

/-- The flipped edges flip the observable and the syndrome. -/
private theorem pick_code (G : Graph) (y : Choice) : pick (G.map code) y = G.observables y ^^^ G.syndrome y <<< 2 := by
  induction G generalizing y with
  | nil => simp [pick, Graph.syndrome, Graph.observables]
  | cons g G ih =>
    simp only [List.map_cons, pick, Graph.syndrome, Graph.observables, ih, Nat.shiftLeft_xor_distrib]
    cases y 0
    · simp
    · simp only [if_true, code]; ac_rfl

/-! ## What is followed -/

/-- The part and the observable are followed, and so are all detectors that no edge reaches. -/
private structure Keeps (P : Backward) (F : Frame) : Prop where
  observable : P.keep.testBit 0 = true
  clear : P.keep.testBit 1 = false
  size : F.part < 2 ^ P.count
  part : ∀ i, F.part.testBit i = true → P.keep.testBit (i + 2) = true ∧ F.reach.testBit i = true
  rest : ∀ i < P.count, P.keep.testBit (i + 2) = true ∨ F.reach.testBit i = true

/-- What `keepOk` says, bit by bit. -/
private theorem keep_sound (h : P.keepOk F = true) : Keeps P F := by
  simp only [keepOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at h
  obtain ⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩ := h
  have low (i : Nat) : (P.keep &&& 3).testBit i = (1).testBit i := congrArg (Nat.testBit · i) h₁
  have shift (i : Nat) : (P.keep >>> 2).testBit i = P.keep.testBit (i + 2) := by rw [Nat.testBit_shiftRight, Nat.add_comm]
  refine ⟨?_, ?_, h₂, fun i hi => ⟨shift i ▸ inside_iff.1 h₃ i hi, inside_iff.1 h₄ i hi⟩, fun i hi => ?_⟩
  · have := low 0; rw [Nat.testBit_and] at this; simpa using this
  · have := low 1; rwa [Nat.testBit_and, show Nat.testBit 3 1 = true by decide, Bool.and_true] at this
  · have : ((P.keep >>> 2 ||| F.reach) &&& (2 ^ P.count - 1)).testBit i = (2 ^ P.count - 1).testBit i :=
      congrArg (Nat.testBit · i) h₅
    rw [Nat.testBit_and, Nat.testBit_or, shift, Nat.testBit_two_pow_sub_one, decide_eq_true hi, Bool.and_true] at this
    exact Bool.or_eq_true .. ▸ this

/-- `S` and `O` are the flipped detectors and the observable, `s` and `o` are what some edges of the part flip.  If they
agree on all that is followed, then they agree on the part and on the observable, and the graph reaches all of `S`. -/
private theorem masks_sound (hK : Keeps P F) {S O s o : Nat} (hS : S < 2 ^ P.count) (hO : O < 2)
    (hs : s &&& F.part = s) (ho : o < 2) (h : (O ^^^ S <<< 2) &&& P.keep = o ^^^ s <<< 2) :
    S &&& F.part = s ∧ O = o ∧ S &&& F.reach = S := by
  have none {x : Nat} (hx : x < 2) (i : Nat) : x.testBit (i + 2) = false :=
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right Nat.two_pos (show 1 ≤ i + 2 by omega)))
  have high (i : Nat) : (S.testBit i && P.keep.testBit (i + 2)) = s.testBit i := by
    simpa [none hO, none ho] using congrArg (Nat.testBit · (i + 2)) h
  have hs := inside_iff.1 hs
  refine ⟨Nat.eq_of_testBit_eq fun i => ?_, ?_, inside_iff.2 fun i hi => ?_⟩
  · rw [Nat.testBit_and, Bool.eq_iff_iff, Bool.and_eq_true]
    refine ⟨fun ⟨a, b⟩ => ?_, fun a => ⟨?_, hs i a⟩⟩
    · rw [← high, a, (hK.part i b).1]; rfl
    · rw [← high, Bool.and_eq_true] at a; exact a.1
  · have top := hK.observable
    rw [Nat.testBit_zero, decide_eq_true_eq] at top
    have : O % 2 = 1 ↔ o % 2 = 1 := by simpa [top] using congrArg (Nat.testBit · 0) h
    omega
  · have lt : i < P.count :=
      (Nat.pow_lt_pow_iff_right Nat.one_lt_two).1 (Nat.lt_of_le_of_lt (Nat.ge_two_pow_of_testBit hi) hS)
    rcases hK.rest i lt with k | r
    · exact (hK.part i (hs i (by rw [← high, hi, k]; rfl))).2
    · exact r

/-! ## The graph -/

/-- What the checks say about the graph.  The edges of the part are the links, with the right names, and the prices
cover all accounts. -/
private structure Drawn (P : Backward) (C : Tables) (F : Frame) (den : Nat) (G₁ G₂ : Graph) : Prop where
  layout : P.Layout C F
  count : C.shape.m = 0 + G₁.length
  joined : ∀ k (hk : k < G₁.length), Joined C F den k (lane 33 P.edges k) (lane P.w P.total k) G₁[k]
  outside : ∀ g ∈ G₂, g.dets &&& F.part = 0 ∧ g.obs = 0
  spreads : ∃ forest, spread (G₁ ++ G₂) forest 0 = some F.reach

/-- All checks of the graph together. -/
private theorem Checked.drawn (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) : Drawn P C F Ci.den G₁ G₂ := by
  obtain ⟨layout, keep, lines, others, -, -, -⟩ := h
  have layout := layout_sound hs layout
  obtain ⟨count, joined, ⟨a, first⟩⟩ := lines.sound layout.gauge (keep_sound keep).size layout.room
  obtain ⟨outside, ⟨b, second⟩⟩ := others.sound
  simp only [Nat.zero_add] at joined
  refine ⟨layout, count, joined, outside, a ++ (b ++ []), ?_⟩
  have := (first (G₂ ++ []) (b ++ [])).trans (second [] [])
  rwa [List.append_nil G₂] at this

/-- The checks of a circuit include those of the links. -/
theorem Checked.links (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) : C.linksOk = true := by
  have hG := h.drawn hs
  refine Tree.all_of_get hs.links fun i _ hi => ?_
  have facts := (hG.joined i (by have := hG.count; omega)).link
  have ne : Nat.beq (C.link i).u (C.link i).v = false :=
    Bool.eq_false_iff.2 fun e => facts.ends (Nat.eq_of_beq_eq_true e)
  have at_u : mem i (C.row (C.link i).u).adj = true := List.any_eq_true.2 ⟨i, facts.at_u, Nat.beq_refl i⟩
  have at_v : mem i (C.row (C.link i).v).adj = true := List.any_eq_true.2 ⟨i, facts.at_v, Nat.beq_refl i⟩
  simp only [Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Bool.not_eq_true']
  exact ⟨⟨⟨⟨⟨⟨⟨Nat.lt_succ_of_le facts.u_le, Nat.lt_succ_of_le facts.v_le⟩, ne⟩, facts.w_pos⟩, facts.w_lt⟩, facts.q_le⟩,
    at_u⟩, at_v⟩

/-- The checks of a circuit include those of the graph. -/
theorem Checked.framed (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) : ∃ forest, C.frameOk F G₁ G₂ forest = true := by
  have hG := h.drawn hs
  obtain ⟨forest, spreads⟩ := hG.spreads
  refine ⟨forest, ?_⟩
  simp only [frameOk, spreads, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.beq_eq, mask_eq]
  exact ⟨⟨⟨hG.layout.pos, hG.layout.rising⟩, hG.outside⟩, trivial⟩

/-- There are no names beyond those of the edges. -/
private theorem Drawn.named {den : Nat} (hG : Drawn P C F den G₁ G₂) : Named (G₁.map code) P.edges 0 := fun r hr => by
  have e : edge P.edges r = ends (lane 33 P.edges r) := congrArg ends (land_mask (n := 33) rfl)
  rw [e] at hr ⊢
  have lt : r < G₁.length := Nat.lt_of_not_le fun out => hr (by
    rw [lane_eq_zero hG.layout.edges (by have := hG.count; omega)]; rfl)
  rw [Nat.zero_add, List.getElem?_map, List.getElem?_eq_getElem lt, (hG.joined r lt).name]; rfl

/-! ## What the decoder is told -/

/-- The edges of the part stay inside of it. -/
private theorem Drawn.inside {den : Nat} (hG : Drawn P C F den G₁ G₂) :
    ∀ g ∈ G₁, g.dets &&& F.part = g.dets := fun g hg => by
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
  exact (hG.joined k hk).fits.inside

/-- If the edges `y` are seen, they flip the detectors of the part and the observable that are flipped in the run.  The graph
reaches all flipped detectors. -/
private theorem Drawn.seen {den : Nat} (hG : Drawn P C F den G₁ G₂) (hK : Keeps P F) (hd : Ci.detectors.length = P.count)
    (ho : Ci.observables.length = 1) {m : Nat → Bool} {y : Choice} (seen : view P Ci m = pick (G₁.map code) y) :
    parities m Ci.detectors &&& F.part = G₁.syndrome y ∧ parities m Ci.observables = G₁.observables y ∧
      parities m Ci.detectors &&& F.reach = parities m Ci.detectors := by
  have one : ∀ g ∈ G₁, g.obs &&& 1 = g.obs := fun g hg => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    rw [(hG.joined k hk).fits.obs, Bool.cond_eq_ite]; split <;> rfl
  have hO := parities_lt m Ci.observables
  rw [ho] at hO
  exact masks_sound hK (hd ▸ parities_lt m _) hO
    (by rw [Graph.syndrome_eq]; exact pick_inside (by simpa using hG.inside) y)
    (by rw [Graph.observables_eq, ← pick_inside (C := 1) (by simpa using one) y, Nat.and_one_is_mod]
        exact Nat.mod_lt _ Nat.two_pos)
    (by rw [← pick_code, ← seen]; rfl)

/-- If the edges `y` are seen, a decoder within the contract answers with a best correction of what they flip. -/
private theorem Drawn.answers {den : Nat} (hG : Drawn P C F den G₁ G₂) (hK : Keeps P F)
    (hd : Ci.detectors.length = P.count) (ho : Ci.observables.length = 1) {D : Nat → Nat} {κ : Nat}
    (hD : MinWeight (G₁ ++ G₂) D κ) {m : Nat → Bool} {y : Choice} (seen : view P Ci m = pick (G₁.map code) y) :
    ∃ x, G₁.Best (G₁.syndrome y) x κ ∧ G₁.observables x = D (parities m Ci.detectors) := by
  obtain ⟨part, -, all⟩ := hG.seen hK hd ho seen
  obtain ⟨forest, spreads⟩ := hG.spreads
  obtain ⟨x, hx, answer⟩ := hD _ (spread_sound spreads _ all)
  obtain ⟨best, same⟩ := Best.part ⟨hG.inside, hG.outside⟩ hx
  exact ⟨x, part ▸ best, by rw [← same, answer]⟩

/-- The nodes and links describe the graph. -/
private theorem Drawn.names (hs : C.Sizes) {den : Nat} (hG : Drawn P C F den G₁ G₂) :
    Names G₁ C.net (fun a => (C.row a).det) F.gauge.testBit :=
  Tables.names hs hG.layout.rising hG.count fun k hk => (Nat.zero_add k).symm ▸ (hG.joined k hk).fits

/-! ## Prices -/

/-- If the accounts are the loads of some channels, then the prices cover these loads. -/
private theorem Drawn.covered {den n : Nat} (hG : Drawn P C F den G₁ G₂) {accs : List Nat}
    (paid : P.paidOk den n accs = true) {cs : List Channel} (masses : ∀ c ∈ cs, mass c ≤ den) (len : cs.length ≤ n)
    (sum : accs.sum = owed P.w G₁.length cs) (outside : ∀ i, G₁.length ≤ i → load i cs = 0) :
    0 < den ∧ ∀ i, (load i cs : Rat) / den ≤ C.price i := by
  simp only [paidOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rec_sum] at paid
  obtain ⟨⟨pos, room⟩, total⟩ := paid
  refine ⟨pos, fun i => le_price pos ?_⟩
  rcases Nat.lt_or_ge i G₁.length with hi | hi
  · have small (i : Nat) : load i cs * 1 < 2 ^ P.w := by
      rw [Nat.mul_one]; exact Nat.lt_of_le_of_lt (Nat.le_trans (load_le masses i) (Nat.mul_le_mul_right den len)) room
    have := lane_digits (n := G₁.length) (fun i _ => small i) i
    rw [if_pos hi, Nat.mul_one, Nat.mul_one, ← owed, ← sum, total] at this
    rw [← this]; exact (hG.joined i hi).paid
  · rw [outside i hi, Nat.zero_mul]; exact Nat.zero_le _

/-! ## The circuit -/

/-- What a choice of edges tells about a run: together, the edges flip the followed detectors and the observable that
are flipped in the run. -/
def Shown (P : Backward) (G₁ : Graph) (Ci : Circuit) (s l : Nat) (y : Choice) : Prop :=
  ∃ m, view P Ci m = pick (G₁.map code) y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables

/-- The noise of the circuit acts like some channels on the edges, and the prices of the links cover them. -/
private theorem Checked.tail (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) : 0 < Ci.den ∧ ∃ R X Z cs,
    Tail Ci.den (view P Ci) (G₁.map code) R Ci.ops X Z cs ∧ ∀ i, (load i cs : Rat) / Ci.den ≤ C.price i := by
  have hG := h.drawn hs
  obtain ⟨-, keep, -, -, read, passes, paid⟩ := h
  have clean (m : Nat → Bool) : Clean (view P Ci m) := by
    rw [Clean, view, Nat.testBit_and, (keep_sound keep).clear, Bool.and_false]
  obtain ⟨cs, tail, sum, len⟩ := passes.sound hG.layout.masks hG.named clean (results_sound read).2.2
  rw [List.length_map] at sum
  obtain ⟨pos, covered⟩ := hG.covered paid tail.mass_le (Nat.le_trans tail.length_le len) sum
    fun i hi => tail.outside i (by rwa [List.length_map])
  exact ⟨pos, _, _, _, cs, tail, covered⟩

/-- The faults of the circuit leave edges as marks, for the prices of the links. -/
theorem Checked.noise (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit}
    (below : Ci'.Below r Ci) : Ci'.Coupling (Shown P G₁ Ci) fun i => r * C.price i :=
  have ⟨pos, _, _, _, _, tail, covered⟩ := h.tail hs
  tail.coupling (view_none Ci) pos h₀ h₁ below fun i => Rat.mul_le_mul_of_nonneg_left (covered i) h₀

/-- The same, with the channels of the circuit itself, if it is known how to read the mark from the results. -/
theorem Checked.coupled (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit}
    (below : Ci'.Below r Ci) {mark : (Nat → Bool) → Option Nat}
    (reads : ∀ m e, Does (G₁.map code) (view P Ci m) e → mark m = e) :
    Coupled Ci' (Shown P G₁ Ci) (fun i => r * C.price i) (channels mark Ci'.ops) :=
  have ⟨pos, _, _, _, _, tail, covered⟩ := h.tail hs
  tail.coupled (view_none Ci) pos h₀ h₁ below (fun i => Rat.mul_le_mul_of_nonneg_left (covered i) h₀) ⟨view_none Ci, reads⟩

/-- The nodes and links describe the graph, and its edges stay inside the part. -/
theorem Checked.names (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) :
    Names G₁ C.net (fun a => (C.row a).det) F.gauge.testBit ∧ ∀ g ∈ G₁, g.dets &&& F.part = g.dets :=
  ⟨(h.drawn hs).names hs, (h.drawn hs).inside⟩

/-- A lightest correction on the whole graph is a lightest one on the part, and flips the same there. -/
theorem Checked.corrects (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {κ s : Nat} {x : Choice} (best : (G₁ ++ G₂).Best s x κ) :
    G₁.Best (s &&& F.part) x κ ∧ (G₁ ++ G₂).observables x = G₁.observables x :=
  Best.part ⟨(h.drawn hs).inside, (h.drawn hs).outside⟩ best

/-- What the edges flip is what is flipped in the run, on the part and on the observable. -/
theorem Checked.seen (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {m : Nat → Bool} {y : Choice}
    (seen : view P Ci m = pick (G₁.map code) y) :
    parities m Ci.detectors &&& F.part = G₁.syndrome y ∧ parities m Ci.observables = G₁.observables y := by
  have hG := h.drawn hs
  obtain ⟨-, keep, -, -, read, -, -⟩ := h
  obtain ⟨hd, ho, -⟩ := results_sound read
  have ⟨part, obs, _⟩ := hG.seen (keep_sound keep) hd ho seen
  exact ⟨part, obs⟩

/-- What a decoder within the contract `κ` answers in a run that shows the edges `y`: the observable of a best correction of
what these edges flip.  The answer is right if it is the observable that they flip. -/
theorem Checked.answers (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {D : Nat → Nat} {κ : Nat} (hD : MinWeight (G₁ ++ G₂) D κ)
    {s l : Nat} {y : Choice} (shown : Shown P G₁ Ci s l y) :
    l = G₁.observables y ∧ ∃ x, G₁.Best (G₁.syndrome y) x κ ∧ G₁.observables x = D s := by
  obtain ⟨m, seen, rfl, rfl⟩ := shown
  have hG := h.drawn hs
  have obs := (h.seen hs seen).2
  obtain ⟨-, keep, -, -, read, -, -⟩ := h
  obtain ⟨hd, ho, -⟩ := results_sound read
  exact ⟨obs, hG.answers (keep_sound keep) hd ho hD seen⟩

/-- **The obligations for a circuit, filled by a certificate.**  The circuit `Ci'` is `Ci`, or `Ci` with weaker noise.
The marks are the edges of the part, and `Bad` holds if a correction that is not heavier disagrees about the observable.
What is left to show, `risk`, is about the edges only. -/
noncomputable def Checked.obligations (hs : C.Sizes) (h : P.Checked C F G₁ G₂ Ci) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1)
    {Ci' : Circuit} (below : Ci'.Below r Ci) {hi : Rat} (risk : ∀ {cs}, Exclusive Ci'.den cs →
      (∀ i, (load i cs : Rat) / Ci'.den ≤ r * C.price i) →
        flipped Ci'.den (fun y => ind (C.net.Bad C.shape.κ y)) cs quiet ≤ hi) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.shape.κ) 0 hi where
  Shows := Shown P G₁ Ci
  price := fun i => r * C.price i
  noise := h.noise hs h₀ h₁ below
  Bad := C.net.Bad C.shape.κ
  safe := fun _ hD _ _ y shown wrong => by
    obtain ⟨obs, x, best, answer⟩ := h.answers hs hD shown
    exact ambiguous_bad (h.names hs).1 y ⟨x, best, fun e => wrong (by rw [← answer, e, obs])⟩
  risk := risk (h.noise hs h₀ h₁ below).exclusive (h.noise hs h₀ h₁ below).priced
  floor := fun D _ => Ci'.ler_nonneg (h.noise hs h₀ h₁ below).proper D

end LerProof.Backward
