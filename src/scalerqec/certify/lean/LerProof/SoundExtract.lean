import LerProof.SoundSweep
import LerProof.Couple
/-!
# Soundness for circuits

If all checks succeed, the tables fill the proof obligations of `Couple` for the circuit, and also for every circuit with
weaker noise.  The marks of the coupling are the edges of the matching graph.

The results of the circuit are seen through `view`, the XOR of the names of the followed detectors that are flipped.  By
the backward pass, what is seen are the names of edges that have been flipped by exclusive faults.  The names tell which
detectors of the part and whether the observable is flipped, so a decoder within the contract is wrong only if these
edges are bad.
-/
namespace LerProof.Tables
open DecoderProof
open Sweep
variable {C : Tables} {F : Frame} {W : Sweep}

/-! ## Names of detectors -/

/-- The part of a name above its fingerprint is the plain mask of the detector. -/
private theorem mark_shift (d : Nat) : mark d >>> 64 = 2 ^ d := by
  have lt : (d + 1) * 11400714819323198485 % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (Nat.two_pow_pos 64)
  have e : mark d = 2 ^ 64 * 2 ^ d + (d + 1) * 11400714819323198485 % 2 ^ 64 := by
    rw [← Nat.pow_add, Nat.add_comm 64 d]; rfl
  rw [e, Nat.shiftRight_eq_div_pow, Nat.mul_add_div (Nat.two_pow_pos 64), Nat.div_eq_of_lt lt, Nat.add_zero]

/-- A name fits into a lane. -/
theorem mark_lt {d K : Nat} (h : d + 65 ≤ K) : mark d < 2 ^ K := by
  refine Nat.lt_of_lt_of_le ?_ (Nat.pow_le_pow_right Nat.two_pos h)
  have := Nat.shiftRight_eq_div_pow (mark d) 64 ▸ mark_shift d
  rw [show d + 65 = (d + 1) + 64 from rfl, Nat.pow_add, Nat.pow_succ]
  exact (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 64)).1 (by have := Nat.two_pow_pos d; omega)

/-- The names in a list, without their fingerprints. -/
theorem marks_shift (l : List Nat) : marks l >>> 64 = flips l := by
  induction l with
  | nil => rfl
  | cons d l ih =>
    show (mark d ^^^ marks l) >>> 64 = _
    rw [Nat.shiftRight_xor_distrib, mark_shift, ih, flips]

/-! ## Reading the detectors -/

/-- Parity of the inverted results in a set. -/
abbrev odd (m : Nat → Bool) (l : List Nat) : Bool := l.foldr (fun i b => m i ^^ b) false

/-- XOR of the names of the followed sets in which an odd number of the results is inverted.  The sets are numbered from
`d` on. -/
def read (keep : Nat) (m : Nat → Bool) : List (List Nat) → Nat → Nat
  | [], _ => 0
  | l :: ls, d => (if keep.testBit d && odd m l then mark d else 0) ^^^ read keep m ls (d + 1)

/-- Parities add up. -/
theorem odd_xor (m m' : Nat → Bool) (l : List Nat) : odd (fun i => m i ^^ m' i) l = (odd m l ^^ odd m' l) := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    simp only [odd, List.foldr_cons] at ih ⊢
    rw [ih, Bool.xor_assoc, Bool.xor_assoc, Bool.xor_left_comm (m' i)]

/-- So does what is read. -/
theorem read_xor (keep : Nat) (m m' : Nat → Bool) (sets : List (List Nat)) (d : Nat) :
    read keep (fun i => m i ^^ m' i) sets d = read keep m sets d ^^^ read keep m' sets d := by
  induction sets generalizing d with
  | nil => simp [read]
  | cons l sets ih =>
    have : (if keep.testBit d && (odd m l ^^ odd m' l) then mark d else 0) =
        (if keep.testBit d && odd m l then mark d else 0) ^^^ if keep.testBit d && odd m' l then mark d else 0 := by
      cases keep.testBit d <;> cases odd m l <;> cases odd m' l <;> simp
    simp only [read, odd_xor, ih, this]; ac_rfl

/-- Nothing is read if no result is inverted. -/
theorem read_none (keep : Nat) (sets : List (List Nat)) (d : Nat) : read keep (fun _ => false) sets d = 0 := by
  have := read_xor keep (fun _ => false) (fun _ => false) sets d
  rwa [Nat.xor_self] at this

/-- The first set gives the lowest bit. -/
theorem parities_cons (m : Nat → Bool) (l : List Nat) (sets : List (List Nat)) :
    parities m (l :: sets) = (if odd m l then 1 else 0) ^^^ parities m sets <<< 1 := by
  change (if odd m l then 1 else 0) + 2 * parities m sets = _
  generalize odd m l = b
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
  cases i with
  | zero => cases b <;> simp [Nat.testBit_zero]
  | succ i =>
    rw [Nat.testBit_succ, show ((if b then 1 else 0) + 2 * parities m sets) / 2 = parities m sets by split <;> omega]
    cases b <;> simp [Nat.testBit_succ]

/-- There is one bit for each set. -/
theorem parities_lt (m : Nat → Bool) (sets : List (List Nat)) : parities m sets < 2 ^ sets.length := by
  induction sets with
  | nil => exact Nat.one_pos
  | cons l sets ih => rw [parities, List.length_cons, Nat.pow_succ]; split <;> omega

/-- Masking one bit. -/
theorem two_pow_and (d keep : Nat) : 2 ^ d &&& keep = if keep.testBit d then 2 ^ d else 0 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases h : d = i
  · subst h; cases hk : keep.testBit d <;> simp [Nat.testBit_two_pow_self]
  · split <;> simp [h, Nat.testBit_two_pow_of_ne]

/-- Without fingerprints, this is the mask of the flipped sets among those that are followed. -/
theorem read_shift (keep : Nat) (m : Nat → Bool) (sets : List (List Nat)) (d : Nat) :
    read keep m sets d >>> 64 = parities m sets <<< d &&& keep := by
  induction sets generalizing d with
  | nil => simp [read, parities]
  | cons l sets ih =>
    have : (if keep.testBit d && odd m l then mark d else 0) >>> 64 = (if odd m l then 1 else 0) <<< d &&& keep := by
      cases hk : keep.testBit d <;> cases odd m l <;> simp [mark_shift, Nat.one_shiftLeft, two_pow_and, hk]
    rw [read, Nat.shiftRight_xor_distrib, ih, this, parities_cons, Nat.shiftLeft_xor_distrib, ← Nat.shiftLeft_add,
      Nat.add_comm 1 d, Nat.and_xor_distrib_right]

/-! ## The results of the circuit -/

/-- XOR one name into a lane. -/
theorem lane_mix {K v : Nat} (h : v < 2 ^ K) (x j i : Nat) :
    lane K (mix K x j v) i = lane K x i ^^^ if i = j then v else 0 := by
  rw [← lane_single h]
  show (x ^^^ v <<< (K * j)) >>> (K * i) % 2 ^ K = _
  rw [Nat.shiftRight_xor_distrib, Nat.xor_mod_two_pow]; rfl

/-- XOR one name into the lanes of a list of results. -/
private theorem lane_mixes {K v : Nat} (h : v < 2 ^ K) (R : Nat) (l : List Nat) (i : Nat) :
    lane K (List.rec R (fun j _ ih => mix K ih j v) l) i = lane K R i ^^^ if odd (i == ·) l then v else 0 := by
  induction l with
  | nil => simp
  | cons j l ih =>
    show lane K (mix K (List.rec R (fun j _ ih => mix K ih j v) l) j v) i =
      lane K R i ^^^ if (i == j) ^^ odd (i == ·) l then v else 0
    rw [lane_mix h, ih, Nat.xor_assoc]
    congr 1
    by_cases e : i = j <;> cases odd (i == ·) l <;> simp [e]

/-- One step of `collect`.  Its test only makes the kernel evaluate `R` early. -/
private theorem collect_cons (K keep : Nat) (l : List Nat) (sets : List (List Nat)) (d R : Nat) (k : Nat → Nat → Bool) :
    collect K keep (l :: sets) d R k = collect K keep sets (d + 1)
      (if keep.testBit d then List.rec R (fun j _ ih => mix K ih j (mark d)) l else R) k := by
  have : Nat.ble 0 R = true := Nat.ble_eq_true_of_le (Nat.zero_le R)
  rw [← Bool.cond_eq_ite]
  show cond (Nat.ble 0 R) (collect K keep sets (d + 1) _ k) false = _
  rw [this]; rfl

/-- The lanes that `collect` passes on. -/
theorem collect_sound {K keep : Nat} {sets : List (List Nat)} {d R : Nat} {k : Nat → Nat → Bool}
    (h : collect K keep sets d R k = true) : ∃ R', k (d + sets.length) R' = true ∧
      (d + sets.length + 64 ≤ K → ∀ i, lane K R' i = lane K R i ^^^ read keep (i == ·) sets d) := by
  induction sets generalizing d R with
  | nil => exact ⟨R, h, fun _ i => by simp [read]⟩
  | cons l sets ih =>
    rw [collect_cons] at h
    obtain ⟨R', hk, e⟩ := ih h
    rw [List.length_cons, Nat.add_comm sets.length, ← Nat.add_assoc]
    refine ⟨R', hk, fun hK i => ?_⟩
    rw [e hK, read, ← Nat.xor_assoc]
    congr 1
    cases hd : keep.testBit d
    · simp
    · exact lane_mixes (mark_lt (by omega)) R l i

/-- The names of the followed detectors, and of the observable, that are flipped if the results `m` are inverted. -/
def view (W : Sweep) (Ci : Circuit) (m : Nat → Bool) : Nat :=
  read W.keep m Ci.detectors 0 ^^^ read W.keep m Ci.observables W.count

/-- What `resultsOk` says. -/
private theorem results_sound (hK : W.count + 65 ≤ W.K) {Ci : Circuit} (h : W.resultsOk Ci = true) :
    Ci.detectors.length = W.count ∧ Ci.observables.length = 1 ∧ W.Views (view W Ci) := by
  obtain ⟨R, h, e⟩ := collect_sound h
  rw [Bool.and_eq_true, Nat.beq_eq, Nat.zero_add] at h
  obtain ⟨R', h', e'⟩ := collect_sound h.2
  rw [Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq] at h'
  obtain ⟨hd, -⟩ := h
  obtain ⟨ho, rfl⟩ := h'
  refine ⟨hd, by omega, fun m i => ?_⟩
  have flip : invert m [i] = fun j => m j ^^ (i == j) := by
    funext j; by_cases e : j = i <;> simp [invert, e, Bool.beq_eq_decide_eq, Ne.symm]
  rw [e' (by omega), e (by omega), hd, view, view, flip, read_xor, read_xor]
  simp only [lane, Nat.zero_shiftRight, Nat.zero_mod, Nat.zero_xor]
  ac_rfl

/-- What is seen, without fingerprints. -/
theorem view_shift (Ci : Circuit) (m : Nat → Bool) :
    view W Ci m >>> 64 = (parities m Ci.detectors ^^^ parities m Ci.observables <<< W.count) &&& W.keep := by
  rw [view, Nat.shiftRight_xor_distrib, read_shift, read_shift, Nat.shiftLeft_zero, Nat.and_xor_distrib_right]

/-! ## The edges of the part -/

/-- The name of an edge: the names of what it flips. -/
noncomputable def code (W : Sweep) (g : Edge) : Nat := marks g.D ^^^ if g.obs = 0 then 0 else mark W.count

/-- The edges `G` are the links from number `i` on, and `W.edges` has their names. -/
private def Listed (C : Tables) (F : Frame) (W : Sweep) (i : Nat) (G : Graph) : Prop :=
  C.shape.m = i + G.length ∧ ∀ k (hk : k < G.length), Fits C F G[k] (i + k) ∧ W.edges.get (i + k) = code W G[k]

/-- What `linesOk` says. -/
private theorem line_sound {i j : Nat} {G G' : Graph} (h : linesOk C F W j G i = true) (rest : Listed C F W j G') :
    Listed C F W i (G ++ G') := by
  induction G generalizing i with
  | nil => obtain rfl := Nat.eq_of_beq_eq_true h; exact rest
  | cons g G ih =>
    simp only [linesOk, edgeOk, Bool.and_eq_true, Nat.beq_eq, mask_eq] at h
    obtain ⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h⟩ := h
    obtain ⟨count, lines⟩ := ih h
    refine ⟨by rw [List.cons_append, List.length_cons, count]; omega, fun k hk => ?_⟩
    cases k with
    | zero => simp only [Bool.cond_eq_ite, Nat.beq_eq] at h₅; exact ⟨⟨h₁, h₂, h₃, h₄⟩, h₅⟩
    | succ k => exact Nat.succ_add_eq_add_succ i k ▸ lines k (Nat.lt_of_succ_lt_succ hk)

/-- What all lines say together. -/
private theorem lines_sound {i : Nat} {G : Graph} (h : C.Lines F W i G) : Listed C F W i G := by
  induction h with
  | done => exact ⟨rfl, by simp⟩
  | more h _ ih => exact line_sound h ih

/-- An entry outside the index range is the default value. -/
theorem get_outside {α : Type} [Inhabited α] {t : Tree α} {lo hi i : Nat} (h : t.fills lo hi = true)
    (out : i < lo ∨ hi ≤ i) : t.get i = default := by
  induction t generalizing lo hi with
  | leaf => rfl
  | node l k a r il ir =>
    simp only [Tree.fills_node, Bool.and_eq_true] at h
    have := Tree.fills_le h.1
    have := Tree.fills_le h.2
    rw [Tree.get_node, if_neg (by omega)]
    split
    · exact il h.1 (by omega)
    · exact ir h.2 (by omega)

/-- `W.edges` has no other names than those of the edges. -/
private theorem Listed.named {G : Graph} (h : Listed C F W 0 G) (fills : W.edges.fills 0 C.shape.m = true) :
    W.Named (G.map (code W)) := fun i hi => by
  have lt : i < G.length := Nat.lt_of_not_le fun out => hi (get_outside fills (.inr (by have := h.1; omega)))
  have e := (h.2 i lt).2
  rw [Nat.zero_add] at e
  rw [List.getElem?_map, List.getElem?_eq_getElem lt, e]; rfl

/-- The names of the flipped edges, without fingerprints. -/
private theorem codes_shift {G : Graph} (h : ∀ g ∈ G, g.obs &&& 1 = g.obs) (y : Choice) :
    pick (G.map (code W)) y >>> 64 = G.syndrome y ^^^ G.observables y <<< W.count := by
  induction G generalizing y with
  | nil => simp [pick, Graph.syndrome, Graph.observables]
  | cons g G ih =>
    rw [List.forall_mem_cons, Nat.and_one_is_mod] at h
    have e : code W g >>> 64 = g.dets ^^^ g.obs <<< W.count := by
      rw [code, Nat.shiftRight_xor_distrib, marks_shift]
      split
      · rename_i h₀; rw [h₀, Nat.zero_shiftRight, Nat.zero_shiftLeft]; rfl
      · rw [mark_shift, show g.obs = 1 by omega, Nat.one_shiftLeft]; rfl
    simp only [List.map_cons, pick, Graph.syndrome, Graph.observables, Nat.shiftRight_xor_distrib, ih h.2,
      Nat.shiftLeft_xor_distrib]
    cases y 0
    · simp
    · simp only [if_true, e]; ac_rfl

/-! ## What the decoder is told -/

/-- One mask lies inside another one. -/
private theorem inside_iff {x p : Nat} : x &&& p = x ↔ ∀ i, x.testBit i = true → p.testBit i = true := by
  refine ⟨fun h i hi => ?_, fun h => Nat.eq_of_testBit_eq fun i => ?_⟩
  · rw [← h, Nat.testBit_and, Bool.and_eq_true] at hi; exact hi.2
  · rw [Nat.testBit_and]; cases hx : x.testBit i <;> simp [h i, hx]

/-- Bits of a small number. -/
private theorem lt_of_testBit {x n i : Nat} (hx : x < 2 ^ n) (h : x.testBit i = true) : i < n :=
  (Nat.pow_lt_pow_iff_right Nat.one_lt_two).1 (Nat.lt_of_le_of_lt (Nat.ge_two_pow_of_testBit h) hx)

/-- The part and the observable are followed, and so are all detectors that no edge reaches. -/
private structure Keeps (F : Frame) (W : Sweep) : Prop where
  room : W.count + 65 ≤ W.K
  top : W.keep.testBit W.count = true
  part : ∀ i, F.part.testBit i = true → i < W.count ∧ W.keep.testBit i = true ∧ F.reach.testBit i = true
  rest : ∀ i < W.count, W.keep.testBit i = true ∨ F.reach.testBit i = true

/-- What `keepOk` says, bit by bit. -/
private theorem keep_sound (h : keepOk F W = true) : Keeps F W := by
  simp only [keepOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩ := h
  refine ⟨h₁, h₃, fun i hi => ⟨lt_of_testBit h₂ hi, inside_iff.1 h₄ i hi, inside_iff.1 h₅ i hi⟩, fun i hi => ?_⟩
  have : ((W.keep ||| F.reach) % 2 ^ W.count).testBit i = (2 ^ W.count - 1).testBit i := congrArg (Nat.testBit · i) h₆
  simpa [hi] using this

/-- `S` and `O` are the flipped detectors and the observable, `s` and `o` are what some edges of the part flip.  If they
agree on all that is followed, then they agree on the part and on the observable, and the graph reaches all of `S`. -/
private theorem masks_sound (hK : Keeps F W) {S O s o : Nat} (hS : S < 2 ^ W.count) (hO : O < 2) (hs : s &&& F.part = s)
    (ho : o &&& 1 = o) (h : (S ^^^ O <<< W.count) &&& W.keep = s ^^^ o <<< W.count) :
    S &&& F.part = s ∧ O = o ∧ S &&& F.reach = S := by
  have hs := inside_iff.1 hs
  have hS : ∀ i, S.testBit i = true → i < W.count := fun i => lt_of_testBit hS
  have low : ∀ i < W.count, (S.testBit i && W.keep.testBit i) = s.testBit i := fun i hi => by
    simpa [Nat.not_le.2 hi] using congrArg (Nat.testBit · i) h
  refine ⟨Nat.eq_of_testBit_eq fun i => ?_, ?_, inside_iff.2 fun i hi => ?_⟩
  · rw [Nat.testBit_and, Bool.eq_iff_iff, Bool.and_eq_true]
    refine ⟨fun ⟨a, b⟩ => ?_, fun a => ⟨?_, hs i a⟩⟩
    · have p := hK.part i b
      rw [← low i p.1, a, p.2.1]; rfl
    · rw [← low i (hK.part i (hs i a)).1, Bool.and_eq_true] at a
      exact a.1
  · have a : S.testBit W.count = false := Bool.eq_false_iff.2 fun h => Nat.lt_irrefl _ (hS _ h)
    have b : s.testBit W.count = false := Bool.eq_false_iff.2 fun h => Nat.lt_irrefl _ (hK.part _ (hs _ h)).1
    have : O % 2 = 1 ↔ o % 2 = 1 := by simpa [a, b, hK.top] using congrArg (Nat.testBit · W.count) h
    rw [Nat.and_one_is_mod] at ho
    omega
  · rcases hK.rest i (hS i hi) with k | r
    · exact (hK.part i (hs i (by rw [← low i (hS i hi), hi, k]; rfl))).2.2
    · exact r

/-- If the edges `y` are seen, a decoder within the contract is wrong only if `y` is bad. -/
private theorem wrong_bad (hs : C.Sizes) {G₁ G₂ : Graph} {forest : List Nat} (hF : C.frameOk F G₁ G₂ forest = true)
    (hE : Listed C F W 0 G₁) (hK : Keeps F W) {Ci : Circuit} (hd : Ci.detectors.length = W.count)
    (ho : Ci.observables.length = 1) {D : Nat → Nat} (hD : MinWeight (G₁ ++ G₂) D C.shape.κ) {m : Nat → Bool}
    {y : Choice} (seen : view W Ci m = pick (G₁.map (code W)) y)
    (wrong : D (parities m Ci.detectors) ≠ parities m Ci.observables) : C.net.Bad C.shape.κ y := by
  simp only [frameOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, mask_eq] at hF
  obtain ⟨⟨⟨-, hr⟩, outside⟩, hf⟩ := hF
  have reach : ∀ s, s &&& F.reach = s → Reaches (G₁ ++ G₂) s := by
    split at hf
    · rename_i R hR
      rw [Nat.beq_eq] at hf
      exact spread_sound (hf ▸ hR)
    · cases hf
  have fits : ∀ g ∈ G₁, ∃ i, Fits C F g i := fun g hg => by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact ⟨_, (hE.2 k hk).1⟩
  have inside : ∀ g ∈ G₁, g.dets &&& F.part = g.dets := fun g hg => (fits g hg).elim fun _ e => e.inside
  have one : ∀ g ∈ G₁, g.obs &&& 1 = g.obs := fun g hg => by
    obtain ⟨i, e⟩ := fits g hg
    rw [e.obs, Bool.cond_eq_ite]; split <;> rfl
  have hO := parities_lt m Ci.observables
  rw [ho] at hO
  obtain ⟨part, obs, all⟩ := masks_sound hK (s := G₁.syndrome y) (o := G₁.observables y) (hd ▸ parities_lt m _) hO
    (by rw [Graph.syndrome_eq]; exact pick_inside (by simpa using inside) y)
    (by rw [Graph.observables_eq]; exact pick_inside (by simpa using one) y)
    (by rw [← view_shift, seen, codes_shift one])
  obtain ⟨x, hx, answer⟩ := hD _ (reach _ all)
  obtain ⟨best, same⟩ := Best.part ⟨inside, outside⟩ hx
  exact ambiguous_bad (names hs hr hE.1 fun k hk => (hE.2 k hk).1) y
    ⟨x, part ▸ best, fun e => wrong (by rw [← answer, same, e, obs])⟩

/-! ## Prices -/

/-- The share of an edge is part of the mass. -/
private theorem share_le (i : Nat) (c : Channel) : share i c ≤ mass c := by
  induction c with
  | nil => exact Nat.le_refl 0
  | cons a c ih => rw [share, mass]; split <;> omega

/-- Each operation books at most the denominator. -/
theorem load_le {den : Nat} {cs : List Channel} (h : ∀ c ∈ cs, mass c ≤ den) (i : Nat) :
    load i cs ≤ cs.length * den := by
  induction cs with
  | nil => simp [load]
  | cons c cs ih =>
    rw [List.forall_mem_cons] at h
    have := share_le i c
    have := ih h.2
    rw [load, List.length_cons, Nat.succ_mul]; omega

/-- Lanes of a multiple of a sum with one term in each lane. -/
theorem lane_digits {k n c : Nat} {f : Nat → Nat} (h : ∀ i < n, f i * c < 2 ^ k) (j : Nat) :
    lane k ((tot n fun i => f i * 2 ^ (k * i)) * c) j = if j < n then f j * c else 0 := by
  induction n generalizing j with
  | zero => simp [tot, lane]
  | succ n ih =>
    have ih := ih fun i hi => h i (by omega)
    have top (j : Nat) : lane k (f n * 2 ^ (k * n) * c) j = if j = n then f n * c else 0 := by
      rw [Nat.mul_right_comm, ← Nat.shiftLeft_eq, lane_single (h n (Nat.lt_succ_self n))]
    have sum (j : Nat) :
        (if j = n then f n * c else 0) + (if j < n then f j * c else 0) = if j < n + 1 then f j * c else 0 := by
      by_cases e : j = n
      · subst e; simp
      · rw [if_neg e, Nat.zero_add]; congr 1; apply propext; omega
    rw [tot, Nat.add_mul, lane_add fun j => ?_, top, ih, sum]
    rw [top, ih, sum]
    split
    · rename_i hj; exact h j hj
    · exact Nat.two_pow_pos k

/-- The sum of a list, as `pricesOk` computes it. -/
theorem rec_sum (l : List Nat) : (List.rec 0 (fun a _ ih => Nat.add a ih) l : Nat) = l.sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.sum_cons, ← ih]; rfl

/-- What `pricesOk` says: `W.edges` is numbered like the links, and if the accounts are the loads of some channels, then
the prices cover these loads. -/
private theorem prices_sound (h : C.Nodes) {den n : Nat} {accs : List Nat} (hP : C.pricesOk W den n accs = true) :
    0 < den ∧ W.edges.fills 0 C.shape.m = true ∧ ∀ {cs : List Channel}, (∀ c ∈ cs, mass c ≤ den) → cs.length ≤ n →
      accs.sum = tot C.shape.m (fun i => load i cs * 2 ^ (W.w * i)) → (∀ i, C.shape.m ≤ i → load i cs = 0) →
        ∀ i, (load i cs : Rat) / den ≤ C.price i := by
  have sizes := sizes_sound h.sizes
  simp only [pricesOk, Bool.and_eq_true, Nat.blt_eq] at hP
  obtain ⟨⟨⟨⟨⟨hd, hw⟩, fills⟩, guard⟩, room⟩, le⟩ := hP
  refine ⟨hd, fills, fun {cs} hc len sum high i => ?_⟩
  refine le_price hd ?_
  rcases Nat.lt_or_ge i C.shape.m with hi | hi
  · have links := Tree.sum_range (fun i l => Nat.shiftLeft l.q (Nat.mul W.w i)) sizes.links
      (g := fun i => (C.link i).q * 2 ^ (W.w * i)) fun i _ _ => (Nat.shiftLeft_eq _ _).symm
    rw [tot, Nat.zero_add] at links
    have room : (n + 1) * den * 2 ^ C.shape.t < 2 ^ W.w := Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _
      (Nat.pow_le_pow_right Nat.two_pos (Nat.le_succ _))) room
    have booked (i : Nat) : load i cs * 2 ^ C.shape.t < 2 ^ W.w := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _
      (Nat.le_trans (load_le hc i) (Nat.mul_le_mul_right den (Nat.le_succ_of_le len)))) room
    have paid : ∀ i < C.shape.m, (C.link i).q * den < 2 ^ W.w := fun i hi => by
      have q_le := Nat.mul_le_mul_right den (links_sound sizes h.links i hi).q_le
      rw [Nat.mul_comm (2 ^ C.shape.t)] at q_le
      exact Nat.lt_of_le_of_lt (Nat.le_trans q_le (Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left den n.succ_pos))) room
    rw [isFill_sound hw guard, rec_sum, sum, ← links] at le
    have := lanesLe_sound hw le i hi
    simp only [Nat.mul_eq, Nat.pow_eq] at this
    rwa [lane_digits fun i _ => booked i, lane_digits paid, if_pos hi, if_pos hi] at this
  · rw [high i hi, Nat.zero_mul]; exact Nat.zero_le _

/-! ## The circuit -/

/-- The backward pass gives a coupling: a run goes with the marks whose names, taken together, are what is seen in the run.
The marks become cheaper with the noise. -/
theorem coupling {Ci : Circuit} (views : W.Views (view W Ci)) {names : List Nat} (named : W.Named names) {X Z n : Nat}
    {accs : List Nat} (hS : W.Stretches Ci.den Ci.ops X Z accs n) (pos : 0 < Ci.den) :
    ∃ cs : List Channel, (∀ c ∈ cs, mass c ≤ Ci.den) ∧ cs.length ≤ n ∧
      accs.sum = tot names.length (fun i => load i cs * 2 ^ (W.w * i)) ∧ (∀ i, names.length ≤ i → load i cs = 0) ∧
      ∀ {r : Rat} {Ci' : Circuit} {price : Nat → Rat}, 0 ≤ r → r ≤ 1 → Ci'.Below r Ci →
        (∀ i, r * ((load i cs : Rat) / Ci.den) ≤ price i) →
          Ci'.Coupling (fun s l y => ∃ m, view W Ci m = pick names y ∧ s = parities m Ci.detectors ∧
            l = parities m Ci.observables) price := by
  have start : view W Ci PauliFrame.none.m = 0 := by rw [PauliFrame.none, view, read_none, read_none]; rfl
  obtain ⟨cs, masses, len, sum, high, weaker⟩ := hS.sound views start named pos
  refine ⟨cs, masses, len, sum, high, fun {r Ci' price} h₀ h₁ below hq => ?_⟩
  obtain ⟨cs', hc, loads, proper, le⟩ := weaker h₀ h₁ below.den below.ops
  refine ⟨⟨below.den, proper⟩, cs', hc, fun i => Rat.le_trans (loads i) (hq i), fun {A B} hAB => ?_⟩
  rw [Circuit.expect, below.detectors, below.observables]
  refine Rat.le_trans (le (g := fun v => ind (∃ m, view W Ci m = v ∧ A (parities m Ci.detectors) (parities m Ci.observables)))
    fun s => ind_mono fun a => ⟨s.m, rfl, a⟩) (flipped_mono hc (fun y => ind_mono ?_) quiet)
  rintro ⟨m, seen, a⟩
  exact hAB _ _ y ⟨m, seen, rfl, rfl⟩ a

/-- The same with the channels of the circuit itself (`Sweep.noisy`), if the marks can be read off from the results: the
circuit is proper, the faults of one operation exclude each other, the prices cover the marks, and an event is at most as
likely as the choices of marks that can show it. -/
theorem coupled {Ci : Circuit} (views : W.Views (view W Ci)) {names : List Nat} (named : W.Named names) {X Z n : Nat}
    {accs : List Nat} (hS : W.Stretches Ci.den Ci.ops X Z accs n) (pos : 0 < Ci.den) {mark : (Nat → Bool) → Option Nat}
    (reads : ∀ m e, (∀ i, e = some i → i < names.length) →
      (∀ y, pick names (toggle y e) = pick names y ^^^ view W Ci m) → mark m = e) :
    ∃ cs : List Channel, (∀ c ∈ cs, mass c ≤ Ci.den) ∧ cs.length ≤ n ∧
      accs.sum = tot names.length (fun i => load i cs * 2 ^ (W.w * i)) ∧ (∀ i, names.length ≤ i → load i cs = 0) ∧
      ∀ {r : Rat} {Ci' : Circuit} {price : Nat → Rat}, 0 ≤ r → r ≤ 1 → Ci'.Below r Ci →
        (∀ i, r * ((load i cs : Rat) / Ci.den) ≤ price i) →
          Ci'.Proper ∧ Exclusive Ci'.den (Sweep.noisy mark Ci'.ops) ∧
          (∀ i, (load i (Sweep.noisy mark Ci'.ops) : Rat) / Ci'.den ≤ price i) ∧
          ∀ {A : Nat → Nat → Prop} {B : Choice → Prop},
            (∀ s l y, (∃ m, view W Ci m = pick names y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables) →
              A s l → B y) →
            Ci'.expect (fun s l => ind (A s l)) ≤
              flipped Ci'.den (fun y => ind (B y)) (Sweep.noisy mark Ci'.ops) quiet := by
  have start : view W Ci PauliFrame.none.m = 0 := by rw [PauliFrame.none, view, read_none, read_none]; rfl
  obtain ⟨cs, masses, len, sum, high, weaker⟩ := hS.known views named pos ⟨start, reads⟩
  refine ⟨cs, masses, len, sum, high, fun {r Ci' price} h₀ h₁ below hq => ?_⟩
  obtain ⟨hc, loads, proper, le⟩ := weaker h₀ h₁ below.den below.ops
  refine ⟨⟨below.den, proper⟩, hc, fun i => Rat.le_trans (loads i) (hq i), fun {A B} hAB => ?_⟩
  rw [Circuit.expect, below.detectors, below.observables]
  refine Rat.le_trans (le (g := fun v => ind (∃ m, view W Ci m = v ∧ A (parities m Ci.detectors) (parities m Ci.observables)))
    fun s => ind_mono fun a => ⟨s.m, rfl, a⟩) (flipped_mono hc (fun y => ind_mono ?_) quiet)
  rintro ⟨m, seen, a⟩
  exact hAB _ _ y ⟨m, seen, rfl, rfl⟩ a

/-- The distances of the tables, as the chain search needs them. -/
theorem table (h : C.Nodes) : Table C.net C.shape.δ C.shape.κ C.gap C.gain C.dip C.cap :=
  have sizes := sizes_sound h.sizes
  (dist_ok h).table (net_ok sizes h.links) sizes.δ_pos C.shape.κ C.gap C.gain (fun _ _ => Nat.le_refl _)
    (fun _ _ => Nat.le_refl _)

/-- The potential of the start is the bound. -/
theorem pot_start (C : Tables) : C.pot C.net.near 0 = C.bound (C.row (C.shape.n + 1)) := by
  simp only [pot, bound, cut_eq, Int.zero_add, Int.toNat_natCast]; rfl

/-- What a choice of edges tells about a run: together, the edges have the names of the followed detectors and of the
observable that are flipped in the run. -/
def Shown (W : Sweep) (G₁ : Graph) (Ci : Circuit) (s l : Nat) (y : Choice) : Prop :=
  ∃ m, view W Ci m = pick (G₁.map (code W)) y ∧ s = parities m Ci.detectors ∧ l = parities m Ci.observables

section
variable {G₁ G₂ : Graph} {forest : List Nat} (h : C.Nodes) (hF : C.frameOk F G₁ G₂ forest = true)
  (hE : C.Lines F W 0 G₁) (hK : keepOk F W = true) {Ci : Circuit} (hR : W.resultsOk Ci = true) {X Z n : Nat}
  {accs : List Nat} (hS : W.Stretches Ci.den Ci.ops X Z accs n) (hP : C.pricesOk W Ci.den n accs = true) {r : Rat}
  (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit} (below : Ci'.Below r Ci)
include h hE hK hR hS hP h₀ h₁ below

/-- The faults of the circuit leave edges as marks, for the prices of the tables. -/
theorem circuit_noise : Ci'.Coupling (Shown W G₁ Ci) (fun i => r * C.price i) := by
  have edges := lines_sound hE
  obtain ⟨-, -, views⟩ := results_sound (keep_sound hK).room hR
  obtain ⟨pos, fills, covered⟩ := prices_sound h hP
  obtain ⟨cs, masses, len, sum, high, noise⟩ := coupling views (edges.named fills) hS pos
  rw [List.length_map, show G₁.length = C.shape.m by have := edges.1; omega] at sum high
  exact noise h₀ h₁ below fun i => Rat.mul_le_mul_of_nonneg_left (covered masses len sum high i) h₀

/-- **The obligations for a circuit, filled by a certificate.**  The circuit `Ci'` is `Ci`, or `Ci` with weaker noise.  The
marks are the edges of the part, and `Bad` holds if a correction that is not heavier disagrees about the observable.  What
is left to show, `risk`, is about the edges only. -/
noncomputable def circuit_obligations {hi : Rat} (risk : ∀ {cs}, Exclusive Ci'.den cs →
      (∀ i, (load i cs : Rat) / Ci'.den ≤ r * C.price i) →
        flipped Ci'.den (fun y => ind (C.net.Bad C.shape.κ y)) cs quiet ≤ hi) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.shape.κ) 0 hi where
  Shows := Shown W G₁ Ci
  price := fun i => r * C.price i
  noise := circuit_noise h hE hK hR hS hP h₀ h₁ below
  Bad := C.net.Bad C.shape.κ
  safe := fun _ hD _ _ _ ⟨_, seen, hs, hl⟩ wrong =>
    have ⟨hd, ho, _⟩ := results_sound (keep_sound hK).room hR
    wrong_bad (sizes_sound h.sizes) hF (lines_sound hE) (keep_sound hK) hd ho hD seen (hs ▸ hl ▸ wrong)
  risk := risk (circuit_noise h hE hK hR hS hP h₀ h₁ below).exclusive (circuit_noise h hE hK hR hS hP h₀ h₁ below).priced
  floor := fun D _ => Ci'.ler_nonneg (circuit_noise h hE hK hR hS hP h₀ h₁ below).proper D

/-- **Soundness for circuits.**  The bound holds for the circuit and for the same circuit with weaker noise. -/
noncomputable def circuit_bound {near : Row} (hn : C.row (C.shape.n + 1) = near) {hi : Rat} (hhi : C.bound near ≤ hi) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.shape.κ) 0 hi :=
  circuit_obligations h hF hE hK hR hS hP h₀ h₁ below fun hc paid =>
    Rat.le_trans (Prices.channels (net_ok (sizes_sound h.sizes) h.links) (table h) (prices h) hc fun i =>
      Rat.le_trans (paid i) (by
        have := Rat.mul_le_mul_of_nonneg_right h₁ ((prices h).q_nonneg i)
        rwa [Rat.one_mul] at this)) (pot_start C ▸ hn ▸ hhi)

end

end LerProof.Tables
