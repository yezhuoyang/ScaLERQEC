import DecoderProof.ColorAnswers
/-!
# Two layers that do not touch

If no edge connects two parts of the nodes, then each lightest set is one of each part (`Sides.best`).  So the kernel goes through the syndromes of each part alone, and
the possible answers for both together follow from the lists for each of them (`Layers.answers`).
-/
namespace DecoderProof.IR.Named.Color
open Net

private theorem pick {M M' a b : Nat} (apart : M &&& M' = 0) (ha : a &&& M = a) (hb : b &&& M' = b) : (a ^^^ b) &&& M = a := by
  rw [Nat.and_xor_distrib_right, ha, ← hb, Nat.and_assoc, Nat.and_comm M', apart, Nat.and_zero, Nat.xor_zero]

private theorem pick' {M M' a b : Nat} (apart : M &&& M' = 0) (ha : a &&& M = a) (hb : b &&& M' = b) : (a ^^^ b) &&& M' = b := by
  rw [Nat.xor_comm]; exact pick (by rw [Nat.and_comm]; exact apart) hb ha

/-- The nodes of the first matchings. -/
def ones (B : Board) : Nat := mask 0 B.detectors ||| (mask 1 B.detectors ||| mask 2 B.detectors)

/-- Both nodes of an edge are in `M`, and if it is one of a first matching, the node that stands for it too. -/
def within (B : Board) (M e : Nat) : Bool := Nat.beq (B.turns e &&& M) (B.turns e) && (Nat.beq (B.turns e &&& ones B) 0 || Nat.beq (node B e &&& M) (node B e))

/-- No edge connects a node in `M` with one in `M'`. -/
structure Sides (B : Board) (M M' : Nat) : Prop where
  apart : M &&& M' = 0
  each : ((List.range B.graph.length).all fun e => within B M e || within B M' e) = true
  /-- An edge belongs to the first matchings or to the second ones. -/
  either : ((List.range B.graph.length).all fun e => Nat.beq (B.turns e &&& ones B) (B.turns e) || Nat.beq (B.turns e &&& ones B) 0) = true

/-- The edges of a set that are in `M`, or those that are not. -/
def on (B : Board) (M : Nat) (σ : Bool) (x : Choice) : Choice := fun e => x e && (within B M e == σ)

variable {B : Board} [good : B.Good] {M M' : Nat}

omit good in
theorem sum_and {val : Nat → Nat} {x : Choice} (h : ∀ e < B.graph.length, x e = true → val e &&& M = val e) : B.sum val x &&& M = B.sum val x := by
  unfold Board.sum
  have : ∀ l : List Nat, (∀ e ∈ l, x e = true → val e &&& M = val e) →
      xorAll l (fun e => if x e then val e else 0) &&& M = xorAll l fun e => if x e then val e else 0 := by
    intro l
    induction l with
    | nil => exact fun _ => Nat.zero_and _
    | cons e l ih =>
      intro h
      rw [xorAll_cons, Nat.and_xor_distrib_right, ih fun e m => h e (.tail _ m)]
      congr 1
      cases q : x e with
      | false => exact Nat.zero_and _
      | true => exact h e (.head _) q
  exact this _ fun e m => h e (List.mem_range.1 m)

omit good in
theorem sum_on {val : Nat → Nat} (x : Choice) : B.sum val x = B.sum val (on B M true x) ^^^ B.sum val (on B M false x) := by
  rw [← Board.sum_xor]
  congr 1; funext e
  unfold on; cases x e <;> cases within B M e <;> rfl

theorem weight_on (x : Choice) : B.graph.weight x = B.graph.weight (on B M true x) + B.graph.weight (on B M false x) := by
  rw [Board.weight_length, Board.weight_length, Board.weight_length]
  show tot _ _ = tot _ _ + tot _ _
  rw [← tot_add]
  refine tot_congr fun e _ => ?_
  show (if x e then _ else 0) = (if on B M true x e then _ else 0) + (if on B M false x e then _ else 0)
  unfold on; cases x e <;> cases within B M e <;> simp

omit good in
theorem sum_apart {val : Nat → Nat} {x : Choice} (h : ∀ e < B.graph.length, x e = true → val e &&& M = 0) : B.sum val x &&& M = 0 := by
  unfold Board.sum
  have : ∀ l : List Nat, (∀ e ∈ l, x e = true → val e &&& M = 0) → xorAll l (fun e => if x e then val e else 0) &&& M = 0 := by
    intro l
    induction l with
    | nil => exact fun _ => Nat.zero_and _
    | cons e l ih =>
      intro h
      rw [xorAll_cons, Nat.and_xor_distrib_right, ih fun e m => h e (.tail _ m), Nat.xor_zero]
      cases q : x e with
      | false => exact Nat.zero_and _
      | true => exact h e (.head _) q
  exact this _ fun e m => h e (List.mem_range.1 m)

omit good in
/-- What `within` says of an edge that is in a part, or that is not. -/
theorem Sides.says (S : Sides B M M') {x : Choice} {e : Nat} (he : e < B.graph.length) : (on B M true x e = true → x e = true ∧ within B M e = true) ∧ (on B M false x e = true → x e = true ∧ within B M' e = true) := by
  have := List.all_eq_true.1 S.each e (List.mem_range.2 he)
  unfold on
  cases q : within B M e <;> rw [q] at this <;> cases x e <;> simp_all

omit good in
theorem Sides.turns (S : Sides B M M') (x : Choice) :
    B.sum B.turns (on B M true x) &&& M = B.sum B.turns (on B M true x) ∧ B.sum B.turns (on B M false x) &&& M' = B.sum B.turns (on B M false x) := by
  have says {M e : Nat} (h : within B M e = true) : B.turns e &&& M = B.turns e := Nat.eq_of_beq_eq_true (Bool.and_eq_true_iff.1 h).1
  exact ⟨sum_and fun e he h => says ((S.says he).1 h).2, sum_and fun e he h => says ((S.says he).2 h).2⟩

/-- A lightest set for nodes of the first matchings has only edges of them. -/
theorem Sides.firsts (S : Sides B M M') (pos : ∀ e < B.graph.length, 0 < B.weight e) {t : Nat} (ht : t &&& ones B = t) {x : Choice} (best : B.graph.Best t x) {e : Nat} (he : e < B.graph.length)
    (xe : x e = true) : Nat.beq (B.turns e &&& ones B) 0 = false := by
  let y : Choice := fun e => x e && !Nat.beq (B.turns e &&& ones B) 0
  let z : Choice := fun e => x e && Nat.beq (B.turns e &&& ones B) 0
  have split : x = fun e => y e ^^ z e := by funext e; show x e = ((x e && !_) ^^ (x e && _)); cases x e <;> cases Nat.beq (B.turns e &&& ones B) 0 <;> rfl
  have hy : B.sum B.turns y &&& ones B = B.sum B.turns y := sum_and fun e he h => by
    have := List.all_eq_true.1 S.either e (List.mem_range.2 he)
    have h : (x e && !Nat.beq (B.turns e &&& ones B) 0) = true := h
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
    rw [h.2, Bool.or_false] at this
    exact Nat.eq_of_beq_eq_true this
  have hz : B.sum B.turns z &&& ones B = 0 := sum_apart fun e _ h => Nat.eq_of_beq_eq_true (Bool.and_eq_true_iff.1 h).2
  have sum := best.1
  rw [Board.syndrome_sum', split, Board.sum_xor] at sum
  have same : B.sum B.turns y = t := by rw [← ht, ← sum, Nat.and_xor_distrib_right, hy, hz, Nat.xor_zero]
  have least := best.2 y (by rw [Board.syndrome_sum']; exact same)
  have add : B.graph.weight x = B.graph.weight y + B.graph.weight z := by
    rw [Board.weight_length, Board.weight_length, Board.weight_length]
    show tot _ _ = tot _ _ + tot _ _
    rw [← tot_add]
    refine tot_congr fun e _ => ?_
    show (if x e then _ else 0) = (if (x e && !_) then _ else 0) + (if (x e && _) then _ else 0)
    cases x e <;> cases Nat.beq (B.turns e &&& ones B) 0 <;> simp
  cases q : Nat.beq (B.turns e &&& ones B) 0 with
  | false => rfl
  | true =>
    have := Board.weight_without (x := z) he (by show (x e && _) = true; rw [xe, q]; rfl)
    have := pos e he
    omega

/-- The nodes that stand for the edges of a lightest first set. -/
theorem Sides.nodes (S : Sides B M M') (pos : ∀ e < B.graph.length, 0 < B.weight e) {t : Nat} (ht : t &&& ones B = t) {x : Choice} (best : B.graph.Best t x) :
    B.sum (node B) (on B M true x) &&& M = B.sum (node B) (on B M true x) ∧ B.sum (node B) (on B M false x) &&& M' = B.sum (node B) (on B M false x) := by
  have says {M e : Nat} (he : e < B.graph.length) (h : x e = true ∧ within B M e = true) : node B e &&& M = node B e := by
    have := (Bool.and_eq_true_iff.1 h.2).2
    rw [S.firsts pos ht best he h.1, Bool.false_or] at this
    exact Nat.eq_of_beq_eq_true this
  exact ⟨sum_and fun e he h => says he ((S.says he).1 h), sum_and fun e he h => says he ((S.says he).2 h)⟩

omit good in
theorem part_ones {a s : Nat} (ha : a < 3) : part B 0 a s &&& ones B = part B 0 a s := by
  unfold part ones
  rcases (by omega : a = 0 ∨ a = 1 ∨ a = 2) with rfl | rfl | rfl <;> refine Nat.eq_of_testBit_eq fun i => ?_ <;>
    simp only [Nat.testBit_and, Nat.testBit_or, Nat.mul_zero, Nat.zero_add] <;>
    cases s.testBit i <;> cases (mask 0 B.detectors).testBit i <;> cases (mask 1 B.detectors).testBit i <;> cases (mask 2 B.detectors).testBit i <;> rfl

/-- **A lightest set for both parts is one of each part.** -/
theorem Sides.best (S : Sides B M M') {a b : Nat} (ha : a &&& M = a) (hb : b &&& M' = b) {x : Choice} (best : B.graph.Best (a ^^^ b) x) :
    B.graph.Best a (on B M true x) ∧ B.graph.Best b (on B M false x) := by
  obtain ⟨tA, tB⟩ := S.turns x
  have same := best.1
  rw [Board.syndrome_sum', sum_on (M := M)] at same
  have hA : B.sum B.turns (on B M true x) = a := by rw [← pick S.apart tA tB, same, pick S.apart ha hb]
  have hB : B.sum B.turns (on B M false x) = b := by rw [← pick' S.apart tA tB, same, pick' S.apart ha hb]
  have w := weight_on (B := B) (M := M) x
  refine ⟨⟨by rw [Board.syndrome_sum']; exact hA, fun y hy => ?_⟩, ⟨by rw [Board.syndrome_sum']; exact hB, fun y hy => ?_⟩⟩
  · have := best.2 (fun e => y e ^^ on B M false x e) (by rw [Board.syndrome_sum', Board.sum_xor, hB, ← Board.syndrome_sum', hy])
    have := B.graph.weight_xor (x := y) (y := on B M false x)
    omega
  · have := best.2 (fun e => on B M true x e ^^ y e) (by rw [Board.syndrome_sum', Board.sum_xor, hA, ← Board.syndrome_sum', hy])
    have := B.graph.weight_xor (x := on B M true x) (y := y)
    omega

omit good in
theorem part_xor {l a s t : Nat} : part B l a (s ^^^ t) = part B l a s ^^^ part B l a t := Nat.and_xor_distrib_right ..

omit good in
theorem part_and {l a s : Nat} (h : s &&& M = s) : part B l a s &&& M = part B l a s := by
  unfold part; rw [Nat.and_assoc, Nat.and_comm _ M, ← Nat.and_assoc, h]

/-- The same for what is found for one color. -/
theorem Sides.found (S : Sides B M M') (pos : ∀ e < B.graph.length, 0 < B.weight e) {s t a : Nat} (ha : a < 3) (hs : s &&& M = s) (ht : t &&& M' = t) {E V : Choice} (F : Found B (s ^^^ t) a E V) :
    Found B s a (on B M true E) (on B M true V) ∧ Found B t a (on B M false E) (on B M false V) := by
  have first := F.first
  obtain ⟨nA, nB⟩ := S.nodes pos (part_ones ha) first
  rw [part_xor] at first
  obtain ⟨eA, eB⟩ := S.best (part_and hs) (part_and ht) first
  have second := F.second
  rw [part_xor, pairs_sum, sum_on (M := M), show ∀ a b c d : Nat, a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) from fun a b c d => by
    rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc], ← pairs_sum, ← pairs_sum] at second
  have both {a b M : Nat} (ha : a &&& M = a) (hb : b &&& M = b) : (a ^^^ b) &&& M = a ^^^ b := by rw [Nat.and_xor_distrib_right, ha, hb]
  obtain ⟨vA, vB⟩ := S.best (both (part_and hs) (pairs_sum ▸ nA)) (both (part_and ht) (pairs_sum ▸ nB)) second
  exact ⟨⟨eA, vA⟩, ⟨eB, vB⟩⟩

/-! ## What the kernel knows of one part -/

/-- For each color what the second sets weigh and flip. -/
abbrev Kind := List (Nat × Nat) × List (Nat × Nat) × List (Nat × Nat)

/-- For one syndrome `s` of a part: all that can be found is in `k`, and there are sets that weigh at most `top`. -/
structure Knows (B : Board) (top s : Nat) (k : Kind) : Prop where
  first : ∀ a < 3, ∃ x, B.graph.syndrome x = part B 0 a s ∧ B.graph.weight x ≤ top
  second : ∀ a < 3, ∀ E, B.graph.Best (part B 0 a s) E → ∃ x, B.graph.syndrome x = part B 1 a s ^^^ pairs B E ∧ B.graph.weight x ≤ top
  found : ∀ E V, (Found B s 0 E V → (B.graph.weight V, B.graph.observables V) ∈ k.1) ∧ (Found B s 1 E V → (B.graph.weight V, B.graph.observables V) ∈ k.2.1) ∧
    (Found B s 2 E V → (B.graph.weight V, B.graph.observables V) ∈ k.2.2)

/-- For each color the weight of a lightest first set, and the weights that lightest second sets can have. -/
abbrev Hint := (Nat × List Nat) × (Nat × List Nat) × (Nat × List Nat)

/-- **The check** for one syndrome of a part.  `f` has the masks of the first layers, and `g` those of the second ones. -/
noncomputable def knows (I J : Finder) (m n top : Nat) (f g : Nat × Nat × Nat) (s : Nat) (h : Hint) (k : Kind) : Bool :=
  Bool.rec false (Bool.rec false (fine I J m n top (Nat.land s f.2.2) (Nat.land s g.2.2) h.2.2.1 h.2.2.2 k.2.2) (fine I J m n top (Nat.land s f.2.1) (Nat.land s g.2.1) h.2.1.1 h.2.1.2 k.2.1))
    (fine I J m n top (Nat.land s f.1) (Nat.land s g.1) h.1.1 h.1.2 k.1)

theorem knows_sound {I J : Finder} {m n top s : Nat} {f g : Nat × Nat × Nat} {h : Hint} {k : Kind} (first : I.Right B (node B)) (second : J.Right B B.flips) (pos : 0 < m)
    (least : ∀ e < B.graph.length, m ≤ B.weight e) (room : top ≤ n * m) (hf : f = (mask 0 B.detectors, mask 1 B.detectors, mask 2 B.detectors))
    (hg : g = (mask 4 B.detectors, mask 5 B.detectors, mask 6 B.detectors)) (ok : knows I J m n top f g s h k = true) : Knows B top s k := by
  subst hf hg
  obtain ⟨h0, ok⟩ := of_and ok
  obtain ⟨h1, h2⟩ := of_and ok
  have c0 := fine_sound first second pos least room h0
  have c1 := fine_sound first second pos least room h1
  have c2 := fine_sound first second pos least room h2
  refine ⟨fun a ha => ?_, fun a ha => ?_, fun E V => ⟨fun F => (c0.2 E F.first).2 V F.second, fun F => (c1.2 E F.first).2 V F.second, fun F => (c2.2 E F.first).2 V F.second⟩⟩
  · rcases (by omega : a = 0 ∨ a = 1 ∨ a = 2) with rfl | rfl | rfl
    · exact c0.1
    · exact c1.1
    · exact c2.1
  · rcases (by omega : a = 0 ∨ a = 1 ∨ a = 2) with rfl | rfl | rfl
    · exact fun E best => (c0.2 E best).1
    · exact fun E best => (c1.2 E best).1
    · exact fun E best => (c2.2 E best).1

/-- One of each list, together. -/
def both (l l' : List (Nat × Nat)) : List (Nat × Nat) := l.flatMap fun r => l'.map fun r' => (Nat.add r.1 r'.1, Nat.xor r.2 r'.2)

/-- The answers that are possible for two parts. -/
def join (k k' : Kind) : List Nat := answers [both k.1 k'.1, both k.2.1 k'.2.1, both k.2.2 k'.2.2]

/-- **Both parts together**: the six matchings fit, and every chosen answer is in the list. -/
theorem Sides.join [Limits] (S : Sides B M M') {m top s t : Nat} {k k' : Kind} (hs : s &&& M = s) (ht : t &&& M' = t) (pairs : B.Pairs) (one : 0 < m) (least : ∀ e < B.graph.length, m ≤ B.weight e)
    (few : 4 * top ≤ cap * m) (short : 2 * top < long) (A : Knows B top s k) (A' : Knows B top t k') :
    Fits B cap (s ^^^ t) ∧ ∀ w c, Chosen B (s ^^^ t) 3 w c → c ∈ Color.join k k' := by
  have pos : ∀ e < B.graph.length, 0 < B.weight e := fun e he => Nat.lt_of_lt_of_le one (least e he)
  have two {a b : Nat} (h : ∃ x, B.graph.syndrome x = a ∧ B.graph.weight x ≤ top) (h' : ∃ x, B.graph.syndrome x = b ∧ B.graph.weight x ≤ top) : Fit B cap (a ^^^ b) := by
    obtain ⟨x, hx, wx⟩ := h
    obtain ⟨y, hy, wy⟩ := h'
    have same : B.graph.syndrome (fun e => x e ^^ y e) = a ^^^ b := by rw [Board.syndrome_sum', Board.sum_xor, ← Board.syndrome_sum', ← Board.syndrome_sum', hx, hy]
    have w := B.graph.weight_xor (x := x) (y := y)
    have o := Blossom.ones_weight pairs least fun e => x e ^^ y e
    rw [same] at o
    exact ⟨Nat.le_of_mul_le_mul_right (Nat.le_trans o (by omega)) one, _, same, by omega⟩
  refine ⟨⟨pos, fun a ha => ?_, fun a ha E best => ?_⟩, fun w c => ?_⟩
  · rw [part_xor]; exact two (A.first a ha) (A'.first a ha)
  · rw [part_xor] at best
    obtain ⟨eA, eB⟩ := S.best (part_and hs) (part_and ht) best
    rw [part_xor, pairs_sum, sum_on (M := M), show ∀ a b c d : Nat, a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) from fun a b c d => by
      rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc], ← pairs_sum, ← pairs_sum]
    exact two (A.second a ha _ eA) (A'.second a ha _ eB)
  · refine answers_of rfl fun a ha' E V F => ?_
    have ha : a < 3 := ha'
    obtain ⟨fA, fB⟩ := S.found pos ha hs ht F
    have sum {l l' : List (Nat × Nat)} (h : (B.graph.weight (on B M true V), B.graph.observables (on B M true V)) ∈ l)
        (h' : (B.graph.weight (on B M false V), B.graph.observables (on B M false V)) ∈ l') : (B.graph.weight V, B.graph.observables V) ∈ both l l' := by
      refine List.mem_flatMap.2 ⟨_, h, List.mem_map.2 ⟨_, h', Prod.ext (weight_on V).symm ?_⟩⟩
      show B.graph.observables _ ^^^ B.graph.observables _ = _
      rw [Board.observables_sum, Board.observables_sum, Board.observables_sum, ← sum_on]
    have known := A.found (on B M true E) (on B M true V)
    have known' := A'.found (on B M false E) (on B M false V)
    rcases (by omega : a = 0 ∨ a = 1 ∨ a = 2) with rfl | rfl | rfl
    · exact sum (known.1 fA) (known'.1 fB)
    · exact sum (known.2.1 fA) (known'.2.1 fB)
    · exact sum (known.2.2 fA) (known'.2.2 fB)

end DecoderProof.IR.Named.Color
