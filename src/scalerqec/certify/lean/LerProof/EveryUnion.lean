import LerProof.EveryApart
import LerProof.EveryOnce
/-!
# How likely it is that a curve is alone

The errors that spoil `Lonely` are lists: a chain from side to side, one arc between two places of the curve or from such a place to a side (`sources`), or several arcs together.
Each list has a probability, and what an arc may lose depends only on the levels between its two ends (`Curve.limit`).  So (`lonely_le`)

    ℙ[ `K` is alone ]  ≥  ℙ[T] · ℙ[ nothing close to the curve ] · (1 - Σ one arc - Σ several arcs - Σ chains)

Several arcs `A` with the losses `ℓ` are counted by the factor `τ ^ (Σ ℓ + s - gain A) ≥ 1`, with `τ < 1`, which is a product over the arcs for each pair of levels.  An arc between
two others costs a factor `θ` that is small, so the sum is that over two arcs, times `1 / (1 - θ)`.
-/
namespace LerProof
open DecoderProof
open Net (edges)
open Memory (add_le)

variable {N : Net} {α : Type} {S : Ways N α} {lev : Nat → Nat} {d : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## The places of a curve -/

/-- All pairs of members, the first one not after the second one. -/
def pairsOf {β : Type} : List β → List (β × β)
  | [] => []
  | a :: l => (a :: l).map (fun b => (a, b)) ++ pairsOf l

theorem mem_pairsOf {β : Type} {l : List β} {a b : β} (ha : a ∈ l) (hb : b ∈ l) : (a, b) ∈ pairsOf l ∨ (b, a) ∈ pairsOf l := by
  induction l with
  | nil => cases ha
  | cons c l ih =>
    simp only [pairsOf, List.mem_append, List.mem_map]
    by_cases ea : a = c
    · exact .inl (.inl ⟨b, hb, by rw [ea]⟩)
    · by_cases eb : b = c
      · exact .inr (.inl ⟨a, ha, by rw [eb]⟩)
      · exact (ih ((List.mem_cons.1 ha).resolve_left ea) ((List.mem_cons.1 hb).resolve_left eb)).imp .inr .inr

theorem pairsOf_mem {β : Type} {l : List β} {e : β × β} (h : e ∈ pairsOf l) : e.1 ∈ l ∧ e.2 ∈ l := by
  induction l with
  | nil => cases h
  | cons c l ih =>
    simp only [pairsOf, List.mem_append, List.mem_map] at h
    rcases h with ⟨b, hb, rfl⟩ | h
    · exact ⟨List.mem_cons_self, hb⟩
    · exact ⟨.tail _ (ih h).1, .tail _ (ih h).2⟩

theorem pairsOf_map {β γ : Type} (f : β → γ) (l : List β) : pairsOf (l.map f) = (pairsOf l).map fun e => (f e.1, f e.2) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [pairsOf, ih]

theorem pairsOf_rises {β : Type} {R : β → β → Prop} (refl : ∀ a, R a a) {l : List β} (h : l.Pairwise R) : ∀ e ∈ pairsOf l, R e.1 e.2 := by
  induction h with
  | nil => exact nofun
  | cons all _ ih =>
    intro e he
    simp only [pairsOf, List.mem_append, List.mem_map] at he
    rcases he with ⟨b, hb, rfl⟩ | he
    · rcases List.mem_cons.1 hb with rfl | hb
      · exact refl _
      · exact all _ hb
    · exact ih e he

namespace Curve
variable (K : Curve N lev d)

/-- The additional step is on level `l`. -/
def twice (l : Nat) : Bool := K.extra.elim false fun e => e.1 == l

/-- The places of the curve between the two sides. -/
def places : List Nat := (List.range' 1 (d - 1)).flatMap fun l => (if K.twice l then [K.hi (l - 1)] else []) ++ [K.lo l]

/-- Their levels. -/
def heights : List Nat := (List.range' 1 (d - 1)).flatMap fun l => (if K.twice l then [l] else []) ++ [l]

variable {K}

theorem places_inner {a : Nat} (h : a ∈ K.places) : a < N.n ∧ 1 ≤ lev a ∧ lev a < d ∧ K.Place a := by
  obtain ⟨l, hl, h⟩ := List.mem_flatMap.1 h
  have := List.mem_range'_1.1 hl
  have low := K.low l (by omega)
  have high := K.high (l - 1) (by omega)
  have inner := K.inner (l - 1) (by omega)
  rw [show l - 1 + 1 = l by omega] at inner high
  rcases List.mem_append.1 h with h | h
  · split at h
    · obtain rfl := List.mem_singleton.1 h; exact ⟨inner.1, by omega, by omega, l - 1, by omega, .inr rfl⟩
    · cases h
  · obtain rfl := List.mem_singleton.1 h; exact ⟨inner.2, by omega, by omega, l, by omega, .inl rfl⟩

theorem place_mem {a : Nat} (h : K.Place a) (ha : a < N.n) : a ∈ K.places := by
  have low (l : Nat) (h₁ : 1 ≤ l) (h₂ : l < d) : K.lo l ∈ K.places :=
    List.mem_flatMap.2 ⟨l, List.mem_range'_1.2 (by omega), List.mem_append_right _ (List.mem_singleton_self _)⟩
  obtain ⟨l, hl, rfl | rfl⟩ := h
  · rcases K.lo_ok hl with h | ⟨-, h⟩
    · refine low l (Nat.pos_of_ne_zero fun z => ?_) hl
      subst z; rw [K.begins] at ha; simp only [Net.near] at ha; omega
    · rw [h] at ha; simp only [Net.near] at ha; omega
  · rcases K.hi_ok hl with h | ⟨-, h⟩
    · have lt : l + 1 < d := by
        refine Nat.lt_of_le_of_ne hl fun e => ?_
        rw [K.ends l e] at h; simp only [Net.far] at h; omega
      rcases K.link l lt with e | ⟨i, e, -⟩
      · rw [e]; exact low _ (by omega) lt
      · refine List.mem_flatMap.2 ⟨l + 1, List.mem_range'_1.2 (by omega), List.mem_append_left _ ?_⟩
        rw [twice, e]; simp
    · rw [h] at ha; simp only [Net.far] at ha; omega

theorem places_heights : K.places.map lev = K.heights := by
  rw [places, heights, List.map_flatMap]
  have same {β γ : Type} {l : List β} {f g : β → List γ} (h : ∀ a ∈ l, f a = g a) : l.flatMap f = l.flatMap g := by
    rw [List.flatMap_def, List.flatMap_def, List.map_congr_left h]
  refine same fun l hl => ?_
  have := List.mem_range'_1.1 hl
  have low := K.low l (by omega)
  have high := K.high (l - 1) (by omega)
  rw [show l - 1 + 1 = l by omega] at high
  split <;> simp [low, high]

theorem heights_rise : K.heights.Pairwise (· ≤ ·) := by
  have : ∀ n s, ((List.range' s n).flatMap fun l => (if K.twice l then [l] else []) ++ [l]).Pairwise (· ≤ ·) := by
    intro n
    induction n with
    | zero => exact fun _ => .nil
    | succ n ih =>
      intro s
      rw [List.range'_succ, List.flatMap_cons]
      refine List.pairwise_append.2 ⟨by split <;> simp, ih (s + 1), fun a ha b hb => ?_⟩
      obtain ⟨l, hl, hb⟩ := List.mem_flatMap.1 hb
      have := List.mem_range'_1.1 hl
      have : a = s := by revert ha; split <;> simp
      have : b = l := by revert hb; split <;> simp
      omega
  exact this _ _

theorem places_rise : ∀ e ∈ pairsOf K.places, lev e.1 ≤ lev e.2 := by
  have := heights_rise (K := K)
  rw [← places_heights, List.pairwise_map] at this
  exact pairsOf_rises (R := fun a b => lev a ≤ lev b) (fun _ => Nat.le_refl _) this

end Curve

/-- The levels between two places. -/
theorem between_levels (l a b : Nat) : between lev l a b = decide (min (lev a) (lev b) ≤ l ∧ l < max (lev a) (lev b)) := by
  rw [between]
  by_cases h₁ : l < lev a <;> by_cases h₂ : l < lev b <;> simp only [h₁, h₂, decide_true, decide_false] <;> symm <;> simp <;> omega

/-! ## The arcs of a curve -/

/-- All arcs between two levels. -/
abbrev Source := (Nat × Nat) × List (Int × List Nat)

variable (S) in
/-- The way to a place. -/
def toPlace (b : Nat) : Goal α := ⟨fun P => S.gap P (S.spot b), []⟩

theorem toPlace_fits {b : Nat} (hb : b < N.n) : (toPlace S b).Fits S b := ⟨fun _ _ => Nat.le_refl _, fun h => absurd hb h⟩

variable (S) in
/-- Two sides as goals. -/
structure Sides where
  near : Goal α
  far : Goal α
  near_fits : near.Fits S N.near
  far_fits : far.Fits S N.far

namespace Curve
variable (K : Curve N lev d) (G : Sides S) (ρ n : Nat)

/-- The arcs from the near side to a place of the curve. -/
def nears : List Source := K.places.map fun b => ((0, lev b), arcs S G.near ρ n (S.spot b))
/-- The arcs from a place of the curve to the far side. -/
def fars : List Source := K.places.map fun a => ((lev a, d), arcs S G.far ρ n (S.spot a))
/-- The arcs between two places of the curve. -/
def mids : List Source := (pairsOf K.places).map fun e => ((lev e.1, lev e.2), arcs S (toPlace S e.2) ρ n (S.spot e.1))

variable {K G ρ n}

theorem _root_.LerProof.Path.all {a b : Nat} {T : List Dart} (h : Path N a T b) : ∀ t ∈ T, N.joins t.i t.a t.b = true ∧ t.a < N.n := by
  induction T generalizing a with
  | nil => exact nofun
  | cons t T ih => exact List.forall_mem_cons.2 ⟨⟨h.2.1, h.2.2.1⟩, ih h.2.2.2⟩

/-- **Every arc is one of these.** -/
theorem arc_source (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) {F : Nat → Bool} (away : ∀ i, F i = true → ¬K.Close S ρ i) {p : Piece} (arc : Arc N K.Place F p)
    (part : p.a = N.near → p.b ≠ N.far) (few : (p.errors F).length ≤ n) :
    ∃ s, (s ∈ K.nears G ρ n ∧ p.a = N.near ∨ s ∈ K.fars G ρ n ∧ p.b = N.far ∨ s ∈ K.mids (S := S) ρ n) ∧
      s.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧ ∃ t ∈ s.2, (t.2 = p.errors F ∨ t.2 = (p.errors F).reverse) ∧ t.1 ≤ cost N F p.T := by
  obtain ⟨walk, start, stop, some⟩ := arc
  have inner {a : Nat} (h : K.Place a) (h₁ : a ≠ N.near) (h₂ : a ≠ N.far) : a < N.n := by
    obtain ⟨l, hl, rfl | rfl⟩ := h
    · rcases K.lo_ok hl with h | ⟨-, h⟩
      · exact h
      · exact absurd h h₁
    · rcases K.hi_ok hl with h | ⟨-, h⟩
      · exact h
      · exact absurd h h₂
  have far {a g : Nat} {T : List Dart} (h : K.Place a) (ha : a < N.n) (path : Path N a T g) : ∀ t ∈ T, F t.i = true → ρ ≤ S.gap (S.spot a) (S.spot t.a) := fun t ht on => by
    obtain ⟨join, lt⟩ := path.all t ht
    exact Nat.not_lt.1 fun c => away _ on ⟨a, h, ha, t.a, t.b, join, lt, c⟩
  have here (a : Nat) : a < N.n → S.gap (S.spot a) (S.spot a) ≤ 0 := fun _ => Nat.le_of_eq (S.gap_self _)
  have near_le : N.near ≤ N.near := Nat.le_refl _
  by_cases ha : p.a = N.near
  · -- from the near side
    have hb := inner stop (fun e => ?_) (part ha)
    · have path := walk_turn walk ok (part ha)
      rw [ha] at path
      obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) G.near_fits (ρ := ρ) (n := n) path (by rw [turn_edges, List.length_reverse]; exact few)
        (by rw [turn_edges, ne_eq, List.reverse_eq_nil_iff]; exact some) (far stop hb path) (here _)
      rw [turn_edges] at e
      rw [turn_cost] at le
      refine ⟨_, .inl ⟨List.mem_map.2 ⟨p.b, K.place_mem stop hb, rfl⟩, ha⟩, ?_, t, ht, .inr e, by simpa using le⟩
      rw [ha, bottom]; simp
    · -- no walk leads back to the near side
      have : ∀ {T : List Dart} {a : Nat}, N.Walk a T N.near → T = [] := by
        intro T
        induction T with
        | nil => exact fun _ => rfl
        | cons t T ih => intro a h; obtain rfl := ih h.2.2; exact absurd h.2.2 h.1.2.2.2
      rw [e] at walk
      rw [Piece.errors, this walk] at some; exact some rfl
  · by_cases hb : p.b = N.far
    · -- to the far side
      have le_near : p.a ≤ N.near := by
        obtain ⟨l, hl, e | e⟩ := start <;> rw [e]
        · have := K.lo_ok hl; simp only [Net.near] at *; omega
        · have := K.hi_ok hl; simp only [Net.near, Net.far] at *; omega
      have h : p.a < N.n := inner start ha fun e => by
        rw [e] at walk
        rw [Piece.errors, (walk_far walk).1] at some; exact some rfl
      have path := walk_path walk le_near ok ha
      rw [hb] at path
      obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) G.far_fits (ρ := ρ) (n := n) path few some (far start h path) (here _)
      refine ⟨_, .inr (.inl ⟨List.mem_map.2 ⟨p.a, K.place_mem start h, rfl⟩, hb⟩), ?_, t, ht, .inl e, by simpa using le⟩
      have := (places_inner (K.place_mem start h)).2.2.1
      rw [hb, top, Nat.min_eq_left (by omega), Nat.max_eq_right (by omega)]
    · -- between two places
      have h : p.a < N.n := inner start ha fun e => by
        rw [e] at walk
        exact hb (walk_far walk).2
      have h' : p.b < N.n := inner stop (fun e => by
        have : ∀ {T : List Dart} {a : Nat}, N.Walk a T N.near → T = [] := by
          intro T
          induction T with
          | nil => exact fun _ => rfl
          | cons t T ih => intro a h; obtain rfl := ih h.2.2; exact absurd h.2.2 h.1.2.2.2
        rw [e] at walk
        rw [Piece.errors, this walk] at some; exact some rfl) hb
      rcases mem_pairsOf (K.place_mem start h) (K.place_mem stop h') with m | m
      · have path := walk_path walk (by simp only [Net.near]; omega) ok ha
        obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) (toPlace_fits h') (ρ := ρ) (n := n) path few some (far start h path) (here _)
        refine ⟨_, .inr (.inr (List.mem_map.2 ⟨_, m, rfl⟩)), ?_, t, ht, .inl e, by simpa using le⟩
        have := places_rise _ m
        simp only at this ⊢; rw [Nat.min_eq_left this, Nat.max_eq_right this]
      · have path := walk_turn walk ok hb
        obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) (toPlace_fits h) (ρ := ρ) (n := n) path (by rw [turn_edges, List.length_reverse]; exact few)
          (by rw [turn_edges, ne_eq, List.reverse_eq_nil_iff]; exact some) (far stop h' path) (here _)
        rw [turn_edges] at e
        rw [turn_cost] at le
        refine ⟨_, .inr (.inr (List.mem_map.2 ⟨_, m, rfl⟩)), ?_, t, ht, .inr e, by simpa using le⟩
        have := places_rise _ m
        simp only at this ⊢; rw [Nat.min_eq_right this, Nat.max_eq_left this]

end Curve

/-! ## What the arcs may lose -/

/-- The level `l` is between the levels `A` and `B`. -/
def inside (l : Nat) (e : Nat × Nat) : Bool := decide (e.1 ≤ l ∧ l < e.2)

/-- What the levels between two levels weigh. -/
def width (d : Nat) (y : Nat → Nat) (e : Nat × Nat) : Int := lsum d fun l => if inside l e then (y l : Int) else 0

namespace Curve
variable (K : Curve N lev d) (y : Nat → Nat) (c : Int)

/-- What the levels say that `o` has, positive for `T` and negative for `C'`. -/
def worth (o : Nat → Bool) : Int := lsum d fun l => if o l then K.side y l else 0

/-- The arc is between two errors of `T`. -/
def Tied (e : Nat × Nat) : Prop := e.1 < e.2 ∧ (e.1 = 0 ∨ K.err (e.1 - 1) = true) ∧ (e.2 = d ∨ K.err e.2 = true) ∧ (e.2 = d → ∃ l < d, e.1 ≤ l ∧ K.err l = true)

instance (e : Nat × Nat) : Decidable (K.Tied e) := by unfold Tied; infer_instance

/-- **What one arc between two levels may lose.** -/
def limit (e : Nat × Nat) : Int :=
  if K.Tied e then max (K.worth y (inside · e) - K.slack y) (K.tie c y e.1 e.2) else K.worth y (inside · e) - K.slack y

variable {K y c}

theorem bad_limit {z : Choice} {p : Piece} (top : lev N.far = d) (bottom : lev N.near = 0) (h : K.Bad c y z p) :
    (p.a = N.near ∧ p.b = N.far ∧ (edges p.T).Nodup ∧ cost N (besides z K.errors) p.T ≤ 0) ∨
      (p.a = N.near → p.b ≠ N.far) ∧ cost N (besides z K.errors) p.T ≤ K.limit y c (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) := by
  obtain ⟨-, -, h | ⟨part, h⟩⟩ := h
  · exact .inl h
  · refine .inr ⟨part, ?_⟩
    have gains : gain K y [p] = K.worth y (inside · (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b))) := by
      refine lsum_congr fun l _ => ?_
      rw [flips_cons]
      show (if (between lev l p.a p.b ^^ false) = true then _ else _) = _
      rw [Bool.xor_false, between_levels]; rfl
    have low : K.worth y (inside · (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b))) - K.slack y ≤ K.limit y c (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) := by
      unfold limit; split <;> omega
    rcases h with h | ⟨a, b, ab, hb, left, right, own, ha, hb', h⟩
    · rw [gains] at h; omega
    · have la : lev p.a = a := by
        rw [ha, reach]
        split
        · next e => rw [bottom, e]
        · rw [K.high (a - 1) (by omega)]; omega
      have lb : lev p.b = b := by
        rw [hb', leave]
        split
        · next e => exact K.low b e
        · rw [top]; omega
      rw [la, lb, Nat.min_eq_left (by omega), Nat.max_eq_right (by omega), limit, if_pos ⟨ab, left, right, own⟩]
      simp only; omega

end Curve

/-! ## Several arcs -/

/-- An arc with its levels. -/
abbrev Item := (Nat × Nat) × (Int × List Nat)

/-- All arcs of these sources. -/
def items (s : List Source) : List Item := s.flatMap fun s => s.2.map fun t => (s.1, t)

/-- All lists with `k` members. -/
def power {β : Type} (l : List β) : Nat → List (List β)
  | 0 => [[]]
  | k + 1 => l.flatMap fun a => (power l k).map (a :: ·)

theorem mem_power {β : Type} {l M : List β} (h : ∀ a ∈ M, a ∈ l) : M ∈ power l M.length := by
  induction M with
  | nil => exact List.mem_singleton_self _
  | cons a M ih =>
    obtain ⟨ha, h⟩ := List.forall_mem_cons.1 h
    exact List.mem_flatMap.2 ⟨a, ha, List.mem_map.2 ⟨M, ih h, rfl⟩⟩

/-- An odd number of these arcs has level `l` between its ends. -/
def parity (A : List Item) (l : Nat) : Bool := A.foldr (fun i b => inside l i.1 ^^ b) false

/-- All errors of these arcs. -/
def allErrors (A : List Item) : List Nat := A.flatMap fun i => i.2.2

section
variable {q : Nat → Rat} {τ σ : Rat} {y : Nat → Nat} {L : Int}

/-- The probability of an arc times `τ` for each unit that it loses more than `L`, if it loses less than its levels weigh. -/
def tilt (d : Nat) (q : Nat → Rat) (τ : Rat) (y : Nat → Nat) (L : Int) (i : Item) : Rat :=
  if L ≤ i.2.1 ∧ i.2.1 < width d y i.1 then τ ^ (i.2.1 - L).toNat * wgt q i.2.2 else 0

theorem tilt_nonneg (q₀ : ∀ i, 0 ≤ q i) (τ₀ : 0 ≤ τ) (i : Item) : 0 ≤ tilt d q τ y L i := by
  unfold tilt
  split
  · exact Rat.mul_nonneg (Rat.pow_nonneg τ₀) (wgt_nonneg q₀ _)
  · exact Rat.le_refl

/-- The product over several arcs. -/
def tilts (d : Nat) (q : Nat → Rat) (τ : Rat) (y : Nat → Nat) (L : Int) (A : List Item) : Rat := A.foldr (fun i r => tilt d q τ y L i * r) 1

theorem tilts_nonneg (q₀ : ∀ i, 0 ≤ q i) (τ₀ : 0 ≤ τ) (A : List Item) : 0 ≤ tilts d q τ y L A := by
  induction A with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons i A ih => exact Rat.mul_nonneg (tilt_nonneg q₀ τ₀ i) ih

theorem tilts_append (A B : List Item) : tilts d q τ y L (A ++ B) = tilts d q τ y L A * tilts d q τ y L B := by
  induction A with
  | nil => exact (Rat.one_mul _).symm
  | cons i A ih => show _ * tilts d q τ y L (A ++ B) = _ * _ * _; rw [ih, Rat.mul_assoc]; rfl

theorem tilts_eq {A : List Item} (h : ∀ i ∈ A, L ≤ i.2.1 ∧ i.2.1 < width d y i.1) :
    tilts d q τ y L A = τ ^ (isum A fun i => i.2.1 - L).toNat * wgt q (allErrors A) ∧ 0 ≤ isum A fun i => i.2.1 - L := by
  induction A with
  | nil => exact ⟨by show (1 : Rat) = τ ^ 0 * 1; rw [Rat.pow_zero, Rat.one_mul], Int.le_refl _⟩
  | cons i A ih =>
    obtain ⟨hi, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨e, pos⟩ := ih h
    refine ⟨?_, by rw [isum_cons]; omega⟩
    show tilt d q τ y L i * tilts d q τ y L A = _
    rw [e, tilt, if_pos hi, isum_cons, show allErrors (i :: A) = i.2.2 ++ allErrors A from List.flatMap_cons, wgt_append, show (i.2.1 - L + isum A fun i => i.2.1 - L).toNat =
      (i.2.1 - L).toNat + (isum A fun i => i.2.1 - L).toNat by omega, pow_add]
    grind

variable (K : Curve N lev d)

/-- What several arcs with these levels may lose more than `k L`. -/
def room (K : Curve N lev d) (y : Nat → Nat) (L : Int) (o : Nat → Bool) (k : Nat) : Nat := (K.worth y o - K.slack y - k * L).toNat

/-- One more arc. -/
theorem room_more (o : Nat → Bool) (e : Nat × Nat) (k : Nat) :
    room K y L (fun l => inside l e ^^ o l) (k + 1) ≤ room K y L o k + (width d y e - L).toNat := by
  have more : K.worth y (fun l => inside l e ^^ o l) ≤ K.worth y o + width d y e := by
    rw [Curve.worth, Curve.worth, width, ← lsum_add]
    refine lsum_le fun l _ => ?_
    rw [Curve.side]
    generalize inside l e = a, o l = b
    cases a <;> cases b <;> cases K.err l <;> simp <;> omega
  have pos : 0 ≤ width d y e := lsum_nonneg fun l _ => by split <;> omega
  rw [room, room, Int.natCast_add, Int.add_mul]
  simp only [Int.natCast_one, Int.one_mul]
  omega

private theorem pow_mono' {σ : Rat} (h : 1 ≤ σ) {m n : Nat} (le : m ≤ n) : σ ^ m ≤ σ ^ n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le le
  rw [pow_add]
  have a : 0 ≤ σ ^ m := Rat.pow_nonneg (by grind)
  have b : 1 ≤ σ ^ k := by
    clear a le
    induction k with
    | zero => rw [Rat.pow_zero]; exact Rat.le_refl
    | succ k ih => rw [Rat.pow_succ]; have := Rat.mul_nonneg (show 0 ≤ σ ^ k - 1 by grind) (show 0 ≤ σ - 1 by grind); grind
  have := Rat.mul_le_mul_of_nonneg_left b a
  grind

variable {K}

/-- **The arcs between the first and the last one**: each costs the factor `θ`. -/
theorem power_le (q₀ : ∀ i, 0 ≤ q i) (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) {B : List Item} {θ : Rat} (θ₀ : 0 ≤ θ) (small : (rsum B fun i => tilt d q τ y L i * σ ^ (width d y i.1 - L).toNat) ≤ θ) (k : Nat) :
    ∀ (o : Nat → Bool) (j : Nat), (rsum (power B k) fun M => tilts d q τ y L M * σ ^ room K y L (fun l => parity M l ^^ o l) (j + k)) ≤ θ ^ k * σ ^ room K y L o j := by
  induction k with
  | zero =>
    intro o j
    rw [power, rsum_cons, rsum_nil, Rat.add_zero, Rat.pow_zero]
    have : (fun l => parity [] l ^^ o l) = o := funext fun l => Bool.false_xor _
    rw [this]; exact Rat.le_refl
  | succ k ih =>
    intro o j
    rw [power, rsum_flatMap, Rat.pow_succ]
    have s₀ : 0 ≤ σ ^ room K y L o j := Rat.pow_nonneg (by grind)
    have t₀ : 0 ≤ θ ^ k := Rat.pow_nonneg θ₀
    have step (i : Item) : (rsum ((power B k).map (i :: ·)) fun M => tilts d q τ y L M * σ ^ room K y L (fun l => parity M l ^^ o l) (j + (k + 1))) ≤
        (tilt d q τ y L i * σ ^ (width d y i.1 - L).toNat) * (θ ^ k * σ ^ room K y L o j) := by
      rw [rsum_map]
      have t := tilt_nonneg (d := d) (τ := τ) (y := y) (L := L) q₀ τ₀ i
      have eq : (rsum (power B k) fun M => tilts d q τ y L (i :: M) * σ ^ room K y L (fun l => parity (i :: M) l ^^ o l) (j + (k + 1))) =
          tilt d q τ y L i * rsum (power B k) fun M => tilts d q τ y L M * σ ^ room K y L (fun l => parity M l ^^ (inside l i.1 ^^ o l)) (j + 1 + k) := by
        rw [← rsum_mul]
        refine rsum_congr fun M _ => ?_
        have : (fun l => parity (i :: M) l ^^ o l) = fun l => parity M l ^^ (inside l i.1 ^^ o l) := funext fun l => by
          show ((inside l i.1 ^^ parity M l) ^^ o l) = _
          rw [Bool.xor_comm (inside l i.1), Bool.xor_assoc]
        rw [this, show j + (k + 1) = j + 1 + k by omega]
        show tilt d q τ y L i * tilts d q τ y L M * _ = _
        rw [Rat.mul_assoc]
      rw [eq]
      have := Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (ih (fun l => inside l i.1 ^^ o l) (j + 1)) (Rat.mul_le_mul_of_nonneg_left (pow_mono' σ₁ (room_more K o i.1 j)) t₀)) t
      refine Rat.le_trans this (le_of_same ?_)
      rw [pow_add]; grind
    refine Rat.le_trans (rsum_le fun i _ => step i) ?_
    have := Rat.mul_le_mul_of_nonneg_right small (Rat.mul_nonneg t₀ s₀)
    rw [Rat.mul_comm, ← rsum_mul] at this
    refine Rat.le_trans (le_of_same (rsum_congr fun i _ => Rat.mul_comm _ _)) (Rat.le_trans this (le_of_same ?_))
    grind

/-- The arcs of a list, one, several, one. -/
def combos (A B C : List Item) (k : Nat) : List (List Item) := A.flatMap fun f => (power B k).flatMap fun M => C.map fun g => [f] ++ (M ++ [g])

theorem parity_append (A B : List Item) (l : Nat) : parity (A ++ B) l = (parity A l ^^ parity B l) := by
  induction A with
  | nil => simp [parity]
  | cons i A ih => show (inside l i.1 ^^ parity (A ++ B) l) = ((inside l i.1 ^^ parity A l) ^^ parity B l); rw [ih, Bool.xor_assoc]

theorem combos_le (q₀ : ∀ i, 0 ≤ q i) (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) {A B C : List Item} {θ : Rat} (θ₀ : 0 ≤ θ)
    (small : (rsum B fun i => tilt d q τ y L i * σ ^ (width d y i.1 - L).toNat) ≤ θ) (k : Nat) :
    (rsum (combos A B C k) fun M => tilts d q τ y L M * σ ^ room K y L (parity M) (2 + k)) ≤
      θ ^ k * rsum A fun f => rsum C fun g => tilt d q τ y L f * tilt d q τ y L g * σ ^ room K y L (fun l => inside l f.1 ^^ inside l g.1) 2 := by
  rw [combos, rsum_flatMap, ← rsum_mul]
  refine rsum_le fun f _ => ?_
  rw [rsum_flatMap, rsum_congr fun M _ => rsum_map _ _ _, rsum_comm, ← rsum_mul]
  refine rsum_le fun g _ => ?_
  have f₀ := tilt_nonneg (d := d) (τ := τ) (y := y) (L := L) q₀ τ₀ f
  have g₀ := tilt_nonneg (d := d) (τ := τ) (y := y) (L := L) q₀ τ₀ g
  have := Rat.mul_le_mul_of_nonneg_left (power_le (K := K) q₀ τ₀ σ₁ θ₀ small k (fun l => inside l f.1 ^^ inside l g.1) 2) (Rat.mul_nonneg f₀ g₀)
  rw [← rsum_mul] at this
  refine Rat.le_trans (le_of_same (rsum_congr fun M _ => ?_)) (Rat.le_trans this (le_of_same (by grind)))
  have p : parity ([f] ++ (M ++ [g])) = fun l => parity M l ^^ (inside l f.1 ^^ inside l g.1) := funext fun l => by
    rw [parity_append, parity_append]
    simp only [parity, List.foldr_cons, List.foldr_nil, Bool.xor_false]
    rw [← Bool.xor_assoc, ← Bool.xor_assoc, Bool.xor_comm (inside l f.1)]
  rw [p, tilts_append, tilts_append]
  have one (i : Item) : tilts d q τ y L [i] = tilt d q τ y L i := Rat.mul_one _
  rw [one, one]; grind
end

/-! ## All lists that spoil it -/

namespace Curve
variable (K : Curve N lev d) (G : Sides S) (ρ : Nat) (y : Nat → Nat) (c L : Int)

/-- Chains from side to side in which the errors weigh at least as much as the gaps. -/
def wholes (S : Ways N α) : List (List Nat) := ((S.starts N.m).filter fun w => decide (w.2 ≤ N.len w.1)).map (·.1)

/-- The arcs from the near side, to the far side, and between two places. -/
def sources : List Source := K.nears G ρ N.m ++ (K.fars G ρ N.m ++ K.mids (S := S) ρ N.m)

/-- One arc that loses at most what it may lose. -/
def singles : List (List Nat) := (K.sources G ρ).flatMap fun s => (s.2.filter fun t => decide (t.1 ≤ K.limit y c s.1)).map (·.2)

/-- Several arcs lose too little together. -/
def Low (A : List Item) : Prop := (∀ i ∈ A, L ≤ i.2.1 ∧ i.2.1 < width d y i.1) ∧ (isum A fun i => i.2.1) + K.slack y ≤ K.worth y (parity A)

open Classical in
/-- Several arcs that lose too little together. -/
noncomputable def severals : List (List Nat) := (List.range (N.m + 1)).flatMap fun k =>
  ((combos (items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)) k).filter fun A => decide (K.Low y L A)).map allErrors

variable {K G ρ y c L}

theorem cover_width {a b : Nat} : cover lev d y a b = width d y (min (lev a) (lev b), max (lev a) (lev b)) :=
  lsum_congr fun l _ => by rw [between_levels]; rfl

/-- The pieces of a list as items of the sources. -/
theorem pieces_items {F : Nat → Bool} {R : Piece → Prop} {B : List Item} (h : ∀ p, R p → ∃ i ∈ B, i.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧
      i.2.2.Perm (p.errors F) ∧ i.2.1 ≤ cost N F p.T ∧ L ≤ i.2.1) :
    ∀ {A : List Piece}, (∀ p ∈ A, R p ∧ cost N F p.T < cover lev d y p.a p.b) → ∃ I : List Item, I.length = A.length ∧ (∀ i ∈ I, i ∈ B) ∧ (allErrors I).Perm (A.flatMap (Piece.errors F)) ∧
      (isum I fun i => i.2.1) ≤ losses N F A ∧ (∀ l, parity I l = flips lev Piece.ends A l) ∧ ∀ i ∈ I, L ≤ i.2.1 ∧ i.2.1 < width d y i.1 := by
  intro A
  induction A with
  | nil => exact fun _ => ⟨[], rfl, nofun, .refl _, Int.le_refl _, fun _ => rfl, nofun⟩
  | cons p A ih =>
    intro all
    obtain ⟨⟨hp, less⟩, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨I, len, mem, perm, le, par, win⟩ := ih all
    obtain ⟨i, hi, levels, errs, le', low⟩ := h p hp
    refine ⟨i :: I, by simp [len], List.forall_mem_cons.2 ⟨hi, mem⟩, ?_, ?_, fun l => ?_, List.forall_mem_cons.2 ⟨⟨low, ?_⟩, win⟩⟩
    · rw [show allErrors (i :: I) = i.2.2 ++ allErrors I from List.flatMap_cons, List.flatMap_cons]; exact errs.append perm
    · rw [losses, isum_cons, isum_cons, ← losses]; omega
    · rw [flips_cons, ← par l]
      show (inside l i.1 ^^ parity I l) = _
      rw [levels]; exact congrArg (· ^^ _) (between_levels l p.a p.b).symm
    · rw [cover_width] at less; rw [levels]; omega
/-- Different numbers below `m` are at most `m` many. -/
private theorem length_le {l : List Nat} {m : Nat} (nodup : l.Nodup) (lt : ∀ i ∈ l, i < m) : l.length ≤ m := by
  induction m generalizing l with
  | zero => cases l with
    | nil => exact Nat.le_refl _
    | cons i l => exact absurd (lt i (by simp)) (Nat.not_lt_zero _)
  | succ m ih =>
    have := ih (l := l.erase m) (nodup.erase m) fun i hi => by
      have h₁ := lt i (List.mem_of_mem_erase hi)
      have h₂ : i ≠ m := fun e => by subst e; exact nodup.not_mem_erase hi
      omega
    rw [List.length_erase] at this
    split at this <;> omega

variable (K ρ) (S) in
open Classical in
/-- The other edges close to the curve. -/
noncomputable def around : List Nat := (List.range N.m).filter fun i => decide (K.Close S ρ i ∧ i ∉ K.errors)

/-- **If none of the lists is there, the curve is alone.** -/
theorem lonely_of_alone (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) (low : ∀ s ∈ K.sources G ρ, L ≤ K.limit y c s.1 + 1) {z : Choice}
    (h : Alone K.errors (K.around S ρ) (wholes S ++ (K.singles G ρ y c ++ K.severals G ρ y L)) z) : K.Lonely S ρ c y z := by
  classical
  obtain ⟨⟨on, off⟩, none⟩ := h
  have off (i : Nat) (h : K.Close S ρ i) (h' : i ∉ K.errors) : z i = false := by
    refine off i (List.mem_filter.2 ⟨List.mem_range.2 ?_, decide_eq_true ⟨h, h'⟩⟩)
    obtain ⟨_, _, _, _, _, join, _⟩ := h
    simp only [Net.joins] at join; grind
  let F := besides z K.errors
  have F_on {i : Nat} (h : F i = true) : z i = true ∧ i ∉ K.errors := by simpa [F, besides] using h
  have away (i : Nat) (h : F i = true) : ¬K.Close S ρ i := fun c => by
    have := off i c (F_on h).2; rw [(F_on h).1] at this; cases this
  -- no list has only errors
  have no {l : List Nat} (hl : l ∈ wholes S ++ (K.singles G ρ y c ++ K.severals G ρ y L)) (nodup : l.Nodup) (all : ∀ i ∈ l, F i = true) : False :=
    none l hl nodup (fun i hi => ⟨(F_on (all i hi)).2, fun m => away i (all i hi) (of_decide_eq_true (List.mem_filter.1 m).2).1⟩) fun i hi => (F_on (all i hi)).1
  have errs (p : Piece) : ∀ i ∈ p.errors F, F i = true := fun i hi => (List.mem_filter.1 hi).2
  have small {p : Piece} (arc : Arc N K.Place F p) (nodup : (p.errors F).Nodup) : (p.errors F).length ≤ N.m :=
    length_le nodup fun i hi => arc.walk.lt i (List.mem_filter.1 hi).1
  -- one arc
  have single {p : Piece} (arc : Arc N K.Place F p) (nodup : (p.errors F).Nodup) (part : p.a = N.near → p.b ≠ N.far) :
      ∃ s, (s ∈ K.nears G ρ N.m ∧ p.a = N.near ∨ s ∈ K.fars G ρ N.m ∧ p.b = N.far ∨ s ∈ K.mids (S := S) ρ N.m) ∧ s.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧
        ∃ t ∈ s.2, t.2.Perm (p.errors F) ∧ t.1 ≤ cost N F p.T ∧ K.limit y c s.1 < t.1 := by
    obtain ⟨s, hs, levels, t, ht, e, le⟩ := arc_source (G := G) ok top bottom away arc part (small arc nodup)
    have perm : t.2.Perm (p.errors F) := e.elim (fun e => e ▸ .refl _) fun e => e ▸ List.reverse_perm _
    refine ⟨s, hs, levels, t, ht, perm, le, Int.not_le.1 fun c => no (l := t.2) ?_ (perm.nodup_iff.2 nodup) fun i hi => errs p i (perm.mem_iff.1 hi)⟩
    refine List.mem_append_right _ (List.mem_append_left _ (List.mem_flatMap.2 ⟨s, ?_, List.mem_map.2 ⟨t, List.mem_filter.2 ⟨ht, decide_eq_true c⟩, rfl⟩⟩))
    rcases hs with ⟨h, -⟩ | ⟨h, -⟩ | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_append_left _ h)
    · exact List.mem_append_right _ (List.mem_append_right _ h)
  refine ⟨on, off, fun p bad => ?_, fun A many => ?_⟩
  · obtain ⟨arc, nodup, -⟩ := id bad
    rcases bad_limit top bottom bad with ⟨a, b, nodup', le⟩ | ⟨part, le⟩
    · -- a chain from side to side
      have walk := arc.walk
      rw [a, b] at walk
      rcases S.walk_starts ok F walk (n := N.m) (by have := length_le nodup' walk.lt; rwa [List.length_map] at this) with e | ⟨w, hw, e, less⟩
      · exact arc.some e
      · refine no (l := w.1) (List.mem_append_left _ (List.mem_map.2 ⟨w, List.mem_filter.2 ⟨hw, decide_eq_true ?_⟩, rfl⟩)) (e ▸ nodup) fun i hi => errs p i (by rw [e] at hi; exact hi)
        have split : ∀ T : List Dart, cost N F T + N.len ((edges T).filter F) = N.len ((edges T).filter fun i => !F i) := by
          intro T
          induction T with
          | nil => rfl
          | cons t T ih =>
            rw [edges, List.map_cons, List.filter_cons, List.filter_cons]
            cases c : F t.i <;> simp only [edges, cost, isum_cons, Net.len, c, Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false] at ih ⊢ <;> omega
        have := split p.T
        rw [e]; change w.2 ≤ N.len ((edges p.T).filter fun i => !F i) at less; change cost N F p.T ≤ 0 at le; omega
    · obtain ⟨s, -, levels, t, -, -, le', more⟩ := single arc nodup part
      rw [levels] at more
      change cost N F p.T ≤ _ at le; omega
  · obtain ⟨two, arcs, pair, whole, nodup, sum, each⟩ := many
    have one (p : Piece) (hp : p ∈ A) : (p.errors F).Nodup := by
      refine nodup.sublist ?_
      obtain ⟨B, C, rfl⟩ := List.append_of_mem hp
      rw [List.flatMap_append, List.flatMap_cons]
      exact (List.sublist_append_left _ _).trans (List.sublist_append_right _ _)
    -- the first and the last one
    obtain ⟨f, M, g, rfl⟩ : ∃ f M g, A = [f] ++ (M ++ [g]) := by
      match A, two with
      | f :: a :: B, _ => exact ⟨f, (a :: B).dropLast, (a :: B).getLast (by simp), by rw [List.dropLast_concat_getLast]; rfl⟩
    have ends : (∀ p ∈ M ++ [g], p.a ≠ N.near) ∧ ∀ p ∈ [f] ++ M, p.b ≠ N.far := by
      obtain ⟨-, right, cross⟩ := List.pairwise_append.1 pair
      refine ⟨fun p hp => (cross f (List.mem_singleton_self _) p hp).2, fun p hp => ?_⟩
      rcases List.mem_append.1 hp with h | h
      · obtain rfl := List.mem_singleton.1 h
        exact (cross p (List.mem_singleton_self _) g (List.mem_append_right _ (List.mem_singleton_self _))).1
      · exact ((List.pairwise_append.1 right).2.2 p h g (List.mem_singleton_self _)).1
    have item {R : Piece → Prop} {B : List Source} (h : ∀ p, R p → p ∈ [f] ++ (M ++ [g]) ∧ ∀ s, (s ∈ K.nears G ρ N.m ∧ p.a = N.near ∨ s ∈ K.fars G ρ N.m ∧ p.b = N.far ∨ s ∈ K.mids (S := S) ρ N.m) → s ∈ B) :
        ∀ p, R p → ∃ i ∈ items B, i.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧ i.2.2.Perm (p.errors F) ∧ i.2.1 ≤ cost N F p.T ∧ L ≤ i.2.1 := fun p hp => by
      obtain ⟨hp, sub⟩ := h p hp
      obtain ⟨s, hs, levels, t, ht, perm, le, more⟩ := single (arcs p hp) (one p hp) (whole p hp)
      have := low s (by
        rcases hs with ⟨h, -⟩ | ⟨h, -⟩ | h
        · exact List.mem_append_left _ h
        · exact List.mem_append_right _ (List.mem_append_left _ h)
        · exact List.mem_append_right _ (List.mem_append_right _ h))
      exact ⟨(s.1, t), List.mem_flatMap.2 ⟨s, sub s hs, List.mem_map.2 ⟨t, ht, rfl⟩⟩, levels, perm, le, by simp only; omega⟩
    have less (p : Piece) (hp : p ∈ [f] ++ (M ++ [g])) : cost N F p.T < cover lev d y p.a p.b := (each p hp).2
    have in_f : f ∈ [f] ++ (M ++ [g]) := List.mem_append_left _ (List.mem_singleton_self _)
    have in_M {p : Piece} (h : p ∈ M) : p ∈ [f] ++ (M ++ [g]) := List.mem_append_right _ (List.mem_append_left _ h)
    have in_g : g ∈ [f] ++ (M ++ [g]) := List.mem_append_right _ (List.mem_append_right _ (List.mem_singleton_self _))
    obtain ⟨I₁, len₁, mem₁, perm₁, le₁, par₁, win₁⟩ := pieces_items (y := y) (L := L) (R := fun p => p = f) (B := items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m))
      (item fun p hp => ⟨hp ▸ in_f, fun s hs => by
        rcases hs with ⟨h, -⟩ | ⟨-, h⟩ | h
        · exact List.mem_append_left _ h
        · exact absurd h (ends.2 p (by rw [hp]; exact List.mem_append_left _ (List.mem_singleton_self _)))
        · exact List.mem_append_right _ h⟩) (A := [f]) fun p hp => by obtain rfl := List.mem_singleton.1 hp; exact ⟨rfl, less p in_f⟩
    obtain ⟨I₂, len₂, mem₂, perm₂, le₂, par₂, win₂⟩ := pieces_items (y := y) (L := L) (R := fun p => p ∈ M) (B := items (K.mids (S := S) ρ N.m))
      (item fun p hp => ⟨in_M hp, fun s hs => by
        rcases hs with ⟨-, h⟩ | ⟨-, h⟩ | h
        · exact absurd h (ends.1 p (List.mem_append_left _ hp))
        · exact absurd h (ends.2 p (List.mem_append_right _ hp))
        · exact h⟩) (A := M) fun p hp => ⟨hp, less p (in_M hp)⟩
    obtain ⟨I₃, len₃, mem₃, perm₃, le₃, par₃, win₃⟩ := pieces_items (y := y) (L := L) (R := fun p => p = g) (B := items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m))
      (item fun p hp => ⟨hp ▸ in_g, fun s hs => by
        rcases hs with ⟨-, h⟩ | ⟨h, -⟩ | h
        · exact absurd h (ends.1 p (by rw [hp]; exact List.mem_append_right _ (List.mem_singleton_self _)))
        · exact List.mem_append_right _ h
        · exact List.mem_append_left _ h⟩) (A := [g]) fun p hp => by obtain rfl := List.mem_singleton.1 hp; exact ⟨rfl, less p in_g⟩
    obtain ⟨i, rfl⟩ : ∃ i, I₁ = [i] := by match I₁, len₁ with | [i], _ => exact ⟨i, rfl⟩
    obtain ⟨j, rfl⟩ : ∃ j, I₃ = [j] := by match I₃, len₃ with | [j], _ => exact ⟨j, rfl⟩
    have perm : (allErrors ([i] ++ (I₂ ++ [j]))).Perm (([f] ++ (M ++ [g])).flatMap (Piece.errors F)) := by
      rw [allErrors, List.flatMap_append, List.flatMap_append, List.flatMap_append, List.flatMap_append]
      exact perm₁.append (perm₂.append perm₃)
    -- not more arcs than edges
    have many : M.length + 2 ≤ N.m := by
      have count : ∀ B : List Piece, (∀ p ∈ B, p.errors F ≠ []) → B.length ≤ (B.flatMap (Piece.errors F)).length := by
        intro B
        induction B with
        | nil => exact fun _ => Nat.le_refl _
        | cons p B ih =>
          intro h
          obtain ⟨hp, h⟩ := List.forall_mem_cons.1 h
          have := ih h
          have := List.length_pos_iff.2 hp
          rw [List.flatMap_cons, List.length_append, List.length_cons]; omega
      have a := count _ fun p hp => (arcs p hp).some
      have b := length_le (m := N.m) nodup fun i hi => by
        obtain ⟨p, hp, hi⟩ := List.mem_flatMap.1 hi
        exact (arcs p hp).walk.lt i (List.mem_filter.1 hi).1
      simp only [List.length_append, List.length_singleton] at a
      simp only [F] at a; omega
    refine no (l := allErrors ([i] ++ (I₂ ++ [j]))) ?_ (perm.nodup_iff.2 nodup) fun e he => ?_
    · refine List.mem_append_right _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨M.length, List.mem_range.2 (by omega), List.mem_map.2 ⟨_, List.mem_filter.2 ⟨?_, decide_eq_true ⟨?_, ?_⟩⟩, rfl⟩⟩))
      · exact List.mem_flatMap.2 ⟨i, mem₁ i (List.mem_singleton_self _), List.mem_flatMap.2 ⟨I₂, len₂ ▸ mem_power mem₂, List.mem_map.2 ⟨j, mem₃ j (List.mem_singleton_self _), rfl⟩⟩⟩
      · intro a ha
        rcases List.mem_append.1 ha with h | h
        · exact win₁ a h
        · exact (List.mem_append.1 h).elim (win₂ a) (win₃ a)
      · have gains : gain K y ([f] ++ (M ++ [g])) = K.worth y (parity ([i] ++ (I₂ ++ [j]))) := lsum_congr fun l _ => by
          rw [parity_append, parity_append, par₁, par₂, par₃, flips_append, flips_append]
        have total : losses N F ([f] ++ (M ++ [g])) = losses N F [f] + (losses N F M + losses N F [g]) := by rw [losses, isum_append, isum_append]; rfl
        rw [← gains, isum_append, isum_append]
        change losses N F _ + _ ≤ _ at sum
        omega
    · obtain ⟨p, -, hp⟩ := List.mem_flatMap.1 (perm.mem_iff.1 he)
      exact errs p e hp
private theorem rsum_filter {β : Type} (l : List β) (p : β → Bool) (f : β → Rat) : rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons, rsum_cons, ← ih]; split <;> simp [Rat.zero_add]

theorem rsum_items (l : List Source) (f : Item → Rat) : rsum (items l) f = rsum l fun s => rsum s.2 fun t => f (s.1, t) := by
  rw [items, rsum_flatMap]; exact rsum_congr fun s _ => rsum_map _ _ _

/-- Several arcs that lose too little together: twice an arc, and a factor for all others. -/
theorem severals_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {τ σ θ κ : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : τ * σ = 1) {M : Nat × Nat → Rat}
    (win : ∀ s ∈ K.sources G ρ, (rsum s.2 fun a => tilt d q τ y L (s.1, a)) ≤ M s.1) (θ₀ : 0 ≤ θ)
    (small : (rsum (K.mids (S := S) ρ N.m) fun s => M s.1 * σ ^ (width d y s.1 - L).toNat) ≤ θ) (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - θ)) :
    rsum (K.severals G ρ y L) (wgt q) ≤ κ * rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) fun s => rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) fun s' =>
      M s.1 * M s'.1 * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2 := by
  classical
  have pow₀ (n : Nat) : 0 ≤ σ ^ n := Rat.pow_nonneg (by grind)
  have tilt₀ (i : Item) : 0 ≤ tilt d q τ y L i := tilt_nonneg q₀ τ₀ i
  have inA {s : Source} (h : s ∈ K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) : s ∈ K.sources G ρ := by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_append_right _ h)
  have inC {s : Source} (h : s ∈ K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) : s ∈ K.sources G ρ := by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_right _ (List.mem_append_right _ h)
    · exact List.mem_append_right _ (List.mem_append_left _ h)
  have inB {s : Source} (h : s ∈ K.mids (S := S) ρ N.m) : s ∈ K.sources G ρ := inA (List.mem_append_right _ h)
  have mids : (rsum (items (K.mids (S := S) ρ N.m)) fun i => tilt d q τ y L i * σ ^ (width d y i.1 - L).toNat) ≤ θ := by
    rw [rsum_items]
    refine Rat.le_trans (rsum_le fun s hs => ?_) small
    refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_right (win s (inB hs)) (pow₀ _))
    rw [Rat.mul_comm, ← rsum_mul]
    exact rsum_congr fun t _ => Rat.mul_comm _ _
  generalize hP : (rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) fun s => rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) fun s' =>
      M s.1 * M s'.1 * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2) = P
  -- two arcs
  have pairs : (rsum (items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m)) fun f => rsum (items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)) fun g =>
      tilt d q τ y L f * tilt d q τ y L g * σ ^ room K y L (fun l => inside l f.1 ^^ inside l g.1) 2) ≤ P := by
    rw [rsum_items, ← hP]
    refine rsum_le fun s hs => ?_
    rw [rsum_congr fun t _ => rsum_items _ _, rsum_comm]
    refine rsum_le fun s' hs' => ?_
    have a := win s (inA hs)
    have b := win s' (inC hs')
    have a₀ : 0 ≤ rsum s.2 fun a => tilt d q τ y L (s.1, a) := rsum_nonneg fun _ _ => tilt₀ _
    have b₀ : 0 ≤ rsum s'.2 fun a => tilt d q τ y L (s'.1, a) := rsum_nonneg fun _ _ => tilt₀ _
    have p := pow₀ (room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2)
    have eq : (rsum s.2 fun t => rsum s'.2 fun t' => tilt d q τ y L (s.1, t) * tilt d q τ y L (s'.1, t') * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2) =
        (rsum s.2 fun a => tilt d q τ y L (s.1, a)) * (rsum s'.2 fun a => tilt d q τ y L (s'.1, a)) * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2 := by
      rw [Rat.mul_assoc, Rat.mul_comm (rsum s.2 _), ← rsum_mul]
      refine rsum_congr fun t _ => ?_
      rw [Rat.mul_comm, Rat.mul_comm (rsum s'.2 _), ← Rat.mul_assoc, ← rsum_mul]
      exact rsum_congr fun t' _ => by grind
    show (rsum s.2 fun t => rsum s'.2 fun t' => tilt d q τ y L (s.1, t) * tilt d q τ y L (s'.1, t') * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2) ≤ _
    rw [eq]
    refine Rat.mul_le_mul_of_nonneg_right ?_ p
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right a b₀) (Rat.mul_le_mul_of_nonneg_left b (Rat.le_trans a₀ a))
  have P₀ : 0 ≤ P := by
    refine Rat.le_trans (rsum_nonneg fun f _ => rsum_nonneg fun g _ => ?_) pairs
    exact Rat.mul_nonneg (Rat.mul_nonneg (tilt₀ _) (tilt₀ _)) (pow₀ _)
  -- the lists
  have len {l : List Item} : ∀ {k : Nat} {A : List Item}, A ∈ power l k → A.length = k := by
    intro k
    induction k with
    | zero => intro A h; rw [List.mem_singleton.1 h]; rfl
    | succ k ih =>
      intro A h
      obtain ⟨a, -, h⟩ := List.mem_flatMap.1 h
      obtain ⟨A', h', rfl⟩ := List.mem_map.1 h
      rw [List.length_cons, ih h']
  have each (k : Nat) : rsum (((combos (items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)) k).filter
      fun A => decide (K.Low y L A)).map allErrors) (wgt q) ≤ θ ^ k * P := by
    rw [rsum_map, rsum_filter]
    refine Rat.le_trans (rsum_le fun A hA => ?_) (Rat.le_trans (combos_le (K := K) q₀ τ₀ σ₁ θ₀ mids k) (Rat.mul_le_mul_of_nonneg_left pairs (Rat.pow_nonneg θ₀)))
    split
    · next h =>
      obtain ⟨win, le⟩ := of_decide_eq_true h
      obtain ⟨eq, pos⟩ := tilts_eq (q := q) (τ := τ) win
      have count : A.length = 2 + k := by
        obtain ⟨f, -, h⟩ := List.mem_flatMap.1 hA
        obtain ⟨M, hM, h⟩ := List.mem_flatMap.1 h
        obtain ⟨g, -, rfl⟩ := List.mem_map.1 h
        simp only [List.length_append, List.length_singleton, len hM]; omega
      have shift : ∀ A : List Item, (isum A fun i => i.2.1 - L) = (isum A fun i => i.2.1) - A.length * L := by
        intro A
        induction A with
        | nil => simp
        | cons i A ih => rw [isum_cons, isum_cons, ih, List.length_cons, Int.natCast_add, Int.add_mul]; simp only [Int.natCast_one, Int.one_mul]; omega
      have more : (isum A fun i => i.2.1 - L).toNat ≤ room K y L (parity A) (2 + k) := by
        rw [room, ← count]; have := shift A; omega
      rw [eq]
      have both : 1 ≤ τ ^ (isum A fun i => i.2.1 - L).toNat * σ ^ room K y L (parity A) (2 + k) := by
        refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (pow_mono' σ₁ more) (Rat.pow_nonneg τ₀))
        have : ∀ n : Nat, 1 = τ ^ n * σ ^ n := fun n => by
          induction n with
          | zero => rw [Rat.pow_zero, Rat.pow_zero, Rat.one_mul]
          | succ n ih => rw [Rat.pow_succ, Rat.pow_succ]; grind
        exact this _
      have := Rat.mul_le_mul_of_nonneg_right both (wgt_nonneg q₀ (allErrors A))
      grind
    · exact Rat.mul_nonneg (tilts_nonneg q₀ τ₀ A) (pow₀ _)
  rw [severals, rsum_flatMap]
  refine Rat.le_trans (rsum_le fun k _ => each k) ?_
  have geometric : ∀ n : Nat, (rsum (List.range n) fun k => θ ^ k) * (1 - θ) + θ ^ n = 1 := by
    intro n
    induction n with
    | zero => rw [List.range_zero, rsum_nil, Rat.pow_zero]; grind
    | succ n ih => rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.pow_succ]; grind
  have g := geometric (N.m + 1)
  have t₀ : 0 ≤ θ ^ (N.m + 1) := Rat.pow_nonneg θ₀
  have s₀ : 0 ≤ rsum (List.range (N.m + 1)) fun k => θ ^ k := rsum_nonneg fun _ _ => Rat.pow_nonneg θ₀
  have : (rsum (List.range (N.m + 1)) fun k => θ ^ k) ≤ κ := by
    -- both times `1 - θ`
    have a := Rat.mul_le_mul_of_nonneg_left hκ s₀
    have b := Rat.mul_le_mul_of_nonneg_left (show (rsum (List.range (N.m + 1)) fun k => θ ^ k) * (1 - θ) ≤ 1 by grind) κ₀
    grind
  rw [rsum_congr fun k _ => Rat.mul_comm _ _, rsum_mul, Rat.mul_comm]
  exact Rat.mul_le_mul_of_nonneg_right this P₀

/-- **How likely it is that a curve is alone.** -/
theorem lonely_le {ps : List Rat} (law : Law ps) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) (hq : ∀ i, ps.getD i 0 ≤ q i) (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0)
    (low : ∀ s ∈ K.sources G ρ, L ≤ K.limit y c s.1 + 1) {τ σ θ κ ω : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : τ * σ = 1) {t M : Nat × Nat → Rat}
    (chains : rsum (wholes S) (wgt q) ≤ ω) (one : ∀ s ∈ K.sources G ρ, upTo q s.2 (K.limit y c s.1) ≤ t s.1)
    (win : ∀ s ∈ K.sources G ρ, (rsum s.2 fun a => tilt d q τ y L (s.1, a)) ≤ M s.1) (θ₀ : 0 ≤ θ)
    (small : (rsum (K.mids (S := S) ρ N.m) fun s => M s.1 * σ ^ (width d y s.1 - L).toNat) ≤ θ) (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - θ)) :
    wgt (fun i => ps.getD i 0) K.errors * calmly (fun i => ps.getD i 0) (K.around S ρ) * (1 - (ω + ((rsum (K.sources G ρ) fun s => t s.1) +
      κ * rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) fun s => rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) fun s' =>
        M s.1 * M s'.1 * σ ^ room K y L (fun l => inside l s.1 ^^ inside l s'.1) 2))) ≤ Pr ps (K.Lonely S ρ c y) := by
  classical
  have nodup : (K.errors ++ K.around S ρ).Nodup := List.nodup_append.2 ⟨errors_nodup, List.nodup_range.filter _, fun a ha b hb e =>
    (of_decide_eq_true (List.mem_filter.1 hb).2).2 (e ▸ ha)⟩
  refine Rat.le_trans ?_ (Rat.le_trans (alone_le law nodup hq (wholes S ++ (K.singles G ρ y c ++ K.severals G ρ y L))) (Pr_mono law fun z h => lonely_of_alone ok top bottom low h))
  refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg (wgt_nonneg law.getD_nonneg _) (calmly_nonneg law.getD_le_one _))
  have two : rsum (K.singles G ρ y c) (wgt q) ≤ rsum (K.sources G ρ) fun s => t s.1 := by
    rw [singles, rsum_flatMap]
    refine rsum_le fun s hs => Rat.le_trans (le_of_same ?_) (one s hs)
    rw [rsum_map, rsum_filter, upTo]
    exact rsum_congr fun a _ => by simp only [decide_eq_true_eq]
  have three := severals_le (K := K) (G := G) (ρ := ρ) q₀ τ₀ σ₁ inv win θ₀ small κ₀ hκ
  have all : rsum (wholes S ++ (K.singles G ρ y c ++ K.severals G ρ y L)) (wgt q) =
      rsum (wholes S) (wgt q) + (rsum (K.singles G ρ y c) (wgt q) + rsum (K.severals G ρ y L) (wgt q)) := by rw [rsum_append, rsum_append]
  have less {a b : Rat} (h : a ≤ b) : 1 - b ≤ 1 - a := by grind
  rw [all]
  exact less (add_le chains (add_le two three))
end Curve
end LerProof
