import LerProof.EveryApart
import LerProof.EveryOnce
/-!
# How likely it is that a curve is alone

The errors that spoil `Lonely` are lists: a chain from side to side, one arc between two places of the curve or from such a place to a side (`sources`), or several arcs together.
Each list has a probability, and what an arc may lose depends only on the levels between its two ends (`Curve.limit`).  So (`lonely_le`)

    ℙ[ `K` is alone ]  ≥  ℙ[T] · ℙ[ nothing close to the curve ] · (1 - Σ one arc - Σ several arcs - Σ chains)

Several arcs may lose together what the levels between them weigh, less the slack.  How likely each loss is gives a row `D` for each pair of levels (`Losses`).  Two arcs and
three arcs are counted with these rows exactly (`pairs`, `triples`).  For more arcs each one between the first and the last costs a factor `θ` that is small, so all of them
together are at most `α · β · θ² / (1 - θ)` times a power of `σ` (`severals_le`).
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
def tuples {β : Type} (l : List β) : Nat → List (List β)
  | 0 => [[]]
  | k + 1 => l.flatMap fun a => (tuples l k).map (a :: ·)

theorem mem_tuples {β : Type} {l M : List β} (h : ∀ a ∈ M, a ∈ l) : M ∈ tuples l M.length := by
  induction M with
  | nil => exact List.mem_singleton_self _
  | cons a M ih =>
    obtain ⟨ha, h⟩ := List.forall_mem_cons.1 h
    exact List.mem_flatMap.2 ⟨a, ha, List.mem_map.2 ⟨M, ih h, rfl⟩⟩

theorem tuples_length {β : Type} {l : List β} : ∀ {k : Nat} {A : List β}, A ∈ tuples l k → A.length = k := by
  intro k
  induction k with
  | zero => intro A h; rw [List.mem_singleton.1 h]; rfl
  | succ k ih =>
    intro A h
    obtain ⟨a, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨A', h', rfl⟩ := List.mem_map.1 h
    rw [List.length_cons, ih h']

/-- An odd number of these arcs has level `l` between its ends. -/
def parity (A : List Item) (l : Nat) : Bool := A.foldr (fun i b => inside l i.1 ^^ b) false

/-- All errors of these arcs. -/
def allErrors (A : List Item) : List Nat := A.flatMap fun i => i.2.2

theorem rsum_items (l : List Source) (f : Item → Rat) : rsum (items l) f = rsum l fun s => rsum s.2 fun t => f (s.1, t) := by
  rw [items, rsum_flatMap]; exact rsum_congr fun s _ => rsum_map _ _ _

section
variable (d : Nat) (y : Nat → Nat) (L : Int)

/-- The arc loses at least `L` and less than its levels weigh. -/
def Fine (i : Item) : Prop := L ≤ i.2.1 ∧ i.2.1 < width d y i.1

instance (i : Item) : Decidable (Fine d y L i) := by unfold Fine; infer_instance

/-- So many different losses an arc between these levels may have. -/
def span (e : Nat × Nat) : Nat := (width d y e - L).toNat

/-- `D e j` says how likely an arc between the levels `e` is to lose `L + j`: it loses at most `L + j` with probability at most `D e 0 + … + D e j`. -/
def Losses (q : Nat → Rat) (D : Nat × Nat → Nat → Rat) (s : Source) : Prop := ∀ j < span d y L s.1, upTo q s.2 (L + j) ≤ rsum (List.range (j + 1)) (D s.1)

/-- One arc between the levels `e`, and then `F` of what is left. -/
def onto (D : Nat × Nat → Nat → Rat) (e : Nat × Nat) (F : Int → Rat) (m : Int) : Rat := rsum (List.range (span d y L e)) fun j => F (m - j) * D e j

/-- One arc of these sources. -/
def over (D : Nat × Nat → Nat → Rat) (B : List Source) (F : Int → Rat) (m : Int) : Rat := rsum B fun s => onto d y L D s.1 F m

/-- `k` arcs of these sources. -/
def again (D : Nat × Nat → Nat → Rat) (B : List Source) (F : Int → Rat) : Nat → Int → Rat
  | 0 => F
  | k + 1 => over d y L D B (again D B F k)

/-- The arcs of a list one after the other, each with its probability, and then `F` of what is left. -/
def carry (q : Nat → Rat) (F : Int → Rat) : List Item → Int → Rat
  | [], m => F m
  | i :: A, m => if Fine d y L i then carry q F A (m - (i.2.1 - L)) * wgt q i.2.2 else 0

/-- More is left, and `F` is not smaller. -/
def Up (F : Int → Rat) : Prop := ∀ m, 0 ≤ F m ∧ F m ≤ F (m + 1)

/-- Something is left, or nothing. -/
def unspent (m : Int) : Rat := if 0 ≤ m then 1 else 0

variable {d y L} {q : Nat → Rat} {D : Nat × Nat → Nat → Rat} {F : Int → Rat}

theorem unspent_up : Up unspent := fun m => by unfold unspent; constructor <;> split <;> (try split) <;> first | omega | exact Rat.le_refl | exact (by decide : (0 : Rat) ≤ 1)

theorem onto_up (D₀ : ∀ e j, 0 ≤ D e j) (up : Up F) (e : Nat × Nat) : Up (onto d y L D e F) := fun m =>
  ⟨rsum_nonneg fun _ _ => Rat.mul_nonneg (up _).1 (D₀ _ _), rsum_le fun j _ => Rat.mul_le_mul_of_nonneg_right (by rw [show m + 1 - (j : Int) = m - j + 1 by omega]; exact (up _).2) (D₀ _ _)⟩

theorem over_up (D₀ : ∀ e j, 0 ≤ D e j) (up : Up F) (B : List Source) : Up (over d y L D B F) := fun _ =>
  ⟨rsum_nonneg fun _ _ => (onto_up D₀ up _ _).1, rsum_le fun _ _ => (onto_up D₀ up _ _).2⟩

theorem again_up (D₀ : ∀ e j, 0 ≤ D e j) (up : Up F) (B : List Source) (k : Nat) : Up (again d y L D B F k) := by
  induction k with
  | zero => exact up
  | succ k ih => exact over_up D₀ ih B

/-- **One arc.** -/
theorem row_le (q₀ : ∀ i, 0 ≤ q i) (up : Up F) {s : Source} (row : Losses d y L q D s) (m : Int) :
    (rsum s.2 fun t => if Fine d y L (s.1, t) then F (m - (t.1 - L)) * wgt q t.2 else 0) ≤ onto d y L D s.1 F m := by
  have := rows_le q₀ (φ := fun j : Nat => F (m - j)) (fun j => (up _).1) (fun j => by have := (up (m - (j + 1 : Nat))).2; rwa [show m - ((j + 1 : Nat) : Int) + 1 = m - j by omega] at this)
    (span d y L s.1) row
  refine Rat.le_trans (le_of_same (rsum_congr fun t _ => ?_)) this
  by_cases h : Fine d y L (s.1, t)
  · have h' : L ≤ t.1 ∧ t.1 < width d y s.1 := h
    rw [if_pos h, if_pos (by rw [span]; omega)]
    show _ = F (m - ((t.1 - L).toNat : Int)) * _
    rw [show ((t.1 - L).toNat : Int) = t.1 - L by omega]
  · have h' : ¬(L ≤ t.1 ∧ t.1 < width d y s.1) := h
    rw [if_neg h, if_neg (by rw [span]; omega)]

theorem rows_over (q₀ : ∀ i, 0 ≤ q i) (up : Up F) {B : List Source} (rows : ∀ s ∈ B, Losses d y L q D s) (m : Int) :
    (rsum (items B) fun i => if Fine d y L i then F (m - (i.2.1 - L)) * wgt q i.2.2 else 0) ≤ over d y L D B F m := by
  rw [rsum_items]; exact rsum_le fun s hs => row_le q₀ up (rows s hs) m

/-- **Several arcs.** -/
theorem tuples_le (q₀ : ∀ i, 0 ≤ q i) (D₀ : ∀ e j, 0 ≤ D e j) (up : Up F) {B : List Source} (rows : ∀ s ∈ B, Losses d y L q D s) (k : Nat) :
    ∀ m, rsum (tuples (items B) k) (carry d y L q F · m) ≤ again d y L D B F k m := by
  induction k with
  | zero => intro m; rw [tuples, rsum_cons, rsum_nil, Rat.add_zero]; exact Rat.le_refl
  | succ k ih =>
    intro m
    rw [tuples, rsum_flatMap]
    refine Rat.le_trans (rsum_le fun i _ => ?_) (rows_over q₀ (again_up D₀ up B k) rows m)
    rw [rsum_map]
    simp only [carry]
    split
    · rw [rsum_congr fun A _ => Rat.mul_comm _ _, rsum_mul, Rat.mul_comm]
      exact Rat.mul_le_mul_of_nonneg_right (ih _) (wgt_nonneg q₀ _)
    · rw [rsum_zero]; exact Rat.le_refl

theorem carry_eq {A : List Item} (fine : ∀ i ∈ A, Fine d y L i) : ∀ m, carry d y L q F A m = F (m - isum A fun i => i.2.1 - L) * wgt q (allErrors A) := by
  induction A with
  | nil => intro m; show F m = F (m - 0) * 1; rw [Rat.mul_one, Int.sub_zero]
  | cons i A ih =>
    intro m
    obtain ⟨hi, fine⟩ := List.forall_mem_cons.1 fine
    rw [carry, if_pos hi, ih fine, isum_cons, show allErrors (i :: A) = i.2.2 ++ allErrors A from List.flatMap_cons, wgt_append, Rat.mul_assoc, Rat.mul_comm (wgt q (allErrors A)),
      show m - (i.2.1 - L) - (isum A fun i => i.2.1 - L) = m - (i.2.1 - L + isum A fun i => i.2.1 - L) by omega]

/-- The arcs of a list, one, one, and `k` between them. -/
def combos (A C B : List Item) (k : Nat) : List (List Item) := A.flatMap fun f => C.flatMap fun g => (tuples B k).map fun M => f :: g :: M

theorem combos_le (q₀ : ∀ i, 0 ≤ q i) (D₀ : ∀ e j, 0 ≤ D e j) (up : Up F) {A C B : List Source} (rA : ∀ s ∈ A, Losses d y L q D s) (rC : ∀ s ∈ C, Losses d y L q D s)
    (rB : ∀ s ∈ B, Losses d y L q D s) (k : Nat) (m : Int) :
    rsum (combos (items A) (items C) (items B) k) (carry d y L q F · m) ≤ over d y L D A (over d y L D C (again d y L D B F k)) m := by
  have ub := again_up (d := d) (y := y) (L := L) D₀ up B k
  rw [combos, rsum_flatMap]
  refine Rat.le_trans (rsum_le fun f _ => ?_) (rows_over q₀ (over_up D₀ ub C) rA m)
  rw [rsum_flatMap]
  simp only [rsum_map, carry]
  split
  · have := rows_over q₀ ub rC (m - (f.2.1 - L))
    have := Rat.mul_le_mul_of_nonneg_left this (wgt_nonneg q₀ f.2.2)
    rw [Rat.mul_comm (over ..)] 
    refine Rat.le_trans ?_ this
    rw [← rsum_mul]
    refine rsum_le fun g _ => ?_
    rw [rsum_congr fun M _ => Rat.mul_comm _ _, rsum_mul]
    refine Rat.mul_le_mul_of_nonneg_left ?_ (wgt_nonneg q₀ _)
    split
    · rw [rsum_congr fun M _ => Rat.mul_comm _ _, rsum_mul, Rat.mul_comm]
      exact Rat.mul_le_mul_of_nonneg_right (tuples_le q₀ D₀ up rB k _) (wgt_nonneg q₀ _)
    · rw [rsum_zero]; exact Rat.le_refl
  · rw [rsum_congr fun _ _ => rsum_zero _, rsum_zero]; exact Rat.le_refl

/-! ### Many arcs -/

/-- How likely an arc of these sources is, each with the factor `τ` for each unit that it loses more than `L`. -/
def tilts (d : Nat) (y : Nat → Nat) (L : Int) (τ : Rat) (D : Nat × Nat → Nat → Rat) (B : List Source) : Rat := rsum B fun s => rsum (List.range (span d y L s.1)) fun j => τ ^ j * D s.1 j

/-- Powers of `σ`, and nothing below zero. -/
def grow (σ : Rat) (m : Int) : Rat := if 0 ≤ m then σ ^ m.toNat else 0

variable {τ σ : Rat}

theorem pow_ge {σ : Rat} (h : 1 ≤ σ) {m n : Nat} (le : m ≤ n) : σ ^ m ≤ σ ^ n := by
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

theorem pow_inv (inv : τ * σ = 1) (n : Nat) : τ ^ n * σ ^ n = 1 := by
  induction n with
  | zero => rw [Rat.pow_zero, Rat.pow_zero, Rat.one_mul]
  | succ n ih => rw [Rat.pow_succ, Rat.pow_succ]; grind

theorem over_tilts (D₀ : ∀ e j, 0 ≤ D e j) (τ₀ : 0 ≤ τ) (inv : τ * σ = 1) (σ₀ : 0 ≤ σ) {g : Rat} (le : ∀ m, F m ≤ g * grow σ m) (g₀ : 0 ≤ g) (B : List Source) (m : Int) :
    over d y L D B F m ≤ tilts d y L τ D B * g * grow σ m := by
  rw [over, tilts, Rat.mul_assoc, Rat.mul_comm (rsum B _), ← rsum_mul]
  refine rsum_le fun s _ => ?_
  rw [onto, ← rsum_mul]
  refine rsum_le fun j _ => ?_
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (le _) (D₀ _ _)) ?_
  have : grow σ (m - j) ≤ τ ^ j * grow σ m := by
    unfold grow
    by_cases h : 0 ≤ m - (j : Int)
    · rw [if_pos h, if_pos (by omega), show m.toNat = j + (m - j).toNat by omega, pow_add, ← Rat.mul_assoc, pow_inv inv, Rat.one_mul]; exact Rat.le_refl
    · rw [if_neg h]
      refine Rat.mul_nonneg (Rat.pow_nonneg τ₀) ?_
      split
      · exact Rat.pow_nonneg σ₀
      · exact Rat.le_refl
  have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left this g₀) (D₀ s.1 j)
  grind

theorem tilts_nonneg (D₀ : ∀ e j, 0 ≤ D e j) (τ₀ : 0 ≤ τ) (B : List Source) : 0 ≤ tilts d y L τ D B :=
  rsum_nonneg fun _ _ => rsum_nonneg fun _ _ => Rat.mul_nonneg (Rat.pow_nonneg τ₀) (D₀ _ _)

theorem again_tilts (D₀ : ∀ e j, 0 ≤ D e j) (τ₀ : 0 ≤ τ) (inv : τ * σ = 1) (σ₁ : 1 ≤ σ) (B : List Source) (k : Nat) :
    ∀ m, again d y L D B unspent k m ≤ tilts d y L τ D B ^ k * grow σ m := by
  induction k with
  | zero =>
    intro m
    rw [Rat.pow_zero, Rat.one_mul]
    show unspent m ≤ _
    unfold unspent grow
    split
    · have := pow_ge σ₁ (Nat.zero_le m.toNat); rwa [Rat.pow_zero] at this
    · exact Rat.le_refl
  | succ k ih =>
    intro m
    have := over_tilts (d := d) (y := y) (L := L) D₀ τ₀ inv (show 0 ≤ σ by grind) ih (Rat.pow_nonneg (tilts_nonneg D₀ τ₀ B)) B m
    rw [Rat.pow_succ, Rat.mul_comm (_ ^ k)]; exact this
end

/-! ## All lists that spoil it -/

namespace Curve
variable (K : Curve N lev d) (G : Sides S) (ρ : Nat) (y : Nat → Nat) (c L : Int)

/-- Chains from side to side in which the errors weigh at least as much as the gaps. -/
def wholes (S : Ways N α) : List (List Nat) := ((S.starts N.m).filter fun w => decide (w.2 ≤ N.len w.1)).map (·.1)

/-- The arcs from the near side, to the far side, and between two places. -/
def sources : List Source := K.nears G ρ N.m ++ (K.fars G ρ N.m ++ K.mids (S := S) ρ N.m)

/-- What an arc may lose, and never less than `L - 1`. -/
def most (e : Nat × Nat) : Int := max (K.limit y c e) (L - 1)

/-- One arc that loses at most what it may lose. -/
def singles : List (List Nat) := (K.sources G ρ).flatMap fun s => (s.2.filter fun t => decide (t.1 ≤ K.most y c L s.1)).map (·.2)

/-- Several arcs lose too little together. -/
def Low (A : List Item) : Prop := (∀ i ∈ A, Fine d y L i) ∧ (isum A fun i => i.2.1) + K.slack y ≤ K.worth y (parity A)

open Classical in
/-- Several arcs that lose too little together. -/
noncomputable def severals : List (List Nat) := (List.range (N.m + 2)).flatMap fun k =>
  ((combos (items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)) (items (K.mids (S := S) ρ N.m)) k).filter fun A => decide (K.Low y L A)).map allErrors

/-- All of them, and each has an error in it. -/
noncomputable def spoils : List (List Nat) := (wholes S ++ (K.singles G ρ y c L ++ K.severals G ρ y L)).filter fun l => !l.isEmpty

variable {K G ρ y c L}

theorem cover_width {a b : Nat} : cover lev d y a b = width d y (min (lev a) (lev b), max (lev a) (lev b)) :=
  lsum_congr fun l _ => by rw [between_levels]; rfl

/-- The pieces of a list as items of the sources. -/
theorem pieces_items {F : Nat → Bool} {R : Piece → Prop} {B : List Item} (h : ∀ p, R p → ∃ i ∈ B, i.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧
      i.2.2.Perm (p.errors F) ∧ i.2.1 ≤ cost N F p.T ∧ L ≤ i.2.1) :
    ∀ {A : List Piece}, (∀ p ∈ A, R p ∧ cost N F p.T < cover lev d y p.a p.b) → ∃ I : List Item, I.length = A.length ∧ (∀ i ∈ I, i ∈ B) ∧ (allErrors I).Perm (A.flatMap (Piece.errors F)) ∧
      (isum I fun i => i.2.1) ≤ losses N F A ∧ (∀ l, parity I l = flips lev Piece.ends A l) ∧ ∀ i ∈ I, Fine d y L i := by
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
theorem lonely_of_alone (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) {z : Choice}
    (h : Alone K.errors (K.around S ρ) (K.spoils G ρ y c L) z) : K.Lonely S ρ c y z := by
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
  have no {l : List Nat} (hl : l ∈ wholes S ++ (K.singles G ρ y c L ++ K.severals G ρ y L)) (ne : l ≠ []) (nodup : l.Nodup) (all : ∀ i ∈ l, F i = true) : False :=
    none l (List.mem_filter.2 ⟨hl, by cases l; exact absurd rfl ne; rfl⟩) nodup (fun i hi => ⟨(F_on (all i hi)).2, fun m => away i (all i hi) (of_decide_eq_true (List.mem_filter.1 m).2).1⟩) fun i hi => (F_on (all i hi)).1
  have errs (p : Piece) : ∀ i ∈ p.errors F, F i = true := fun i hi => (List.mem_filter.1 hi).2
  have small {p : Piece} (arc : Arc N K.Place F p) (nodup : (p.errors F).Nodup) : (p.errors F).length ≤ N.m :=
    length_le nodup fun i hi => arc.walk.lt i (List.mem_filter.1 hi).1
  -- one arc
  have single {p : Piece} (arc : Arc N K.Place F p) (nodup : (p.errors F).Nodup) (part : p.a = N.near → p.b ≠ N.far) :
      ∃ s, (s ∈ K.nears G ρ N.m ∧ p.a = N.near ∨ s ∈ K.fars G ρ N.m ∧ p.b = N.far ∨ s ∈ K.mids (S := S) ρ N.m) ∧ s.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧
        ∃ t ∈ s.2, t.2.Perm (p.errors F) ∧ t.1 ≤ cost N F p.T ∧ K.most y c L s.1 < t.1 := by
    obtain ⟨s, hs, levels, t, ht, e, le⟩ := arc_source (G := G) ok top bottom away arc part (small arc nodup)
    have perm : t.2.Perm (p.errors F) := e.elim (fun e => e ▸ .refl _) fun e => e ▸ List.reverse_perm _
    refine ⟨s, hs, levels, t, ht, perm, le, Int.not_le.1 fun c => no (l := t.2) ?_ (fun e => arc.some (List.Perm.nil_eq (e ▸ perm)).symm) (perm.nodup_iff.2 nodup) fun i hi => errs p i (perm.mem_iff.1 hi)⟩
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
      · refine no (l := w.1) (List.mem_append_left _ (List.mem_map.2 ⟨w, List.mem_filter.2 ⟨hw, decide_eq_true ?_⟩, rfl⟩)) (e ▸ arc.some) (e ▸ nodup) fun i hi => errs p i (by rw [e] at hi; exact hi)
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
      rw [most, levels] at more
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
      rw [most] at more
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
    have perm : (allErrors (i :: j :: I₂)).Perm (([f] ++ (M ++ [g])).flatMap (Piece.errors F)) := by
      rw [show i :: j :: I₂ = [i] ++ ([j] ++ I₂) from rfl, allErrors, List.flatMap_append, List.flatMap_append, List.flatMap_append, List.flatMap_append]
      exact perm₁.append (List.perm_append_comm.trans (perm₂.append perm₃))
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
    refine no (l := allErrors (i :: j :: I₂)) ?_ (fun e => ?_) (perm.nodup_iff.2 nodup) fun e he => ?_
    · refine List.mem_append_right _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨M.length, List.mem_range.2 (by omega), List.mem_map.2 ⟨_, List.mem_filter.2 ⟨?_, decide_eq_true ⟨?_, ?_⟩⟩, rfl⟩⟩))
      · exact List.mem_flatMap.2 ⟨i, mem₁ i (List.mem_singleton_self _), List.mem_flatMap.2 ⟨j, mem₃ j (List.mem_singleton_self _), List.mem_map.2 ⟨I₂, len₂ ▸ mem_tuples mem₂, rfl⟩⟩⟩
      · exact List.forall_mem_cons.2 ⟨win₁ i (List.mem_singleton_self _), List.forall_mem_cons.2 ⟨win₃ j (List.mem_singleton_self _), win₂⟩⟩
      · have gains : gain K y ([f] ++ (M ++ [g])) = K.worth y (parity (i :: j :: I₂)) := lsum_congr fun l _ => by
          have a := par₁ l
          have b := par₃ l
          simp only [parity, List.foldr_cons, List.foldr_nil, Bool.xor_false] at a b
          rw [flips_append, flips_append, ← par₂, show parity (i :: j :: I₂) l = (inside l i.1 ^^ (inside l j.1 ^^ parity I₂ l)) from rfl, a, b, Bool.xor_comm (parity I₂ l)]
        have total : losses N F ([f] ++ (M ++ [g])) = losses N F [f] + (losses N F M + losses N F [g]) := by rw [losses, isum_append, isum_append]; rfl
        rw [← gains, isum_cons, isum_cons]
        change losses N F _ + _ ≤ _ at sum
        rw [isum_cons, show (isum ([] : List Item) fun i => i.2.1) = 0 from rfl] at le₁ le₃
        omega
    · rw [e] at perm
      have := arcs f in_f
      refine this.some ?_
      have := perm.nil_eq
      rw [List.flatMap_append, List.flatMap_singleton] at this
      exact (List.append_eq_nil_iff.1 this.symm).1
    · obtain ⟨p, -, hp⟩ := List.mem_flatMap.1 (perm.mem_iff.1 he)
      exact errs p e hp
private theorem rsum_filter {β : Type} (l : List β) (p : β → Bool) (f : β → Rat) : rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons, rsum_cons, ← ih]; split <;> simp [Rat.zero_add]

private theorem shuffle (a b c s t u : Rat) : a * (c * b) * (t * (s * s * u)) = a * s * (c * s) * t * (b * u) := by grind

private theorem lengths (k l : Nat) : ((l + l + l * k : Nat) : Int) = ((k + 2 : Nat) : Int) * l := by push_cast; grind

theorem worth_le (o : Nat → Bool) : K.worth y o ≤ K.worth y K.err := lsum_le fun l _ => by
  rw [side]; cases o l <;> cases K.err l <;> simp <;> omega

variable (K) (G) (ρ) (y) (L) in
/-- **Two arcs** of the curve, that lose at most what the levels say on which only one of them is. -/
def pairs (D : Nat × Nat → Nat → Rat) : Rat := rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) fun s => rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) fun s' =>
  onto d y L D s.1 (onto d y L D s'.1 unspent) (K.worth y (fun l => inside l s.1 ^^ inside l s'.1) - K.slack y - 2 * L)

variable (K) (G) (ρ) (y) (L) in
/-- **Three arcs**, that lose at most as much as `C'` weighs. -/
def triples (D : Nat × Nat → Nat → Rat) : Rat := over d y L D (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) (over d y L D (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)
  (over d y L D (K.mids (S := S) ρ N.m) unspent)) (K.worth y K.err - K.slack y - 3 * L)

/-- **Several arcs that lose too little together**: two, three, and a factor `θ` for each more. -/
theorem severals_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {D : Nat × Nat → Nat → Rat} (D₀ : ∀ e j, 0 ≤ D e j) (rows : ∀ s ∈ K.sources G ρ, Losses d y L q D s)
    {τ σ α β θ κ : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : τ * σ = 1) (hα : tilts d y L τ D (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) * σ ^ (-L).toNat ≤ α)
    (hβ : tilts d y L τ D (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) * σ ^ (-L).toNat ≤ β) (hθ : tilts d y L τ D (K.mids (S := S) ρ N.m) * σ ^ (-L).toNat ≤ θ)
    (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - θ)) :
    rsum (K.severals G ρ y L) (wgt q) ≤ K.pairs G ρ y L D + (K.triples G ρ y L D + α * β * σ ^ (K.worth y K.err - K.slack y).toNat * (θ ^ 2 * κ)) := by
  classical
  have σ₀ : 0 ≤ σ := by grind
  have inA : ∀ s ∈ K.nears G ρ N.m ++ K.mids (S := S) ρ N.m, Losses d y L q D s := fun s h => rows s (by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_append_right _ h))
  have inC : ∀ s ∈ K.mids (S := S) ρ N.m ++ K.fars G ρ N.m, Losses d y L q D s := fun s h => rows s (by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_right _ (List.mem_append_right _ h)
    · exact List.mem_append_right _ (List.mem_append_left _ h))
  have inB : ∀ s ∈ K.mids (S := S) ρ N.m, Losses d y L q D s := fun s h => inA s (List.mem_append_right _ h)
  generalize hA : K.nears G ρ N.m ++ K.mids (S := S) ρ N.m = A at *
  generalize hC : K.mids (S := S) ρ N.m ++ K.fars G ρ N.m = C at *
  generalize hB : K.mids (S := S) ρ N.m = B at *
  -- what is left for `k + 2` arcs
  let R (k : Nat) : Int := K.worth y K.err - K.slack y - (k + 2 : Nat) * L
  have shift : ∀ A : List Item, (isum A fun i => i.2.1 - L) = (isum A fun i => i.2.1) - A.length * L := by
    intro A
    induction A with
    | nil => simp
    | cons i A ih => rw [isum_cons, isum_cons, ih, List.length_cons, Int.natCast_add, Int.add_mul]; simp only [Int.natCast_one, Int.one_mul]; omega
  have count {A' C' B' : List Item} {k : Nat} {M : List Item} (h : M ∈ combos A' C' B' k) : M.length = k + 2 := by
    obtain ⟨f, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨g, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨M, hM, rfl⟩ := List.mem_map.1 h
    rw [List.length_cons, List.length_cons, tuples_length hM]
  have carried {M : List Item} {k : Nat} (len : M.length = k + 2) (low : K.Low y L M) {m : Int} (hm : K.worth y (parity M) - K.slack y - (k + 2 : Nat) * L ≤ m) :
      wgt q (allErrors M) = carry d y L q unspent M m := by
    rw [carry_eq low.1, unspent, if_pos, Rat.one_mul]
    have := low.2
    rw [shift, len]; omega
  have carry₀ (M : List Item) : ∀ m, 0 ≤ carry d y L q unspent M m := by
    induction M with
    | nil => exact fun m => (unspent_up m).1
    | cons i M ih => intro m; rw [carry]; split; exact Rat.mul_nonneg (ih _) (wgt_nonneg q₀ _); exact Rat.le_refl
  -- as many as `k + 2`
  have each (k : Nat) : rsum (((combos (items A) (items C) (items B) k).filter fun M => decide (K.Low y L M)).map allErrors) (wgt q) ≤
      over d y L D A (over d y L D C (again d y L D B unspent k)) (R k) := by
    rw [rsum_map, rsum_filter]
    refine Rat.le_trans (rsum_le fun M hM => ?_) (combos_le q₀ D₀ unspent_up inA inC inB k (R k))
    split
    · next h => exact le_of_same (carried (count hM) (of_decide_eq_true h) (by have := worth_le (K := K) (y := y) (parity M); simp only [R]; omega))
    · exact carry₀ _ _
  -- two
  have two : rsum (((combos (items A) (items C) (items B) 0).filter fun M => decide (K.Low y L M)).map allErrors) (wgt q) ≤ K.pairs G ρ y L D := by
    rw [rsum_map, rsum_filter, pairs, hB, hA, hC, combos]
    simp only [tuples, List.map_cons, List.map_nil]
    rw [rsum_flatMap, rsum_items]
    refine rsum_le fun s hs => ?_
    rw [rsum_congr fun t _ => (rsum_flatMap _ _ _).trans (rsum_items _ _), rsum_comm]
    refine rsum_le fun s' hs' => ?_
    refine Rat.le_trans ?_ (row_le q₀ (onto_up D₀ unspent_up _) (inA s hs) _)
    refine rsum_le fun t _ => ?_
    split
    · next fine =>
      refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_right (row_le q₀ unspent_up (inC s' hs') _) (wgt_nonneg q₀ _))
      rw [Rat.mul_comm, ← rsum_mul]
      refine rsum_le fun t' _ => ?_
      rw [rsum_cons, rsum_nil, Rat.add_zero]
      split
      · next low =>
        have low := of_decide_eq_true low
        have is := carried (k := 0) (m := K.worth y (fun l => inside l s.1 ^^ inside l s'.1) - K.slack y - 2 * L) rfl low (by
          rw [show parity [(s.1, t), (s'.1, t')] = fun l => inside l s.1 ^^ inside l s'.1 from funext fun l => by simp only [parity, List.foldr_cons, List.foldr_nil, Bool.xor_false]]
          exact Int.le_refl _)
        rw [is]
        simp only [carry, if_pos (low.1 _ (List.mem_cons_self)), if_pos (low.1 _ (List.mem_cons_of_mem _ List.mem_cons_self))]
        rw [Rat.mul_comm]; exact Rat.le_refl
      · refine Rat.mul_nonneg (wgt_nonneg q₀ _) ?_
        split
        · exact Rat.mul_nonneg (unspent_up _).1 (wgt_nonneg q₀ _)
        · exact Rat.le_refl
    · next no =>
      refine le_of_same ((rsum_congr fun t' _ => ?_).trans (rsum_zero _))
      rw [rsum_cons, rsum_nil, Rat.add_zero, if_neg]
      exact fun h => no ((of_decide_eq_true h).1 _ List.mem_cons_self)
  -- many
  have θ₀ : 0 ≤ θ := Rat.le_trans (Rat.mul_nonneg (tilts_nonneg D₀ τ₀ B) (Rat.pow_nonneg σ₀)) hθ
  have α₀ : 0 ≤ α := Rat.le_trans (Rat.mul_nonneg (tilts_nonneg D₀ τ₀ A) (Rat.pow_nonneg σ₀)) hα
  have β₀ : 0 ≤ β := Rat.le_trans (Rat.mul_nonneg (tilts_nonneg D₀ τ₀ C) (Rat.pow_nonneg σ₀)) hβ
  generalize hT : (K.worth y K.err - K.slack y).toNat = T at *
  have T₀ : 0 ≤ σ ^ T := Rat.pow_nonneg σ₀
  have many (k : Nat) : over d y L D A (over d y L D C (again d y L D B unspent k)) (R k) ≤ α * β * σ ^ T * θ ^ k := by
    have b₀ := Rat.pow_nonneg (n := k) (tilts_nonneg (d := d) (y := y) (L := L) D₀ τ₀ B)
    have c₀ := tilts_nonneg (d := d) (y := y) (L := L) D₀ τ₀ C
    have a₀ := tilts_nonneg (d := d) (y := y) (L := L) D₀ τ₀ A
    refine Rat.le_trans (over_tilts D₀ τ₀ inv σ₀ (over_tilts D₀ τ₀ inv σ₀ (again_tilts D₀ τ₀ inv σ₁ B k) b₀ C) (Rat.mul_nonneg c₀ b₀) A (R k)) ?_
    have top : grow σ (R k) ≤ σ ^ T * (σ ^ (-L).toNat * σ ^ (-L).toNat * (σ ^ (-L).toNat) ^ k) := by
      have pw : (σ ^ (-L).toNat) ^ k = σ ^ ((-L).toNat * k) := by
        induction k with
        | zero => rw [Rat.pow_zero, Nat.mul_zero, Rat.pow_zero]
        | succ k ih => rw [Rat.pow_succ, ih (Rat.pow_nonneg (tilts_nonneg D₀ τ₀ B)), ← pow_add, Nat.mul_succ]
      rw [pw, ← pow_add, ← pow_add, ← pow_add]
      unfold grow
      split
      · refine pow_ge σ₁ ?_
        have h₁ : ((k + 2 : Nat) : Int) * L ≥ -(((k + 2 : Nat) : Int) * (-L).toNat) := by
          have := Int.mul_le_mul_of_nonneg_left (show -((-L).toNat : Int) ≤ L by omega) (show (0 : Int) ≤ (k + 2 : Nat) by omega)
          rwa [Int.mul_neg] at this
        have h₂ := lengths k (-L).toNat
        simp only [R]; omega
      · exact Rat.pow_nonneg σ₀
    have step₁ := Rat.mul_le_mul_of_nonneg_left top (Rat.mul_nonneg a₀ (Rat.mul_nonneg c₀ b₀))
    refine Rat.le_trans step₁ ?_
    have s₀ : 0 ≤ σ ^ (-L).toNat := Rat.pow_nonneg σ₀
    have powers : (tilts d y L τ D B * σ ^ (-L).toNat) ^ k ≤ θ ^ k := by
      have t₀ := Rat.mul_nonneg (tilts_nonneg (d := d) (y := y) (L := L) D₀ τ₀ B) s₀
      clear step₁ top b₀
      induction k with
      | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
      | succ k ih =>
        rw [Rat.pow_succ, Rat.pow_succ]
        exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih t₀) (Rat.mul_le_mul_of_nonneg_left hθ (Rat.pow_nonneg θ₀))
    have e₁ := Rat.mul_le_mul_of_nonneg_right hα (Rat.mul_nonneg c₀ s₀)
    have e₂ := Rat.mul_le_mul_of_nonneg_left hβ α₀
    have e₃ := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans e₁ e₂) T₀
    have e₄ := Rat.mul_le_mul_of_nonneg_left powers (Rat.mul_nonneg (Rat.mul_nonneg α₀ β₀) T₀)
    have e₅ := Rat.mul_le_mul_of_nonneg_right e₃ (Rat.pow_nonneg (n := k) (Rat.mul_nonneg (tilts_nonneg (d := d) (y := y) (L := L) D₀ τ₀ B) s₀))
    rw [mul_pow] at e₄ e₅
    exact Rat.le_trans (le_of_same (shuffle ..)) (Rat.le_trans e₅ e₄)
  have geometric (n : Nat) : (rsum (List.range n) fun k => θ ^ (k + 2)) ≤ θ ^ 2 * κ := by
    have sum : ∀ n : Nat, (rsum (List.range n) fun k => θ ^ k) * (1 - θ) + θ ^ n = 1 := by
      intro n
      induction n with
      | zero => rw [List.range_zero, rsum_nil, Rat.pow_zero]; grind
      | succ n ih => rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.pow_succ]; grind
    have s₀ : 0 ≤ rsum (List.range n) fun k => θ ^ k := rsum_nonneg fun _ _ => Rat.pow_nonneg θ₀
    have a := Rat.mul_le_mul_of_nonneg_left hκ s₀
    have last := Rat.pow_nonneg (n := n) θ₀
    have whole := sum n
    rw [rsum_congr fun k _ => (pow_add θ k 2).trans (Rat.mul_comm _ _), rsum_mul]
    refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.pow_nonneg θ₀)
    generalize (rsum (List.range n) fun k => θ ^ k) = g at *
    generalize θ ^ n = z at *
    clear many each two carried carry₀ count shift hα hβ hθ T₀ sum
    have b := Rat.mul_le_mul_of_nonneg_left (show g * (1 - θ) ≤ 1 by grind) κ₀
    grind
  have range : List.range (N.m + 2) = 0 :: 1 :: (List.range N.m).map (· + 2) := by
    rw [List.range_succ_eq_map, List.range_succ_eq_map, List.map_cons, List.map_map]; rfl
  rw [severals, hB, hA, hC, rsum_flatMap, range, rsum_cons, rsum_cons]
  refine add_le two (add_le ?_ ?_)
  · have := each 1
    rw [triples, hB, hA, hC]; exact this
  · rw [rsum_map]
    refine Rat.le_trans (rsum_le fun k _ => Rat.le_trans (each (k + 2)) (many (k + 2))) ?_
    rw [rsum_mul]
    exact Rat.mul_le_mul_of_nonneg_left (geometric _) (Rat.mul_nonneg (Rat.mul_nonneg α₀ β₀) T₀)

private theorem wgt_scaled {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {μ : Rat} (μ₀ : 0 ≤ μ) (μ₁ : μ ≤ 1) : ∀ {l : List Nat}, l ≠ [] → wgt (fun i => μ * q i) l ≤ μ * wgt q l := by
  have less : ∀ l : List Nat, wgt (fun i => μ * q i) l ≤ wgt q l := fun l => wgt_mono (fun i => Rat.mul_nonneg μ₀ (q₀ i)) (fun i => by
    have := Rat.mul_le_mul_of_nonneg_right μ₁ (q₀ i); rwa [Rat.one_mul] at this) l
  intro l ne
  cases l with
  | nil => exact absurd rfl ne
  | cons i l =>
    simp only [wgt]
    have := Rat.mul_le_mul_of_nonneg_left (less l) (Rat.mul_nonneg μ₀ (q₀ i))
    grind

variable (K) (G) (ρ) (y) (L) in
/-- **What can spoil it**: a chain from side to side (`ω`), one arc (`t`), two, three, and more. -/
def spoiled (D : Nat × Nat → Nat → Rat) (t : Nat × Nat → Rat) (σ ω α β θ κ : Rat) : Rat :=
  ω + ((rsum (K.sources G ρ) fun s => t s.1) + (K.pairs G ρ y L D + (K.triples G ρ y L D + α * β * σ ^ (K.worth y K.err - K.slack y).toNat * (θ ^ 2 * κ))))

/-- **How likely it is that a curve is alone**, if an error on the edge `i` is at most as likely as `μ · q i`, with `μ ≤ 1`. -/
theorem lonely_le {ps : List Rat} (law : Law ps) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {μ : Rat} (μ₀ : 0 ≤ μ) (μ₁ : μ ≤ 1) (hq : ∀ i, ps.getD i 0 ≤ μ * q i)
    (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) {D : Nat × Nat → Nat → Rat} (D₀ : ∀ e j, 0 ≤ D e j) (rows : ∀ s ∈ K.sources G ρ, Losses d y L q D s)
    {ω : Rat} (chains : rsum (wholes S) (wgt q) ≤ ω) {t : Nat × Nat → Rat} (one : ∀ s ∈ K.sources G ρ, upTo q s.2 (K.most y c L s.1) ≤ t s.1)
    {τ σ α β θ κ : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : τ * σ = 1) (hα : tilts d y L τ D (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) * σ ^ (-L).toNat ≤ α)
    (hβ : tilts d y L τ D (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) * σ ^ (-L).toNat ≤ β) (hθ : tilts d y L τ D (K.mids (S := S) ρ N.m) * σ ^ (-L).toNat ≤ θ)
    (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - θ)) :
    wgt (fun i => ps.getD i 0) K.errors * calmly (fun i => ps.getD i 0) (K.around S ρ) * (1 - μ * K.spoiled G ρ y L D t σ ω α β θ κ) ≤ Pr ps (K.Lonely S ρ c y) := by
  classical
  have nodup : (K.errors ++ K.around S ρ).Nodup := List.nodup_append.2 ⟨errors_nodup, List.nodup_range.filter _, fun a ha b hb e =>
    (of_decide_eq_true (List.mem_filter.1 hb).2).2 (e ▸ ha)⟩
  refine Rat.le_trans ?_ (Rat.le_trans (alone_le law nodup hq (K.spoils G ρ y c L)) (Pr_mono law fun z h => lonely_of_alone ok top bottom h))
  refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg (wgt_nonneg law.getD_nonneg _) (calmly_nonneg law.getD_le_one _))
  have two : rsum (K.singles G ρ y c L) (wgt q) ≤ rsum (K.sources G ρ) fun s => t s.1 := by
    rw [singles, rsum_flatMap]
    refine rsum_le fun s hs => Rat.le_trans (le_of_same ?_) (one s hs)
    rw [rsum_map, rsum_filter, upTo]
    exact rsum_congr fun a _ => by simp only [decide_eq_true_eq]
  have three := severals_le (K := K) (G := G) (ρ := ρ) q₀ D₀ rows τ₀ σ₁ inv hα hβ hθ κ₀ hκ
  have all : rsum (K.spoils G ρ y c L) (wgt fun i => μ * q i) ≤ μ * (rsum (wholes S) (wgt q) + (rsum (K.singles G ρ y c L) (wgt q) + rsum (K.severals G ρ y L) (wgt q))) := by
    rw [← rsum_append, ← rsum_append, ← rsum_mul, spoils, rsum_filter]
    refine rsum_le fun l _ => ?_
    split
    · next h => exact wgt_scaled q₀ μ₀ μ₁ (by rintro rfl; cases h)
    · exact Rat.mul_nonneg μ₀ (wgt_nonneg q₀ _)
  have less {a b : Rat} (h : a ≤ b) : 1 - b ≤ 1 - a := by grind
  exact less (Rat.le_trans all (Rat.mul_le_mul_of_nonneg_left (add_le chains (add_le two three)) μ₀))
end Curve
end LerProof
