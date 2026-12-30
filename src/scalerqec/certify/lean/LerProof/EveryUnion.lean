import LerProof.EveryApart
import LerProof.EveryOnce
import LerProof.EveryRaise
/-!
# How likely it is that a curve is alone

The errors that spoil `Lonely` are lists: a chain from side to side, one arc between two places of the curve or from such a place to a side (`sources`), or several arcs together.
Each list has a probability, and what an arc may lose depends only on the levels between its two ends (`Curve.limit`).  So (`lonely_le`)

    ℙ[ `K` is alone ]  ≥  ℙ[T] · ℙ[ nothing close to the curve ] · (1 - Σ one arc - Σ several arcs - Σ chains)

Several arcs may lose together what the levels between them weigh, less the slack, and none of them is enough alone.  Each unit that an arc loses costs a factor `1 / σ`, and each unit
that they may lose together gives a factor `σ` back (`product_le`).  So the sum over several arcs is a product of sums over one arc each (`severals_le`).
-/
namespace LerProof
open DecoderProof
open Net (edges)
open Memory (add_le raise raise_nonneg raise_sum raise_zero geometric)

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
abbrev Origin := (Nat × Nat) × List (Int × List Nat)

variable (S) in
/-- The way to a place. -/
def toPlace (ρ b : Nat) : Goal α := ⟨fun P => S.gap P (S.spot b), fun P => decide (ρ ≤ S.gap (S.spot b) P), []⟩

theorem toPlace_fits {ρ b : Nat} (hb : b < N.n) : (toPlace S ρ b).Fits S b := ⟨fun _ _ => Nat.le_refl _, fun h => absurd hb h⟩

variable (S) in
/-- Two sides as goals. -/
structure Sides where
  near : Goal α
  far : Goal α
  near_fits : near.Fits S N.near
  far_fits : far.Fits S N.far
  near_free P : near.free P = true
  far_free P : far.free P = true

namespace Curve
variable (K : Curve N lev d) (G : Sides S) (ρ n : Nat)

/-- The arcs from the near side to a place of the curve. -/
def nears : List Origin := K.places.map fun b => ((0, lev b), arcs S G.near ρ n (S.spot b))
/-- The arcs from a place of the curve to the far side. -/
def fars : List Origin := K.places.map fun a => ((lev a, d), arcs S G.far ρ n (S.spot a))
/-- The arcs between two places of the curve. -/
def mids : List Origin := (pairsOf K.places).map fun e => ((lev e.1, lev e.2), arcs S (toPlace S ρ e.2) ρ n (S.spot e.1))

variable {K G ρ n}

theorem _root_.LerProof.Path.all {a b : Nat} {T : List Dart} (h : Path N a T b) : ∀ t ∈ T, N.joins t.i t.a t.b = true ∧ t.a < N.n := by
  induction T generalizing a with
  | nil => exact nofun
  | cons t T ih => exact List.forall_mem_cons.2 ⟨⟨h.2.1, h.2.2.1⟩, ih h.2.2.2⟩

/-- **Every arc is one of these.** -/
theorem arc_source (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) {F : Nat → Bool} (away : ∀ i, F i = true → ¬K.Close S ρ i) {p : Piece} (arc : Piece.Arc N K.Place F p)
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
  have free {a b g : Nat} {T : List Dart} (h : K.Place b) (hb : b < N.n) (path : Path N a T g) : ∀ t ∈ T, F t.i = true → t.b < N.n → (toPlace S ρ b).free (S.spot t.b) = true := fun t ht on lt => by
    obtain ⟨join, -⟩ := path.all t ht
    exact decide_eq_true (Nat.not_lt.1 fun c => away _ on ⟨b, h, hb, t.b, t.a, Net.joins_symm ▸ join, lt, c⟩)
  have near_le : N.near ≤ N.near := Nat.le_refl _
  by_cases ha : p.a = N.near
  · -- from the near side
    have hb := inner stop (fun e => ?_) (part ha)
    · have path := walk_turn walk ok (part ha)
      rw [ha] at path
      obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) G.near_fits (ρ := ρ) (n := n) path (by rw [turn_edges, List.length_reverse]; exact few)
        (by rw [turn_edges, ne_eq, List.reverse_eq_nil_iff]; exact some) (far stop hb path) (fun _ _ _ _ => G.near_free _) (here _)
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
      obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) G.far_fits (ρ := ρ) (n := n) path few some (far start h path) (fun _ _ _ _ => G.far_free _) (here _)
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
        obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) (toPlace_fits (ρ := ρ) h') (ρ := ρ) (n := n) path few some (far start h path) (free stop h' path) (here _)
        refine ⟨_, .inr (.inr (List.mem_map.2 ⟨_, m, rfl⟩)), ?_, t, ht, .inl e, by simpa using le⟩
        have := places_rise _ m
        simp only at this ⊢; rw [Nat.min_eq_left this, Nat.max_eq_right this]
      · have path := walk_turn walk ok hb
        obtain ⟨t, ht, e, le⟩ := path_arcs (F := F) (toPlace_fits (ρ := ρ) h) (ρ := ρ) (n := n) path (by rw [turn_edges, List.length_reverse]; exact few)
          (by rw [turn_edges, ne_eq, List.reverse_eq_nil_iff]; exact some) (far stop h' path) (free start h path) (here _)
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
def items (s : List Origin) : List Item := s.flatMap fun s => s.2.map fun t => (s.1, t)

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

theorem rsum_items (l : List Origin) (f : Item → Rat) : rsum (items l) f = rsum l fun s => rsum s.2 fun t => f (s.1, t) := by
  rw [items, rsum_flatMap]; exact rsum_congr fun s _ => rsum_map _ _ _

section
variable (d : Nat) (y : Nat → Nat) (low : Nat × Nat → Int)

/-- The arc loses more than `low` says, and less than its levels weigh. -/
def Fine (i : Item) : Prop := low i.1 < i.2.1 ∧ i.2.1 < width d y i.1

instance (i : Item) : Decidable (Fine d y low i) := by unfold Fine; infer_instance

/-- An arc with the factor `1 / σ` for each unit that it loses. -/
def tilted (σ τ : Rat) (q : Nat → Rat) (i : Item) : Rat := if Fine d y low i then wgt q i.2.2 * raise σ τ (-i.2.1) else 0

/-- **How likely an arc of this source is**, with the factor `1 / σ` for each unit that it loses. -/
def tilt (σ τ : Rat) (q : Nat → Rat) (s : Origin) : Rat := rsum s.2 fun t => tilted d y low σ τ q (s.1, t)

/-- All arcs of a list. -/
def product (σ τ : Rat) (q : Nat → Rat) (A : List Item) : Rat := A.foldr (fun i z => tilted d y low σ τ q i * z) 1

variable {d y low} {q : Nat → Rat} {σ τ : Rat}

theorem tilted_nonneg (q₀ : ∀ i, 0 ≤ q i) (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (i : Item) : 0 ≤ tilted d y low σ τ q i := by
  unfold tilted; split
  · exact Rat.mul_nonneg (wgt_nonneg q₀ _) (raise_nonneg σ₀ τ₀ _)
  · exact Rat.le_refl

theorem tilt_nonneg (q₀ : ∀ i, 0 ≤ q i) (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (s : Origin) : 0 ≤ tilt d y low σ τ q s := rsum_nonneg fun _ _ => tilted_nonneg q₀ σ₀ τ₀ _

theorem product_nonneg (q₀ : ∀ i, 0 ≤ q i) (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (A : List Item) : 0 ≤ product d y low σ τ q A := by
  induction A with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons i A ih => exact Rat.mul_nonneg (tilted_nonneg q₀ σ₀ τ₀ i) ih

theorem product_eq (inv : σ * τ = 1) {A : List Item} (fine : ∀ i ∈ A, Fine d y low i) : product d y low σ τ q A = wgt q (allErrors A) * raise σ τ (-isum A fun i => i.2.1) := by
  induction A with
  | nil => show (1 : Rat) = 1 * raise σ τ 0; rw [raise_zero, Rat.mul_one]
  | cons i A ih =>
    obtain ⟨hi, fine⟩ := List.forall_mem_cons.1 fine
    show tilted d y low σ τ q i * product d y low σ τ q A = _
    rw [tilted, if_pos hi, ih fine, isum_cons, show allErrors (i :: A) = i.2.2 ++ allErrors A from List.flatMap_cons, wgt_append, Int.neg_add, raise_sum inv]
    grind

/-- **Arcs that lose at most `m` together.** -/
theorem product_le (q₀ : ∀ i, 0 ≤ q i) (σ₁ : 1 ≤ σ) (inv : σ * τ = 1) {A : List Item} (fine : ∀ i ∈ A, Fine d y low i) {m : Int} (le : (isum A fun i => i.2.1) ≤ m) :
    wgt q (allErrors A) ≤ raise σ τ m * product d y low σ τ q A := by
  have one : 1 ≤ raise σ τ (m + -isum A fun i => i.2.1) := by
    unfold raise; rw [if_pos (by omega)]
    have := pow_ge σ₁ (Nat.zero_le (m + -isum A fun i => i.2.1).toNat); rwa [Rat.pow_zero] at this
  have := Rat.mul_le_mul_of_nonneg_left one (wgt_nonneg q₀ (allErrors A))
  rw [raise_sum inv] at this
  rw [product_eq inv fine]; grind

theorem tuples_product (l : List Item) (k : Nat) : rsum (tuples l k) (product d y low σ τ q) = (rsum l (tilted d y low σ τ q)) ^ k := by
  induction k with
  | zero => rw [tuples, rsum_cons, rsum_nil, Rat.add_zero, Rat.pow_zero]; rfl
  | succ k ih =>
    rw [tuples, rsum_flatMap, Rat.pow_succ, Rat.mul_comm, ← ih, Rat.mul_comm, ← rsum_mul]
    refine rsum_congr fun i _ => ?_
    rw [rsum_map, Rat.mul_comm, ← rsum_mul]; rfl

/-- The arcs of a list, one, one, and `k` between them. -/
def combos (A C B : List Item) (k : Nat) : List (List Item) := A.flatMap fun f => C.flatMap fun g => (tuples B k).map fun M => f :: g :: M

theorem combos_product (A C B : List Item) (k : Nat) : rsum (combos A C B k) (product d y low σ τ q) =
    rsum A (tilted d y low σ τ q) * rsum C (tilted d y low σ τ q) * (rsum B (tilted d y low σ τ q)) ^ k := by
  rw [combos, rsum_flatMap, ← tuples_product, Rat.mul_assoc, Rat.mul_comm, ← rsum_mul]
  refine rsum_congr fun f _ => ?_
  rw [rsum_flatMap, Rat.mul_comm (rsum C _), Rat.mul_comm (_ * _), ← rsum_mul, ← rsum_mul]
  refine rsum_congr fun g _ => ?_
  rw [rsum_map, Rat.mul_comm (rsum (tuples B k) _), ← Rat.mul_assoc, ← rsum_mul]
  exact rsum_congr fun M _ => by rw [Rat.mul_assoc]; rfl

theorem items_tilt (B : List Origin) : rsum (items B) (tilted d y low σ τ q) = rsum B (tilt d y low σ τ q) := rsum_items _ _
end

/-! ## All lists that spoil it -/

namespace Curve
variable (K : Curve N lev d) (G : Sides S) (ρ : Nat) (y : Nat → Nat) (c L : Int)

/-- Chains from side to side in which the errors weigh at least as much as the gaps. -/
def wholes (S : Ways N α) : List (List Nat) := ((S.starts N.m).filter fun w => decide (w.2 ≤ N.len w.1)).map (·.1)

/-- The arcs from the near side, to the far side, and between two places. -/
def sources : List Origin := K.nears G ρ N.m ++ (K.fars G ρ N.m ++ K.mids (S := S) ρ N.m)

/-- What an arc may lose, and never less than `L - 1`. -/
def most (e : Nat × Nat) : Int := max (K.limit y c e) (L - 1)

/-- One arc that loses at most what it may lose. -/
def singles : List (List Nat) := (K.sources G ρ).flatMap fun s => (s.2.filter fun t => decide (t.1 ≤ K.most y c L s.1)).map (·.2)

/-- Several arcs lose too little together, and none of them alone. -/
def Low (A : List Item) : Prop := (∀ i ∈ A, Fine d y (K.most y c L) i) ∧ (isum A fun i => i.2.1) + K.slack y ≤ K.worth y (parity A)

open Classical in
/-- Several arcs that lose too little together. -/
noncomputable def severals : List (List Nat) := (List.range (N.m + 2)).flatMap fun k =>
  ((combos (items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m)) (items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m)) (items (K.mids (S := S) ρ N.m)) k).filter fun A => decide (K.Low y c L A)).map allErrors

/-- All of them, and each has an error in it. -/
noncomputable def spoils : List (List Nat) := (wholes S ++ (K.singles G ρ y c L ++ K.severals G ρ y c L)).filter fun l => !l.isEmpty

variable {K G ρ y c L}

theorem cover_width {a b : Nat} : cover lev d y a b = width d y (min (lev a) (lev b), max (lev a) (lev b)) :=
  lsum_congr fun l _ => by rw [between_levels]; rfl

/-- The pieces of a list as items of the sources. -/
theorem pieces_items {low : Nat × Nat → Int} {F : Nat → Bool} {R : Piece → Prop} {B : List Item} (h : ∀ p, R p → ∃ i ∈ B, i.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧
      i.2.2.Perm (p.errors F) ∧ i.2.1 ≤ cost N F p.T ∧ low i.1 < i.2.1) :
    ∀ {A : List Piece}, (∀ p ∈ A, R p ∧ cost N F p.T < cover lev d y p.a p.b) → ∃ I : List Item, I.length = A.length ∧ (∀ i ∈ I, i ∈ B) ∧ (allErrors I).Perm (A.flatMap (Piece.errors F)) ∧
      (isum I fun i => i.2.1) ≤ losses N F A ∧ (∀ l, parity I l = flips lev Piece.ends A l) ∧ ∀ i ∈ I, Fine d y low i := by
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
  have no {l : List Nat} (hl : l ∈ wholes S ++ (K.singles G ρ y c L ++ K.severals G ρ y c L)) (ne : l ≠ []) (nodup : l.Nodup) (all : ∀ i ∈ l, F i = true) : False :=
    none l (List.mem_filter.2 ⟨hl, by cases l; exact absurd rfl ne; rfl⟩) nodup (fun i hi => ⟨(F_on (all i hi)).2, fun m => away i (all i hi) (of_decide_eq_true (List.mem_filter.1 m).2).1⟩) fun i hi => (F_on (all i hi)).1
  have errs (p : Piece) : ∀ i ∈ p.errors F, F i = true := fun i hi => (List.mem_filter.1 hi).2
  have small {p : Piece} (arc : Piece.Arc N K.Place F p) (nodup : (p.errors F).Nodup) : (p.errors F).length ≤ N.m :=
    length_le nodup fun i hi => arc.walk.lt i (List.mem_filter.1 hi).1
  -- one arc
  have single {p : Piece} (arc : Piece.Arc N K.Place F p) (nodup : (p.errors F).Nodup) (part : p.a = N.near → p.b ≠ N.far) :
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
    have item {R : Piece → Prop} {B : List Origin} (h : ∀ p, R p → p ∈ [f] ++ (M ++ [g]) ∧ ∀ s, (s ∈ K.nears G ρ N.m ∧ p.a = N.near ∨ s ∈ K.fars G ρ N.m ∧ p.b = N.far ∨ s ∈ K.mids (S := S) ρ N.m) → s ∈ B) :
        ∀ p, R p → ∃ i ∈ items B, i.1 = (min (lev p.a) (lev p.b), max (lev p.a) (lev p.b)) ∧ i.2.2.Perm (p.errors F) ∧ i.2.1 ≤ cost N F p.T ∧ K.most y c L i.1 < i.2.1 := fun p hp => by
      obtain ⟨hp, sub⟩ := h p hp
      obtain ⟨s, hs, levels, t, ht, perm, le, more⟩ := single (arcs p hp) (one p hp) (whole p hp)
      exact ⟨(s.1, t), List.mem_flatMap.2 ⟨s, sub s hs, List.mem_map.2 ⟨t, ht, rfl⟩⟩, levels, perm, le, more⟩
    have less (p : Piece) (hp : p ∈ [f] ++ (M ++ [g])) : cost N F p.T < cover lev d y p.a p.b := (each p hp).2
    have in_f : f ∈ [f] ++ (M ++ [g]) := List.mem_append_left _ (List.mem_singleton_self _)
    have in_M {p : Piece} (h : p ∈ M) : p ∈ [f] ++ (M ++ [g]) := List.mem_append_right _ (List.mem_append_left _ h)
    have in_g : g ∈ [f] ++ (M ++ [g]) := List.mem_append_right _ (List.mem_append_right _ (List.mem_singleton_self _))
    obtain ⟨I₁, len₁, mem₁, perm₁, le₁, par₁, win₁⟩ := pieces_items (y := y) (low := K.most y c L) (R := fun p => p = f) (B := items (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m))
      (item fun p hp => ⟨hp ▸ in_f, fun s hs => by
        rcases hs with ⟨h, -⟩ | ⟨-, h⟩ | h
        · exact List.mem_append_left _ h
        · exact absurd h (ends.2 p (by rw [hp]; exact List.mem_append_left _ (List.mem_singleton_self _)))
        · exact List.mem_append_right _ h⟩) (A := [f]) fun p hp => by obtain rfl := List.mem_singleton.1 hp; exact ⟨rfl, less p in_f⟩
    obtain ⟨I₂, len₂, mem₂, perm₂, le₂, par₂, win₂⟩ := pieces_items (y := y) (low := K.most y c L) (R := fun p => p ∈ M) (B := items (K.mids (S := S) ρ N.m))
      (item fun p hp => ⟨in_M hp, fun s hs => by
        rcases hs with ⟨-, h⟩ | ⟨-, h⟩ | h
        · exact absurd h (ends.1 p (List.mem_append_left _ hp))
        · exact absurd h (ends.2 p (List.mem_append_right _ hp))
        · exact h⟩) (A := M) fun p hp => ⟨hp, less p (in_M hp)⟩
    obtain ⟨I₃, len₃, mem₃, perm₃, le₃, par₃, win₃⟩ := pieces_items (y := y) (low := K.most y c L) (R := fun p => p = g) (B := items (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m))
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
theorem rsum_kept {β : Type} (l : List β) (p : β → Bool) (f : β → Rat) : rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons, rsum_cons, ← ih]; split <;> simp [Rat.zero_add]

theorem worth_le (o : Nat → Bool) : K.worth y o ≤ K.worth y K.err := lsum_le fun l _ => by
  rw [side]; cases o l <;> cases K.err l <;> simp <;> omega

variable (K) (y) (G) (ρ) in
/-- **Two arcs**, that lose at most what the levels say on which only one of them is, and **more arcs**, that lose at most as much as `C'` weighs: each arc after the second one costs
a factor `θ` that is small, so all together are at most `θ κ` with `κ = 1 / (1 - θ)`. -/
def several (σ τ κ : Rat) (h : Nat × Nat → Rat) : Rat :=
  rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) (fun s => rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) fun s' =>
    raise σ τ (K.worth y (fun l => inside l s.1 ^^ inside l s'.1) - K.slack y) * (h s.1 * h s'.1)) +
  raise σ τ (K.worth y K.err - K.slack y) * (rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) (fun s => h s.1) * rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) (fun s => h s.1) *
    (rsum (K.mids (S := S) ρ N.m) (fun s => h s.1) * κ))

/-- **Several arcs that lose too little together.** -/
theorem severals_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {h : Nat × Nat → Rat} {σ τ κ : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : σ * τ = 1)
    (rows : ∀ s ∈ K.sources G ρ, tilt d y (K.most y c L) σ τ q s ≤ h s.1) (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - rsum (K.mids (S := S) ρ N.m) fun s => h s.1)) :
    rsum (K.severals G ρ y c L) (wgt q) ≤ K.several G ρ y σ τ κ h := by
  classical
  have σ₀ : 0 ≤ σ := by grind
  have inA : ∀ s ∈ K.nears G ρ N.m ++ K.mids (S := S) ρ N.m, tilt d y (K.most y c L) σ τ q s ≤ h s.1 := fun s h => rows s (by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_append_right _ h))
  have inC : ∀ s ∈ K.mids (S := S) ρ N.m ++ K.fars G ρ N.m, tilt d y (K.most y c L) σ τ q s ≤ h s.1 := fun s h => rows s (by
    rcases List.mem_append.1 h with h | h
    · exact List.mem_append_right _ (List.mem_append_right _ h)
    · exact List.mem_append_right _ (List.mem_append_left _ h))
  have inB : ∀ s ∈ K.mids (S := S) ρ N.m, tilt d y (K.most y c L) σ τ q s ≤ h s.1 := fun s h => inA s (List.mem_append_right _ h)
  unfold several severals
  generalize K.nears G ρ N.m ++ K.mids (S := S) ρ N.m = A at *
  generalize K.mids (S := S) ρ N.m ++ K.fars G ρ N.m = C at *
  generalize K.mids (S := S) ρ N.m = B at *
  have r₀ (m : Int) : 0 ≤ raise σ τ m := raise_nonneg σ₀ τ₀ m
  have p₀ (i : Item) := tilted_nonneg (d := d) (y := y) (low := K.most y c L) q₀ σ₀ τ₀ i
  have t₀ (s : Origin) := tilt_nonneg (d := d) (y := y) (low := K.most y c L) q₀ σ₀ τ₀ s
  have sum₀ (l : List Origin) : 0 ≤ rsum l (tilt d y (K.most y c L) σ τ q) := rsum_nonneg fun s _ => t₀ s
  have mul_le {a b a' b' : Rat} (a₀ : 0 ≤ a) (b₀ : 0 ≤ b) (h : a ≤ a') (h' : b ≤ b') : a * b ≤ a' * b' :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h' a₀) (Rat.mul_le_mul_of_nonneg_right h (Rat.le_trans b₀ h'))
  rw [rsum_flatMap, List.range_succ_eq_map, rsum_cons, rsum_map Nat.succ]
  refine add_le ?_ ?_
  · -- two arcs
    rw [rsum_map, rsum_kept, combos, rsum_flatMap]
    have : rsum (items A) (fun f => rsum (items C) fun g => raise σ τ (K.worth y (fun l => inside l f.1 ^^ inside l g.1) - K.slack y) * (tilted d y (K.most y c L) σ τ q f * tilted d y (K.most y c L) σ τ q g)) ≤
        rsum A fun s => rsum C fun s' => raise σ τ (K.worth y (fun l => inside l s.1 ^^ inside l s'.1) - K.slack y) * (h s.1 * h s'.1) := by
      rw [rsum_items]
      refine rsum_le fun s hs => ?_
      rw [rsum_congr fun t _ => rsum_items _ _, rsum_comm]
      refine rsum_le fun s' hs' => ?_
      refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (mul_le (t₀ s) (t₀ s') (inA s hs) (inC s' hs')) (r₀ _))
      dsimp only
      generalize raise σ τ _ = u
      have inner (t : Int × List Nat) : rsum s'.2 (fun t' => u * (tilted d y (K.most y c L) σ τ q (s.1, t) * tilted d y (K.most y c L) σ τ q (s'.1, t'))) =
          u * tilt d y (K.most y c L) σ τ q s' * tilted d y (K.most y c L) σ τ q (s.1, t) := by
        rw [rsum_mul, rsum_mul, tilt]; grind
      rw [rsum_congr fun t _ => inner t, rsum_mul, ← tilt]; grind
    refine Rat.le_trans (rsum_le fun f _ => ?_) this
    rw [rsum_flatMap]
    refine rsum_le fun g _ => ?_
    rw [rsum_map, tuples, rsum_cons, rsum_nil, Rat.add_zero]
    split
    · next h =>
      obtain ⟨fine, le⟩ := of_decide_eq_true h
      have par : parity [f, g] = fun l => inside l f.1 ^^ inside l g.1 := funext fun l => by simp [parity]
      rw [par] at le
      refine Rat.le_trans (product_le (low := K.most y c L) (y := y) (d := d) q₀ σ₁ inv fine (m := K.worth y (fun l => inside l f.1 ^^ inside l g.1) - K.slack y) (by omega)) (le_of_same ?_)
      show _ * (_ * (_ * 1)) = _
      rw [Rat.mul_one]
    · exact Rat.mul_nonneg (r₀ _) (Rat.mul_nonneg (p₀ _) (p₀ _))
  · -- more arcs
    have each (k : Nat) : rsum (((combos (items A) (items C) (items B) (k + 1)).filter fun A => decide (K.Low y c L A)).map allErrors) (wgt q) ≤
        raise σ τ (K.worth y K.err - K.slack y) * (rsum A (tilt d y (K.most y c L) σ τ q) * rsum C (tilt d y (K.most y c L) σ τ q)) * (rsum B (tilt d y (K.most y c L) σ τ q)) ^ (k + 1) := by
      rw [rsum_map, rsum_kept]
      have : rsum (combos (items A) (items C) (items B) (k + 1)) (fun A => raise σ τ (K.worth y K.err - K.slack y) * product d y (K.most y c L) σ τ q A) = _ := rsum_mul _ _ _
      rw [combos_product, items_tilt, items_tilt, items_tilt, ← Rat.mul_assoc] at this
      rw [← this]
      refine rsum_le fun M _ => ?_
      split
      · next h =>
        obtain ⟨fine, le⟩ := of_decide_eq_true h
        have := K.worth_le (y := y) (parity M)
        exact product_le q₀ σ₁ inv fine (by omega)
      · exact Rat.mul_nonneg (r₀ _) (product_nonneg q₀ σ₀ τ₀ _)
    refine Rat.le_trans (rsum_le fun k _ => each k) ?_
    have θ₀ := sum₀ B
    have θ_le : rsum B (tilt d y (K.most y c L) σ τ q) ≤ rsum B fun s => h s.1 := rsum_le inB
    have small : rsum B (tilt d y (K.most y c L) σ τ q) ≤ (rsum B fun s => h s.1) * κ * (1 - rsum B (tilt d y (K.most y c L) σ τ q)) := by
      generalize rsum B (tilt d y (K.most y c L) σ τ q) = t at *
      generalize (rsum B fun s => h s.1) = u at *
      have u₀ := Rat.le_trans θ₀ θ_le
      have a := Rat.mul_le_mul_of_nonneg_left hκ u₀
      have b := Rat.mul_le_mul_of_nonneg_left (show 1 - u ≤ 1 - t by grind) (Rat.mul_nonneg u₀ κ₀)
      grind
    have sum := geometric θ₀ small (Rat.mul_nonneg (Rat.le_trans θ₀ θ_le) κ₀) (N.m + 1)
    have XY : rsum A (tilt d y (K.most y c L) σ τ q) * rsum C (tilt d y (K.most y c L) σ τ q) ≤ (rsum A fun s => h s.1) * rsum C fun s => h s.1 :=
      mul_le (sum₀ A) (sum₀ C) (rsum_le inA) (rsum_le inC)
    have XY₀ := Rat.mul_nonneg (sum₀ A) (sum₀ C)
    rw [rsum_mul, Rat.mul_assoc]
    refine Rat.mul_le_mul_of_nonneg_left (mul_le XY₀ (rsum_nonneg fun k _ => Rat.pow_nonneg θ₀) XY ?_) (r₀ _)
    exact Rat.le_trans (le_of_same (rsum_congr fun k _ => by rw [Rat.pow_succ, Rat.mul_comm])) sum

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

variable (K) (G) (ρ) (y) in
/-- **What can spoil it**: a chain from side to side (`ω`), one arc (`t`), and several. -/
def spoiled (ω : Rat) (t : Nat × Nat → Rat) (σ τ κ : Rat) (h : Nat × Nat → Rat) : Rat := ω + (rsum (K.sources G ρ) (fun s => t s.1) + K.several G ρ y σ τ κ h)

/-- **How likely it is that a curve is alone**, if an error on the edge `i` is at most as likely as `μ · q i`, with `μ ≤ 1`. -/
theorem lonely_le {ps : List Rat} (law : Law ps) {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {μ : Rat} (μ₀ : 0 ≤ μ) (μ₁ : μ ≤ 1) (hq : ∀ i, ps.getD i 0 ≤ μ * q i)
    (ok : N.Ok) (top : lev N.far = d) (bottom : lev N.near = 0) {ω : Rat} (chains : rsum (wholes S) (wgt q) ≤ ω) {t h : Nat × Nat → Rat} (one : ∀ s ∈ K.sources G ρ, upTo q s.2 (K.most y c L s.1) ≤ t s.1)
    {σ τ κ : Rat} (τ₀ : 0 ≤ τ) (σ₁ : 1 ≤ σ) (inv : σ * τ = 1) (rows : ∀ s ∈ K.sources G ρ, tilt d y (K.most y c L) σ τ q s ≤ h s.1)
    (κ₀ : 0 ≤ κ) (hκ : 1 ≤ κ * (1 - rsum (K.mids (S := S) ρ N.m) fun s => h s.1)) :
    wgt (fun i => ps.getD i 0) K.errors * calmly (fun i => ps.getD i 0) (K.around S ρ) * (1 - μ * K.spoiled G ρ y ω t σ τ κ h) ≤ Pr ps (K.Lonely S ρ c y) := by
  classical
  have nodup : (K.errors ++ K.around S ρ).Nodup := List.nodup_append.2 ⟨errors_nodup, List.nodup_range.filter _, fun a ha b hb e =>
    (of_decide_eq_true (List.mem_filter.1 hb).2).2 (e ▸ ha)⟩
  refine Rat.le_trans ?_ (Rat.le_trans (alone_le law nodup hq (K.spoils G ρ y c L)) (Pr_mono law fun z h => lonely_of_alone ok top bottom h))
  refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg (wgt_nonneg law.getD_nonneg _) (calmly_nonneg law.getD_le_one _))
  have two : rsum (K.singles G ρ y c L) (wgt q) ≤ rsum (K.sources G ρ) fun s => t s.1 := by
    rw [singles, rsum_flatMap]
    refine rsum_le fun s hs => Rat.le_trans (le_of_same ?_) (one s hs)
    rw [rsum_map, rsum_kept, upTo]
    exact rsum_congr fun a _ => by simp only [decide_eq_true_eq]
  have three := severals_le (K := K) (G := G) (ρ := ρ) q₀ τ₀ σ₁ inv rows κ₀ hκ
  have all : rsum (K.spoils G ρ y c L) (wgt fun i => μ * q i) ≤ μ * (rsum (wholes S) (wgt q) + (rsum (K.singles G ρ y c L) (wgt q) + rsum (K.severals G ρ y c L) (wgt q))) := by
    rw [← rsum_append, ← rsum_append, ← rsum_mul, spoils, rsum_kept]
    refine rsum_le fun l _ => ?_
    split
    · next h => exact wgt_scaled q₀ μ₀ μ₁ (by rintro rfl; cases h)
    · exact Rat.mul_nonneg μ₀ (wgt_nonneg q₀ _)
  have less {a b : Rat} (h : a ≤ b) : 1 - b ≤ 1 - a := by grind
  exact less (Rat.le_trans all (Rat.mul_le_mul_of_nonneg_left (add_le chains (add_le two three)) μ₀))
end Curve
end LerProof
