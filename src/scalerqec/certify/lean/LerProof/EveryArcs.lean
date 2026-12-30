import LerProof.EveryCut
/-!
# A chain from side to side, cut into arcs

`T` are errors that lead with the steps `C'` from side to side, and `z` has more errors besides `T`.  If a lightest correction `x` has `L(x) = L(z)`, then
a chain leads from side to side in which every edge is one of `x`, one of the other errors, or one of `C'` (`cut_pieces`).  Between the steps of `C'` it consists of
pieces.  A piece with errors is an *arc*: its *loss* is what its edges of `x` weigh, less what its errors weigh.  Edges of `x` weigh together at most as much as all others, and
a level that no arc and no step of `C'` crosses is crossed by edges of `x`.  So the losses of the arcs are at most (`arcs_exist`)

    Σ loss  ≤  Σ { ± y(l) | an odd number of arcs crosses level l } - s,        + for a level of `T`, - for a level of `C'`,

where `s` is what `C'` weighs less than `T`.  Some of these arcs have the same property and are as few as possible (`least_arcs`): one arc, or
several arcs that do not have it alone, and each of them loses less than all its levels weigh.
-/
namespace LerProof
open DecoderProof
open Net (edges)

/-! ## Sums over the levels -/

/-- The sum of `f` over the first `n` levels. -/
def lsum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => lsum n f + f n

theorem lsum_le {n : Nat} {f g : Nat → Int} (h : ∀ l < n, f l ≤ g l) : lsum n f ≤ lsum n g := by
  induction n with
  | zero => exact Int.le_refl _
  | succ n ih => have := ih fun l hl => h l (by omega); have := h n (by omega); simp only [lsum]; omega

theorem lsum_congr {n : Nat} {f g : Nat → Int} (h : ∀ l < n, f l = g l) : lsum n f = lsum n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [lsum, lsum, ih fun l hl => h l (by omega), h n (by omega)]

theorem lsum_add (n : Nat) (f g : Nat → Int) : lsum n (fun l => f l + g l) = lsum n f + lsum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [lsum, ih]; omega

theorem lsum_sub (n : Nat) (f g : Nat → Int) : lsum n (fun l => f l - g l) = lsum n f - lsum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [lsum, ih]; omega

theorem lsum_zero (n : Nat) : lsum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [lsum, ih]; rfl

theorem lsum_nonneg {n : Nat} {f : Nat → Int} (h : ∀ l < n, 0 ≤ f l) : 0 ≤ lsum n f := by
  have := lsum_le h; rwa [lsum_zero] at this

theorem lsum_one {n k : Nat} (hk : k < n) (c : Int) : lsum n (fun l => if l = k then c else 0) = c := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [lsum]
    by_cases h : k = n
    · rw [lsum_congr (g := fun _ => 0) fun l hl => if_neg (by omega), lsum_zero, if_pos h.symm, Int.zero_add]
    · rw [ih (by omega), if_neg (by omega), Int.add_zero]

/-- The sum of `f` over the members of a list. -/
def isum {α : Type} (S : List α) (f : α → Int) : Int := S.foldr (fun a s => f a + s) 0

section
variable {α : Type} (f : α → Int)
@[simp] theorem isum_nil : isum [] f = 0 := rfl
@[simp] theorem isum_cons (a : α) (S : List α) : isum (a :: S) f = f a + isum S f := rfl
theorem isum_append (S S' : List α) : isum (S ++ S') f = isum S f + isum S' f := by
  induction S with
  | nil => simp
  | cons a S ih => rw [List.cons_append, isum_cons, isum_cons, ih]; omega
end

/-! ## Levels that are crossed -/

variable {N : Net} (lev : Nat → Nat)

/-- The way from `a` to `b` crosses level `l`, which is between the heights `l` and `l + 1`. -/
def between (l a b : Nat) : Bool := decide (l < lev a) ^^ decide (l < lev b)

/-- An odd number of these ways crosses level `l`. -/
def flips {α : Type} (ends : α → Nat × Nat) (S : List α) (l : Nat) : Bool := S.foldr (fun p b => between lev l (ends p).1 (ends p).2 ^^ b) false

variable {lev}

theorem between_self (l a : Nat) : between lev l a a = false := Bool.xor_self _
theorem between_comm (l a b : Nat) : between lev l a b = between lev l b a := Bool.xor_comm ..
theorem between_trans (l a b c : Nat) : (between lev l a b ^^ between lev l b c) = between lev l a c := by
  simp only [between]; cases decide (l < lev a) <;> cases decide (l < lev b) <;> cases decide (l < lev c) <;> rfl

section
variable {α : Type} {ends : α → Nat × Nat}
theorem flips_cons (p : α) (S : List α) (l : Nat) : flips lev ends (p :: S) l = (between lev l (ends p).1 (ends p).2 ^^ flips lev ends S l) := rfl
theorem flips_append (S S' : List α) (l : Nat) : flips lev ends (S ++ S') l = (flips lev ends S l ^^ flips lev ends S' l) := by
  induction S with
  | nil => simp [flips]
  | cons p S ih => rw [List.cons_append, flips_cons, flips_cons, ih, Bool.xor_assoc]
end

/-- What the levels between `a` and `b` weigh. -/
def cover (lev : Nat → Nat) (d : Nat) (y : Nat → Nat) (a b : Nat) : Int := lsum d fun l => if between lev l a b then (y l : Int) else 0

theorem cover_nonneg {d : Nat} {y : Nat → Nat} (a b : Nat) : 0 ≤ cover lev d y a b := lsum_nonneg fun l _ => by split <;> omega

theorem cover_trans {d : Nat} {y : Nat → Nat} (a b c : Nat) : cover lev d y a c ≤ cover lev d y a b + cover lev d y b c := by
  rw [cover, cover, cover, ← lsum_add]
  refine lsum_le fun l _ => ?_
  rw [← between_trans l a b c]
  cases between lev l a b <;> cases between lev l b c <;> simp <;> omega

/-! ## Losses -/

/-- What the edges without an error weigh, less what the errors weigh. -/
def cost (N : Net) (F : Nat → Bool) (T : List Dart) : Int := isum T fun t => if F t.i then -(N.w t.i : Int) else N.w t.i

/-- A piece of a chain: its two ends and its edges. -/
structure Piece where
  a : Nat
  b : Nat
  T : List Dart

namespace Piece
/-- The errors of a piece. -/
def errors (F : Nat → Bool) (p : Piece) : List Nat := (edges p.T).filter F
/-- Its ends. -/
def ends (p : Piece) : Nat × Nat := (p.a, p.b)
/-- The first piece may begin at the near side and the last one end at the far side. -/
def Before (N : Net) (p q : Piece) : Prop := p.b ≠ N.far ∧ q.a ≠ N.near
end Piece

/-- An arc: a piece with errors, between two places in `V`. -/
structure Piece.Arc (N : Net) (V : Nat → Prop) (F : Nat → Bool) (p : Piece) : Prop where
  walk : N.Walk p.a p.T p.b
  start : V p.a
  stop : V p.b
  some : p.errors F ≠ []

/-- The ends of a dart. -/
def dartEnds (t : Dart) : Nat × Nat := (t.a, t.b)

theorem walk_far {a : Nat} {T : List Dart} (h : N.Walk N.far T a) : T = [] ∧ a = N.far := by
  cases T with
  | nil => exact ⟨rfl, h.symm⟩
  | cons t T => exact absurd h.2.1 h.1.2.2.1

section
variable {d : Nat} {y : Nat → Nat} (rise : ∀ i a b, N.joins i a b = true → cover lev d y a b ≤ N.w i)
include rise

theorem cover_walk {F : Nat → Bool} {T : List Dart} : ∀ {a b : Nat}, N.Walk a T b → (edges T).filter F = [] → cover lev d y a b ≤ cost N F T := by
  induction T with
  | nil =>
    intro a b h _
    obtain rfl : a = b := h
    refine Int.le_of_eq ?_
    rw [cover, lsum_congr (g := fun _ => 0) fun l _ => by rw [between_self]; rfl, lsum_zero]; rfl
  | cons t T ih =>
    intro a b h none
    obtain ⟨use, rfl, h⟩ := h
    have off : F t.i = false := by
      cases c : F t.i with
      | false => rfl
      | true => simp [c] at none
    have := ih h (by simpa [off] using none)
    have := rise t.i t.a t.b use.joins
    have := cover_trans (lev := lev) (d := d) (y := y) t.a t.b b
    rw [cost, isum_cons, ← cost]
    simp only [off, Bool.false_eq_true, if_false]; omega

/-- **A chain in pieces.**  The steps of `C` cut the chain: some of its pieces have errors (`S`), the others (`E`) weigh at least what their levels weigh. -/
theorem cut_pieces {V : Nat → Prop} {C F : Nat → Bool} (apart : ∀ i, F i = true → C i = false) (Vfar : V N.far) {W : List Dart} :
    ∀ {a₀ a : Nat} {T : List Dart}, N.Walk a₀ T a → V a₀ → N.Walk a W N.far → (∀ t ∈ W, C t.i = true → V t.a ∧ V t.b) →
    ∃ (S : List Piece) (E : List (Nat × Nat)), (∀ p ∈ S, Piece.Arc N V F p) ∧ S.Pairwise (Piece.Before N) ∧ (a₀ ≠ N.near → ∀ p ∈ S, p.a ≠ N.near) ∧
      ((∃ t ∈ W, C t.i = true) → ∀ p ∈ S, p.a = N.near → p.b ≠ N.far) ∧
      S.flatMap (Piece.errors F) = (edges (T ++ W)).filter F ∧
      isum S (fun p => cost N F p.T) + isum E (fun e => cover lev d y e.1 e.2) ≤ cost N F T + cost N F (W.filter fun t => !C t.i) ∧
      ∀ l, (flips lev Piece.ends S l ^^ (flips lev id E l ^^ flips lev dartEnds (W.filter fun t => C t.i) l)) = between lev l a₀ N.far := by
  -- one piece
  have close {a₀ a : Nat} {T : List Dart} (h : N.Walk a₀ T a) (v₀ : V a₀) (v : V a) :
      ∃ (S : List Piece) (E : List (Nat × Nat)), (∀ p ∈ S, Piece.Arc N V F p ∧ p.a = a₀ ∧ p.b = a) ∧ S.length ≤ 1 ∧ S.flatMap (Piece.errors F) = (edges T).filter F ∧
        isum S (fun p => cost N F p.T) + isum E (fun e => cover lev d y e.1 e.2) ≤ cost N F T ∧
        ∀ l, (flips lev Piece.ends S l ^^ flips lev id E l) = between lev l a₀ a := by
    by_cases none : (edges T).filter F = []
    · refine ⟨[], [(a₀, a)], nofun, Nat.zero_le _, by rw [none]; rfl, ?_, fun l => ?_⟩
      · have := cover_walk rise h none; simpa using this
      · simp [flips]
    · refine ⟨[⟨a₀, a, T⟩], [], fun p hp => ?_, Nat.le_refl _, ?_, ?_, fun l => ?_⟩
      · obtain rfl := List.mem_singleton.1 hp; exact ⟨⟨h, v₀, v, none⟩, rfl, rfl⟩
      · simp [Piece.errors]
      · simp
      · simp [flips, Piece.ends]
  induction W with
  | nil =>
    intro a₀ a T h v₀ hW _
    obtain rfl : a = N.far := hW
    obtain ⟨S, E, arcs, one, errs, le, par⟩ := close h v₀ Vfar
    refine ⟨S, E, fun p hp => (arcs p hp).1, ?_, fun h p hp => (arcs p hp).2.1 ▸ h, nofun, by rw [errs, List.append_nil], by simpa [cost] using le, fun l => ?_⟩
    · match S, one with
      | [], _ => exact .nil
      | [p], _ => exact List.pairwise_singleton _ _
    · rw [← par l]; simp [flips]
  | cons t W ih =>
    intro a₀ a T h v₀ hW hV
    obtain ⟨use, rfl, hW⟩ := hW
    have hV' := fun s hs => hV s (List.mem_cons_of_mem _ hs)
    cases c : C t.i with
    | false =>
      have snoc : N.Walk a₀ (T ++ [t]) t.b := h.snoc use
      obtain ⟨S, E, arcs, pair, first, whole, errs, le, par⟩ := ih snoc v₀ hW hV'
      refine ⟨S, E, arcs, pair, first, fun ⟨s, hs, e⟩ => whole ?_, by rw [errs, List.append_assoc]; rfl, ?_, fun l => ?_⟩
      · rcases List.mem_cons.1 hs with rfl | hs
        · rw [c] at e; cases e
        · exact ⟨s, hs, e⟩
      · rw [cost, isum_append, ← cost] at le
        rw [List.filter_cons, c, Bool.not_false, if_pos rfl]
        simp only [cost, isum_cons, isum_nil] at le ⊢; omega
      · rw [List.filter_cons, c, if_neg (by decide)]; exact par l
    | true =>
      obtain ⟨va, vb⟩ := hV t List.mem_cons_self c
      obtain ⟨S₁, E₁, arcs₁, one, errs₁, le₁, par₁⟩ := close h v₀ va
      obtain ⟨S, E, arcs, pair, first, whole, errs, le, par⟩ := ih (a₀ := t.b) (T := []) rfl vb hW hV'
      have first := first use.2.2.2
      have off : F t.i = false := by
        cases f : F t.i with
        | false => rfl
        | true => rw [apart _ f] at c; cases c
      refine ⟨S₁ ++ S, E₁ ++ E, fun p hp => (List.mem_append.1 hp).elim (fun h => (arcs₁ p h).1) (arcs p), ?_, fun ne p hp => ?_, fun _ p hp e => ?_, ?_, ?_, fun l => ?_⟩
      · refine List.pairwise_append.2 ⟨?_, pair, fun p hp q hq => ⟨?_, first q hq⟩⟩
        · match S₁, one with
          | [], _ => exact .nil
          | [p], _ => exact List.pairwise_singleton _ _
        · rw [(arcs₁ p hp).2.2]; exact use.2.2.1
      · exact (List.mem_append.1 hp).elim (fun h => (arcs₁ p h).2.1 ▸ ne) (first p)
      · rcases List.mem_append.1 hp with h | h
        · rw [(arcs₁ p h).2.2]; exact use.2.2.1
        · exact absurd e (first p h)
      · rw [List.flatMap_append, errs₁, errs]; simp [off]
      · rw [isum_append, isum_append, List.filter_cons, c, if_neg (by decide)]
        have zero : cost N F [] = 0 := rfl
        omega
      · rw [flips_append, flips_append, List.filter_cons, c, if_pos rfl, flips_cons, ← between_trans l a₀ t.a, ← between_trans l t.a t.b, ← par l, ← par₁ l]
        simp only [dartEnds]
        generalize flips lev Piece.ends S₁ l = p₁, flips lev Piece.ends S l = p₂, flips lev id E₁ l = p₃, flips lev id E l = p₄, flips lev dartEnds _ l = p₅,
          between lev l t.a t.b = p₆
        cases p₁ <;> cases p₂ <;> cases p₃ <;> cases p₄ <;> cases p₅ <;> cases p₆ <;> rfl
end

/-! ## The steps `C'` and the errors `T` -/

/-- **A curve from side to side with one step over each of the `d` levels.**  Step `l` is one of the errors `T` if `err l`, and one of `C'` if not.  On at most one level one more
step of `C'` leads from the end of a step to the beginning of the next one (`extra`, its level and its index). -/
structure Curve (N : Net) (lev : Nat → Nat) (d : Nat) where
  lo : Nat → Nat
  hi : Nat → Nat
  step : Nat → Nat
  err : Nat → Bool
  extra : Option (Nat × Nat)
  begins : lo 0 = N.near
  ends : ∀ l, l + 1 = d → hi l = N.far
  join : ∀ l < d, N.joins (step l) (lo l) (hi l) = true
  low : ∀ l < d, lev (lo l) = l
  high : ∀ l < d, lev (hi l) = l + 1
  inner : ∀ l, l + 1 < d → hi l < N.n ∧ lo (l + 1) < N.n
  link : ∀ l, l + 1 < d → hi l = lo (l + 1) ∨ ∃ i, extra = some (l + 1, i) ∧ N.joins i (hi l) (lo (l + 1)) = true
  spare : ∀ l i, extra = some (l, i) → 1 ≤ l ∧ l < d ∧ N.joins i (hi (l - 1)) (lo l) = true

namespace Curve
variable {d : Nat} (K : Curve N lev d)

/-- The errors `T`. -/
def errors : List Nat := ((List.range d).filter K.err).map K.step
/-- An edge of `C'`. -/
def Other (i : Nat) : Prop := (∃ l < d, K.err l = false ∧ i = K.step l) ∨ ∃ l, K.extra = some (l, i)
/-- A place of the curve, or a side. -/
def Place (a : Nat) : Prop := ∃ l < d, a = K.lo l ∨ a = K.hi l
/-- What the additional step weighs. -/
def toll : Nat := K.extra.elim 0 fun e => N.w e.2
/-- What the levels of `T` weigh, positive, and what those of `C'` weigh, negative. -/
def side (y : Nat → Nat) (l : Nat) : Int := if K.err l then (y l : Int) else -(y l : Int)
/-- What `C'` weighs less than `T`. -/
def slack (y : Nat → Nat) : Int := lsum d (K.side y) - K.toll

variable {K}

theorem mem_errors {i : Nat} : i ∈ K.errors ↔ ∃ l < d, K.err l = true ∧ i = K.step l := by
  simp only [errors, List.mem_map, List.mem_filter, List.mem_range]
  exact ⟨fun ⟨l, ⟨h, e⟩, h'⟩ => ⟨l, h, e, h'.symm⟩, fun ⟨l, h, e, h'⟩ => ⟨l, ⟨h, e⟩, h'.symm⟩⟩

/-- The two ends of an edge, in either order. -/
theorem _root_.LerProof.Net.joins_same {i a b a' b' : Nat} (h : N.joins i a b = true) (h' : N.joins i a' b' = true) : a = a' ∧ b = b' ∨ a = b' ∧ b = a' := by
  simp only [Net.joins] at h h'; grind

theorem crosses {l : Nat} (hl : l < d) {a b : Nat} (h : N.joins (K.step l) a b = true) (k : Nat) : between lev k a b = decide (k = l) := by
  have low := K.low l hl
  have high := K.high l hl
  have : between lev k (K.lo l) (K.hi l) = decide (k = l) := by
    rw [between, low, high]
    by_cases h : k = l
    · subst h; simp
    · by_cases h' : k < l
      · simp [h, h']; omega
      · rw [decide_eq_false h', decide_eq_false (by omega), decide_eq_false h]; rfl
  rcases Net.joins_same h (K.join l hl) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact this
  · rw [between_comm]; exact this

theorem beside {l i : Nat} (hl : K.extra = some (l, i)) {a b : Nat} (h : N.joins i a b = true) (k : Nat) : between lev k a b = false := by
  obtain ⟨pos, lt, join⟩ := K.spare l i hl
  have low := K.low l lt
  have high := K.high (l - 1) (by omega)
  have : between lev k (K.hi (l - 1)) (K.lo l) = false := by rw [between, low, high, show l - 1 + 1 = l by omega, Bool.xor_self]
  rcases Net.joins_same h join with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact this
  · rw [between_comm]; exact this

/-- Different levels have different steps, and the additional step is none of them. -/
theorem step_ne {l k : Nat} (hl : l < d) (hk : k < d) (h : K.step l = K.step k) : l = k := by
  have a := crosses hl (K.join l hl) l
  rw [crosses (K := K) hk (h ▸ K.join l hl)] at a
  simpa using a

theorem extra_ne {l k i : Nat} (hl : K.extra = some (l, i)) (hk : k < d) : i ≠ K.step k := by
  intro h
  have a := crosses hk (K.join k hk) k
  rw [beside hl (h ▸ K.join k hk)] at a
  simp at a

theorem errors_nodup : K.errors.Nodup := by
  exact List.pairwise_map.2 ((List.nodup_range.filter _).imp_of_mem fun ha hb ne h =>
    ne (step_ne (List.mem_range.1 (List.mem_filter.1 ha).1) (List.mem_range.1 (List.mem_filter.1 hb).1) h))

theorem not_other {i : Nat} (h : i ∈ K.errors) : ¬K.Other i := by
  obtain ⟨l, hl, e, rfl⟩ := mem_errors.1 h
  rintro (⟨k, hk, e', h⟩ | ⟨k, h⟩)
  · rw [step_ne hl hk h, e'] at e; cases e
  · exact extra_ne h hl rfl

theorem other_places {t : Dart} (join : N.joins t.i t.a t.b = true) (h : K.Other t.i) : K.Place t.a ∧ K.Place t.b := by
  rcases h with ⟨l, hl, -, h⟩ | ⟨l, h⟩
  · rcases Net.joins_same join (h ▸ K.join l hl) with ⟨a, b⟩ | ⟨a, b⟩
    · exact ⟨⟨l, hl, .inl a⟩, l, hl, .inr b⟩
    · exact ⟨⟨l, hl, .inr a⟩, l, hl, .inl b⟩
  · obtain ⟨pos, lt, j⟩ := K.spare l _ h
    rcases Net.joins_same join j with ⟨a, b⟩ | ⟨a, b⟩
    · exact ⟨⟨l - 1, by omega, .inr a⟩, l, lt, .inl b⟩
    · exact ⟨⟨l, lt, .inl a⟩, l - 1, by omega, .inr b⟩

variable (K) in
/-- The additional step is one of these edges. -/
def also (U : List Dart) : Bool := K.extra.elim false fun e => decide (e.2 ∈ edges U)

/-- **What steps of `C'` weigh**, each at most once: the levels that they cross, and the additional step. -/
theorem others_weigh {y : Nat → Nat} (light : ∀ l < d, K.err l = false → N.w (K.step l) ≤ y l) : ∀ {U : List Dart}, (edges U).Nodup →
    (∀ t ∈ U, N.joins t.i t.a t.b = true ∧ K.Other t.i) →
    (isum U fun t => (N.w t.i : Int)) ≤ (if K.also U then (K.toll : Int) else 0) +
        lsum d (fun l => if flips lev dartEnds U l then (y l : Int) else 0) ∧
      ∀ l < d, flips lev dartEnds U l = true → K.err l = false ∧ K.step l ∈ edges U := by
  intro U
  induction U with
  | nil =>
    intro _ _
    refine ⟨?_, fun l _ h => by cases h⟩
    show _ ≤ _ + lsum d fun _ => 0
    rw [lsum_zero]
    simp only [also, List.map_nil, List.not_mem_nil, decide_false, isum_nil]
    cases K.extra <;> exact Int.le_refl _
  | cons t U ih =>
    intro nodup all
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    obtain ⟨⟨join, other⟩, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨le, off⟩ := ih nodup all
    rw [isum_cons]
    rcases other with ⟨k, hk, e, h⟩ | ⟨k, h⟩
    · have cross (l : Nat) : flips lev dartEnds (t :: U) l = (decide (l = k) ^^ flips lev dartEnds U l) := by
        rw [flips_cons]; exact congrArg (· ^^ _) (crosses hk (h ▸ join) l)
      have fresh : flips lev dartEnds U k = false := by
        cases c : flips lev dartEnds U k with
        | false => rfl
        | true => have := (off k hk c).2; rw [← h] at this; exact absurd this new
      constructor
      · have grow : lsum d (fun l => if flips lev dartEnds (t :: U) l then (y l : Int) else 0) =
            y k + lsum d fun l => if flips lev dartEnds U l then (y l : Int) else 0 := by
          rw [← lsum_one hk (y k), ← lsum_add]
          refine lsum_congr fun l _ => ?_
          rw [cross]
          by_cases c : l = k
          · subst c; simp [fresh]
          · simp [c]
        rw [grow]
        have := light k hk e
        rw [← h] at this
        have same : K.also (t :: U) = K.also U := by
          unfold also
          cases x : K.extra with
          | none => rfl
          | some p =>
            have : p.2 ≠ t.i := fun c => extra_ne (show K.extra = some (p.1, p.2) from x) hk (c.trans h)
            simp [this]
        rw [same]; omega
      · intro l hl c
        rw [cross] at c
        by_cases c' : l = k
        · subst c'; exact ⟨e, List.mem_cons.2 (.inl h.symm)⟩
        · rw [decide_eq_false c', Bool.false_xor] at c
          exact ⟨(off l hl c).1, .tail _ (off l hl c).2⟩
    · have cross (l : Nat) : flips lev dartEnds (t :: U) l = flips lev dartEnds U l := by
        rw [flips_cons]
        exact (congrArg (· ^^ _) (beside h join l)).trans (Bool.false_xor _)
      have fresh : K.also U = false := by rw [also, h]; exact decide_eq_false new
      have now : K.also (t :: U) = true := by rw [also, h]; exact decide_eq_true List.mem_cons_self
      have weigh : K.toll = N.w t.i := by rw [toll, h]; rfl
      rw [fresh] at le
      rw [now, if_pos rfl, weigh, lsum_congr fun l _ => by rw [cross l]]
      simp only [Bool.false_eq_true, if_false] at le
      exact ⟨by omega, fun l hl c => by rw [cross] at c; exact ⟨(off l hl c).1, .tail _ (off l hl c).2⟩⟩

/-! ### The curve as a walk -/

variable (K) in
/-- Where the steps over the levels below `l` end. -/
def reach (l : Nat) : Nat := if l = 0 then N.near else K.hi (l - 1)

variable (K) in
/-- The additional step before the step over level `l`, if it is there. -/
def join' (l : Nat) : List Dart := K.extra.elim [] fun e => if e.1 = l then [⟨e.2, K.hi (l - 1), K.lo l⟩] else []

variable (K) in
/-- The steps over the levels `a`, …, `a + m - 1`, each with the additional step before it. -/
def run (a : Nat) : Nat → List Dart
  | 0 => []
  | m + 1 => run a m ++ K.join' (a + m) ++ [⟨K.step (a + m), K.lo (a + m), K.hi (a + m)⟩]

theorem lo_ok {l : Nat} (hl : l < d) : K.lo l < N.n ∨ l = 0 ∧ K.lo l = N.near := by
  cases l with
  | zero => exact .inr ⟨rfl, K.begins⟩
  | succ l => exact .inl (K.inner l hl).2

theorem hi_ok {l : Nat} (hl : l < d) : K.hi l < N.n ∨ l + 1 = d ∧ K.hi l = N.far := by
  by_cases h : l + 1 = d
  · exact .inr ⟨h, K.ends l h⟩
  · exact .inl (K.inner l (by omega)).1

theorem _root_.LerProof.Net.uses_of {i a b : Nat} (h : N.joins i a b = true) (ha : a ≠ N.far) (hb : b ≠ N.near) : N.Uses ⟨i, a, b⟩ := by
  simp only [Net.joins] at h
  refine ⟨by grind, by grind, ha, hb⟩

theorem _root_.LerProof.Net.Walk.append {a b c : Nat} {S T : List Dart} (h : N.Walk a S b) (h' : N.Walk b T c) : N.Walk a (S ++ T) c := by
  induction S generalizing a with
  | nil => obtain rfl : a = b := h; exact h'
  | cons s S ih => exact ⟨h.1, h.2.1, ih h.2.2⟩

theorem walk_join {l : Nat} (hl : l < d) : N.Walk (K.reach l) (K.join' l) (K.lo l) := by
  unfold join' reach
  cases x : K.extra with
  | none =>
    show _ = _
    split
    · next h => rw [h, K.begins]
    · next h =>
      rcases K.link (l - 1) (by omega) with e | ⟨i, e, _⟩
      · rw [e, show l - 1 + 1 = l by omega]
      · rw [x] at e; cases e
  | some e =>
    obtain ⟨pos, lt, join⟩ := K.spare e.1 e.2 x
    simp only [Option.elim_some]
    by_cases h : e.1 = l
    · subst h
      rw [if_neg (by omega), if_pos rfl]
      refine ⟨Net.uses_of join ?_ ?_, rfl, rfl⟩
      · have := (K.inner (e.1 - 1) (by omega)).1; simp only [Net.far]; omega
      · have := (K.inner (e.1 - 1) (by omega)).2; rw [show e.1 - 1 + 1 = e.1 by omega] at this; simp only [Net.near]; omega
    · rw [if_neg h]
      show _ = _
      split
      · next h => rw [h, K.begins]
      · next h' =>
        rcases K.link (l - 1) (by omega) with e' | ⟨i, e', _⟩
        · rw [e', show l - 1 + 1 = l by omega]
        · rw [x] at e'; cases e'; omega

theorem walk_run (a : Nat) : ∀ m, a + m ≤ d → N.Walk (K.reach a) (K.run a m) (K.reach (a + m)) := by
  intro m
  induction m with
  | zero => exact fun _ => rfl
  | succ m ih =>
    intro le
    refine ((ih (by omega)).append (K.walk_join (by omega))).append ⟨Net.uses_of (K.join _ (by omega)) ?_ ?_, rfl, ?_⟩
    · have := K.lo_ok (l := a + m) (by omega); simp only [Net.near, Net.far] at *; omega
    · have := K.hi_ok (l := a + m) (by omega); simp only [Net.near, Net.far] at *; omega
    · show K.hi (a + m) = K.reach (a + (m + 1)); rw [reach, if_neg (by omega)]; rfl

theorem mem_join {l : Nat} {t : Dart} : t ∈ K.join' l ↔ K.extra = some (l, t.i) ∧ t.a = K.hi (l - 1) ∧ t.b = K.lo l := by
  unfold join'
  cases x : K.extra with
  | none => simp
  | some e =>
    obtain ⟨k, i⟩ := e
    obtain ⟨j, a, b⟩ := t
    simp only [Option.elim_some, Option.some.injEq, Prod.mk.injEq]
    split
    · next h => subst h; simp; grind
    · next h => simp [h]

theorem mem_run {a m : Nat} {t : Dart} : t ∈ K.run a m ↔ ∃ l, a ≤ l ∧ l < a + m ∧ (t ∈ K.join' l ∨ t = ⟨K.step l, K.lo l, K.hi l⟩) := by
  induction m with
  | zero => simp [run]; omega
  | succ m ih =>
    rw [run, List.mem_append, List.mem_append, ih, List.mem_singleton]
    constructor
    · rintro ((⟨l, h₁, h₂, h⟩ | h) | h)
      · exact ⟨l, h₁, by omega, h⟩
      · exact ⟨a + m, by omega, by omega, .inl h⟩
      · exact ⟨a + m, by omega, by omega, .inr h⟩
    · rintro ⟨l, h₁, h₂, h⟩
      by_cases e : l = a + m
      · subst e; exact h.elim (fun h => .inl (.inr h)) .inr
      · exact .inl (.inl ⟨l, h₁, by omega, h⟩)

theorem run_nodup (a : Nat) : ∀ m, a + m ≤ d → (edges (K.run a m)).Nodup := by
  have one (l : Nat) : (edges (K.join' l)).Nodup := by
    unfold join'
    cases K.extra with
    | none => exact .nil
    | some e => simp only [Option.elim_some]; split <;> simp
  intro m
  induction m with
  | zero => exact fun _ => .nil
  | succ m ih =>
    intro le
    rw [run, edges, List.map_append, List.map_append]
    refine List.nodup_append.2 ⟨List.nodup_append.2 ⟨ih (by omega), one _, ?_⟩, by simp, ?_⟩
    · rintro i hi j hj rfl
      obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hi
      obtain ⟨s, hs, e⟩ := List.mem_map.1 hj
      obtain ⟨x, -⟩ := mem_join.1 hs
      obtain ⟨l, h₁, h₂, h | rfl⟩ := mem_run.1 ht
      · have := (mem_join.1 h).1; rw [x] at this; injection this with this; injection this; omega
      · exact extra_ne x (by omega) e
    · rintro i hi j hj rfl
      obtain rfl := List.mem_singleton.1 hj
      rcases List.mem_append.1 hi with hi | hi
      · obtain ⟨t, ht, e⟩ := List.mem_map.1 hi
        obtain ⟨l, h₁, h₂, h | rfl⟩ := mem_run.1 ht
        · exact extra_ne (mem_join.1 h).1 (by omega) e
        · have := step_ne (by omega) (by omega) e; omega
      · obtain ⟨t, ht, e⟩ := List.mem_map.1 hi
        exact extra_ne (mem_join.1 ht).1 (by omega) e

/-- The whole curve has the errors `T` and the steps of `C'`. -/
theorem mem_whole {i : Nat} : i ∈ edges (K.run 0 d) ↔ i ∈ K.errors ∨ K.Other i := by
  constructor
  · intro h
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 h
    obtain ⟨l, -, hl, h | rfl⟩ := mem_run.1 ht
    · exact .inr (.inr ⟨l, (mem_join.1 h).1⟩)
    · cases e : K.err l with
      | true => exact .inl (mem_errors.2 ⟨l, by omega, e, rfl⟩)
      | false => exact .inr (.inl ⟨l, by omega, e, rfl⟩)
  · intro h
    rcases h with h | ⟨l, hl, -, rfl⟩ | ⟨l, h⟩
    · obtain ⟨l, hl, -, rfl⟩ := mem_errors.1 h
      exact List.mem_map.2 ⟨_, mem_run.2 ⟨l, by omega, by omega, .inr rfl⟩, rfl⟩
    · exact List.mem_map.2 ⟨_, mem_run.2 ⟨l, by omega, by omega, .inr rfl⟩, rfl⟩
    · obtain ⟨pos, lt, -⟩ := K.spare l i h
      exact List.mem_map.2 ⟨⟨i, K.hi (l - 1), K.lo l⟩, mem_run.2 ⟨l, by omega, by omega, .inl (mem_join.2 ⟨h, rfl, rfl⟩)⟩, rfl⟩

end Curve

/-! ## The arcs -/

/-- The errors besides `T`. -/
def besides (z : Choice) (T : List Nat) (i : Nat) : Bool := z i && !decide (i ∈ T)

theorem toggle_mem (x : Choice) {l : List Nat} (nodup : l.Nodup) {i : Nat} (h : i ∈ l) : Net.toggle x l i = !x i := by
  induction l with
  | nil => cases h
  | cons j l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    rw [Net.toggle]
    by_cases e : i = j
    · subst e; simp [put, Net.toggle_other x new]
    · simp [put, e, ih nodup ((List.mem_cons.1 h).resolve_left e)]

/-- The ends of a walk, also at the sides. -/
theorem walk_ends {a b : Nat} {T : List Dart} (h : N.Walk a T b) (c : Nat) : N.bd (edges T) c = ((a == c) ^^ (b == c)) := by
  induction T generalizing a with
  | nil => cases h; exact (Bool.xor_self _).symm
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := h
    have : N.inc d.i c = ((d.a == c) ^^ (d.b == c)) := by
      rcases hd.2.1 with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩ <;> rw [Net.inc, h₁, h₂]
      exact Bool.xor_comm ..
    rw [edges, List.map_cons, Net.bd, ih hT, this]
    cases d.b == c <;> simp

section
variable {d : Nat} {y : Nat → Nat} {K : Curve N lev d}

/-- The levels that these pieces cross an odd number of times, positive for `T` and negative for `C'`. -/
def gain (K : Curve N lev d) (y : Nat → Nat) (S : List Piece) : Int := lsum d fun l => if flips lev Piece.ends S l then K.side y l else 0

/-- What the pieces lose together. -/
def losses (N : Net) (F : Nat → Bool) (S : List Piece) : Int := isum S fun p => cost N F p.T

theorem flips_cover (E : List (Nat × Nat)) : (lsum d fun l => if flips lev id E l then (y l : Int) else 0) ≤ isum E fun e => cover lev d y e.1 e.2 := by
  induction E with
  | nil => exact Int.le_of_eq (lsum_zero d)
  | cons e E ih =>
    rw [isum_cons, cover]
    refine Int.le_trans ?_ (Int.add_le_add_left ih _)
    rw [← lsum_add]
    refine lsum_le fun l _ => ?_
    rw [flips_cons]
    show (if (between lev l e.1 e.2 ^^ flips lev id E l) = true then (y l : Int) else 0) ≤ (if between lev l e.1 e.2 = true then (y l : Int) else 0) + _
    generalize between lev l e.1 e.2 = b, flips lev id E l = c
    cases b <;> cases c <;> simp <;> omega

/-- **The arcs of a chain.**  `x` is a lightest correction for the errors `z`, which have `T` in them and nothing of `C'`, and it makes the same `L`.  Then the other errors lead
from side to side and lose nothing, or there are arcs that lose together at most as much as their levels say. -/
theorem arcs_exist (ok : N.Ok) (rise : ∀ i a b, N.joins i a b = true → cover lev d y a b ≤ N.w i) (light : ∀ l < d, K.err l = false → N.w (K.step l) ≤ y l)
    (top : lev N.far = d) (bottom : lev N.near = 0) (pos : 1 ≤ d) (wins : 0 < K.slack y) {z x : Choice} (least : N.Light 0 x) (same : ∀ a < N.n, N.odd x a = N.odd z a)
    (near : N.odd x N.near = N.odd z N.near) (on : ∀ i ∈ K.errors, z i = true) (off : ∀ i, K.Other i → z i = false) :
    (∃ p, Piece.Arc N K.Place (besides z K.errors) p ∧ p.a = N.near ∧ p.b = N.far ∧ (edges p.T).Nodup ∧ cost N (besides z K.errors) p.T ≤ 0) ∨
    ∃ S : List Piece, S ≠ [] ∧ (∀ p ∈ S, Piece.Arc N K.Place (besides z K.errors) p) ∧ S.Pairwise (Piece.Before N) ∧ (∀ p ∈ S, p.a = N.near → p.b ≠ N.far) ∧
      (S.flatMap (Piece.errors (besides z K.errors))).Nodup ∧ losses N (besides z K.errors) S + K.slack y ≤ gain K y S := by
  classical
  let F := besides z K.errors
  let C : Nat → Bool := fun i => decide (K.Other i)
  let k := edges (K.run 0 d)
  have whole : N.Walk N.near (K.run 0 d) N.far := by
    have := K.walk_run 0 d (by omega)
    rwa [Nat.zero_add, Curve.reach, Curve.reach, if_pos rfl, if_neg (by omega), K.ends (d - 1) (by omega)] at this
  have nodup : k.Nodup := K.run_nodup 0 d (by omega)
  have lt : ∀ i ∈ k, i < N.m := whole.lt
  -- the chain
  obtain ⟨W, walk, W_nodup, -, on_W, -⟩ := Net.trail ok (Net.toggle (fun i => x i ^^ z i) k)
    (fun a ha => by
      rw [Net.odd_toggle N _ lt, Net.odd_xor, same a ha, Bool.xor_self, walk_ends whole, beq_false_of_ne (by simp only [Net.near]; omega),
        beq_false_of_ne (by simp only [Net.far]; omega)]; rfl)
    (by
      rw [Net.odd_toggle N _ lt, Net.odd_xor, near, Bool.xor_self, walk_ends whole, beq_self_eq_true, beq_false_of_ne (by simp only [Net.near, Net.far]; omega)]; rfl)
  have apart (i : Nat) (h : F i = true) : C i = false := by
    refine decide_eq_false fun h' => ?_
    have := off i h'
    simp [F, besides, this] at h
  -- which of its edges are in `x`
  have kinds : ∀ i ∈ edges W, x i = (!F i && !C i) := fun i hi => by
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hi
    have h := on_W t ht
    by_cases m : t.i ∈ k
    · rw [toggle_mem _ nodup m] at h
      rcases Curve.mem_whole.1 m with e | o
      · have a := on _ e
        have b : C t.i = false := decide_eq_false (Curve.not_other e)
        have c : F t.i = false := by simp [F, besides, e]
        rw [b, c]; rw [a] at h; revert h; cases x t.i <;> simp
      · have a := off _ o
        have b : C t.i = true := decide_eq_true o
        rw [b]; rw [a] at h; revert h; cases x t.i <;> simp
    · rw [Net.toggle_other _ m] at h
      have n := mt Curve.mem_whole.2 m
      have b : C t.i = false := decide_eq_false fun h => n (.inr h)
      have c : F t.i = z t.i := by simp [F, besides, show t.i ∉ K.errors from fun h => n (.inl h)]
      rw [b, c]; revert h; cases x t.i <;> cases z t.i <;> simp
  -- the edges of `x` weigh at most as much as all others
  have weigh : cost N F (W.filter fun t => !C t.i) ≤ isum (W.filter fun t => C t.i) fun t => (N.w t.i : Int) := by
    have less : N.len ((edges W).filter x) ≤ N.len ((edges W).filter fun i => !x i) := by
      refine Net.exchange least (W_nodup.sublist List.filter_sublist) (fun i hi => ⟨walk.lt i (List.mem_filter.1 hi).1, (List.mem_filter.1 hi).2⟩)
        (fun i hi => walk.lt i (List.mem_filter.1 hi).1) fun a ha => ?_
      have h₁ := walk_ends walk a
      rw [Net.bd_split N x, beq_false_of_ne (by simp only [Net.near]; omega), beq_false_of_ne (by simp only [Net.far]; omega)] at h₁
      revert h₁; cases N.bd ((edges W).filter x) a <;> cases N.bd ((edges W).filter fun i => !x i) a <;> simp
    have count : ∀ W : List Dart, (∀ i ∈ edges W, x i = (!F i && !C i)) → cost N F (W.filter fun t => !C t.i) + N.len ((edges W).filter fun i => !x i) =
        (isum (W.filter fun t => C t.i) fun t => (N.w t.i : Int)) + N.len ((edges W).filter x) := by
      intro W
      induction W with
      | nil => exact fun _ => rfl
      | cons t W ih =>
        intro h
        obtain ⟨h, hW⟩ := List.forall_mem_cons.1 h
        have ih := ih hW
        have a := apart t.i
        rw [edges, List.map_cons, List.filter_cons, List.filter_cons, List.filter_cons, List.filter_cons]
        simp only [h]
        revert a
        cases f : F t.i <;> cases c : C t.i <;> intro a <;>
          simp only [edges, cost, isum_cons, Net.len, f, Bool.not_true, Bool.not_false, Bool.and_true, Bool.and_false, Bool.and_self, Bool.false_eq_true, if_true, if_false] at ih ⊢
        · omega
        · omega
        · omega
        · exact absurd (a rfl) (by decide)
    have := count W kinds
    omega
  have uses : ∀ t ∈ W, N.joins t.i t.a t.b = true := by
    have : ∀ {T : List Dart} {a b : Nat}, N.Walk a T b → ∀ t ∈ T, N.joins t.i t.a t.b = true := by
      intro T
      induction T with
      | nil => exact fun _ => nofun
      | cons t T ih => exact fun h => List.forall_mem_cons.2 ⟨h.1.joins, ih h.2.2⟩
    exact this walk
  have start : K.Place N.near := ⟨0, by omega, .inl K.begins.symm⟩
  have stop : K.Place N.far := ⟨d - 1, by omega, .inr (K.ends _ (by omega)).symm⟩
  have across (l : Nat) (hl : l < d) : between lev l N.near N.far = true := by rw [between, top, bottom]; simp [hl]
  by_cases cuts : ∃ t ∈ W, C t.i = true
  · right
    obtain ⟨S, E, arcs, pair, -, no, errs, le, par⟩ := cut_pieces rise (V := K.Place) apart stop (a₀ := N.near) (a := N.near) (T := []) rfl start walk
      fun t ht c => K.other_places (uses t ht) (of_decide_eq_true c)
    have zero : cost N F [] = 0 := rfl
    have sub : (edges (W.filter fun t => C t.i)).Nodup := W_nodup.sublist (List.filter_sublist.map _)
    obtain ⟨used, off'⟩ := K.others_weigh (y := y) light sub fun t ht => ⟨uses t (List.mem_filter.1 ht).1, of_decide_eq_true (List.mem_filter.1 ht).2⟩
    have free := flips_cover (lev := lev) (d := d) (y := y) E
    have toll : (if K.also (W.filter fun t => C t.i) then (K.toll : Int) else 0) ≤ K.toll := by split <;> omega
    have level : (lsum d fun l => if flips lev dartEnds (W.filter fun t => C t.i) l then (y l : Int) else 0) - (lsum d fun l => if flips lev id E l then (y l : Int) else 0) ≤
        gain K y S - lsum d (K.side y) := by
      rw [gain, ← lsum_sub, ← lsum_sub]
      refine lsum_le fun l hl => ?_
      have p := par l
      have q := off' l hl
      rw [across l hl] at p
      revert p q
      rw [Curve.side]
      generalize flips lev Piece.ends S l = s, flips lev id E l = e, flips lev dartEnds (W.filter fun t => C t.i) l = u
      cases K.err l <;> cases s <;> cases e <;> cases u <;> simp <;> omega
    have sum : losses N F S + K.slack y ≤ gain K y S := by
      show isum S (fun p => cost N F p.T) + (lsum d (K.side y) - K.toll) ≤ _
      omega
    refine ⟨S, fun h => ?_, arcs, pair, no ?_, ?_, sum⟩
    · subst h
      have : gain K y [] = 0 := lsum_zero d
      have : losses N F [] = 0 := rfl
      omega
    · exact cuts
    · rw [errs]; exact W_nodup.sublist List.filter_sublist
  · left
    have none : W.filter (fun t => C t.i) = [] := List.filter_eq_nil_iff.2 fun t ht c => cuts ⟨t, ht, c⟩
    have all : W.filter (fun t => !C t.i) = W := List.filter_eq_self.2 fun t ht => by
      cases c : C t.i with
      | false => rfl
      | true => exact absurd ⟨t, ht, c⟩ cuts
    rw [none, all] at weigh
    refine ⟨⟨N.near, N.far, W⟩, ⟨walk, start, stop, fun e => ?_⟩, rfl, rfl, W_nodup, weigh⟩
    have := cover_walk rise (F := F) walk e
    have big : K.slack y ≤ cover lev d y N.near N.far := by
      refine Int.le_trans (Int.sub_le_self _ (Int.natCast_nonneg _)) (lsum_le fun l hl => ?_)
      rw [across l hl, Curve.side]; split <;> simp
    have : isum [] (fun t : Dart => (N.w t.i : Int)) = 0 := rfl
    omega

private theorem one_more (a b c e : Bool) (y : Nat) : (if (a ^^ (b ^^ c)) = true then (if e = true then (y : Int) else -(y : Int)) else 0) ≤
    (if (a ^^ c) = true then (if e = true then (y : Int) else -(y : Int)) else 0) + if b = true then (y : Int) else 0 := by
  cases a <;> cases b <;> cases c <;> cases e <;> simp <;> omega

/-- **As few arcs as possible**: one, or several that do not have the property alone, and each of them loses less than its levels weigh. -/
theorem least_arcs {F : Nat → Bool} : ∀ (n : Nat) {S : List Piece}, S.length ≤ n → S ≠ [] → losses N F S + K.slack y ≤ gain K y S →
    ∃ S' : List Piece, S'.Sublist S ∧ losses N F S' + K.slack y ≤ gain K y S' ∧ S' ≠ [] ∧
      (2 ≤ S'.length → ∀ p ∈ S', gain K y [p] < cost N F p.T + K.slack y ∧ cost N F p.T < cover lev d y p.a p.b) := by
  classical
  intro n
  induction n with
  | zero => intro S h ne; exact absurd (List.length_eq_zero_iff.1 (by omega)) ne
  | succ n ih =>
    intro S h ne sum
    -- one arc alone, or all but one
    by_cases smaller : ∃ S' : List Piece, S'.Sublist S ∧ S' ≠ [] ∧ S'.length < S.length ∧ losses N F S' + K.slack y ≤ gain K y S'
    · obtain ⟨S', sub, ne', less, sum'⟩ := smaller
      obtain ⟨S'', sub', rest⟩ := ih (by omega) ne' sum'
      exact ⟨S'', sub'.trans sub, rest⟩
    · refine ⟨S, .refl _, sum, ne, fun two p hp => ⟨?_, ?_⟩⟩
      · refine Int.not_le.1 fun le => smaller ⟨[p], List.singleton_sublist.2 hp, by simp, by rw [List.length_singleton]; omega, ?_⟩
        simpa [losses] using le
      · obtain ⟨A, B, rfl⟩ := List.append_of_mem hp
        have rest : gain K y (A ++ B) < losses N F (A ++ B) + K.slack y := Int.not_le.1 fun le => smaller
          ⟨A ++ B, List.Sublist.append_left (List.sublist_cons_self _ _) _, fun e => by
            rw [List.append_eq_nil_iff] at e; rw [e.1, e.2] at two; simp at two, by simp, le⟩
        have split : losses N F (A ++ p :: B) = losses N F (A ++ B) + cost N F p.T := by
          rw [losses, losses, isum_append, isum_append, isum_cons]; omega
        have more : gain K y (A ++ p :: B) ≤ gain K y (A ++ B) + cover lev d y p.a p.b := by
          rw [gain, gain, cover, ← lsum_add]
          refine lsum_le fun l _ => ?_
          rw [flips_append, flips_append, flips_cons, Curve.side]
          exact one_more ..
        omega
end
end LerProof
