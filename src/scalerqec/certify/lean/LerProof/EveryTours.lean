import LerProof.EveryArcs
/-!
# All arcs that lose at most `m`

An arc leads from a place to a place, or to a side.  It is known by its errors and by the gaps between them, and each gap loses at least `gap P Q`.  `tours n P` are all lists of
at most `n` errors from the place `P` to a goal, each with its loss, and `arcs ρ n P` those with an error whose first one is not closer to `P` than `ρ`.  Every path is one of
them, with a loss that is not larger (`path_tours`, `path_arcs`).

How likely they are together is bounded by a function `H P m` (`tours_le`): it is enough that one more error, and all that `H` says about what follows, is at most `H` again.
-/
namespace LerProof
open DecoderProof
open Net (edges)

/-! ## Paths -/

/-- A path from the detector `a` to `b`.  Only its last place may be a side. -/
def Path (N : Net) : Nat → List Dart → Nat → Prop
  | a, [], b => a = b
  | a, t :: T, b => t.a = a ∧ N.joins t.i t.a t.b = true ∧ t.a < N.n ∧ Path N t.b T b

variable {N : Net}

open Memory (add_le)

theorem Path.snoc {a b : Nat} {T : List Dart} {i c : Nat} (h : Path N a T b) (join : N.joins i b c = true) (hb : b < N.n) : Path N a (T ++ [⟨i, b, c⟩]) c := by
  induction T generalizing a with
  | nil => obtain rfl : a = b := h; exact ⟨rfl, join, hb, rfl⟩
  | cons t T ih => exact ⟨h.1, h.2.1, h.2.2.1, ih h.2.2.2⟩

theorem Path.append {a b c : Nat} {S T : List Dart} (h : Path N a S b) (h' : Path N b T c) : Path N a (S ++ T) c := by
  induction S generalizing a with
  | nil => obtain rfl : a = b := h; exact h'
  | cons s S ih => exact ⟨h.1, h.2.1, h.2.2.1, ih h.2.2.2⟩

/-- A walk that does not begin at the near side. -/
theorem walk_path {a b : Nat} {T : List Dart} (h : N.Walk a T b) (ha : a ≤ N.near) (ok : N.Ok) (ne : a ≠ N.near) : Path N a T b := by
  induction T generalizing a with
  | nil => exact h
  | cons t T ih =>
    obtain ⟨use, rfl, h⟩ := h
    have := use.2.2.1
    have hb := use.2.2.2
    refine ⟨rfl, use.joins, by simp only [Net.near, Net.far] at *; omega, ih h ?_ hb⟩
    have u := ok.u_le t.i use.1
    have v := ok.v_le t.i use.1
    rcases use.2.1 with ⟨-, e⟩ | ⟨-, e⟩ <;> omega

/-- The other way round. -/
def turn (T : List Dart) : List Dart := (T.map fun t => ⟨t.i, t.b, t.a⟩).reverse

theorem turn_edges (F : Nat → Bool) (T : List Dart) : (edges (turn T)).filter F = ((edges T).filter F).reverse := by
  rw [turn, edges, List.map_reverse, List.filter_reverse, List.map_map]; rfl

theorem isum_perm {α : Type} {S T : List α} (h : S.Perm T) (f : α → Int) : isum S f = isum T f := by
  induction h with
  | nil => rfl
  | cons a _ ih => rw [isum_cons, isum_cons, ih]
  | swap a b l => simp only [isum_cons]; omega
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

theorem isum_map {α β : Type} (g : α → β) (S : List α) (f : β → Int) : isum (S.map g) f = isum S fun a => f (g a) := by
  induction S with
  | nil => rfl
  | cons a S ih => rw [List.map_cons, isum_cons, isum_cons, ih]

theorem turn_cost (F : Nat → Bool) (T : List Dart) : cost N F (turn T) = cost N F T := by
  rw [cost, turn, isum_perm (List.reverse_perm _), isum_map]; rfl

/-- A walk that does not end at the far side, the other way round. -/
theorem walk_turn {a b : Nat} {T : List Dart} (h : N.Walk a T b) (ok : N.Ok) (ne : b ≠ N.far) : Path N b (turn T) a := by
  induction T generalizing a with
  | nil => exact h.symm
  | cons t T ih =>
    obtain ⟨use, rfl, h⟩ := h
    have low : t.b < N.n := by
      have far : t.b ≠ N.far := by
        cases T with
        | nil => obtain rfl : t.b = b := h; exact ne
        | cons s T => obtain ⟨use, e, -⟩ := h; exact e ▸ use.2.2.1
      have near := use.2.2.2
      have u := ok.u_le t.i use.1
      have v := ok.v_le t.i use.1
      simp only [Net.near, Net.far] at *
      rcases use.2.1 with ⟨-, e⟩ | ⟨-, e⟩ <;> omega
    rw [turn, List.map_cons, List.reverse_cons]
    exact (ih h).snoc (Net.joins_symm ▸ use.joins) low

/-! ## The lists -/

/-- Where the arcs lead: what a gap to the goal weighs at least, from which places an arc may go there without a further error, and, if the goal is a side, the errors that end
there, each with the place where it begins. -/
structure Goal (α : Type) where
  reach : α → Nat
  free : α → Bool
  last : List (Nat × α)

section
variable {α : Type} (S : Ways N α) (G : Goal α)

/-- What the place `g` has to do with these numbers. -/
structure Goal.Fits (g : Nat) : Prop where
  inside : g < N.n → ∀ P, G.reach P ≤ S.gap P (S.spot g)
  side : ¬g < N.n → ∀ P i, ∀ a < N.n, N.joins i a g = true → G.reach P ≤ S.gap P (S.spot a) + N.w i ∧ (i, S.spot a) ∈ G.last

/-- One more error, not closer than `ρ`, and what may follow. -/
def onwards (ρ : Nat) (next : α → List (Int × List Nat)) (P : α) : List (Int × List Nat) :=
  ((G.last.filter fun s => decide (ρ ≤ S.gap P s.2)).map fun s => ((S.gap P s.2 : Int) - N.w s.1, [s.1])) ++
    (S.board.filter fun Q => decide (ρ ≤ S.gap P Q)).flatMap fun Q => (S.steps Q).flatMap fun s => s.2.elim [] fun R =>
      (next R).map fun t => ((S.gap P Q : Int) - N.w s.1 + t.1, s.1 :: t.2)

/-- **All lists of errors from `P` to the goal**, each with what it loses. -/
def tours : Nat → α → List (Int × List Nat)
  | 0, _ => []
  | n + 1, P => (if G.free P then [((G.reach P : Int), [])] else []) ++ onwards S G 0 (tours n) P

/-- Those with an error whose first one is not closer than `ρ`. -/
def arcs (ρ n : Nat) : α → List (Int × List Nat) := onwards S G ρ (tours S G n)

variable {S G}

theorem Path.first {F : Nat → Bool} {g : Nat} (fits : G.Fits S g) {ρ : Nat} {t : Dart} {T : List Dart} {P : α} (join : N.joins t.i t.a t.b = true) (ha : t.a < N.n)
    (rest : Path N t.b T g) (on : F t.i = true) (far : ρ ≤ S.gap P (S.spot t.a)) {next : α → List (Int × List Nat)}
    (ih : t.b < N.n → ∃ s ∈ next (S.spot t.b), s.2 = (edges T).filter F ∧ s.1 ≤ cost N F T) :
    ∃ s ∈ onwards S G ρ next P, s.2 = (edges (t :: T)).filter F ∧ s.1 ≤ S.gap P (S.spot t.a) + cost N F (t :: T) := by
  have weigh : cost N F (t :: T) = -(N.w t.i : Int) + cost N F T := by rw [cost, isum_cons, if_pos on]; rfl
  have errs : (edges (t :: T)).filter F = t.i :: (edges T).filter F := by simp [on]
  rw [weigh, errs]
  by_cases hb : t.b < N.n
  · obtain ⟨s, hs, e, le⟩ := ih hb
    refine ⟨((S.gap P (S.spot t.a) : Int) - N.w t.i + s.1, t.i :: s.2), List.mem_append_right _ (List.mem_flatMap.2 ⟨S.spot t.a,
      List.mem_filter.2 ⟨S.on_board _ ha, decide_eq_true far⟩, List.mem_flatMap.2 ⟨_, S.all t.i t.a ha t.b hb join, List.mem_map.2 ⟨s, hs, rfl⟩⟩⟩), by rw [e], ?_⟩
    simp only; omega
  · have : T = [] ∧ t.b = g := by
      cases T with
      | nil => exact ⟨rfl, rest⟩
      | cons s T => exact absurd (rest.1 ▸ rest.2.2.1) hb
    obtain ⟨rfl, rfl⟩ := this
    refine ⟨((S.gap P (S.spot t.a) : Int) - N.w t.i, [t.i]), List.mem_append_left _ (List.mem_map.2 ⟨(t.i, S.spot t.a),
      List.mem_filter.2 ⟨(fits.side hb P t.i t.a ha join).2, decide_eq_true far⟩, rfl⟩), rfl, ?_⟩
    have : cost N F [] = 0 := rfl
    simp only; omega

/-- **Every path is one of the lists.** -/
theorem path_tours {F : Nat → Bool} {g : Nat} (fits : G.Fits S g) {T : List Dart} : ∀ {n a : Nat} {P : α} {j : Nat}, Path N a T g → ((edges T).filter F).length < n →
    G.free P = true → (∀ t ∈ T, F t.i = true → t.b < N.n → G.free (S.spot t.b) = true) → (a < N.n ∧ S.gap P (S.spot a) ≤ j ∨ a = g ∧ ¬g < N.n ∧ G.reach P ≤ j) →
    ∃ s ∈ tours S G n P, s.2 = (edges T).filter F ∧ s.1 ≤ j + cost N F T := by
  induction T with
  | nil =>
    intro n a P j h hn free _ hj
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    obtain rfl : a = g := h
    refine ⟨((G.reach P : Int), []), List.mem_append_left _ (by rw [if_pos free]; exact List.mem_cons_self), rfl, ?_⟩
    have : cost N F [] = 0 := rfl
    rcases hj with ⟨ha, le⟩ | ⟨-, -, le⟩
    · have := fits.inside ha P; simp only; omega
    · simp only; omega
  | cons t T ih =>
    intro n a P j h hn free all hj
    obtain ⟨free₁, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨rfl, join, ha, h⟩ := h
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    obtain ⟨-, le⟩ := hj.resolve_right fun h' => h'.2.1 (h'.1 ▸ ha)
    cases c : F t.i with
    | true =>
      have hn : ((edges T).filter F).length + 1 < n + 1 := by rwa [show (edges (t :: T)).filter F = t.i :: (edges T).filter F by simp [c]] at hn
      obtain ⟨s, hs, e, le'⟩ := Path.first fits (ρ := 0) (P := P) join ha h c (Nat.zero_le _) (next := tours S G n) fun hb => by
        obtain ⟨s, hs, e, le⟩ := ih (n := n) (P := S.spot t.b) (j := 0) h (by omega) (free₁ c hb) all (.inl ⟨hb, Nat.le_of_eq (S.gap_self _)⟩)
        exact ⟨s, hs, e, by simpa using le⟩
      exact ⟨s, List.mem_append_right _ hs, e, by omega⟩
    | false =>
      have weigh : cost N F (t :: T) = (N.w t.i : Int) + cost N F T := by rw [cost, isum_cons, if_neg (by simp [c])]; rfl
      have errs : (edges (t :: T)).filter F = (edges T).filter F := by simp [c]
      rw [errs] at hn
      rw [weigh, errs]
      obtain ⟨s, hs, e, le'⟩ := ih (n := n + 1) (P := P) (j := j + N.w t.i) h (by omega) free all (by
        by_cases hb : t.b < N.n
        · have := S.gap_step P t.i t.a ha t.b hb join; exact .inl ⟨hb, by omega⟩
        · have : t.b = g := by
            cases T with
            | nil => exact h
            | cons s T => exact absurd (h.1 ▸ h.2.2.1) hb
          subst this
          have := (fits.side hb P t.i t.a ha join).1
          exact .inr ⟨rfl, hb, by omega⟩)
      exact ⟨s, hs, e, by push_cast at le'; omega⟩

/-- **Every path with an error that is not close to `P`.** -/
theorem path_arcs {F : Nat → Bool} {g : Nat} (fits : G.Fits S g) {ρ : Nat} {T : List Dart} : ∀ {n a : Nat} {P : α} {j : Nat}, Path N a T g → ((edges T).filter F).length ≤ n →
    (edges T).filter F ≠ [] → (∀ t ∈ T, F t.i = true → ρ ≤ S.gap P (S.spot t.a)) → (∀ t ∈ T, F t.i = true → t.b < N.n → G.free (S.spot t.b) = true) → (a < N.n → S.gap P (S.spot a) ≤ j) →
    ∃ s ∈ arcs S G ρ n P, s.2 = (edges T).filter F ∧ s.1 ≤ j + cost N F T := by
  induction T with
  | nil => intro n a P j _ _ h; exact absurd rfl h
  | cons t T ih =>
    intro n a P j h hn some far all hj
    obtain ⟨free₁, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨rfl, join, ha, h⟩ := h
    have le := hj ha
    obtain ⟨far₁, far⟩ := List.forall_mem_cons.1 far
    cases c : F t.i with
    | true =>
      have hn : ((edges T).filter F).length + 1 ≤ n := by rwa [show (edges (t :: T)).filter F = t.i :: (edges T).filter F by simp [c]] at hn
      obtain ⟨s, hs, e, le'⟩ := Path.first fits (ρ := ρ) (P := P) join ha h c (far₁ c) (next := tours S G n) fun hb => by
        obtain ⟨s, hs, e, le⟩ := path_tours (F := F) fits (n := n) (P := S.spot t.b) (j := 0) h (by omega) (free₁ c hb) all (.inl ⟨hb, Nat.le_of_eq (S.gap_self _)⟩)
        exact ⟨s, hs, e, by simpa using le⟩
      exact ⟨s, hs, e, by omega⟩
    | false =>
      have weigh : cost N F (t :: T) = (N.w t.i : Int) + cost N F T := by rw [cost, isum_cons, if_neg (by simp [c])]; rfl
      have errs : (edges (t :: T)).filter F = (edges T).filter F := by simp [c]
      rw [weigh, errs]
      rw [errs] at some hn
      obtain ⟨s, hs, e, le'⟩ := ih (n := n) (P := P) (j := j + N.w t.i) h (by omega) some far all fun hb => by
        have := S.gap_step P t.i t.a ha t.b hb join; omega
      exact ⟨s, hs, e, by push_cast at le'; omega⟩

/-! ## How likely they are together -/

variable (S G) in
/-- One more error, not closer than `ρ`, and then what `H` says. -/
def further (q : Nat → Rat) (H : α → Int → Rat) (ρ : Nat) (P : α) (m : Int) : Rat :=
  rsum (G.last.filter fun s => decide (ρ ≤ S.gap P s.2)) (fun s => if (S.gap P s.2 : Int) - N.w s.1 ≤ m then q s.1 else 0) +
    rsum (S.board.filter fun Q => decide (ρ ≤ S.gap P Q)) fun Q => rsum (S.steps Q) fun s => s.2.elim 0 fun R => q s.1 * H R (m - ((S.gap P Q : Int) - N.w s.1))

/-- The members of a list that lose at most `m`. -/
def upTo (q : Nat → Rat) (l : List (Int × List Nat)) (m : Int) : Rat := rsum l fun t => if t.1 ≤ m then wgt q t.2 else 0

theorem onwards_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {H : α → Int → Rat} {next : α → List (Int × List Nat)} {ρ : Nat} {P : α}
    (le : ∀ Q ∈ S.board, ∀ s ∈ S.steps Q, ∀ R, s.2 = some R → ∀ m, upTo q (next R) m ≤ H R m) (m : Int) :
    upTo q (onwards S G ρ next P) m ≤ further S G q H ρ P m := by
  unfold upTo onwards further
  rw [rsum_append, rsum_map, rsum_flatMap]
  refine add_le (rsum_le fun s _ => ?_) (rsum_le fun Q hQ => ?_)
  · simp only [wgt, Rat.mul_one]; exact Rat.le_refl
  · rw [rsum_flatMap]
    refine rsum_le fun s hs => ?_
    cases e : s.2 with
    | none => exact Rat.le_refl
    | some R =>
      simp only [Option.elim_some, rsum_map]
      refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left (le Q (List.mem_filter.1 hQ).1 s hs R e _) (q₀ _))
      rw [upTo, ← rsum_mul]
      refine rsum_le fun t _ => ?_
      by_cases c : (S.gap P Q : Int) - N.w s.1 + t.1 ≤ m
      · rw [if_pos c, if_pos (by omega)]; exact Rat.le_refl
      · rw [if_neg c, if_neg (by omega), Rat.mul_zero]; exact Rat.le_refl

/-- **If `H` is enough for one more error, it is enough for all.** -/
theorem tours_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {H : α → Int → Rat} (H₀ : ∀ P m, 0 ≤ H P m) (𝓟 : α → Prop) (closed : ∀ Q ∈ S.board, ∀ s ∈ S.steps Q, ∀ R, s.2 = some R → 𝓟 R)
    (enough : ∀ P, 𝓟 P → ∀ m : Int, (if G.free P = true ∧ (G.reach P : Int) ≤ m then 1 else 0) + further S G q H 0 P m ≤ H P m) (n : Nat) :
    ∀ P, 𝓟 P → ∀ m, upTo q (tours S G n P) m ≤ H P m := by
  induction n with
  | zero => exact fun P _ m => H₀ P m
  | succ n ih =>
    intro P hP m
    refine Rat.le_trans ?_ (enough P hP m)
    rw [tours, upTo, rsum_append]
    refine add_le ?_ (onwards_le q₀ (fun Q hQ s hs R e => ih R (closed Q hQ s hs R e)) m)
    cases G.free P with
    | false => rw [if_neg (by decide), if_neg (by simp)]; exact Rat.le_refl
    | true => simp only [if_true, true_and, rsum_cons, rsum_nil, wgt, Rat.add_zero]; exact Rat.le_refl

theorem arcs_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {H : α → Int → Rat} (H₀ : ∀ P m, 0 ≤ H P m) (𝓟 : α → Prop) (closed : ∀ Q ∈ S.board, ∀ s ∈ S.steps Q, ∀ R, s.2 = some R → 𝓟 R)
    (enough : ∀ P, 𝓟 P → ∀ m : Int, (if G.free P = true ∧ (G.reach P : Int) ≤ m then 1 else 0) + further S G q H 0 P m ≤ H P m) (ρ n : Nat) (P : α) (m : Int) :
    upTo q (arcs S G ρ n P) m ≤ further S G q H ρ P m :=
  onwards_le q₀ (fun Q hQ s hs R e => tours_le q₀ H₀ 𝓟 closed enough n R (closed Q hQ s hs R e)) m
end

/-! ## Sums of a function of the loss -/

/-- **A sum of a falling function** `φ` of the loss, for the losses from `L` on, less than `L + n`: it is at most the sum of `D j · φ j`, if for each `j` it is at most
`D 0 + … + D j` likely to lose at most `L + j`. -/
theorem rows_le {q : Nat → Rat} (q₀ : ∀ i, 0 ≤ q i) {φ : Nat → Rat} (φ₀ : ∀ j, 0 ≤ φ j) (falls : ∀ j, φ (j + 1) ≤ φ j) {l : List (Int × List Nat)} {D : Nat → Rat} {L : Int} (n : Nat)
    (le : ∀ j < n, upTo q l (L + j) ≤ rsum (List.range (j + 1)) D) :
    (rsum l fun t => if L ≤ t.1 ∧ t.1 < L + n then φ (t.1 - L).toNat * wgt q t.2 else 0) ≤ rsum (List.range n) fun j => φ j * D j := by
  have up₀ (m : Int) : 0 ≤ upTo q l m := rsum_nonneg fun t _ => by split; exact wgt_nonneg q₀ _; exact Rat.le_refl
  -- with one more term both sides can be compared
  suffices key : ∀ m ≤ n, (rsum l fun t => if L ≤ t.1 ∧ t.1 < L + m then φ (t.1 - L).toNat * wgt q t.2 else 0) +
      φ m * (rsum (List.range m) D - if m = 0 then 0 else upTo q l (L + (m - 1 : Nat))) ≤ rsum (List.range m) fun j => φ j * D j by
    have := key n (Nat.le_refl _)
    have rest : 0 ≤ rsum (List.range n) D - if n = 0 then 0 else upTo q l (L + (n - 1 : Nat)) := by
      split
      · next e => subst e; rw [List.range_zero, rsum_nil]; grind
      · have := le (n - 1) (by omega); rw [show n - 1 + 1 = n by omega] at this; grind
    have := Rat.mul_nonneg (φ₀ n) rest
    grind
  intro m hm
  induction m with
  | zero =>
    rw [rsum_congr (g := fun _ => 0) fun t _ => if_neg (by omega), rsum_zero, if_pos rfl, List.range_zero, rsum_nil, rsum_nil]
    grind
  | succ m ih =>
    have ih := ih (by omega)
    have more := le m (by omega)
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil] at more
    rw [List.range_succ, rsum_append, rsum_append, rsum_cons, rsum_cons, rsum_nil, rsum_nil, if_neg (by omega), show m + 1 - 1 = m by omega]
    have split : (rsum l fun t => if L ≤ t.1 ∧ t.1 < L + (m + 1 : Nat) then φ (t.1 - L).toNat * wgt q t.2 else 0) =
        (rsum l fun t => if L ≤ t.1 ∧ t.1 < L + m then φ (t.1 - L).toNat * wgt q t.2 else 0) + φ m * rsum l fun t => if t.1 = L + m then wgt q t.2 else 0 := by
      rw [← rsum_mul, ← rsum_add]
      refine rsum_congr fun t _ => ?_
      by_cases a : t.1 = L + m
      · rw [if_pos (by omega), if_neg (by omega), if_pos a, show (t.1 - L).toNat = m by omega]; grind
      · rw [if_neg a]
        by_cases b : L ≤ t.1 ∧ t.1 < L + m
        · rw [if_pos (by omega), if_pos b]; grind
        · rw [if_neg (by omega), if_neg b]; grind
    have last : (rsum l fun t => if t.1 = L + m then wgt q t.2 else 0) + (if m = 0 then 0 else upTo q l (L + (m - 1 : Nat))) ≤ upTo q l (L + m) := by
      split
      · rw [Rat.add_zero]
        refine rsum_le fun t _ => ?_
        by_cases a : t.1 = L + m
        · rw [if_pos a, if_pos (by omega)]; exact Rat.le_refl
        · rw [if_neg a]; split; exact wgt_nonneg q₀ _; exact Rat.le_refl
      · rw [upTo, ← rsum_add]
        refine rsum_le fun t _ => ?_
        by_cases a : t.1 = L + m
        · rw [if_pos a, if_neg (by omega), if_pos (by omega)]; grind
        · rw [if_neg a]
          by_cases b : t.1 ≤ L + (m - 1 : Nat)
          · rw [if_pos b, if_pos (by omega)]; grind
          · rw [if_neg b, if_neg (by omega)]; grind
    rw [split]
    generalize (rsum l fun t => if t.1 = L + m then wgt q t.2 else 0) = one at *
    generalize (if m = 0 then 0 else upTo q l (L + (m - 1 : Nat))) = before at *
    generalize upTo q l (L + m) = now at *
    generalize rsum (List.range m) D = sum at *
    have a := Rat.mul_le_mul_of_nonneg_left last (φ₀ m)
    have b := Rat.mul_nonneg (show 0 ≤ φ m - φ (m + 1) by have := falls m; grind) (show 0 ≤ sum + D m - now by grind)
    grind
end LerProof
