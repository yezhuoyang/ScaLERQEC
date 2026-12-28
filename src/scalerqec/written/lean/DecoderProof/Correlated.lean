import DecoderProof.Certified
import DecoderProof.Partial
/-!
# Matching in two passes

A `Y` error flips a detector of each kind, and so do some faults of a gate.  Such an error has an edge in the part of the matching
graph for each kind of checks.  *Correlated matching*, as in PyMatching with `enable_correlations=True`, uses this: it matches,
then it lowers the weights of the edges that often come with an edge that was found, and it matches again.

`TwoPass` is the specification, and it is all that a reader has to trust here.  `Checker.twice` is a program that checks the
proposals for both passes, and lowers the weights in between.  `Checker.corrected` is a decoder made of it, which keeps the contract
(`corrected_twoPass`), and `corrected_runs` is about its machine code.
-/
namespace DecoderProof

/-! ## The specification -/

/-- If the first pass has found the edge number `cause`, the edge number `edge` costs at most `w` in the second pass. -/
structure Rule where
  cause : Nat
  edge : Nat
  w : Nat
deriving Repr, DecidableEq

/-- What is left of the weight `w` of the edge number `f` if the first pass has found the edges `x`: the least of `w` and of the weights
in the rules for these edges. -/
def lowered (R : List Rule) (x : Choice) (f w : Nat) : Nat :=
  R.foldl (fun w r => if x r.cause && r.edge == f then min w r.w else w) w

/-- The graph of the second pass. -/
def Graph.reweighted (G : Graph) (R : List Rule) (x : Choice) : Graph := G.mapIdx fun f g => { g with w := lowered R x f g.w }

/-- **The contract of correlated matching**: for each syndrome that some set of edges explains there is an explanation `x₁` of minimum
weight, and an explanation `x₂` of minimum weight for the weights that `x₁` has lowered, and the answer is the observables of `x₂`.
In both passes any tie may be broken either way. -/
def TwoPass (G : Graph) (R : List Rule) (D : Nat → Nat) : Prop :=
  ∀ s, (∃ x, G.syndrome x = s) → ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = D s

/-! ## What follows from it -/

theorem le_lowered {R : List Rule} {x : Choice} {f w b : Nat} :
    b ≤ lowered R x f w ↔ b ≤ w ∧ ∀ r ∈ R, x r.cause = true → r.edge = f → b ≤ r.w := by
  induction R generalizing w with
  | nil => simp [lowered]
  | cons r R ih =>
    show b ≤ lowered R x f (if x r.cause && r.edge == f then min w r.w else w) ↔ _
    rw [ih, List.forall_mem_cons]
    split
    · rename_i h
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      rw [Nat.le_min]
      exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨a, fun _ _ => b, c⟩, fun ⟨a, b, c⟩ => ⟨⟨a, b h.1 h.2⟩, c⟩⟩
    · rename_i h
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      exact ⟨fun ⟨a, c⟩ => ⟨a, fun p q => absurd ⟨p, q⟩ h, c⟩, fun ⟨a, _, c⟩ => ⟨a, c⟩⟩

theorem lowered_le (R : List Rule) (x : Choice) (f w : Nat) : lowered R x f w ≤ w := (le_lowered.1 (Nat.le_refl _)).1

private theorem eq_of_le_iff {a b : Nat} (h : ∀ c, c ≤ a ↔ c ≤ b) : a = b :=
  Nat.le_antisymm ((h a).1 (Nat.le_refl _)) ((h b).2 (Nat.le_refl _))

/-- One more edge lowers the weights by its own rules. -/
theorem lowered_insert (R : List Rule) {x y : Choice} {e : Nat} (h : ∀ a, y a = (x a || decide (a = e))) (f w : Nat) :
    lowered (R.filter (·.cause == e)) (fun _ => true) f (lowered R x f w) = lowered R y f w := by
  refine eq_of_le_iff fun c => ?_
  simp only [le_lowered, List.mem_filter, beq_iff_eq, h, Bool.or_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨a, b⟩, c⟩
    exact ⟨a, fun r hr or eq => or.elim (fun p => b r hr p eq) fun p => c r ⟨hr, p⟩ trivial eq⟩
  · rintro ⟨a, b⟩
    exact ⟨⟨a, fun r hr p eq => b r hr (.inl p) eq⟩, fun r ⟨hr, p⟩ _ eq => b r hr (.inr p) eq⟩

theorem lowered_append (R : List Rule) (r : Rule) (x : Choice) (f w : Nat) :
    lowered (R ++ [r]) x f w = if x r.cause && r.edge == f then min (lowered R x f w) r.w else lowered R x f w := by
  simp [lowered]

theorem Graph.reweighted_get (G : Graph) (R : List Rule) (x : Choice) (f : Nat) :
    (G.reweighted R x)[f]? = G[f]?.map fun g => { g with w := lowered R x f g.w } := by
  simp [reweighted, List.getElem?_mapIdx]

theorem Graph.reweighted_length (G : Graph) (R : List Rule) (x : Choice) : (G.reweighted R x).length = G.length := by
  simp [reweighted]

private theorem same_edges (G : Graph) : ∀ (h : Nat → Edge → Nat) (y : Choice),
    Graph.syndrome (G.mapIdx fun f g => { g with w := h f g }) y = G.syndrome y ∧
      Graph.observables (G.mapIdx fun f g => { g with w := h f g }) y = G.observables y := by
  induction G with
  | nil => exact fun _ _ => ⟨rfl, rfl⟩
  | cons g G ih =>
    intro h y
    obtain ⟨a, b⟩ := ih (fun i => h (i + 1)) fun i => y (i + 1)
    rw [List.mapIdx_cons]
    exact ⟨congrArg _ a, congrArg _ b⟩

theorem Graph.reweighted_syndrome (G : Graph) (R : List Rule) (x y : Choice) : (G.reweighted R x).syndrome y = G.syndrome y :=
  (same_edges G _ y).1

theorem Graph.reweighted_observables (G : Graph) (R : List Rule) (x y : Choice) :
    (G.reweighted R x).observables y = G.observables y :=
  (same_edges G _ y).2

/-- Some decoder keeps the contract, so theorems about all of them are not empty. -/
theorem exists_twoPass (G : Graph) (R : List Rule) : ∃ D, TwoPass G R D := by
  have some (s : Nat) : ∃ l, (∃ x, G.syndrome x = s) → ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = l := by
    by_cases h : ∃ x, G.syndrome x = s
    · obtain ⟨x₁, b₁, _⟩ := lightest_minWeight G s h
      obtain ⟨x, hx⟩ := h
      obtain ⟨x₂, b₂, _⟩ := lightest_minWeight (G.reweighted R x₁) s ⟨x, (G.reweighted_syndrome R x₁ x).trans hx⟩
      exact ⟨_, fun _ => ⟨x₁, x₂, b₁, b₂, rfl⟩⟩
    · exact ⟨0, fun h' => absurd h' h⟩
  exact ⟨fun s => (some s).choose, fun s h => (some s).choose_spec h⟩

/-- Without rules it is the contract of minimum weight. -/
theorem twoPass_nil {G : Graph} {D : Nat → Nat} : TwoPass G [] D ↔ MinWeight G D := by
  have same (x : Choice) : G.reweighted [] x = G := by
    refine List.ext_getElem? fun f => ?_
    rw [Graph.reweighted_get]
    cases G[f]? <;> rfl
  constructor
  · intro h s hs
    obtain ⟨x₁, x₂, _, b, o⟩ := h s hs
    exact ⟨x₂, same x₁ ▸ b, o⟩
  · intro h s hs
    obtain ⟨x, b, o⟩ := h s hs
    exact ⟨x, x, b, (same x).symm ▸ b, o⟩


namespace Checker
open IR

/-! ## The program -/

open Machine (boot)
local infixr:35 " ;; " => Stmt.seq
local notation:40 x:41 " ::= " e:41 => Stmt.set (name x) e
local infix:50 " <' " => Exp.op Op.ltu

namespace Two
/-! The program needs all variables, so some of them have two names. -/
/-- Where the tables of a pass are. -/
abbrev base : Exp := .var 21
/-- The next edge of the first correction, and how many edges are left.  `answer` does not use these variables. -/
abbrev here : Exp := .var 3
abbrev many : Exp := .var 4
/-- One more than the edge before. -/
abbrev low : Exp := .var 5
end Two
open Var Two

/-- Remember where the edges are, and read them. -/
def noted : Stmt := here ::= p ;; many ::= i ;; answer

/-- One pass: the words from `base` on say where the tables are. -/
def pass (last : Stmt) : Stmt :=
  n ::= .at base ;; fired ::= .at (base + 1) ;; height ::= .at (base + 2) ;; p ::= .at (base + 3) ;; left ::= .at (base + 4) ;;
  table ::= .at (base + 5) ;; lists ::= .at (base + 6) ;; judge last

/-- The rules for one edge.  An entry has the two addresses at which the weight of an edge is in the tables of the second pass, and
twice the new weight. -/
def apply : Stmt :=
  .loop j (
    y ::= .at (e + 2) ;; z ::= .at e ;;
    .ite (y <' .at z) (.store z y ;; .store (.at (e + 1)) y) .skip ;;
    e ::= e + 3 ;; j ::= j - 1)

/-- Go through the edges of the first correction, which have to be in ascending order, and lower the weights by the rules for them. -/
def reweigh : Stmt :=
  low ::= 0 ;; .loop many (
    v ::= .at here ;; .check ((v <' low) ^^^ 1) ;; low ::= v + 1 ;;
    e ::= .at ((v + v) + 8) ;; j ::= .at ((v + v) + 9) ;; apply ;;
    here ::= here + 1 ;; many ::= many - 1)

/-- Two passes, with new weights for the second one. -/
def twice : Stmt := base ::= .at 0 ;; pass noted ;; reweigh ;; base ::= .at 1 ;; pass answer

/-! ## The rules -/

/-- The two words that have twice the weight of the edge number `f`. -/
def Places.Weighs (T : Places) (f a : Nat) : Prop := a = T.table + 4 * f + 2 ∨ a = T.rooms + f

/-- The rules are in the memory, from the address 8 on and before the address `b`, and the tables that they are about come later. -/
structure Ruled (R : List Rule) (T : Places) (b : Nat) (M : Nat → Nat) : Prop where
  index : 8 + 2 * T.m ≤ b
  later : b ≤ T.table
  order : T.table + 4 * T.m ≤ T.rooms
  edges : ∀ r ∈ R, r.edge < T.m
  small : ∀ r ∈ R, 2 * r.w < size
  count : ∀ e < T.m, M (8 + 2 * e + 1) = (R.filter (·.cause == e)).length
  before : ∀ e < T.m, M (8 + 2 * e) + 3 * (R.filter (·.cause == e)).length ≤ b
  entry : ∀ e < T.m, ∀ (k : Nat) (r : Rule), (R.filter (·.cause == e))[k]? = some r →
    M (M (8 + 2 * e) + 3 * k) = T.table + 4 * r.edge + 2 ∧ M (M (8 + 2 * e) + 3 * k + 1) = T.rooms + r.edge ∧
      M (M (8 + 2 * e) + 3 * k + 2) = 2 * r.w

/-- In the tables of `T` each edge has twice the weight `w f`, and the other words are those of `M`. -/
structure Weighed (T : Places) (M : Nat → Nat) (w : Nat → Nat) (t : State) : Prop where
  room : T.rooms + T.m ≤ t.room
  weight : ∀ f < T.m, ∀ a, T.Weighs f a → t.mem a = 2 * w f
  same : ∀ a, (∀ f < T.m, ¬ T.Weighs f a) → t.mem a = M a

theorem Weighed.below {T : Places} {M w : Nat → Nat} {t : State} (h : Weighed T M w t) (order : T.table + 4 * T.m ≤ T.rooms) {a : Nat}
    (ha : a < T.table) : t.mem a = M a := h.same a fun f _ x => by unfold Places.Weighs at x; omega

theorem apply_wp {T : Places} {M w : Nat → Nat} {t : State} {Q : State → Prop} {R : List Rule} {A : Nat} (h : Weighed T M w t)
    (big : t.room < 1073741824) (order : T.table + 4 * T.m ≤ T.rooms) (edges : ∀ r ∈ R, r.edge < T.m) (small : ∀ r ∈ R, 2 * r.w < size)
    (before : A + 3 * R.length ≤ T.table) (entry : ∀ (k : Nat) (r : Rule), R[k]? = some r →
      M (A + 3 * k) = T.table + 4 * r.edge + 2 ∧ M (A + 3 * k + 1) = T.rooms + r.edge ∧ M (A + 3 * k + 2) = 2 * r.w)
    (h9 : t.var 9 = A) (h10 : t.var 10 = R.length)
    (hQ : ∀ t', t'.room = t.room → Keeps [8, 9, 10, 12] t t' → Weighed T M (fun f => lowered R (fun _ => true) f (w f)) t' → Q t') :
    wp apply Q t := by
  unfold size at small
  unfold apply
  refine wp_loop (fun k t' => t'.room = t.room ∧ Keeps [8, 9, 10, 12] t t' ∧ k ≤ R.length ∧ t'.var 10 = k ∧
      t'.var 9 = A + 3 * (R.length - k) ∧ Weighed T M (fun f => lowered (R.take (R.length - k)) (fun _ => true) f (w f)) t')
      (n := R.length) ⟨rfl, Keeps.refl _ _, Nat.le_refl _, h10, by omega, ?_⟩ ?_ ?_
  · rw [Nat.sub_self]; exact h
  · rintro k t' ⟨hr, kp, le, hj, he, weighed⟩
    have weighed' := weighed
    obtain ⟨room, weight, same⟩ := weighed
    obtain ⟨r, hr'⟩ : ∃ r, R[R.length - (k + 1)]? = some r := ⟨_, List.getElem?_eq_getElem (by omega)⟩
    obtain ⟨e0, e1, e2⟩ := entry _ r hr'
    have mem := List.mem_of_getElem? hr'
    have hf := edges r mem
    have hw := small r mem
    have step : R.take (R.length - k) = R.take (R.length - (k + 1)) ++ [r] := by
      rw [show R.length - k = R.length - (k + 1) + 1 by omega, List.take_add_one, hr']; rfl
    generalize hL : R.take (R.length - (k + 1)) = L at *
    generalize hi : R.length - (k + 1) = i at *
    have a0 := (weighed'.below order (a := A + 3 * i) (by omega)).trans e0
    have a1 := (weighed'.below order (a := A + 3 * i + 1) (by omega)).trans e1
    have a2 := (weighed'.below order (a := A + 3 * i + 2) (by omega)).trans e2
    have cell := weight r.edge hf _ (.inl rfl)
    have eq (f : Nat) : lowered (L ++ [r]) (fun _ => true) f (w f)
        = if r.edge = f then min (lowered L (fun _ => true) f (w f)) r.w else lowered L (fun _ => true) f (w f) := by
      rw [lowered_append]; simp
    have apart : ¬ A + 3 * i = T.table + 4 * r.edge + 1 := by omega
    walk [hj, he, hr, a0, a1, a2, cell, apart]
    refine ⟨by omega, by omega, by omega, by omega, fun less => ?_, fun more => ?_⟩
    · refine ⟨by omega, by omega, by omega, by unwritten kp, by omega, by omega, by omega, by rw [← hr]; exact room, fun f hf' a ha => ?_, fun a ha => ?_⟩
      · rw [step, eq]
        simp only [write]
        have := weight f hf' a ha
        unfold Places.Weighs at ha
        by_cases e : r.edge = f
        · subst e
          rw [if_pos rfl, Nat.min_eq_right (by omega)]
          split
          · rfl
          · split
            · rfl
            · omega
        · rw [if_neg e, if_neg (by omega), if_neg (by omega)]
          exact this
      · have := ha r.edge hf
        unfold Places.Weighs at this
        simp only [write]
        rw [if_neg (by omega), if_neg (by omega)]
        exact same a ha
    · refine ⟨by unwritten kp, by omega, by omega, by omega, by rw [← hr]; exact room, fun f hf' a ha => ?_, same⟩
      rw [step, eq]
      have := weight f hf' a ha
      by_cases e : r.edge = f
      · subst e
        rw [if_pos rfl, Nat.min_eq_left (by omega)]
        exact this
      · rw [if_neg e]; exact this
  · rintro t' ⟨hr, kp, _, hj, he, weighed⟩
    refine ⟨trivial, hj, hQ t' hr kp ?_⟩
    rwa [Nat.sub_zero, List.take_length] at weighed

theorem lowered_none (R : List Rule) (f w : Nat) : lowered R (fun _ => false) f w = w :=
  Nat.le_antisymm (lowered_le _ _ _ _) (le_lowered.2 ⟨Nat.le_refl _, fun _ _ h => nomatch h⟩)

theorem Ruled.same {R : List Rule} {T : Places} {b : Nat} {M M' : Nat → Nat} (h : Ruled R T b M) (same : ∀ a < b, M' a = M a) :
    Ruled R T b M' := by
  have := h.index
  refine ⟨h.index, h.later, h.order, h.edges, h.small, fun e he => (same _ (by omega)).trans (h.count e he),
    fun e he => by rw [same _ (by omega)]; exact h.before e he, fun e he k r hr => ?_⟩
  have := h.before e he
  have := (List.getElem?_eq_some_iff.1 hr).1
  obtain ⟨a, b, c⟩ := h.entry e he k r hr
  rw [same (8 + 2 * e) (by omega), same _ (by omega), same _ (by omega), same _ (by omega)]
  exact ⟨a, b, c⟩

/-- How long the memory is does not matter. -/
theorem Ruled.sized {R : List Rule} {T : Places} {b : Nat} {M : Nat → Nat} (h : Ruled R T b M) (l S : Nat) :
    Ruled R { T with long := l, size := S } b M := by
  obtain ⟨a, b, c, d, e, f, g, i⟩ := h
  exact ⟨a, b, c, d, e, f, g, i⟩

theorem reweigh_wp {T : Places} {R : List Rule} {M w : Nat → Nat} {t : State} {q c b : Nat} {Q : State → Prop} (ruled : Ruled R T b M)
    (h : Weighed T M w t) (big : t.room < 1073741824) (below : q + c ≤ T.table) (small : ∀ e ∈ given M q c, e < T.m)
    (h3 : t.var 3 = q) (h4 : t.var 4 = c)
    (hQ : ∀ t', t'.room = t.room → (given M q c).Nodup → Weighed T M (fun f => lowered R (taken (given M q c)) f (w f)) t' → Q t') :
    wp reweigh Q t := by
  have index := ruled.index
  have later := ruled.later
  have order := ruled.order
  unfold reweigh
  walk []
  refine wp_loop (fun k t' => t'.room = t.room ∧ k ≤ c ∧ t'.var 4 = k ∧ t'.var 3 = q + (c - k) ∧ t'.var 5 ≤ T.m ∧
      (∀ e ∈ given M q (c - k), e < t'.var 5) ∧ (given M q (c - k)).Nodup ∧
      Weighed T M (fun f => lowered R (taken (given M q (c - k))) f (w f)) t')
      (n := c) ⟨rfl, Nat.le_refl _, h4, by simp [write, h3], by simp [write], ?_⟩ ?_ ?_
  · rw [Nat.sub_self]
    refine ⟨fun e he => by simp [given] at he, List.nodup_nil, h.room, fun f hf a ha => ?_, h.same⟩
    rw [show taken (given M q 0) = fun _ => false from rfl, lowered_none]
    exact h.weight f hf a ha
  · rintro k t' ⟨hr, le, hk, hq, hlow, under, once, weighed⟩
    have next : given M q (c - k) = given M q (c - (k + 1)) ++ [M (q + (c - (k + 1)))] := by
      rw [show c - k = c - (k + 1) + 1 by omega, given_succ]
    have he : M (q + (c - (k + 1))) < T.m := small _ (List.mem_map.2 ⟨c - (k + 1), List.mem_range.2 (by omega), rfl⟩)
    have a0 := weighed.below order (a := q + (c - (k + 1))) (by omega)
    generalize M (q + (c - (k + 1))) = e at *
    have a1 := weighed.below order (a := e + e + 8) (by omega)
    have a2 := weighed.below order (a := e + e + 9) (by omega)
    have count := ruled.count e he
    have room := weighed.room
    rw [show 8 + 2 * e + 1 = e + e + 9 by omega] at count
    walk [hk, hq, hr, a0, a1, a2, count]
    refine ⟨by omega, by omega, fun asc => ⟨by omega, by omega, ?_⟩⟩
    have fresh : e ∉ given M q (c - (k + 1)) := fun h => asc (under e h)
    refine apply_wp (R := R.filter (·.cause == e)) (A := M (8 + 2 * e)) ⟨by rw [← hr]; exact room, weighed.weight, weighed.same⟩ big order
      (fun r hr => ruled.edges r (List.mem_filter.1 hr).1) (fun r hr => ruled.small r (List.mem_filter.1 hr).1) (Nat.le_trans (ruled.before e he) later)
      (ruled.entry e he) (by simp [write]; congr 1; omega) (by simp [write]) fun t₂ r₂ k₂ w₂ => ?_
    have v3 : t₂.var 3 = q + (c - (k + 1)) := by rw [k₂ 3 (by decide)]; simp [write, hq]
    have v4 : t₂.var 4 = k + 1 := by rw [k₂ 4 (by decide)]; simp [write, hk]
    have v5 : t₂.var 5 = e + 1 := by rw [k₂ 5 (by decide)]; simp [write]
    walk [v3, v4, r₂]
    have grown (a : Nat) : taken (given M q (c - k)) a = (taken (given M q (c - (k + 1))) a || decide (a = e)) := by
      rw [next, taken_append, turned]
      split
      · rename_i eq; subst eq; rw [taken_apply once]; simp [fresh]
      · rename_i ne; simp [ne]
    refine ⟨by omega, by omega, by omega, by rw [v5]; omega, fun a ha => ?_, ?_, by rw [← r₂]; exact w₂.room, fun f hf a ha => ?_, w₂.same⟩
    · rw [v5]
      rw [next, List.mem_append, List.mem_singleton] at ha
      rcases ha with ha | rfl
      · have := under a ha; omega
      · exact Nat.lt_succ_self _
    · rw [next, List.nodup_append]
      exact ⟨once, by simp, fun a ha b hb eq => fresh (by rw [List.mem_singleton] at hb; rwa [← hb, ← eq])⟩
    · rw [← lowered_insert R grown]
      exact w₂.weight f hf a ha
  · rintro t' ⟨hr, _, hk, _, _, _, once, weighed⟩
    rw [Nat.sub_zero] at once weighed
    exact ⟨trivial, hk, hQ t' hr once weighed⟩

/-- The weight of the edge number `f`. -/
def weightOf (G : Graph) (f : Nat) : Nat := (G[f]?.map (·.w)).getD 0

/-- With the new weights the tables are those of the graph for the second pass. -/
theorem Start.reweigh {G : Graph} {s b : Nat} {T : Places} {M : Nat → Nat} {R : List Rule} {x : Choice} {t : State} (st : Start G s T M b)
    (low : b + 7 < T.table) (h : Weighed T M (fun f => lowered R x f (weightOf G f)) t) : Start (G.reweighted R x) s T t.mem b := by
  have ld := st.loaded
  have table := ld.table
  have lists := ld.lists.low
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  have other {a : Nat} (ha : a < T.table ∨ T.lists ≤ a ∧ a < T.rooms ∨ T.words ≤ a) : t.mem a = M a :=
    h.same a fun f hf w => by unfold Places.Weighs at w; omega
  obtain ⟨b0, b1, b2, b3, b5, b6⟩ := st.first
  refine ⟨ld.move (fun a => ?_) (other (by omega)) (fun a _ _ => other (by omega)) ((other (by omega)).trans ld.edge)
      (fun a ha => (other (by omega)).trans (ld.quiet a ha)) (fun a ha => (other (by omega)).trans (ld.bits a ha))
      (G.reweighted_length R x) fun e g' he => ?_,
    ⟨by rw [other (by omega)]; exact b0, by rw [other (by omega)]; exact b1, by rw [other (by omega)]; exact b2,
      by rw [other (by omega)]; exact b3, by rw [other (by omega)]; exact b5, by rw [other (by omega)]; exact b6⟩,
    by rw [other (by omega)]; exact st.count, fun j v hv => by rw [other (by omega)]; exact st.listed j v hv,
    by rw [other (by omega)]; exact st.long⟩
  · by_cases ha : ∃ f < T.m, T.Weighs f a
    · obtain ⟨f, hf, ha⟩ := ha
      obtain ⟨g, hg⟩ : ∃ g, G[f]? = some g := ⟨_, List.getElem?_eq_getElem (ld.count ▸ hf)⟩
      have cell := ld.words (T.rooms + f)
      rw [(ld.row f g hg).room] at cell
      rw [h.weight f hf a ha, show weightOf G f = g.w by simp [weightOf, hg]]
      have := lowered_le R x f g.w
      omega
    · rw [h.same a fun f hf w => ha ⟨f, hf, w⟩]; exact ld.words a
  · rw [Graph.reweighted_get, Option.map_eq_some_iff] at he
    obtain ⟨g, he, rfl⟩ := he
    have small : e < T.m := ld.count ▸ (List.getElem?_eq_some_iff.1 he).1
    have eq : weightOf G e = g.w := by simp [weightOf, he]
    exact ⟨g, he, rfl, rfl, by rw [h.weight e small _ (.inr rfl), eq], by rw [h.weight e small _ (.inl rfl), eq],
      fun k _ _ => h.same _ fun f hf w => by unfold Places.Weighs at w; omega⟩

/-- The same tables in a memory that has changed only before them. -/
theorem Start.later {G : Graph} {s b : Nat} {T : Places} {M M' : Nat → Nat} (st : Start G s T M b) (low : b ≤ T.table)
    (words : ∀ a, M' a < size) (seven : M' 7 = M 7) (same : ∀ a, b ≤ a → M' a = M a) : Start G s T M' b := by
  have ld := st.loaded
  have table := ld.table
  have lists := ld.lists.low
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  obtain ⟨b0, b1, b2, b3, b5, b6⟩ := st.first
  refine ⟨ld.move words seven (fun a _ _ => same _ (by omega)) ((same _ (by omega)).trans ld.edge)
      (fun a ha => (same _ (by omega)).trans (ld.quiet a ha)) (fun a ha => (same _ (by omega)).trans (ld.bits a ha)) rfl fun e g he => ?_,
    ⟨by rw [same _ (by omega)]; exact b0, by rw [same _ (by omega)]; exact b1, by rw [same _ (by omega)]; exact b2,
      by rw [same _ (by omega)]; exact b3, by rw [same _ (by omega)]; exact b5, by rw [same _ (by omega)]; exact b6⟩,
    by rw [same _ (by omega)]; exact st.count, fun j v hv => by rw [same _ (by omega)]; exact st.listed j v hv,
    by rw [same _ (by omega)]; exact st.long⟩
  have row := ld.row e g he
  exact ⟨g, he, rfl, rfl, (same _ (by omega)).trans row.room, (same _ (by omega)).trans row.weight, fun k _ _ => same _ (by omega)⟩

/-- The memory may be longer than the tables. -/
theorem Start.wider {G : Graph} {s b S : Nat} {T : Places} {M : Nat → Nat} (st : Start G s T M b) (h : T.size ≤ S) (small : S < 1073741824) :
    Start G s { T with size := S } M b := by
  obtain ⟨⟨⟨a, b, c, d, e, _⟩, h2, h3, h4, h5, ⟨l1, l2, l3, l4, l5⟩, h7, h8, h9, row⟩, first, count, listed, long⟩ := st
  exact ⟨⟨⟨a, b, c, d, Nat.le_trans e h, small⟩, h2, h3, h4, h5, ⟨l1, l2, l3, l4, l5⟩, h7, h8, h9, fun e g he =>
    ⟨(row e g he).room, (row e g he).weight, (row e g he).obs, (row e g he).ends⟩⟩, first, count, listed, long⟩

/-- The tables serve all shots: a syndrome and a proposal come after them, and one word says how long the proposal is. -/
theorem Start.load {G : Graph} {s b S : Nat} {T : Places} {M M' : Nat → Nat} (st : Start G 0 T M b) (low : b + 4 < T.table)
    (same : ∀ a, a = 7 ∨ b ≤ a ∧ a < T.words → a ≠ b + 4 → M' a = M a) (words : ∀ a, M' a < size) (count : M' T.words = (firing s T.n).length)
    (listed : ∀ j v, (firing s T.n)[j]? = some v → M' (T.words + 1 + j) = v) (seven : b + 4 ≠ 7)
    (room : T.words + (1 + (firing s T.n).length + M' (b + 4)) ≤ S) (small : S < 1073741824) :
    Start G s { T with long := 1 + (firing s T.n).length + M' (b + 4), size := S } M' b := by
  have ld := st.loaded
  have table := ld.table
  have lists := ld.lists.low
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  obtain ⟨b0, b1, b2, b3, b5, b6⟩ := st.first
  have moved : Loaded G 0 T M' := ld.move words (same _ (by omega) (by omega)) (fun a _ _ => same _ (by omega) (by omega))
      ((same _ (by omega) (by omega)).trans ld.edge) (fun a ha => (same _ (by omega) (by omega)).trans (ld.quiet a ha))
      (fun a ha => (same _ (by omega) (by omega)).trans (ld.bits a ha)) rfl fun e g he => by
    have row := ld.row e g he
    have small : e < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 he).1
    exact ⟨g, he, rfl, rfl, (same _ (by omega) (by omega)).trans row.room, (same _ (by omega) (by omega)).trans row.weight,
      fun k _ _ => same _ (by omega) (by omega)⟩
  obtain ⟨⟨a, b, c, d, _, _⟩, h2, h3, h4, h5, ⟨l1, l2, l3, l4, l5⟩, h7, h8, h9, row⟩ := moved
  exact ⟨⟨⟨a, b, c, d, room, small⟩, h2, h3, h4, h5, ⟨l1, l2, l3, l4, l5⟩, h7, h8, h9, fun e g he =>
      ⟨(row e g he).room, (row e g he).weight, (row e g he).obs, (row e g he).ends⟩⟩,
    ⟨(same _ (by omega) (by omega)).trans b0, (same _ (by omega) (by omega)).trans b1, (same _ (by omega) (by omega)).trans b2,
      (same _ (by omega) (by omega)).trans b3, (same _ (by omega) (by omega)).trans b5, (same _ (by omega) (by omega)).trans b6⟩, count, listed, rfl⟩

/-- At the start each edge has the weight of the graph. -/
theorem Start.weighed {G : Graph} {s b : Nat} {T : Places} {t : State} (st : Start G s T t.mem b) (hr : t.room = T.size) :
    Weighed T t.mem (weightOf G) t := by
  obtain ⟨_, _, _, _, _, _⟩ := st.loaded.ok
  refine ⟨by omega, fun f hf a ha => ?_, fun _ _ => rfl⟩
  have he := List.getElem?_eq_getElem (st.loaded.count ▸ hf : f < G.length)
  have row := st.loaded.row f _ he
  rw [show weightOf G f = (G[f]'(st.loaded.count ▸ hf)).w by simp [weightOf, he]]
  rcases ha with rfl | rfl
  · exact row.weight
  · exact row.room

/-! ## The memory at the start -/

/-- The rules for the edges `x` with the number `e` among them. -/
def rules (R : List Rule) (e : Nat) : List Rule := R.filter (·.cause == e)

/-- Where the rules for the edge number `e` are. -/
def ruleStart (R : List Rule) (m e : Nat) : Nat := 8 + 2 * m + ((List.range e).map fun e => 3 * (rules R e).length).sum

/-- The parts of the memory for two passes: where the tables of each pass are, and the number of edges; where the rules for each edge
are, and how many; the rules; and the memory for each pass.  The first one has room for `long` words of a proposal. -/
def bothParts (G : Graph) (n : Nat) (R : List Rule) (long s : Nat) (words₁ words₂ : List Nat) : List (List Nat) :=
  let m := G.length
  let b₁ := ruleStart R m m
  let b₂ := (places G n (1 + n + long) b₁).size
  let T := places G n 0 b₂
  let first := image G n s words₁ b₁
  [[b₁, b₂, 0, 0, 0, 0, 0, m],
    (List.range m).flatMap fun e => [ruleStart R m e, (rules R e).length],
    (List.range m).flatMap fun e => (rules R e).flatMap fun r => [T.table + 4 * r.edge + 2, T.rooms + r.edge, 2 * r.w],
    first,
    List.replicate (b₂ - (b₁ + first.length)) 0,
    image G n s words₂ b₂]

def both (G : Graph) (n : Nat) (R : List Rule) (long s : Nat) (words₁ words₂ : List Nat) : List Nat :=
  (bothParts G n R long s words₁ words₂).flatten

/-- The graph has only edges with one or two of the `n` detectors, all numbers fit into words, the rules are about edges of the graph,
and there is room for everything. -/
def readyTwice (G : Graph) (n : Nat) (R : List Rule) (long : Nat) : Bool :=
  ready G n long (19 + 15 * G.length + 3 * R.length + 5 * n + long) && R.all fun r => r.edge.blt G.length && (2 * r.w).blt size

theorem rules_sum (R : List Rule) (k : Nat) : ((List.range k).map fun e => 3 * (rules R e).length).sum ≤ 3 * R.length := by
  induction R with
  | nil => exact Nat.le_of_eq ((sum_same 0 k).trans (Nat.zero_mul k))
  | cons r R ih =>
    have split (e : Nat) : 3 * (rules (r :: R) e).length = 3 * (decide (r.cause = e)).toNat + 3 * (rules R e).length := by
      unfold rules
      rw [List.filter_cons]
      by_cases h : r.cause = e <;> simp [h]; omega
    simp only [split, sum_add]
    have three : ((List.range k).map fun e => 3 * (decide (r.cause = e)).toNat).sum ≤ 3 := by
      have one := sum_single r.cause k
      have : ∀ k, ((List.range k).map fun e => 3 * (decide (r.cause = e)).toNat).sum
          = 3 * ((List.range k).map fun e => (decide (r.cause = e)).toNat).sum := by
        intro k
        induction k with
        | zero => rfl
        | succ k ih => rw [sum_range_succ, sum_range_succ, ih]; omega
      rw [this, one]
      cases decide (r.cause < k) <;> decide
    rw [List.length_cons]; omega

theorem ready_mono {G : Graph} {n long b b' : Nat} (h : ready G n long b = true) (le : b' ≤ b) : ready G n long b' = true := by
  simp only [ready, Bool.and_eq_true, Nat.blt_eq] at h ⊢
  exact ⟨h.1, by omega⟩

/-- **The memory is as `twice` needs it.** -/
theorem both_facts {G : Graph} {n long s : Nat} {R : List Rule} {words₁ words₂ : List Nat} (h : readyTwice G n R long = true)
    (few₁ : words₁.length ≤ long) (few₂ : words₂.length ≤ long) :
    ∃ (b₁ b₂ : Nat) (T₁ T₂ : Places), (fun M : Nat → Nat => Start G s T₁ M b₁ ∧ Start G s T₂ M b₂ ∧ Ruled R T₂ b₁ M ∧ M 0 = b₁ ∧ M 1 = b₂)
        (fun a => (both G n R long s words₁ words₂).getD a 0) ∧
      b₁ + 7 < T₁.table ∧ b₂ + 7 < T₂.table ∧ T₁.words + T₁.long ≤ b₂ ∧ T₁.size = T₂.size ∧ T₂.n = T₁.n ∧ T₁.n = n ∧
      (both G n R long s words₁ words₂).length = T₂.size ∧ T₁.words + (1 + n + long) ≤ b₂ ∧ T₂.words + (1 + n + long) < 1073741824 := by
  simp only [readyTwice, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at h
  obtain ⟨h, valid⟩ := h
  obtain ⟨b₁, hb₁⟩ : ∃ b, ruleStart R G.length G.length = b := ⟨_, rfl⟩
  obtain ⟨b₂, hb₂⟩ : ∃ b, (places G n (1 + n + long) b₁).size = b := ⟨_, rfl⟩
  have near := near_sum G n n
  have fire := firing_le s n
  have few := rules_sum R G.length
  have b₁_le : b₁ ≤ 8 + 2 * G.length + 3 * R.length := by rw [← hb₁, ruleStart]; omega
  have b₂_eq : b₂ = b₁ + (11 + 5 * G.length + 5 * n + long + 2 * ((List.range n).map fun a => (Checker.near G n a).length).sum) := by
    rw [← hb₂]; simp only [places]; omega
  have ready₁ := Ready.of (ready_mono h (show b₁ ≤ _ by omega)) few₁
  have ready₂ := Ready.of (ready_mono h (show b₂ ≤ _ by omega)) few₂
  have ends₁ := image_ends (G := G) (n := n) (s := s) (words := words₁) (b := b₁)
  have ends₂ := image_ends (G := G) (n := n) (s := s) (words := words₂) (b := b₂)
  obtain ⟨small₁, start₁⟩ := image_facts (s := s) ready₁
  obtain ⟨small₂, start₂⟩ := image_facts (s := s) ready₂
  have room := ready₂.room
  have most := (Ready.of (ready_mono h (show b₂ ≤ _ by omega)) (Nat.le_refl long)).room
  -- the tables of both passes
  obtain ⟨T₁, hT₁⟩ : ∃ T, places G n (1 + (firing s n).length + words₁.length) b₁ = T := ⟨_, rfl⟩
  obtain ⟨T₂, hT₂⟩ : ∃ T, places G n (1 + (firing s n).length + words₂.length) b₂ = T := ⟨_, rfl⟩
  have t₁ : T₁.table = b₁ + 8 ∧ T₁.n = n ∧ T₁.m = G.length ∧ T₁.words + T₁.long = T₁.size ∧ T₁.size ≤ b₂ ∧
      T₁.words + (1 + n + long) ≤ b₂ := by
    subst hT₁ hb₂; simp only [places, true_and]; omega
  replace most : T₂.words + (1 + n + long) < 1073741824 := by subst hT₂; exact most
  have t₂ : T₂.table = b₂ + 8 ∧ T₂.n = n ∧ T₂.m = G.length ∧ T₂.table + 4 * T₂.m ≤ T₂.rooms ∧ T₂.rooms + T₂.m ≤ T₂.size ∧
      T₂.size < 1073741824 ∧ b₂ ≤ T₂.size := by
    refine ⟨by subst hT₂; rfl, by subst hT₂; rfl, by subst hT₂; rfl, by subst hT₂; simp only [places]; omega,
      by subst hT₂; simp only [places]; omega, Nat.lt_of_le_of_lt ?_ room, by subst hT₂; simp only [places]; omega⟩
    subst hT₂; simp only [places]; omega
  have cells : (places G n 0 b₂).table = T₂.table ∧ (places G n 0 b₂).rooms = T₂.rooms := by subst hT₂; exact ⟨rfl, rfl⟩
  rw [hT₁] at ends₁ start₁
  rw [hT₂] at ends₂ start₂
  clear hT₁ hT₂ room near
  obtain ⟨t_table₁, t_n₁, t_m₁, t_long₁, t_size₁, t_most₁⟩ := t₁
  obtain ⟨t_table₂, t_n₂, t_m₂, t_order₂, t_rooms₂, t_small₂, t_size₂⟩ := t₂
  -- the parts of the memory
  have all : bothParts G n R long s words₁ words₂ = [[b₁, b₂, 0, 0, 0, 0, 0, G.length],
      (List.range G.length).flatMap fun e => [ruleStart R G.length e, (rules R e).length],
      (List.range G.length).flatMap fun e => (rules R e).flatMap fun r => [T₂.table + 4 * r.edge + 2, T₂.rooms + r.edge, 2 * r.w],
      image G n s words₁ b₁, List.replicate (b₂ - (b₁ + (image G n s words₁ b₁).length)) 0, image G n s words₂ b₂] := by
    rw [← cells.1, ← cells.2]; subst hb₁ hb₂; rfl
  have entries (e : Nat) : ((rules R e).flatMap fun r => [T₂.table + 4 * r.edge + 2, T₂.rooms + r.edge, 2 * r.w]).length = 3 * (rules R e).length :=
    block_len (k := 3) (fun _ => rfl) _
  obtain ⟨S, hS⟩ : ∃ S, ((List.range G.length).map fun e => 3 * (rules R e).length).sum = S := ⟨_, rfl⟩
  rw [hS] at few
  have b₁_eq : b₁ = 8 + 2 * G.length + S := by rw [← hb₁, ruleStart, hS]
  have lens : (bothParts G n R long s words₁ words₂).map List.length
      = [8, 2 * G.length, S, T₁.size - b₁, b₂ - T₁.size, T₂.size - b₂] := by
    simp only [all, List.map_cons, List.map_nil, List.length_flatMap, entries, List.length_replicate, ends₁, hS]
    simp [sum_same]
    omega
  have start_le {e : Nat} (he : e < G.length) : ruleStart R G.length e + 3 * (rules R e).length ≤ b₁ := by
    have := sum_range_mono (fun e => 3 * (rules R e).length) (show e + 1 ≤ G.length by omega)
    rw [sum_range_succ, hS] at this
    unfold ruleStart; omega
  have rule_facts {e : Nat} {r : Rule} (hr : r ∈ rules R e) : r.edge < G.length ∧ 2 * r.w < size := valid r (List.mem_filter.1 hr).1
  obtain ⟨M, hM⟩ : ∃ M : Nat → Nat, (fun a => (both G n R long s words₁ words₂).getD a 0) = M := ⟨_, rfl⟩
  have get (k : Nat) {i v start a : Nat} {part : List Nat} (hp : (bothParts G n R long s words₁ words₂)[k]? = some part)
      (hs : ([8, 2 * G.length, S, T₁.size - b₁, b₂ - T₁.size, T₂.size - b₂].take k).sum = start) (hv : part[i]? = some v)
      (ha : a = start + i) : M a = v := by
    rw [ha, ← hM]; exact part_get hp (by rw [List.map_take, lens, hs]) hv
  have words (a : Nat) : M a < size := by
    rw [← hM]
    simp only
    rw [List.getD_eq_getElem?_getD]
    cases eq : (both G n R long s words₁ words₂)[a]? with
    | none => decide
    | some v =>
      have hv := List.mem_of_getElem? eq
      rw [both, all, List.mem_flatten] at hv
      obtain ⟨part, hp, hv⟩ := hv
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      show v < size
      rcases hp with rfl | rfl | rfl | rfl | rfl | rfl
      · unfold size
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
        omega
      · obtain ⟨e, he, hv⟩ := List.mem_flatMap.1 hv
        have := start_le (List.mem_range.1 he)
        unfold size
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
        omega
      · obtain ⟨e, _, hv⟩ := List.mem_flatMap.1 hv
        obtain ⟨r, hr, hv⟩ := List.mem_flatMap.1 hv
        obtain ⟨low, small⟩ := rule_facts hr
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
        rcases hv with rfl | rfl | rfl
        · unfold size; omega
        · unfold size; omega
        · exact small
      · exact small₁ v hv
      · rw [(List.mem_replicate.1 hv).2]; decide
      · exact small₂ v hv
  have seven : M 7 = G.length := get 0 (i := 7) (by rw [all]; rfl) rfl rfl rfl
  refine ⟨b₁, b₂, { T₁ with size := T₂.size }, T₂, ?_, ?_⟩
  · rw [hM]
    refine ⟨(start₁ M (fun i v hv => ?_) seven words).wider (by omega) t_small₂, start₂ M (fun i v hv => ?_) seven words,
      ⟨by omega, by omega, by omega, fun r hr => t_m₂ ▸ (valid r hr).1, fun r hr => (valid r hr).2, fun e he => ?_, fun e he => ?_,
        fun e he k r hr => ?_⟩, get 0 (i := 0) (by rw [all]; rfl) rfl rfl rfl, get 0 (i := 1) (by rw [all]; rfl) rfl rfl rfl⟩
    · exact get 3 (by rw [all]; rfl) (by simp; omega) hv rfl
    · exact get 5 (by rw [all]; rfl) (by simp; omega) hv rfl
    · exact get 1 (start := 8) (by rw [all]; rfl) (by simp) ((block_get (k := 2) (fun _ => rfl) (List.getElem?_range (t_m₂ ▸ he)) (i := 1) (by decide)).trans rfl)
        (by omega)
    · have := start_le (t_m₂ ▸ he)
      rw [get 1 (a := 8 + 2 * e) (start := 8) (by rw [all]; rfl) (by simp) ((block_get (k := 2) (fun _ => rfl) (List.getElem?_range (t_m₂ ▸ he)) (i := 0) (by decide)).trans rfl)
        (by omega)]
      exact this
    · have small := (List.getElem?_eq_some_iff.1 hr).1
      rw [get 1 (a := 8 + 2 * e) (start := 8) (by rw [all]; rfl) (by simp) ((block_get (k := 2) (fun _ => rfl) (List.getElem?_range (t_m₂ ▸ he)) (i := 0) (by decide)).trans rfl)
        (by omega)]
      have entry {i v : Nat} (hi : i < 3) (hv : [T₂.table + 4 * r.edge + 2, T₂.rooms + r.edge, 2 * r.w][i]? = some v) :
          M (ruleStart R G.length e + 3 * k + i) = v :=
        get 2 (start := 8 + 2 * G.length) (by rw [all]; rfl) (by simp) (((blocks_get entries (t_m₂ ▸ he) (i := 3 * k + i) (by unfold rules; omega)).trans
          (block_get (k := 3) (fun _ => rfl) hr hi)).trans hv) (by unfold ruleStart; omega)
      exact ⟨entry (i := 0) (by decide) rfl, entry (i := 1) (by decide) rfl, entry (i := 2) (by decide) rfl⟩
  · refine ⟨by show _ < T₁.table; omega, by omega, by show T₁.words + T₁.long ≤ _; omega, rfl, by show _ = T₁.n; omega, t_n₁, ?_, t_most₁, most⟩
    rw [both, List.length_flatten, lens]
    simp; omega

/-! ## The whole program -/

/-- `noted` reads the correction, and it remembers where its edges are. -/
theorem noted_reads (G : Graph) (s : Nat) (T : Places) : Reads G s T noted fun q c t => t.var 3 = q ∧ t.var 4 = c := by
  intro M t q c Q ld fr hq hc above inside h13 h14 h15 cells h
  unfold noted
  walk [hq, hc, fr.room]
  refine answer_wp (q := q) (c := c) ld (fr.change (fun x _ _ => by simp only [write]; rw [if_neg (by omega), if_neg (by omega)]) fr.same)
    (by simpa [write] using hq) (by simpa [write] using hc) above inside
    (by simpa [write] using h13) (by simpa [write] using h14) (by simpa [write] using h15) (by simpa [write] using cells) fun t' x r k => ?_
  refine h t' x ⟨r.room, r.n, r.fired, r.obs, by simpa [write] using r.weight, r.cells, r.bits, r.edges, r.same⟩ ⟨?_, ?_⟩
  · rw [k 3 (by decide)]; simp [write]
  · rw [k 4 (by decide)]; simp [write]

/-- One pass is right. -/
theorem pass_wp {G : Graph} {s b : Nat} {T : Places} {M : Nat → Nat} (st : Start G s T M b) (low : b + 7 < T.table) (hs : s < 2 ^ T.n)
    {last : Stmt} {R : Nat → Nat → State → Prop} (reads : Reads G s T last R) {var : Nat → Nat} (hb : var 21 = b) :
    wp (pass last) (fun t => ∃ x q c, Judged G s T M q c x t ∧ R q c t) ⟨var, M, T.size⟩ := by
  have := st.loaded.table
  have := st.loaded.lists.low
  obtain ⟨_, _, _, _, _, _⟩ := st.loaded.ok
  obtain ⟨b0, b1, b2, b3, b5, b6⟩ := st.first
  unfold pass
  walk [hb, b0, b1, b2, b3, b5, b6]
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega,
    judge_wp st hs reads rfl rfl (by simp [write]) (by simp [write]) (by simp [write]) (by simp [write]) (by simp [write])
      (by simp [write]) (by simp [write]) fun _ x q c j r => ⟨x, q, c, j, r⟩⟩

/-- **What two passes guarantee.**  The program ends without leaving its memory.  If it does not refuse, its answer is the one that the
specification allows. -/
theorem twice_wp {G : Graph} {R : List Rule} {s b₁ b₂ : Nat} {T₁ T₂ : Places} {M : Nat → Nat} (st₁ : Start G s T₁ M b₁)
    (st₂ : Start G s T₂ M b₂) (ruled : Ruled R T₂ b₁ M) (m0 : M 0 = b₁) (m1 : M 1 = b₂) (low₁ : b₁ + 7 < T₁.table) (low₂ : b₂ + 7 < T₂.table)
    (apart : T₁.words + T₁.long ≤ b₂) (size_eq : T₁.size = T₂.size) (n_eq : T₂.n = T₁.n) (hs : s < 2 ^ T₁.n) {var : Nat → Nat}
    (hv : ∀ x, var x < size) :
    wp twice (fun t => ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = t.var 15) ⟨var, M, T₂.size⟩ := by
  have := st₁.loaded.table
  have := st₁.loaded.lists.low
  have := ruled.index
  obtain ⟨_, _, _, _, _, _⟩ := st₁.loaded.ok
  have small := st₂.loaded.ok.small
  unfold twice
  walk [m0]
  refine ⟨by omega, ?_⟩
  rw [← size_eq]
  refine wp_mono (p := pass noted) (fun t₁ ⟨⟨x₁, q, c, j, h3, h4⟩, ws⟩ => ?_) _ (wp_words (by decide +kernel)
    (s := ⟨write var 21 b₁, M, T₁.size⟩) ⟨write_lt hv (by unfold size; omega), st₁.loaded.words⟩ (pass_wp st₁ low₁ hs (noted_reads G s T₁) (by simp [write])))
  have inside := j.inside
  have same := j.same
  have given_eq : given t₁.mem q c = given M q c := List.map_congr_left fun i hi => same _ (by have := List.mem_range.1 hi; omega)
  have st := st₂.later (by omega) ws.2 (same 7 (by omega)) fun a ha => same a (by omega)
  have room : t₁.room = T₂.size := j.room.trans size_eq
  refine reweigh_wp (ruled.same fun a ha => same a (by omega)) (st.weighed room) (by omega) (q := q) (c := c) (by omega)
    (by rw [given_eq, ← st₂.loaded.count, st₁.loaded.count]; exact j.edges.2) h3 h4 fun t₂ r₂ _ w₂ => ?_
  rw [given_eq, ← j.edges.1] at w₂
  have m1' : t₂.mem 1 = b₂ := by rw [w₂.below ruled.order (by omega), same 1 (by omega)]; exact m1
  have next := st.reweigh low₂ w₂
  walk [m1']
  refine ⟨by omega, ?_⟩
  rw [r₂, room]
  refine wp_mono (p := pass answer) (fun t₃ ⟨x₂, _, _, j₂, _⟩ => ⟨x₁, x₂, j.best, j₂.best, ?_⟩) _
    (pass_wp next low₂ (by rw [n_eq]; exact hs) (answer_reads _ s T₂) (by simp [write]))
  rw [← Graph.reweighted_observables G R x₁]
  exact j₂.obs

/-! ## The decoder -/

/-- **The decoder that proves its answers in two passes.**  Whatever `propose` says about the syndrome, up to `long` words for each
pass, goes to the program.  Only if this refuses, the decoder `D₀` is asked. -/
noncomputable def corrected (G : Graph) (n : Nat) (R : List Rule) (long : Nat) (propose : Nat → List Nat × List Nat) (D₀ : Nat → Nat)
    (s : Nat) : Nat :=
  (verdict twice (both G n R long s ((propose s).1.take long) ((propose s).2.take long))).getD (D₀ s)

theorem both_wp {G : Graph} {n long s : Nat} {R : List Rule} {words₁ words₂ : List Nat} (h : readyTwice G n R long = true)
    (few₁ : words₁.length ≤ long) (few₂ : words₂.length ≤ long) (hs : s < 2 ^ n) :
    wp twice (fun t => ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = t.var 15)
        (begin (both G n R long s words₁ words₂)) ∧ (both G n R long s words₁ words₂).length ≤ 1073741824 := by
  obtain ⟨b₁, b₂, T₁, T₂, ⟨st₁, st₂, ruled, m0, m1⟩, low₁, low₂, apart, size_eq, n_eq, hn, len, _⟩ := both_facts (s := s) h few₁ few₂
  have w := twice_wp st₁ st₂ ruled m0 m1 low₁ low₂ apart size_eq n_eq (hn ▸ hs) (var := fun _ => 0) fun _ => by show 0 < size; decide
  rw [← len] at w
  exact ⟨w, by rw [len]; exact Nat.le_of_lt st₂.loaded.ok.small⟩

private theorem few (l : List Nat) (long : Nat) : (l.take long).length ≤ long := by
  rw [List.length_take]; exact Nat.min_le_left _ _

/-- **It keeps the contract of correlated matching**, for any program `propose` at all. -/
theorem corrected_twoPass {G : Graph} {n long : Nat} {R : List Rule} (h : readyTwice G n R long = true)
    (propose : Nat → List Nat × List Nat) {D₀ : Nat → Nat} (h₀ : TwoPass G R D₀) : TwoPass G R (corrected G n R long propose D₀) := by
  rintro s ⟨x, hx⟩
  have ends : Matchable G n := by
    simp only [readyTwice, Bool.and_eq_true] at h
    exact (Ready.of h.1 (Nat.le_refl _)).ends
  have w := (both_wp h (few (propose s).1 long) (few (propose s).2 long) (hx ▸ ends.syndrome_lt x)).1
  unfold corrected
  cases e : verdict twice (both G n R long s ((propose s).1.take long) ((propose s).2.take long)) with
  | none => exact h₀ s ⟨x, hx⟩
  | some l =>
    exact verdict_holds (A := fun l => ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = l) w e

/-! ## The machine code -/

theorem twice_fits : twice.fits = true := by decide +kernel

/-- **The machine code gives the answers of the decoder.**  From the image of the syndrome and both proposals, the processor stops.  If
there is a one in `x1` then, the answer of the decoder is in `x24`.  If there is a zero, then the decoder answers with `D₀`. -/
theorem corrected_runs {G : Graph} {n long : Nat} {R : List Rule} (h : readyTwice G n R long = true)
    (propose : Nat → List Nat × List Nat) (D₀ : Nat → Nat) {s : Nat} (hs : s < 2 ^ n) :
    ∃ k c, Machine.run twice.words (both G n R long s ((propose s).1.take long) ((propose s).2.take long)).length k
        (boot (both G n R long s ((propose s).1.take long) ((propose s).2.take long))) = some c ∧
      (c.reg 1 = 1 ∧ corrected G n R long propose D₀ s = c.reg 24 ∨ c.reg 1 = 0 ∧ corrected G n R long propose D₀ s = D₀ s) := by
  obtain ⟨w, big⟩ := both_wp h (few (propose s).1 long) (few (propose s).2 long) hs
  obtain ⟨k, c, run, result⟩ := verdict_runs twice_fits w big
  refine ⟨k, c, run, ?_⟩
  unfold corrected
  rcases result with ⟨one, e⟩ | ⟨zero, e⟩
  · exact .inl ⟨one, by rw [e]; rfl⟩
  · exact .inr ⟨zero, by rw [e]; rfl⟩

end Checker

end DecoderProof
