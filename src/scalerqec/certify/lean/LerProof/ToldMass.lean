import LerProof.Told
import LerProof.Fares
/-!
# The lower end from the walks for every decoder

The two parts of a walk are two patterns of marks with the same events, and each decoder errs on one of them.  A walk counts with the
smaller one of its two shares, times the probability of the marks, times the probability that both parts are readings and that
nothing near them occurs.  `Told.floor` is the sum over the walks.

What the rivals of a part cost is counted by the edges of the strip.  An edge is *seen* if one of its marks occurs, whatever the event
of the mark is (`calm_marks`).
-/
namespace LerProof
open DecoderProof

/-- The edges that have a mark. -/
noncomputable def sight (edge : Nat → Option Nat) (y : Choice) : Choice := fun e =>
  @decide (∃ i, edge i = some e ∧ y i = true) (Classical.propDecidable _)

theorem sight_iff {edge : Nat → Option Nat} {y : Choice} {e : Nat} : sight edge y e = true ↔ ∃ i, edge i = some e ∧ y i = true := by
  simp [sight]

/-- All ways to choose a mark for each edge of a list. -/
def choices (on : Nat → List Nat) : List Nat → List (List Nat)
  | [] => [[]]
  | e :: J => (on e).flatMap fun i => (choices on J).map (i :: ·)

theorem rsum_choices {on : Nat → List Nat} {μ : Nat → Rat} (J : List Nat) :
    rsum (choices on J) (wgt μ) = wgt (fun e => rsum (on e) μ) J := by
  induction J with
  | nil => rw [choices, rsum_cons, rsum_nil, Rat.add_zero]; rfl
  | cons e J ih =>
    rw [choices, rsum_flatMap, wgt, ← ih, Rat.mul_comm, ← rsum_mul]
    refine rsum_congr fun i _ => ?_
    rw [rsum_map, Rat.mul_comm, ← rsum_mul]
    exact rsum_congr fun K _ => rfl

/-- The marks of the strip: `on e` are the marks of the edge `e`. -/
structure Marking (edge : Nat → Option Nat) (on : Nat → List Nat) (μ π : Nat → Rat) : Prop where
  mem : ∀ e i, i ∈ on e ↔ edge i = some e
  total : ∀ e, rsum (on e) μ ≤ π e

/-- If all edges of a list are seen, one of the choices occurs. -/
theorem choice_of {edge : Nat → Option Nat} {on : Nat → List Nat} {μ π : Nat → Rat} (𝓜 : Marking edge on μ π) {y : Choice} {J : List Nat}
    (h : ∀ e ∈ J, sight edge y e = true) : ∃ K ∈ choices on J, (∀ i ∈ K, y i = true) ∧ K.map edge = J.map some := by
  induction J with
  | nil => exact ⟨[], by simp [choices]⟩
  | cons e J ih =>
    obtain ⟨K, mem, all, name⟩ := ih fun e he => h e (by simp [he])
    obtain ⟨i, ei, yi⟩ := sight_iff.1 (h e (by simp))
    refine ⟨i :: K, List.mem_flatMap.2 ⟨i, (𝓜.mem e i).2 ei, List.mem_map_of_mem mem⟩, ?_, by simp [ei, name]⟩
    intro j hj
    rcases List.mem_cons.1 hj with rfl | hj
    · exact yi
    · exact all j hj

theorem nodup_of_map {α β : Type} {f : α → β} {l : List α} (h : (l.map f).Nodup) : l.Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map] at h
  exact List.nodup_iff_pairwise_ne.2 (h.imp fun h e => h (congrArg f e))

theorem nodup_map_some {l : List Nat} (h : l.Nodup) : (l.map some).Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
  exact (List.nodup_iff_pairwise_ne.1 h).imp fun h e => h (Option.some.inj e)

private theorem rsum_filter_le {α : Type} (p : α → Bool) {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) :
    rsum (l.filter p) f ≤ rsum l f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    rw [List.filter_cons]
    split <;> simp only [rsum_cons] <;> grind

namespace Rule
variable {R : Rule} {E : (Choice → Rat) → Rat} {μ π : Nat → Rat} {edge : Nat → Option Nat} {on : Nat → List Nat}

/-- Both parts are readings of the edges with marks, and the marks of `N` do not occur. -/
def Calm (R : Rule) (edge : Nat → Option Nat) (S S' : List Arc) (F A N : List Nat) (y : Choice) : Prop :=
  (R.Best S (sight edge (Swap.fill F A y)) ∧ R.Best S' (sight edge (Swap.fill A F y))) ∧ ∀ i ∈ N, y i = false

/-- A part is the reading, if its rivals do not occur. -/
private theorem best_marks (sound : Sound R) {S S' : List Arc} {F A N B : List Nat} (tight : R.Tight S) (seq : R.Seq S)
    (F_on : ∀ i ∈ F, ∀ e, edge i = some e → e ∈ edgesOf S)
    (quiet : ∀ e ∈ edgesOf S' ++ B, ∀ i, edge i = some e → i ∈ N ∨ i ∈ F ∨ i ∈ A) {y : Choice} (off : ∀ i ∈ N, y i = false)
    (none : ∀ G, R.Rival S (edgesOf S' ++ B) G → ¬ ∀ e ∈ edgesOf G, sight edge y e = true) :
    R.Best S (sight edge (Swap.fill F A y)) := by
  refine best_of sound tight seq fun P M Q h z G w marks => ?_
  have each (g : Arc) (hg : g ∈ G) : sight edge y g.edge = true ∧ g.edge ∉ edgesOf S' ++ B := by
    obtain ⟨i, ei, yi⟩ := sight_iff.1 (marks g hg)
    have nF : i ∉ F := fun h => w.other g hg (F_on i h _ ei)
    rw [Swap.fill, if_neg nF] at yi
    by_cases a : i ∈ A
    · rw [if_pos a] at yi; exact absurd yi (by decide)
    · rw [if_neg a] at yi
      refine ⟨sight_iff.2 ⟨i, ei, yi⟩, fun h => ?_⟩
      rcases quiet _ h i ei with n | n | n
      · rw [off i n] at yi; exact absurd yi (by decide)
      · exact nF n
      · exact a n
  refine none G ⟨⟨P, M, Q, h, z, w⟩, fun g hg => (each g hg).2⟩ fun e he => ?_
  obtain ⟨g, hg, rfl⟩ := List.mem_map.1 he
  exact (each g hg).1

/-- **The probability that both parts are readings**, if marks of all kinds are counted by their edges. -/
theorem calm_marks (law : Product E μ) (𝓜 : Marking edge on μ π) (sound : Sound R) {S S' : List Arc} {F A N B : List Nat}
    (tight : R.Tight S) (tight' : R.Tight S') (seq : R.Seq S) (seq' : R.Seq S')
    (F_on : ∀ i ∈ F, ∀ e, edge i = some e → e ∈ edgesOf S) (A_on : ∀ i ∈ A, ∀ e, edge i = some e → e ∈ edgesOf S')
    (quiet : ∀ e ∈ edgesOf S ++ edgesOf S' ++ B, ∀ i, edge i = some e → i ∈ N ∨ i ∈ F ∨ i ∈ A) (nodup : N.Nodup) {x x' : Rat}
    (cost : Cost π (R.Rival S (edgesOf S' ++ B)) x) (cost' : Cost π (R.Rival S' (edgesOf S ++ B)) x') :
    wgt (fun i => 1 - μ i) N * (1 - (x + x')) ≤ E fun y => ind (R.Calm edge S S' F A N y) := by
  obtain ⟨𝓡, mem, sum⟩ := cost
  obtain ⟨𝓡', mem', sum'⟩ := cost'
  let 𝓣 := ((𝓡 ++ 𝓡').flatMap (choices on)).filter fun J => decide (J.Nodup ∧ ∀ i ∈ J, i ∉ N)
  have total : rsum 𝓣 (wgt μ) ≤ x + x' := by
    refine Rat.le_trans (rsum_filter_le _ fun J _ => wgt_nonneg law.prob_nonneg J) ?_
    rw [rsum_flatMap, rsum_congr fun J _ => rsum_choices J]
    refine Rat.le_trans (rsum_le (g := wgt π) fun J _ => wgt_mono (fun e => rsum_nonneg fun i _ => law.prob_nonneg i) 𝓜.total J) ?_
    rw [rsum_append]; grind
  have none {y : Choice} (off : ∀ i ∈ N, y i = false) (free : ∀ J ∈ 𝓣, ¬ ∀ i ∈ J, y i = true) {S₀ : List Arc} {B₀ : List Nat}
      (sub : ∀ G, R.Rival S₀ B₀ G → edgesOf G ∈ 𝓡 ++ 𝓡') :
      ∀ G, R.Rival S₀ B₀ G → ¬ ∀ e ∈ edgesOf G, sight edge y e = true := fun G r all => by
    obtain ⟨K, hK, yes, name⟩ := choice_of 𝓜 all
    obtain ⟨⟨P, M, Q, h, z, w⟩, _⟩ := id r
    refine free K (List.mem_filter.2 ⟨List.mem_flatMap.2 ⟨_, sub G r, hK⟩, decide_eq_true ⟨?_, fun i hi n => ?_⟩⟩) yes
    · exact nodup_of_map (name ▸ nodup_map_some (w.seq.nodup sound))
    · have := yes i hi; rw [off i n] at this; exact absurd this (by decide)
  have key := law.calm nodup (𝓡 := 𝓣) fun J hJ => of_decide_eq_true (List.mem_filter.1 hJ).2
  have part (i : Nat) : 0 ≤ 1 - μ i := by have := law.prob_le_one i; grind
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (by grind) (wgt_nonneg part N)) (Rat.le_trans key (law.mono fun y => ind_mono ?_))
  intro ⟨off, free⟩
  refine ⟨⟨best_marks sound tight seq F_on (fun e he => quiet e ?_) off (none off free fun G r => List.mem_append_left _ (mem G r)),
    best_marks sound tight' seq' A_on (fun e he i ei => ?_) off (none off free fun G r => List.mem_append_right _ (mem' G r))⟩, off⟩
  · rcases List.mem_append.1 he with h | h
    · exact List.mem_append_left _ (List.mem_append_right _ h)
    · exact List.mem_append_right _ h
  · refine (quiet e ?_ i ei).imp id Or.symm
    rcases List.mem_append.1 he with h | h
    · exact List.mem_append_left _ (List.mem_append_left _ h)
    · exact List.mem_append_right _ h

/-- What both parts are does not depend on the marks of the walk. -/
theorem Calm.put {S S' : List Arc} {F A N : List Nat} {i : Nat} (hi : i ∈ F ++ A) (out : i ∉ N) (y : Choice) (b : Bool) :
    R.Calm edge S S' F A N (put y i b) = R.Calm edge S S' F A N y := by
  rw [Calm, Calm, Swap.fill_put _ _ hi, Swap.fill_put _ _ (List.mem_append.2 (List.mem_append.1 hi).symm)]
  congr 1
  refine propext (forall_congr' fun j => forall_congr' fun hj => ?_)
  rw [DecoderProof.put, if_neg (show j ≠ i from fun e => out (e ▸ hj))]

end Rule

namespace Told
variable {𝓖 : Grid} {T : Told} {edge : Nat → Option Nat} {lam : Nat → Rat} {sib : Nat → List Nat} {μ π : Nat → Rat} {lev : Nat → Nat}

/-- What the marks beside the runs have to satisfy.  `lev i` is the level of a mark without an edge. -/
structure Sited (𝓖 : Grid) (T : Told) (edge : Nat → Option Nat) (lev : Nat → Nat) (μ : Nat → Rat) : Prop where
  /-- Each partner is the mark of the first arc of the next run, or it has no edge. -/
  held : ∀ s, ∀ r ∈ (T s).steps, r.others.filterMap edge = (T r.next).held.toList
  lone : ∀ s, ∀ r ∈ (T s).steps, ∀ i ∈ r.others, edge i = none → i ∈ r.near
  near : ∀ s, ∀ r ∈ (T s).steps, ∀ i ∈ r.near, edge i = none ∧ 𝓖.level (T s).place ≤ lev i ∧ lev i < 𝓖.level (T r.next).place
  /-- All marks of the edges that could spoil the gap, and those near it, stay away with at least the probability `calm`. -/
  quiet : ∀ s, ∀ r ∈ (T s).steps, 0 ≤ r.calm ∧ ∃ b q : List Nat, (∀ a ∈ 𝓖.arcs, 𝓖.free ((T.plan μ).gap s r.next) a = false → a.edge ∈ b) ∧
    (∀ e ∈ b, ∀ i, edge i = some e → i ∈ q) ∧ (∀ i ∈ r.near, i ∈ q) ∧ r.calm ≤ wgt (fun i => 1 - μ i) q

/-- The probability that nothing happens beside all runs, at most. -/
def calms : List Step → Rat
  | [] => 1
  | r :: w => r.calm * calms w

/-- All marks of a walk. -/
def allMarks (w : List Step) : List Nat := w.flatMap fun r => r.marks ++ r.others

theorem marks_perm (w : List Step) : (marksOwn w ++ marksOther w).Perm (allMarks w) := by
  induction w with
  | nil => exact List.Perm.refl _
  | cons r w ih =>
    rw [marksOwn, marksOther, allMarks, List.flatMap_cons, List.append_assoc, List.append_assoc]
    refine List.Perm.append_left _ ?_
    refine List.Perm.trans ?_ (List.Perm.append_left _ (List.perm_append_comm.trans ih))
    rw [← List.append_assoc, ← List.append_assoc]
    exact List.Perm.append_right _ List.perm_append_comm

/-- The two products of a walk are its shares times the probabilities of its marks. -/
theorem sides_eq (w : List Step) : Plan.sideOwn (w.map (Step.leg μ)) = shareOwn w * wgt μ (marksOwn w) * calms w ∧
    Plan.sideGap (w.map (Step.leg μ)) = shareOther w * wgt μ (marksOther w) * calms w := by
  induction w with
  | nil => simp only [List.map_nil, Plan.sideOwn, Plan.sideGap, shareOwn, shareOther, marksOwn, marksOther, calms, wgt,
    Rat.mul_one, and_self]
  | cons r w ih =>
    simp only [List.map_cons, Plan.sideOwn, Plan.sideGap, Step.leg, Rat.inv_inv, Rat.one_mul, shareOwn, shareOther, marksOwn, marksOther,
      calms, wgt_append, ih.1, ih.2]
    constructor <;> grind

/-- Each run of a walk leaves a door. -/
theorem steps_of {z s : Nat} {w : List Step} (go : T.Goes z s w) : ∀ r ∈ w, ∃ s', r ∈ (T s').steps := by
  induction w generalizing s with
  | nil => simp
  | cons r w ih =>
    intro r' hr'
    rcases List.mem_cons.1 hr' with rfl | hr'
    · exact ⟨s, go.1⟩
    · exact ih go.2 r' hr'

theorem goes_leg {z s : Nat} {w : List Step} (go : T.Goes z s w) : (T.plan μ).Goes z s (w.map (Step.leg μ)) := by
  induction w generalizing s with
  | nil => exact go
  | cons r w ih => exact ⟨List.mem_map_of_mem go.1, ih go.2⟩

section
variable (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s)) (𝓢 : Shared 𝓖 T edge lam sib) (𝓛 : Sited 𝓖 T edge lev μ)
include doors 𝓢 𝓛

/-- **The marks of a part are on its arcs.** -/
theorem marks_edges {s : Nat} {w : List Step} (go : T.Goes 𝓖.far s w) :
    (T s).held.toList ++ (marksOwn w).filterMap edge = edgesOf (Plan.own (w.map (Step.leg μ))) ∧
      (marksOther w).filterMap edge = edgesOf (Plan.other (w.map (Step.leg μ))) := by
  induction w generalizing s with
  | nil => rw [(𝓢.last s go).2]; exact ⟨rfl, rfl⟩
  | cons r w ih =>
    obtain ⟨own, other⟩ := ih go.2
    rw [marksOwn, marksOther, List.map_cons, Plan.own, Plan.other, edgesOf, List.map_append, List.filterMap_append, List.filterMap_append,
      other, 𝓛.held s r go.1, own]
    refine ⟨?_, rfl⟩
    rw [← List.append_assoc]
    congr 1
    show _ = edgesOf r.arcs
    have m := 𝓢.marks s r go.1
    have name (l : List Arc) (h : r.marks.map edge = l.map fun a => some a.edge) : r.marks.filterMap edge = edgesOf l := by
      have : r.marks.filterMap edge = (r.marks.map edge).filterMap id := by rw [List.filterMap_map]; rfl
      rw [this, h, List.filterMap_map]
      exact List.filterMap_eq_map (f := Arc.edge) ▸ rfl
    obtain ⟨a, l, e⟩ := List.exists_cons_of_ne_nil (leg_ok doors go.1).some
    have e : r.arcs = a :: l := e
    cases h : (T s).held with
    | none => rw [h, if_pos rfl] at m; exact name _ m
    | some b =>
      rw [h, if_neg (by simp)] at m
      rw [name _ m, e, ← 𝓢.first s b h r go.1 a (by rw [e]; rfl)]; rfl

/-- **The marks without an edge are at different levels**, so a mark near a gap is no partner of another run. -/
theorem lone_marks {s : Nat} {w : List Step} (ok : 𝓖.Ok) (go : T.Goes 𝓖.far s w) :
    (∀ i ∈ allMarks w, edge i = none → 𝓖.level (T s).place ≤ lev i) ∧ ((allMarks w).filter fun i => decide (edge i = none)).Nodup ∧
      ∀ r ∈ w, ∀ i ∈ r.near, 𝓖.level (T s).place ≤ lev i ∧ (i ∈ allMarks w → i ∈ r.others) := by
  induction w generalizing s with
  | nil => simp [allMarks]
  | cons r w ih =>
    obtain ⟨low, nodup, near⟩ := ih go.2
    have up : 𝓖.level (T s).place ≤ 𝓖.level (T r.next).place := ok.path_level (leg_ok doors go.1).path
    have marked : ∀ i ∈ r.marks, edge i ≠ none := fun i hi e => by
      have := List.mem_map_of_mem (f := edge) hi
      rw [𝓢.marks s r go.1, e] at this
      obtain ⟨a, _, h⟩ := List.mem_map.1 this
      simp at h
    have here : ∀ i ∈ r.others, edge i = none → 𝓖.level (T s).place ≤ lev i ∧ lev i < 𝓖.level (T r.next).place := fun i hi e =>
      (𝓛.near s r go.1 i (𝓛.lone s r go.1 i hi e)).2
    have mem {i : Nat} : i ∈ allMarks (r :: w) ↔ i ∈ r.marks ∨ i ∈ r.others ∨ i ∈ allMarks w := by
      rw [allMarks, List.flatMap_cons, List.mem_append, List.mem_append, or_assoc]; rfl
    refine ⟨fun i hi e => ?_, ?_, fun r' hr' i hi => ?_⟩
    · rcases mem.1 hi with h | h | h
      · exact absurd e (marked i h)
      · exact (here i h e).1
      · exact Nat.le_trans up (low i h e)
    · rw [allMarks, List.flatMap_cons, List.filter_append, List.filter_append,
        List.filter_eq_nil_iff.2 fun i hi => by simpa using marked i hi, List.nil_append]
      refine List.nodup_append.2 ⟨?_, nodup, fun i hi j hj e => ?_⟩
      · have f := 𝓢.few s r go.1
        refine List.Sublist.nodup List.filter_sublist ?_
        match r.others, f with
        | [], _ => simp
        | [i], _ => simp
        | _ :: _ :: _, f => simp at f
      · obtain ⟨hi, a⟩ := List.mem_filter.1 hi
        obtain ⟨hj, b⟩ := List.mem_filter.1 hj
        have := (here i hi (by simpa using a)).2
        have := low j hj (by simpa using b)
        subst e; omega
    · rcases List.mem_cons.1 hr' with rfl | hr'
      · obtain ⟨e, a, b⟩ := 𝓛.near s r' go.1 i hi
        refine ⟨a, fun h => ?_⟩
        rcases mem.1 h with h | h | h
        · exact absurd e (marked i h)
        · exact h
        · have := low i h e; omega
      · obtain ⟨a, b⟩ := near r' hr' i hi
        refine ⟨Nat.le_trans up a, fun h => ?_⟩
        rcases mem.1 h with h | h | h
        · refine absurd ?_ (marked i h)
          obtain ⟨s', go'⟩ := steps_of go.2 r' hr'
          exact (𝓛.near s' r' go' i hi).1
        · by_cases e : edge i = none
          · have := (here i h e).2; omega
          · obtain ⟨s', go'⟩ := steps_of go.2 r' hr'
            exact absurd (𝓛.near s' r' go' i hi).1 e
        · exact b h

/-- **No mark occurs twice in a walk.** -/
theorem marks_nodup {s : Nat} {w : List Step} (ok : 𝓖.Ok) (go : T.Goes 𝓖.far s w) (free : (T s).held = none) :
    (marksOwn w ++ marksOther w).Nodup := by
  have lone := (lone_marks doors 𝓢 𝓛 ok go).2.1
  obtain ⟨own, other⟩ := marks_edges doors 𝓢 𝓛 go
  rw [free, Option.toList_none, List.nil_append] at own
  have edges := (ok.parts_seq doors (goes_leg go)).2.2
  rw [← own, ← other, ← List.filterMap_append] at edges
  refine (marks_perm w).nodup_iff.2 ?_
  have edges := (((marks_perm w).filterMap edge).nodup_iff).1 edges
  generalize allMarks w = L at *
  clear go own other
  induction L with
  | nil => exact List.nodup_nil
  | cons a L ih =>
    rw [List.filter_cons] at lone
    rw [List.filterMap_cons] at edges
    cases e : edge a with
    | none =>
      rw [e] at edges lone
      simp only [decide_true, if_true] at lone
      obtain ⟨out, lone⟩ := List.nodup_cons.1 lone
      exact List.nodup_cons.2 ⟨fun h => out (List.mem_filter.2 ⟨h, by simp [e]⟩), ih lone edges⟩
    | some b =>
      rw [e] at edges lone
      simp only [reduceCtorEq, decide_false, Bool.false_eq_true, if_false] at lone
      obtain ⟨out, edges⟩ := List.nodup_cons.1 edges
      exact List.nodup_cons.2 ⟨fun h => out (List.mem_filterMap.2 ⟨a, h, e⟩), ih lone edges⟩

end
end Told

namespace Grid
variable {𝓖 : Grid} {D : Plan} {π : Nat → Rat} {𝓟 : Fares}

/-- **What the two parts of a walk need to be readings**, and what their rivals cost, if the edges `B` beside the walk are quiet. -/
theorem parts_cost (ok : 𝓟.Ok 𝓖 π) (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} (near : (D s).place = 𝓖.near) {w : List Leg}
    (go : D.Goes 𝓖.far s w) {B : List Nat} (quiet : D.Quiet 𝓖 B s w) :
    (𝓖.rule.Tight (Plan.own w) ∧ 𝓖.rule.Tight (Plan.other w)) ∧ ∃ x x' : Rat, x + x' = 𝓖.toll D (𝓟.meter 𝓖 π) s w ∧
      Cost π (𝓖.rule.Rival (Plan.own w) (edgesOf (Plan.other w) ++ B)) x ∧
      Cost π (𝓖.rule.Rival (Plan.other w) (edgesOf (Plan.own w) ++ B)) x' := by
  have side := ok.grid.side_quiet (B := B) (g := 𝓖.side) (Or.inl rfl) rfl
  have steps := ok.grid.along_steps doors go side near.symm (Or.inl (need_self _)) quiet
  have fits := ok.grid.along_fits doors go (g₀ := 𝓖.side) near.symm (by
    rcases (doors s).ahead with ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
    · exact h.symm
    · exact absurd (near.symm.trans h) near_ne_far
    · rw [near] at h; simp only [Grid.near] at h; omega)
  have steps' := ok.grid.between_steps doors go quiet
  have fits' := ok.grid.between_fits doors go
  have start : (D.between 𝓖 s w).1.start = 𝓖.near := by rw [← near]; cases w <;> rfl
  have avoid {F A : List Nat} (G : List Arc) (h : 𝓖.rule.Seq G) (n : G ≠ []) (out : ∀ a ∈ G, a.edge ∉ A ++ B ∧ a.edge ∉ F) :
      𝓖.Avoids B G := ⟨h, n, fun a ha m => (out a ha).1 (List.mem_append_right _ m)⟩
  have cost := Meter.sound (ok.pays B) fits rfl steps (B := edgesOf (Plan.other w) ++ B) (by rw [along_fst]; exact avoid)
  have cost' := Meter.sound (ok.pays B) fits' start steps' (B := edgesOf (Plan.own w) ++ B) (by rw [between_fst]; exact avoid)
  have tight := Ok.tight fits rfl steps
  have tight' := Ok.tight fits' start steps'
  rw [along_fst] at cost tight
  rw [between_fst] at cost' tight'
  exact ⟨⟨tight, tight'⟩, _, _, rfl, cost, cost'⟩

/-- The arcs of a run are among those that could spoil its gap. -/
theorem own_near (ok : 𝓖.Ok) {s t : Door} {r : List Arc} (k : 𝓖.LegOk s r t) {a : Arc} (ha : a ∈ r) :
    𝓖.free ⟨s.place, s.back, t.place, t.ahead⟩ a = false := by
  obtain ⟨l, m, e⟩ := List.append_of_mem ha
  have path := k.path
  rw [e] at path
  obtain ⟨y, p, q⟩ := Ok.path_append.1 path
  obtain ⟨mem, tail, q⟩ := q
  have flats : 𝓖.flats [a] ≤ 1 := by simp only [flats, List.countP_cons, List.countP_nil]; split <;> omega
  refine ok.close (p := y) (q := a.head) (c := 𝓖.flats [a]) p q flats ?_ mem ?_
  · have := Ok.flats_append (𝓖 := 𝓖) l (a :: m)
    have := Ok.flats_cons (𝓖 := 𝓖) a m
    rw [k.need, e]; omega
  · rw [tail, need_self, need_self]; omega

end Grid

namespace Told
variable {𝓖 : Grid} {T : Told} {edge : Nat → Option Nat} {on : Nat → List Nat} {lam : Nat → Rat} {sib : Nat → List Nat} {μ π : Nat → Rat}
  {lev : Nat → Nat} {E : (Choice → Rat) → Rat} {Λ : Lanes} {𝓟 : Grid.Fares} {σ : Type}

/-- The marks that have to stay away beside a walk, and the edges on which they are. -/
theorem quiet_marks (𝓛 : Sited 𝓖 T edge lev μ) (unit : ∀ i, 0 ≤ 1 - μ i) {z s : Nat}
    {w : List Step} (go : T.Goes z s w) : 0 ≤ calms w ∧ ∃ B Q : List Nat, (T.plan μ).Quiet 𝓖 B s (w.map (Step.leg μ)) ∧
      (∀ e ∈ B, ∀ i, edge i = some e → i ∈ Q) ∧ (∀ r ∈ w, ∀ i ∈ r.near, i ∈ Q) ∧ calms w ≤ wgt (fun i => 1 - μ i) Q := by
  induction w generalizing s with
  | nil => exact ⟨by decide, [], [], trivial, by simp, by simp, Rat.le_refl⟩
  | cons r w ih =>
    obtain ⟨c0, B, Q, quiet, marks, near, le⟩ := ih go.2
    obtain ⟨c0', b, q, quiet', marks', near', le'⟩ := 𝓛.quiet s r go.1
    refine ⟨Rat.mul_nonneg c0' c0, b ++ B, q ++ Q, ⟨fun a ha f => List.mem_append_left _ (quiet' a ha f), ?_⟩, fun e he i ei => ?_, ?_, ?_⟩
    · exact Plan.Quiet.mono (fun i hi => List.mem_append_right _ hi) quiet
    · rcases List.mem_append.1 he with h | h
      · exact List.mem_append_left _ (marks' e h i ei)
      · exact List.mem_append_right _ (marks e h i ei)
    · intro r' hr' i hi
      rcases List.mem_cons.1 hr' with rfl | hr'
      · exact List.mem_append_left _ (near' i hi)
      · exact List.mem_append_right _ (near r' hr' i hi)
    · rw [wgt_append]
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right le' c0) (Rat.mul_le_mul_of_nonneg_left le (wgt_nonneg unit q))

/-- The edges of a walk are among those that stay quiet for one of its gaps. -/
theorem edges_quiet (ok : 𝓖.Ok) {D : Plan} (doors : ∀ s, 𝓖.DoorOk D (D s)) {B : List Nat} {z s : Nat} {w : List Leg} (go : D.Goes z s w)
    (quiet : D.Quiet 𝓖 B s w) : ∀ a ∈ w.flatMap Leg.arcs, a.edge ∈ B := by
  induction w generalizing s with
  | nil => simp
  | cons r w ih =>
    intro a ha
    rcases List.mem_append.1 (List.flatMap_cons ▸ ha) with h | h
    · have k := (doors s).runs r go.1
      refine quiet.1 a ?_ (Grid.own_near ok k h)
      obtain ⟨l, m, e⟩ := List.append_of_mem h
      have path := k.path
      rw [e] at path
      exact (Grid.Ok.path_append.1 path).choose_spec.2.1
    · exact ih go.2 quiet.2 a h

/-- **When a pattern fits to a walk**: the marks of the part occur, and near the gaps there are no others without an edge. -/
theorem fits {y : Choice} {z s : Nat} {w : List Step} (go : T.Goes z s w)
    (near : ∀ r ∈ w, ∀ i ∈ r.near, y i = true → i ∈ r.others) :
    ((∀ i ∈ marksOwn w, y i = true) → FitsOwn y (edgesOf (Plan.own (w.map (Step.leg μ)))) w) ∧
      ((∀ i ∈ marksOther w, y i = true) → FitsOther y (edgesOf (Plan.other (w.map (Step.leg μ)))) w) := by
  induction w generalizing s with
  | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | cons r w ih =>
    obtain ⟨own, other⟩ := ih go.2 fun r' h => near r' (List.mem_cons_of_mem _ h)
    rw [marksOwn, marksOther, List.map_cons, Plan.own, Plan.other]
    refine ⟨fun h => ⟨⟨?_, fun i hi => h i (List.mem_append_left _ hi)⟩, ?_⟩, fun h => ⟨⟨fun i hi => h i (List.mem_append_left _ hi),
      near r (by simp)⟩, own fun i hi => h i (List.mem_append_right _ hi)⟩⟩
    · show edgesOf r.arcs = List.take _ (edgesOf (r.arcs ++ _))
      rw [Plan.edgesOf_append, List.take_left' (by simp)]
    · show FitsOther y (List.drop _ (edgesOf (r.arcs ++ _))) w
      rw [Plan.edgesOf_append, List.drop_left' (by simp)]
      exact other fun i hi => h i (List.mem_append_right _ hi)

/-- What the numbers of the runs have to satisfy. -/
structure Weights (𝓖 : Grid) (T : Told) (edge : Nat → Option Nat) (on : Nat → List Nat) (lam : Nat → Rat) (sib : Nat → List Nat)
    (lev : Nat → Nat) (μ π : Nat → Rat) (Λ : Lanes) : Prop where
  lanes : Λ.Ok
  marking : Marking edge on μ π
  shared : Shared 𝓖 T edge lam sib
  sited : Sited 𝓖 T edge lev μ
  weighed : ∀ s, ∀ r ∈ (T s).steps, Plan.Weighed Λ (r.leg μ)

/-- The two parts of a walk, as patterns of marks. -/
def swap (𝓖 : Grid) (edge : Nat → Option Nat) (μ : Nat → Rat) (N : List Nat) (w : List Step) : Swap :=
  ⟨marksOwn w, marksOther w, shareOwn w, shareOther w, 𝓖.rule.Calm edge (Plan.own (w.map (Step.leg μ)))
    (Plan.other (w.map (Step.leg μ))) (marksOwn w) (marksOther w) N⟩

theorem shares_nonneg (𝓢 : Shared 𝓖 T edge lam sib) {z s : Nat} {w : List Step} (go : T.Goes z s w) :
    0 ≤ shareOwn w ∧ 0 ≤ shareOther w := by
  induction w generalizing s with
  | nil => exact ⟨(by decide : (0 : Rat) ≤ 1), (by decide : (0 : Rat) ≤ 1)⟩
  | cons r w ih =>
    obtain ⟨a, b⟩ := ih go.2
    obtain ⟨c, d⟩ := 𝓢.nonneg s r go.1
    exact ⟨Rat.mul_nonneg c b, Rat.mul_nonneg d a⟩

/-- What a walk needs from the marks `N` beside it. -/
structure Beside (𝓖 : Grid) (T : Told) (edge : Nat → Option Nat) (μ : Nat → Rat) (Λ : Lanes) (𝓜 : Meter σ) (E : (Choice → Rat) → Rat)
    (s : Nat) (w : List Step) (N : List Nat) : Prop where
  nodup : N.Nodup
  out : ∀ i ∈ marksOwn w ++ marksOther w, i ∉ N
  edges : ∀ e ∈ edgesOf (Plan.own (w.map (Step.leg μ))) ++ edgesOf (Plan.other (w.map (Step.leg μ))), ∀ i, edge i = some e →
    i ∈ N ∨ i ∈ marksOwn w ++ marksOther w
  near : ∀ r ∈ w, ∀ i ∈ r.near, i ∈ N ∨ i ∈ r.others
  below : Plan.lane Λ (w.map (Step.leg μ)) 0 * (1 - 𝓖.toll (T.plan μ) 𝓜 s (w.map (Step.leg μ))) ≤
    min (shareOwn w * Swap.chance μ (marksOwn w) (marksOther w)) (shareOther w * Swap.chance μ (marksOther w) (marksOwn w)) *
      E fun y => ind ((swap 𝓖 edge μ N w).calm y)

/-- **What one walk gives.** -/
theorem Weights.walk (𝓦 : Weights 𝓖 T edge on lam sib lev μ π Λ) (law : Product E μ) (ok : 𝓟.Ok 𝓖 π)
    (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s)) {s : Nat} (near : (T s).place = 𝓖.near) (free : (T s).held = none) {w : List Step}
    (go : T.Goes 𝓖.far s w) : ∃ N, Beside 𝓖 T edge μ Λ (𝓟.meter 𝓖 π) E s w N := by
  have legs := goes_leg (μ := μ) go
  have part (i : Nat) : 0 ≤ 1 - μ i ∧ 1 - μ i ≤ 1 := by have := law.prob_le_one i; have := law.prob_nonneg i; grind
  obtain ⟨calm0, B, Q, quiet, marks, lone, calm⟩ := quiet_marks 𝓦.sited (fun i => (part i).1) go
  obtain ⟨own, other⟩ := marks_edges doors 𝓦.shared 𝓦.sited go
  rw [free, Option.toList_none, List.nil_append] at own
  have nodup := marks_nodup doors 𝓦.shared 𝓦.sited ok.grid go free
  have alone := (lone_marks doors 𝓦.shared 𝓦.sited ok.grid go).2.2
  have edges : ∀ e ∈ edgesOf (Plan.own (w.map (Step.leg μ))) ++ edgesOf (Plan.other (w.map (Step.leg μ))), e ∈ B := fun e he => by
    rw [← Plan.edgesOf_append] at he
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 he
    exact edges_quiet ok.grid doors legs quiet a ((Grid.Ok.parts_perm _).mem_iff.1 ha)
  have inQ : ∀ i ∈ marksOwn w ++ marksOther w, i ∈ Q := fun i hi => by
    cases e : edge i with
    | some x =>
      refine marks x (edges x ?_) i e
      rw [← own, ← other, ← List.filterMap_append]; exact List.mem_filterMap.2 ⟨i, hi, e⟩
    | none =>
      obtain ⟨r, hr, h⟩ := List.mem_flatMap.1 ((marks_perm w).mem_iff.1 hi)
      obtain ⟨s', hs⟩ := steps_of go r hr
      rcases List.mem_append.1 h with h | h
      · have := List.mem_map_of_mem (f := edge) h
        rw [𝓦.shared.marks s' r hs, e] at this
        obtain ⟨a, _, h⟩ := List.mem_map.1 this
        simp at h
      · exact lone r hr i (𝓦.sited.lone s' r hs i h e)
  let N := Q.eraseDups.filter fun i => decide (i ∉ marksOwn w ++ marksOther w)
  have inN {i : Nat} (h : i ∈ Q) : i ∈ N ∨ i ∈ marksOwn w ++ marksOther w := by
    by_cases c : i ∈ marksOwn w ++ marksOther w
    · exact Or.inr c
    · exact Or.inl (List.mem_filter.2 ⟨List.mem_eraseDups.2 h, decide_eq_true c⟩)
  have nodupN : N.Nodup := (nodup_eraseDups Q).filter _
  have out : ∀ i ∈ marksOwn w ++ marksOther w, i ∉ N := fun i hi h => of_decide_eq_true (List.mem_filter.1 h).2 hi
  have beside : ∀ e ∈ edgesOf (Plan.own (w.map (Step.leg μ))) ++ edgesOf (Plan.other (w.map (Step.leg μ))), ∀ i, edge i = some e →
      i ∈ N ∨ i ∈ marksOwn w ++ marksOther w := fun e he i ei => inN (marks e (edges e he) i ei)
  refine ⟨N, nodupN, out, beside, fun r hr i hi =>
    (inN (lone r hr i hi)).imp id fun h => (alone r hr i hi).2 ((marks_perm w).mem_iff.1 h), ?_⟩
  -- the probability that both parts are readings
  obtain ⟨⟨tight, tight'⟩, x, x', toll, cost, cost'⟩ := Grid.parts_cost ok doors near legs quiet
  obtain ⟨seq, seq', _⟩ := ok.grid.parts_seq doors legs
  have both := Rule.calm_marks law 𝓦.marking ok.grid.sound tight tight' seq seq' (F := marksOwn w) (A := marksOther w) (N := N) (B := B)
    (fun i hi e ei => own ▸ List.mem_filterMap.2 ⟨i, hi, ei⟩) (fun i hi e ei => other ▸ List.mem_filterMap.2 ⟨i, hi, ei⟩)
    (fun e he i ei => by
      have h := inN (marks e ((List.mem_append.1 he).elim (edges e) id) i ei)
      simpa only [List.mem_append] using h) nodupN cost cost'
  rw [toll] at both
  change _ ≤ E fun y => ind ((swap 𝓖 edge μ N w).calm y) at both
  generalize 𝓖.toll (T.plan μ) (𝓟.meter 𝓖 π) s (w.map (Step.leg μ)) = t at *
  -- the lane is below both products
  obtain ⟨lane0, laneG, laneO, _⟩ := Plan.lane_le 𝓦.lanes (w := w.map (Step.leg μ)) (fun r hr => by
    obtain ⟨r, h, rfl⟩ := List.mem_map.1 hr
    obtain ⟨s', hs⟩ := steps_of go r h
    exact 𝓦.weighed s' r hs) 0
  have one : Λ.pow 0 = 1 := by
    have := 𝓦.lanes.add 0 0
    have := 𝓦.lanes.pos 0
    rw [Int.add_zero] at *
    have : Λ.pow 0 * (Λ.pow 0 - 1) = 0 := by grind
    rcases Rat.mul_eq_zero.1 this with h | h <;> grind
  rw [one, Rat.one_mul, (sides_eq w).2] at laneG
  rw [show -(0 : Int) = 0 from rfl, one, Rat.one_mul, (sides_eq w).1] at laneO
  obtain ⟨s1, s2⟩ := shares_nonneg 𝓦.shared go
  have split {A : List Nat} (hA : A.Nodup) (sub : ∀ i ∈ A, i ∈ marksOwn w ++ marksOther w) :
      calms w ≤ wgt (fun i => 1 - μ i) A * wgt (fun i => 1 - μ i) N := by
    rw [← wgt_append]
    refine Rat.le_trans calm (wgt_sub part ?_ fun i hi => ?_)
    · exact List.nodup_append.2 ⟨hA, nodupN, fun i hi j hj e => out i (sub i hi) (e ▸ hj)⟩
    · rcases List.mem_append.1 hi with h | h
      · exact inQ i (sub i h)
      · exact List.mem_eraseDups.1 (List.mem_filter.1 h).1
  obtain ⟨nodupF, nodupA, _⟩ := List.nodup_append.1 nodup
  have pos (F : List Nat) := wgt_nonneg law.prob_nonneg F
  have pos' (F : List Nat) := wgt_nonneg (fun i => (part i).1) F
  have l1 := Rat.le_trans laneO
    (Rat.mul_le_mul_of_nonneg_left (split nodupA fun i h => List.mem_append_right _ h) (Rat.mul_nonneg s1 (pos _)))
  have l2 := Rat.le_trans laneG
    (Rat.mul_le_mul_of_nonneg_left (split nodupF fun i h => List.mem_append_left _ h) (Rat.mul_nonneg s2 (pos _)))
  have m1 := Rat.mul_nonneg s1 (Rat.mul_nonneg (pos (marksOwn w)) (pos' (marksOther w)))
  have m2 := Rat.mul_nonneg s2 (Rat.mul_nonneg (pos (marksOther w)) (pos' (marksOwn w)))
  rw [show ∀ a b c d : Rat, a * b * (c * d) = a * (b * c) * d by intros; grind] at l1 l2
  change _ ≤ shareOwn w * Swap.chance μ (marksOwn w) (marksOther w) * _ at l1
  change _ ≤ shareOther w * Swap.chance μ (marksOther w) (marksOwn w) * _ at l2
  change 0 ≤ shareOwn w * Swap.chance μ (marksOwn w) (marksOther w) at m1
  change 0 ≤ shareOther w * Swap.chance μ (marksOther w) (marksOwn w) at m2
  generalize shareOwn w * Swap.chance μ (marksOwn w) (marksOther w) = a at *
  generalize shareOther w * Swap.chance μ (marksOther w) (marksOwn w) = b at *
  have least : 0 ≤ min a b ∧ Plan.lane Λ (w.map (Step.leg μ)) 0 ≤ min a b * wgt (fun i => 1 - μ i) N := by
    rw [show min a b = if a ≤ b then a else b from rfl]
    split
    · exact ⟨m1, l1⟩
    · exact ⟨m2, l2⟩
  by_cases c : t ≤ 1
  · refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left both least.1)
    have := Rat.mul_le_mul_of_nonneg_right least.2 (show 0 ≤ 1 - t by grind)
    grind
  · -- the price is too high for this walk to give anything
    have e : 0 ≤ E fun y => ind ((swap 𝓖 edge μ N w).calm y) := law.nonneg fun y => ind_nonneg _
    have := Rat.mul_nonneg least.1 e
    have := Rat.mul_nonneg lane0 (show 0 ≤ t - 1 by grind)
    grind

private theorem sum_le {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind

private theorem mark_unique {F : List Nat} (h : (F.filterMap edge).Nodup) {i j e : Nat} (hi : i ∈ F) (hj : j ∈ F) (ei : edge i = some e)
    (ej : edge j = some e) : i = j := by
  induction F with
  | nil => simp at hi
  | cons a F ih =>
    have on {k : Nat} (hk : k ∈ F) (ek : edge k = some e) : e ∈ F.filterMap edge := List.mem_filterMap.2 ⟨k, hk, ek⟩
    have tail : (F.filterMap edge).Nodup := by
      rw [List.filterMap_cons] at h
      split at h
      · exact h
      · exact (List.nodup_cons.1 h).2
    rcases List.mem_cons.1 hi with e | hi' <;> rcases List.mem_cons.1 hj with e' | hj'
    · rw [e, e']
    · subst e; rw [List.filterMap_cons, ei] at h; exact absurd (on hj' ej) (List.nodup_cons.1 h).1
    · subst e'; rw [List.filterMap_cons, ej] at h; exact absurd (on hi' ei) (List.nodup_cons.1 h).1
    · exact ih tail hi' hj'

/-- A pattern that is one of the two of a walk shows the part and its marks. -/
theorem Beside.shows (𝓢 : Shared 𝓖 T edge lam sib) (𝓛 : Sited 𝓖 T edge lev μ) (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s))
    {𝓜 : Meter σ} {s : Nat} {w : List Step} {N : List Nat} (b : Beside 𝓖 T edge μ Λ 𝓜 E s w N) (free : (T s).held = none)
    (go : T.Goes 𝓖.far s w) {y : Choice} :
    ((swap 𝓖 edge μ N w).One y → 𝓖.rule.Best (Plan.own (w.map (Step.leg μ))) (sight edge y) ∧
      (∀ a ∈ Plan.own (w.map (Step.leg μ)), sight edge y a.edge = true) ∧ Single edge y (edgesOf (Plan.own (w.map (Step.leg μ)))) ∧
      FitsOwn y (edgesOf (Plan.own (w.map (Step.leg μ)))) w) ∧
    ((swap 𝓖 edge μ N w).Two y → 𝓖.rule.Best (Plan.other (w.map (Step.leg μ))) (sight edge y) ∧
      (∀ a ∈ Plan.other (w.map (Step.leg μ)), sight edge y a.edge = true) ∧ Single edge y (edgesOf (Plan.other (w.map (Step.leg μ)))) ∧
      FitsOther y (edgesOf (Plan.other (w.map (Step.leg μ)))) w) := by
  obtain ⟨own, other⟩ := marks_edges doors 𝓢 𝓛 go
  rw [free, Option.toList_none, List.nil_append] at own
  have nodup := (ok.parts_seq doors (goes_leg (μ := μ) go)).2.2
  obtain ⟨n1, n2, _⟩ := List.nodup_append.1 nodup
  have part {F A : List Nat} {P : List Arc} (name : F.filterMap edge = edgesOf P) (n : (edgesOf P).Nodup) (hF : ∀ i ∈ F, y i = true)
      (hA : ∀ i ∈ A, y i = false) (hN : ∀ i ∈ N, y i = false)
      (all : ∀ e ∈ edgesOf P, ∀ i, edge i = some e → i ∈ N ∨ i ∈ F ∨ i ∈ A) :
      (∀ a ∈ P, sight edge y a.edge = true) ∧ Single edge y (edgesOf P) := by
    refine ⟨fun a ha => ?_, fun e he i j ei ej yi yj => ?_⟩
    · have : a.edge ∈ F.filterMap edge := name ▸ List.mem_map_of_mem ha
      obtain ⟨i, hi, e⟩ := List.mem_filterMap.1 this
      exact sight_iff.2 ⟨i, e, hF i hi⟩
    · have inF {k : Nat} (ek : edge k = some e) (yk : y k = true) : k ∈ F := by
        rcases all e he k ek with h | h | h
        · rw [hN k h] at yk; exact absurd yk (by decide)
        · exact h
        · rw [hA k h] at yk; exact absurd yk (by decide)
      exact mark_unique (name ▸ n) (inF ei yi) (inF ej yj) ei ej
  have near (hN : ∀ i ∈ N, y i = false) : ∀ r ∈ w, ∀ i ∈ r.near, y i = true → i ∈ r.others := fun r hr i hi yi =>
    (b.near r hr i hi).resolve_left fun h => by rw [hN i h] at yi; exact absurd yi (by decide)
  constructor
  · intro ⟨hF, hA, ⟨best, _⟩, hN⟩
    change ∀ i ∈ marksOwn w, _ at hF
    change ∀ i ∈ marksOther w, _ at hA
    obtain ⟨on, single⟩ := part own n1 hF hA hN fun e he i ei => by
      simpa only [List.mem_append] using b.edges e (List.mem_append_left _ he) i ei
    change 𝓖.rule.Best _ (sight edge (Swap.fill (marksOwn w) (marksOther w) y)) at best
    rw [Swap.fill_self hF hA] at best
    exact ⟨best, on, single, (fits go (near hN)).1 hF⟩
  · intro ⟨hA, hF, ⟨_, best⟩, hN⟩
    change ∀ i ∈ marksOwn w, _ at hF
    change ∀ i ∈ marksOther w, _ at hA
    obtain ⟨on, single⟩ := part other n2 hA hF hN fun e he i ei => by
      simpa only [List.mem_append, or_comm] using b.edges e (List.mem_append_right _ he) i ei
    change 𝓖.rule.Best _ (sight edge (Swap.fill (marksOther w) (marksOwn w) y)) at best
    rw [Swap.fill_self hA hF] at best
    exact ⟨best, on, single, (fits go (near hN)).2 hA⟩

/-- **The lower end for every decoder.**  `wrong` is the set of patterns of marks for which a decoder errs, and it errs on one of the
two patterns of each walk. -/
theorem Weights.floor (𝓦 : Weights 𝓖 T edge on lam sib lev μ π Λ) (law : Product E μ) (ok : 𝓟.Ok 𝓖 π)
    (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s)) {s : Nat} (near : (T s).place = 𝓖.near) (free : (T s).held = none) (self : s ∈ sib s)
    {wrong : Choice → Prop} (errs : ∀ w, T.Goes 𝓖.far s w → ∀ y, wrong (Swap.fill (marksOwn w) (marksOther w) y) ∨
      wrong (Swap.fill (marksOther w) (marksOwn w) y)) (n : Nat) :
    rsum (T.walks 𝓖.far n s) (fun w => Plan.lane Λ (w.map (Step.leg μ)) 0 * (1 - 𝓖.toll (T.plan μ) (𝓟.meter 𝓖 π) s (w.map (Step.leg μ))))
      ≤ E fun y => ind (wrong y) := by
  obtain ⟨N, beside⟩ := Classical.skolem.1 fun w => Classical.skolem.1 fun go : T.Goes 𝓖.far s w => 𝓦.walk law ok doors near free go
  let W := T.walks 𝓖.far n s
  have go {w : List Step} (h : w ∈ W) : T.Goes 𝓖.far s w := walks_go h
  let quiet (w : List Step) : List Nat := open Classical in if h : T.Goes 𝓖.far s w then N w h else []
  have beside {w : List Step} (h : w ∈ W) : Beside 𝓖 T edge μ Λ (𝓟.meter 𝓖 π) E s w (quiet w) := by
    simp only [quiet, dif_pos (go h)]; exact beside w (go h)
  let m (w : List Step) := min (shareOwn w * Swap.chance μ (marksOwn w) (marksOther w))
    (shareOther w * Swap.chance μ (marksOther w) (marksOwn w))
  let one (w : List Step) : Swap := swap 𝓖 edge μ (quiet w) w
  let two (w : List Step) : Swap := ⟨marksOther w, marksOwn w, shareOther w, shareOwn w, (one w).calm⟩
  have facts {w : List Step} (h : w ∈ W) : (one w).Ok μ wrong (m w) ∧ (two w).Ok μ wrong (m w) := by
    have g := go h
    have nodup := marks_nodup doors 𝓦.shared 𝓦.sited ok.grid g free
    obtain ⟨s1, s2⟩ := shares_nonneg 𝓦.shared g
    have chance (F A : List Nat) : 0 ≤ Swap.chance μ F A :=
      Rat.mul_nonneg (wgt_nonneg law.prob_nonneg F) (wgt_nonneg (fun i => by have := law.prob_le_one i; grind) A)
    have a := Rat.mul_nonneg s1 (chance (marksOwn w) (marksOther w))
    have b := Rat.mul_nonneg s2 (chance (marksOther w) (marksOwn w))
    have least {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ min a b ∧ min a b ≤ a ∧ min a b ≤ b := by
      rw [show min a b = if a ≤ b then a else b from rfl]
      split <;> refine ⟨?_, ?_, ?_⟩ <;> grind
    obtain ⟨l0, l1, l2⟩ := least a b
    have still : ∀ i ∈ marksOwn w ++ marksOther w, ∀ y b, (one w).calm (put y i b) = (one w).calm y := fun i hi y b =>
      Rule.Calm.put hi ((beside h).out i hi) y b
    exact ⟨⟨nodup, still, errs w g, l0, l1, l2⟩, ⟨List.perm_append_comm.nodup_iff.1 nodup,
      fun i hi => still i (List.perm_append_comm.mem_iff.1 hi), fun y => (errs w g y).symm, l0, l2, l1⟩⟩
  -- a pattern shows its reading, so its shares are those of the walks with this reading
  have sums (y : Choice) :
      rsum W (fun w => shareOwn w * ind ((one w).One y)) + rsum W (fun w => shareOther w * ind ((one w).Two y)) ≤ 1 := by
    have shows {w : List Step} (h : w ∈ W) := (beside h).shows 𝓦.shared 𝓦.sited ok.grid doors free (go h) (y := y)
    have seqs {w : List Step} (h : w ∈ W) := ok.grid.parts_seq doors (goes_leg (μ := μ) (go h))
    have bound {P : List Arc} (best : 𝓖.rule.Best P (sight edge y)) (seq : 𝓖.rule.Seq P) (on : ∀ a ∈ P, sight edge y a.edge = true)
        (single : Single edge y (edgesOf P)) :
        rsum W (fun w => shareOwn w * ind ((one w).One y)) + rsum W (fun w => shareOther w * ind ((one w).Two y)) ≤ 1 := by
      refine Rat.le_trans (sum_le (rsum_le fun w hw => ?_) (rsum_le fun w hw => ?_)) (once ok.grid doors 𝓦.shared y near self n single)
      · refine Rat.mul_le_mul_of_nonneg_left (ind_mono fun o => ?_) (shares_nonneg 𝓦.shared (go hw)).1
        obtain ⟨b, o, _, f⟩ := (shows hw).1 o
        rwa [show edgesOf P = _ from best.unique b seq (seqs hw).1 on o]
      · refine Rat.mul_le_mul_of_nonneg_left (ind_mono fun o => ?_) (shares_nonneg 𝓦.shared (go hw)).2
        obtain ⟨b, o, _, f⟩ := (shows hw).2 o
        rwa [show edgesOf P = _ from best.unique b seq (seqs hw).2.1 on o]
    by_cases some : ∃ w ∈ W, (one w).One y ∨ (one w).Two y
    · obtain ⟨w, hw, o | o⟩ := some
      · obtain ⟨b, o, single, _⟩ := (shows hw).1 o
        exact bound b (seqs hw).1 o single
      · obtain ⟨b, o, single, _⟩ := (shows hw).2 o
        exact bound b (seqs hw).2.1 o single
    · rw [rsum_congr (g := fun _ => 0) fun w hw => by rw [ind_false fun o => some ⟨w, hw, Or.inl o⟩, Rat.mul_zero],
        rsum_zero, rsum_congr (g := fun _ => 0) fun w hw => by rw [ind_false fun o => some ⟨w, hw, Or.inr o⟩, Rat.mul_zero], rsum_zero]
      rw [Rat.add_zero]; decide
  have key := law.floor_swaps (wrong := wrong) (ws := W.map (fun w => (one w, m w)) ++ W.map fun w => (two w, m w)) (fun x hx => by
    rcases List.mem_append.1 hx with h | h <;> obtain ⟨w, hw, rfl⟩ := List.mem_map.1 h
    · exact (facts hw).1
    · exact (facts hw).2) (fun y => by rw [rsum_append, rsum_map, rsum_map]; exact sums y)
    (fun y => by rw [rsum_append, rsum_map, rsum_map, Rat.add_comm]; exact sums y)
  rw [rsum_append, rsum_map, rsum_map] at key
  have each := rsum_le fun w (hw : w ∈ W) => (beside hw).below
  change _ ≤ rsum W fun w => m w * E fun y => ind ((one w).calm y) at each
  change rsum W (fun w => m w * E fun y => ind ((one w).calm y)) + rsum W (fun w => m w * E fun y => ind ((one w).calm y)) ≤ _ at key
  change rsum W _ ≤ _
  grind

end Told
end LerProof
