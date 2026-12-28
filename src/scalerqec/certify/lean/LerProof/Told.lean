import LerProof.Masses
/-!
# Walks for every decoder

A fault is seen by detectors of the strip and by others.  A *mark* is a fault with an edge of the strip, or none, and with the
symptom that the other detectors see, its *event*.  Two patterns of marks look the same outside of the strip if each event occurs
in both of them equally often.  So the two parts of a walk need not have marks without an event: the mark `(e, o)` of one part has
a *partner* with the same event `o` in the other one.  This is the next or the last mark of the walk, or a mark without an edge.

A run (`Step`) belongs to one part and has `marks`; the marks of the other part that go with them are `others`.  If the last mark
of the run has its partner in the next run, the door behind it is `held`: the next run has to start with this edge.

For a pattern with a given reading, the walks of which it is one part take shares of it (`Told.shareOwn`, `Told.shareOther`).
`Told.once` says that these shares add up to at most 1.  The reason is that the pattern shows what a run may be:

* The marks of a run of its own part are known, and the partner of the last one is chosen with shares (`Shared.split`).
* A gap before a mark whose partner is in the gap is filled by runs that end with a partner; the share `lam` is for these
  (`Shared.linked`).
* Other gaps are filled by runs without events, or by runs that need a certain mark without an edge.  A run is only used if no
  other mark without an edge that is `near` its gap occurs, so the pattern decides which runs these are (`Shared.plain`).
-/
namespace LerProof
open DecoderProof

/-- A run with its marks. -/
structure Step where
  arcs : List Arc
  next : Nat
  /-- The marks of the arcs; if the door asks for the first arc, its mark is one of the `others` of the run before. -/
  marks : List Nat
  /-- The marks of the other part that are partners of these. -/
  others : List Nat
  /-- The marks without an edge that must not occur, if they are none of the `others`. -/
  near : List Nat
  /-- The share that the run takes of the patterns of its own part, and of those of the other one, for which it fills a gap. -/
  own : Rat
  gap : Rat
  /-- At most the probability that all marks beside the run stay away. -/
  calm : Rat
  shift : Int
  lo : Rat
  hi : Rat

/-- A door of these walks. -/
structure Gate where
  place : Nat
  back : Nat
  ahead : Nat
  hold : Nat
  /-- The edge with which the next run has to start. -/
  held : Option Nat
  steps : List Step

abbrev Told := Nat → Gate

/-- The run without its marks. -/
def Step.leg (μ : Nat → Rat) (r : Step) : Leg :=
  ⟨r.arcs, r.next, (r.gap * wgt μ r.others * r.calm)⁻¹, (r.own * wgt μ r.marks * r.calm)⁻¹, 1, r.shift, r.lo, r.hi⟩

namespace Told
variable (T : Told)

def plan (μ : Nat → Rat) : Plan := fun s =>
  ⟨(T s).place, (T s).back, (T s).ahead, (T s).hold, (T s).steps.map (Step.leg μ)⟩

/-- The runs `w` lead from the door `s` to the place `z`. -/
def Goes (z : Nat) : Nat → List Step → Prop
  | s, [] => (T s).place = z
  | s, r :: w => r ∈ (T s).steps ∧ Goes z r.next w

/-- The walks with at most `n` runs from the door `s` to the place `z`. -/
def walks (z : Nat) : Nat → Nat → List (List Step)
  | 0, s => if (T s).place = z then [[]] else []
  | n + 1, s => (if (T s).place = z then [[]] else []) ++ (T s).steps.flatMap fun r => (walks z n r.next).map (r :: ·)

mutual
/-- The share of a walk for the part of its first run. -/
def shareOwn : List Step → Rat
  | [] => 1
  | r :: w => r.own * shareOther w
/-- The share of a walk for the other part. -/
def shareOther : List Step → Rat
  | [] => 1
  | r :: w => r.gap * shareOwn w
end

mutual
/-- The marks of the part of the first run. -/
def marksOwn : List Step → List Nat
  | [] => []
  | r :: w => r.marks ++ marksOther w
/-- The marks of the other part. -/
def marksOther : List Step → List Nat
  | [] => []
  | r :: w => r.others ++ marksOwn w
end

/-- The run has the first ones of the edges `es`, and its marks occur. -/
def Takes (y : Choice) (es : List Nat) (r : Step) : Prop := edgesOf r.arcs = es.take r.arcs.length ∧ ∀ i ∈ r.marks, y i = true

/-- The partners of the marks of the run occur, and no other mark near the gap. -/
def Asks (y : Choice) (r : Step) : Prop := (∀ i ∈ r.others, y i = true) ∧ ∀ i ∈ r.near, y i = true → i ∈ r.others

mutual
/-- The part of the first run has the edges `es`, and the pattern `y` fits to it. -/
def FitsOwn (y : Choice) : List Nat → List Step → Prop
  | es, [] => es = []
  | es, r :: w => Takes y es r ∧ FitsOther y (es.drop r.arcs.length) w
/-- The other part has the edges `es`, and the pattern `y` fits to it. -/
def FitsOther (y : Choice) : List Nat → List Step → Prop
  | es, [] => es = []
  | es, r :: w => Asks y r ∧ FitsOwn y es w
end

variable {T}

theorem walks_go {z n s : Nat} {w : List Step} (h : w ∈ T.walks z n s) : T.Goes z s w := by
  have stopped {s : Nat} {w : List Step} (h : w ∈ if (T s).place = z then [[]] else []) : T.Goes z s w := by
    split at h
    · rw [List.mem_singleton.1 h]; assumption
    · simp at h
  induction n generalizing s w with
  | zero => exact stopped h
  | succ n ih =>
    rcases List.mem_append.1 h with h | h
    · exact stopped h
    · obtain ⟨r, hr, h⟩ := List.mem_flatMap.1 h
      obtain ⟨w', h', rfl⟩ := List.mem_map.1 h
      exact ⟨hr, ih h'⟩

/-- A sum over the walks, by the first run. -/
theorem rsum_walks (z n s : Nat) (f : List Step → Rat) : rsum (T.walks z (n + 1) s) f
    = ind ((T s).place = z) * f [] + rsum (T s).steps fun r => rsum (T.walks z n r.next) fun w => f (r :: w) := by
  rw [walks, rsum_append, rsum_flatMap]
  congr 1
  · by_cases h : (T s).place = z
    · rw [if_pos h, ind_true h, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]
    · rw [if_neg h, ind_false h, rsum_nil, Rat.zero_mul]
  · exact rsum_congr fun r _ => rsum_map _ _ _

variable (T) in
/-- The shares of the walks for which the part of the first run, or the other one, has the edges `es`. -/
noncomputable def sumOwn (z : Nat) (y : Choice) (n s : Nat) (es : List Nat) : Rat :=
  rsum (T.walks z n s) fun w => shareOwn w * ind (FitsOwn y es w)
variable (T) in
@[inherit_doc sumOwn] noncomputable def sumOther (z : Nat) (y : Choice) (n s : Nat) (es : List Nat) : Rat :=
  rsum (T.walks z n s) fun w => shareOther w * ind (FitsOther y es w)

theorem sumOwn_succ (z : Nat) (y : Choice) (n s : Nat) (es : List Nat) : T.sumOwn z y (n + 1) s es = ind ((T s).place = z ∧ es = []) +
    rsum (T s).steps fun r => ind (Takes y es r) * (r.own * T.sumOther z y n r.next (es.drop r.arcs.length)) := by
  rw [sumOwn, rsum_walks]
  congr 1
  · rw [shareOwn, Rat.one_mul, FitsOwn, Grid.ind_and]
  · refine rsum_congr fun r _ => ?_
    rw [sumOther, ← rsum_mul, ← rsum_mul]
    exact rsum_congr fun w _ => by rw [FitsOwn, Grid.ind_and, shareOwn]; grind

theorem sumOther_succ (z : Nat) (y : Choice) (n s : Nat) (es : List Nat) : T.sumOther z y (n + 1) s es = ind ((T s).place = z ∧ es = []) +
    rsum (T s).steps fun r => ind (Asks y r) * (r.gap * T.sumOwn z y n r.next es) := by
  rw [sumOther, rsum_walks]
  congr 1
  · rw [shareOther, Rat.one_mul, FitsOther, Grid.ind_and]
  · refine rsum_congr fun r _ => ?_
    rw [sumOwn, ← rsum_mul, ← rsum_mul]
    exact rsum_congr fun w _ => by rw [FitsOther, Grid.ind_and, shareOther]; grind

/-- The part of the shares of a run that is left if the partner of its first mark is not in the gap before it. -/
def rest (lam : Nat → Rat) (held : Option Nat) (ms : List Nat) : Rat :=
  if held = none then match ms with
    | [] => 1
    | m :: _ => 1 - lam m
  else 1

/-- What the shares have to satisfy.  `edge i` is the edge of the mark `i`, if it has one, and `sib t` are the doors that differ from
`t` only by the arc that leaves them. -/
structure Shared (𝓖 : Grid) (T : Told) (edge : Nat → Option Nat) (lam : Nat → Rat) (sib : Nat → List Nat) : Prop where
  nonneg : ∀ s, ∀ r ∈ (T s).steps, 0 ≤ r.own ∧ 0 ≤ r.gap
  unit : ∀ i, 0 ≤ lam i ∧ lam i ≤ 1
  marks : ∀ s, ∀ r ∈ (T s).steps, r.marks.map edge = (if (T s).held = none then r.arcs else r.arcs.tail).map fun a => some a.edge
  first : ∀ s e, (T s).held = some e → ∀ r ∈ (T s).steps, ∀ a, r.arcs.head? = some a → a.edge = e
  same : ∀ t, ∀ s ∈ sib t, (T s).place = (T t).place
  last : ∀ t, (T t).place = 𝓖.far → (sib t).length ≤ 1 ∧ (T t).held = none
  /-- The partner behind a run is chosen with shares. -/
  split : ∀ s p ms (V : Nat → Rat), (∀ t, 0 ≤ V t) → (∀ t, rsum (sib t) V ≤ 1) →
    rsum (T s).steps (fun r => if r.arcs = p ∧ r.marks = ms then r.own * V r.next else 0) ≤ rest lam (T s).held ms
  /-- The runs that end with a partner of the mark `m`. -/
  linked : ∀ t m, rsum (sib t) (fun s => rsum (T s).steps fun r =>
    if (T r.next).held ≠ none ∧ r.others = [m] then r.gap else 0) ≤ lam m
  link : ∀ s, ∀ r ∈ (T s).steps, ∀ e, (T r.next).held = some e → ∃ m, r.others = [m] ∧ edge m = some e
  /-- The other runs to an arc between `u` and `v`, with or without a certain mark without an edge. -/
  plain : ∀ t u v c, rsum (sib t) (fun s => rsum (T s).steps fun r => if (T r.next).held = none ∧
    ((T r.next).place = u ∧ (T r.next).ahead = v ∨ (T r.next).place = v ∧ (T r.next).ahead = u) ∧ r.others = c then r.gap else 0) ≤ 1
  few : ∀ s, ∀ r ∈ (T s).steps, r.others.length ≤ 1
  near : ∀ t, ∀ s ∈ sib t, ∀ s' ∈ sib t, ∀ r ∈ (T s).steps, ∀ r' ∈ (T s').steps, (T r.next).held = none → (T r'.next).held = none →
    ((T r.next).place = (T r'.next).place ∧ (T r.next).ahead = (T r'.next).ahead ∨
      (T r.next).place = (T r'.next).ahead ∧ (T r.next).ahead = (T r'.next).place) → ∀ i ∈ r.others, i ∈ r'.near

/-- Each edge of the list has at most one mark that occurs. -/
def Single (edge : Nat → Option Nat) (y : Choice) (es : List Nat) : Prop :=
  ∀ e ∈ es, ∀ i j, edge i = some e → edge j = some e → y i = true → y j = true → i = j

theorem Single.drop {edge : Nat → Option Nat} {y : Choice} {es : List Nat} (h : Single edge y es) (n : Nat) : Single edge y (es.drop n) :=
  fun e he => h e (List.mem_of_mem_drop he)

/-- The door is one where a part with the edges `es` may go on. -/
def Meets (𝓖 : Grid) (T : Told) (s : Nat) : List Nat → Prop
  | [] => (T s).place = 𝓖.far
  | i :: _ => (∃ b ∈ 𝓖.arcs, b.edge = i ∧ b.tail = (T s).place ∧ 𝓖.front' b = (T s).ahead) ∧ ∀ e, (T s).held = some e → e = i

end Told

namespace Grid
variable {𝓖 : Grid}

/-- **Behind an own arc that starts at a door there is no gap.**  A run from the door does not lead back to this arc. -/
theorem no_return (ok : 𝓖.Ok) {D : Plan} {s : Door} (doors : ∀ s, 𝓖.DoorOk D (D s)) {r : Leg} (k : 𝓖.LegOk s r.arcs (D r.next)) {b c : Arc}
    (hb : b ∈ 𝓖.arcs) (tail : b.tail = s.place) (hc : c ∈ 𝓖.arcs) (e : c.edge = b.edge) (at₁ : c.tail = (D r.next).place)
    (at₂ : 𝓖.front' c = (D r.next).ahead) : False := by
  have up := ok.path_up k.path
  have count := ups_flats (𝓖 := 𝓖) r.arcs
  have some := List.length_pos_iff.2 k.some
  have here : (D r.next).place ≠ s.place := fun h => by
    have need := k.need
    rw [h, need_self] at need
    rw [h] at up; omega
  rcases ok.sound.same b hb c hc e.symm with h | h
  · exact here (by rw [← at₁, h, tail])
  · have flat : 𝓖.rises b = false := ok.turn hb (h ▸ hc)
    have flat' : 𝓖.rises c = false := by rw [h, rises_turn]; exact flat
    have turn : c.head = b.tail := by rw [h]; rfl
    rw [front', flat', if_neg (by decide), turn, tail] at at₂
    rcases (doors r.next).calm with q | q
    · exact here (q ▸ at₂.symm)
    · rcases k.hold with ⟨f, _⟩ | ⟨_, _, two⟩
      · have lev : 𝓖.level c.tail = 𝓖.level s.place := by
          rcases ok.levels hc with ⟨r', _⟩ | ⟨_, l⟩
          · rw [flat'] at r'; exact absurd r' (by decide)
          · rw [← l, turn, tail]
        rw [← at₁, lev] at up; omega
      · omega

end Grid

namespace Told
variable {𝓖 : Grid} {T : Told} {edge : Nat → Option Nat} {lam : Nat → Rat} {sib : Nat → List Nat} {μ : Nat → Rat}

section
variable (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s)) (𝓢 : Shared 𝓖 T edge lam sib) (y : Choice)

section
include doors
/-- A run is one of the plan. -/
theorem leg_ok {s : Nat} {r : Step} (hr : r ∈ (T s).steps) : 𝓖.LegOk (T.plan μ s) r.arcs (T.plan μ r.next) :=
  (doors s).runs (r.leg μ) (List.mem_map_of_mem hr)

include ok in
theorem no_steps {s : Nat} (f : (T s).place = 𝓖.far) : (T s).steps = [] := by
  refine List.eq_nil_iff_forall_not_mem.2 fun r hr => ?_
  have h := leg_ok doors hr
  exact h.some ((ok.path_ends h.path).2 f).1

end

include 𝓢 in
theorem sum_nonneg (z n s : Nat) (es : List Nat) : 0 ≤ T.sumOwn z y n s es ∧ 0 ≤ T.sumOther z y n s es := by
  induction n generalizing s es with
  | zero =>
    simp only [sumOther, sumOwn, walks]
    split <;> simp [shareOther, shareOwn, Rat.one_mul, Rat.add_zero, ind_nonneg]
  | succ n ih =>
    have stop := ind_nonneg ((T s).place = z ∧ es = [])
    refine ⟨?_, ?_⟩
    · rw [sumOwn_succ]
      exact Rat.add_nonneg stop (rsum_nonneg fun r hr =>
        Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg (𝓢.nonneg s r hr).1 (ih _ _).2))
    · rw [sumOther_succ]
      exact Rat.add_nonneg stop (rsum_nonneg fun r hr =>
        Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg (𝓢.nonneg s r hr).2 (ih _ _).1))

include 𝓢 in
theorem rest_le (held : Option Nat) (ms : List Nat) : 0 ≤ rest lam held ms ∧ rest lam held ms ≤ 1 := by
  unfold rest
  split
  · split
    · exact ⟨by decide, Rat.le_refl⟩
    · rename_i m _
      have := 𝓢.unit m; constructor <;> grind
  · exact ⟨by decide, Rat.le_refl⟩

/-- Two lists of marks with the same edges are equal, if both occur. -/
theorem marks_eq {es : List Nat} (one : Single edge y es) {l m : List Nat} (e : l.map edge = m.map edge)
    (on : ∀ i ∈ l, ∃ x ∈ es, edge i = some x) (hl : ∀ i ∈ l, y i = true) (hm : ∀ i ∈ m, y i = true) : l = m := by
  induction l generalizing m with
  | nil => cases m with
    | nil => rfl
    | cons b m => simp at e
  | cons a l ih => cases m with
    | nil => simp at e
    | cons b m =>
      simp only [List.map_cons, List.cons.injEq] at e
      obtain ⟨x, hx, ex⟩ := on a (by simp)
      rw [one x hx a b ex (e.1 ▸ ex) (hl a (by simp)) (hm b (by simp)),
        ih e.2 (fun i hi => on i (by simp [hi])) (fun i hi => hl i (by simp [hi])) fun i hi => hm i (by simp [hi])]

include ok doors 𝓢

/-- **A run of its own part**, if the parts behind it are bounded: the marks and the length of the run are known, and the partner of its
last mark is chosen with shares. -/
theorem own_le {n : Nat} {s : Nat} {es : List Nat} (one : Single edge y es)
    (all : ∀ t k, rsum (sib t) (fun t' => T.sumOther 𝓖.far y n t' (es.drop k)) ≤ 1)
    (none : ∀ t k, ∀ b ∈ 𝓖.arcs, b.tail = (T t).place → (es.drop k).head? = some b.edge → T.sumOther 𝓖.far y n t (es.drop k) = 0) :
    T.sumOwn 𝓖.far y (n + 1) s es ≤ 1 ∧ (¬ Meets 𝓖 T s es → T.sumOwn 𝓖.far y (n + 1) s es = 0) ∧
      ((T s).held = .none → ∀ e, es.head? = some e → ((∃ m, edge m = some e ∧ y m = true) ∧
        ∀ m, edge m = some e → y m = true → T.sumOwn 𝓖.far y (n + 1) s es ≤ 1 - lam m) ∨ T.sumOwn 𝓖.far y (n + 1) s es = 0) := by
  have nonneg := sum_nonneg (T := T) 𝓢 y 𝓖.far
  rw [sumOwn_succ]
  by_cases f : (T s).place = 𝓖.far
  · -- the far side
    rw [no_steps ok doors f, rsum_nil, Rat.add_zero]
    refine ⟨ind_le_one _, fun h => ind_false fun x => h (by rw [x.2]; exact x.1), fun _ e he => Or.inr (ind_false fun x => ?_)⟩
    rw [x.2] at he; simp at he
  rw [ind_false fun h => f h.1, Rat.zero_add]
  let O (r : Step) := T.sumOther 𝓖.far y n r.next (es.drop r.arcs.length)
  by_cases live : ∃ r₀ ∈ (T s).steps, Takes y es r₀ ∧ O r₀ ≠ 0
  · obtain ⟨r₀, h₀, t₀, o₀⟩ := live
    have k₀ := leg_ok doors h₀
    have short {r : Step} (t : Takes y es r) : r.arcs.length ≤ es.length := by
      have := congrArg List.length t.1
      simp only [List.length_map, List.length_take] at this; omega
    -- a run that goes on where another one stops leaves no gap for that one
    have longer {r r' : Step} (hr : r ∈ (T s).steps) (hr' : r' ∈ (T s).steps) (t : Takes y es r) (t' : Takes y es r')
        (lt : r.arcs.length < r'.arcs.length) : O r = 0 := by
      have p := (leg_ok doors hr).path
      have p' := (leg_ok doors hr').path
      have at' : r'.arcs = r'.arcs.take r.arcs.length ++ r'.arcs[r.arcs.length] :: r'.arcs.drop (r.arcs.length + 1) := by
        rw [← List.drop_eq_getElem_cons lt, List.take_append_drop]
      rw [at'] at p'
      obtain ⟨z, q, q'⟩ := Grid.Ok.path_append.1 p'
      have same : r'.arcs.take r.arcs.length = r.arcs := by
        refine ok.path_unique q p ?_
        rw [t.1, edgesOf, List.map_take, show r'.arcs.map Arc.edge = _ from t'.1, List.take_take, Nat.min_eq_left (Nat.le_of_lt lt)]
      rw [same] at q
      have edge' : es[r.arcs.length]? = some r'.arcs[r.arcs.length].edge := by
        have := congrArg (·[r.arcs.length]?) t'.1
        simp only [List.getElem?_map, List.getElem?_eq_getElem lt, Option.map_some, List.getElem?_take, if_pos lt] at this
        exact this.symm
      exact none r.next r.arcs.length _ q'.1 (q'.2.1.trans (Grid.path_end q p)) (by rw [List.head?_drop, edge'])
    have same {r : Step} (hr : r ∈ (T s).steps) (t : Takes y es r) (o : O r ≠ 0) : r.arcs = r₀.arcs ∧ r.marks = r₀.marks := by
      have len : r.arcs.length = r₀.arcs.length := by
        rcases Nat.lt_trichotomy r.arcs.length r₀.arcs.length with h | h | h
        · exact absurd (longer hr h₀ t t₀ h) o
        · exact h
        · exact absurd (longer h₀ hr t₀ t h) o₀
      have arcs : r.arcs = r₀.arcs := ok.path_unique (leg_ok doors hr).path k₀.path (by rw [t.1, t₀.1, len])
      refine ⟨arcs, marks_eq y one (by rw [𝓢.marks s r hr, 𝓢.marks s r₀ h₀, arcs]) (fun i hi => ?_) t.2 t₀.2⟩
      have mem := List.mem_map_of_mem (f := edge) hi
      rw [𝓢.marks s r hr] at mem
      obtain ⟨a, ha, e⟩ := List.mem_map.1 mem
      have ha : a ∈ r.arcs := by split at ha; exact ha; exact List.mem_of_mem_tail ha
      refine ⟨a.edge, ?_, e.symm⟩
      have : a.edge ∈ edgesOf r.arcs := List.mem_map_of_mem ha
      rw [t.1] at this; exact List.mem_of_mem_take this
    have sum : rsum (T s).steps (fun r => ind (Takes y es r) * (r.own * O r)) ≤ rest lam (T s).held r₀.marks := by
      refine Rat.le_trans (rsum_le fun r hr => ?_)
        (𝓢.split s r₀.arcs r₀.marks (fun t => T.sumOther 𝓖.far y n t (es.drop r₀.arcs.length)) (fun t => (nonneg n t _).2) fun t => all t _)
      have pos := Rat.mul_nonneg (𝓢.nonneg s r hr).1 (nonneg n r.next (es.drop r₀.arcs.length)).2
      by_cases h : Takes y es r ∧ O r ≠ 0
      · obtain ⟨a, m⟩ := same hr h.1 h.2
        rw [if_pos ⟨a, m⟩, ind_true h.1, Rat.one_mul, ← a]; exact Rat.le_refl
      · have : ind (Takes y es r) * (r.own * O r) = 0 := by
          by_cases t : Takes y es r
          · rw [Classical.not_not.1 fun o => h ⟨t, o⟩, Rat.mul_zero, Rat.mul_zero]
          · rw [ind_false t, Rat.zero_mul]
        rw [this]; split
        · exact pos
        · exact Rat.le_refl
    -- the first arc of the run
    obtain ⟨a, l, ea⟩ := List.exists_cons_of_ne_nil k₀.some
    have ea : r₀.arcs = a :: l := ea
    have p := k₀.path
    have ahead := k₀.ahead a (by rw [ea]; rfl)
    obtain ⟨i, es', ei⟩ := List.exists_cons_of_ne_nil (l := es) fun h => by
      have := short t₀; rw [h, ea] at this; simp at this
    have ai : a.edge = i := by
      have := t₀.1
      rw [ea, ei] at this
      simp only [List.map_cons, List.length_cons, List.take_succ_cons, List.cons.injEq] at this
      exact this.1
    have meets : Meets 𝓖 T s es := by
      rw [ei]; rw [ea] at p
      exact ⟨⟨a, p.1, ai, p.2.1, ahead.symm⟩, fun e he => (𝓢.first s e he r₀ h₀ a (by rw [ea]; rfl)).symm.trans ai⟩
    refine ⟨Rat.le_trans sum (rest_le 𝓢 _ _).2, fun h => absurd meets h, fun free e he => Or.inl ?_⟩
    have ms := 𝓢.marks s r₀ h₀
    rw [if_pos free, ea, List.map_cons, ai] at ms
    obtain ⟨m, ms', em⟩ : ∃ m ms', r₀.marks = m :: ms' := by
      cases h : r₀.marks with
      | nil => rw [h] at ms; simp at ms
      | cons m ms' => exact ⟨m, ms', rfl⟩
    rw [em, List.map_cons, List.cons.injEq] at ms
    have on : y m = true := t₀.2 m (by rw [em]; simp)
    have ie : i = e := by rw [ei] at he; simpa using he
    subst ie
    refine ⟨⟨m, ms.1, on⟩, fun m' hm' on' => ?_⟩
    rw [em, show rest lam (T s).held (m :: ms') = 1 - lam m by simp [rest, free]] at sum
    rwa [one i (by rw [ei]; simp) m' m hm' ms.1 on' on]
  · have zero : rsum (T s).steps (fun r => ind (Takes y es r) * (r.own * T.sumOther 𝓖.far y n r.next (es.drop r.arcs.length))) = 0 := by
      refine (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)
      show ind (Takes y es r) * (r.own * O r) = 0
      by_cases t : Takes y es r
      · rw [Classical.not_not.1 fun o => live ⟨r, hr, t, o⟩, Rat.mul_zero, Rat.mul_zero]
      · rw [ind_false t, Rat.zero_mul]
    rw [zero]
    exact ⟨by decide, fun _ => rfl, fun _ _ _ => Or.inr rfl⟩

omit 𝓢 in
/-- Two doors where the same part may go on are at the same arc. -/
theorem meets_at {s s' : Nat} {es : List Nat} (m : Meets 𝓖 T s es) (m' : Meets 𝓖 T s' es) :
    (T s).place = (T s').place ∧ (T s).ahead = (T s').ahead ∨ (T s).place = (T s').ahead ∧ (T s).ahead = (T s').place := by
  cases es with
  | nil =>
    have far {s : Nat} (m : Meets 𝓖 T s []) : (T s).ahead = 𝓖.far := by
      rcases (doors s).ahead with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩
      · exact absurd (h.symm.trans m) Grid.near_ne_far
      · exact h
      · rw [show (T.plan μ s).place = 𝓖.far from m] at h; simp only [Grid.far] at h; omega
    exact Or.inl ⟨m.trans m'.symm, (far m).trans (far m').symm⟩
  | cons i es =>
    obtain ⟨⟨b, hb, e, t, a⟩, _⟩ := m
    obtain ⟨⟨c, hc, e', t', a'⟩, _⟩ := m'
    rcases ok.sound.same b hb c hc (e.trans e'.symm) with h | h
    · subst h; exact Or.inl ⟨t.symm.trans t', a.symm.trans a'⟩
    · have r := ok.turn hb (h ▸ hc)
      have r' : 𝓖.rises c = false := by rw [h, Grid.rises_turn]; exact r
      rw [Grid.front', r, if_neg (by decide)] at a
      rw [Grid.front', r', if_neg (by decide)] at a'
      rw [h] at t' a'
      exact Or.inr ⟨t.symm.trans a', a.symm.trans t'⟩

/-- **The gaps behind a door and its siblings**, if the parts behind them are bounded. -/
theorem others_le {n : Nat} {es : List Nat} (one : Single edge y es)
    (own : ∀ s, T.sumOwn 𝓖.far y n s es ≤ 1 ∧ (¬ Meets 𝓖 T s es → T.sumOwn 𝓖.far y n s es = 0) ∧
      ((T s).held = .none → ∀ e, es.head? = some e → ((∃ m, edge m = some e ∧ y m = true) ∧
        ∀ m, edge m = some e → y m = true → T.sumOwn 𝓖.far y n s es ≤ 1 - lam m) ∨ T.sumOwn 𝓖.far y n s es = 0)) (t : Nat) :
    rsum (sib t) (fun t' => T.sumOther 𝓖.far y (n + 1) t' es) ≤ 1 ∧
      ∀ b ∈ 𝓖.arcs, b.tail = (T t).place → es.head? = some b.edge → T.sumOther 𝓖.far y (n + 1) t es = 0 := by
  have nonneg := sum_nonneg (T := T) 𝓢 y 𝓖.far
  let P (r : Step) := T.sumOwn 𝓖.far y n r.next es
  have meets {r : Step} (h : P r ≠ 0) : Meets 𝓖 T r.next es := Classical.byContradiction fun m => h ((own r.next).2.1 m)
  refine ⟨?_, fun b hb tail head => ?_⟩
  rotate_left
  · rw [sumOther_succ, ind_false fun h => by rw [h.2] at head; simp at head, Rat.zero_add]
    refine (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)
    have : P r = 0 := Classical.byContradiction fun h => by
      cases es with
      | nil => simp at head
      | cons i es =>
        obtain ⟨⟨c, hc, e, t', a⟩, _⟩ := meets h
        exact Grid.no_return ok doors (r := r.leg μ) (leg_ok doors hr) hb tail hc (e.trans (by simpa using head)) t' a
    show _ * (_ * P r) = 0
    rw [this, Rat.mul_zero, Rat.mul_zero]
  -- the runs to a door that is not held have the same partners
  let U (r : Step) : Prop := (T r.next).held = .none ∧ Asks y r ∧ P r ≠ 0
  have free : rsum (sib t) (fun s => rsum (T s).steps fun r => r.gap * ind (U r)) ≤ 1 := by
    by_cases live : ∃ s₀ ∈ sib t, ∃ r₀ ∈ (T s₀).steps, U r₀
    · obtain ⟨s₀, hs₀, r₀, h₀, u₀⟩ := live
      refine Rat.le_trans (rsum_le fun s hs => rsum_le fun r hr => ?_)
        (𝓢.plain t (T r₀.next).place (T r₀.next).ahead r₀.others)
      by_cases u : U r
      · have a := meets_at ok doors (meets u.2.2) (meets u₀.2.2)
        have a' := meets_at ok doors (meets u₀.2.2) (meets u.2.2)
        have same : r.others = r₀.others := by
          have n₁ := 𝓢.near t s hs s₀ hs₀ r hr r₀ h₀ u.1 u₀.1 a
          have n₂ := 𝓢.near t s₀ hs₀ s hs r₀ h₀ r hr u₀.1 u.1 a'
          have sub : ∀ i ∈ r.others, i ∈ r₀.others := fun i hi => u₀.2.1.2 i (n₁ i hi) (u.2.1.1 i hi)
          have sub' : ∀ i ∈ r₀.others, i ∈ r.others := fun i hi => u.2.1.2 i (n₂ i hi) (u₀.2.1.1 i hi)
          have f := 𝓢.few s r hr
          have f' := 𝓢.few s₀ r₀ h₀
          match h : r.others, h' : r₀.others with
          | [], [] => rfl
          | [], j :: _ => have := sub' j (by rw [h']; simp); rw [h] at this; simp at this
          | i :: _, [] => have := sub i (by rw [h]; simp); rw [h'] at this; simp at this
          | [i], [j] => have := sub i (by rw [h]; simp); rw [h'] at this; rw [List.mem_singleton.1 this]
          | _ :: _ :: _, _ => rw [h] at f; simp at f
          | _, _ :: _ :: _ => rw [h'] at f'; simp at f'
        rw [ind_true u, Rat.mul_one, if_pos ⟨u.1, a.imp id fun x => ⟨x.1, x.2⟩, same⟩]; exact Rat.le_refl
      · rw [ind_false u, Rat.mul_zero]; split
        · exact (𝓢.nonneg s r hr).2
        · exact Rat.le_refl
    · have : rsum (sib t) (fun s => rsum (T s).steps fun r => r.gap * ind (U r)) = 0 := by
        refine (rsum_congr (g := fun _ => 0) fun s hs => (rsum_congr (g := fun _ => 0) fun r hr => ?_).trans (rsum_zero _)).trans
          (rsum_zero _)
        rw [ind_false fun u => live ⟨s, hs, r, hr, u⟩, Rat.mul_zero]
      rw [this]; decide
  have term {r : Step} (h : ¬ (Asks y r ∧ P r ≠ 0)) : ind (Asks y r) * (r.gap * P r) = 0 := by
    by_cases a : Asks y r
    · rw [Classical.not_not.1 fun p => h ⟨a, p⟩, Rat.mul_zero, Rat.mul_zero]
    · rw [ind_false a, Rat.zero_mul]
  have sums : rsum (sib t) (fun t' => T.sumOther 𝓖.far y (n + 1) t' es) = rsum (sib t) (fun s => ind ((T s).place = 𝓖.far ∧ es = [])) +
      rsum (sib t) (fun s => rsum (T s).steps fun r => ind (Asks y r) * (r.gap * P r)) := by
    rw [← rsum_add]; exact rsum_congr fun s _ => sumOther_succ _ _ _ _ _
  rw [sums]
  cases es with
  | nil =>
    by_cases f : (T t).place = 𝓖.far
    · have z : rsum (sib t) (fun s => rsum (T s).steps fun r => ind (Asks y r) * (r.gap * P r)) = 0 := by
        rw [rsum_congr (g := fun _ => 0) fun s hs => by rw [no_steps ok doors ((𝓢.same t s hs).trans f), rsum_nil], rsum_zero]
      rw [z, Rat.add_zero]
      refine Rat.le_trans (rsum_le fun s _ => ind_le_one _) ?_
      have := (𝓢.last t f).1
      generalize sib t = l at this
      rcases l with _ | ⟨a, _ | ⟨b, l⟩⟩
      · exact (by decide : (0 : Rat) ≤ 1)
      · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact Rat.le_refl
      · simp only [List.length_cons] at this; omega
    · rw [rsum_congr (g := fun _ => 0) fun s hs => ind_false fun h => f ((𝓢.same t s hs).symm.trans h.1), rsum_zero, Rat.zero_add]
      refine Rat.le_trans (rsum_le fun s hs => rsum_le fun r hr => ?_) free
      by_cases h : Asks y r ∧ P r ≠ 0
      · rw [ind_true h.1, ind_true (A := U r) ⟨(𝓢.last r.next (meets h.2)).2, h⟩, Rat.one_mul]
        exact Rat.mul_le_mul_of_nonneg_left (own r.next).1 (𝓢.nonneg s r hr).2
      · rw [term h]; exact Rat.mul_nonneg (𝓢.nonneg s r hr).2 (ind_nonneg _)
  | cons i es =>
    rw [rsum_congr (g := fun _ => 0) fun s hs => ind_false fun h => by simp at h, rsum_zero, Rat.zero_add]
    by_cases mark : ∃ m, edge m = some i ∧ y m = true
    · obtain ⟨m, em, on⟩ := mark
      have unit := 𝓢.unit m
      refine Rat.le_trans (b := (1 - lam m) * rsum (sib t) (fun s => rsum (T s).steps fun r => r.gap * ind (U r)) +
        rsum (sib t) (fun s => rsum (T s).steps fun r => if (T r.next).held ≠ .none ∧ r.others = [m] then r.gap else 0)) ?_ ?_
      · rw [← rsum_mul, ← rsum_add]
        refine rsum_le fun s hs => ?_
        rw [← rsum_mul, ← rsum_add]
        refine rsum_le fun r hr => ?_
        have g := (𝓢.nonneg s r hr).2
        have side : 0 ≤ if (T r.next).held ≠ .none ∧ r.others = [m] then r.gap else 0 := by
          split
          · exact g
          · exact Rat.le_refl
        by_cases h : Asks y r ∧ P r ≠ 0
        · rw [ind_true h.1, Rat.one_mul]
          cases held : (T r.next).held with
          | none =>
            rw [ind_true (A := U r) ⟨held, h⟩, Rat.mul_one, if_neg (by simp), Rat.add_zero, Rat.mul_comm (1 - lam m)]
            refine Rat.mul_le_mul_of_nonneg_left ?_ g
            exact (((own r.next).2.2 held i rfl).resolve_right h.2).2 m em on
          | some e =>
            obtain ⟨m', o, em'⟩ := 𝓢.link s r hr e held
            have : e = i := (meets h.2).2 e held
            have : m' = m := one i (by simp) m' m (this ▸ em') em (h.1.1 m' (by rw [o]; simp)) on
            rw [if_pos ⟨by simp, this ▸ o⟩]
            have := Rat.mul_le_mul_of_nonneg_left (own r.next).1 g
            have := Rat.mul_nonneg (show 0 ≤ 1 - lam m by grind) (Rat.mul_nonneg g (ind_nonneg (U r)))
            simp only [P]; grind
        · rw [term h]
          exact Rat.add_nonneg (Rat.mul_nonneg (by grind) (Rat.mul_nonneg g (ind_nonneg _))) side
      · have := Rat.mul_le_mul_of_nonneg_left free (show 0 ≤ 1 - lam m by grind)
        have := 𝓢.linked t m
        grind
    · suffices none : ∀ s ∈ sib t, ∀ r ∈ (T s).steps, ¬ (Asks y r ∧ P r ≠ 0) by
        rw [(rsum_congr (g := fun _ => 0) fun s hs => (rsum_congr (g := fun _ => 0) fun r hr => term (none s hs r hr)).trans
          (rsum_zero _)).trans (rsum_zero _)]
        decide
      intro s hs r hr h
      cases held : (T r.next).held with
      | none => exact h.2 (((own r.next).2.2 held i rfl).resolve_left fun x => mark x.1)
      | some e =>
        obtain ⟨m', o, em'⟩ := 𝓢.link s r hr e held
        exact mark ⟨m', (meets h.2).2 e held ▸ em', h.1.1 m' (by rw [o]; simp)⟩

/-- **The shares of the walks from a door**, for both parts. -/
theorem parts_le (n : Nat) : ∀ es, Single edge y es →
    (∀ s, T.sumOwn 𝓖.far y n s es ≤ 1 ∧ (¬ Meets 𝓖 T s es → T.sumOwn 𝓖.far y n s es = 0) ∧
      ((T s).held = .none → ∀ e, es.head? = some e → ((∃ m, edge m = some e ∧ y m = true) ∧
        ∀ m, edge m = some e → y m = true → T.sumOwn 𝓖.far y n s es ≤ 1 - lam m) ∨ T.sumOwn 𝓖.far y n s es = 0)) ∧
    ∀ t, rsum (sib t) (fun t' => T.sumOther 𝓖.far y n t' es) ≤ 1 ∧
      ∀ b ∈ 𝓖.arcs, b.tail = (T t).place → es.head? = some b.edge → T.sumOther 𝓖.far y n t es = 0 := by
  induction n with
  | zero =>
    intro es _
    have stop (s : Nat) : T.sumOwn 𝓖.far y 0 s es = ind ((T s).place = 𝓖.far ∧ es = []) ∧
        T.sumOther 𝓖.far y 0 s es = ind ((T s).place = 𝓖.far ∧ es = []) := by
      simp only [sumOwn, sumOther, walks]
      by_cases f : (T s).place = 𝓖.far
      · rw [if_pos f, rsum_cons, rsum_nil, rsum_cons, rsum_nil, Grid.ind_and, ind_true f, shareOwn, shareOther, FitsOwn, FitsOther]
        constructor <;> grind
      · rw [if_neg f, ind_false fun h => f h.1]; exact ⟨rfl, rfl⟩
    refine ⟨fun s => ?_, fun t => ⟨?_, fun b _ _ h => ?_⟩⟩
    · rw [(stop s).1]
      refine ⟨ind_le_one _, fun h => ind_false fun x => h (by rw [x.2]; exact x.1), fun _ e he => Or.inr (ind_false fun x => ?_)⟩
      rw [x.2] at he; simp at he
    · rw [rsum_congr fun s _ => (stop s).2]
      by_cases f : (T t).place = 𝓖.far
      · refine Rat.le_trans (rsum_le fun s _ => ind_le_one _) ?_
        have := (𝓢.last t f).1
        generalize sib t = l at this
        rcases l with _ | ⟨a, _ | ⟨b, l⟩⟩
        · exact (by decide : (0 : Rat) ≤ 1)
        · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact Rat.le_refl
        · simp only [List.length_cons] at this; omega
      · rw [rsum_congr (g := fun _ => 0) fun s hs => ind_false fun h => f ((𝓢.same t s hs).symm.trans h.1), rsum_zero]; decide
    · rw [(stop t).2]; exact ind_false fun x => by rw [x.2] at h; simp at h
  | succ n ih =>
    intro es one
    exact ⟨fun s => own_le ok doors 𝓢 y one (fun t k => ((ih _ (one.drop k)).2 t).1) fun t k => ((ih _ (one.drop k)).2 t).2,
      others_le ok doors 𝓢 y one (ih es one).1⟩

/-- **Each reading once.**  For a pattern with a given reading, the shares of the walks from the near side of which it is one of the two
parts add up to at most 1. -/
theorem once {s : Nat} (near : (T s).place = 𝓖.near) (self : s ∈ sib s) (n : Nat) {es : List Nat} (one : Single edge y es) :
    T.sumOwn 𝓖.far y n s es + T.sumOther 𝓖.far y n s es ≤ 1 := by
  obtain ⟨own, other⟩ := parts_le ok doors 𝓢 y n es one
  by_cases m : Meets 𝓖 T s es
  · cases es with
    | nil => exact absurd (near.symm.trans m) Grid.near_ne_far
    | cons i es =>
      obtain ⟨⟨b, hb, e, tail, _⟩, _⟩ := m
      rw [(other s).2 b hb tail (by rw [e]; rfl), Rat.add_zero]; exact (own s).1
  · rw [(own s).2.1 m, Rat.zero_add]
    exact Rat.le_trans (le_rsum (f := fun t => T.sumOther 𝓖.far y n t es) (fun t _ => (sum_nonneg 𝓢 y _ n t es).2) self) (other s).1

end
end Told
end LerProof
