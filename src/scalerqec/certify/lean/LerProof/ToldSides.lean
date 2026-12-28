import LerProof.ToldMass
import LerProof.Sides
/-!
# The two parts of a walk with marks

The marks of a walk flip together what is at its two ends: the edges form a path, and the events of a run and of its partners cancel.  So
the two parts have the same syndrome, also for the detectors outside of the strip, and different observables, and each decoder is wrong for
one of them (`Told.Named.errs`).
-/
namespace LerProof
open DecoderProof

/-- What the listed marks flip together. -/
def xorOf (f : Nat → Nat) (l : List Nat) : Nat := l.foldr (fun i s => f i ^^^ s) 0

theorem xorOf_append (f : Nat → Nat) (l m : List Nat) : xorOf f (l ++ m) = xorOf f l ^^^ xorOf f m := by
  induction l with
  | nil => exact (Nat.zero_xor _).symm
  | cons a l ih => show f a ^^^ xorOf f (l ++ m) = f a ^^^ xorOf f l ^^^ xorOf f m; rw [ih, Nat.xor_assoc]

theorem xorOf_perm (f : Nat → Nat) {l m : List Nat} (h : l.Perm m) : xorOf f l = xorOf f m := by
  induction h with
  | nil => rfl
  | cons a _ ih => exact congrArg (f a ^^^ ·) ih
  | swap a b l => show f b ^^^ (f a ^^^ _) = f a ^^^ (f b ^^^ _); rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_comm (f b)]
  | trans _ _ h h' => exact h.trans h'

private theorem xor_four (a b c d : Nat) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, ← Nat.xor_assoc c, Nat.xor_comm b]

/-- The part of the edges and the part of the events. -/
theorem xorOf_split {f flip out : Nat → Nat} {edge : Nat → Option Nat} {l : List Nat}
    (h : ∀ i ∈ l, f i = xorOf flip (edge i).toList ^^^ out i) : xorOf f l = xorOf flip (l.filterMap edge) ^^^ xorOf out l := by
  induction l with
  | nil => exact (Nat.xor_self 0).symm
  | cons a l ih =>
    have e : (a :: l).filterMap edge = (edge a).toList ++ l.filterMap edge := by rw [List.filterMap_cons]; cases edge a <;> rfl
    show f a ^^^ xorOf f l = _ ^^^ (out a ^^^ xorOf out l)
    rw [ih fun i hi => h i (List.mem_cons_of_mem _ hi), h a (by simp), e, xorOf_append, xor_four]

namespace Grid

/-- The edges of a path flip together what is at one of its two ends. -/
theorem Path.ends_flip {𝓖 : Grid} {flip f : Nat → Nat} (name : ∀ a ∈ 𝓖.arcs, flip a.edge = f a.tail ^^^ f a.head) {x z : Nat} {l : List Arc}
    (path : 𝓖.Path x l z) : xorOf flip (edgesOf l) = f x ^^^ f z := by
  induction l generalizing x with
  | nil => cases path; exact (Nat.xor_self _).symm
  | cons a l ih =>
    obtain ⟨mem, rfl, rest⟩ := path
    show flip a.edge ^^^ xorOf flip (edgesOf l) = _
    rw [ih rest, name a mem, Nat.xor_assoc, ← Nat.xor_assoc (f a.head), Nat.xor_self, Nat.zero_xor]

end Grid

namespace Told
variable {𝓖 : Grid} {T : Told} {edge : Nat → Option Nat} {lam : Nat → Rat} {sib : Nat → List Nat} {μ : Nat → Rat} {lev : Nat → Nat}

/-- What the marks flip can be read from the places: `spot` has the detectors of a place, `side` the observables that lie behind it, and
`out` the event of a mark.  `flip` and `turn` are what an edge flips. -/
structure Named (𝓖 : Grid) (T : Told) (edge : Nat → Option Nat) (dets obs : List Nat) (spot side flip turn out : Nat → Nat) : Prop where
  dets : ∀ i, dets.getD i 0 = xorOf flip (edge i).toList ^^^ out i
  obs : ∀ i, obs.getD i 0 = xorOf turn (edge i).toList
  flip : ∀ a ∈ 𝓖.arcs, flip a.edge = spot a.tail ^^^ spot a.head
  turn : ∀ a ∈ 𝓖.arcs, turn a.edge = side a.tail ^^^ side a.head
  closed : spot 𝓖.near = spot 𝓖.far
  crosses : side 𝓖.near ≠ side 𝓖.far
  /-- The marks of a run and their partners have the same events. -/
  even : ∀ s, ∀ r ∈ (T s).steps, xorOf out r.marks = xorOf out r.others

theorem Named.even_all {dets obs : List Nat} {spot side flip turn out : Nat → Nat}
    (N : Named 𝓖 T edge dets obs spot side flip turn out) {z s : Nat} {w : List Step} (go : T.Goes z s w) : xorOf out (allMarks w) = 0 := by
  induction w generalizing s with
  | nil => rfl
  | cons r w ih =>
    show xorOf out ((r.marks ++ r.others) ++ allMarks w) = 0
    rw [xorOf_append, xorOf_append, N.even s r go.1, Nat.xor_self, Nat.zero_xor]; exact ih go.2

private theorem eq_of_xor {a b : Nat} (e : a ^^^ b = 0) : a = b := by
  rw [← Nat.xor_zero a, ← Nat.xor_self b, ← Nat.xor_assoc, e, Nat.zero_xor]

/-- **Each decoder is wrong for one of the two parts of a walk**, whatever detectors it reads. -/
theorem Named.errs {dets obs : List Nat} {spot side flip turn out : Nat → Nat} (N : Named 𝓖 T edge dets obs spot side flip turn out)
    (ok : 𝓖.Ok) (doors : ∀ s, 𝓖.DoorOk (T.plan μ) (T.plan μ s)) (𝓢 : Shared 𝓖 T edge lam sib) (𝓛 : Sited 𝓖 T edge lev μ) {s : Nat}
    (near : (T s).place = 𝓖.near) (free : (T s).held = none) {w : List Step} (go : T.Goes 𝓖.far s w) (decoder : Nat → Nat) (y : Choice) :
    let y₁ := Swap.fill (marksOwn w) (marksOther w) y
    let y₂ := Swap.fill (marksOther w) (marksOwn w) y
    decoder (pick dets y₁) ≠ pick obs y₁ ∨ decoder (pick dets y₂) ≠ pick obs y₂ := by
  intro y₁ y₂
  have nodup := marks_nodup doors 𝓢 𝓛 ok go free
  obtain ⟨own, other⟩ := marks_edges doors 𝓢 𝓛 go
  rw [free, Option.toList_none, List.nil_append] at own
  have legs := goes_leg (μ := μ) go
  have path := Grid.goes_path doors legs
  have edges {flip f : Nat → Nat} (name : ∀ a ∈ 𝓖.arcs, flip a.edge = f a.tail ^^^ f a.head) :
      xorOf flip ((marksOwn w ++ marksOther w).filterMap edge) = f 𝓖.near ^^^ f 𝓖.far := by
    rw [List.filterMap_append, own, other, ← Plan.edgesOf_append, xorOf_perm flip ((Grid.Ok.parts_perm _).map Arc.edge),
      path.ends_flip name]
    exact congrArg (f · ^^^ _) near
  have pair (ds : List Nat) : pick ds y₁ ^^^ pick ds y₂ = xorOf (fun i => ds.getD i 0) (marksOwn w ++ marksOther w) := by
    rw [← pick_xor, Swap.fill_xor nodup, pick_picked ds nodup]; rfl
  have d : pick dets y₁ = pick dets y₂ := eq_of_xor (by
    rw [pair, xorOf_split (flip := flip) (out := out) (edge := edge) fun i _ => N.dets i, edges N.flip, N.closed, Nat.xor_self,
      Nat.zero_xor, xorOf_perm out (marks_perm w), N.even_all go])
  have zero (l : List Nat) : xorOf (fun _ => 0) l = 0 := by
    induction l with
    | nil => rfl
    | cons a l ih => show 0 ^^^ xorOf _ l = 0; rw [ih, Nat.xor_self]
  have turned := xorOf_split (f := fun i => obs.getD i 0) (flip := turn) (out := fun _ => 0) (edge := edge)
    (l := marksOwn w ++ marksOther w) fun i _ => by rw [Nat.xor_zero]; exact N.obs i
  rw [zero, Nat.xor_zero, edges N.turn, ← pair] at turned
  have o : pick obs y₁ ≠ pick obs y₂ := fun e => N.crosses (eq_of_xor (by rw [← turned, e, Nat.xor_self]))
  by_cases e : decoder (pick dets y₁) = pick obs y₁
  · exact Or.inr fun e' => o (by rw [← e, ← e', d])
  · exact Or.inl e

end Told
end LerProof
