import LerProof.Walks
import LerProof.Sheet
import LerProof.Splits
/-!
# The two choices of a walk

A walk of the lower end leads from the near side to the far side.  Each detector meets an even number of its edges, and the
observable meets an odd number of them.  So the marks of the one part and the marks of the other part, each with the same
marks elsewhere, have the same syndrome and different observables, and each decoder is wrong for one of the two choices
(`Grid.Named.errs`).

`Sheet.namedOk` is the check that the edges of a strip are the symptoms of a list, with a detector for each place.
-/
namespace LerProof
open DecoderProof
namespace Grid
variable {𝓖 : Grid}

/-- What the marks flip can be read from the places: `spot` has the detectors of a place, and `side` the observables that lie behind it. -/
structure Named (𝓖 : Grid) (dets obs : List Nat) (spot side : Nat → Nat) : Prop where
  dets : ∀ a ∈ 𝓖.arcs, dets.getD a.edge 0 = spot a.tail ^^^ spot a.head
  obs : ∀ a ∈ 𝓖.arcs, obs.getD a.edge 0 = side a.tail ^^^ side a.head
  closed : spot 𝓖.near = spot 𝓖.far
  crosses : side 𝓖.near ≠ side 𝓖.far

theorem Path.append {x y z : Nat} {k l : List Arc} (h : 𝓖.Path x k y) (h' : 𝓖.Path y l z) : 𝓖.Path x (k ++ l) z := by
  induction k generalizing x with
  | nil => cases h; exact h'
  | cons a k ih => exact ⟨h.1, h.2.1, ih h.2.2⟩

/-- The runs of a walk, one behind the other, are a path. -/
theorem goes_path {D : Plan} (doors : ∀ s, 𝓖.DoorOk D (D s)) {z s : Nat} {w : List Leg} (go : D.Goes z s w) :
    𝓖.Path (D s).place (w.flatMap Leg.arcs) z := by
  induction w generalizing s with
  | nil => exact go
  | cons r w ih => rw [List.flatMap_cons]; exact ((doors s).runs r go.1).path.append (ih go.2)

/-- The edges of a path flip together what is at one of its two ends. -/
theorem Path.flips {ds : List Nat} {f : Nat → Nat} (name : ∀ a ∈ 𝓖.arcs, ds.getD a.edge 0 = f a.tail ^^^ f a.head) {x z : Nat}
    {l : List Arc} (path : 𝓖.Path x l z) (nodup : (edgesOf l).Nodup) : pick ds (picked (edgesOf l)) = f x ^^^ f z := by
  rw [pick_picked ds nodup]
  clear nodup
  induction l generalizing x with
  | nil => cases path; exact (Nat.xor_self _).symm
  | cons a l ih =>
    obtain ⟨mem, rfl, rest⟩ := path
    show ds.getD a.edge 0 ^^^ (edgesOf l).foldr (fun i s => ds.getD i 0 ^^^ s) 0 = _
    rw [ih rest, name a mem, Nat.xor_assoc, ← Nat.xor_assoc (f a.head), Nat.xor_self, Nat.zero_xor]

end Grid

private theorem eq_of_xor {a b : Nat} (e : a ^^^ b = 0) : a = b := by
  rw [← Nat.xor_zero a, ← Nat.xor_self b, ← Nat.xor_assoc, e, Nat.zero_xor]

/-- The two fillings of a swap differ exactly on its chain. -/
theorem Swap.fill_xor {T S : List Nat} (nodup : (T ++ S).Nodup) (y : Choice) :
    (fun i => Swap.fill T S y i ^^ Swap.fill S T y i) = picked (T ++ S) := by
  funext i
  have apart := (List.nodup_append.1 nodup).2.2
  unfold Swap.fill picked
  by_cases t : i ∈ T
  · have s : i ∉ S := fun s => apart i t i s rfl
    simp [t, s]
  · by_cases s : i ∈ S <;> simp [t, s]

namespace Grid
variable {𝓖 : Grid}

/-- **Each decoder is wrong for one of the two choices of a walk.** -/
theorem Named.errs {dets obs : List Nat} {spot side : Nat → Nat} (named : 𝓖.Named dets obs spot side) (ok : 𝓖.Ok) {D : Plan}
    (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} (near : (D s).place = 𝓖.near) {w : List Leg} (go : D.Goes 𝓖.far s w)
    (decoder : Nat → Nat) (y : Choice) :
    let y₁ := Swap.fill (edgesOf (Plan.own w)) (edgesOf (Plan.other w)) y
    let y₂ := Swap.fill (edgesOf (Plan.other w)) (edgesOf (Plan.own w)) y
    decoder (pick dets y₁) ≠ pick obs y₁ ∨ decoder (pick dets y₂) ≠ pick obs y₂ := by
  intro y₁ y₂
  have nodup := (ok.parts_seq doors go).2.2
  have perm : (edgesOf (Plan.own w) ++ edgesOf (Plan.other w)).Perm (edgesOf (w.flatMap Leg.arcs)) := by
    rw [← List.map_append]; exact (Ok.parts_perm w).map Arc.edge
  have path := goes_path doors go
  have same : picked (edgesOf (Plan.own w) ++ edgesOf (Plan.other w)) = picked (edgesOf (w.flatMap Leg.arcs)) := funext fun i => by
    exact Bool.eq_iff_iff.2 ((List.contains_iff_mem.trans perm.mem_iff).trans List.contains_iff_mem.symm)
  have flips {ds : List Nat} {f : Nat → Nat} (name : ∀ a ∈ 𝓖.arcs, ds.getD a.edge 0 = f a.tail ^^^ f a.head) :
      pick ds y₁ ^^^ pick ds y₂ = f 𝓖.near ^^^ f 𝓖.far := by
    rw [← pick_xor, Swap.fill_xor nodup, same, path.flips name (perm.nodup_iff.1 nodup), near]
  have d : pick dets y₁ = pick dets y₂ := eq_of_xor ((flips named.dets).trans (by rw [named.closed, Nat.xor_self]))
  have o : pick obs y₁ ≠ pick obs y₂ := fun e => named.crosses <| eq_of_xor <| by
    rw [← flips named.obs, e, Nat.xor_self]
  by_cases e : decoder (pick dets y₁) = pick obs y₁
  · exact Or.inr fun e' => o (by rw [← e, ← e', d])
  · exact Or.inl e

/-! ## The check for a strip in numbers -/

namespace Sheet
open Tables (cut)
variable (S : Sheet)

/-- The detector of a place, 20 bits each in `spots`; the two sides have none.  The observable changes at the near side. -/
def spotAt (spots x : Nat) : Nat := bif Nat.blt x S.n then 2 ^ cut 20 spots x else 0
def sideAt (x : Nat) : Nat := bif Nat.beq x (S.n + 1) then 1 else 0

/-- The edges from number `i` on are the symptoms of the list. -/
def namedFrom (spots : Nat) : Nat → Graph → Bool
  | i, [] => Nat.beq i S.m
  | i, g :: G => Nat.beq g.dets (S.spotAt spots (S.one i) ^^^ S.spotAt spots (S.two i)) &&
      Nat.beq g.obs (S.sideAt (S.one i) ^^^ S.sideAt (S.two i)) && namedFrom spots (i + 1) G

/-- **The check that the edges of the strip are the symptoms of the list.** -/
def namedOk (spots : Nat) (G : Graph) : Bool := S.namedFrom spots 0 G

variable {S}

private theorem named_at {spots : Nat} {G : Graph} {i j : Nat} (h : S.namedFrom spots i G = true) (hj : i + j < S.m) :
    (G.map (·.dets)).getD j 0 = S.spotAt spots (S.one (i + j)) ^^^ S.spotAt spots (S.two (i + j)) ∧
      (G.map (·.obs)).getD j 0 = S.sideAt (S.one (i + j)) ^^^ S.sideAt (S.two (i + j)) := by
  induction G generalizing i j with
  | nil => have := Nat.eq_of_beq_eq_true h; omega
  | cons g G ih =>
    simp only [namedFrom, Bool.and_eq_true, Nat.beq_eq] at h
    cases j with
    | zero => exact ⟨h.1.1, h.1.2⟩
    | succ j =>
      have := ih h.2 (j := j) (by omega)
      rw [show i + 1 + j = i + (j + 1) by omega] at this
      exact this

theorem named_length {spots : Nat} {G : Graph} (h : S.namedOk spots G = true) : G.length = S.m := by
  have from_ (G : Graph) (i : Nat) (h : S.namedFrom spots i G = true) : i + G.length = S.m := by
    induction G generalizing i with
    | nil => exact Nat.eq_of_beq_eq_true h
    | cons g G ih =>
      simp only [namedFrom, Bool.and_eq_true] at h
      have := ih _ h.2
      rw [List.length_cons]; omega
  have := from_ G 0 h
  omega

theorem Facts.named (f : S.Facts) {spots : Nat} {G : Graph} (h : S.namedOk spots G = true) :
    S.grid.Named (G.map (·.dets)) (G.map (·.obs)) (S.spotAt spots) S.sideAt := by
  have at_ {a : Arc} (ha : a ∈ S.grid.arcs) : a.edge < S.m ∧
      (S.one a.edge = a.tail ∧ S.two a.edge = a.head ∨ S.one a.edge = a.head ∧ S.two a.edge = a.tail) := by
    obtain ⟨x, hx, ha⟩ := List.mem_flatMap.1 ha
    have g := f.arc hx ha
    exact ⟨g.edge, (known_ends g.known).imp id fun e => e.2⟩
  have side : S.sideAt S.n = 0 := by
    have : Nat.beq S.n (S.n + 1) = false := Bool.eq_false_iff.2 fun e => absurd (Nat.eq_of_beq_eq_true e) (by omega)
    rw [sideAt, this]; rfl
  refine ⟨fun a ha => ?_, fun a ha => ?_, ?_, ?_⟩
  · have e := (named_at h (i := 0) (j := a.edge) (by have := (at_ ha).1; omega)).1
    rw [Nat.zero_add] at e
    rcases (at_ ha).2 with ⟨u, v⟩ | ⟨u, v⟩
    · rw [e, u, v]
    · rw [e, u, v, Nat.xor_comm]
  · have e := (named_at h (i := 0) (j := a.edge) (by have := (at_ ha).1; omega)).2
    rw [Nat.zero_add] at e
    rcases (at_ ha).2 with ⟨u, v⟩ | ⟨u, v⟩
    · rw [e, u, v]
    · rw [e, u, v, Nat.xor_comm]
  · have out (x : Nat) (hx : S.n ≤ x) : S.spotAt spots x = 0 := by
      have : Nat.blt x S.n = false := Bool.eq_false_iff.2 fun e => by rw [Nat.blt_eq] at e; omega
      rw [spotAt, this]; rfl
    exact (out _ (Nat.le_succ _)).trans (out _ (Nat.le_refl _)).symm
  · show S.sideAt (S.n + 1) ≠ S.sideAt S.n
    rw [side, sideAt, Nat.beq_refl]; exact Nat.one_ne_zero

end Sheet
end Grid
end LerProof
