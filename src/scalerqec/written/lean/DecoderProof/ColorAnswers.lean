import DecoderProof.Color
import DecoderProof.Cover
/-!
# Which answers a color-code decoder can give, for one syndrome

`Chosen` leaves open which one of several lightest sets it is.  `Color.answers` lists the answers that are possible, and `Color.fine` is what the kernel checks for one
color: all lightest second sets, for all lightest first sets, are in a list, and all matchings have sets that are not too heavy.
-/
namespace DecoderProof.IR.Named.Color
open Net

variable {B : Board} [good : B.Good]

/-- What an edge of a first layer brings to the second one. -/
def node (B : Board) (e : Nat) : Nat := if B.flips e < B.detectors then 2 ^ B.flips e else 0

omit good in
theorem pairs_sum {x : Choice} : pairs B x = B.sum (node B) x := by
  unfold pairs Board.sum node
  refine xorAll_congr fun e _ => ?_
  cases x e <;> simp

/-- The answers that are possible: what a set flips, if no color is always lighter. -/
def answers (A : List (List (Nat × Nat))) : List Nat := A.flatMap fun l => (l.filter fun r => A.all fun l' => l'.any fun r' => Nat.ble r.1 r'.1).map (·.2)

/-- Is this pair in the list? -/
noncomputable def has (w c : Nat) : List (Nat × Nat) → Bool := List.rec false fun r _ h => Bool.rec h (Bool.rec h true (Nat.beq r.2 c)) (Nat.beq r.1 w)

theorem has_mem {w c : Nat} : ∀ {l : List (Nat × Nat)}, has w c l = true → (w, c) ∈ l
  | [], h => nomatch h
  | r :: l, h => by
    have h : (Bool.rec (has w c l) (Bool.rec (has w c l) true (Nat.beq r.2 c)) (Nat.beq r.1 w) : Bool) = true := h
    cases p : Nat.beq r.1 w with
    | false => rw [p] at h; exact .tail _ (has_mem h)
    | true =>
      rw [p] at h
      cases q : Nat.beq r.2 c with
      | false => rw [q] at h; exact .tail _ (has_mem h)
      | true =>
        obtain rfl := Nat.eq_of_beq_eq_true p
        obtain rfl := Nat.eq_of_beq_eq_true q
        exact .head _

/-- The first number for which there is a set. -/
noncomputable def bound (J : Finder) (m n t : Nat) : List Nat → Nat := List.rec 0 fun b _ r => Bool.rec r b (reach J m n t b)

/-- **The check** for one color: `t` and `t'` are the nodes of its layers, a lightest first set weighs `b`, and a second one one of `bs`. -/
noncomputable def fine (I J : Finder) (m n top t t' b : Nat) (bs : List Nat) (l : List (Nat × Nat)) : Bool :=
  Bool.rec false (Bool.rec false (seek I m n t b 0 0 fun _ E => forced (Nat.xor t' E) fun t => forced (bound J m n t bs) fun b =>
    Bool.rec false (Bool.rec false (seek J m n t b 0 0 fun w c => has w c l) (reach J m n t b)) (Nat.ble b top)) (reach I m n t b)) (Nat.ble b top)

omit good in
theorem of_and {a b : Bool} (h : (Bool.rec false b a : Bool) = true) : a = true ∧ b = true := by cases a; exact nomatch h; exact ⟨rfl, h⟩

/-- **What the check means.** -/
theorem fine_sound {I J : Finder} {m n top t t' b : Nat} {bs : List Nat} {l : List (Nat × Nat)} (first : I.Right B (node B)) (second : J.Right B B.flips) (pos : 0 < m)
    (least : ∀ e < B.graph.length, m ≤ B.weight e) (room : top ≤ n * m) (h : fine I J m n top t t' b bs l = true) :
    (∃ x, B.graph.syndrome x = t ∧ B.graph.weight x ≤ top) ∧ ∀ E, B.graph.Best t E → (∃ x, B.graph.syndrome x = t' ^^^ pairs B E ∧ B.graph.weight x ≤ top) ∧
      ∀ V, B.graph.Best (t' ^^^ pairs B E) V → (B.graph.weight V, B.graph.observables V) ∈ l := by
  obtain ⟨le, h⟩ := of_and h
  obtain ⟨some, h⟩ := of_and h
  have le := Nat.le_of_ble_eq_true le
  obtain ⟨x, hx, wx⟩ := Board.reach_some first some
  refine ⟨⟨x, hx, by omega⟩, fun E best => ?_⟩
  have := best.2 x hx
  have h := Board.seek_best first pos least best (by omega) (by omega) h
  rw [forced_eq, forced_eq, Nat.zero_xor, ← pairs_sum] at h
  obtain ⟨le', h⟩ := of_and h
  obtain ⟨some, h⟩ := of_and h
  have le' := Nat.le_of_ble_eq_true le'
  obtain ⟨y, hy, wy⟩ := Board.reach_some second some
  refine ⟨⟨y, hy, by omega⟩, fun V best => ?_⟩
  have := best.2 y hy
  have h := has_mem (Board.seek_best second pos least best (by omega) (by omega) h)
  rw [Nat.zero_add, Nat.zero_xor, ← Board.observables_sum] at h
  exact h

/-- **Every chosen answer is in the list.** -/
theorem answers_of {s : Nat} {A : List (List (Nat × Nat))} {w c : Nat} (len : A.length = 3) (all : ∀ a (h : a < A.length), ∀ E V, Found B s a E V → (B.graph.weight V, B.graph.observables V) ∈ A[a])
    (h : Chosen B s 3 w c) : c ∈ answers A := by
  obtain ⟨E, V, found, a, ha, rfl, rfl, least⟩ := h
  have ha' : a < A.length := by omega
  refine List.mem_flatMap.2 ⟨A[a], List.getElem_mem ha', List.mem_map.2 ⟨_, List.mem_filter.2 ⟨all a ha' _ _ (found a ha), ?_⟩, rfl⟩⟩
  refine List.all_eq_true.2 fun l hl => ?_
  obtain ⟨b, hb, rfl⟩ := List.mem_iff_getElem.1 hl
  exact List.any_eq_true.2 ⟨_, all b hb _ _ (found b (by omega)), Nat.ble_eq_true_of_le (least b (by omega))⟩

end DecoderProof.IR.Named.Color
