import LerProof.Ends
import LerProof.Project
import DecoderProof.Uniform
/-!
# Both ends about one event

`matching` checks a proposal, and refuses if the check does not hold.  So its promise leaves room for `c = ⊥`, and its upper end is about
`c ≠ ⊥ ∧ c ≠ L(T)`.  `blossom` looks for the lightest correction itself, and it is proved that it always finds one, if at most `cap` detectors fired
and some correction is lighter than `long`; for `blossom()` these numbers are 64 and 2²³:

    {∃ T, s = ∂T ∧ weight(T) < long ∧ |s| ≤ cap}  blossom  {∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)}

This is a triple about its program, for all these syndromes `s`.  With it, H-promise gives an upper end for `c = ⊥ ∨ c ≠ L(T)`: the event of the lower ends.
For at most `cap` detectors nothing is asked of `s` (`upper_end_always`).  Otherwise the errors for which it does not hold are added by H-union
(`upper_end_few`): they need more than `cap / 2` edges, since an edge has at most two detectors and is light.  This is also true on a torus, where no edge
leads to a boundary and an odd number of detectors never fires.
-/
namespace LerProof
open DecoderProof DecoderProof.IR DecoderProof.IR.Named

namespace SameEdges

/-- Two lists in one, the smaller key first.  With bare recursors, since the kernel does this for thousands of edges. -/
noncomputable def merge {α : Type} (key : α → Nat) (l k : List α) : List α :=
  List.rec (motive := fun _ => List α → List α) (fun k => k) (fun a _ ih k =>
    List.rec (motive := fun _ => List α) (List.cons a (ih [])) (fun b k go => @Bool.rec (fun _ => List α) (List.cons b go) (List.cons a (ih (List.cons b k))) (Nat.ble (key a) (key b))) k) l k

theorem merge_perm {α : Type} (key : α → Nat) : ∀ l k, (merge key l k).Perm (l ++ k)
  | [], _ => .refl _
  | a :: l, [] => (merge_perm key l []).cons a
  | a :: l, b :: k => by
    show (@Bool.rec (fun _ => List α) (b :: merge key (a :: l) k) (a :: merge key l (b :: k)) (Nat.ble (key a) (key b))).Perm _
    cases Nat.ble (key a) (key b) with
    | true => exact (merge_perm key l (b :: k)).cons a
    | false => exact ((merge_perm key (a :: l) k).cons b).trans List.perm_middle.symm

/-- Every other element. -/
noncomputable def halves {α β : Type} (l : List α) : (List α → List α → β) → β :=
  List.rec (motive := fun _ => (List α → List α → β) → β) (fun k => k [] []) (fun a _ ih k => ih fun x y => k (List.cons a y) x) l

theorem halves_perm {α β : Type} : ∀ (l : List α) (k : List α → List α → β), ∃ x y, halves l k = k x y ∧ (x ++ y).Perm l
  | [], _ => ⟨[], [], rfl, .refl _⟩
  | a :: l, k => by
    obtain ⟨x, y, e, p⟩ := halves_perm l fun x y => k (a :: y) x
    exact ⟨a :: y, x, e, (List.perm_append_comm.trans p).cons a⟩

/-- The list by its keys: two halves, and so on `deep` times. -/
noncomputable def sorted {α : Type} (key : α → Nat) (deep : Nat) : List α → List α :=
  Nat.rec (motive := fun _ => List α → List α) (fun l => l) (fun _ ih l => halves l fun x y => merge key (ih x) (ih y)) deep

theorem sorted_perm {α : Type} (key : α → Nat) : ∀ deep l, (sorted key deep l).Perm l
  | 0, _ => .refl _
  | deep + 1, l => by
    obtain ⟨x, y, e, p⟩ := halves_perm l fun x y => merge key (sorted key deep x) (sorted key deep y)
    show (halves l fun x y => merge key (sorted key deep x) (sorted key deep y)).Perm l
    rw [e]
    exact (merge_perm ..).trans (((sorted_perm key deep x).append (sorted_perm key deep y)).trans p)

/-- The detectors and observables of an edge as one number.  It is small, since the kernel keeps every number that it has computed. -/
noncomputable def place (g : Edge) : Nat :=
  List.rec (List.rec 0 (fun o _ ih => Nat.add (Nat.succ o) (Nat.mul 65536 ih)) g.L) (fun d _ ih => Nat.add (Nat.succ d) (Nat.mul 65536 ih)) g.D

/-- The numbers are the same. -/
noncomputable def sameList (l k : List Nat) : Bool :=
  List.rec (motive := fun _ => List Nat → Bool) (fun k => List.rec true (fun _ _ _ => false) k) (fun a _ ih k => List.rec false (fun b k _ => @Bool.rec (fun _ => Bool) false (ih k) (Nat.beq a b)) k) l k

theorem sameList_eq : ∀ {l k : List Nat}, sameList l k = true → l = k
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | a :: l, b :: k, h => by
    have h : @Bool.rec (fun _ => Bool) false (sameList l k) (Nat.beq a b) = true := h
    cases q : Nat.beq a b <;> rw [q] at h
    · exact nomatch h
    · rw [Nat.eq_of_beq_eq_true q, sameList_eq h]

/-- The same edges, one after the other. -/
noncomputable def sameEdges (l k : Graph) : Bool :=
  List.rec (motive := fun _ => List Edge → Bool) (fun k => List.rec true (fun _ _ _ => false) k) (fun a _ ih k => List.rec false (fun b k _ =>
    @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (ih k) (sameList a.L b.L)) (sameList a.D b.D)) (Nat.beq a.w b.w)) k) l k

theorem sameEdges_eq : ∀ {l k : Graph}, sameEdges l k = true → l = k
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | ⟨w, D, L⟩ :: l, ⟨w', D', L'⟩ :: k, h => by
    have h : @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (sameEdges l k) (sameList L L')) (sameList D D')) (Nat.beq w w') = true := h
    cases q₁ : Nat.beq w w' <;> rw [q₁] at h
    · exact nomatch h
    cases q₂ : sameList D D' <;> rw [q₂] at h
    · exact nomatch h
    cases q₃ : sameList L L' <;> rw [q₃] at h
    · exact nomatch h
    rw [Nat.eq_of_beq_eq_true q₁, sameList_eq q₂, sameList_eq q₃, sameEdges_eq h]

end SameEdges

open SameEdges in
/-- Two graphs with the same edges.  To sort both takes the kernel n log n comparisons of numbers, and to look for each edge n² of edges. -/
theorem same_sorted {G G' : Graph} (deep : Nat) (h : sameEdges (sorted place deep G) (sorted place deep G') = true) : G.Perm G' :=
  (sorted_perm _ deep G).symm.trans (sameEdges_eq h ▸ sorted_perm _ deep G')
/-- `s = ∂T ∧ weight(T) < w ∧ |s| ≤ k` for some edges `T`: they flip these detectors, which are at most `k`. -/
def ofLight (G : Graph) (n k w s : Nat) : Prop := ∃ T, G.syndrome T = s ∧ G.weight T < w ∧ fired n s ≤ k

/-- What the decoder sees is not that of such edges. -/
def Experiment.beyond (X : Experiment) (G : Graph) (n k w : Nat) : X.Event := fun T _ => ¬ ofLight G n k w (X.seen T)

/-- The program `p` of `blossom`, with the tables for the graph `B` in its memory, and so many turns for its loops. -/
def blossomProgram (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Decoder Unit := (tabled M B turns p).promising

/-- What this program answers. -/
def blossom (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Nat → Option Nat := (tabled M B turns p).decoder

section
variable [Named.Limits]

/-- What is asked of the program and of the graph: `p` is the text of `blossom`, compiled, and its loops may take as many turns as their limits allow;
an edge has at most two detectors. -/
structure Blossoms (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Prop where
  good : B.Good
  planned : Named.Blossom.Planned M p
  pairs : B.Pairs
  turning : ∃ n, Named.Blossom.cmd.turning = some n ∧ n.val B ≤ turns
  sound : (tabled M B turns p).sound = true
  sized : (tabled M B turns p).sized = true

/-- What is asked of the graph, so that each syndrome is that of some light edges: a forest leads from each detector to a boundary (`reaches_every`), and all
edges together weigh less than `long`. -/
structure Reached (B : Board) : Prop where
  every : ∀ s < 2 ^ B.detectors, Reaches B.graph s
  light : (B.graph.map Edge.w).sum < long
end

theorem weight_le (G : Graph) (x : Choice) : G.weight x ≤ (G.map Edge.w).sum := by
  induction G generalizing x with
  | nil => exact Nat.le_refl _
  | cons g G ih =>
    have := ih fun i => x (i + 1)
    show (if x 0 then g.w else 0) + _ ≤ (g.w :: G.map Edge.w).sum
    rw [List.sum_cons]
    split <;> omega

/-- If the detectors of each edge of `G` are those of some edges of `G'`, all that `G` explains is explained by `G'`. -/
theorem Reaches.of_edges {G G' : Graph} (h : ∀ g ∈ G, Reaches G' g.dets) {s : Nat} : Reaches G s → Reaches G' s := by
  rintro ⟨x, rfl⟩
  induction G generalizing x with
  | nil => exact ⟨quiet, by rw [Graph.syndrome_eq, pick_quiet]; rfl⟩
  | cons g G ih =>
    rw [List.forall_mem_cons] at h
    have rest := ih h.2 fun i => x (i + 1)
    show Reaches G' ((if x 0 then g.dets else 0) ^^^ _)
    split
    · exact h.1.xor rest
    · rwa [Nat.zero_xor]

/-- More edges explain more. -/
theorem Reaches.of_mem {G G' : Graph} (h : ∀ g ∈ G, g ∈ G') {s : Nat} : Reaches G s → Reaches G' s := .of_edges fun g hg => .edge (h g hg)

/-- Every syndrome is that of some edges, if a forest leads from each detector to a boundary.  `G'` has the edges in the order of the forest. -/
theorem reaches_every {G G' : Graph} (order : G.Perm G') {forest : List Nat} {n : Nat} (h : LerProof.spread G' forest 0 = some (2 ^ n - 1)) :
    ∀ s < 2 ^ n, Reaches G s := fun s low =>
  .of_mem (fun _ => order.mem_iff.2) (spread_sound h s (by rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt low]))

/-- **`blossom` is what its program answers.** -/
theorem blossom_computes [Named.Limits] {M : Plan} {B : Board} {turns : Nat} {p : Stmt} (h : Blossoms M B turns p) :
    Computes (blossomProgram M B turns p) (fun _ => ()) (blossom M B turns p) := fun _ _ => Tabled.answers_iff h.sound h.sized

section
variable [Named.Limits] {M : Plan} {B : Board} {turns n : Nat} {p : Stmt}

/-- **What `blossom` promises**: `{ ∃ T, s = ∂T ∧ weight(T) < long ∧ |s| ≤ cap } blossom { ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`,
one triple about its program for all these syndromes.  It never refuses. -/
theorem blossom_spec (h : Blossoms M B turns p) :
    Promises (blossomProgram M B turns p) (ofLight B.graph B.detectors cap long) (lightestAnswer B.graph) := by
  intro s ⟨T, same, light, few⟩ _
  subst same
  have := h.good
  obtain ⟨n, turning, enough⟩ := h.turning
  have low := Named.Blossom.syndrome_low (B := B) T
  have partly := (blossomProgram M B turns p).proved_iff.1 ⟨Tabled.always h.sound h.sized B.detectors, Named.Blossom.lightest h.planned h.pairs h.sound h.sized⟩ _ low ()
  obtain ⟨_, t, ends, _⟩ := Named.Blossom.answered h.planned h.pairs turning enough h.sound h.sized T ⟨few, light⟩ ()
  exact ⟨.weaken (fun _ => id) partly fun _ ⟨x, best, same⟩ => ⟨x, best, congrArg some same.symm⟩, .inr (ends_iff.1 fun _ e => e ▸ ⟨t, ends, trivial⟩)⟩

omit [Named.Limits] in
private theorem few_ones {k : Nat} (hn : n ≤ k) (s : Nat) : fired n s ≤ k := by
  suffices ∀ n, fired n s ≤ n from Nat.le_trans (this n) hn
  intro n
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => simp only [fired, tot] at ih ⊢; have := Bool.toNat_le (s.testBit n); omega

/-- The same for a graph with a boundary and at most `cap` detectors: `{ any s } blossom { ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`. -/
theorem blossom_always (h : Blossoms M B turns p) (r : Reached B) (size : B.detectors = n) (few : n ≤ cap) :
    Promises (blossomProgram M B turns p) (· < 2 ^ n) (lightestAnswer B.graph) := fun s low => by
  obtain ⟨T, same⟩ := r.every s (size ▸ low)
  exact blossom_spec h s ⟨T, same, Nat.lt_of_le_of_lt (weight_le _ T) r.light, few_ones (size ▸ few) s⟩

section
variable {C : Circuit} {X : Experiment} {look : Nat → Nat} {G' : Graph} {part : Nat} {U : Rat} (t : C.Chains G' part U)

include t in
/-- **The upper end for `blossom`** on what it sees of at most `cap` detectors: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ U`, the event of `lower_end`. -/
theorem upper_end_always (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) (order : B.graph.Perm G') (h : Blossoms M B turns p)
    (r : Reached B) (count : C.detectors.length = n) (size : B.detectors = n) (few : n ≤ cap) : Derives (blossom M B turns p) X X.noneOrOther .le U :=
  .promise_spec (S := (· < 2 ^ n)) (A := X.agree B.graph) (blossom_computes h) (blossom_always h r size few)
    (fun T _ => count ▸ shows.small T) (fun _ same _ ⟨x, best, e⟩ not => not (e.trans (congrArg _ (same x best))))
    (table_step t shows same order)

omit [Named.Limits] in
private theorem pow_mono {a b : Rat} (ha : 0 ≤ a) (h : a ≤ b) (k : Nat) : a ^ k ≤ b ^ k := by
  induction k with
  | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
  | succ k ih =>
    rw [Rat.pow_succ, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih ha) (Rat.mul_le_mul_of_nonneg_left h (Rat.pow_nonneg (Rat.le_trans ha h)))

omit [Limits] in
/-- The sum over all sets of `k` edges, if all prices together are at most `r`. -/
theorem Circuit.Chains.sets_le {r ε : Rat} {k : Nat} (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ k ≤ factorial k * ε) :
    rsum (sets k (List.range t.count)) (wgt t.price) ≤ ε := by
  have sum := sets_sum t.noise.price_nonneg k (List.range t.count)
  have pos : (0 : Rat) < factorial k := Rat.natCast_pos.2 (factorial_pos k)
  refine Rat.le_of_mul_le_mul_left (Rat.le_trans sum (Rat.le_trans (pow_mono (rsum_nonneg fun i _ => t.noise.price_nonneg i) total k) small)) pos

omit [Named.Limits] in
/-- Some edges are also edges of a graph with more edges. -/
private theorem among (others : Graph) : ∀ (G : Graph) (E : Choice), ∃ T, Graph.syndrome (G ++ others) T = G.syndrome E ∧ Graph.weight (G ++ others) T = G.weight E
  | [], _ => ⟨quiet, by rw [Graph.syndrome_eq, pick_quiet]; rfl, by
      show Graph.weight others quiet = 0
      induction others with
      | nil => rfl
      | cons g G ih => exact (Nat.zero_add _).trans ih⟩
  | g :: G, E => by
    obtain ⟨T, s, w⟩ := among others G fun i => E (i + 1)
    exact ⟨cons (E 0) T, congrArg ((if E 0 then g.dets else 0) ^^^ ·) s, congrArg ((if E 0 then g.w else 0) + ·) w⟩

omit [Named.Limits] in
/-- If an edge weighs at most `w`, then `m` edges weigh at most `m·w`. -/
private theorem weight_count {w : Nat} : ∀ {G : Graph}, (∀ g ∈ G, g.w ≤ w) → ∀ E : Choice, G.weight E ≤ Graph.count G E * w
  | [], _, _ => Nat.zero_le _
  | g :: G, light, E => by
    rw [List.forall_mem_cons] at light
    have := weight_count light.2 fun i => E (i + 1)
    rw [Graph.count_next, Graph.weight, Nat.add_mul]
    cases E 0
    · simpa using this
    · simp only [if_true, Bool.toNat_true, Nat.one_mul]; omega

/-- If `blossom` promises nothing about the detectors of the edges `E`, then there are more than `k` of them.  An edge has at most two detectors, and weighs at
most `w`. -/
theorem beyond_edges {G : Graph} {w k : Nat} (order : G.Perm G') (two : ∀ g ∈ t.edges, g.D.length ≤ 2) (light : ∀ g ∈ t.edges, g.w ≤ w)
    (even : 2 * k ≤ cap) (low : k * w < long) {E : Choice} (not : ¬ ofLight G n cap long (t.edges.syndrome E)) : k < Graph.count t.edges E := by
  refine Nat.lt_of_not_le fun few => not ?_
  obtain ⟨others, all⟩ := t.inside
  obtain ⟨T', same', weight'⟩ := among others t.edges E
  rw [← all] at same' weight'
  obtain ⟨T, same, _, weight⟩ := reorder order.symm T'
  have a := fired_edges two n E
  have b := weight_count light E
  have c := Nat.mul_le_mul_right w few
  exact ⟨T, same.trans same', by omega, by omega⟩

/-- H-union over all sets of `k + 1` edges, and H-weaken: how likely it is that the triple about `blossom` says nothing about what it sees. -/
theorem many_step (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (order : B.graph.Perm G') (two : ∀ g ∈ t.edges, g.D.length ≤ 2) {w k : Nat}
    (light : ∀ g ∈ t.edges, g.w ≤ w) (even : 2 * k ≤ cap) (low : k * w < long) {r ε : Rat}
    (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ (k + 1) ≤ factorial (k + 1) * ε) {D : Nat → Option Nat} :
    Derives D X (X.beyond B.graph n cap long) .le ε :=
  .upper (s := .le) nofun (fun _ _ h => h)
    (.union_sets t.noise shows (sets (k + 1) (List.range t.count)) (A := fun s _ => ¬ ofLight B.graph n cap long s) fun s l E of not =>
      t.counted ▸ enough_edges (beyond_edges t order two light even low (by rw [(t.shows of).1, ← only]; exact not)))
    (t.sets_le total small)

include t in
/-- **The upper end for `blossom`** on what it sees of the detectors of the part, however many they are: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ V`.  It has an answer after at
most `k` edges, for `2·k ≤ cap`, and more have at most the probability `ε`. -/
theorem upper_end_few {V r ε : Rat} {w : Nat} (k : Nat) (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (order : B.graph.Perm G')
    (h : Blossoms M B turns p) (size : B.detectors = n) (two : ∀ g ∈ t.edges, g.D.length ≤ 2) (light : ∀ g ∈ t.edges, g.w ≤ w) (even : 2 * k ≤ cap)
    (low : k * w < long) (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ (k + 1) ≤ factorial (k + 1) * ε) (le : U + ε ≤ V) :
    Derives (blossom M B turns p) X X.noneOrOther .le V :=
  .promise_rest (S := ofLight B.graph n cap long) (R := fun T => ¬ X.agree B.graph T ∨ ¬ ofLight B.graph n cap long (X.seen T))
    (blossom_computes h) (size ▸ blossom_spec h)
    (fun T fine => Classical.byContradiction fun not => fine (.inr not))
    (fun T fine _ ⟨x, best, e⟩ not => fine (.inl fun same => not (e.trans (congrArg _ (same x best)))))
    (.union_le (table_step t shows (fun s => by rw [only, Nat.and_assoc, Nat.and_self]) order) (many_step t shows only order two light even low total small) le)

end
end
end LerProof
