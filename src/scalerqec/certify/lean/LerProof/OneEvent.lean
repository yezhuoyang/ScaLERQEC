import LerProof.Ends
import LerProof.Project
import DecoderProof.Blossom
/-!
# Both ends about one event

`matching` checks a proposal, and refuses if the check does not hold.  So its promise leaves room for `c = ⊥`, and its upper end is about
`c ≠ ⊥ ∧ c ≠ L(T)`.  `blossom` looks for the lightest correction itself, and it is proved that it always finds one, if at most 64 detectors fired:

    {s < 2^n ∧ |s| ≤ 64}  blossom  {∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)}

This is a triple about its program, for all syndromes `s`.  With it, H-promise gives an upper end for `c = ⊥ ∨ c ≠ L(T)`: the event of the lower ends.
For at most 64 detectors nothing is asked of `s` (`upper_end_always`).  Otherwise the errors for which more than 64 detectors fire are added by H-union
(`upper_end_few`): they need 33 edges.

On a torus no edge leads to a boundary, so not every syndrome is that of some errors: an odd number of detectors never fires.  There the triple is

    {s = ∂T ∧ |s| ≤ 64}  blossom  {∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)}

and no other syndrome occurs (`upper_end_closed`).
-/
namespace LerProof
open DecoderProof DecoderProof.IR DecoderProof.IR.Named

/-- Two lists in one, the smaller key first. -/
def merge {α : Type} (key : α → Nat) : Nat → List α → List α → List α
  | 0, l, k => l ++ k
  | _ + 1, [], k => k
  | _ + 1, l, [] => l
  | fuel + 1, a :: l, b :: k => if (key a).ble (key b) then a :: merge key fuel l (b :: k) else b :: merge key fuel (a :: l) k

theorem merge_perm {α : Type} (key : α → Nat) : ∀ fuel l k, (merge key fuel l k).Perm (l ++ k)
  | 0, _, _ => .refl _
  | _ + 1, [], _ => .refl _
  | _ + 1, _ :: _, [] => by rw [merge, List.append_nil]; simp
  | fuel + 1, a :: l, b :: k => by
    rw [merge]
    split
    · exact (merge_perm key fuel l (b :: k)).cons a
    · exact ((merge_perm key fuel (a :: l) k).cons b).trans List.perm_middle.symm

/-- The list by its keys: two halves, and so on `deep` times. -/
def sorted {α : Type} (key : α → Nat) : Nat → List α → List α
  | 0, l => l
  | deep + 1, l => merge key l.length (sorted key deep (l.take (l.length / 2))) (sorted key deep (l.drop (l.length / 2)))

theorem sorted_perm {α : Type} (key : α → Nat) : ∀ deep l, (sorted key deep l).Perm l
  | 0, _ => .refl _
  | deep + 1, l => by
    have := (sorted_perm key deep (l.take (l.length / 2))).append (sorted_perm key deep (l.drop (l.length / 2)))
    rw [List.take_append_drop] at this
    exact (merge_perm ..).trans this

/-- Two graphs with the same edges.  To sort both takes the kernel n log n comparisons of numbers, and to look for each edge n² of edges. -/
theorem same_sorted {G G' : Graph} (deep : Nat)
    (h : sorted (fun g => 2 * g.dets + g.obs) deep G = sorted (fun g => 2 * g.dets + g.obs) deep G') : G.Perm G' :=
  (sorted_perm _ deep G).symm.trans (h ▸ sorted_perm _ deep G')

/-- An answer, and it is the observables of a lightest correction of `s`. -/
def lightestAnswer (G : Graph) (s : Nat) (c : Option Nat) : Prop := ∃ x, G.Best s x 0 ∧ c = some (G.observables x)

/-- `|s| ≤ k`: at most `k` of the `n` detectors are in `s`. -/
def atMost (n k s : Nat) : Prop := s < 2 ^ n ∧ fired n s ≤ k

/-- `|s| > k` -/
def Experiment.many (X : Experiment) (n k : Nat) : X.Event := fun T _ => k < fired n (X.seen T)

/-- The program `p` of `blossom`, with the tables for the graph `B` in its memory, and so many turns for its loops. -/
def blossomProgram (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Decoder Unit := (tabled M B turns p).promising

/-- What this program answers. -/
def blossom (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Nat → Option Nat := (tabled M B turns p).decoder

/-- What is asked of the program and of the graph: `p` is the text of `blossom`, compiled, and its loops may take as many turns as their limits allow;
an edge has at most two detectors, and all edges together weigh less than 2²³. -/
structure ClosedBlossoms (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Prop where
  good : B.Good
  planned : Named.Blossom.Planned M p
  pairs : B.Pairs
  turning : ∃ n, Named.Blossom.cmd.turning = some n ∧ n.val B ≤ turns
  sound : (tabled M B turns p).sound = true
  sized : (tabled M B turns p).sized = true
  light : (B.graph.map Edge.w).sum < 8388608

/-- The same, and each syndrome is that of some edges, as on a graph with a boundary. -/
structure Blossoms (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Prop extends ClosedBlossoms M B turns p where
  every : ∀ s < 2 ^ B.detectors, Reaches B.graph s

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
theorem blossom_computes {M : Plan} {B : Board} {turns : Nat} {p : Stmt} (h : ClosedBlossoms M B turns p) :
    Computes (blossomProgram M B turns p) (fun _ => ()) (blossom M B turns p) := fun _ _ => Tabled.answers_iff h.sound h.sized

/-- `s = ∂T ∧ |s| ≤ k`: some edges flip these detectors, and they are at most `k`. -/
def ofErrors (G : Graph) (n k s : Nat) : Prop := Reaches G s ∧ fired n s ≤ k

/-- **What `blossom` promises on every graph**: `{ s = ∂T ∧ |s| ≤ 64 } blossom { ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`. -/
theorem blossom_closed {M : Plan} {B : Board} {turns : Nat} {p : Stmt} (h : ClosedBlossoms M B turns p) :
    Promises (blossomProgram M B turns p) (ofErrors B.graph B.detectors 64) (lightestAnswer B.graph) := by
  intro s ⟨⟨T, same⟩, few⟩ _
  subst same
  have := h.good
  obtain ⟨n, turning, enough⟩ := h.turning
  have low := Named.Blossom.syndrome_low (B := B) T
  have partly := (blossomProgram M B turns p).proved_iff.1 ⟨Tabled.always h.sound h.sized B.detectors, Named.Blossom.lightest h.planned h.pairs h.sound h.sized⟩ _ low ()
  obtain ⟨_, t, ends, _⟩ := Named.Blossom.answered h.planned h.pairs turning enough h.sound h.sized T
    ⟨few, Nat.lt_of_le_of_lt (weight_le _ T) h.light⟩ ()
  exact ⟨.weaken (fun _ => id) partly fun _ ⟨x, best, same⟩ => ⟨x, best, congrArg some same.symm⟩, .inr (ends_iff.1 fun _ e => e ▸ ⟨t, ends, trivial⟩)⟩

/-- **What `blossom` promises on a graph with a boundary**: `{ |s| ≤ 64 } blossom { ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`, one
triple about its program for all these syndromes.  It never refuses. -/
theorem blossom_spec {M : Plan} {B : Board} {turns : Nat} {p : Stmt} (h : Blossoms M B turns p) :
    Promises (blossomProgram M B turns p) (atMost B.detectors 64) (lightestAnswer B.graph) :=
  fun s ⟨low, few⟩ => blossom_closed h.toClosedBlossoms s ⟨h.every s low, few⟩

private theorem few_ones {n : Nat} (hn : n ≤ 64) (s : Nat) : fired n s ≤ 64 := by
  suffices ∀ n, fired n s ≤ n from Nat.le_trans (this n) hn
  intro n
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => simp only [fired, tot] at ih ⊢; have := Bool.toNat_le (s.testBit n); omega

/-- The same for at most 64 detectors: `{ any s } blossom { ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`. -/
theorem blossom_always {M : Plan} {B : Board} {turns n : Nat} {p : Stmt} (h : Blossoms M B turns p) (size : B.detectors = n) (few : n ≤ 64) :
    Promises (blossomProgram M B turns p) (· < 2 ^ n) (lightestAnswer B.graph) := fun s low => blossom_spec h s (size ▸ ⟨low, few_ones few s⟩)

section
variable {C : Circuit} {X : Experiment} {look : Nat → Nat} {G' : Graph} {part : Nat} {U : Rat} (t : C.Chains G' part U)
  {M : Plan} {B : Board} {turns n : Nat} {p : Stmt}

include t in
/-- **The upper end for `blossom`** on what it sees of at most 64 detectors: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ U`, the event of `lower_end`. -/
theorem upper_end_always (shows : C.Shows X look) (same : ∀ s, look s &&& part = s &&& part) (order : B.graph.Perm G') (h : Blossoms M B turns p)
    (count : C.detectors.length = n) (size : B.detectors = n) (few : n ≤ 64) : Derives (blossom M B turns p) X X.noneOrOther .le U :=
  .promise_spec (S := (· < 2 ^ n)) (A := X.agree B.graph) (blossom_computes h.toClosedBlossoms) (blossom_always h size few)
    (fun T _ => count ▸ shows.small T) (fun _ same _ ⟨x, best, e⟩ not => not (e.trans (congrArg _ (same x best))))
    (table_step t shows same order)

private theorem pow_mono {a b : Rat} (ha : 0 ≤ a) (h : a ≤ b) (k : Nat) : a ^ k ≤ b ^ k := by
  induction k with
  | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
  | succ k ih =>
    rw [Rat.pow_succ, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih ha) (Rat.mul_le_mul_of_nonneg_left h (Rat.pow_nonneg (Rat.le_trans ha h)))

/-- The sum over all sets of `k` edges, if all prices together are at most `r`. -/
theorem Circuit.Chains.sets_le {r ε : Rat} {k : Nat} (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ k ≤ factorial k * ε) :
    rsum (sets k (List.range t.count)) (wgt t.price) ≤ ε := by
  have sum := sets_sum t.noise.price_nonneg k (List.range t.count)
  have pos : (0 : Rat) < factorial k := Rat.natCast_pos.2 (factorial_pos k)
  refine Rat.le_of_mul_le_mul_left (Rat.le_trans sum (Rat.le_trans (pow_mono (rsum_nonneg fun i _ => t.noise.price_nonneg i) total k) small)) pos

/-- H-union over all sets of `k + 1` edges, and H-weaken: how likely it is that the decoder sees more than `2·k` detectors, if it gets those of the part. -/
theorem many_step (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (two : ∀ g ∈ t.edges, g.D.length ≤ 2) (k : Nat) {r ε : Rat}
    (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ (k + 1) ≤ factorial (k + 1) * ε) {D : Nat → Option Nat} : Derives D X (X.many n (2 * k)) .le ε :=
  .upper (s := .le) nofun (fun _ _ h => h)
    (.union_sets t.noise shows (sets (k + 1) (List.range t.count)) (A := fun s _ => 2 * k < fired n s) fun s l E of many =>
      t.counted ▸ exists_set two (by rw [(t.shows of).1, ← only]; exact many))
    (t.sets_le total small)

include t in
/-- **The upper end for `blossom`** on what it sees of the detectors of the part, however many they are: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ V`.  It has an answer if at most
64 of them fire, and more need 33 edges. -/
theorem upper_end_few {V r ε : Rat} (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (order : B.graph.Perm G') (h : Blossoms M B turns p)
    (count : C.detectors.length = n) (size : B.detectors = n) (two : ∀ g ∈ t.edges, g.D.length ≤ 2)
    (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ 33 ≤ factorial 33 * ε) (le : U + ε ≤ V) :
    Derives (blossom M B turns p) X X.noneOrOther .le V :=
  .promise_rest (S := atMost n 64) (R := fun T => ¬ X.agree B.graph T ∨ 64 < fired n (X.seen T)) (blossom_computes h.toClosedBlossoms) (size ▸ blossom_spec h)
    (fun T fine => ⟨count ▸ shows.small T, Nat.not_lt.1 fun many => fine (.inr many)⟩)
    (fun T fine _ ⟨x, best, e⟩ not => fine (.inl fun same => not (e.trans (congrArg _ (same x best)))))
    (.union_le (table_step t shows (fun s => by rw [only, Nat.and_assoc, Nat.and_self]) order) (many_step t shows only two 32 total small) le)

/-- H-union over no sets at all: what the decoder sees is always the syndrome of some edges. -/
theorem reach_step (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (inside : ∀ g ∈ t.edges, Reaches B.graph g.dets)
    {D : Nat → Option Nat} : Derives D X (fun T _ => ¬ Reaches B.graph (X.seen T)) .le 0 :=
  .union_sets t.noise shows [] (A := fun s _ => ¬ Reaches B.graph s) fun s _ E of not =>
    absurd (.of_edges inside ⟨E, (t.shows of).1.trans (only s).symm⟩) not

include t in
/-- **The upper end for `blossom` on every graph**, however many detectors it has: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ V`. -/
theorem upper_end_closed {V r ε : Rat} (shows : C.Shows X look) (only : ∀ s, look s = s &&& part) (order : B.graph.Perm G')
    (h : ClosedBlossoms M B turns p) (size : B.detectors = n) (inside : ∀ g ∈ t.edges, Reaches B.graph g.dets) (two : ∀ g ∈ t.edges, g.D.length ≤ 2)
    (total : rsum (List.range t.count) t.price ≤ r) (small : r ^ 33 ≤ factorial 33 * ε) (le : U + ε ≤ V) :
    Derives (blossom M B turns p) X X.noneOrOther .le V :=
  .promise_rest (S := ofErrors B.graph n 64) (R := fun T => ¬ X.agree B.graph T ∨ 64 < fired n (X.seen T) ∨ ¬ Reaches B.graph (X.seen T))
    (blossom_computes h) (size ▸ blossom_closed h)
    (fun T fine => ⟨Classical.byContradiction fun not => fine (.inr (.inr not)), Nat.not_lt.1 fun many => fine (.inr (.inl many))⟩)
    (fun T fine _ ⟨x, best, e⟩ not => fine (.inl fun same => not (e.trans (congrArg _ (same x best)))))
    (.union_le (table_step t shows (fun s => by rw [only, Nat.and_assoc, Nat.and_self]) order)
      (.union_le (many_step t shows only two 32 total small) (reach_step t shows only inside) (by rw [Rat.add_zero]; exact Rat.le_refl)) le)

end
end LerProof
