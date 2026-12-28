import LerProof.Cover
import LerProof.Indep
import LerProof.SoundCluster
/-!
# Lists of logical operators, checked by the kernel

`cluster_certificate` proves how many irreducible logical operators of each size there are at most.  For a union bound that
charges each operator its own prices (`Cover`), the operators themselves are needed.  A certificate lists all operators with
`w` edges of the larger graph, the one with the extra edges that the symmetries need.  The kernel checks

* that each entry of the list is an irreducible logical operator (`opOk`): its edges are in ascending order, together they
  flip no detector but some observable, and the detector masks of its edges without the first one are independent
  (`Indep`), so no smaller part flips no detector;
* that the entries are different: their masks ascend (`opsOk`);
* that the list is complete (`edgesOk`).  The search from a start edge has found the exact number of operators through this
  edge, and a symmetry takes the edge to every edge that the start edge reaches.  So for each edge the list must have as
  many operators through it as the search says; if it has, each operator through the edge is one of them (`partners`).
  The kernel counts the operators through all edges at once, in one number with 32 bits for each edge (`histOf`).

`sizeOk` is the test for one size, and `listed_of_ok` says what it proves.  The second half has the cost of a list of
operators as a whole number over a power of the denominator (`termOf`, `cost_of_sum`), and the bounds on the logical error
rate that follow (`bound_ones`, `bound_weights`).  Nothing here depends on how the list was found.
-/
namespace LerProof
open DecoderProof
namespace Listed

/-- Both parts of a test have succeeded. -/
private theorem and_true {a b : Bool} (h : (a &&! b) = true) : a = true ∧ b = true := by
  cases a
  · cases h
  · exact ⟨rfl, h⟩

/-! ## One operator -/

/-- The number of entries of a list. -/
noncomputable def count {α : Type} (l : List α) : Nat := List.rec 0 (fun _ _ n => Nat.succ n) l

theorem count_eq {α : Type} (l : List α) : count l = l.length := by
  induction l with
  | nil => rfl
  | cons a l ih => show Nat.succ (count l) = _; rw [ih]; rfl

/-- The entries ascend from `lo` on and are below `n`. -/
noncomputable def ascOk (n : Nat) (F : List Nat) : Nat → Bool :=
  List.rec (fun _ => true) (fun i _ next lo => Nat.ble lo i &&! (Nat.ble (Nat.succ i) n &&! next (Nat.succ i))) F

theorem asc_sound {n : Nat} {F : List Nat} {lo : Nat} (h : ascOk n F lo = true) : F.Nodup ∧ ∀ i ∈ F, lo ≤ i ∧ i < n := by
  induction F generalizing lo with
  | nil => exact ⟨List.nodup_nil, by simp⟩
  | cons i F ih =>
    obtain ⟨low, h⟩ := and_true h
    obtain ⟨high, rest⟩ := and_true h
    obtain ⟨nodup, all⟩ := ih rest
    have low := Nat.le_of_ble_eq_true low
    have high := Nat.le_of_ble_eq_true high
    refine ⟨List.nodup_cons.2 ⟨fun mem => ?_, nodup⟩, fun j hj => ?_⟩
    · have := (all i mem).1; omega
    · rcases List.mem_cons.1 hj with rfl | hj
      · exact ⟨low, high⟩
      · have := all j hj; omega

/-- The detector masks of the edges of a list. -/
noncomputable def masksOf (mark : Nat → Nat) (m : Nat) (R : List Nat) : List Nat :=
  List.rec [] (fun i _ r => List.cons (Nat.mod (mark i) (Nat.pow 2 m)) r) R

private theorem masksOf_eq (mark : Nat → Nat) (m : Nat) (R : List Nat) : masksOf mark m R = R.map fun i => mark i % 2 ^ m := by
  induction R with
  | nil => rfl
  | cons i R ih => show (mark i % 2 ^ m) :: masksOf mark m R = _; rw [ih]; rfl

/-- A list without its first entry. -/
noncomputable def restOf (F : List Nat) : List Nat := List.rec [] (fun _ R _ => R) F

/-- **The test for one operator**: the edges `F` are an irreducible logical operator with `w` edges of a graph with `n` edges
and `m` detectors, whose edge number `i` flips the detectors and observables in the mask `mark i`. -/
noncomputable def opOk (mark : Nat → Nat) (m n w : Nat) (F : List Nat) : Bool :=
  ascOk n F 0 &&! (Nat.beq (count F) w &&! force (xorOver F mark) fun x =>
    Nat.beq (Nat.mod x (Nat.pow 2 m)) 0 &&! (Nat.ble 1 (Nat.shiftRight x m) &&!
      Indep.indepOk (masksOf mark m (restOf F)) []))

/-- What a part of a list flips, as a choice among the masks of the list. -/
private theorem xor_filter (g : Nat → Nat) (m : Nat) (L : List Nat) (y : Choice) :
    xorOver (L.filter y) g % 2 ^ m = pick (L.map fun i => g i % 2 ^ m) (fun k => y (L.getD k 0)) := by
  induction L with
  | nil => exact Nat.zero_mod _
  | cons a L ih =>
    rw [List.map_cons, pick]
    simp only [List.getD_cons_zero, List.getD_cons_succ]
    rw [← ih, List.filter_cons]
    by_cases ha : y a = true
    · rw [if_pos ha, if_pos ha]
      show (g a ^^^ xorOver (L.filter y) g) % 2 ^ m = _
      rw [Nat.xor_mod_two_pow]
    · rw [if_neg ha, if_neg ha, Nat.zero_xor]

variable {mark : Nat → Nat} {m n : Nat} {G : Graph}

/-- A part of an operator that does not have its first edge and flips no detector is empty. -/
private theorem none_without_first (marks : Symmetry.eachOk (Symmetry.markOk mark m) n G 0 = true) {a : Nat} {R : List Nat}
    (nodup : (a :: R).Nodup) (inside : ∀ i ∈ a :: R, i < G.length)
    (indep : Indep.indepOk (R.map fun i => mark i % 2 ^ m) [] = true) {y : Choice}
    (part : ∀ i, y i = true → picked (a :: R) i = true) (first : y a = false) (closed : G.syndrome y = 0) : y = quiet := by
  have e : y = picked (R.filter y) := funext fun i => by
    rw [Bool.eq_iff_iff]
    constructor
    · intro hi
      have mem := part i hi
      simp only [picked, List.contains_eq_mem, decide_eq_true_eq, List.mem_cons, List.mem_filter] at mem ⊢
      rcases mem with rfl | mem
      · rw [first] at hi; cases hi
      · exact ⟨mem, hi⟩
    · intro hi
      simp only [picked, List.contains_eq_mem, decide_eq_true_eq, List.mem_filter] at hi
      exact hi.2
  have nodupR := (List.nodup_cons.1 nodup).2
  rw [e, Symmetry.syndrome_of_marks marks (nodupR.filter _)
    (fun i hi => inside i (List.mem_cons_of_mem a (List.mem_filter.1 hi).1)), xor_filter] at closed
  have none := Indep.indep_sound indep closed
  funext i
  cases hi : y i
  · rfl
  · exfalso
    have mem := part i hi
    simp only [picked, List.contains_eq_mem, decide_eq_true_eq, List.mem_cons] at mem
    rcases mem with rfl | mem
    · rw [first] at hi; cases hi
    · obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem mem
      have := none k (by simpa using hk)
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, Option.getD_some, hi] at this
      cases this

/-- **An entry that passes the test is an irreducible logical operator.** -/
theorem logical_of_ok (marks : Symmetry.eachOk (Symmetry.markOk mark m) n G 0 = true) {w : Nat} {F : List Nat}
    (h : opOk mark m n w F = true) : F.Nodup ∧ (∀ i ∈ F, i < G.length) ∧ F.length = w ∧ G.Logical (picked F) := by
  obtain ⟨asc, h⟩ := and_true h
  obtain ⟨len, h⟩ := and_true h
  rw [force_eq] at h
  obtain ⟨closed, h⟩ := and_true h
  obtain ⟨flips, indep⟩ := and_true h
  obtain ⟨nodup, below⟩ := asc_sound asc
  have size := Symmetry.length_of_each marks
  have inside : ∀ i ∈ F, i < G.length := fun i hi => size ▸ (below i hi).2
  have closed : G.syndrome (picked F) = 0 := by
    rw [Symmetry.syndrome_of_marks marks nodup inside]; exact Nat.eq_of_beq_eq_true closed
  have flips : G.observables (picked F) ≠ 0 := by
    rw [Symmetry.observables_of_marks marks nodup inside]
    have := Nat.le_of_ble_eq_true flips
    exact Nat.ne_of_gt this
  refine ⟨nodup, inside, (count_eq F).symm.trans (Nat.eq_of_beq_eq_true len),
    fun i hi => inside i (by simpa [picked] using hi), closed, flips, fun y part hy => ?_⟩
  cases F with
  | nil => exact .inl (funext fun i => by
      cases hi : y i
      · rfl
      · have := part i hi; simp [picked] at this)
  | cons a R =>
    have indep : Indep.indepOk (R.map fun i => mark i % 2 ^ m) [] = true := masksOf_eq mark m R ▸ indep
    cases first : y a
    · exact .inl (none_without_first marks nodup inside indep part first hy)
    · right
      have other : (fun i => picked (a :: R) i && !y i) = fun i => picked (a :: R) i ^^ y i := funext fun i => by
        cases hi : y i
        · simp
        · simp [part i hi]
      have none := none_without_first marks nodup inside indep (y := fun i => picked (a :: R) i && !y i)
        (fun i hi => by simp only [Bool.and_eq_true] at hi; exact hi.1) (by simp [first])
        (by rw [other, Graph.syndrome_xor, closed, hy]; rfl)
      funext i
      have := congrFun none i
      cases hp : picked (a :: R) i
      · cases hi : y i
        · rfl
        · rw [part i hi] at hp; cases hp
      · simpa [hp, quiet] using this

/-! ## A list of operators -/

/-- The mask of the edges of a list. -/
noncomputable def keyOf (F : List Nat) : Nat := List.rec 0 (fun i _ s => Nat.xor (Nat.pow 2 i) s) F

private theorem keyOf_eq (F : List Nat) : keyOf F = flips F := by
  induction F with
  | nil => rfl
  | cons i F ih => show 2 ^ i ^^^ keyOf F = _; rw [ih]; rfl

/-- The bits of the mask are the edges. -/
private theorem testBit_key {F : List Nat} (nodup : F.Nodup) : (keyOf F).testBit = picked F := funext fun c => by
  rw [keyOf_eq, testBit_flips nodup]; simp [picked]

/-- **The test for the entries of a list**: each is an irreducible logical operator with `w` edges, and their masks ascend
from `prev` on. -/
noncomputable def opsOk (mark : Nat → Nat) (m n w : Nat) (ops : List (List Nat)) : Nat → Bool :=
  List.rec (fun _ => true) (fun F _ next prev =>
    opOk mark m n w F &&! force (keyOf F) fun k => Nat.ble (Nat.succ prev) k &&! next k) ops

theorem ops_sound {w : Nat} {ops : List (List Nat)} {prev : Nat} (h : opsOk mark m n w ops prev = true) :
    (∀ F ∈ ops, opOk mark m n w F = true) ∧ (ops.map keyOf).Pairwise (· < ·) ∧ ∀ F ∈ ops, prev < keyOf F := by
  induction ops generalizing prev with
  | nil => exact ⟨by simp, List.Pairwise.nil, by simp⟩
  | cons F ops ih =>
    obtain ⟨ok, h⟩ := and_true h
    rw [force_eq] at h
    obtain ⟨lt, rest⟩ := and_true h
    obtain ⟨all, sorted, above⟩ := ih rest
    have lt : prev < keyOf F := Nat.le_of_ble_eq_true lt
    refine ⟨List.forall_mem_cons.2 ⟨ok, all⟩, ?_, List.forall_mem_cons.2 ⟨lt, fun F' hF => Nat.lt_trans lt (above F' hF)⟩⟩
    rw [List.map_cons]
    refine List.pairwise_cons.2 ⟨fun k hk => ?_, sorted⟩
    obtain ⟨F', hF, rfl⟩ := List.mem_map.1 hk
    exact above F' hF

/-- Add `2 ^ (32 * i)` for each edge `i` of the list. -/
noncomputable def addOp (F : List Nat) (acc : Nat) : Nat :=
  List.rec acc (fun i _ a => Nat.add (Nat.pow 2 (Nat.mul 32 i)) a) F

private theorem addOp_eq (F : List Nat) (acc : Nat) : addOp F acc = (F.map fun j => 2 ^ (32 * j)).sum + acc := by
  induction F with
  | nil => simp [addOp]
  | cons i F ih =>
    show 2 ^ (32 * i) + addOp F acc = _
    rw [ih, List.map_cons, List.sum_cons, Nat.add_assoc]

/-- **How many entries of the list go through each edge**, as one number with 32 bits for each edge. -/
noncomputable def histOf (ops : List (List Nat)) : Nat → Nat :=
  List.rec (fun acc => acc) (fun F _ next acc => force (addOp F acc) next) ops

private theorem histOf_eq (ops : List (List Nat)) (acc : Nat) :
    histOf ops acc = (ops.flatten.map fun j => 2 ^ (32 * j)).sum + acc := by
  induction ops generalizing acc with
  | nil => simp [histOf]
  | cons F ops ih =>
    show force (addOp F acc) (histOf ops) = _
    rw [force_eq, ih, addOp_eq, List.flatten_cons, List.map_append, List.sum_append]
    omega

/-- Digit `i` of a sum of powers tells how often the exponent `i` occurs, if there are not too many summands. -/
private theorem digit_powers {l : List Nat} (few : l.length < 2 ^ 32) (i : Nat) :
    Forest.digit (l.map fun j => 2 ^ (32 * j)).sum i = l.count i := by
  rw [show Forest.digit (l.map fun j => 2 ^ (32 * j)).sum i = lane 32 (l.map fun j => 2 ^ (32 * j)).sum i by
    rw [Forest.digit, lane, Nat.shiftRight_eq_div_pow]]
  induction l generalizing i with
  | nil => simp [lane]
  | cons j l ih =>
    have ih (i : Nat) := ih (by simp at few; omega) i
    have one (i : Nat) : lane 32 (2 ^ (32 * j)) i = if j = i then 1 else 0 := by
      have := lane_single (k := 32) (c := 1) (by decide) j i
      rw [Nat.shiftLeft_eq, Nat.one_mul] at this
      simp only [this, eq_comm]
    have sum (i : Nat) : lane 32 (2 ^ (32 * j)) i + lane 32 (l.map fun j => 2 ^ (32 * j)).sum i = (j :: l).count i := by
      rw [one, ih, List.count_cons, Nat.add_comm]; simp
    rw [List.map_cons, List.sum_cons, lane_add fun i => ?_, sum]
    rw [sum]; exact Nat.lt_of_le_of_lt List.count_le_length few

private theorem count_nodup {F : List Nat} (nodup : F.Nodup) (y : Nat) : F.count y = if F.contains y then 1 else 0 := by
  induction F with
  | nil => rfl
  | cons a F ih =>
    obtain ⟨ha, hF⟩ := List.nodup_cons.1 nodup
    rw [List.count_cons, ih hF]
    by_cases e : a = y
    · subst e; simp [ha]
    · simp [e, Ne.symm e]

/-- An edge occurs in the lists as often as there are lists that have it, if no list has it twice. -/
private theorem count_flatten {ops : List (List Nat)} (nodup : ∀ F ∈ ops, F.Nodup) (y : Nat) :
    ops.flatten.count y = (ops.filter (·.contains y)).length := by
  induction ops with
  | nil => rfl
  | cons F ops ih =>
    have one := count_nodup (nodup F (by simp)) y
    rw [List.flatten_cons, List.count_append, ih fun F' hF' => nodup F' (List.mem_cons_of_mem F hF'), one, List.filter_cons]
    cases F.contains y <;> simp <;> omega

/-- All entries together, if each has `w` edges. -/
private theorem length_flatten {ops : List (List Nat)} {w : Nat} (lens : ∀ F ∈ ops, F.length = w) :
    ops.flatten.length = ops.length * w := by
  induction ops with
  | nil => simp
  | cons F ops ih =>
    rw [List.flatten_cons, List.length_append, ih fun F' hF' => lens F' (List.mem_cons_of_mem F hF'), lens F (by simp),
      List.length_cons, Nat.succ_mul, Nat.add_comm]

/-- The number of operators through the edge `y` that the search from the first start edge that reaches `y` has found. -/
noncomputable def needAt (starts : List Orbits.Start) (w y : Nat) : Nat :=
  List.rec (Nat.pow 2 32) (fun s _ rest =>
    if! (Nat.beq (Nat.land (Nat.shiftRight (Orbits.Start.reach s) y) 1) 1) then Forest.digit (Orbits.Start.value s) w
    else rest) starts

private theorem bit_eq (x y : Nat) : Nat.beq (Nat.land (Nat.shiftRight x y) 1) 1 = x.testBit y := by
  rw [Nat.testBit_eq_decide_div_mod_eq, show Nat.land (Nat.shiftRight x y) 1 = x >>> y &&& 1 from rfl,
    Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow, Bool.eq_iff_iff, Nat.beq_eq, decide_eq_true_eq]

private theorem needAt_spec {starts : List Orbits.Start} {y : Nat} (reach : ∃ s ∈ starts, s.reach.testBit y = true)
    (w : Nat) : ∃ s ∈ starts, s.reach.testBit y = true ∧ needAt starts w y = Forest.digit s.value w := by
  induction starts with
  | nil => obtain ⟨s, hs, _⟩ := reach; cases hs
  | cons s starts ih =>
    have step : needAt (s :: starts) w y = if s.reach.testBit y = true then Forest.digit s.value w else needAt starts w y := by
      show (Bool.rec (needAt starts w y) (Forest.digit s.value w)
        (Nat.beq (Nat.land (Nat.shiftRight s.reach y) 1) 1) : Nat) = _
      rw [bit_eq]; cases s.reach.testBit y <;> rfl
    by_cases here : s.reach.testBit y = true
    · exact ⟨s, by simp, here, by rw [step, if_pos here]⟩
    · obtain ⟨t, ht, r⟩ := reach
      obtain ⟨u, hu, ru, e⟩ := ih ⟨t, by
        rcases List.mem_cons.1 ht with rfl | ht
        · exact absurd r here
        · exact ht, r⟩
      exact ⟨u, List.mem_cons_of_mem s hu, ru, by rw [step, if_neg here, e]⟩

/-- **The test for the edges**: the list has enough operators through each of the `n` edges. -/
noncomputable def edgesOk (starts : List Orbits.Start) (w hist n : Nat) : Bool :=
  Nat.rec true (fun y rest => Nat.ble (needAt starts w y) (Forest.digit hist y) &&! rest) n

private theorem edges_sound {starts : List Orbits.Start} {w hist n : Nat} (h : edgesOk starts w hist n = true) :
    ∀ y < n, needAt starts w y ≤ Forest.digit hist y := by
  induction n with
  | zero => intro y hy; cases hy
  | succ n ih =>
    obtain ⟨here, rest⟩ := and_true h
    intro y hy
    rcases Nat.lt_succ_iff_lt_or_eq.1 hy with lt | rfl
    · exact ih rest y lt
    · exact Nat.le_of_ble_eq_true here

/-- **The test for a list of all operators with `w` edges.** -/
noncomputable def listOk (mark : Nat → Nat) (m n : Nat) (starts : List Orbits.Start) (w : Nat) (ops : List (List Nat)) :
    Bool :=
  opsOk mark m n w ops 0 &&! (Nat.ble (Nat.succ (Nat.mul (count ops) w)) (Nat.pow 2 32) &&!
    force (histOf ops 0) fun hist => edgesOk starts w hist n)

/-- What the checks of `cluster_certificate` say about a graph `G` with the extra edges `extra`, as far as the lists need
it: the table of the marks, the start edges and their searches. -/
structure Setting (X : Forest.Layout) (G extra : Graph) (m n : Nat) (mark : Nat → Nat) (starts : List Orbits.Start) :
    Prop where
  marks : Symmetry.eachOk (Symmetry.markOk mark m) n (G ++ extra) 0 = true
  orbits : Orbits G extra m starts
  searches : ∃ g, Cluster.Searches X (G ++ extra) g starts
  ways : ∃ (l : Nat) (b : Nat → Nat), ∀ r ≤ l, (G ++ extra).Closes r (b r)
  degree : ∃ d, ∀ c, (tot (G ++ extra).length fun j => (((G ++ extra).detsAt j).testBit c).toNat) ≤ d + 1

/-- **A list that passes the test has all irreducible logical operators with `w` edges** of the graph with the extra edges,
for each size `w` up to which the searches have gone. -/
theorem listed_of_ok {X : Forest.Layout} {extra : Graph} {starts : List Orbits.Start}
    (S : Setting X G extra m n mark starts) {w : Nat} (hw : w ≤ X.W) {ops : List (List Nat)}
    (ok : listOk mark m n starts w ops = true) : (G ++ extra).Listed w ops := by
  obtain ⟨entries, h⟩ := and_true ok
  obtain ⟨few, edges⟩ := and_true h
  rw [force_eq] at edges
  obtain ⟨all, sorted, -⟩ := ops_sound entries
  have logical (F : List Nat) (hF : F ∈ ops) := logical_of_ok S.marks (all F hF)
  have size (F : List Nat) (hF : F ∈ ops) : (G ++ extra).size (picked F) = w := by
    obtain ⟨nodup, inside, len, -⟩ := logical F hF
    rw [← len, ← tot_flips_toNat nodup inside, Graph.size]
    exact tot_congr fun c _ => by rw [testBit_flips nodup]; simp [picked]
  refine ⟨fun F hF => ⟨(logical F hF).1, (logical F hF).2.1⟩, fun z hz hsize => ?_⟩
  -- an edge of `z`, and a start edge that reaches it
  obtain ⟨y, hy⟩ : ∃ y, z y = true := Classical.byContradiction fun none => hz.flips (by
    rw [show z = quiet from funext fun y => Bool.eq_false_iff.2 fun hy => none ⟨y, hy⟩, Graph.observables_eq, pick_quiet])
  have inside := hz.inside y hy
  obtain ⟨s, hs, reach, need⟩ := needAt_spec (S.orbits.cover y inside) w
  obtain ⟨τ, hτ, rfl⟩ := (S.orbits.right s hs).images _ reach
  obtain ⟨g, searches⟩ := S.searches
  obtain ⟨l, b, ways⟩ := S.ways
  obtain ⟨d, degree⟩ := S.degree
  obtain ⟨⟨N, small, finds⟩, -⟩ := searches s hs
  have through := Forest.through_of_search finds small ways degree w
  rw [Forest.countOf, if_pos hw] at through
  obtain ⟨𝓜, short, -, mem⟩ := through.move hτ S.orbits.small (S.orbits.right s hs).inside
  -- the entries through this edge
  have nodups : ∀ F ∈ ops, F.Nodup := fun F hF => (logical F hF).1
  have length : ops.flatten.length < 2 ^ 32 := by
    have total := length_flatten fun F hF => (logical F hF).2.2.1
    have := Nat.le_of_ble_eq_true few
    rw [show Nat.succ (Nat.mul (count ops) w) = ops.length * w + 1 by rw [count_eq]; rfl,
      show Nat.pow 2 32 = 2 ^ 32 from rfl] at this
    omega
  have enough : 𝓜.length ≤ ((ops.filter (·.contains (τ s.edge))).map keyOf).length := by
    have := edges_sound edges (τ s.edge) (Symmetry.length_of_each S.marks ▸ inside)
    rw [need, histOf_eq, Nat.add_zero, digit_powers length, count_flatten nodups] at this
    rw [List.length_map]
    exact Nat.le_trans short this
  have partner := partners (R := fun (k : Nat) (M : List Nat) => k.testBit = picked M)
    (fun k k' M h h' => Nat.eq_of_testBit_eq fun i => by rw [h, h'])
    (l := (ops.filter (·.contains (τ s.edge))).map keyOf) (k := 𝓜)
    ((sorted.imp Nat.ne_of_lt).sublist ((List.filter_sublist).map keyOf)) fun k hk => by
      obtain ⟨F, hF, rfl⟩ := List.mem_map.1 hk
      obtain ⟨hF, has⟩ := List.mem_filter.1 hF
      obtain ⟨M, hM, e⟩ := mem (picked F) (logical F hF).2.2.2 has (size F hF)
      exact ⟨M, hM, (testBit_key (nodups F hF)).trans e⟩
  obtain ⟨M, hM, e⟩ := mem z hz hy hsize
  obtain ⟨k, hk, r⟩ := (partner.2 enough).1 M hM
  obtain ⟨F, hF, rfl⟩ := List.mem_map.1 hk
  have hF := (List.mem_filter.1 hF).1
  exact ⟨F, hF, e.trans (r.symm.trans (testBit_key (nodups F hF)))⟩

/-- The entries of a list that passes the test have `w` edges. -/
theorem lengths_of_ok {X : Forest.Layout} {extra : Graph} {starts : List Orbits.Start}
    (S : Setting X G extra m n mark starts) {w : Nat} {ops : List (List Nat)} (ok : listOk mark m n starts w ops = true) :
    ∀ F ∈ ops, F.length = w := fun F hF =>
  (logical_of_ok S.marks ((ops_sound (and_true ok).1).1 F hF)).2.2.1

/-- The entries of a list whose edges are all below `N`. -/
def owned (N : Nat) (ops : List (List Nat)) : List (List Nat) := ops.filter fun F => F.all fun i => decide (i < N)

/-- The operators of the graph itself are those of the larger graph that have no extra edge. -/
theorem own_of_listed {extra : Graph} {w : Nat} {ops : List (List Nat)} (h : (G ++ extra).Listed w ops) :
    G.Listed w (owned G.length ops) := by
  refine ⟨fun F hF => ?_, fun z hz size => ?_⟩
  · obtain ⟨hF, inside⟩ := List.mem_filter.1 hF
    exact ⟨(h.1 F hF).1, by simpa using inside⟩
  · obtain ⟨larger, same⟩ := hz.append (extra := extra)
    obtain ⟨F, hF, rfl⟩ := h.2 z larger (same.trans size)
    refine ⟨F, List.mem_filter.2 ⟨hF, ?_⟩, rfl⟩
    simpa using fun i hi => hz.inside i (by simpa [picked] using hi)

/-! ## The cost of a list

The products of the prices of the sets in `covers wt F θ` add up to a whole number over `den ^ F.length` (`costNum`).  The
kernel computes these numbers for all `θ' ≤ θ` at once, one row for each edge of `F` (`rowOf`).
-/

/-- The cost of the sets `covers wt F t`, times `den ^ F.length`, if the price of `i` is `a i / den`. -/
def costNum (a wt : Nat → Nat) (den : Nat) : List Nat → Nat → Nat
  | [], 0 => 1
  | [], _ + 1 => 0
  | _ :: F, 0 => den * costNum a wt den F 0
  | i :: F, t + 1 => a i * costNum a wt den F (t + 1 - wt i) + den * costNum a wt den F (t + 1)

theorem costNum_eq {price : Nat → Rat} {a : Nat → Nat} (wt : Nat → Nat) {den : Nat} (hden : 0 < den) {F : List Nat}
    (h : ∀ i ∈ F, price i = (a i : Rat) / den) (t : Nat) :
    rsum (covers wt F t) (wgt price) = (costNum a wt den F t : Rat) / ((den ^ F.length : Nat) : Rat) := by
  have d0 : (den : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hden)
  have pos (k : Nat) : ((den ^ k : Nat) : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 (Nat.pow_pos hden))
  induction F generalizing t with
  | nil =>
    cases t with
    | zero => simp only [covers, costNum, rsum_cons, rsum_nil, wgt, List.length_nil, Nat.pow_zero]; grind
    | succ t => simp only [covers, costNum, rsum_nil, List.length_nil, Nat.pow_zero]; grind
  | cons i F ih =>
    have hi := h i (by simp)
    have ih (t : Nat) := ih (fun j hj => h j (by simp [hj])) t
    have p := pos F.length
    cases t with
    | zero =>
      have first := ih 0
      rw [show covers wt F 0 = [[]] by cases F <;> rfl] at first
      rw [show covers wt (i :: F) 0 = [[]] from rfl, first, costNum, List.length_cons, Nat.pow_succ, Rat.natCast_mul,
        Rat.natCast_mul]
      generalize ((den ^ F.length : Nat) : Rat) = P at *
      grind
    | succ t =>
      rw [covers, rsum_append, rsum_map]
      simp only [wgt]
      rw [rsum_mul, ih, ih, hi, costNum, List.length_cons, Nat.pow_succ, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul,
        Rat.natCast_mul]
      generalize ((den ^ F.length : Nat) : Rat) = P at *
      grind

/-- `w` copies of `x` before the list `l`. -/
noncomputable def padded (w x : Nat) (l : List Nat) : List Nat := Nat.rec l (fun _ r => List.cons x r) w

private theorem padded_eq (w x : Nat) (l : List Nat) : padded w x l = List.replicate w x ++ l := by
  induction w with
  | zero => rfl
  | succ w ih => show x :: padded w x l = _; rw [ih]; rfl

/-- The same list, written out: the kernel computes all its entries before it goes on. -/
noncomputable def strict {β : Type} (l : List Nat) : (List Nat → β) → β :=
  List.rec (fun k => k []) (fun x _ next k => next fun r => k (x :: r)) l

private theorem strict_eq {β : Type} (l : List Nat) (k : List Nat → β) : strict l k = k l := by
  induction l generalizing k with
  | nil => rfl
  | cons x l ih => show strict l (fun r => k (x :: r)) = _; rw [ih]

/-- The entries `a * z + den * x` for `x` in the first list and `z` at the same place in the second one. -/
noncomputable def mixed (a den : Nat) (o : List Nat) : List Nat → List Nat :=
  List.rec (fun _ => []) (fun x _ next s =>
    List.rec [] (fun z s' _ => force (Nat.add (Nat.mul a z) (Nat.mul den x)) fun v => List.cons v (next s')) s) o

private theorem mixed_eq (a den : Nat) (o s : List Nat) :
    mixed a den o s = List.zipWith (fun x z => a * z + den * x) o s := by
  induction o generalizing s with
  | nil => rfl
  | cons x o ih =>
    cases s with
    | nil => rfl
    | cons z s =>
      show force (Nat.add (Nat.mul a z) (Nat.mul den x)) (fun v => List.cons v (mixed a den o s)) = _
      rw [force_eq, ih]; rfl

/-- The row of `i :: F` from the row of `F`: entry `t` is `a * old (t - w) + den * old t`, and entry 0 is `den * old 0`. -/
noncomputable def stepRow (a w den : Nat) (row : List Nat) : List Nat :=
  List.rec [] (fun o₀ rest _ => force (Nat.mul den o₀) fun v => List.cons v (mixed a den rest (padded w o₀ rest))) row

/-- The numbers `costNum a wt den F t` for `t = 0 … θ`. -/
noncomputable def rowOf (a wt : Nat → Nat) (den θ : Nat) (F : List Nat) : List Nat :=
  List.rec (List.cons 1 (padded θ 0 [])) (fun i _ row => strict (stepRow (a i) (wt i) den row) fun r => r) F

/-- The last entry of a list. -/
noncomputable def lastOf (l : List Nat) : Nat := List.rec 0 (fun x rest r => List.rec x (fun _ _ _ => r) rest) l

private theorem lastOf_append (l : List Nat) (x : Nat) : lastOf (l ++ [x]) = x := by
  induction l with
  | nil => rfl
  | cons y l ih =>
    cases l with
    | nil => rfl
    | cons z l => exact ih

private theorem range_first (θ : Nat) (A : Nat → Nat) :
    (List.range (θ + 1)).map A = A 0 :: (List.range θ).map fun j => A (j + 1) := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]; rfl

private theorem stepRow_eq (a w den θ : Nat) (A : Nat → Nat) :
    stepRow a w den ((List.range (θ + 1)).map A)
      = (List.range (θ + 1)).map fun t => if t = 0 then den * A 0 else a * A (t - w) + den * A t := by
  rw [range_first, range_first]
  show force (Nat.mul den (A 0)) (fun v => List.cons v (mixed a den ((List.range θ).map fun j => A (j + 1))
    (padded w (A 0) ((List.range θ).map fun j => A (j + 1))))) = _
  rw [force_eq, mixed_eq, padded_eq]
  simp only [if_true, Nat.add_one_ne_zero, if_false]
  congr 1
  refine List.ext_getElem (by simp) fun j h₁ h₂ => ?_
  have hj : j < θ := by simpa using h₂
  rw [List.getElem_zipWith, List.getElem_map, List.getElem_range, List.getElem_map, List.getElem_range,
    List.getElem_append]
  by_cases small : j < w
  · rw [dif_pos (by simpa using small), List.getElem_replicate, show j + 1 - w = 0 by omega]
  · rw [dif_neg (by simpa using small), List.getElem_map, List.getElem_range, List.length_replicate,
      show j + 1 - w = j - w + 1 by omega]

theorem rowOf_eq (a wt : Nat → Nat) (den θ : Nat) (F : List Nat) :
    rowOf a wt den θ F = (List.range (θ + 1)).map (costNum a wt den F) := by
  induction F with
  | nil =>
    show 1 :: padded θ 0 [] = _
    rw [range_first, padded_eq, List.append_nil]
    congr 1
    refine List.ext_getElem (by simp) fun j h₁ h₂ => ?_
    rw [List.getElem_replicate, List.getElem_map]; rfl
  | cons i F ih =>
    show strict (stepRow (a i) (wt i) den (rowOf a wt den θ F)) (fun r => r) = _
    rw [strict_eq, ih, stepRow_eq]
    refine List.map_congr_left fun t _ => ?_
    cases t with
    | zero => rfl
    | succ t => rfl

theorem lastOf_row (a wt : Nat → Nat) (den θ : Nat) (F : List Nat) :
    lastOf (rowOf a wt den θ F) = costNum a wt den F θ := by
  rw [rowOf_eq, List.range_succ, List.map_append]; exact lastOf_append _ _

/-- The sum of the weights of the edges of a list. -/
noncomputable def weightOf (wt : Nat → Nat) (F : List Nat) : Nat := List.rec 0 (fun i _ s => Nat.add (wt i) s) F

private theorem weightOf_eq (wt : Nat → Nat) (F : List Nat) : weightOf wt F = (F.map wt).sum := by
  induction F with
  | nil => rfl
  | cons i F ih => show wt i + weightOf wt F = _; rw [ih, List.map_cons, List.sum_cons]

/-- All edges of the list are below `N`. -/
noncomputable def insideOk (N : Nat) (F : List Nat) : Bool := List.rec true (fun i _ r => Nat.ble (Nat.succ i) N &&! r) F

private theorem insideOk_eq (N : Nat) (F : List Nat) : insideOk N F = F.all fun i => decide (i < N) := by
  induction F with
  | nil => rfl
  | cons i F ih =>
    show (Bool.rec false (insideOk N F) (Nat.ble (Nat.succ i) N) : Bool) = _
    rw [ih, List.all_cons]
    by_cases h : i < N
    · rw [Nat.ble_eq_true_of_le h, decide_eq_true h]; rfl
    · rw [show Nat.ble (Nat.succ i) N = false from Bool.eq_false_iff.2 fun e => h (Nat.le_of_ble_eq_true e),
        decide_eq_false h]; rfl

/-- **What one operator costs**, times `den ^ F.length`: nothing if it has an extra edge; else its edges must weigh at least
`⌈(weight - κ) / 2⌉` among those that occurred. -/
noncomputable def termOf (a wt : Nat → Nat) (den κ N : Nat) (F : List Nat) : Nat :=
  if! (insideOk N F) then
    force (Nat.div (Nat.succ (Nat.sub (weightOf wt F) κ)) 2) fun θ => lastOf (rowOf a wt den θ F)
  else 0

/-- **What the operators of a list cost together.** -/
noncomputable def sumOf (a wt : Nat → Nat) (den κ N : Nat) (ops : List (List Nat)) : Nat → Nat :=
  List.rec (fun acc => acc) (fun F _ next acc => force (Nat.add (termOf a wt den κ N F) acc) next) ops

theorem sumOf_eq (a wt : Nat → Nat) (den κ N : Nat) (ops : List (List Nat)) (acc : Nat) :
    sumOf a wt den κ N ops acc
      = acc + ((owned N ops).map fun F => costNum a wt den F (((F.map wt).sum - κ + 1) / 2)).sum := by
  induction ops generalizing acc with
  | nil => rfl
  | cons F ops ih =>
    show force (Nat.add (termOf a wt den κ N F) acc) (sumOf a wt den κ N ops) = _
    rw [force_eq, ih]
    show termOf a wt den κ N F + acc + _ = _
    have split : owned N (F :: ops) = if insideOk N F = true then F :: owned N ops else owned N ops := by
      rw [insideOk_eq]; exact List.filter_cons
    have term : termOf a wt den κ N F
        = if insideOk N F = true then costNum a wt den F (((F.map wt).sum - κ + 1) / 2) else 0 := by
      show (Bool.rec 0 (force (Nat.div (Nat.succ (Nat.sub (weightOf wt F) κ)) 2) fun θ => lastOf (rowOf a wt den θ F))
        (insideOk N F) : Nat) = _
      rw [force_eq, lastOf_row, weightOf_eq]
      cases insideOk N F <;> rfl
    rw [term, split]
    by_cases inside : insideOk N F = true
    · rw [if_pos inside, if_pos inside, List.map_cons, List.sum_cons]; omega
    · rw [if_neg inside, if_neg inside]; omega

/-- A sum of fractions with the same denominator. -/
private theorem rsum_fractions {α : Type} (l : List α) (f : α → Nat) (D : Rat) :
    rsum l (fun x => (f x : Rat) / D) = ((l.map f).sum : Nat) / D := by
  induction l with
  | nil => simp [Rat.div_def, Rat.zero_mul]
  | cons x l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]; simp only [Rat.div_def]; grind

/-- **The cost of the operators of a list that have no extra edge**, as a whole number over a power of the denominator.  The
table `a` has the numerators of the prices, and `wt` the weights of the edges. -/
theorem cost_of_sum {G : Graph} {price : Nat → Rat} {a wt : Nat → Nat} {den N w : Nat} (κ : Nat) (hden : 0 < den)
    (prices : ∀ i < N, price i = (a i : Rat) / den) (weights : ∀ i < N, G.weightAt i = wt i) {ops : List (List Nat)}
    (lens : ∀ F ∈ ops, F.length = w) :
    G.cost κ price (owned N ops) = (sumOf a wt den κ N ops 0 : Rat) / ((den ^ w : Nat) : Rat) := by
  rw [Graph.cost, rsum_flatMap, sumOf_eq, Nat.zero_add, ← rsum_fractions]
  refine rsum_congr fun F hF => ?_
  obtain ⟨hF, inside⟩ := List.mem_filter.1 hF
  have inside : ∀ i ∈ F, i < N := by simpa using inside
  rw [covers_congr (wt' := wt) fun i hi => weights i (inside i hi), Graph.need,
    List.map_congr_left (g := wt) fun i hi => weights i (inside i hi),
    costNum_eq wt hden (fun i hi => prices i (inside i hi)), lens F hF]

/-! ## A list in parts

The kernel keeps what it has computed until a check is finished, so a long list is checked in parts.  A part takes the mask
of the last operator, the counts for the edges and the cost so far, and hands on the new ones. -/

/-- The mask of the last operator of a list, or `prev` if there is none. -/
noncomputable def lastKey (ops : List (List Nat)) : Nat → Nat :=
  List.rec (fun prev => prev) (fun F _ next _ => force (keyOf F) next) ops

/-- The operators `ops` are right after the mask `key`, and they lead from the counts `hist` and the cost `sum` to the
state `key'`, `hist'`, `sum'`. -/
def Part (mark : Nat → Nat) (m n w : Nat) (a wt : Nat → Nat) (den κ N : Nat) (ops : List (List Nat))
    (key hist sum key' hist' sum' : Nat) : Prop :=
  opsOk mark m n w ops key = true ∧ lastKey ops key = key' ∧ histOf ops hist = hist' ∧ sumOf a wt den κ N ops sum = sum'

/-- **The test for a part of a list.** -/
noncomputable def partOk (mark : Nat → Nat) (m n w : Nat) (a wt : Nat → Nat) (den κ N : Nat) (ops : List (List Nat))
    (key hist sum key' hist' sum' : Nat) : Bool :=
  opsOk mark m n w ops key &&! (Nat.beq (lastKey ops key) key' &&! (Nat.beq (histOf ops hist) hist' &&!
    Nat.beq (sumOf a wt den κ N ops sum) sum'))

theorem part_of_ok (mark : Nat → Nat) (m n w : Nat) (a wt : Nat → Nat) (den κ N : Nat) (ops : List (List Nat))
    (key hist sum key' hist' sum' : Nat) (ok : partOk mark m n w a wt den κ N ops key hist sum key' hist' sum' = true) :
    Part mark m n w a wt den κ N ops key hist sum key' hist' sum' := by
  obtain ⟨h₁, ok⟩ := and_true ok
  obtain ⟨h₂, ok⟩ := and_true ok
  obtain ⟨h₃, h₄⟩ := and_true ok
  exact ⟨h₁, Nat.eq_of_beq_eq_true h₂, Nat.eq_of_beq_eq_true h₃, Nat.eq_of_beq_eq_true h₄⟩

private theorem opsOk_append {mark : Nat → Nat} {m n w : Nat} (A B : List (List Nat)) (prev : Nat)
    (hA : opsOk mark m n w A prev = true) (hB : opsOk mark m n w B (lastKey A prev) = true) :
    opsOk mark m n w (A ++ B) prev = true := by
  induction A generalizing prev with
  | nil => exact hB
  | cons F A ih =>
    obtain ⟨ok, h⟩ := and_true hA
    rw [force_eq] at h
    obtain ⟨lt, rest⟩ := and_true h
    have hB : opsOk mark m n w B (lastKey A (keyOf F)) = true := by
      have e : lastKey (F :: A) prev = lastKey A (keyOf F) := by
        show force (keyOf F) (lastKey A) = _
        rw [force_eq]
      rwa [e] at hB
    show (opOk mark m n w F &&! force (keyOf F) fun k => Nat.ble (Nat.succ prev) k &&! opsOk mark m n w (A ++ B) k) = true
    rw [force_eq, ok, lt, ih _ rest hB]

private theorem lastKey_append (A B : List (List Nat)) (prev : Nat) : lastKey (A ++ B) prev = lastKey B (lastKey A prev) := by
  induction A generalizing prev with
  | nil => rfl
  | cons F A ih =>
    show force (keyOf F) (lastKey (A ++ B)) = lastKey B (force (keyOf F) (lastKey A))
    rw [force_eq, force_eq, ih]

private theorem histOf_append (A B : List (List Nat)) (acc : Nat) : histOf (A ++ B) acc = histOf B (histOf A acc) := by
  induction A generalizing acc with
  | nil => rfl
  | cons F A ih =>
    show force (addOp F acc) (histOf (A ++ B)) = histOf B (force (addOp F acc) (histOf A))
    rw [force_eq, force_eq, ih]

private theorem sumOf_append (a wt : Nat → Nat) (den κ N : Nat) (A B : List (List Nat)) (acc : Nat) :
    sumOf a wt den κ N (A ++ B) acc = sumOf a wt den κ N B (sumOf a wt den κ N A acc) := by
  induction A generalizing acc with
  | nil => rfl
  | cons F A ih =>
    show force (Nat.add (termOf a wt den κ N F) acc) (sumOf a wt den κ N (A ++ B))
      = sumOf a wt den κ N B (force (Nat.add (termOf a wt den κ N F) acc) (sumOf a wt den κ N A))
    rw [force_eq, force_eq, ih]

/-- Two parts, one after the other. -/
theorem Part.append (mark : Nat → Nat) (m n w : Nat) (a wt : Nat → Nat) (den κ N : Nat) (A B : List (List Nat))
    (k h s k₁ h₁ s₁ k₂ h₂ s₂ : Nat) (pA : Part mark m n w a wt den κ N A k h s k₁ h₁ s₁)
    (pB : Part mark m n w a wt den κ N B k₁ h₁ s₁ k₂ h₂ s₂) : Part mark m n w a wt den κ N (List.append A B) k h s k₂ h₂ s₂ := by
  obtain ⟨a₁, a₂, a₃, a₄⟩ := pA
  obtain ⟨b₁, b₂, b₃, b₄⟩ := pB
  subst a₂ a₃ a₄
  exact ⟨opsOk_append A B k a₁ b₁, (lastKey_append A B k).trans b₂, (histOf_append A B h).trans b₃,
    (sumOf_append a wt den κ N A B s).trans b₄⟩

/-- **A list that was checked in parts**: it passes the test for a list, and its cost is known. -/
theorem Part.whole (mark : Nat → Nat) (m n w : Nat) (a wt : Nat → Nat) (den κ N : Nat) (starts : List Orbits.Start)
    (ops : List (List Nat)) (key hist sum : Nat) (p : Part mark m n w a wt den κ N ops 0 0 0 key hist sum)
    (few : Nat.ble (Nat.succ (Nat.mul (count ops) w)) (Nat.pow 2 32) = true) (edges : edgesOk starts w hist n = true) :
    listOk mark m n starts w ops = true ∧ sumOf a wt den κ N ops 0 = sum := by
  obtain ⟨p₁, -, p₃, p₄⟩ := p
  refine ⟨?_, p₄⟩
  show (opsOk mark m n w ops 0 &&! (Nat.ble (Nat.succ (Nat.mul (count ops) w)) (Nat.pow 2 32) &&!
    force (histOf ops 0) fun hist => edgesOk starts w hist n)) = true
  rw [p₁, few, force_eq, p₃, edges]

/-! ## Tables -/

/-- The table `t` has the weights of the edges of `S`, from the place `i` on. -/
noncomputable def tableOk (t : Nat → Nat) (S : Graph) : Nat → Bool :=
  List.rec (fun _ => true) (fun g _ next i => Nat.beq (t i) (Edge.w g) &&! next (Nat.succ i)) S

theorem table_sound {t : Nat → Nat} {S : Graph} {lo : Nat} (h : tableOk t S lo = true) :
    ∀ i < S.length, S.weightAt i = t (lo + i) := by
  induction S generalizing lo with
  | nil => intro i hi; cases hi
  | cons g S ih =>
    obtain ⟨here, rest⟩ := and_true h
    intro i hi
    cases i with
    | zero => exact (Nat.eq_of_beq_eq_true here).symm
    | succ i =>
      have := ih rest i (by simpa using hi)
      rw [show lo + (i + 1) = Nat.succ lo + i by omega, ← this]; rfl

/-- All weights lie between `lo` and `hi`. -/
noncomputable def betweenOk (lo hi : Nat) (G : Graph) : Bool :=
  List.rec true (fun g _ rest => Nat.ble lo (Edge.w g) &&! (Nat.ble (Edge.w g) hi &&! rest)) G

theorem between_sound {lo hi : Nat} {G : Graph} (h : betweenOk lo hi G = true) : ∀ g ∈ G, lo ≤ g.w ∧ g.w ≤ hi := by
  induction G with
  | nil => simp
  | cons g G ih =>
    obtain ⟨low, h⟩ := and_true h
    obtain ⟨high, rest⟩ := and_true h
    exact List.forall_mem_cons.2 ⟨⟨Nat.le_of_ble_eq_true low, Nat.le_of_ble_eq_true high⟩, ih rest⟩

/-! ## Fractions -/

/-- The sum of `S w * den ^ (W - w)` for `w ≤ W`. -/
noncomputable def horner (den : Nat) (S : Nat → Nat) (W : Nat) : Nat :=
  Nat.rec (S 0) (fun w h => Nat.add (Nat.mul h den) (S (Nat.succ w))) W

/-- **The test for the kernel**: the sum of `S w / den ^ w` for `w ≤ W` is at most `x / y`. -/
noncomputable def fracOk (den : Nat) (S : Nat → Nat) (W x y : Nat) : Bool :=
  Nat.ble 1 den && (Nat.ble 1 y && Nat.ble (Nat.mul y (horner den S W)) (Nat.mul x (Nat.pow den W)))

theorem frac_sound {den : Nat} {S : Nat → Nat} {W x y : Nat} (h : fracOk den S W x y = true) :
    0 < den ∧ rsum (List.range (W + 1)) (fun w => (S w : Rat) / ((den ^ w : Nat) : Rat)) ≤ (x : Rat) / y := by
  simp only [fracOk, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨hden, hy, le⟩ := h
  refine ⟨hden, ?_⟩
  have d0 : (den : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hden)
  have pos (k : Nat) : (0 : Rat) < ((den ^ k : Nat) : Rat) := Rat.natCast_pos.2 (Nat.pow_pos hden)
  have sum : rsum (List.range (W + 1)) (fun w => (S w : Rat) / ((den ^ w : Nat) : Rat))
      = (horner den S W : Rat) / ((den ^ W : Nat) : Rat) := by
    clear le
    induction W with
    | zero => simp [rsum_cons, Rat.add_zero]; rfl
    | succ W ih =>
      have p := Rat.ne_of_gt (pos W)
      rw [List.range_succ, rsum_append, ih, rsum_cons, rsum_nil,
        show horner den S (W + 1) = horner den S W * den + S (W + 1) from rfl, Nat.pow_succ, Rat.natCast_add,
        Rat.natCast_mul, Rat.natCast_mul]
      generalize ((den ^ W : Nat) : Rat) = P at *
      grind
  rw [sum]
  have le : y * horner den S W ≤ x * den ^ W := le
  have le := Rat.natCast_le_natCast.2 le
  have hy : (0 : Rat) < y := Rat.natCast_pos.2 hy
  have hP := pos W
  simp only [Rat.natCast_mul] at le
  generalize ((den ^ W : Nat) : Rat) = P at *
  generalize (horner den S W : Rat) = H at *
  refine Rat.le_of_mul_le_mul_right (c := y * P) ?_ (Rat.mul_pos hy hP)
  have : H / P * (y * P) = y * H := by grind
  have : (x : Rat) / y * (y * P) = x * P := by grind
  grind

/-! ## The bounds -/

/-- Something holds for all sizes up to `W`. -/
@[reducible] def Upto (P : Nat → Prop) (W : Nat) : Prop := ∀ w ≤ W, P w

theorem upto_zero {P : Nat → Prop} (h : P 0) : Upto P 0 := fun w hw => by
  obtain rfl : w = 0 := by omega
  exact h

theorem upto_succ {P : Nat → Prop} {n : Nat} (h : Upto P n) (next : P (n + 1)) : Upto P (n + 1) := fun w hw => by
  rcases Nat.lt_or_ge w (n + 1) with lt | ge
  · exact h w (by omega)
  · obtain rfl : w = n + 1 := by omega
    exact next

/-- The numbers of the logical operators that are only counted: those with more than `W` edges. -/
noncomputable def above (W : Nat) (number : Nat → Nat) (w : Nat) : Nat := if! (Nat.ble w W) then 0 else number w

section
variable {X : Forest.Layout} {extra : Graph} {starts : List Orbits.Start} {C : Circuit} {dets obs : List Nat} {Sy : Graph}
  {den amax c N W : Nat} {number : Nat → Nat} {a : Nat → Nat} {ops : Nat → List (List Nat)} {s : Nat → Nat}
  {x₁ y₁ x₂ y₂ : Nat}

/-- **The lists have all irreducible logical operators of the graph** with at most `W` edges. -/
theorem own_listed (S : Setting X G extra m n mark starts) (len : G.length = N) (hW : W ≤ X.W) {wt : Nat → Nat} {κ : Nat}
    (lists : ∀ w ≤ W, listOk mark m n starts w (ops w) = true ∧ sumOf a wt den κ N (ops w) 0 = s w) :
    ∀ w ≤ W, G.Listed w (owned N (ops w)) := fun w hw =>
  len ▸ own_of_listed (listed_of_ok S (Nat.le_trans hw hW) (lists w hw).1)

/-- The numerators of the prices are in the table. -/
private theorem prices_of_table (counted : Cluster.Counted dets obs Sy G amax c number) (table : tableOk a Sy 0 = true)
    (len : G.length = N) (den : Nat) : ∀ i < N, priceOf Sy den i = (a i : Rat) / den := fun i hi => by
  have lenS : Sy.length = G.length := by
    have := congrArg List.length (counted.symptoms.symm.trans counted.same.1)
    simpa using this
  have := table_sound table i (by omega)
  rw [Nat.zero_add] at this
  rw [priceOf, ← this]; rfl

/-- **The bound with own prices**, from the checks.  The decoder explains each syndrome with the fewest symptoms.  The logical
operators with at most `W` symptoms are in the lists `ops w`, and they cost `s w / den ^ w`, at most `x₁ / y₁` together.
Those with more than `W` and at most `top` symptoms are counted (`number`), and each of their halves pays the largest price
`amax / den`; with the tail this is at most `x₂ / y₂`. -/
theorem bound_ones (S : Setting X G extra m n mark starts) (counted : Cluster.Counted dets obs Sy G amax c number)
    (noise : Symptoms C dets obs (priceOf Sy den)) (table : tableOk a Sy 0 = true) (len : G.length = N) (hW : W ≤ X.W)
    {top : Nat} (hT : W ≤ top)
    (lists : ∀ w ≤ W, listOk mark m n starts w (ops w) = true ∧ sumOf a (fun _ => 1) den 0 N (ops w) 0 = s w)
    (frac : fracOk den s W x₁ y₁ = true)
    (union : unionOk amax den c top (above W number) x₂ y₂ = true)
    {D : Nat → Nat} (hD : MinWeight G D) : C.ler D ≤ (x₁ : Rat) / y₁ + (x₂ : Rat) / y₂ := by
  obtain ⟨hden, frac⟩ := frac_sound frac
  have weight := Cluster.weight_of_ones counted.ones
  obtain ⟨pq, pT⟩ := counted.prices_le den
  have prices := prices_of_table counted table len den
  have ones : ∀ i < N, G.weightAt i = 1 := fun i hi => by
    rw [Graph.weightAt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem (len ▸ hi)]
    exact weight _ (List.getElem_mem _)
  have listed (w : Nat) (hw : w ≤ W) : G.Listed w (owned N (ops w)) :=
    len ▸ own_of_listed (listed_of_ok S (Nat.le_trans hw hW) (lists w hw).1)
  have q0 : (0 : Rat) ≤ (amax : Rat) / den := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (Rat.natCast_pos.2 hden)))
  have main := ler_le_union_prices noise counted.same weight (κ := 0) Nat.one_pos q0 (fun i _ => pq i) pT hT listed
    (fun w _ => counted.counts w) hD
  have first : rsum (List.range (W + 1))
      (fun w => rsum ((owned N (ops w)).flatMap fun F => parts F ((w + 1) / 2)) (wgt (priceOf Sy den)))
      = rsum (List.range (W + 1)) fun w => (s w : Rat) / ((den ^ w : Nat) : Rat) := by
    refine rsum_congr fun w hw => ?_
    have hw : w ≤ W := by have := List.mem_range.1 hw; omega
    have lens := lengths_of_ok S (lists w hw).1
    rw [← (lists w hw).2, ← cost_of_sum 0 hden prices ones lens, Graph.cost, rsum_flatMap, rsum_flatMap]
    refine rsum_congr fun F hF => ?_
    obtain ⟨hF, inside⟩ := List.mem_filter.1 hF
    have inside : ∀ i ∈ F, i < N := by simpa using inside
    rw [covers_congr (wt' := fun _ => 1) fun i hi => ones i (inside i hi), covers_one, Graph.need,
      List.map_congr_left (g := fun _ => 1) fun i hi => ones i (inside i hi), List.map_const', List.sum_replicate_nat,
      Nat.mul_one, lens F hF, Nat.sub_zero]
  have second : (fun w => if w ≤ W then 0 else number w) = above W number :=
    funext fun w => by
      show _ = (Bool.rec (number w) 0 (Nat.ble w W) : Nat)
      by_cases h : w ≤ W
      · rw [if_pos h, Nat.ble_eq_true_of_le h]
      · rw [if_neg h, show Nat.ble w W = false from Bool.eq_false_iff.2 fun e => h (Nat.le_of_ble_eq_true e)]
  rw [first, second] at main
  have rest := unionOk_sound union
  grind

/-- **The bound for weights that follow the noise**, from the checks.  The decoder returns an explanation of least weight, up
to `κ`, in the graph `G'`, which has the edges of `G` with the weights in the table `wt`, between `lo` and `hi`.  The logical
operators with at most `W` symptoms are in the lists `ops w`, and they cost `s w / den ^ w`, at most `x₁ / y₁` together.
A larger operator needs `K` symptoms at once, which happens with a probability of at most `x₂ / y₂`. -/
theorem bound_weights (S : Setting X G extra m n mark starts) (counted : Cluster.Counted dets obs Sy G amax c number)
    (noise : Symptoms C dets obs (priceOf Sy den)) (table : tableOk a Sy 0 = true) (len : G.length = N) (hW : W ≤ X.W)
    {G' : Graph} (alike : G'.map (·.dets) = G.map (·.dets) ∧ G'.map (·.obs) = G.map (·.obs)) {wt : Nat → Nat}
    (weights : tableOk wt G' 0 = true) {lo hi κ K : Nat} (between : betweenOk lo hi G' = true)
    (hK : Nat.ble (2 * (hi * K) + κ + 1) (lo * (W + 1) + 2 * hi) = true) (hK₁ : Nat.ble 1 K = true)
    (lists : ∀ w ≤ W, listOk mark m n starts w (ops w) = true ∧ sumOf a wt den κ N (ops w) 0 = s w)
    (frac : fracOk den s W x₁ y₁ = true) (tail : unionOk 0 den c (2 * K - 2) (fun _ => 0) x₂ y₂ = true)
    {D : Nat → Nat} (hD : MinWeight G' D κ) : C.ler D ≤ (x₁ : Rat) / y₁ + (x₂ : Rat) / y₂ := by
  obtain ⟨hden, frac⟩ := frac_sound frac
  obtain ⟨-, pT⟩ := counted.prices_le den
  have prices := prices_of_table counted table len den
  have len' : G'.length = G.length := by simpa using congrArg List.length alike.1
  have weightsAt : ∀ i < N, G'.weightAt i = wt i := fun i hi => by
    have := table_sound weights i (by omega)
    rwa [Nat.zero_add] at this
  have listed (w : Nat) (hw : w ≤ W) : G'.Listed w (owned N (ops w)) :=
    Graph.Listed.alike alike (len ▸ own_of_listed (listed_of_ok S (Nat.le_trans hw hW) (lists w hw).1))
  have main := ler_le_cover noise (G := G') ⟨counted.same.1.trans alike.1.symm, counted.same.2.trans alike.2.symm⟩
    (len'.symm ▸ pT) listed (between_sound between) (Nat.le_of_ble_eq_true hK) hD
  have first : rsum (List.range (W + 1)) (fun w => G'.cost κ (priceOf Sy den) (owned N (ops w)))
      = rsum (List.range (W + 1)) fun w => (s w : Rat) / ((den ^ w : Nat) : Rat) := by
    refine rsum_congr fun w hw => ?_
    have hw : w ≤ W := by have := List.mem_range.1 hw; omega
    rw [← (lists w hw).2, ← cost_of_sum κ hden prices weightsAt (lengths_of_ok S (lists w hw).1)]
  rw [first] at main
  have rest := unionOk_sound tail
  have K₁ := Nat.le_of_ble_eq_true hK₁
  rw [unionBound, show (2 * K - 2 + 2) / 2 = K by omega, rsum_congr (g := fun _ => 0) fun w _ => by
    rw [Nat.zero_mul]; exact Rat.zero_mul _, rsum_zero, Rat.zero_add] at rest
  grind

end

end Listed
end LerProof
