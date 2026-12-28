import DecoderProof.SearchChecker
import DecoderProof.Certified
/-!
# A decoder that proves its answers on hypergraphs

`searched G n κ long propose D₀` asks `propose` for a correction and a search that shows that it has minimum weight, and it runs
`Searched.program` on them.  If the program refuses, the decoder `D₀` answers.  Nothing is assumed about `propose`: it can be any
program at all.  The decoder meets the contract of minimum-weight decoding (`searched_minWeight`).

`image` is the memory in which the program starts: the tables of the graph, the syndrome, and the words of the proposal.
-/
namespace DecoderProof.Searched
open IR

/-! ## The memory at the start -/

/-- The address of each of these lists, if they stand one after the other from `a` on, and the address after the last one. -/
def heads (a : Nat) : List (List Nat) → List Nat
  | [] => [a]
  | l :: ls => a :: heads (a + l.length) ls

/-- The edges at the detector `d`. -/
def edgesAt (G : Graph) (d : Nat) : List Nat := (G.zipIdx.filter fun g => g.1.dets.testBit d).map (·.2)

/-- Where the tables are, for `ends` detectors in the lists of all edges and `near` edges in the lists of all detectors. -/
def placesOf (n m κ ends near : Nat) : Places :=
  let lists := 16 + n + 3 * m
  let limit := lists + ends + near
  ⟨n, m, κ, 14, 15 + m, 16 + m + n, 16 + m + n + m, limit, limit + m, limit + m + m, limit + m + m + n, limit + m + m + n + 3 * m⟩

/-- The parts of the memory, one after the other. -/
def parts (G : Graph) (n κ s : Nat) (words : List Nat) : List (List Nat) :=
  let ends := G.map (·.D)
  let near := (List.range n).map (edgesAt G)
  let weights := G.map (·.w)
  let T := placesOf n G.length κ ends.flatten.length near.flatten.length
  let lists := T.flips + T.m
  [[T.n, T.m, T.κ, T.ends, T.near, T.weight, T.flips, T.limit, T.room, T.fired, T.stack, T.proposal, size - 1, T.proposal + words.length],
    heads lists ends, heads (lists + ends.flatten.length) near, weights, G.map (·.obs), ends.flatten, near.flatten, weights, weights,
    (List.range n).map fun d => (s.testBit d).toNat, List.replicate (3 * G.length) 0, words.map (· % size)]

/-- The memory at the start, for a syndrome and the words of a proposal. -/
def image (G : Graph) (n κ s : Nat) (words : List Nat) : List Nat := (parts G n κ s words).flatten

private theorem heads_length : ∀ (ls : List (List Nat)) (a : Nat), (heads a ls).length = ls.length + 1
  | [], _ => rfl
  | _ :: ls, _ => congrArg (· + 1) (heads_length ls _)

private theorem heads_get : ∀ {ls : List (List Nat)} {i a : Nat}, i ≤ ls.length → (heads a ls)[i]? = some (a + (ls.take i).flatten.length)
  | [], i, a, h => by rw [Nat.le_zero.1 h]; rfl
  | l :: ls, 0, a, _ => rfl
  | l :: ls, i + 1, a, h => by
    rw [heads, List.getElem?_cons_succ, heads_get (Nat.le_of_succ_le_succ h)]
    simp [Nat.add_assoc]

private theorem flatten_get : ∀ {ls : List (List Nat)} {i j v : Nat} {l : List Nat}, ls[i]? = some l → l[j]? = some v →
    ls.flatten[(ls.take i).flatten.length + j]? = some v
  | [], _, _, _, _, h, _ => by simp at h
  | k :: ls, 0, j, v, l, h, hv => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    have := (List.getElem?_eq_some_iff.1 hv).1
    simp [List.getElem?_append_left this, hv]
  | k :: ls, i + 1, j, v, l, h, hv => by
    have := flatten_get (ls := ls) (i := i) (by simpa using h) hv
    rw [List.take_succ_cons, List.flatten_cons, List.flatten_cons, List.length_append, Nat.add_assoc,
      List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]
    exact this

private theorem take_le (ls : List (List Nat)) (i : Nat) : (ls.take i).flatten.length ≤ ls.flatten.length := by
  conv => rhs; rw [← List.take_append_drop i ls]
  rw [List.flatten_append, List.length_append]
  exact Nat.le_add_right _ _

/-- Lists with their addresses in the memory. -/
private theorem heads_lists {M : Nat → Nat} {ls : List (List Nat)} {table start : Nat}
    (addresses : ∀ i v, (heads start ls)[i]? = some v → M (table + i) = v) (words : ∀ i v, ls.flatten[i]? = some v → M (start + i) = v)
    {i : Nat} {l : List Nat} (hl : ls[i]? = some l) :
    M (table + i + 1) ≤ start + ls.flatten.length ∧ Lists M (M (table + i)) (M (table + i + 1)) l := by
  have small := (List.getElem?_eq_some_iff.1 hl).1
  have one := addresses i _ (heads_get (Nat.le_of_lt small))
  have two := addresses (i + 1) _ (heads_get small)
  have next : (ls.take (i + 1)).flatten.length = (ls.take i).flatten.length + l.length := by
    rw [List.take_add_one, hl]; simp
  rw [Nat.add_assoc, one, two]
  exact ⟨Nat.add_le_add_left (take_le _ _) _, by rw [next, Nat.add_assoc], fun j v hv => by
    rw [Nat.add_assoc]; exact words _ v (flatten_get hl hv)⟩

/-- The graph has detectors below `n`, and it has room in the memory, next to `long` words for a proposal. -/
def ready (G : Graph) (n κ long : Nat) : Bool :=
  G.all (fun g => g.w.blt big && g.obs.blt size && g.D.all (·.blt n)) && κ.blt size &&
    (16 + 2 * n + 8 * G.length + (G.map (·.D.length)).sum + n * G.length + long).ble 1073741823

private theorem edgesAt_le (G : Graph) (d : Nat) : (edgesAt G d).length ≤ G.length := by
  rw [edgesAt, List.length_map]
  exact Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_eq List.length_zipIdx)

private theorem near_le (G : Graph) (n : Nat) : ((List.range n).map (edgesAt G)).flatten.length ≤ n * G.length := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.flatten_append, List.length_append, Nat.succ_mul]
    simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil]
    have := edgesAt_le G n
    omega

private theorem mem_edgesAt {G : Graph} {d i : Nat} : i ∈ edgesAt G d ↔ ∃ g, G[i]? = some g ∧ g.dets.testBit d = true := by
  simp only [edgesAt, List.mem_map, List.mem_filter]
  constructor
  · rintro ⟨⟨g, j⟩, ⟨hg, b⟩, rfl⟩; exact ⟨g, List.mem_zipIdx_iff_getElem?.1 hg, b⟩
  · rintro ⟨g, hg, b⟩; exact ⟨(g, i), ⟨List.mem_zipIdx_iff_getElem?.2 hg, b⟩, rfl⟩

/-- Everything about the memory at the start. -/
theorem image_facts {G : Graph} {n κ long s : Nat} {words : List Nat} (h : ready G n κ long = true) (few : words.length ≤ long)
    (hs : s < 2 ^ n) : ∃ T, T.κ = κ ∧ Loaded G s T (fun a => (image G n κ s words).getD a 0) ∧ (∀ w ∈ image G n κ s words, w < size) ∧
      14 ≤ (image G n κ s words).length ∧ (image G n κ s words).length ≤ 1073741824 ∧ (image G n κ s words).getD 12 0 = size - 1 ∧
      (image G n κ s words).getD 13 0 = (image G n κ s words).length := by
  simp only [ready, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨each, hκ⟩, room⟩ := h
  obtain ⟨ends, hends⟩ : ∃ l, G.map (·.D) = l := ⟨_, rfl⟩
  obtain ⟨near, hnear⟩ : ∃ l, (List.range n).map (edgesAt G) = l := ⟨_, rfl⟩
  have le_near := near_le G n
  have le_ends : ends.flatten.length = (G.map (·.D.length)).sum := by rw [← hends, List.length_flatten, List.map_map]; rfl
  rw [hnear] at le_near
  rw [← le_ends] at room
  obtain ⟨T, hT⟩ : ∃ T, placesOf n G.length κ ends.flatten.length near.flatten.length = T := ⟨_, rfl⟩
  have starts : T.n = n ∧ T.m = G.length ∧ T.κ = κ ∧ T.ends = 14 ∧ T.near = 15 + G.length ∧ T.weight = 16 + G.length + n ∧
      T.flips = T.weight + G.length ∧ T.limit = T.flips + G.length + ends.flatten.length + near.flatten.length ∧
      T.room = T.limit + G.length ∧ T.fired = T.room + G.length ∧ T.stack = T.fired + n ∧ T.proposal = T.stack + 3 * G.length := by
    subst hT
    refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, rfl, rfl, rfl, rfl⟩
    show 16 + n + 3 * G.length + _ + _ = 16 + G.length + n + G.length + G.length + _ + _
    omega
  have all : parts G n κ s words = [[T.n, T.m, T.κ, T.ends, T.near, T.weight, T.flips, T.limit, T.room, T.fired, T.stack, T.proposal,
      size - 1, T.proposal + words.length], heads (T.flips + T.m) ends, heads (T.flips + T.m + ends.flatten.length) near,
      G.map (·.w), G.map (·.obs), ends.flatten, near.flatten, G.map (·.w), G.map (·.w), (List.range n).map fun d => (s.testBit d).toNat,
      List.replicate (3 * G.length) 0, words.map (· % size)] := by subst hT hends hnear; rfl
  have lens : (parts G n κ s words).map List.length = [14, G.length + 1, n + 1, G.length, G.length, ends.flatten.length,
      near.flatten.length, G.length, G.length, n, 3 * G.length, words.length] := by
    rw [all]
    simp only [List.map_cons, List.map_nil, heads_length, List.length_map, List.length_range, List.length_replicate]
    simp [← hends, ← hnear]
  have total : (image G n κ s words).length = T.proposal + words.length := by
    rw [image, List.length_flatten, lens]; simp [-List.length_flatten]; omega
  have get (k : Nat) {i v start : Nat} {part : List Nat} (hp : (parts G n κ s words)[k]? = some part)
      (hs : ([14, G.length + 1, n + 1, G.length, G.length, ends.flatten.length, near.flatten.length, G.length, G.length, n,
        3 * G.length, words.length].take k).sum = start) (hv : part[i]? = some v) : (image G n κ s words).getD (start + i) 0 = v :=
    Checker.part_get hp (by rw [List.map_take, lens, hs]) hv
  obtain ⟨tn, tm, tκ, t1, t2, t3, t4, t5, t6, t7, t8, t9⟩ := starts
  have head (i v : Nat) (hv : [T.n, T.m, T.κ, T.ends, T.near, T.weight, T.flips, T.limit, T.room, T.fired, T.stack, T.proposal,
      size - 1, T.proposal + words.length][i]? = some v) : (image G n κ s words).getD i 0 = v := by
    have := get 0 (start := 0) (by rw [all]; rfl) rfl hv
    rwa [Nat.zero_add] at this
  have row {i : Nat} {g : Edge} (hg : G[i]? = some g) (f : Edge → Nat) : (G.map f)[i]? = some (f g) := by rw [List.getElem?_map, hg]; rfl
  refine ⟨T, tκ, ⟨⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩,
    ⟨head 0 _ rfl, head 1 _ rfl, head 2 _ rfl, head 3 _ rfl, head 4 _ rfl, head 5 _ rfl, head 6 _ rfl, head 7 _ rfl, head 8 _ rfl,
      head 9 _ rfl, head 10 _ rfl, head 11 _ rfl⟩, tm.symm, fun g hg => ⟨(each g hg).1.1, by rw [tn]; exact (each g hg).2⟩,
    fun i g hg => ⟨?_, ?_, ?_, ?_⟩, fun i g hg => ?_, fun d hd => ?_, fun d hd => ?_, by rw [tn]; exact hs⟩, fun w hw => ?_, by omega, by omega,
    head 12 _ rfl, (head 13 _ rfl).trans total.symm⟩
  · exact get 3 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) (row hg _)
  · exact get 4 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) (row hg _)
  · exact get 7 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) (row hg _)
  · exact get 8 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) (row hg _)
  · have := heads_lists (M := fun a => (image G n κ s words).getD a 0) (ls := ends) (table := T.ends) (start := T.flips + T.m)
      (fun i v hv => get 1 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) hv) (fun i v hv => get 5 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) hv)
      (i := i) (l := g.D) (by rw [← hends, List.getElem?_map, hg]; rfl)
    try dsimp only at this
    exact ⟨by omega, this.2⟩
  · rw [tn] at hd
    have := heads_lists (M := fun a => (image G n κ s words).getD a 0) (ls := near) (table := T.near)
      (start := T.flips + T.m + ends.flatten.length)
      (fun i v hv => get 2 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) hv) (fun i v hv => get 6 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) hv)
      (i := d) (l := edgesAt G d) (by rw [← hnear, List.getElem?_map, List.getElem?_range hd]; rfl)
    try dsimp only at this
    refine ⟨by omega, _, this.2, fun e he => ?_, fun i g hg b => mem_edgesAt.2 ⟨g, hg, b⟩⟩
    obtain ⟨g, hg, _⟩ := mem_edgesAt.1 he
    rw [tm]; exact (List.getElem?_eq_some_iff.1 hg).1
  · rw [tn] at hd
    exact get 9 (by rw [all]; rfl) (by simp [-List.length_flatten]; omega) (by rw [List.getElem?_map, List.getElem?_range hd]; rfl)
  · rw [image, all, List.mem_flatten] at hw
    obtain ⟨part, hp, hw⟩ := hw
    -- an address in a table of addresses
    have address {start : Nat} {ls : List (List Nat)} (hw : w ∈ heads start ls) : w ≤ start + ls.flatten.length := by
      obtain ⟨i, hi⟩ := List.getElem?_of_mem hw
      have := (List.getElem?_eq_some_iff.1 hi).1
      rw [heads_length] at this
      rw [heads_get (by omega)] at hi
      injection hi with hi
      have := take_le ls i
      omega
    unfold size
    unfold big at each
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · unfold size at hκ
      simp only [List.mem_cons, List.not_mem_nil, or_false, size] at hw
      omega
    · have := address hw; omega
    · have := address hw; omega
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hw; have := (each g hg).1.1; omega
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hw; exact (each g hg).1.2
    · obtain ⟨l, hl, hw⟩ := List.mem_flatten.1 hw
      rw [← hends] at hl
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hl
      have := (each g hg).2 w hw; omega
    · obtain ⟨l, hl, hw⟩ := List.mem_flatten.1 hw
      rw [← hnear] at hl
      obtain ⟨d, _, rfl⟩ := List.mem_map.1 hl
      obtain ⟨g, hg, _⟩ := mem_edgesAt.1 hw
      have := (List.getElem?_eq_some_iff.1 hg).1; omega
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hw; have := (each g hg).1.1; omega
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hw; have := (each g hg).1.1; omega
    · obtain ⟨d, _, rfl⟩ := List.mem_map.1 hw; exact Nat.lt_of_le_of_lt (Bool.toNat_le _) (by decide)
    · rw [(List.mem_replicate.1 hw).2]; decide
    · obtain ⟨v, _, rfl⟩ := List.mem_map.1 hw; exact Nat.mod_lt _ (by decide)

/-! ## The decoder -/

/-- **The decoder that proves its answers on hypergraphs.**  Whatever `propose` says about the syndrome, up to `long` words, goes to
the program.  Only if this has no answer, the decoder `D₀` is asked. -/
def searched (G : Graph) (n κ long : Nat) (propose : Nat → List Nat) (D₀ : Nat → Nat) (s : Nat) : Nat :=
  (program.answer 12 (image G n κ s ((propose s).take long))).getD (D₀ s)

private theorem take_few (l : List Nat) (long : Nat) : (l.take long).length ≤ long := by
  rw [List.length_take]; exact Nat.min_le_left _ _

/-- Every answer of the program belongs to a correction of minimum weight, up to the tolerance. -/
theorem answer_best {G : Graph} {n κ long s l : Nat} {words : List Nat} (h : ready G n κ long = true) (few : words.length ≤ long)
    (hs : s < 2 ^ n) (e : program.answer 12 (image G n κ s words) = some l) : ∃ y, G.Best s y κ ∧ G.observables y = l := by
  obtain ⟨T, rfl, loaded, small, _, big, _⟩ := image_facts (s := s) h few hs
  obtain ⟨t, ⟨y, best, obs⟩, rfl⟩ := sandbox_answer (p := steps) (by decide +kernel) (by decide +kernel) small
    (fun _ ws => steps_wlp loaded ws big fun _ => rfl) e
  exact ⟨y, best, obs⟩

/-- **It keeps the contract of minimum-weight decoding**, for any program `propose` at all. -/
theorem searched_minWeight {G : Graph} {n κ long : Nat} (h : ready G n κ long = true) (propose : Nat → List Nat) {D₀ : Nat → Nat}
    (h₀ : MinWeight G D₀ κ) : MinWeight G (searched G n κ long propose D₀) κ := by
  rintro s ⟨x, hx⟩
  have hs : s < 2 ^ n := by
    rw [← hx, Graph.syndrome_eq]
    refine pick_lt fun d hd => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    simp only [ready, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at h
    exact flips_lt (h.1.1 g hg).2
  unfold searched
  cases e : program.answer 12 (image G n κ s ((propose s).take long)) with
  | none => exact h₀ s ⟨x, hx⟩
  | some l => exact answer_best h (take_few _ _) hs e

/-- The same for weights in smaller units: with `m` units for one, the payments may be multiples of `1 / m`. -/
theorem searched_minWeight_unit {G : Graph} {n m long : Nat} (hm : 0 < m) (h : ready (G.scale m) n (m - 1) long = true)
    (propose : Nat → List Nat) {D₀ : Nat → Nat} (h₀ : MinWeight G D₀) :
    MinWeight G (searched (G.scale m) n (m - 1) long propose D₀) := by
  have unit {D : Nat → Nat} : MinWeight (G.scale m) D (m - 1) ↔ MinWeight G D := by
    have := MinWeight.scale_iff (G := G) (D := D) (κ := 0) (show m - 1 < m by omega)
    rwa [Nat.mul_zero, Nat.zero_add] at this
  exact unit.1 (searched_minWeight h propose (unit.2 h₀))

/-! ## The machine code -/

theorem program_fits : program.fits = true := by decide +kernel

/-- **The machine code gives the answers of the decoder.**  From the image of a syndrome and a proposal, the processor stops.  If there
is a one in `x1` then, the answer is in `x24`.  If there is a zero, the program has refused, and the decoder answers with `D₀`. -/
theorem searched_runs {G : Graph} {n κ long : Nat} (h : ready G n κ long = true) (propose : Nat → List Nat) (D₀ : Nat → Nat) {s : Nat}
    (hs : s < 2 ^ n) : ∃ k c, Machine.run program.words (image G n κ s ((propose s).take long)).length k
        (Machine.boot (image G n κ s ((propose s).take long))) = some c ∧
      (c.reg 1 = 1 ∧ searched G n κ long propose D₀ s = c.reg 24 ∨ c.reg 1 = 0 ∧ searched G n κ long propose D₀ s = D₀ s) := by
  obtain ⟨T, _, _, _, low, big, turns, total⟩ := image_facts (s := s) h (take_few (propose s) long) hs
  obtain ⟨k, c, run, result⟩ := sandbox_runs (p := steps) (by decide +kernel) program_fits total (by rw [turns]; decide) big low (by omega)
    (by omega)
  refine ⟨k, c, run, ?_⟩
  unfold searched
  rcases result with ⟨one, e⟩ | ⟨zero, e⟩
  · exact .inl ⟨one, by rw [show program.answer 12 _ = _ from e]; rfl⟩
  · exact .inr ⟨zero, by rw [show program.answer 12 _ = _ from e]; rfl⟩

end DecoderProof.Searched
