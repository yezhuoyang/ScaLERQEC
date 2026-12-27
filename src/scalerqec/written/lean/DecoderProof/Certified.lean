import DecoderProof.CheckerSound
import DecoderProof.Lightest
import DecoderProof.Compile
/-!
# A decoder that proves its answers

`certified G n propose D₀` asks `propose` for a correction and for hills that show that it has minimum weight, and it runs
`Checker.program` on them.  If the program refuses, the decoder `D₀` answers.  Nothing is assumed about `propose`: it can be
any program at all.  The decoder meets the contract of minimum-weight decoding (`certified_minWeight`).

`image` is the memory in which the program starts: the tables of the graph, the syndrome, and the words of the proposal.
-/
namespace DecoderProof.Checker
open IR

/-! ## The memory at the start -/

/-- The record of an edge.  An edge to the boundary has the number of detectors in the place of its second end. -/
def record (n : Nat) (g : Edge) : List Nat := [g.D.getD 0 0, g.D.getD 1 n, 2 * g.w, g.obs]

/-- The other end of an edge at the detector `a`. -/
def across (n a : Nat) (g : Edge) : Option Nat :=
  match g.D with
  | [x] => if x = a then some n else none
  | [x, y] => if x = a then some y else if y = a then some x else none
  | _ => none

/-- The edges at the detector `a`: the other end and the number of each edge. -/
def near (G : Graph) (n a : Nat) : List (Nat × Nat) := G.zipIdx.filterMap fun g => (across n a g.1).map (·, g.2)

/-- Where the tables are, for `long` words of the syndrome and the proposal, if the first of them begins at the address `b`. -/
def places (G : Graph) (n long : Nat) (b : Nat := 0) : Places :=
  let lists := b + 8 + 4 * G.length
  let fired := lists + 2 * n + 2 * ((List.range n).map fun a => (near G n a).length).sum
  let rooms := fired + (n + 1) + (n + 1)
  ⟨n, G.length, b + 8, lists, fired, fired + (n + 1), rooms, rooms + G.length, long, rooms + G.length + long⟩

/-- The parts of the memory, one after the other. -/
def parts (G : Graph) (n s : Nat) (words : List Nat) (b : Nat := 0) : List (List Nat) :=
  let T := places G n (1 + (firing s n).length + words.length) b
  let first a := T.lists + 2 * n + 2 * ((List.range a).map fun a => (near G n a).length).sum
  [[T.n, T.fired, T.height, T.words, words.length, T.table, T.lists, T.m],
    G.flatMap (record n),
    (List.range n).flatMap fun a => [first a, (near G n a).length],
    (List.range n).flatMap fun a => (near G n a).flatMap fun e => [e.1, T.rooms + e.2],
    List.replicate (n + 1) 0,
    List.replicate (n + 1) 0,
    G.map fun g => 2 * g.w,
    (firing s n).length :: firing s n,
    words.map (· % size)]

/-- The memory at the start, from the address `b` on. -/
def image (G : Graph) (n s : Nat) (words : List Nat) (b : Nat := 0) : List Nat := (parts G n s words b).flatten

/-- The graph has only edges with one or two of the `n` detectors, and its tables have room in the memory, next to a syndrome
and `long` words for a proposal. -/
structure Ready (G : Graph) (n long : Nat) (b : Nat := 0) : Prop where
  ends : Matchable G n
  small : ∀ g ∈ G, 2 * g.w < size ∧ g.obs < size
  room : (places G n (1 + n + long) b).size < 1073741824

/-! ## The image has what the program needs -/

/-- A word of a list that consists of blocks of the same length. -/
theorem block_get {α : Type} {f : α → List Nat} {k : Nat} (len : ∀ x, (f x).length = k) {l : List α} {e i : Nat} {x : α}
    (h : l[e]? = some x) (hi : i < k) : (l.flatMap f)[k * e + i]? = (f x)[i]? := by
  induction l generalizing e with
  | nil => simp at h
  | cons y l ih =>
    rw [List.flatMap_cons]
    cases e with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      rw [Nat.mul_zero, Nat.zero_add, List.getElem?_append_left (by rw [len]; exact hi)]
    | succ e =>
      rw [List.getElem?_append_right (by rw [len, Nat.mul_succ]; omega), len,
        show k * (e + 1) + i - k = k * e + i by rw [Nat.mul_succ]; omega]
      exact ih (by simpa using h)

theorem sum_range_succ (g : Nat → Nat) (n : Nat) :
    ((List.range (n + 1)).map g).sum = ((List.range n).map g).sum + g n := by simp [List.range_succ]

theorem sum_range_mono (g : Nat → Nat) {a n : Nat} (h : a ≤ n) :
    ((List.range a).map g).sum ≤ ((List.range n).map g).sum := by
  induction n with
  | zero => rw [Nat.le_zero.1 h]; exact Nat.le_refl _
  | succ n ih =>
    rw [sum_range_succ]
    by_cases e : a = n + 1
    · rw [e, sum_range_succ]; exact Nat.le_refl _
    · have := ih (by omega); omega

theorem sum_double (g : Nat → Nat) (n : Nat) :
    ((List.range n).map fun a => 2 * g a).sum = 2 * ((List.range n).map g).sum := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_range_succ, sum_range_succ, ih]; omega

/-- A word of a list that consists of blocks of different lengths. -/
theorem blocks_get {f : Nat → List Nat} {g : Nat → Nat} (len : ∀ a, (f a).length = g a) {n a i : Nat} (ha : a < n)
    (hi : i < g a) : ((List.range n).flatMap f)[((List.range a).map g).sum + i]? = (f a)[i]? := by
  have total (n : Nat) : ((List.range n).flatMap f).length = ((List.range n).map g).sum := by simp [List.length_flatMap, len]
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append]
    by_cases e : a = n
    · subst e
      rw [List.getElem?_append_right (by rw [total]; omega), total, Nat.add_sub_cancel_left]
      simp
    · have := sum_range_mono g (show a + 1 ≤ n by omega)
      rw [sum_range_succ] at this
      rw [List.getElem?_append_left (by rw [total]; omega)]
      exact ih (by omega)

/-- A word of one part of the memory. -/
theorem part_some : ∀ {l : List (List Nat)} {part : List Nat} {k i v start : Nat}, l[k]? = some part →
    ((l.take k).map List.length).sum = start → part[i]? = some v → l.flatten[start + i]? = some v
  | [], _, _, _, _, _, h, _, _ => by simp at h
  | p :: l, part, 0, i, v, start, h, hs, hv => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h hs
    have := (List.getElem?_eq_some_iff.1 hv).1
    simp [List.getElem?_append_left this, hv]
  | p :: l, part, k + 1, i, v, start, h, hs, hv => by
    subst hs
    have := part_some (l := l) (k := k) (by simpa using h) rfl hv
    rw [List.take_succ_cons, List.map_cons, List.sum_cons, List.flatten_cons, List.getElem?_append_right (by omega),
      show p.length + ((l.take k).map List.length).sum + i - p.length = ((l.take k).map List.length).sum + i by omega]
    exact this

theorem part_get {l : List (List Nat)} {part : List Nat} {k i v start : Nat} (hp : l[k]? = some part)
    (hs : ((l.take k).map List.length).sum = start) (hv : part[i]? = some v) : l.flatten.getD (start + i) 0 = v := by
  rw [List.getD_eq_getElem?_getD, part_some hp hs hv]; rfl

private theorem mem_near {G : Graph} {n a b e : Nat} :
    (b, e) ∈ near G n a ↔ ∃ g, G[e]? = some g ∧ across n a g = some b := by
  simp only [near, List.mem_filterMap, Option.map_eq_some_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨g, i⟩, hg, b', h, rfl, rfl⟩
    exact ⟨g, List.mem_zipIdx_iff_getElem?.1 hg, h⟩
  · rintro ⟨g, hg, h⟩
    exact ⟨(g, e), List.mem_zipIdx_iff_getElem?.2 hg, b, h, rfl, rfl⟩

theorem sum_same (k n : Nat) : ((List.range n).map fun _ => k).sum = k * n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_range_succ (fun _ => k), ih]; rfl

theorem block_len {α : Type} {f : α → List Nat} {k : Nat} (len : ∀ x, (f x).length = k) (l : List α) :
    (l.flatMap f).length = k * l.length := by
  induction l with
  | nil => rfl
  | cons x l ih => rw [List.flatMap_cons, List.length_append, len, ih, List.length_cons, Nat.mul_succ]; omega

theorem firing_le (s n : Nat) : (firing s n).length ≤ n := by
  rw [firing_length]; exact tot_bits fun a _ => by cases s.testBit a <;> decide

/-- The image has small words, and a memory that contains it from `b` on is as `judge` needs it. -/
theorem image_facts {G : Graph} {n s b : Nat} {words : List Nat} (h : Ready G n words.length b) :
    (∀ v ∈ image G n s words b, v < size) ∧ ∀ M : Nat → Nat, (∀ i v, (image G n s words b)[i]? = some v → M (b + i) = v) →
      M 7 = G.length → (∀ a, M a < size) → Start G s (places G n (1 + (firing s n).length + words.length) b) M b := by
  obtain ⟨deg, hdeg⟩ : ∃ f : Nat → Nat, (fun a => (near G n a).length) = f := ⟨_, rfl⟩
  have degree (a : Nat) : (near G n a).length = deg a := congrFun hdeg a
  obtain ⟨F, hF⟩ : ∃ F, firing s n = F := ⟨_, rfl⟩
  have few : F.length ≤ n := hF ▸ firing_le s n
  obtain ⟨T, hT⟩ : ∃ T, places G n (1 + (firing s n).length + words.length) b = T := ⟨_, rfl⟩
  -- the start of each part
  have starts : T.n = n ∧ T.m = G.length ∧ T.table = b + 8 ∧ T.long = 1 + F.length + words.length ∧ T.lists = b + 8 + 4 * G.length ∧
      T.fired = b + 8 + 4 * G.length + 2 * n + 2 * ((List.range n).map deg).sum ∧ T.height = T.fired + (n + 1) ∧
      T.rooms = T.height + (n + 1) ∧ T.words = T.rooms + G.length ∧ T.size = T.words + T.long := by
    subst hT hF; simp only [places, hdeg, true_and]
  have hr : T.size < 1073741824 := by
    refine Nat.lt_of_le_of_lt ?_ h.room
    rw [← hT]; simp only [places]; have := firing_le s n; omega
  have all : parts G n s words b = [[T.n, T.fired, T.height, T.words, words.length, T.table, T.lists, T.m],
    G.flatMap (record n),
    (List.range n).flatMap fun a => [T.lists + 2 * n + 2 * ((List.range a).map deg).sum, deg a],
    (List.range n).flatMap fun a => (near G n a).flatMap fun e => [e.1, T.rooms + e.2],
    List.replicate (n + 1) 0,
    List.replicate (n + 1) 0,
    G.map fun g => 2 * g.w,
    F.length :: F,
    words.map (· % size)] := by subst hT hdeg hF; rfl
  rw [hT]
  clear hT hdeg
  obtain ⟨l_n, l_m, l_table, l_long, l_lists, l_fired, l_height, l_rooms, l_words, l_size⟩ := starts
  have ends_len (a : Nat) : ((near G n a).flatMap fun e => [e.1, T.rooms + e.2]).length = 2 * deg a := by
    rw [block_len (k := 2) fun _ => rfl, degree]
  have lens : (parts G n s words b).map List.length
      = [8, 4 * G.length, 2 * n, 2 * ((List.range n).map deg).sum, n + 1, n + 1, G.length, F.length + 1, words.length] := by
    simp only [all, List.map_cons, List.map_nil, block_len (f := record n) (k := 4) fun _ => rfl,
      List.length_flatMap, ends_len, sum_double]
    simp [sum_same]
  have before {a : Nat} (ha : a < n) : ((List.range a).map deg).sum + deg a ≤ ((List.range n).map deg).sum := by
    have := sum_range_mono deg (show a + 1 ≤ n by omega)
    rwa [sum_range_succ] at this
  have other_end {a b e : Nat} (hb : (b, e) ∈ near G n a) : b ≤ n ∧ e < G.length := by
    obtain ⟨g, he, hg⟩ := mem_near.1 hb
    refine ⟨?_, (List.getElem?_eq_some_iff.1 he).1⟩
    rcases h.ends g (List.mem_of_getElem? he) with ⟨x, hx, eq⟩ | ⟨x, hx, y, hy, eq⟩ <;> simp only [across, eq] at hg
    · split at hg <;> simp at hg; omega
    · split at hg
      · simp at hg; omega
      · split at hg <;> simp at hg; omega
  refine ⟨fun v hv => ?_, fun M read seven words_lt => ?_⟩
  · rw [image, all, List.mem_flatten] at hv
    obtain ⟨part, hp, hv⟩ := hv
    unfold size
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
      omega
    · obtain ⟨g, hg, hv⟩ := List.mem_flatMap.1 hv
      have := h.small g hg
      unfold size at this
      simp only [record, List.mem_cons, List.not_mem_nil, or_false] at hv
      rcases h.ends g hg with ⟨x, hx, eq⟩ | ⟨x, hx, y, hy, eq⟩ <;> simp [eq] at hv <;> omega
    · obtain ⟨b, hb, hv⟩ := List.mem_flatMap.1 hv
      have := before (List.mem_range.1 hb)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
      omega
    · obtain ⟨b, hb, hv⟩ := List.mem_flatMap.1 hv
      obtain ⟨⟨c, e⟩, he, hv⟩ := List.mem_flatMap.1 hv
      have := other_end he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
      omega
    · rw [(List.mem_replicate.1 hv).2]; decide
    · rw [(List.mem_replicate.1 hv).2]; decide
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hv
      exact (h.small g hg).1
    · rcases List.mem_cons.1 hv with rfl | hv
      · omega
      · rw [← hF] at hv
        have := List.mem_range.1 (List.mem_filter.1 hv).1
        omega
    · obtain ⟨w, _, rfl⟩ := List.mem_map.1 hv
      exact Nat.mod_lt _ (by decide)
  have get (k : Nat) {i v start a : Nat} {part : List Nat} (hp : (parts G n s words b)[k]? = some part)
      (hs : ([8, 4 * G.length, 2 * n, 2 * ((List.range n).map deg).sum, n + 1, n + 1, G.length, F.length + 1,
        words.length].take k).sum = start) (hv : part[i]? = some v) (ha : a = b + start + i) : M a = v := by
    rw [ha, Nat.add_assoc]; exact read _ _ (part_some hp (by rw [List.map_take, lens, hs]) hv)
  have first (i v : Nat) (hv : [T.n, T.fired, T.height, T.words, words.length, T.table, T.lists, T.m][i]? = some v) : M (b + i) = v :=
    get 0 (start := 0) (by rw [all]; rfl) rfl hv rfl
  have rows {e : Nat} {g : Edge} (he : G[e]? = some g) {i v : Nat} (hi : i < 4) (hv : (record n g)[i]? = some v) :
      M (T.table + 4 * e + i) = v :=
    get 1 (start := 8) (by rw [all]; rfl) (by simp) ((block_get (f := record n) (k := 4) (fun _ => rfl) he hi).trans hv) (by omega)
  have index {a : Nat} (ha : a < n) {i v : Nat} (hi : i < 2)
      (hv : [T.lists + 2 * n + 2 * ((List.range a).map deg).sum, deg a][i]? = some v) : M (T.lists + 2 * a + i) = v :=
    get 2 (start := 8 + 4 * G.length) (by rw [all]; rfl) (by simp)
      ((block_get (k := 2) (fun _ => rfl) (List.getElem?_range ha) hi).trans hv) (by omega)
  have others {a : Nat} (ha : a < n) {j : Nat} {b e : Nat} (hj : (near G n a)[j]? = some (b, e)) {i v : Nat} (hi : i < 2)
      (hv : [b, T.rooms + e][i]? = some v) : M (T.lists + 2 * n + 2 * ((List.range a).map deg).sum + 2 * j + i) = v := by
    have small := (List.getElem?_eq_some_iff.1 hj).1
    rw [degree] at small
    refine get 3 (start := 8 + 4 * G.length + 2 * n) (by rw [all]; rfl) (by simp; omega)
      (((congrArg _ (by rw [sum_double])).trans (blocks_get ends_len ha (i := 2 * j + i) (by omega))).trans ((block_get (k := 2) (fun _ => rfl) hj hi).trans hv)) (by omega)
  have listed {a b e : Nat} (ha : a < n) (hb : (b, e) ∈ near G n a) : Listed T M a b e := by
    obtain ⟨j, hj⟩ := List.getElem?_of_mem hb
    have small := (List.getElem?_eq_some_iff.1 hj).1
    rw [degree] at small
    refine ⟨j, ?_, ?_, ?_⟩
    · rw [index ha (i := 1) (by decide) rfl]; exact small
    · have := others ha hj (i := 0) (by decide) rfl
      rwa [← index ha (i := 0) (by decide) rfl] at this
    · have := others ha hj (i := 1) (by decide) rfl
      rwa [← index ha (i := 0) (by decide) rfl] at this
  have entry {a j : Nat} (ha : a < n) (hj : j < deg a) : ∃ b e, (near G n a)[j]? = some (b, e) ∧ b ≤ n ∧ e < G.length := by
    obtain ⟨⟨b, e⟩, hb⟩ : ∃ x, (near G n a)[j]? = some x := ⟨_, List.getElem?_eq_getElem (by rw [degree]; exact hj)⟩
    exact ⟨b, e, hb, other_end (List.mem_of_getElem? hb)⟩
  have table_zero {a : Nat} (ha : a ≤ n) : M (T.fired + a) = 0 :=
    get 4 (i := a) (start := 8 + 4 * G.length + 2 * n + 2 * ((List.range n).map deg).sum) (by rw [all]; rfl) (by simp; omega)
      (by rw [List.getElem?_replicate, if_pos (by omega)]) (by omega)
  have given {j v : Nat} (hv : (F.length :: F)[j]? = some v) : M (T.words + j) = v :=
    get 7 (start := 8 + 4 * G.length + 2 * n + 2 * ((List.range n).map deg).sum + 2 * (n + 1) + G.length) (by rw [all]; rfl)
      (by simp; omega) hv (by omega)
  refine ⟨⟨⟨by omega, by omega, by omega, by omega, by omega, hr⟩, l_m.symm, seven.trans l_m.symm, table_zero (by omega),
    words_lt, ⟨by omega, ?_, ?_, ?_, ?_⟩, ?_, ?_, by omega, ?_⟩,
    ⟨first 0 _ rfl, first 1 _ rfl, first 2 _ rfl, first 3 _ rfl, first 5 _ rfl, first 6 _ rfl⟩, ?_, ?_, ?_⟩
  · intro a ha
    rw [l_n] at ha
    have := before ha
    have i0 := index ha (i := 0) (by decide) rfl
    rw [Nat.add_zero] at i0
    rw [i0, index ha (i := 1) (by decide) rfl]
    omega
  · intro a ha j hj
    rw [l_n] at ha
    rw [index ha (i := 1) (by decide) rfl] at hj
    have i0 := index ha (i := 0) (by decide) rfl
    rw [Nat.add_zero] at i0
    obtain ⟨b, e, hb, le, _⟩ := entry ha hj
    have := others ha hb (i := 0) (by decide) rfl
    rw [Nat.add_zero] at this
    rw [i0, this]; omega
  · intro a ha j hj
    rw [l_n] at ha
    rw [index ha (i := 1) (by decide) rfl] at hj
    have i0 := index ha (i := 0) (by decide) rfl
    rw [Nat.add_zero] at i0
    obtain ⟨b, e, hb, _, lt⟩ := entry ha hj
    exact ⟨e, by omega, by rw [i0]; exact others ha hb (i := 1) (by decide) rfl⟩
  · intro a ha
    have := index (l_n ▸ ha) (i := 0) (by decide) rfl
    rw [Nat.add_zero] at this
    omega
  · intro a ha
    exact get 5 (i := a) (start := 8 + 4 * G.length + 2 * n + 2 * ((List.range n).map deg).sum + (n + 1)) (by rw [all]; rfl) (by simp; omega)
      (by rw [List.getElem?_replicate, if_pos (by omega)]) (by omega)
  · intro a ha
    rw [Nat.zero_testBit]; exact table_zero (by omega)
  · intro e g he
    have small := (List.getElem?_eq_some_iff.1 he).1
    refine ⟨?_, rows he (by decide) rfl, rows he (by decide) rfl, ?_⟩
    · exact get 6 (start := 8 + 4 * G.length + 2 * n + 2 * ((List.range n).map deg).sum + 2 * (n + 1)) (by rw [all]; rfl)
        (by simp; omega) (by rw [List.getElem?_map, he]; rfl) (by omega)
    · have r0 := rows he (i := 0) (by decide) rfl
      have r1 := rows he (i := 1) (by decide) rfl
      rw [Nat.add_zero] at r0
      rw [l_n]
      rcases h.ends g (List.mem_of_getElem? he) with ⟨x, hx, eq⟩ | ⟨x, hx, y, hy, eq⟩
      · simp only [eq] at r0 r1
        exact .inl ⟨x, hx, eq, r0, r1, listed hx (mem_near.2 ⟨g, he, by simp [across, eq]⟩)⟩
      · simp only [eq] at r0 r1
        refine .inr ⟨x, hx, y, hy, eq, r0, r1, listed hx (mem_near.2 ⟨g, he, by simp [across, eq]⟩),
          listed hy (mem_near.2 ⟨g, he, ?_⟩)⟩
        by_cases xy : x = y <;> simp [across, eq, xy]
  · rw [l_n, hF]; exact given (j := 0) rfl
  · intro j v hv
    rw [l_n, hF] at hv
    rw [Nat.add_assoc, Nat.add_comm 1 j]
    exact given hv
  · rw [l_n, hF, first 4 _ rfl]; exact l_long.symm

theorem image_start {G : Graph} {n s : Nat} {words : List Nat} (h : Ready G n words.length) :
    Start G s (places G n (1 + (firing s n).length + words.length)) fun a => (image G n s words).getD a 0 := by
  obtain ⟨small, start⟩ := image_facts (s := s) h
  refine start _ (fun i v hv => ?_) rfl fun a => ?_
  · rw [Nat.zero_add, List.getD_eq_getElem?_getD, hv]; rfl
  · rw [List.getD_eq_getElem?_getD]
    cases eq : (image G n s words)[a]? with
    | none => decide
    | some v => exact small v (List.mem_of_getElem? eq)

theorem image_ends {G : Graph} {n s : Nat} {words : List Nat} {b : Nat} :
    b + (image G n s words b).length = (places G n (1 + (firing s n).length + words.length) b).size := by
  have ends_len (r a : Nat) : ((near G n a).flatMap fun e => [e.1, r + e.2]).length = 2 * (near G n a).length :=
    block_len (k := 2) (fun _ => rfl) _
  simp only [image, parts, List.length_flatten, List.map_cons, List.map_nil, block_len (f := record n) (k := 4) fun _ => rfl,
    List.length_flatMap, ends_len, sum_double, places]
  simp [sum_same]
  omega

theorem image_length {G : Graph} {n s : Nat} {words : List Nat} :
    (image G n s words).length = (places G n (1 + (firing s n).length + words.length)).size := by
  rw [← image_ends, Nat.zero_add]

/-! ## Graphs with room in the memory -/

theorem sum_add (f g : Nat → Nat) (n : Nat) :
    ((List.range n).map fun a => f a + g a).sum = ((List.range n).map f).sum + ((List.range n).map g).sum := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_range_succ, sum_range_succ, sum_range_succ, ih]; omega

theorem sum_le {f g : Nat → Nat} (h : ∀ a, f a ≤ g a) (n : Nat) :
    ((List.range n).map f).sum ≤ ((List.range n).map g).sum := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => rw [sum_range_succ, sum_range_succ]; have := h n; omega

theorem sum_single (x n : Nat) : ((List.range n).map fun a => (decide (x = a)).toNat).sum = (decide (x < n)).toNat := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sum_range_succ, ih]
    by_cases a : x < n <;> by_cases b : x = n
    · omega
    all_goals simp [Nat.lt_succ_iff_lt_or_eq, a, b]

/-- An edge is in the lists of at most two detectors. -/
private theorem across_twice (n k : Nat) (g : Edge) : ((List.range k).map fun a => (across n a g).isSome.toNat).sum ≤ 2 := by
  have one (x : Nat) := sum_single x k
  have small (b : Bool) : b.toNat ≤ 1 := by cases b <;> decide
  unfold across
  split
  · rename_i x _
    refine Nat.le_trans (sum_le (g := fun a => (decide (x = a)).toNat) (fun a => ?_) k) ?_
    · by_cases e : x = a <;> simp [e]
    · rw [one]; have := small (decide (x < k)); omega
  · rename_i x y _
    refine Nat.le_trans (sum_le (g := fun a => (decide (x = a)).toNat + (decide (y = a)).toNat) (fun a => ?_) k) ?_
    · by_cases e : x = a <;> by_cases e' : y = a <;> simp [e, e']
    · rw [sum_add, one, one]; have := small (decide (x < k)); have := small (decide (y < k)); omega
  · exact Nat.le_trans (Nat.le_of_eq ((sum_same 0 k).trans (Nat.zero_mul k))) (Nat.zero_le 2)

theorem near_sum (G : Graph) (n k : Nat) : ((List.range k).map fun a => (near G n a).length).sum ≤ 2 * G.length := by
  unfold near
  generalize 0 = start
  induction G generalizing start with
  | nil => exact Nat.le_of_eq ((sum_same 0 k).trans (Nat.zero_mul k))
  | cons g G ih =>
    have split (a : Nat) : (((g :: G).zipIdx start).filterMap fun g => (across n a g.1).map (·, g.2)).length
        = (across n a g).isSome.toNat + ((G.zipIdx (start + 1)).filterMap fun g => (across n a g.1).map (·, g.2)).length := by
      rw [List.zipIdx_cons, List.filterMap_cons]
      cases across n a g <;> simp <;> omega
    simp only [split, sum_add]
    have := across_twice n k g
    have := ih (start + 1)
    rw [List.length_cons]; omega

/-- A quick test for `Ready`. -/
def ready (G : Graph) (n long : Nat) (b : Nat := 0) : Bool :=
  G.all (fun g => (match g.D with
    | [a] => a.blt n
    | [a, b] => a.blt n && b.blt n
    | _ => false) && (2 * g.w).blt size && g.obs.blt size) && (b + 11 + 13 * G.length + 5 * n + long).blt 1073741824

theorem Ready.of {G : Graph} {n long l b : Nat} (h : ready G n long b = true) (hl : l ≤ long) : Ready G n l b := by
  simp only [ready, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at h
  obtain ⟨each, room⟩ := h
  refine ⟨fun g hg => ?_, fun g hg => ⟨(each g hg).1.2, (each g hg).2⟩, ?_⟩
  · have := (each g hg).1.1
    split at this
    · rename_i a eq; exact .inl ⟨a, by simpa using this, eq⟩
    · rename_i a b eq
      simp only [Bool.and_eq_true, Nat.blt_eq] at this
      exact .inr ⟨a, this.1, b, this.2, eq⟩
    · simp at this
  · have := near_sum G n n
    simp only [places]; omega

/-! ## The decoder -/


open Machine (boot)

open Classical in
/-- What the program `p` answers, if it does not refuse. -/
noncomputable def verdict (p : Stmt) (memory : List Nat) : Option Nat :=
  if h : ∃ t, Ends p (begin memory) t then some (h.choose.var 15) else none

theorem verdict_eq {p : Stmt} {memory : List Nat} {t : State} (h : Ends p (begin memory) t) : verdict p memory = some (t.var 15) := by
  have some : ∃ t, Ends p (begin memory) t := ⟨t, h⟩
  rw [verdict, dif_pos some, some.choose_spec.unique h]

/-- What holds at the end holds for the answer. -/
theorem verdict_holds {p : Stmt} {memory : List Nat} {A : Nat → Prop} (w : wp p (fun t => A (t.var 15)) (begin memory)) {l : Nat}
    (h : verdict p memory = some l) : A l := by
  unfold verdict at h
  split at h
  · rename_i ends
    rcases wp_ends w with ⟨_, none⟩ | ⟨t, ht, good, _⟩
    · exact absurd ends.choose_spec (none _)
    · rw [ends.choose_spec.unique ht] at h
      cases h
      exact good
  · cases h

/-- **The decoder that proves its answers.**  Whatever `propose` says about the syndrome, up to `long` words, goes to the program `p`.
Only if this program refuses, the decoder `D₀` is asked. -/
noncomputable def judged (p : Stmt) (G : Graph) (n long : Nat) (propose : Nat → List Nat) (D₀ : Nat → Nat) (s : Nat) : Nat :=
  (verdict p (image G n s ((propose s).take long))).getD (D₀ s)

/-- With `Checker.program`. -/
noncomputable abbrev certified := judged program

/-- Every answer that the program gives has minimum weight, up to `κ`. -/
theorem verdict_best {p : Stmt} {κ : Nat} (sound : Sound p κ) {G : Graph} {n s : Nat} {words : List Nat}
    (ready : Ready G n words.length) (hs : s < 2 ^ n) {l : Nat} (h : verdict p (image G n s words) = some l) :
    ∃ x, G.Best s x κ ∧ G.observables x = l := by
  have w := sound (image_start ready) hs fun _ => 0
  rw [← image_length] at w
  exact verdict_holds (A := fun l => ∃ x, G.Best s x κ ∧ G.observables x = l) w h

/-- **It keeps the contract of minimum-weight decoding** up to `κ`, for any program `propose` at all. -/
theorem judged_minWeight {p : Stmt} {κ : Nat} (sound : Sound p κ) {G : Graph} {n long : Nat} (h : ready G n long = true)
    (propose : Nat → List Nat) {D₀ : Nat → Nat} (h₀ : MinWeight G D₀ κ) : MinWeight G (judged p G n long propose D₀) κ := by
  rintro s ⟨x, hx⟩
  have ok : Ready G n ((propose s).take long).length := Ready.of h (by rw [List.length_take]; exact Nat.min_le_left _ _)
  have hs : s < 2 ^ n := hx ▸ ok.ends.syndrome_lt x
  unfold judged
  cases e : verdict p (image G n s ((propose s).take long)) with
  | none => exact h₀ s ⟨x, hx⟩
  | some l => exact verdict_best sound ok hs e

theorem certified_minWeight {G : Graph} {n long : Nat} (h : ready G n long = true) (propose : Nat → List Nat) {D₀ : Nat → Nat}
    (h₀ : MinWeight G D₀) : MinWeight G (certified G n long propose D₀) := judged_minWeight program_sound h propose h₀

/-! ## The order of the edges -/

theorem ready_perm {G G' : Graph} (order : G.Perm G') {n long : Nat} (h : ready G' n long = true) : ready G n long = true := by
  simp only [ready] at h ⊢
  rwa [order.all_eq, order.length_eq]

/-- The decoder for `G`, whose edges are those of `G'` in any order, keeps the contract for `G'`.  So a file can list the edges
in another order than the decoder. -/
theorem judged_any_order {p : Stmt} {κ : Nat} (sound : Sound p κ) {G G' : Graph} (order : G.Perm G') {n long : Nat}
    (h : ready G' n long = true) (propose : Nat → List Nat) : MinWeight G' (judged p G n long propose (lightest G)) κ :=
  (judged_minWeight sound (ready_perm order h) propose ((lightest_minWeight G).mono (Nat.zero_le _))).perm order.symm

theorem certified_any_order {G G' : Graph} (order : G.Perm G') {n long : Nat} (h : ready G' n long = true)
    (propose : Nat → List Nat) : MinWeight G' (certified G n long propose (lightest G)) :=
  judged_any_order program_sound order h propose

/-! ## The machine code -/

theorem program_fits : program.fits = true := by decide +kernel


/-- The processor stops with a one in `x1` and the answer of the program in `x24`, or with a zero in `x1` if it refuses. -/
theorem verdict_runs {p : Stmt} (fits : p.fits = true) {memory : List Nat} {Q : State → Prop} (w : wp p Q (begin memory))
    (big : memory.length ≤ 1073741824) : ∃ k c, Machine.run p.words memory.length k (boot memory) = some c ∧
      (c.reg 1 = 1 ∧ verdict p memory = some (c.reg 24) ∨ c.reg 1 = 0 ∧ verdict p memory = none) := by
  obtain ⟨ends, refuses⟩ := compile_correct fits (s := begin memory) big (c := boot memory) ⟨fun _ _ => rfl, rfl⟩ rfl
  rcases wp_ends w with ⟨r, none⟩ | ⟨t, ht, _, _⟩
  · obtain ⟨k, c, run, zero⟩ := refuses r
    exact ⟨k, c, run, .inr ⟨zero, dif_neg fun ⟨t, ht⟩ => none t ht⟩⟩
  · obtain ⟨k, c, run, one, same⟩ := ends t ht
    exact ⟨k, c, run, .inl ⟨one, by rw [verdict_eq ht, ← same.var 15 (by decide)]⟩⟩

/-- **The machine code gives the answers of the decoder.**  From the image of the syndrome and the proposal, the processor stops.
If there is a one in `x1` then, the answer of the decoder is in `x24`.  If there is a zero, then the decoder answers with
`D₀`. -/
theorem judged_runs {p : Stmt} {κ : Nat} (sound : Sound p κ) (fits : p.fits = true) {G : Graph} {n long : Nat}
    (h : ready G n long = true) (propose : Nat → List Nat) (D₀ : Nat → Nat) {s : Nat} (hs : s < 2 ^ n) :
    ∃ k c, Machine.run p.words (image G n s ((propose s).take long)).length k (boot (image G n s ((propose s).take long))) = some c ∧
      (c.reg 1 = 1 ∧ judged p G n long propose D₀ s = c.reg 24 ∨ c.reg 1 = 0 ∧ judged p G n long propose D₀ s = D₀ s) := by
  have ok : Ready G n ((propose s).take long).length := Ready.of h (by rw [List.length_take]; exact Nat.min_le_left _ _)
  have start := image_start (s := s) ok
  have w := sound start hs fun _ => 0
  rw [← image_length] at w
  obtain ⟨k, c, run, result⟩ := verdict_runs fits w (by rw [image_length]; exact Nat.le_of_lt start.loaded.ok.small)
  refine ⟨k, c, run, ?_⟩
  unfold judged
  rcases result with ⟨one, e⟩ | ⟨zero, e⟩
  · exact .inl ⟨one, by rw [e]; rfl⟩
  · exact .inr ⟨zero, by rw [e]; rfl⟩

theorem certified_runs {G : Graph} {n long : Nat} (h : ready G n long = true) (propose : Nat → List Nat) (D₀ : Nat → Nat) {s : Nat}
    (hs : s < 2 ^ n) : ∃ k c, Machine.run program.words (image G n s ((propose s).take long)).length k
        (boot (image G n s ((propose s).take long))) = some c ∧
      (c.reg 1 = 1 ∧ certified G n long propose D₀ s = c.reg 24 ∨ c.reg 1 = 0 ∧ certified G n long propose D₀ s = D₀ s) :=
  judged_runs program_sound program_fits h propose D₀ hs

end DecoderProof.Checker
