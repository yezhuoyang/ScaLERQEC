import DecoderProof.TablesQuick
import DecoderProof.Promised
/-!
# The memory of a program for one graph, without its list

The theorems for every graph ask that the memory has its size and that its numbers are words: `Tabled.sized`.  Here this follows from a few facts
about the graph, `Roomy`, which the kernel decides quickly.  So a theorem about a large circuit needs no list of the numbers in its memory.
-/
namespace DecoderProof.IR.Named
open Plan
variable {M : Plan} {B : Board} {turns : Nat}

/-- How many words a key takes behind the cells, at most. -/
def taken (M : Plan) (B : Board) : Key → Nat
  | .array a => match M.arrays[a + 1]? with
    | some (b, e) => words B b e
    | none => 0
  | .weight | .flips => B.graph.length
  | .list false => B.graph.length + 1 + (B.graph.map fun g => g.D.length).sum
  | .list true => B.detectors + 1 + B.detectors * B.graph.length
  | _ => 0

/-- What the kernel decides for a graph: the numbers in it are words, and there is room for its tables. -/
structure Roomy (M : Plan) (B : Board) (turns : Nat) : Prop where
  total : M.keys[2]? = some .total
  turns : turns < 18446744073709551616
  edges : B.graph.length < 4294967296
  detectors : B.detectors < 4294967296
  sizes : (M.keys.all fun k => match k with | .size e => decide (e.val B < 4294967296) | _ => true) = true
  weights : (B.graph.all fun g => decide (g.w < 4294967296)) = true
  flips : (B.graph.all fun g => decide (g.obs < 4294967296)) = true
  room : M.keys.length + (M.keys.map (taken M B)).sum + (B.detectors + 31) / 32 ≤ 1073741824

instance : Decidable (Roomy M B turns) := decidable_of_iff (M.keys[2]? = some .total ∧ turns < 18446744073709551616 ∧ B.graph.length < 4294967296 ∧
    B.detectors < 4294967296 ∧ (M.keys.all fun k => match k with | .size e => decide (e.val B < 4294967296) | _ => true) = true ∧
    (B.graph.all fun g => decide (g.w < 4294967296)) = true ∧ (B.graph.all fun g => decide (g.obs < 4294967296)) = true ∧
    M.keys.length + (M.keys.map (taken M B)).sum + (B.detectors + 31) / 32 ≤ 1073741824)
  ⟨fun ⟨a, b, c, d, e, f, g, h⟩ => ⟨a, b, c, d, e, f, g, h⟩, fun ⟨a, b, c, d, e, f, g, h⟩ => ⟨a, b, c, d, e, f, g, h⟩⟩

private theorem heads_le : ∀ {ls : List (List Nat)} {s x : Nat}, x ∈ heads s ls → x ≤ s + ls.flatten.length
  | [], s, x, h => by rw [List.mem_singleton.1 h]; exact Nat.le_add_right _ _
  | l :: ls, s, x, h => by
    rw [List.flatten_cons, List.length_append]
    rcases List.mem_cons.1 h with rfl | h
    · omega
    · have := heads_le h; omega

private theorem heads_length : ∀ {ls : List (List Nat)} {s : Nat}, (heads s ls).length = ls.length + 1
  | [], _ => rfl
  | _ :: _, _ => congrArg (· + 1) heads_length

private theorem flatten_le {n : Nat} : ∀ {ls : List (List Nat)}, (∀ l ∈ ls, l.length ≤ n) → ls.flatten.length ≤ ls.length * n
  | [], _ => Nat.zero_le _
  | l :: ls, h => by
    rw [List.flatten_cons, List.length_append, List.length_cons, Nat.succ_mul]
    have := h l (.head _); have := flatten_le (ls := ls) fun l' i => h l' (.tail _ i); omega

private theorem content_length {s : Nat} {k : Key} : (content M B s k).length ≤ taken M B k := by
  cases k with
  | array a =>
    show (match M.arrays[a + 1]? with | some (b, e) => List.replicate (words B b e) 0 | none => []).length ≤
      match M.arrays[a + 1]? with | some (b, e) => words B b e | none => 0
    cases M.arrays[a + 1]? <;> simp
  | weight | flips => exact Nat.le_of_eq (List.length_map _)
  | list near =>
    show (heads (s + ((List.range (B.rows near)).map (B.list near)).length + 1) _ ++ _).length ≤ _
    rw [List.length_append, heads_length]
    cases near with
    | false =>
      rw [B.ends_eq]
      show (B.graph.map Edge.D).length + 1 + (B.graph.map Edge.D).flatten.length ≤ B.graph.length + 1 + _
      rw [List.length_map, List.length_flatten, List.map_map]; exact Nat.le_refl _
    | true =>
      rw [List.length_map, List.length_range]
      have := flatten_le (n := B.graph.length) (ls := (List.range (B.rows true)).map (B.list true)) fun l i => by
        obtain ⟨d, _, rfl⟩ := List.mem_map.1 i
        exact Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_eq List.length_range)
      rw [List.length_map, List.length_range] at this
      exact Nat.add_le_add_left this _
  | _ => exact Nat.zero_le _

private theorem lay_length : ∀ {ks : List Key} {s : Nat}, ((lay M B s ks).map (·.2)).flatten.length ≤ (ks.map (taken M B)).sum
  | [], _ => Nat.le_refl _
  | k :: ks, s => by
    simp only [lay, List.map_cons, List.flatten_cons, List.length_append, List.sum_cons]
    exact Nat.add_le_add content_length lay_length

private theorem lay_count : ∀ {ks : List Key} {s : Nat}, (lay M B s ks).length = ks.length
  | [], _ => rfl
  | _ :: _, _ => congrArg (· + 1) lay_count

/-- Each part begins behind the parts before it, and its numbers are words. -/
private theorem lay_words (R : Roomy M B turns) (inside : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) : ∀ {ks : List Key} {s : Nat},
    s + ((lay M B s ks).map (·.2)).flatten.length < 4294967296 → ∀ p ∈ lay M B s ks,
      p.1 ≤ s + ((lay M B s ks).map (·.2)).flatten.length ∧ ∀ w ∈ p.2, w < 4294967296
  | k :: ks, s, low, p, h => by
    simp only [lay, List.map_cons, List.flatten_cons, List.length_append] at low h ⊢
    rcases List.mem_cons.1 h with rfl | h
    · refine ⟨Nat.le_add_right _ _, fun w i => ?_⟩
      have low : s + (content M B s k).length < 4294967296 := by omega
      cases k with
      | array a =>
        have i : w ∈ (match M.arrays[a + 1]? with | some (b, e) => List.replicate (words B b e) 0 | none => []) := i
        cases e : M.arrays[a + 1]? with
        | none => rw [e] at i; exact nomatch i
        | some q => rw [e] at i; rw [(List.mem_replicate.1 i).2]; decide
      | weight =>
        obtain ⟨g, j, rfl⟩ := List.mem_map.1 i
        exact of_decide_eq_true (List.all_eq_true.1 R.weights g j)
      | flips =>
        obtain ⟨g, j, rfl⟩ := List.mem_map.1 i
        exact of_decide_eq_true (List.all_eq_true.1 R.flips g j)
      | list near =>
        have low : s + (heads (s + ((List.range (B.rows near)).map (B.list near)).length + 1) ((List.range (B.rows near)).map (B.list near)) ++
          ((List.range (B.rows near)).map (B.list near)).flatten).length < 4294967296 := low
        rw [List.length_append, heads_length] at low
        rcases List.mem_append.1 i with i | i
        · have := heads_le i; omega
        · obtain ⟨l, i, j⟩ := List.mem_flatten.1 i
          obtain ⟨x, _, rfl⟩ := List.mem_map.1 i
          cases near with
          | false =>
            have j : w ∈ (B.graph[x]?.map Edge.D).getD [] := j
            cases e : B.graph[x]? with
            | none => rw [e] at j; exact nomatch j
            | some g => rw [e] at j; exact Nat.lt_trans (inside g (List.mem_of_getElem? e) w j) R.detectors
          | true => exact Nat.lt_trans (List.mem_range.1 (List.mem_filter.1 j).1) R.edges
      | _ => exact nomatch i
    · have ⟨a, b⟩ := lay_words R inside (ks := ks) (s := s + (content M B s k).length) (by omega) p h
      exact ⟨by omega, b⟩

/-- **The memory has its size, and its numbers are words.** -/
theorem sized_of {p : Stmt} (R : Roomy M B turns) (inside : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) : (tabled M B turns p).sized = true := by
  have cells : (List.zipWith (fun k (p : Nat × List Nat) => cellOf B turns (M.keys.length + (rest M B).length) k p.1) M.keys
      (lay M B M.keys.length M.keys)).length = M.keys.length := by
    rw [List.length_zipWith, lay_count, Nat.min_self]
  have length : (tables M B turns).length = M.keys.length + (rest M B).length := by rw [tables, List.length_append, cells]
  have short : (rest M B).length ≤ (M.keys.map (taken M B)).sum := lay_length
  have room := R.room
  have parts := lay_words R inside (ks := M.keys) (s := M.keys.length) (by show M.keys.length + (rest M B).length < _; omega)
  simp only [Tabled.sized, tabled, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, length]
  refine ⟨⟨⟨Nat.le_add_right _ _, by omega⟩, fun w i => ?_⟩, ?_⟩
  · show w < 4294967296
    rcases List.mem_append.1 i with i | i
    · obtain ⟨c, h, rfl⟩ := List.mem_iff_getElem.1 i
      rw [cells] at h
      rw [List.getElem_zipWith]
      have low := (parts _ (List.getElem_mem (by rw [lay_count]; exact h))).1
      have low : _ ≤ M.keys.length + (rest M B).length := low
      have key : M.keys[c] ∈ M.keys := List.getElem_mem _
      generalize M.keys[c] = k at key ⊢
      cases k with
      | turns => exact Nat.mod_lt _ (by decide)
      | high => exact Nat.div_lt_of_lt_mul R.turns
      | total => show _ + _ < _; omega
      | syndrome => show _ + _ < _; omega
      | size e => exact of_decide_eq_true (List.all_eq_true.1 R.sizes _ key)
      | «variable» x => show 0 < _; decide
      | _ => exact Nat.lt_of_le_of_lt low (by omega)
    · obtain ⟨l, i, j⟩ := List.mem_flatten.1 i
      obtain ⟨q, h, rfl⟩ := List.mem_map.1 i
      exact (parts q h).2 w j
  · have first : 2 < M.keys.length := (List.getElem?_eq_some_iff.1 R.total).1
    rw [List.getD_eq_getElem?_getD, tables, List.getElem?_append_left (by rw [cells]; exact first), List.getElem?_eq_getElem (by rw [cells]; exact first),
      List.getElem_zipWith, (List.getElem?_eq_some_iff.1 R.total).2]
    rfl

/-- `Size.val`, but the kernel goes only once through the graph for its longest list of ends. -/
def Size.direct (B : Board) : Size → Nat
  | .longest false => (B.graph.map fun g => g.D.length).foldl max 0
  | .add a b => a.direct B + b.direct B
  | .sub a b | .over a b => a.direct B - b.direct B
  | .mul a b => a.direct B * b.direct B
  | .pow a b => a.direct B ^ b.direct B
  | .longest true => (Size.longest true).val B
  | .num n => n
  | .edges => B.graph.length
  | .detectors => B.detectors
  | .observables => B.observables

theorem Size.val_direct : ∀ s : Size, s.val B = s.direct B
  | .longest false => by
    show ((List.range B.graph.length).map fun i => (B.ends i).length).foldl max 0 = (B.graph.map fun g => g.D.length).foldl max 0
    congr 1
    exact List.ext_getElem (by simp) fun i h h' => by simp only [List.length_map] at h'; simp [Board.ends, h']
  | .longest true | .num _ | .edges | .detectors | .observables => rfl
  | .add a b => by rw [Size.val, Size.direct, a.val_direct, b.val_direct]
  | .sub a b => by rw [Size.val, Size.direct, a.val_direct, b.val_direct]
  | .over a b => by rw [Size.val, Size.direct, a.val_direct, b.val_direct]
  | .mul a b => by rw [Size.val, Size.direct, a.val_direct, b.val_direct]
  | .pow a b => by rw [Size.val, Size.direct, a.val_direct, b.val_direct]

end DecoderProof.IR.Named
