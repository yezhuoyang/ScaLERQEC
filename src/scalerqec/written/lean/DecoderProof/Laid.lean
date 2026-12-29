import DecoderProof.Simulated
import DecoderProof.Tabled
/-!
# The memory of a program, for every graph

`tables M B turns` is the memory of a program with the plan `M` for the graph `B`, up to the syndrome: a cell for each key, then the
tables of the graph and the arrays.  `laid` proves that everything is where the program looks for it, for every graph.
-/
namespace DecoderProof.IR.Named
open Plan

/-- Where each list begins, and where the last one ends. -/
def heads : Nat → List (List Nat) → List Nat
  | s, [] => [s]
  | s, l :: ls => s :: heads (s + l.length) ls

/-- What a key brings to the memory behind the cells, if this begins at the address `s`. -/
def content (M : Plan) (B : Board) (s : Nat) : Key → List Nat
  | .array a => match M.arrays[a + 1]? with
    | some (b, e) => List.replicate (words B b e) 0
    | none => []
  | .weight => B.graph.map Edge.w
  | .flips => B.graph.map Edge.obs
  | .list near => let ls := (List.range (B.rows near)).map (B.list near)
    heads (s + ls.length + 1) ls ++ ls.flatten
  | _ => []

/-- For each key where its part begins, and this part. -/
def lay (M : Plan) (B : Board) : Nat → List Key → List (Nat × List Nat)
  | _, [] => []
  | s, k :: ks => let c := content M B s k
    (s, c) :: lay M B (s + c.length) ks

/-- What is in a cell, if the syndrome begins at `last`. -/
def cellOf (B : Board) (turns last : Nat) (k : Key) (start : Nat) : Nat := match k with
  | .turns => turns % IR.size
  | .high => turns / IR.size
  | .total => last + (B.detectors + 31) / 32
  | .syndrome => last
  | .size e => e.val B
  | .variable _ => 0
  | _ => start

/-- What comes after the cells. -/
def rest (M : Plan) (B : Board) : List Nat := ((lay M B M.keys.length M.keys).map (·.2)).flatten

/-- The memory before the syndrome. -/
def tables (M : Plan) (B : Board) (turns : Nat) : List Nat :=
  List.zipWith (fun k (p : Nat × List Nat) => cellOf B turns (M.keys.length + (rest M B).length) k p.1) M.keys
    (lay M B M.keys.length M.keys) ++ rest M B

/-- The memory for a syndrome. -/
def memory (M : Plan) (B : Board) (turns s : Nat) : List Nat := tables M B turns ++ Tabled.split B.detectors s

/-- The numbers in the graph are in their ranges, and the memory is not too large. -/
structure Fine (M : Plan) (B : Board) : Prop where
  first : M.arrays[0]? = some (true, .detectors)
  ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors
  room : M.keys.length + (rest M B).length + (B.detectors + 31) / 32 < IR.size

variable {M : Plan} {B : Board} {turns s : Nat}

/-! ## The parts behind the cells -/

private theorem lay_length : ∀ {s : Nat} {ks : List Key}, (lay M B s ks).length = ks.length
  | _, [] => rfl
  | _, _ :: _ => congrArg (· + 1) lay_length

private theorem lay_content : ∀ {s : Nat} {ks : List Key} {c : Nat} {k : Key}, ks[c]? = some k →
    ∃ st, (lay M B s ks)[c]? = some (st, content M B st k)
  | s, k :: ks, 0, k', h => by cases h; exact ⟨s, rfl⟩
  | s, k :: ks, c + 1, k', h => lay_content (ks := ks) h

/-- Each part is in its place in what comes behind the cells. -/
private theorem lay_place : ∀ {s : Nat} {ks : List Key} {c st : Nat} {l : List Nat}, (lay M B s ks)[c]? = some (st, l) →
    s ≤ st ∧ st + l.length ≤ s + ((lay M B s ks).map (·.2)).flatten.length ∧
      ∀ i < l.length, ((lay M B s ks).map (·.2)).flatten[st - s + i]? = l[i]?
  | s, k :: ks, 0, st, l, h => by
    injection h with h; injection h with h h'; subst h; subst h'
    refine ⟨Nat.le_refl _, ?_, fun i hi => ?_⟩
    · simp only [lay, List.map_cons, List.flatten_cons, List.length_append]; omega
    · simp only [lay, List.map_cons, List.flatten_cons, Nat.sub_self, Nat.zero_add]
      exact List.getElem?_append_left hi
  | s, k :: ks, c + 1, st, l, h => by
    obtain ⟨a, b, e⟩ := lay_place (ks := ks) h
    simp only [lay, List.map_cons, List.flatten_cons, List.length_append]
    refine ⟨by omega, by omega, fun i hi => ?_⟩
    rw [List.getElem?_append_right (by omega), ← e i hi]
    congr 1; omega

private theorem lay_apart : ∀ {s : Nat} {ks : List Key} {c c' st st' : Nat} {l l' : List Nat}, (lay M B s ks)[c]? = some (st, l) →
    (lay M B s ks)[c']? = some (st', l') → c < c' → st + l.length ≤ st'
  | s, k :: ks, 0, c' + 1, st, st', l, l', h, h', _ => by
    injection h with h; injection h with h e; subst h; subst e
    exact (lay_place (ks := ks) h').1
  | s, k :: ks, c + 1, c' + 1, st, st', l, l', h, h', lt => lay_apart (ks := ks) h h' (by omega)

/-! ## Lists of the graph -/

private theorem heads_length : ∀ {s : Nat} {ls : List (List Nat)}, (heads s ls).length = ls.length + 1
  | _, [] => rfl
  | _, _ :: _ => congrArg (· + 1) heads_length

/-- The rows for the list number `i`, and its numbers. -/
private theorem heads_row : ∀ {s : Nat} {ls : List (List Nat)} {i : Nat} {l : List Nat}, ls[i]? = some l →
    ∃ b, (heads s ls)[i]? = some b ∧ (heads s ls)[i + 1]? = some (b + l.length) ∧ s ≤ b ∧ b + l.length ≤ s + ls.flatten.length ∧
      ∀ j d, l[j]? = some d → ls.flatten[b - s + j]? = some d
  | s, l :: ls, 0, l', h => by
    cases h
    refine ⟨s, rfl, ?_, Nat.le_refl _, ?_, fun j d e => ?_⟩
    · cases ls <;> rfl
    · simp only [List.flatten_cons, List.length_append]; omega
    · have : j < l.length := by
        rcases Nat.lt_or_ge j l.length with h | h
        · exact h
        · rw [List.getElem?_eq_none h] at e; cases e
      rw [Nat.sub_self, Nat.zero_add, List.flatten_cons, List.getElem?_append_left this]; exact e
  | s, l :: ls, i + 1, l', h => by
    obtain ⟨b, one, two, le, le', items⟩ := heads_row (s := s + l.length) (ls := ls) h
    refine ⟨b, one, two, by omega, by simp only [List.flatten_cons, List.length_append]; omega, fun j d e => ?_⟩
    rw [List.flatten_cons, List.getElem?_append_right (by omega), ← items j d e]
    congr 1; omega

/-! ## Everything is in its place -/

private theorem tables_length : (tables M B turns).length = M.keys.length + (rest M B).length := by
  rw [tables, List.length_append, List.length_zipWith, lay_length, Nat.min_self]

private theorem split_length (n s : Nat) : (Tabled.split n s).length = (n + 31) / 32 := by simp [Tabled.split]

theorem memory_length : (memory M B turns s).length = M.keys.length + (rest M B).length + (B.detectors + 31) / 32 := by
  rw [memory, List.length_append, tables_length, split_length]

private theorem index {k : Key} (h : k ∈ M.keys) : M.keys[M.cell k]? = some k := by
  have := List.idxOf_lt_length_iff.2 h
  rw [Plan.cell, List.getElem?_eq_getElem this]
  exact congrArg some (eq_of_beq (List.findIdx_getElem (p := (· == k)) (w := this)))

/-- The cell of a key, and where its part begins. -/
private theorem at_cell {k : Key} (h : k ∈ M.keys) : ∃ st, (lay M B M.keys.length M.keys)[M.cell k]? = some (st, content M B st k) ∧
    (memory M B turns s).getD (M.cell k) 0 = cellOf B turns (M.keys.length + (rest M B).length) k st := by
  obtain ⟨st, e⟩ := lay_content (M := M) (B := B) (s := M.keys.length) (index h)
  have small := List.idxOf_lt_length_iff.2 h
  refine ⟨st, e, ?_⟩
  rw [memory, tables, List.append_assoc, List.getD_eq_getElem?_getD, List.getElem?_append_left (by
    rw [List.length_zipWith, lay_length, Nat.min_self]; exact small), List.getElem?_zipWith, index h, e]
  rfl

/-- A word of the part of a key. -/
private theorem at_part {c st : Nat} {l : List Nat} (h : (lay M B M.keys.length M.keys)[c]? = some (st, l)) {i : Nat} (hi : i < l.length) :
    (memory M B turns s).getD (st + i) 0 = l[i] := by
  obtain ⟨low, high, e⟩ := lay_place h
  have := e i hi
  rw [memory, tables, List.append_assoc, List.getD_eq_getElem?_getD, List.getElem?_append_right (by
      rw [List.length_zipWith, lay_length, Nat.min_self]; omega), List.length_zipWith, lay_length, Nat.min_self,
    List.getElem?_append_left (by rw [rest]; omega), rest, show st + i - M.keys.length = st - M.keys.length + i by omega, this,
    List.getElem?_eq_getElem hi]
  rfl

/-- The addresses of an array. -/
private theorem at_array (f : Fine M B) {a : Nat} {b : Bool} {e : Size} (eq : M.arrays[a]? = some (b, e)) (k : .of a ∈ M.keys) :
    let m := fun a => (memory M B turns s).getD a 0
    (a = 0 ∧ M.base m a = M.keys.length + (rest M B).length ∧ words B b e = (B.detectors + 31) / 32) ∨
      ∃ a', a = a' + 1 ∧ (lay M B M.keys.length M.keys)[M.cell (.of a)]? = some (M.base m a, List.replicate (words B b e) 0) := by
  obtain ⟨st, l, c⟩ := at_cell (turns := turns) (s := s) k
  cases a with
  | zero =>
    rw [f.first] at eq; cases eq
    exact .inl ⟨rfl, c, rfl⟩
  | succ a =>
    refine .inr ⟨a, rfl, ?_⟩
    have : M.base (fun a => (memory M B turns s).getD a 0) (a + 1) = st := c
    rw [this, l]
    simp only [Key.of, content, eq]

/-! ## The plan is right -/

private theorem of_inj {a a' : Nat} (h : Key.of a = Key.of a') : a = a' := by
  cases a <;> cases a' <;> simp_all [Key.of]

private theorem cell_inj {k k' : Key} (h : k ∈ M.keys) (h' : k' ∈ M.keys) (e : M.cell k = M.cell k') : k = k' := by
  have := index h
  rw [e, index h'] at this
  exact (Option.some.inj this).symm

private theorem words_length {B : Board} {b : Bool} {e : Size} : (List.replicate (words B b e) 0).length = words B b e := List.length_replicate

/-- Arrays do not share addresses with each other, and they come after the cells. -/
private theorem arrays_apart (f : Fine M B) {a a' : Nat} {b b' : Bool} {e e' : Size} (eq : M.arrays[a]? = some (b, e))
    (eq' : M.arrays[a']? = some (b', e')) (k : .of a ∈ M.keys) (k' : .of a' ∈ M.keys) (n : a ≠ a') :
    let m := fun a => (memory M B turns s).getD a 0
    M.base m a + words B b e ≤ M.base m a' ∨ M.base m a' + words B b' e' ≤ M.base m a := by
  have cells : M.cell (.of a) ≠ M.cell (.of a') := fun h => n (of_inj (cell_inj k k' h))
  rcases at_array (turns := turns) (s := s) f eq k with ⟨rfl, z, _⟩ | ⟨c, rfl, l⟩ <;>
    rcases at_array (turns := turns) (s := s) f eq' k' with ⟨rfl, z', _⟩ | ⟨c', rfl, l'⟩
  · exact absurd rfl n
  · have := (lay_place l').2.1
    rw [words_length] at this
    exact .inr (by rw [z]; exact this)
  · have := (lay_place l).2.1
    rw [words_length] at this
    exact .inl (by rw [z']; exact this)
  · rcases Nat.lt_or_gt_of_ne cells with h | h
    · have := lay_apart l l' h; rw [words_length] at this; exact .inl this
    · have := lay_apart l' l h; rw [words_length] at this; exact .inr this

private theorem array_after (f : Fine M B) {a : Nat} {b : Bool} {e : Size} (eq : M.arrays[a]? = some (b, e)) (k : .of a ∈ M.keys) :
    let m := fun a => (memory M B turns s).getD a 0
    M.keys.length ≤ M.base m a ∧ M.base m a + words B b e ≤ (memory M B turns s).length := by
  rw [memory_length]
  rcases at_array (turns := turns) (s := s) f eq k with ⟨rfl, z, w⟩ | ⟨c, rfl, l⟩
  · exact ⟨by rw [z]; omega, by rw [z, w]; exact Nat.le_refl _⟩
  · have := lay_place l
    rw [words_length] at this
    exact ⟨this.1, Nat.le_trans this.2.1 (Nat.le_add_right _ _)⟩

/-- No program writes into the tables. -/
private theorem firm (f : Fine M B) {k : Key} (h : k ∈ M.keys) (other : ∀ a, k ≠ .of a) {st : Nat} {l : List Nat}
    (e : (lay M B M.keys.length M.keys)[M.cell k]? = some (st, l)) {i : Nat} (hi : i < l.length) :
    ¬ M.Loose B (fun a => (memory M B turns s).getD a 0) (st + i) := by
  have place := lay_place e
  rintro (⟨x, v⟩ | ⟨a, b, z, eq, k', low, high⟩)
  · have : st + i < M.keys.length := by
      rcases Nat.lt_or_ge (st + i) M.keys.length with h | h
      · exact h
      · rw [List.getElem?_eq_none h] at v; cases v
    omega
  · rcases at_array (turns := turns) (s := s) f eq k' with ⟨rfl, r, _⟩ | ⟨c, rfl, l'⟩
    · rw [r] at low
      have := place.2.1
      change _ ≤ M.keys.length + (rest M B).length at this
      omega
    · have cells : M.cell k ≠ M.cell (.of (c + 1)) := fun h' => other _ (cell_inj h k' h')
      rcases Nat.lt_or_gt_of_ne cells with g | g
      · have := lay_apart e l' g; omega
      · have := lay_apart l' e g; rw [words_length] at this; omega

private theorem fixed_cell (f : Fine M B) {k : Key} (h : k ∈ M.keys) (other : ∀ x, k ≠ .variable x) :
    ¬ M.Loose B (fun a => (memory M B turns s).getD a 0) (M.cell k) := by
  rintro (⟨x, v⟩ | ⟨a, b, z, eq, k', low, high⟩)
  · rw [index h] at v; exact other x (Option.some.inj v)
  · have small : M.cell k < M.keys.length := List.idxOf_lt_length_iff.2 h
    have := (array_after (turns := turns) (s := s) f eq k').1
    omega

private theorem column (f : Fine M B) {k : Key} (h : k ∈ M.keys) (other : ∀ a, k ≠ .of a) {col : Edge → Nat}
    (con : ∀ st, content M B st k = B.graph.map col) (cell : ∀ last st, cellOf B turns last k st = st) {i : Nat} (hi : i < B.graph.length) :
    let m := fun a => (memory M B turns s).getD a 0
    m (M.cell k) + i < (memory M B turns s).length ∧ ¬ M.Loose B m (m (M.cell k) + i) ∧ m (m (M.cell k) + i) = (B.graph[i]?.map col).getD 0 := by
  obtain ⟨st, l, c⟩ := at_cell (turns := turns) (s := s) h
  rw [con] at l
  rw [cell] at c
  have hi' : i < (B.graph.map col).length := by rw [List.length_map]; exact hi
  show (memory M B turns s).getD (M.cell k) 0 + i < _ ∧ ¬ M.Loose B _ ((memory M B turns s).getD (M.cell k) 0 + i) ∧
    (memory M B turns s).getD ((memory M B turns s).getD (M.cell k) 0 + i) 0 = _
  rw [c]
  refine ⟨?_, firm f h other l hi', ?_⟩
  · have place := (lay_place l).2.1
    change _ ≤ M.keys.length + (rest M B).length at place
    rw [memory_length]
    omega
  · rw [at_part l hi', List.getElem_map, List.getElem?_eq_getElem hi]; rfl

/-- **The memory is what the plan says**, for every graph. -/
theorem laid (f : Fine M B) : Laid M B (fun a => (memory M B turns s).getD a 0) (memory M B turns s).length where
  small_room := by rw [memory_length]; exact f.room
  cells := by rw [memory_length]; omega
  fixed _ h other := fixed_cell f h other
  size e h := by
    obtain ⟨st, _, c⟩ := at_cell (turns := turns) (s := s) h
    exact c
  weight h i hi := column f h (fun a => by cases a <;> simp [Key.of]) (fun _ => rfl) (fun _ _ => rfl) hi
  flips h i hi := column f h (fun a => by cases a <;> simp [Key.of]) (fun _ => rfl) (fun _ _ => rfl) hi
  row near h i hi := by
    have other : ∀ a, Key.list near ≠ .of a := fun a => by cases a <;> simp [Key.of]
    obtain ⟨st, l, c⟩ := at_cell (turns := turns) (s := s) h
    show let r := (memory M B turns s).getD (M.cell (.list near)) 0 + i
      r + 1 < (memory M B turns s).length ∧ _
    rw [c]
    show st + i + 1 < (memory M B turns s).length ∧ ¬ M.Loose B _ (st + i) ∧ ¬ M.Loose B _ (st + i + 1) ∧ (memory M B turns s).getD (st + i + 1) 0 =
      (memory M B turns s).getD (st + i) 0 + _ ∧ (memory M B turns s).getD (st + i + 1) 0 ≤ (memory M B turns s).length ∧ ∀ j d, _ → ¬ M.Loose B _
      ((memory M B turns s).getD (st + i) 0 + j) ∧ (memory M B turns s).getD ((memory M B turns s).getD (st + i) 0 + j) 0 = d
    have item : ((List.range (B.rows near)).map (B.list near))[i]? = some (B.list near i) := by
      rw [List.getElem?_map, List.getElem?_range hi]; rfl
    simp only [content] at l
    generalize (List.range (B.rows near)).map (B.list near) = ls at l item
    obtain ⟨b, one, two, low, high, items⟩ := heads_row (s := st + ls.length + 1) item
    have small : i < ls.length := by
      rcases Nat.lt_or_ge i ls.length with h | h
      · exact h
      · rw [List.getElem?_eq_none h] at item; cases item
    have len : (heads (st + ls.length + 1) ls ++ ls.flatten).length = ls.length + 1 + ls.flatten.length := by
      rw [List.length_append, heads_length]
    have end_ := (lay_place l).2.1
    change _ ≤ M.keys.length + (rest M B).length at end_
    rw [len] at end_
    have length := memory_length (M := M) (B := B) (turns := turns) (s := s)
    have read {i v : Nat} (h : (heads (st + ls.length + 1) ls ++ ls.flatten)[i]? = some v) :
        ¬ M.Loose B (fun a => (memory M B turns s).getD a 0) (st + i) ∧ (memory M B turns s).getD (st + i) 0 = v := by
      have hi : i < (heads (st + ls.length + 1) ls ++ ls.flatten).length := by
        rcases Nat.lt_or_ge i (heads (st + ls.length + 1) ls ++ ls.flatten).length with h' | h'
        · exact h'
        · rw [List.getElem?_eq_none h'] at h; cases h
      refine ⟨firm f ‹_› other l hi, ?_⟩
      rw [at_part l hi]
      rw [List.getElem?_eq_getElem hi] at h; exact Option.some.inj h
    have one' := read (i := i) (v := b) (by rw [List.getElem?_append_left (by rw [heads_length]; omega)]; exact one)
    have two' := read (i := i + 1) (v := b + (B.list near i).length) (by
      rw [List.getElem?_append_left (by rw [heads_length]; omega)]; exact two)
    refine ⟨by omega, one'.1, two'.1, by rw [one'.2]; exact two'.2, by rw [show st + i + 1 = st + (i + 1) from rfl, two'.2]; omega, fun j d e => ?_⟩
    rw [one'.2]
    have := read (i := b + j - st) (v := d) (by
      rw [List.getElem?_append_right (by rw [heads_length]; omega), heads_length, ← items j d e]; congr 1; omega)
    rwa [show st + (b + j - st) = b + j by omega] at this
  small near i hi d h := by
    cases near with
    | true => exact List.mem_range.1 (List.mem_filter.1 h).1
    | false =>
      have hi : i < B.graph.length := hi
      have h : d ∈ B.ends i := h
      rw [Board.ends, List.getElem?_eq_getElem hi] at h
      exact f.ends _ (List.getElem_mem hi) d h
  after _ _ _ eq k := array_after f eq k
  apart a a' b b' e e' eq eq' k k' n := arrays_apart f eq eq' k k' n

/-- The first two cells say how many turns there are. -/
theorem turns_first (h : M.keys[0]? = some .turns ∧ M.keys[1]? = some .high) : two (memory M B turns s) 0 = turns := by
  obtain ⟨_, _, low⟩ := at_cell (B := B) (turns := turns) (s := s) (List.mem_of_getElem? h.1)
  obtain ⟨_, _, high⟩ := at_cell (B := B) (turns := turns) (s := s) (List.mem_of_getElem? h.2)
  have : M.cell .turns = 0 ∧ M.cell .high = 1 := by
    unfold cell
    match M.keys, h with
    | k :: k' :: l, h => cases Option.some.inj h.1; cases Option.some.inj h.2; exact ⟨rfl, rfl⟩
  rw [this.1] at low; rw [this.2] at high
  rw [two, low, high]
  exact Nat.div_add_mod' turns IR.size

/-! ## The state at the start -/

/-- All variables and arrays are 0, and the syndrome is in the array number 0. -/
def start (s : Nat) (turns : Nat := 0) : State := ⟨fun _ => 0, fun _ _ => 0, fun a i => a == 0 && s.testBit i, [], turns⟩

private theorem split_bit {n s i : Nat} (hi : i < n) : ((Tabled.split n s).getD (i / 32) 0).testBit (i % 32) = s.testBit i := by
  have : i / 32 < (n + 31) / 32 := by omega
  rw [Tabled.split, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range this]
  show (s / 2 ^ (32 * (i / 32)) % 2 ^ 32).testBit (i % 32) = _
  rw [Nat.testBit_mod_two_pow, decide_eq_true (Nat.mod_lt _ (by decide)), Bool.true_and, Nat.testBit_div_two_pow]
  congr 1; omega

/-- **The program starts in this state**, whatever is in the registers. -/
theorem begins (f : Fine M B) (v : Nat → Nat) {left : Nat} :
    Rel M B (fun a => (memory M B turns s).getD a 0) [] (start s left)
      ⟨v, fun a => (memory M B turns s).getD a 0, (memory M B turns s).length⟩ where
  var _ h := by cases h
  still _ _ := rfl
  word a e eq k i hi := by
    rcases at_array (turns := turns) (s := s) f eq k with ⟨rfl, _⟩ | ⟨c, rfl, l⟩
    · rw [f.first] at eq; cases eq
    · have hi : i < (List.replicate (words B false e) 0).length := by rw [words_length]; exact hi
      refine (at_part l hi).trans ?_
      rw [List.getElem_replicate]; rfl
  bit a e eq k i hi := by
    rcases at_array (turns := turns) (s := s) f eq k with ⟨rfl, b, w⟩ | ⟨c, rfl, l⟩
    · rw [f.first] at eq; cases eq
      show ((memory M B turns s).getD (_ + i / 32) 0).testBit _ = _
      rw [b, memory, List.getD_eq_getElem?_getD, List.getElem?_append_right (by rw [tables_length]; omega), tables_length, Nat.add_sub_cancel_left,
        ← List.getD_eq_getElem?_getD]
      exact split_bit hi
    · have hi' : i / 32 < (List.replicate (words B true e) 0).length := by
        rw [words_length]; simp only [words, if_true]; omega
      refine (congrArg (fun w => Nat.testBit w (i % 32)) (at_part l hi')).trans ?_
      rw [List.getElem_replicate, Nat.zero_testBit]; rfl

end DecoderProof.IR.Named
