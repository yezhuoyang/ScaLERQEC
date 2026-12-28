import DecoderProof.Laid
/-!
# The memory for a large graph

`Board.near d` looks up every edge by its number, and each time Lean walks through the list of edges to it.  For 648 edges and 252 detectors these are 50 million steps.  Here the
lists of edges stand in the file, and Lean checks them (`nearOk`): each list rises, and one large number, with a bit for each detector and each edge, is the same for the graph and
for the lists.  This takes a few steps for each end of an edge.  The results are the same, for every graph.
-/
namespace DecoderProof.IR.Named

/-! ## One bit for each detector and each edge -/

/-- The bits of the edge `e`, if there are `n` edges, and the bits `r`. -/
def endBits (n e : Nat) : List Nat → Nat → Nat
  | [], r => r
  | d :: l, r => 2 ^ (d * n + e) ||| endBits n e l r
/-- The bits of the graph, where the first edge has the number `e`. -/
def graphBits (n : Nat) : Nat → Graph → Nat
  | _, [] => 0
  | e, g :: G => endBits n e g.D (graphBits n (e + 1) G)
/-- The bits of the detector `d`, and the bits `r`. -/
def rowBits (n d : Nat) : List Nat → Nat → Nat
  | [], r => r
  | e :: l, r => 2 ^ (d * n + e) ||| rowBits n d l r
/-- The bits of these lists, where the first one belongs to the detector `d`. -/
def listBits (n : Nat) : Nat → List (List Nat) → Nat
  | _, [] => 0
  | d, l :: N => rowBits n d l (listBits n (d + 1) N)
/-- Each number is larger than the one before, and all are below `n`. -/
def rises (n : Nat) : List Nat → Bool
  | [] => true
  | [a] => Nat.blt a n
  | a :: b :: l => Nat.blt a b && rises n (b :: l)

/-- These are the lists `g.near[0]`, `g.near[1]`, … -/
def Board.nearOk (B : Board) (N : List (List Nat)) : Bool :=
  let n := B.graph.length
  N.all (rises n) && Nat.beq (graphBits n 0 B.graph) (listBits n 0 N)

theorem endBits_right {n e i : Nat} : ∀ {l : List Nat} {r : Nat}, (endBits n e l r).testBit i = true ↔ (∃ d ∈ l, d * n + e = i) ∨ r.testBit i = true
  | [], r => by simp [endBits]
  | d :: l, r => by
    rw [endBits, Nat.testBit_or, Bool.or_eq_true, Nat.testBit_two_pow, decide_eq_true_eq, endBits_right]
    simp only [List.mem_cons, exists_eq_or_imp, or_assoc]

theorem rowBits_right {n d i : Nat} : ∀ {l : List Nat} {r : Nat}, (rowBits n d l r).testBit i = true ↔ (∃ e ∈ l, d * n + e = i) ∨ r.testBit i = true
  | [], r => by simp [rowBits]
  | e :: l, r => by
    rw [rowBits, Nat.testBit_or, Bool.or_eq_true, Nat.testBit_two_pow, decide_eq_true_eq, rowBits_right]
    simp only [List.mem_cons, exists_eq_or_imp, or_assoc]

theorem graphBits_right {n i : Nat} : ∀ {G : Graph} {e : Nat}, (graphBits n e G).testBit i = true ↔ ∃ j g, G[j]? = some g ∧ ∃ d ∈ g.D, d * n + (e + j) = i
  | [], e => by simp [graphBits]
  | g :: G, e => by
    rw [graphBits, endBits_right, graphBits_right]
    constructor
    · rintro (⟨d, hd, h⟩ | ⟨j, g', hg, d, hd, h⟩)
      · exact ⟨0, g, rfl, d, hd, h⟩
      · exact ⟨j + 1, g', hg, d, hd, by omega⟩
    · rintro ⟨j, g', hg, d, hd, h⟩
      cases j with
      | zero => obtain rfl : g = g' := by simpa using hg
                exact .inl ⟨d, hd, h⟩
      | succ j => exact .inr ⟨j, g', by simpa using hg, d, hd, by omega⟩

theorem listBits_right {n i : Nat} : ∀ {N : List (List Nat)} {d : Nat}, (listBits n d N).testBit i = true ↔ ∃ j l, N[j]? = some l ∧ ∃ e ∈ l, (d + j) * n + e = i
  | [], d => by simp [listBits]
  | l :: N, d => by
    rw [listBits, rowBits_right, listBits_right]
    constructor
    · rintro (⟨e, he, h⟩ | ⟨j, l', hl, e, he, h⟩)
      · exact ⟨0, l, rfl, e, he, h⟩
      · exact ⟨j + 1, l', hl, e, he, by rw [show d + (j + 1) = d + 1 + j by omega]; exact h⟩
    · rintro ⟨j, l', hl, e, he, h⟩
      cases j with
      | zero => obtain rfl : l = l' := by simpa using hl
                exact .inl ⟨e, he, h⟩
      | succ j => exact .inr ⟨j, l', by simpa using hl, e, he, by rw [show d + 1 + j = d + (j + 1) by omega]; exact h⟩

theorem rises_right {n : Nat} : ∀ {l : List Nat}, rises n l = true → l.Pairwise (· < ·) ∧ ∀ a ∈ l, a < n
  | [], _ => ⟨.nil, by simp⟩
  | [a], h => ⟨List.pairwise_singleton _ _, by rw [rises, Nat.blt_eq] at h; simpa using h⟩
  | a :: b :: l, h => by
    rw [rises, Bool.and_eq_true, Nat.blt_eq] at h
    obtain ⟨p, q⟩ := rises_right h.2
    refine ⟨List.pairwise_cons.2 ⟨fun c hc => ?_, p⟩, fun c hc => ?_⟩
    · rcases List.mem_cons.1 hc with rfl | hc
      · exact h.1
      · exact Nat.lt_trans h.1 (List.rel_of_pairwise_cons p hc)
    · rcases List.mem_cons.1 hc with rfl | hc
      · exact Nat.lt_trans h.1 (q b (List.mem_cons_self ..))
      · exact q c hc

/-- Two lists that rise and have the same numbers are the same. -/
theorem same_rising : ∀ {a b : List Nat}, a.Pairwise (· < ·) → b.Pairwise (· < ·) → (∀ x, x ∈ a ↔ x ∈ b) → a = b
  | [], [], _, _, _ => rfl
  | [], y :: b, _, _, h => absurd ((h y).2 (List.mem_cons_self ..)) (List.not_mem_nil)
  | x :: a, [], _, _, h => absurd ((h x).1 (List.mem_cons_self ..)) (List.not_mem_nil)
  | x :: a, y :: b, ha, hb, h => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    have e : x = y := by
      rcases List.mem_cons.1 ((h x).1 (List.mem_cons_self ..)) with e | e
      · exact e
      · rcases List.mem_cons.1 ((h y).2 (List.mem_cons_self ..)) with f | f
        · exact f.symm
        · have := ha'.1 y f; have := hb'.1 x e; omega
    subst e
    rw [same_rising ha'.2 hb'.2 fun z => ?_]
    constructor
    · intro m
      rcases List.mem_cons.1 ((h z).1 (List.mem_cons_of_mem _ m)) with e | e
      · have := ha'.1 z m; omega
      · exact e
    · intro m
      rcases List.mem_cons.1 ((h z).2 (List.mem_cons_of_mem _ m)) with e | e
      · have := hb'.1 z m; omega
      · exact e

variable {B : Board} {N : List (List Nat)}

theorem Board.near_mem {d e : Nat} : e ∈ B.near d ↔ ∃ g, B.graph[e]? = some g ∧ d ∈ g.D := by
  rw [Board.near, List.mem_filter, List.mem_range, Board.ends]
  constructor
  · rintro ⟨h, c⟩
    rw [List.getElem?_eq_getElem h] at c
    exact ⟨_, List.getElem?_eq_getElem h, by simpa using c⟩
  · rintro ⟨g, hg, hd⟩
    obtain ⟨h, _⟩ := List.getElem?_eq_some_iff.1 hg
    exact ⟨h, by rw [hg]; simpa using hd⟩

/-- **The lists of the file are those of the graph.** -/
theorem Board.near_is (ok : B.nearOk N = true) (d : Nat) : B.near d = N.getD d [] := by
  simp only [Board.nearOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq] at ok
  obtain ⟨up, same⟩ := ok
  have row : rises B.graph.length (N.getD d []) = true := by
    rw [List.getD_eq_getElem?_getD]
    cases h : N[d]? with
    | none => rfl
    | some l => exact up l (List.mem_of_getElem? h)
  obtain ⟨r1, r2⟩ := rises_right row
  refine same_rising ((List.pairwise_lt_range).filter _) r1 fun e => ?_
  have bit := graphBits_right (n := B.graph.length) (i := d * B.graph.length + e) (G := B.graph) (e := 0)
  rw [same, listBits_right] at bit
  -- `d·n + e` says what `d` and `e` are
  have apart : ∀ {a b c : Nat}, b < B.graph.length → c < B.graph.length → ∀ {d' : Nat}, a * B.graph.length + b = d' * B.graph.length + c → a = d' ∧ b = c := fun {a b c} hb hc {d'} h => by
    have e1 := congrArg (· % B.graph.length) h
    have e2 := congrArg (· / B.graph.length) h
    simp only [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt hc] at e1
    simp only [Nat.mul_comm _ B.graph.length, Nat.mul_add_div (by omega : 0 < B.graph.length), Nat.div_eq_of_lt hb, Nat.div_eq_of_lt hc, Nat.add_zero] at e2
    exact ⟨e2, e1⟩
  constructor
  · intro h
    obtain ⟨g, hg, hd⟩ := Board.near_mem.1 h
    obtain ⟨le, _⟩ := List.getElem?_eq_some_iff.1 hg
    obtain ⟨j, l, hl, e', he', eq⟩ := bit.2 ⟨e, g, hg, d, hd, by omega⟩
    rw [Nat.zero_add] at eq
    have := (rises_right (up l (List.mem_of_getElem? hl))).2 e' he'
    obtain ⟨rfl, rfl⟩ := apart this le eq
    rw [List.getD_eq_getElem?_getD, hl]; exact he'
  · intro h
    have le := r2 e h
    rw [List.getD_eq_getElem?_getD] at h
    cases hl : N[d]? with
    | none => rw [hl] at h; exact absurd h List.not_mem_nil
    | some l =>
      rw [hl] at h
      obtain ⟨j, g, hg, d', hd', eq⟩ := bit.1 ⟨d, l, hl, e, h, by rw [Nat.zero_add]⟩
      obtain ⟨lj, _⟩ := List.getElem?_eq_some_iff.1 hg
      rw [Nat.zero_add] at eq
      obtain ⟨rfl, rfl⟩ := apart lj le eq
      exact Board.near_mem.2 ⟨g, hg, hd'⟩

/-! ## The memory, with these lists -/

/-- All lists of one kind. -/
def Board.lists (B : Board) (N : List (List Nat)) (near : Bool) : List (List Nat) := bif near then N else B.graph.map Edge.D

theorem Board.ends_eq (B : Board) : (List.range (B.rows false)).map (B.list false) = B.graph.map Edge.D := by
  refine List.ext_getElem (by simp [Board.rows]) fun i h _ => ?_
  have h : i < B.graph.length := by simpa [Board.rows] using h
  rw [List.getElem_map, List.getElem_map, List.getElem_range]
  show B.ends i = _
  rw [Board.ends, List.getElem?_eq_getElem h]; rfl

theorem Board.lists_eq (ok : B.nearOk N = true) (size : N.length = B.detectors) (near : Bool) : (List.range (B.rows near)).map (B.list near) = B.lists N near := by
  cases near
  · exact B.ends_eq
  · show (List.range B.detectors).map B.near = N
    refine List.ext_getElem (by simp [size]) fun i h h' => ?_
    rw [List.getElem_map, List.getElem_range, Board.near_is ok, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h']; rfl

/-- What a key brings to the memory, if this begins at the address `s`: numbers, and how many zeros come after them. -/
def piece (M : Plan) (B : Board) (N : List (List Nat)) (s : Nat) : Key → List Nat × Nat
  | .array a => ([], match M.arrays[a + 1]? with | some (b, e) => words B b e | none => 0)
  | .weight => (B.graph.map Edge.w, 0)
  | .flips => (B.graph.map Edge.obs, 0)
  | .list near => let ls := B.lists N near
    (heads (s + ls.length + 1) ls ++ ls.flatten, 0)
  | _ => ([], 0)

/-- How many words this is. -/
def pieceSize (M : Plan) (B : Board) (N : List (List Nat)) : Key → Nat
  | .array a => match M.arrays[a + 1]? with | some (b, e) => words B b e | none => 0
  | .weight | .flips => B.graph.length
  | .list near => let ls := B.lists N near
    ls.length + 1 + (ls.map List.length).sum
  | _ => 0

/-- The numbers, and the zeros after them. -/
def full (p : List Nat × Nat) : List Nat := p.1 ++ List.replicate p.2 0

/-- For each key where its part begins, and this part. -/
def layPieces (M : Plan) (B : Board) (N : List (List Nat)) : Nat → List Key → List (Nat × List Nat × Nat)
  | _, [] => []
  | s, k :: ks => (s, piece M B N s k) :: layPieces M B N (s + pieceSize M B N k) ks

/-- The cells at the start. -/
def cells (M : Plan) (B : Board) (N : List (List Nat)) (turns : Nat) : List Nat :=
  let last := M.keys.length + (M.keys.map (pieceSize M B N)).sum
  List.zipWith (fun k (p : Nat × List Nat × Nat) => cellOf B turns last k p.1) M.keys (layPieces M B N M.keys.length M.keys)

variable {M : Plan}

theorem piece_full (ok : B.nearOk N = true) (size : N.length = B.detectors) {s : Nat} : ∀ {k : Key}, full (piece M B N s k) = content M B s k
  | .array a => by
    show [] ++ List.replicate (match M.arrays[a + 1]? with | some (b, e) => words B b e | none => 0) 0 =
      match M.arrays[a + 1]? with | some (b, e) => List.replicate (words B b e) 0 | none => []
    cases M.arrays[a + 1]? <;> rfl
  | .list near => by
    show (heads (s + (B.lists N near).length + 1) _ ++ _) ++ [] = heads (s + ((List.range (B.rows near)).map (B.list near)).length + 1) _ ++ _
    rw [Board.lists_eq ok size, List.append_nil]
  | .weight | .flips => List.append_nil _
  | .turns | .high | .total | .syndrome | .size _ | .variable _ => rfl

private theorem heads_length : ∀ {ls : List (List Nat)} {s : Nat}, (heads s ls).length = ls.length + 1
  | [], _ => rfl
  | _ :: _, _ => congrArg (· + 1) heads_length

theorem piece_size (ok : B.nearOk N = true) (size : N.length = B.detectors) {s : Nat} : ∀ {k : Key}, (content M B s k).length = pieceSize M B N k
  | .array a => by
    show (match M.arrays[a + 1]? with | some (b, e) => List.replicate (words B b e) 0 | none => []).length =
      match M.arrays[a + 1]? with | some (b, e) => words B b e | none => 0
    cases M.arrays[a + 1]? <;> simp
  | .list near => by
    show (heads (s + ((List.range (B.rows near)).map (B.list near)).length + 1) _ ++ _).length = (B.lists N near).length + 1 + ((B.lists N near).map List.length).sum
    rw [Board.lists_eq ok size, List.length_append, heads_length, List.length_flatten]
  | .weight | .flips => List.length_map _
  | .turns | .high | .total | .syndrome | .size _ | .variable _ => rfl

private theorem lay_pieces (ok : B.nearOk N = true) (size : N.length = B.detectors) :
    ∀ {ks : List Key} {s : Nat}, lay M B s ks = (layPieces M B N s ks).map fun p => (p.1, full p.2)
  | [], _ => rfl
  | k :: ks, s => by rw [lay, layPieces, List.map_cons, lay_pieces ok size, piece_full ok size, piece_size ok size]

private theorem lay_size (ok : B.nearOk N = true) (size : N.length = B.detectors) :
    ∀ {ks : List Key} {s : Nat}, ((lay M B s ks).map (·.2)).flatten.length = (ks.map (pieceSize M B N)).sum
  | [], _ => rfl
  | k :: ks, s => by
    rw [lay, List.map_cons, List.flatten_cons, List.length_append, List.map_cons, List.sum_cons, lay_size ok size, piece_size ok size]

/-! Two memories are compared from the front.  The functions are written with the recursors, so that the kernel keeps no part of the lists that it has
compared, and each part is compared on its own. -/

/-- Takes the numbers `a` from the front of `l ++ replicate z 0`, and returns what is left. -/
noncomputable def takeAll (a : List Nat) : List Nat → Nat → Option (List Nat × Nat) :=
  List.rec (fun l z => some (l, z)) (fun x _ next l z =>
    List.rec (cond (Nat.beq x 0) (cond (Nat.beq z 0) none (next [] (z - 1))) none) (fun y l _ => cond (Nat.beq x y) (next l z) none) l) a

/-- Takes `n` zeros. -/
noncomputable def takeZeros (z : Nat) (l : List Nat) : Nat → Option (List Nat × Nat) :=
  List.rec (fun n => cond (Nat.ble n z) (some ([], z - n)) none) (fun y l next n =>
    cond (Nat.beq n 0) (some (y :: l, z)) (cond (Nat.beq y 0) (next (n - 1)) none)) l

/-- Whether `l ++ replicate z 0` consists of these parts. -/
noncomputable def fits (ps : List (List Nat × Nat)) : List Nat → Nat → Bool :=
  List.rec (fun l z => l.isEmpty && Nat.beq z 0) (fun p _ next l z =>
    Option.rec false (fun q => Option.rec false (fun q => next q.1 q.2) (takeZeros q.2 q.1 p.2)) (takeAll p.1 l z)) ps

private theorem zeros_next {z : Nat} (h : z ≠ 0) : List.replicate z 0 = 0 :: List.replicate (z - 1) 0 := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h; rfl

private theorem takeAll_right : ∀ {a l l' : List Nat} {z z' : Nat}, takeAll a l z = some (l', z') → l ++ List.replicate z 0 = a ++ (l' ++ List.replicate z' 0)
  | [], _, _, _, _, h => by cases (h : some _ = some _); rfl
  | x :: a, [], l', z, z', h => by
    have h : cond (Nat.beq x 0) (cond (Nat.beq z 0) none (takeAll a [] (z - 1))) none = some (l', z') := h
    cases e : Nat.beq x 0 with
    | false => rw [e] at h; exact nomatch h
    | true =>
      cases e' : Nat.beq z 0 with
      | true => rw [e, e'] at h; exact nomatch h
      | false =>
        rw [e, e'] at h
        have ih := takeAll_right (a := a) (l := []) h
        have : z ≠ 0 := fun s => by rw [s] at e'; exact nomatch e'
        rw [Nat.eq_of_beq_eq_true e, List.nil_append, zeros_next this, List.cons_append, ← ih]; rfl
  | x :: a, y :: l, l', z, z', h => by
    have h : cond (Nat.beq x y) (takeAll a l z) none = some (l', z') := h
    cases e : Nat.beq x y with
    | false => rw [e] at h; exact nomatch h
    | true => rw [e] at h; rw [Nat.eq_of_beq_eq_true e, List.cons_append, List.cons_append, takeAll_right (a := a) (l := l) h]

private theorem takeZeros_right : ∀ {l l' : List Nat} {n z z' : Nat}, takeZeros z l n = some (l', z') →
    l ++ List.replicate z 0 = List.replicate n 0 ++ (l' ++ List.replicate z' 0)
  | [], l', n, z, z', h => by
    have h : cond (Nat.ble n z) (some ([], z - n)) none = some (l', z') := h
    cases e : Nat.ble n z with
    | false => rw [e] at h; exact nomatch h
    | true =>
      rw [e] at h; cases (h : some _ = some _)
      have := Nat.le_of_ble_eq_true e
      rw [List.nil_append, List.nil_append, List.replicate_append_replicate]; congr 1; omega
  | y :: l, l', n, z, z', h => by
    have h : cond (Nat.beq n 0) (some (y :: l, z)) (cond (Nat.beq y 0) (takeZeros z l (n - 1)) none) = some (l', z') := h
    cases e : Nat.beq n 0 with
    | true => rw [e] at h; cases (h : some _ = some _); rw [Nat.eq_of_beq_eq_true e]; rfl
    | false =>
      cases e' : Nat.beq y 0 with
      | false => rw [e, e'] at h; exact nomatch h
      | true =>
        rw [e, e'] at h
        have : n ≠ 0 := fun s => by rw [s] at e; exact nomatch e
        rw [Nat.eq_of_beq_eq_true e', zeros_next this, List.cons_append, List.cons_append, takeZeros_right (l := l) h]

theorem fits_right : ∀ {ps : List (List Nat × Nat)} {l : List Nat} {z : Nat}, fits ps l z = true → l ++ List.replicate z 0 = (ps.map full).flatten
  | [], l, z, h => by
    have h : (l.isEmpty && Nat.beq z 0) = true := h
    rw [Bool.and_eq_true] at h
    rw [List.isEmpty_iff.1 h.1, Nat.eq_of_beq_eq_true h.2]; rfl
  | p :: ps, l, z, h => by
    have h : Option.rec false (fun q => Option.rec false (fun q => fits ps q.1 q.2) (takeZeros q.2 q.1 p.2)) (takeAll p.1 l z) = true := h
    cases e : takeAll p.1 l z with
    | none => rw [e] at h; exact nomatch h
    | some q =>
      rw [e] at h
      have h : Option.rec false (fun q => fits ps q.1 q.2) (takeZeros q.2 q.1 p.2) = true := h
      cases e' : takeZeros q.2 q.1 p.2 with
      | none => rw [e'] at h; exact nomatch h
      | some r =>
        rw [e'] at h
        rw [takeAll_right e, takeZeros_right e', fits_right (ps := ps) h, List.map_cons, List.flatten_cons, full, List.append_assoc]

/-- **These are the numbers in the memory**: `l`, and then `z` zeros. -/
theorem tables_quick (ok : B.nearOk N = true) (size : N.length = B.detectors) {turns z : Nat} {l : List Nat}
    (h : fits ((cells M B N turns, 0) :: (layPieces M B N M.keys.length M.keys).map (·.2)) l z = true) : tables M B turns = l ++ List.replicate z 0 := by
  rw [fits_right h, tables, rest, lay_size ok size, lay_pieces ok size, List.zipWith_map_right, List.map_cons, List.flatten_cons, List.map_map, List.map_map]
  exact congrArg (· ++ _) (List.append_nil _).symm

/-- `Size.val`, with these lists. -/
def Size.quick (B : Board) (N : List (List Nat)) : Size → Nat
  | .num n => n
  | .edges => B.graph.length
  | .detectors => B.detectors
  | .observables => B.observables
  | .longest near => ((B.lists N near).map List.length).foldl max 0
  | .add a b => a.quick B N + b.quick B N
  | .sub a b | .over a b => a.quick B N - b.quick B N
  | .mul a b => a.quick B N * b.quick B N
  | .pow a b => a.quick B N ^ b.quick B N

theorem Size.val_quick (ok : B.nearOk N = true) (size : N.length = B.detectors) : ∀ s : Size, s.val B = s.quick B N
  | .num _ | .edges | .detectors | .observables => rfl
  | .longest near => by rw [Size.val, Size.quick, ← Board.lists_eq ok size, List.map_map]; rfl
  | .add a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .sub a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .over a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .mul a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .pow a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
end DecoderProof.IR.Named
