import DecoderProof.Placed
import DecoderProof.Sure
/-!
# Nothing changes when names get places

`simulate`: if `Cmd.ranged` and `Cmd.need` accept a program, then what `wlp` says about it with names holds for its code in DecoderIR, also
that it has an answer.
-/
namespace DecoderProof.IR.Named
open Plan

/-! ## The memory at the start -/

/-- The words of an array. -/
def words (B : Board) (bits : Bool) (e : Size) : Nat := if bits then (e.val B + 31) / 32 else e.val B

/-- Where an array begins, if the memory at the start is `m`. -/
def Plan.base (M : Plan) (m : Nat → Nat) (a : Nat) : Nat := m (M.cell (.of a))

/-- The addresses that a program can write: the cells for variables, and the arrays. -/
def Plan.Loose (M : Plan) (B : Board) (m : Nat → Nat) (at' : Nat) : Prop :=
  (∃ x, M.keys[at']? = some (.variable x)) ∨
    ∃ a b e, M.arrays[a]? = some (b, e) ∧ .of a ∈ M.keys ∧ M.base m a ≤ at' ∧ at' < M.base m a + words B b e

/-- The memory `m` with `room` words has the numbers, the tables and the arrays of the plan, for this graph. -/
structure Laid (M : Plan) (B : Board) (m : Nat → Nat) (room : Nat) : Prop where
  small_room : room < IR.size
  cells : M.keys.length ≤ room
  fixed : ∀ k ∈ M.keys, (∀ x, k ≠ .variable x) → ¬ M.Loose B m (M.cell k)
  size : ∀ e, .size e ∈ M.keys → m (M.cell (.size e)) = e.val B
  weight : .weight ∈ M.keys → ∀ i < B.graph.length, m (M.cell .weight) + i < room ∧
    ¬ M.Loose B m (m (M.cell .weight) + i) ∧ m (m (M.cell .weight) + i) = B.weight i
  flips : .flips ∈ M.keys → ∀ i < B.graph.length, m (M.cell .flips) + i < room ∧
    ¬ M.Loose B m (m (M.cell .flips) + i) ∧ m (m (M.cell .flips) + i) = B.flips i
  /-- Each list has its beginning in a row of the table.  The next row has its end. -/
  row : ∀ near, .list near ∈ M.keys → ∀ i < B.rows near, let r := m (M.cell (.list near)) + i
    r + 1 < room ∧ ¬ M.Loose B m r ∧ ¬ M.Loose B m (r + 1) ∧ m (r + 1) = m r + (B.list near i).length ∧ m (r + 1) ≤ room ∧
      ∀ j d, (B.list near i)[j]? = some d → ¬ M.Loose B m (m r + j) ∧ m (m r + j) = d
  /-- The numbers in the lists are edges or detectors. -/
  small : ∀ near i, i < B.rows near → ∀ d ∈ B.list near i, d < (Size.bound near).val B
  /-- The arrays come after the cells. -/
  after : ∀ a b e, M.arrays[a]? = some (b, e) → .of a ∈ M.keys → M.keys.length ≤ M.base m a ∧ M.base m a + words B b e ≤ room
  apart : ∀ a a' b b' e e', M.arrays[a]? = some (b, e) → M.arrays[a']? = some (b', e') → .of a ∈ M.keys → .of a' ∈ M.keys → a ≠ a' →
    M.base m a + words B b e ≤ M.base m a' ∨ M.base m a' + words B b' e' ≤ M.base m a

/-! ## The same state twice -/

/-- The state `s` of DecoderIR has what the state `σ` says, for the variables in `V`. -/
structure Rel (M : Plan) (B : Board) (m : Nat → Nat) (V : List Nat) (σ : State) (s : IR.State) : Prop where
  var : ∀ x ∈ V, (M.place x).val s = σ.var x
  still : ∀ a, ¬ M.Loose B m a → s.mem a = m a
  word : ∀ a e, M.arrays[a]? = some (false, e) → .of a ∈ M.keys → ∀ i < e.val B, s.mem (M.base m a + i) = σ.word a i
  bit : ∀ a e, M.arrays[a]? = some (true, e) → .of a ∈ M.keys → ∀ i < e.val B,
    (s.mem (M.base m a + i / 32)).testBit (i % 32) = σ.bit a i

def Index.val (σ : State) : Index → Nat
  | .var x => σ.var x
  | .num n => n

/-- What is known about the indexes is true. -/
def Holds (B : Board) (σ : State) (K : Known) : Prop := ∀ f ∈ K, f.1.val σ < f.2.val B

variable {M : Plan} {B : Board} {m : Nat → Nat} {room : Nat} {sure : Bool}

theorem Rel.fewer {V V' : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s) (h : ∀ x ∈ V', x ∈ V) : Rel M B m V' σ s :=
  ⟨fun x i => r.var x (h x i), r.still, r.word, r.bit⟩

theorem Holds.fewer {σ : State} {K K' : Known} (h : Holds B σ K) (l : ∀ f ∈ K', f ∈ K) : Holds B σ K' := fun f i => h f (l f i)

/-! ## Values -/

private theorem eq_ltu {a b : Nat} : Op.eval .ltu a b ≠ 0 ↔ a < b := by
  simp only [Op.eval]; split <;> simp_all

private theorem index_val {σ : State} {v : Val} {i : Index} (h : v.index = some i) : v.val B σ = i.val σ := by
  unfold Val.index at h
  split at h <;> cases h <;> rfl

theorem below_right {σ : State} {K : Known} {e : Size} {v : Val} (h : Holds B σ K) (b : v.under K e = true) : v.val B σ < e.val B := by
  unfold Val.under at b
  split at b
  · rename_i i eq
    rw [index_val eq]
    rcases Bool.or_eq_true_iff.1 b with b | b
    · exact h _ (List.contains_iff_mem.1 b)
    · split at b
      · exact of_decide_eq_true b
      · cases b
  · cases b

theorem facts_right {σ : State} {c : Val} (h : c.val B σ ≠ 0) : Holds B σ c.facts := by
  induction c with
  | op o a b ha hb =>
    unfold Val.facts
    split
    · rename_i a' e eq; cases eq
      intro f i
      obtain ⟨j, eq, rfl⟩ := Option.map_eq_some_iff.1 (Option.mem_toList.1 i)
      show j.val σ < _
      rw [← index_val (B := B) eq]; exact eq_ltu.1 h
    · rename_i a' n eq; cases eq
      intro f i
      obtain ⟨j, eq, rfl⟩ := Option.map_eq_some_iff.1 (Option.mem_toList.1 i)
      show j.val σ < _
      rw [← index_val (B := B) eq]; exact eq_ltu.1 h
    · rename_i eq; cases eq
      have h : (a.val B σ &&& b.val B σ) ≠ 0 := h
      intro f i
      rcases List.mem_append.1 i with i | i
      · exact ha (fun z => h (by rw [z, Nat.zero_and])) f i
      · exact hb (fun z => h (by rw [z, Nat.and_zero])) f i
    · intro f i; cases i
  | _ => intro f i; cases i

private theorem has_right {K : Known} {bits : Bool} {a : Nat} {i : Val} (h : M.has K bits a i = true) :
    .of a ∈ M.keys ∧ ∃ e, M.arrays[a]? = some (bits, e) ∧ i.under K e = true := by
  unfold Plan.has at h
  rw [Bool.and_eq_true] at h
  refine ⟨List.contains_iff_mem.1 h.1, ?_⟩
  have h := h.2
  split at h
  · rename_i b e eq
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact ⟨e, by rw [eq, h.1], h.2⟩
  · cases h

private theorem bit_word (w i : Nat) : (w >>> (i % 32)) &&& 1 = (w.testBit (i % 32)).toNat := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow]
  rcases Nat.mod_two_eq_zero_or_one (w / 2 ^ (i % 32)) with h | h <;> simp [h]

private theorem place_val {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s) {x : Nat} (h : x ∈ V) :
    (M.place x).val s = σ.var x := r.var x h

/-- The address of an entry. -/
private theorem entry_val {s : IR.State} {c i : Nat} {e : Exp} (hi : e.val s = i) (small : s.mem c + i < IR.size) :
    (entry c e).val s = s.mem c + i := by
  subst hi; exact Nat.mod_eq_of_lt small

theorem code_val (L : Laid M B m room) {K : Known} {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s) (h : Holds B σ K) {v : Val}
    (ok : v.inside M K = true) (all : ∀ x ∈ v.vars, x ∈ V) : (v.code M).val s = v.val B σ := by
  induction v with
  | num n => rfl
  | var x => exact r.var x (all x (.head _))
  | size e =>
    have k := List.contains_iff_mem.1 ok
    exact (r.still _ (L.fixed _ k (by simp))).trans (L.size e k)
  | weight i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    have k := List.contains_iff_mem.1 ok.1.1
    have c := r.still _ (L.fixed _ k (by simp))
    obtain ⟨small, no, eq⟩ := L.weight k _ (below_right h ok.2)
    show s.mem ((entry _ _).val s) = _
    rw [entry_val (ih ok.1.2 all) (c ▸ Nat.lt_trans small L.small_room), c, r.still _ no]; exact eq
  | flips i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    have k := List.contains_iff_mem.1 ok.1.1
    have c := r.still _ (L.fixed _ k (by simp))
    obtain ⟨small, no, eq⟩ := L.flips k _ (below_right h ok.2)
    show s.mem ((entry _ _).val s) = _
    rw [entry_val (ih ok.1.2 all) (c ▸ Nat.lt_trans small L.small_room), c, r.still _ no]; exact eq
  | word a i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    obtain ⟨k, e, eq, b⟩ := has_right ok.2
    have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ k (by cases a <;> simp [Key.of]))
    have small := below_right h b
    have after := (L.after a _ e eq k).2
    have := L.small_room
    simp only [words, Bool.false_eq_true, if_false] at after
    show s.mem ((entry _ _).val s) = _
    rw [entry_val (ih ok.1 all) (by rw [c]; omega), c]
    exact r.word a e eq k _ small
  | bit a i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    obtain ⟨k, e, eq, b⟩ := has_right ok.2
    have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ k (by cases a <;> simp [Key.of]))
    have small := below_right h b
    have after := (L.after a _ e eq k).2
    have := L.small_room
    simp only [words, if_true] at after
    have hi := ih ok.1 all
    have low : (Exp.op .srl (i.code M) (.num 5)).val s = i.val B σ / 32 := by
      show (i.code M).val s >>> (5 % 32) = _
      rw [hi, Nat.shiftRight_eq_div_pow]
    show (s.mem ((entry _ _).val s) >>> ((i.code M).val s % 32)) &&& 1 = _
    rw [entry_val low (by rw [c]; omega), c, hi, bit_word, r.bit a e eq k _ small]
    rfl
  | op o a b ha hb =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    show o.eval _ _ = o.eval _ _
    rw [ha ok.1 fun x i => all x (mem_join.2 (.inl i)), hb ok.2 fun x i => all x (mem_join.2 (.inr i))]

/-! ## Writing -/

/-- The state with another value at a place. -/
def putAt (s : IR.State) (e : Exp) (v : Nat) : IR.State := match e with
  | .var x => { s with var := write s.var x v }
  | .at (.num c) => { s with mem := write s.mem c v }
  | _ => s

private theorem target_cases {e : Exp} (h : M.target e = true) :
    (∃ x, e = .var x) ∨ ∃ c x, e = .at (.num c) ∧ M.keys[c]? = some (.variable x) := by
  unfold Plan.target at h
  split at h
  · exact .inl ⟨_, rfl⟩
  · split at h
    · exact .inr ⟨_, _, rfl, ‹_›⟩
    · cases h
  · cases h

private theorem putAt_same {s : IR.State} {e : Exp} {v : Nat} (h : M.target e = true) : e.val (putAt s e v) = v := by
  rcases target_cases h with ⟨x, rfl⟩ | ⟨c, x, rfl, _⟩ <;> exact if_pos rfl

private theorem putAt_other {s : IR.State} {e e' : Exp} {v : Nat} (h : M.target e = true) (h' : M.target e' = true) (n : e' ≠ e) :
    e'.val (putAt s e v) = e'.val s := by
  rcases target_cases h with ⟨x, rfl⟩ | ⟨c, x, rfl, _⟩ <;> rcases target_cases h' with ⟨x', rfl⟩ | ⟨c', x', rfl, _⟩
  · exact if_neg fun e => n (by rw [e])
  · rfl
  · rfl
  · exact if_neg fun e : c' = c => n (by rw [e])

private theorem putAt_room {s : IR.State} {e : Exp} {v : Nat} : (putAt s e v).room = s.room := by unfold putAt; split <;> rfl

private theorem putAt_mem {s : IR.State} {e : Exp} {v a : Nat} (h : M.target e = true) (n : ∀ x, M.keys[a]? ≠ some (.variable x)) :
    (putAt s e v).mem a = s.mem a := by
  rcases target_cases h with ⟨x, rfl⟩ | ⟨c, x, rfl, k⟩
  · rfl
  · exact if_neg fun e : a = c => n x (e ▸ k)

private theorem length_of_key {l : List Key} {a : Nat} {k : Key} (h : l[a]? = some k) : a < l.length := by
  rcases Nat.lt_or_ge a l.length with h' | h'
  · exact h'
  · rw [List.getElem?_eq_none h'] at h; cases h

/-- Writing at a place where no variable in `V` is. -/
private theorem Rel.given (L : Laid M B m room) {V V' : List Nat} {σ σ' : State} {s : IR.State} (r : Rel M B m V σ s) {e : Exp} {v : Nat}
    (t : M.target e = true) (word : σ'.word = σ.word) (bit : σ'.bit = σ.bit) (var : ∀ x ∈ V', (M.place x).val (putAt s e v) = σ'.var x) :
    Rel M B m V' σ' (putAt s e v) := by
  refine ⟨var, fun a l => ?_, fun a z eq k i small => ?_, fun a z eq k i small => ?_⟩
  · rw [putAt_mem t fun x h => l (.inl ⟨x, h⟩)]; exact r.still a l
  · have := (L.after a _ z eq k).1
    rw [putAt_mem t fun x h => by have := length_of_key h; omega, word]; exact r.word a z eq k i small
  · have := (L.after a _ z eq k).1
    rw [putAt_mem t fun x h => by have := length_of_key h; omega, bit]; exact r.bit a z eq k i small

private theorem place_target (g : M.good = true) (x : Nat) : M.target (M.place x) = true := by
  rw [Plan.place, List.getD_eq_getElem?_getD]
  cases h : M.places[x]? with
  | none => rfl
  | some e => exact List.all_eq_true.1 g e (List.mem_of_getElem? h)

/-- A place of a variable is inside of the memory. -/
private theorem target_within (L : Laid M B m room) {s : IR.State} (size : s.room = room) {e : Exp} (t : M.target e = true) : e.within s := by
  rcases target_cases t with ⟨x, rfl⟩ | ⟨c, x, rfl, k⟩
  · exact within_var
  · exact within_at.2 ⟨within_num, size ▸ Nat.lt_of_lt_of_le (length_of_key k) L.cells⟩

private theorem cell_small (L : Laid M B m room) {k : Key} (h : k ∈ M.keys) : M.cell k < room :=
  Nat.lt_of_lt_of_le (List.idxOf_lt_length_iff.2 h) L.cells

private theorem entry_within {s : IR.State} {c i : Nat} {e : Exp} (hc : c < s.room) (we : e.within s) (hi : e.val s = i)
    (small : s.mem c + i < s.room) (fits : s.room < IR.size) : (Exp.at (entry c e)).within s :=
  within_at.2 ⟨within_op.2 ⟨within_at.2 ⟨within_num, hc⟩, we⟩, by rw [entry_val hi (Nat.lt_trans small fits)]; exact small⟩

/-- Every address that the code of a value reads is inside of the memory. -/
theorem code_within (L : Laid M B m room) (g : M.good = true) {K : Known} {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s)
    (size : s.room = room) (h : Holds B σ K) {v : Val} (ok : v.inside M K = true) (all : ∀ x ∈ v.vars, x ∈ V) : (v.code M).within s := by
  have fits := size ▸ L.small_room
  have cell {k : Key} (h : k ∈ M.keys) := size.symm ▸ cell_small L h
  induction v with
  | num n => exact within_num
  | var x => exact target_within L size (place_target g x)
  | size e => exact within_at.2 ⟨within_num, cell (List.contains_iff_mem.1 ok)⟩
  | weight i ih =>
    have eq := code_val L r h (v := i) (by simp only [Val.inside, Bool.and_eq_true] at ok; exact ok.1.2) all
    simp only [Val.inside, Bool.and_eq_true] at ok
    have k := List.contains_iff_mem.1 ok.1.1
    refine entry_within (cell k) (ih ok.1.2 all) eq ?_ fits
    rw [r.still _ (L.fixed _ k (by simp)), size]; exact (L.weight k _ (below_right h ok.2)).1
  | flips i ih =>
    have eq := code_val L r h (v := i) (by simp only [Val.inside, Bool.and_eq_true] at ok; exact ok.1.2) all
    simp only [Val.inside, Bool.and_eq_true] at ok
    have k := List.contains_iff_mem.1 ok.1.1
    refine entry_within (cell k) (ih ok.1.2 all) eq ?_ fits
    rw [r.still _ (L.fixed _ k (by simp)), size]; exact (L.flips k _ (below_right h ok.2)).1
  | word a i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    obtain ⟨k, e, eq, b⟩ := has_right ok.2
    have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ k (by cases a <;> simp [Key.of]))
    have small := below_right h b
    have after := (L.after a _ e eq k).2
    simp only [words, Bool.false_eq_true, if_false] at after
    exact entry_within (cell k) (ih ok.1 all) (code_val L r h ok.1 all) (by rw [c]; omega) fits
  | bit a i ih =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    obtain ⟨k, e, eq, b⟩ := has_right ok.2
    have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ k (by cases a <;> simp [Key.of]))
    have small := below_right h b
    have after := (L.after a _ e eq k).2
    simp only [words, if_true] at after
    have hi := code_val L r h ok.1 all
    have wi := ih ok.1 all
    have low : (Exp.op .srl (i.code M) (.num 5)).val s = i.val B σ / 32 := by
      show (i.code M).val s >>> (5 % 32) = _
      rw [hi, Nat.shiftRight_eq_div_pow]
    exact within_op.2 ⟨within_op.2 ⟨entry_within (cell k) (within_op.2 ⟨wi, within_num⟩) low (by rw [c]; omega) fits, wi⟩, within_num⟩
  | op o a b ha hb =>
    simp only [Val.inside, Bool.and_eq_true] at ok
    exact within_op.2 ⟨ha ok.1 fun x i => all x (mem_join.2 (.inl i)), hb ok.2 fun x i => all x (mem_join.2 (.inr i))⟩

private theorem free_right {F : List Exp} {V : List Nat} {e : Exp} (h : M.free F V e = true) :
    M.target e = true ∧ e ∉ F ∧ ∀ y ∈ V, M.place y ≠ e := by
  simp only [Plan.free, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, bne_iff_ne] at h
  exact ⟨h.1.1, fun i => Bool.false_ne_true (h.1.2.symm.trans (List.contains_iff_mem.2 i)), h.2⟩

/-- `wlp` of a list of statements. -/
def wlpL (sure : Bool) (l : List Stmt) (R : IR.State → Prop) (s : IR.State) : Prop := IR.wlpOf sure (block l) R s

private theorem wlpL_append {l l' : List Stmt} {R : IR.State → Prop} {s : IR.State} : wlpL sure (l ++ l') R s ↔ wlpL sure l (wlpL sure l' R) s := by
  unfold wlpL
  induction l generalizing s with
  | nil => rfl
  | cons p l ih =>
    cases l with
    | nil => cases l' <;> rfl
    | cons q l =>
      show IR.wlpOf sure p (IR.wlpOf sure (block (q :: l ++ l')) R) s ↔
        IR.wlpOf sure p (IR.wlpOf sure (block (q :: l)) (IR.wlpOf sure (block l') R)) s
      rw [show IR.wlpOf sure (block (q :: l ++ l')) R = IR.wlpOf sure (block (q :: l)) (IR.wlpOf sure (block l') R) from
        funext fun _ => propext ih]

private theorem give_wlp (L : Laid M B m room) {e v : Exp} {R : IR.State → Prop} {s : IR.State} (t : M.target e = true)
    (w : sure = true → s.room = room ∧ v.within s) (h : R (putAt s e (v.val s))) : wlpL sure (give e v) R s := by
  unfold give
  split
  · rename_i eq; subst eq
    have : putAt s v (v.val s) = s := by
      rcases target_cases t with ⟨x, rfl⟩ | ⟨c, x, rfl, _⟩
      · show { s with var := write s.var x (s.var x) } = s
        have : write s.var x (s.var x) = s.var := by funext y; unfold write; split <;> simp_all
        rw [this]
      · show { s with mem := write s.mem c (s.mem c) } = s
        have : write s.mem c (s.mem c) = s.mem := by funext y; unfold write; split <;> simp_all
        rw [this]
    rw [this] at h; exact h
  · rcases target_cases t with ⟨x, rfl⟩ | ⟨c, x, rfl, k⟩
    · exact ⟨fun e => (w e).2, h⟩
    · exact ⟨fun e => ⟨within_num, (w e).2, (w e).1 ▸ Nat.lt_of_lt_of_le (length_of_key k) L.cells⟩, fun _ => h⟩

/-- An address behind the cells is not that of a variable. -/
private theorem store_target {s : IR.State} {e : Exp} {a v : Nat} (t : M.target e = true) (h : M.keys.length ≤ a) :
    e.val { s with mem := write s.mem a v } = e.val s := by
  rcases target_cases t with ⟨x, rfl⟩ | ⟨c, x, rfl, k⟩
  · rfl
  · have := length_of_key k
    exact if_neg fun e : c = a => by omega

/-- Writing into an array of words. -/
private theorem Rel.storeWord (L : Laid M B m room) {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s)
    (g : M.good = true) {a j v : Nat} {e : Size} (eq : M.arrays[a]? = some (false, e)) (k : .of a ∈ M.keys)
    (small : j < e.val B) : Rel M B m V (σ.setWord a j v) { s with mem := write s.mem (M.base m a + j) v } := by
  have after := L.after a _ e eq k
  refine ⟨fun x i => (store_target (place_target g x) (by omega)).trans (r.var x i), fun c l => ?_, fun c z eq' k' i small' => ?_,
    fun c z eq' k' i small' => ?_⟩
  · refine (if_neg fun h => l (.inr ⟨a, _, e, eq, k, ?_⟩)).trans (r.still c l)
    subst h; exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left small _⟩
  · show write _ _ _ _ = put _ _ _ _ _ _
    unfold write put
    by_cases ca : c = a
    · subst ca
      by_cases ij : i = j
      · rw [if_pos (by rw [ij]), if_pos ⟨rfl, ij⟩]
      · rw [if_neg (by omega), if_neg fun h => ij h.2]; exact r.word c z eq' k' i small'
    · have := L.apart a c _ _ _ _ eq eq' k k' (Ne.symm ca)
      simp only [words, Bool.false_eq_true, if_false] at this
      rw [if_neg (by omega), if_neg fun h => ca h.1]; exact r.word c z eq' k' i small'
  · have ca : a ≠ c := fun h => by subst h; rw [eq] at eq'; cases eq'
    have := L.apart a c _ _ _ _ eq eq' k k' ca
    simp only [words, Bool.false_eq_true, if_false, if_true] at this
    show (write _ _ _ _).testBit _ = _
    rw [write, if_neg (by omega)]; exact r.bit c z eq' k' i small'

/-- Writing into an array of bits.  The other bits of the word do not change. -/
private theorem Rel.storeBit (L : Laid M B m room) {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s)
    (g : M.good = true) {a j w : Nat} {v : Bool} {e : Size} (eq : M.arrays[a]? = some (true, e)) (k : .of a ∈ M.keys)
    (small : j < e.val B) (new : w.testBit (j % 32) = v)
    (old : ∀ i < 32, i ≠ j % 32 → w.testBit i = (s.mem (M.base m a + j / 32)).testBit i) :
    Rel M B m V (σ.setBit a j v) { s with mem := write s.mem (M.base m a + j / 32) w } := by
  have after := L.after a _ e eq k
  refine ⟨fun x i => (store_target (place_target g x) (by omega)).trans (r.var x i), fun c l => ?_, fun c z eq' k' i small' => ?_,
    fun c z eq' k' i small' => ?_⟩
  · refine (if_neg fun h => l (.inr ⟨a, _, e, eq, k, ?_⟩)).trans (r.still c l)
    subst h; refine ⟨Nat.le_add_right _ _, Nat.add_lt_add_left ?_ _⟩
    simp only [words, if_true]; omega
  · have ca : a ≠ c := fun h => by subst h; rw [eq] at eq'; cases eq'
    have := L.apart a c _ _ _ _ eq eq' k k' ca
    simp only [words, Bool.false_eq_true, if_false, if_true] at this
    show write _ _ _ _ = _
    rw [write, if_neg (by omega)]; exact r.word c z eq' k' i small'
  · show (write _ _ _ _).testBit _ = put _ _ _ _ _ _
    unfold write put
    by_cases ca : c = a
    · subst ca
      by_cases ij : i = j
      · rw [if_pos (by rw [ij]), if_pos ⟨rfl, ij⟩, ij, new]
      · rw [if_neg (show ¬ (c = c ∧ i = j) from fun h => ij h.2)]
        by_cases same : i / 32 = j / 32
        · rw [if_pos (by rw [same]), old _ (Nat.mod_lt _ (by decide)) (by omega), ← same]; exact r.bit c z eq' k' i small'
        · rw [if_neg (by omega)]; exact r.bit c z eq' k' i small'
    · have := L.apart a c _ _ _ _ eq eq' k k' (Ne.symm ca)
      simp only [words, if_true] at this
      rw [if_neg (by omega), if_neg fun h => ca h.1]; exact r.bit c z eq' k' i small'

/-- What the machine has to do to change one bit of a word. -/
private theorem new_bit (w v i : Nat) :
    let new := w ^^^ ((((w >>> (i % 32)) ^^^ v) &&& 1) <<< (i % 32)) % IR.size
    new.testBit (i % 32) = (v % 2 == 1) ∧ ∀ k < 32, k ≠ i % 32 → new.testBit k = w.testBit k := by
  have two : IR.size = 2 ^ 32 := by decide
  have low : i % 32 < 32 := Nat.mod_lt _ (by decide)
  have one (n k : Nat) : (n &&& 1).testBit k = (n.testBit k && decide (k = 0)) := by
    rw [Nat.testBit_and]; congr 1; cases k with
    | zero => rfl
    | succ k => simp [Nat.testBit_succ]
  refine ⟨?_, fun k hk n => ?_⟩
  · rw [Nat.testBit_xor, two, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, one, Nat.testBit_xor, Nat.testBit_shiftRight]
    simp only [low, decide_true, Bool.true_and, Nat.le_refl, ge_iff_le, Nat.sub_self, Bool.and_true, Nat.add_zero, Nat.testBit_zero]
    rw [← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]
    rcases Nat.mod_two_eq_zero_or_one v with h | h <;> simp [h]
  · rw [Nat.testBit_xor, two, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, one]
    have : (decide (k ≥ i % 32) && ((w >>> (i % 32) ^^^ v).testBit (k - i % 32) && decide (k - i % 32 = 0))) = false := by
      by_cases h : i % 32 ≤ k
      · rw [show decide (k - i % 32 = 0) = false from decide_eq_false (by omega), Bool.and_false, Bool.and_false]
      · rw [show decide (k ≥ i % 32) = false from decide_eq_false h, Bool.false_and]
    rw [this, Bool.and_false, Bool.xor_false]

/-! ## The theorem -/

private theorem Holds.without {σ τ : State} {K : Known} {l : List Name} (h : Holds B σ K) (e : ∀ x, .var x ∉ l → τ.var x = σ.var x) :
    Holds B τ (without K l) := by
  intro f i
  have ⟨i, n⟩ := List.mem_filter.1 i
  have := h f i
  revert this n
  cases f.1 with
  | num => exact fun _ h => h
  | var x =>
    intro n h
    show τ.var x < _
    rw [e x fun i => by simp at n; exact n i]
    exact h

private theorem holds_append {σ : State} {K K' : Known} (h : Holds B σ K) (h' : Holds B σ K') : Holds B σ (K ++ K') :=
  fun f i => (List.mem_append.1 i).elim (h f) (h' f)

private theorem of_guard {α : Type} {b : Bool} {x y : α} (h : (if b then some x else none) = some y) : b = true ∧ x = y := by
  split at h
  · exact ⟨‹_›, Option.some.inj h⟩
  · cases h

private theorem of_guard' {α : Type} {b : Bool} {o : Option α} {y : α} (h : (if b then o else none) = some y) : b = true ∧ o = some y := by
  split at h
  · exact ⟨‹_›, h⟩
  · cases h

private theorem of_bind {α β : Type} {o : Option α} {f : α → Option β} {y : β} (h : o.bind f = some y) : ∃ x, o = some x ∧ f x = some y := by
  cases o with
  | none => cases h
  | some x => exact ⟨x, rfl, h⟩

/-- The places in `F` have the same values in both states. -/
private def Kept (F : List Exp) (s t : IR.State) : Prop := ∀ e ∈ F, e.val t = e.val s

/-- The two places where the program with checks counts the turns that are left. -/
private def Meter (e : Exp) : Prop := e = .var 20 ∨ e = .var 21

/-- No variable is in one of these two places. -/
def Plan.spares (M : Plan) : Bool := M.places.all fun e => e != .var 20 && e != .var 21

/-- With `sure`, both states have the same number of turns left, and the memory is as large as at the start. -/
private def Left (sure : Bool) (room : Nat) (σ : State) (s : IR.State) : Prop := sure = true → s.left = σ.turns ∧ s.room = room

/-- What `simulate` says about one program. -/
private def Right (M : Plan) (B : Board) (m : Nat → Nat) (room : Nat) (sure : Bool) (p : Cmd) : Prop :=
  ∀ {K K' : Known} {F : List Exp} {V V' : List Nat}, p.ranged M K = some K' → p.need M F V' = some V → (∀ e ∈ F, M.target e = true) →
    (sure = true → ∀ e ∈ F, ¬ Meter e) → ∀ {σ : State} {s : IR.State} {Q : State → Prop} {R : IR.State → Prop}, Rel M B m V σ s → Holds B σ K →
      Left sure room σ s → wlp B sure p Q σ →
      (∀ σ' s', Rel M B m V' σ' s' → Holds B σ' K' → Q σ' → Kept F s s' → Left sure room σ' s' → R s') → wlpL sure (p.code M) R s

/-- No variable has the register with the number of turns. -/
private theorem place_spares (k : M.spares = true) (x : Nat) : ¬ Meter (M.place x) := by
  unfold place Meter
  rw [List.getD_eq_getElem?_getD]
  cases h : M.places[x]? with
  | none => simp
  | some e => simpa using List.all_eq_true.1 k e (List.mem_of_getElem? h)

private theorem Left.put {σ σ' : State} {s : IR.State} (l : Left sure room σ s) {e : Exp} {v : Nat} (t : M.target e = true)
    (n : sure = true → ¬ Meter e) (same : σ'.turns = σ.turns) : Left sure room σ' (putAt s e v) := fun h => by
  have high : (putAt s e v).var 20 = s.var 20 := putAt_other (e' := .var 20) t rfl fun i => n h (.inl i.symm)
  have low : (putAt s e v).var 21 = s.var 21 := putAt_other (e' := .var 21) t rfl fun i => n h (.inr i.symm)
  exact ⟨by rw [same, ← (l h).1, IR.State.left, high, low]; rfl, putAt_room.trans (l h).2⟩

/-- A turn less is left, and no place of a variable has changed. -/
private theorem tick_place {s : IR.State} {e : Exp} (t : M.target e = true) (n : sure = true → ¬ Meter e) :
    e.val (tick sure s) = e.val s := by
  cases sure with
  | false => rfl
  | true =>
    rcases target_cases t with ⟨x, rfl⟩ | ⟨c, x, rfl, _⟩
    · exact tick_other (fun e => n rfl (.inl (e ▸ rfl))) fun e => n rfl (.inr (e ▸ rfl))
    · rfl

private theorem tick_mem {s : IR.State} : (tick sure s).mem = s.mem := by cases sure <;> rfl

private theorem Rel.tick (g : M.good = true) (k : sure = true → M.spares = true) {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s) :
    Rel M B m V σ.tick (IR.tick sure s) :=
  ⟨fun x i => (tick_place (place_target g x) fun h => place_spares (k h) x).trans (r.var x i), fun a l => by rw [tick_mem]; exact r.still a l,
    fun a e q k i h => by rw [tick_mem]; exact r.word a e q k i h, fun a e q k i h => by rw [tick_mem]; exact r.bit a e q k i h⟩

private theorem Left.tick {σ : State} {s : IR.State} (l : Left sure room σ s) (more : sure = true → 0 < σ.turns) :
    Left sure room σ.tick (IR.tick sure s) := fun h => by
  subst h
  have l := l rfl
  exact ⟨(tick_left (by rw [l.1]; exact Nat.ne_of_gt (more rfl))).trans (congrArg (· - 1) l.1), l.2⟩

/-- Give a place a value that is not a variable of the text, or is one. -/
private theorem Rel.free (L : Laid M B m room) (g : M.good = true) {V : List Nat} {σ : State} {s : IR.State} (r : Rel M B m V σ s) {F : List Exp}
    {e : Exp} (f : M.free F V e = true) (v : Nat) : Rel M B m V σ (putAt s e v) :=
  have f := free_right f
  r.given L f.1 rfl rfl fun x i => (putAt_other f.1 (place_target g x) (f.2.2 x i)).trans (r.var x i)

private theorem Rel.set (L : Laid M B m room) (g : M.good = true) {V : List Nat} {σ : State} {s : IR.State} {x : Nat} {F : List Exp}
    (r : Rel M B m (V.filter (· != x)) σ s) (f : M.free F (V.filter (· != x)) (M.place x) = true) (v : Nat) :
    Rel M B m V (σ.set x v) (putAt s (M.place x) v) := by
  have f := free_right f
  refine r.given L f.1 rfl rfl fun y i => ?_
  by_cases e : y = x
  · subst e; exact (putAt_same f.1).trans (if_pos rfl).symm
  · have i : y ∈ V.filter (· != x) := List.mem_filter.2 ⟨i, by simpa using e⟩
    exact ((putAt_other f.1 (place_target g y) (f.2.2 y i)).trans (r.var y i)).trans (if_neg e).symm

private theorem Kept.free {F : List Exp} {V : List Nat} {e : Exp} (f : M.free F V e = true) (F_ok : ∀ e ∈ F, M.target e = true)
    (s : IR.State) (v : Nat) : Kept F s (putAt s e v) :=
  have f := free_right f
  fun e' i => putAt_other f.1 (F_ok e' i) fun h => f.2.1 (h ▸ i)

private theorem Kept.trans {F : List Exp} {s t u : IR.State} (h : Kept F s t) (h' : Kept F t u) : Kept F s u :=
  fun e i => (h' e i).trans (h e i)

private theorem Kept.tick {F : List Exp} (F_ok : ∀ e ∈ F, M.target e = true) (F_sure : sure = true → ∀ e ∈ F, ¬ Meter e) (s : IR.State) :
    Kept F s (IR.tick sure s) := fun e i => tick_place (F_ok e i) fun h => F_sure h e i

variable (L : Laid M B m room) (g : M.good = true) (k : sure = true → M.spares = true)
include L g k

private theorem set_right (x : Nat) (v : Val) : Right M B m room sure (.set x v) := by
  intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
  obtain ⟨inside, rfl⟩ := of_guard ranged
  obtain ⟨free, rfl⟩ := of_guard need
  refine give_wlp L (free_right free).1 (fun e => ⟨(l e).2, code_within L g r (l e).2 h inside fun y i => mem_join.2 (.inl i)⟩) ?_
  rw [code_val L r h inside fun y i => mem_join.2 (.inl i)]
  exact next _ _ (.set L g (r.fewer fun y i => mem_join.2 (.inr i)) free _) (h.without fun y n => if_neg fun e : y = x => n (e ▸ .head _)) w
    (.free free F_ok _ _) (l.put (free_right free).1 (fun e => place_spares (k e) x) rfl)

omit k in
private theorem word_right (a : Nat) (i v : Val) : Right M B m room sure (.word a i v) := by
  intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
  obtain ⟨ok, rfl⟩ := of_guard ranged
  cases need
  simp only [Bool.and_eq_true] at ok
  obtain ⟨key, e, eq, b⟩ := has_right ok.2
  have small := below_right h b
  have after := L.after a _ e eq key
  have fits := L.small_room
  simp only [words, Bool.false_eq_true, if_false] at after
  have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ key (by cases a <;> simp [Key.of]))
  have in_i : ∀ x ∈ i.vars, x ∈ i.vars ∪ v.vars ∪ V' := fun y i => mem_join.2 (.inl (mem_join.2 (.inl i)))
  have in_v : ∀ x ∈ v.vars, x ∈ i.vars ∪ v.vars ∪ V' := fun y i => mem_join.2 (.inl (mem_join.2 (.inr i)))
  have address := entry_val (code_val L r h ok.1.1 in_i) (show s.mem (M.cell (.of a)) + i.val B σ < IR.size by rw [c]; omega)
  rw [c] at address
  refine ⟨fun e => ⟨within_op.2 ⟨within_at.2 ⟨within_num, (l e).2 ▸ cell_small L key⟩, code_within L g r (l e).2 h ok.1.1 in_i⟩,
    code_within L g r (l e).2 h ok.1.2 in_v, by rw [address, (l e).2]; omega⟩, fun _ => ?_⟩
  rw [address, code_val L r h ok.1.2 in_v]
  exact next _ _ ((r.fewer fun y i => mem_join.2 (.inr i)).storeWord L g eq key small) h w (fun e i => store_target (F_ok e i) (by omega)) l

private theorem bit_right (y z a : Nat) (i v : Val) : Right M B m room sure (.bit y z a i v) := by
  intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
  obtain ⟨ok, rfl⟩ := of_guard ranged
  obtain ⟨free, rfl⟩ := of_guard need
  simp only [Bool.and_eq_true] at ok free
  obtain ⟨key, e, eq, b⟩ := has_right ok.2
  have small := below_right h b
  have after := L.after a _ e eq key
  have fits := L.small_room
  simp only [words, if_true] at after
  have c : s.mem (M.cell (.of a)) = M.base m a := r.still _ (L.fixed _ key (by cases a <;> simp [Key.of]))
  have in_i : ∀ x ∈ i.vars, x ∈ i.vars ∪ v.vars ∪ V' := fun y i => mem_join.2 (.inl (mem_join.2 (.inl i)))
  have in_v : ∀ x ∈ v.vars, x ∈ i.vars ∪ v.vars ∪ V' := fun y i => mem_join.2 (.inl (mem_join.2 (.inr i)))
  have hi {s : IR.State} (r : Rel M B m (i.vars ∪ v.vars ∪ V') σ s) := code_val L r h ok.1.1 in_i
  have hv {s : IR.State} (r : Rel M B m (i.vars ∪ v.vars ∪ V') σ s) := code_val L r h ok.1.2 in_v
  have wi {s : IR.State} (r : Rel M B m (i.vars ∪ v.vars ∪ V') σ s) (size : s.room = room) := code_within L g r size h ok.1.1 in_i
  have wv {s : IR.State} (r : Rel M B m (i.vars ∪ v.vars ∪ V') σ s) (size : s.room = room) := code_within L g r size h ok.1.2 in_v
  have low : (Exp.op .srl (i.code M) (.num 5)).val s = i.val B σ / 32 := by
    show (i.code M).val s >>> (5 % 32) = _
    rw [hi r, Nat.shiftRight_eq_div_pow]
  have address := entry_val low (show s.mem (M.cell (.of a)) + i.val B σ / 32 < IR.size by rw [c]; omega)
  rw [c] at address
  have fy := free_right free.1
  have fz := free_right free.2
  show wlpL sure (_ ++ _ ++ _) R s
  rw [wlpL_append, wlpL_append]
  have r₁ := r.free L g free.1 (M.base m a + i.val B σ / 32)
  have l₁ : Left sure room σ (putAt s (M.place y) (M.base m a + i.val B σ / 32)) := l.put fy.1 (fun e => place_spares (k e) y) rfl
  refine give_wlp L fy.1 (fun e => ⟨(l e).2, within_op.2 ⟨within_at.2 ⟨within_num, (l e).2 ▸ cell_small L key⟩,
    within_op.2 ⟨wi r (l e).2, within_num⟩⟩⟩) ?_
  rw [address]
  refine give_wlp L fz.1 (fun e => ⟨(l₁ e).2, within_at.2 ⟨target_within L (l₁ e).2 fy.1, by rw [putAt_same fy.1, (l₁ e).2]; omega⟩⟩) ?_
  have old : (Exp.at (M.place y)).val (putAt s (M.place y) (M.base m a + i.val B σ / 32)) =
      s.mem (M.base m a + i.val B σ / 32) := by
    show IR.State.mem _ ((M.place y).val _) = _
    rw [putAt_same fy.1, putAt_mem fy.1 fun x h => by have := length_of_key h; omega]
  rw [old]
  have r₂ := r₁.free L g free.2 (s.mem (M.base m a + i.val B σ / 32))
  have there : (M.place y).val (putAt (putAt s (M.place y) (M.base m a + i.val B σ / 32)) (M.place z) (s.mem (M.base m a + i.val B σ / 32))) =
      M.base m a + i.val B σ / 32 :=
    (putAt_other fz.1 fy.1 fun e => fz.2.1 (e ▸ .head _)).trans (putAt_same fy.1)
  have l₂ : Left sure room σ (putAt (putAt s (M.place y) (M.base m a + i.val B σ / 32)) (M.place z) (s.mem (M.base m a + i.val B σ / 32))) :=
    l₁.put fz.1 (fun e => place_spares (k e) z) rfl
  refine ⟨fun e => ⟨target_within L (l₂ e).2 fy.1, within_op.2 ⟨target_within L (l₂ e).2 fz.1, within_op.2 ⟨within_op.2 ⟨within_op.2
    ⟨within_op.2 ⟨target_within L (l₂ e).2 fz.1, wi r₂ (l₂ e).2⟩, wv r₂ (l₂ e).2⟩, within_num⟩, wi r₂ (l₂ e).2⟩⟩, by rw [there, (l₂ e).2]; omega⟩,
    fun _ => ?_⟩
  have new := new_bit (s.mem (M.base m a + i.val B σ / 32)) (v.val B σ) (i.val B σ)
  have value : (Exp.op .xor (M.place z) (.op .sll (.op .and (.op .xor (.op .srl (M.place z) (i.code M)) (v.code M)) (.num 1)) (i.code M))).val
      (putAt (putAt s (M.place y) (M.base m a + i.val B σ / 32)) (M.place z) (s.mem (M.base m a + i.val B σ / 32))) =
      s.mem (M.base m a + i.val B σ / 32) ^^^ ((((s.mem (M.base m a + i.val B σ / 32) >>> (i.val B σ % 32)) ^^^ v.val B σ) &&& 1) <<<
        (i.val B σ % 32)) % IR.size := by
    show (M.place z).val _ ^^^ ((((M.place z).val _ >>> ((i.code M).val _ % 32)) ^^^ (v.code M).val _) &&& 1) <<< ((i.code M).val _ % 32) % IR.size = _
    rw [putAt_same fz.1, hi r₂, hv r₂]
  rw [there, value]
  refine next _ _ ((r₂.fewer fun y i => mem_join.2 (.inr i)).storeBit L g eq key small new.1 fun j hj n => ?_) h w ?_ l₂
  · rw [new.2 j hj n, putAt_mem fz.1 fun x h => by have := length_of_key h; omega,
      putAt_mem fy.1 fun x h => by have := length_of_key h; omega]
  · exact fun e i' => (store_target (F_ok e i') (by omega)).trans
      (((Kept.free free.1 F_ok s _).trans (.free (F := F) (V := i.vars ∪ v.vars ∪ V') (by
        simp only [Plan.free, Bool.and_eq_true, Bool.not_eq_true', List.contains_cons, Bool.or_eq_false_iff] at free ⊢
        exact ⟨⟨free.2.1.1, free.2.1.2.2⟩, free.2.2⟩) F_ok _ _)) e i')

private theorem loop_right {c : Val} {p : Cmd} (ih : Right M B m room sure p) : Right M B m room sure (.loop c p) := by
  intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l ⟨I, first, turn⟩ next
  obtain ⟨inside, all⟩ := of_guard' ranged
  obtain ⟨K₁, rp, more⟩ := of_bind all
  obtain ⟨stay, rfl⟩ := of_guard more
  obtain ⟨P, _, all'⟩ := of_bind need
  obtain ⟨P', np, more'⟩ := of_bind all'
  obtain ⟨sub, rfl⟩ := of_guard more'
  have sub : ∀ x ∈ P', x ∈ c.vars ∪ V' ∪ P := fun x i => List.contains_iff_mem.1 (List.all_eq_true.1 sub x i)
  have cond {τ : State} {t : IR.State} (r : Rel M B m (c.vars ∪ V' ∪ P) τ t) (h : Holds B τ (Named.without K p.writes)) :
      (c.code M).val t = c.val B τ := code_val L r h inside fun x i => mem_join.2 (.inl (mem_join.2 (.inl i)))
  refine ⟨fun t => ∃ τ, Rel M B m (c.vars ∪ V' ∪ P) τ t ∧ Holds B τ (Named.without K p.writes) ∧ I τ ∧ Kept F s t ∧ Left sure room τ t,
    ⟨σ, r, h.without fun _ _ => rfl, first, fun _ _ => rfl, l⟩, fun t _ _ ⟨τ, r, h, i, kept, l⟩ =>
      ⟨fun e => code_within L g r (l e).2 h inside fun x i => mem_join.2 (.inl (mem_join.2 (.inl i))), fun n => ?_, fun z => ?_⟩⟩
  · rw [cond r h] at n
    obtain ⟨more, w⟩ := (turn τ i).1 n
    refine ⟨fun e => (l e).1 ▸ more e, ih rp np F_ok F_sure ((r.fewer sub).tick g k)
      (show Holds B τ _ from holds_append (facts_right n) h) (l.tick more) w
      fun υ u r h i k' l => ⟨υ, r, h.fewer fun f i => List.contains_iff_mem.1 (List.all_eq_true.1 stay f i), i,
        (kept.trans (.tick F_ok F_sure t)).trans k', l⟩⟩
  · rw [cond r h] at z
    exact next τ t (r.fewer fun x i => mem_join.2 (.inl (mem_join.2 (.inr i)))) h ((turn τ i).2 z) kept l

private theorem each_right {y z x : Nat} {near : Bool} {i : Val} {p : Cmd} (ih : Right M B m room sure p) :
    Right M B m room sure (.each y z x near i p) := by
  intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l ⟨I, first, turn, last⟩ next
  obtain ⟨ok, all⟩ := of_guard' ranged
  obtain ⟨K₁, rp, more⟩ := of_bind all
  obtain ⟨stay, rfl⟩ := of_guard more
  obtain ⟨P, _, all'⟩ := of_bind need
  obtain ⟨P', np, more'⟩ := of_bind all'
  obtain ⟨good, rfl⟩ := of_guard more'
  simp only [Bool.and_eq_true] at ok good
  obtain ⟨⟨key, inside⟩, b⟩ := ok
  obtain ⟨⟨⟨⟨sub, out⟩, freex⟩, freey⟩, freez⟩ := good
  generalize hU : V' ∪ P.filter (· != x) = U at r np sub out freex freey freez
  have key := List.contains_iff_mem.1 key
  have fits := L.small_room
  have small : i.val B σ < B.rows near := by have := below_right h b; cases near <;> exact this
  obtain ⟨word, no, no', long, word', items⟩ := L.row near key _ small
  have c : s.mem (M.cell (.list near)) = m (M.cell (.list near)) := r.still _ (L.fixed _ key (by simp))
  have fx := free_right freex
  have fy := free_right freey
  have fz := free_right freez
  have hi {s : IR.State} (r : Rel M B m (i.vars ∪ U) σ s) := code_val L r h inside fun _ i => mem_join.2 (.inl i)
  have wi {s : IR.State} (r : Rel M B m (i.vars ∪ U) σ s) (size : s.room = room) := code_within L g r size h inside fun _ i => mem_join.2 (.inl i)
  have ny := fun e => place_spares (k e) y
  have nz := fun e => place_spares (k e) z
  have small_ (e : Exp) (F : List Exp) (f : M.free F (i.vars ∪ U) e = true) : M.free F U e = true := by
    simp only [Plan.free, Bool.and_eq_true, List.all_eq_true] at f ⊢
    exact ⟨f.1, fun v j => f.2 v (mem_join.2 (.inr j))⟩
  show wlpL sure (_ ++ _ ++ _) R s
  rw [wlpL_append, wlpL_append]
  refine give_wlp L fy.1 (fun e => ⟨(l e).2, entry_within ((l e).2 ▸ cell_small L key) (wi r (l e).2) (hi r) (by rw [c, (l e).2]; omega)
    ((l e).2 ▸ fits)⟩) ?_
  -- the row of the list
  have one : (Exp.at (entry (M.cell (.list near)) (i.code M))).val s = m (m (M.cell (.list near)) + i.val B σ) := by
    show s.mem ((entry _ _).val s) = _
    rw [entry_val (hi r) (by rw [c]; omega), c]; exact r.still _ no
  rw [one]
  have r₁ := r.free L g freey (m (m (M.cell (.list near)) + i.val B σ))
  have l₁ : Left sure room σ (putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) := l.put fy.1 ny rfl
  have c₁ := r₁.still _ (L.fixed _ key (by simp))
  have next_row : (Exp.op .add (entry (M.cell (.list near)) (i.code M)) (.num 1)).val
      (putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) = m (M.cell (.list near)) + i.val B σ + 1 := by
    show ((entry _ _).val _ + 1) % IR.size = _
    rw [entry_val (hi r₁) (by rw [c₁]; omega), c₁, Nat.mod_eq_of_lt (by omega)]
  refine give_wlp L fz.1 (fun e => ⟨(l₁ e).2, within_at.2 ⟨within_op.2 ⟨within_op.2 ⟨within_at.2 ⟨within_num, (l₁ e).2 ▸ cell_small L key⟩,
    wi r₁ (l₁ e).2⟩, within_num⟩, by rw [next_row, (l₁ e).2]; exact word⟩⟩) ?_
  have two : (Exp.at (.op .add (entry (M.cell (.list near)) (i.code M)) (.num 1))).val
      (putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) = m (m (M.cell (.list near)) + i.val B σ + 1) := by
    show IR.State.mem _ ((Exp.op .add (entry (M.cell (.list near)) (i.code M)) (.num 1)).val _) = _
    rw [next_row]; exact r₁.still _ no'
  rw [two]
  have l₂ : Left sure room σ (putAt (putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) (M.place z)
      (m (m (M.cell (.list near)) + i.val B σ + 1))) := l₁.put fz.1 nz rfl
  have r₂ := (r₁.fewer fun _ i => mem_join.2 (.inr i)).free L g freez (m (m (M.cell (.list near)) + i.val B σ + 1))
  have y₂ := (putAt_other (s := putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) (v := m (m (M.cell (.list near)) + i.val B σ + 1))
    fz.1 fy.1 fun e => fz.2.1 (e ▸ .head _)).trans (putAt_same fy.1)
  have z₂ := putAt_same (s := putAt s (M.place y) (m (m (M.cell (.list near)) + i.val B σ))) (v := m (m (M.cell (.list near)) + i.val B σ + 1)) fz.1
  have k₂ := (Kept.free freey F_ok s (m (m (M.cell (.list near)) + i.val B σ))).trans (.free (F := F) (V := U) (by
    simp only [Plan.free, Bool.and_eq_true, Bool.not_eq_true', List.contains_cons, Bool.or_eq_false_iff] at freez ⊢
    exact ⟨⟨freez.1.1, freez.1.2.2⟩, freez.2⟩) F_ok _ (m (m (M.cell (.list near)) + i.val B σ + 1)))
  revert r₂ y₂ z₂ k₂ l₂
  generalize putAt (putAt s _ _) _ _ = s₂
  intro l₂ r₂ y₂ z₂ k₂
  generalize m (m (M.cell (.list near)) + i.val B σ) = begins at *
  rw [long] at z₂ word'
  have F'_ok : ∀ e ∈ M.place y :: M.place z :: F, M.target e = true := fun e i => by
    rcases List.mem_cons.1 i with rfl | i
    · exact fy.1
    · rcases List.mem_cons.1 i with rfl | i
      · exact fz.1
      · exact F_ok e i
  have F'_sure : sure = true → ∀ e ∈ M.place y :: M.place z :: F, ¬ Meter e := fun h e i => by
    rcases List.mem_cons.1 i with rfl | i
    · exact ny h
    · rcases List.mem_cons.1 i with rfl | i
      · exact nz h
      · exact F_sure h e i
  generalize hl : B.list near (i.val B σ) = list at *
  -- the turns: `j` numbers of the list are done
  refine ⟨fun t => ∃ τ j, Rel M B m U τ t ∧ Holds B τ (Named.without K (.var x :: p.writes)) ∧ I (list.drop j) τ ∧ j ≤ list.length ∧
    (M.place y).val t = begins + j ∧ (M.place z).val t = begins + list.length ∧ Kept F s t ∧ Left sure room τ t,
    ⟨σ, 0, r₂, h.without fun _ _ => rfl, first, Nat.zero_le _, y₂, z₂, k₂, l₂⟩,
    fun t _ _ ⟨τ, j, r, h, i', jl, hy, hz, kept, l⟩ =>
      ⟨fun e => within_op.2 ⟨target_within L (l e).2 fy.1, target_within L (l e).2 fz.1⟩, fun n => ?_, fun done => ?_⟩⟩
  · have n := eq_ltu.1 n
    rw [hy, hz] at n
    have n : j < list.length := by omega
    have item := List.getElem?_eq_getElem n
    have small_d := L.small near _ small list[j] (by rw [hl]; exact List.getElem_mem n)
    obtain ⟨still, eq⟩ := items j list[j] item
    rw [List.drop_eq_getElem_cons n] at i'
    obtain ⟨more, w⟩ := turn _ _ τ i'
    refine ⟨fun e => (l e).1 ▸ more e, ?_⟩
    -- a turn less is left
    have hy := (tick_place (sure := sure) (s := t) fy.1 ny).trans hy
    have hz := (tick_place (sure := sure) (s := t) fz.1 nz).trans hz
    have kept := kept.trans (.tick F_ok F_sure t)
    have r := r.tick g k
    have l := l.tick more
    clear more i'
    revert hy hz kept r l
    generalize tick sure t = t
    intro hy hz kept r l
    show wlpL sure (_ ++ _ ++ _) _ t
    rw [wlpL_append, wlpL_append]
    refine give_wlp L fx.1 (fun e => ⟨(l e).2, within_at.2 ⟨target_within L (l e).2 fy.1, by rw [hy, (l e).2]; omega⟩⟩) ?_
    have value : (Exp.at (M.place y)).val t = list[j] := by
      show t.mem ((M.place y).val t) = _
      rw [hy, r.still _ still, eq]
    rw [value]
    have rx : Rel M B m P' (τ.tick.set x list[j]) (putAt t (M.place x) list[j]) := by
      refine r.given L fx.1 rfl rfl fun v i => ?_
      by_cases e : v = x
      · subst e; exact (putAt_same fx.1).trans (if_pos rfl).symm
      · have i : v ∈ U := by
          have := List.all_eq_true.1 sub v i
          simpa [e] using this
        exact ((putAt_other fx.1 (place_target g v) (fx.2.2 v i)).trans (r.var v i)).trans (if_neg e).symm
    have hx : Holds B (τ.tick.set x list[j]) ((.var x, .bound near) :: Named.without K (.var x :: p.writes)) := by
      intro f i
      rcases List.mem_cons.1 i with rfl | i
      · exact Nat.lt_of_le_of_lt (Nat.le_of_eq (if_pos rfl)) small_d
      · have := (List.mem_filter.1 i).2
        have h := h f i
        revert this h
        cases f.1 with
        | num => exact fun _ h => h
        | var y =>
          intro n h
          have ne : y ≠ x := fun e => by simp [e] at n
          exact Nat.lt_of_le_of_lt (Nat.le_of_eq (if_neg ne)) h
    have kx : Kept (M.place y :: M.place z :: F) t (putAt t (M.place x) list[j]) := .free freex F'_ok _ _
    refine ih rp np F'_ok F'_sure rx hx (l.put fx.1 (fun e => place_spares (k e) x) rfl) w fun υ u r h i k' l =>
      give_wlp L fy.1 (fun e => ⟨(l e).2, within_op.2 ⟨target_within L (l e).2 fy.1, within_num⟩⟩) ?_
    have k' := kx.trans k'
    have yu := (k' _ (.head _)).trans hy
    have zu := (k' _ (.tail _ (.head _))).trans hz
    have more : (Exp.op .add (M.place y) (.num 1)).val u = begins + (j + 1) := by
      show ((M.place y).val u + 1) % IR.size = _
      rw [yu, Nat.mod_eq_of_lt (by omega)]; rfl
    rw [more]
    refine ⟨υ, j + 1, r.free L g (small_ _ _ freey) _, h.fewer fun f i => List.contains_iff_mem.1 (List.all_eq_true.1 stay f i), i, n,
      putAt_same fy.1, (putAt_other fy.1 fz.1 fun e => fz.2.1 (e ▸ .head _)).trans zu, ?_, l.put fy.1 ny rfl⟩
    exact kept.trans ((fun e i => k' e (.tail _ (.tail _ i))) |> fun k' => Kept.trans k' (.free freey F_ok _ _))
  · have n : ¬ (M.place y).val t < (M.place z).val t := fun n => eq_ltu.2 n done
    rw [hy, hz] at n
    have : j = list.length := by omega
    subst this
    rw [List.drop_length] at i'
    exact next τ t (r.fewer fun v i => hU ▸ mem_join.2 (.inl i)) h (last τ i') kept l

/-- **Names can be replaced by their places.**  What `wlp` says about a program with names is true for its code in DecoderIR. -/
theorem simulate : ∀ p, Right M B m room sure p := by
  intro p
  induction p with
  | skip => intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next; cases ranged; cases need; exact next σ s r h w (fun _ _ => rfl) l
  | set x v => exact set_right L g k x v
  | word a i v => exact word_right L g a i v
  | bit y z a i v => exact bit_right L g k y z a i v
  | seq p q hp hq =>
    intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
    obtain ⟨K₁, kp, kq⟩ := of_bind ranged
    obtain ⟨V₁, nq, np⟩ := of_bind need
    show wlpL sure (_ ++ _) R s
    rw [wlpL_append]
    exact hp kp np F_ok F_sure r h l w fun τ t r h w k l => hq kq nq F_ok F_sure r h l w fun υ u r h w k' l => next υ u r h w (k.trans k') l
  | ite c p q hp hq =>
    intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
    obtain ⟨inside, ranged⟩ := of_guard' ranged
    obtain ⟨K₁, kp, ranged⟩ := of_bind ranged
    obtain ⟨K₂, kq, ranged⟩ := of_bind ranged
    obtain ⟨V₁, np, need⟩ := of_bind need
    obtain ⟨V₂, nq, need⟩ := of_bind need
    cases ranged; cases need
    have cond := code_val L r h inside fun x i => mem_join.2 (.inl (mem_join.2 (.inl i)))
    refine ⟨fun e => code_within L g r (l e).2 h inside fun x i => mem_join.2 (.inl (mem_join.2 (.inl i))), ?_⟩
    constructor
    · intro n
      rw [cond] at n
      exact hp kp np F_ok F_sure (r.fewer fun x i => mem_join.2 (.inl (mem_join.2 (.inr i)))) (holds_append (facts_right n) h) l (w.1 n)
        fun τ t r h => next τ t r (h.fewer fun f i => (List.mem_filter.1 i).1)
    · intro z
      rw [cond] at z
      exact hq kq nq F_ok F_sure (r.fewer fun x i => mem_join.2 (.inr i)) h l (w.2 z)
        fun τ t r h => next τ t r (h.fewer fun f i => List.contains_iff_mem.1 (List.mem_filter.1 i).2)
  | loop c p ih => exact loop_right L g k ih
  | each y z x near i p ih => exact each_right L g k ih
  | check c =>
    intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
    obtain ⟨inside, ranged⟩ := of_guard ranged
    cases ranged; cases need
    have cond := code_val L r h inside fun x i => mem_join.2 (.inl i)
    refine ⟨fun e => ⟨code_within L g r (l e).2 h inside fun x i => mem_join.2 (.inl i), by rw [cond]; exact w.1 e⟩, fun n => ?_⟩
    rw [cond] at n
    exact next σ s (r.fewer fun x i => mem_join.2 (.inr i)) (holds_append (facts_right n) h) (w.2 n) (fun _ _ => rfl) l
  | known c =>
    intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
    cases need
    unfold Cmd.ranged at ranged
    split at ranged
    · obtain ⟨i, rfl⟩ := of_guard ranged
      exact next σ s r h (w (eq_ltu.2 (below_right h i))) (fun _ _ => rfl) l
    · obtain ⟨i, rfl⟩ := of_guard ranged
      exact next σ s r h (w (eq_ltu.2 (below_right h i))) (fun _ _ => rfl) l
    · cases ranged
  | ghost p =>
    intro K K' F V V' ranged need F_ok F_sure σ s Q R r h l w next
    unfold Cmd.ranged at ranged
    split at ranged
    · rename_i x v ih
      cases ranged
      obtain ⟨out, rfl⟩ : V'.contains x = false ∧ V' = V := by
        simp only [Cmd.need] at need
        split at need
        · cases need
        · rename_i out; exact ⟨by simpa using out, Option.some.inj need⟩
      refine next (σ.set x _) s ⟨fun y i => (r.var y i).trans (if_neg fun e => ?_).symm, r.still, r.word, r.bit⟩
        (h.without fun y n => if_neg fun e : y = x => n (e ▸ .head _)) w (fun _ _ => rfl) l
      subst e; simp [i] at out
    · rename_i a i v ih
      split at ranged <;> cases ranged
      rename_i out
      cases need
      refine next (σ.setWord a _ _) s ⟨r.var, r.still, fun c e eq k j small => (r.word c e eq k j small).trans (if_neg fun e => ?_).symm, r.bit⟩ h w
        (fun _ _ => rfl) l
      rw [e.1, List.getElem?_eq_none out] at eq; cases eq
    · rename_i y z a i v ih
      split at ranged <;> cases ranged
      rename_i out
      cases need
      refine next (σ.setBit a _ _) s ⟨r.var, r.still, r.word, fun c e eq k j small => (r.bit c e eq k j small).trans (if_neg fun e => ?_).symm⟩ h w
        (fun _ _ => rfl) l
      rw [e.1, List.getElem?_eq_none out] at eq; cases eq
    · cases ranged

end DecoderProof.IR.Named
