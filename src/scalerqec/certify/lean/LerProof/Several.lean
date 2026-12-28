import LerProof.Results
/-!
# Several observables

A decoder for several observables is wrong if one of its answers is.  To compute with such circuits, all observables but
the last one are counted as detectors.  The table of the folded circuit is then the distribution of the syndrome together
with all observables, and a decoder is a list of bit tables, one for each observable.
-/
namespace LerProof
open DecoderProof

/-- All observables but the last one become detectors. -/
def Circuit.fold (C : Circuit) : Circuit :=
  { C with
    detectors := C.detectors ++ C.observables.dropLast
    observables := C.observables.drop (C.observables.length - 1) }

namespace Exact
open Tables (parities_lt)

/-- Parities of two lists of sets. -/
theorem parities_append (m : Nat → Bool) (a b : List (List Nat)) :
    parities m (a ++ b) = parities m a + 2 ^ a.length * parities m b := by
  induction a with
  | nil => simp [parities]
  | cons l a ih =>
    simp only [List.cons_append, parities, ih, List.length_cons, Nat.pow_succ, Nat.mul_add]
    rw [Nat.mul_comm _ 2, Nat.mul_assoc, Nat.add_assoc]

/-- The folded circuit tells whether a decoder errs. -/
theorem ler_fold (C : Circuit) (D : Nat → Nat) :
    C.ler D = C.fold.expect fun s l => ind (D (s % 2 ^ C.detectors.length) ≠
      s / 2 ^ C.detectors.length + 2 ^ (C.observables.length - 1) * l) := by
  have split : C.observables = C.observables.dropLast ++ C.observables.drop (C.observables.length - 1) := by
    rw [List.dropLast_eq_take, List.take_append_drop]
  have same : (fun s : PauliFrame => if D (parities s.m C.detectors) = parities s.m C.observables then (0 : Rat) else 1) =
      fun s => ind (D (parities s.m C.fold.detectors % 2 ^ C.detectors.length) ≠
        parities s.m C.fold.detectors / 2 ^ C.detectors.length +
          2 ^ (C.observables.length - 1) * parities s.m C.fold.observables) := by
    funext s
    have lt := parities_lt s.m C.detectors
    have all := congrArg (parities s.m) split
    rw [parities_append, List.length_dropLast] at all
    show _ = ind (D (parities s.m (C.detectors ++ C.observables.dropLast) % _) ≠
      parities s.m (C.detectors ++ C.observables.dropLast) / _ + _ * parities s.m (C.observables.drop _))
    rw [parities_append, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt lt, Nat.zero_add, ← all]
    by_cases h : D (parities s.m C.detectors) = parities s.m C.observables
    · rw [if_pos h, ind_false (not_not_intro h)]
    · rw [if_neg h, ind_true h]
  show outcome C.den _ C.ops .none = outcome C.den _ C.ops .none
  rw [same]

/-! ## Tables -/

/-- The decoder that looks up each observable in a table of its own. -/
def lookAll (sel : List Nat) : List Nat → Nat → Nat
  | [], _ => 0
  | T :: Ts, s => look sel T s + 2 * lookAll sel Ts s

/-- Bits of the answer. -/
theorem testBit_lookAll (sel Ts : List Nat) (s i : Nat) :
    (lookAll sel Ts s).testBit i = Ts[i]?.any (Nat.testBit · (select sel s)) := by
  induction Ts generalizing i with
  | nil => exact Nat.zero_testBit i
  | cons T Ts ih =>
    show (T >>> select sel s % 2 + 2 * lookAll sel Ts s).testBit i = _
    cases i with
    | zero => simp [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
    | succ i =>
      rw [Nat.testBit_succ, show (T >>> select sel s % 2 + 2 * lookAll sel Ts s) / 2 = lookAll sel Ts s by omega, ih]
      rfl

/-- The table with `A` where bit `k` of the index is zero, and `B` where it is one. -/
def join (k A B : Nat) : Nat := Nat.lor A (Nat.shiftLeft B (Nat.pow 2 k))

private theorem testBit_join {k A B : Nat} (hA : A < 2 ^ 2 ^ k) (hB : B < 2 ^ 2 ^ k) :
    join k A B < 2 ^ 2 ^ (k + 1) ∧ ∀ x < 2 ^ (k + 1),
      (join k A B).testBit x = if x.testBit k then B.testBit (x % 2 ^ k) else A.testBit (x % 2 ^ k) := by
  have cat : join k A B = 2 ^ 2 ^ k * B + A := by
    show A ||| B <<< 2 ^ k = _
    rw [Nat.two_pow_add_eq_or_of_lt hA, Nat.or_comm, Nat.shiftLeft_eq, Nat.mul_comm]
  have two : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ, Nat.mul_two]
  rw [cat]
  refine ⟨?_, fun x hx => ?_⟩
  · have := Nat.mul_le_mul_left (2 ^ 2 ^ k) (Nat.succ_le_of_lt hB)
    rw [Nat.mul_succ] at this
    rw [two, Nat.pow_add]
    omega
  · rw [Nat.testBit_two_pow_mul_add _ hA]
    rcases Nat.lt_or_ge x (2 ^ k) with h | h
    · rw [if_pos h, Nat.testBit_lt_two_pow h, Nat.mod_eq_of_lt h]; rfl
    · have bit : x.testBit k = true := by
        rw [Nat.testBit_eq_decide_div_mod_eq, show x / 2 ^ k = 1 from Nat.div_eq_of_lt_le (by omega) (by omega)]
        rfl
      rw [if_neg (Nat.not_lt.2 h), bit, Nat.mod_eq_sub_mod h, Nat.mod_eq_of_lt (by omega)]; rfl

/-- The table `T` for `n` bits as a table for `n + j` bits. -/
def widen (n T : Nat) : Nat → Nat
  | 0 => T
  | j + 1 => join (Nat.add n j) (widen n T j) (widen n T j)

private theorem testBit_widen {n T : Nat} (hT : T < 2 ^ 2 ^ n) (j : Nat) :
    widen n T j < 2 ^ 2 ^ (n + j) ∧ ∀ x < 2 ^ (n + j), (widen n T j).testBit x = T.testBit (x % 2 ^ n) := by
  induction j with
  | zero => exact ⟨hT, fun x hx => by rw [Nat.mod_eq_of_lt (show x < 2 ^ n from hx)]; rfl⟩
  | succ j ih =>
    obtain ⟨lt, bits⟩ := testBit_join ih.1 ih.1
    refine ⟨lt, fun x hx => (bits x hx).trans ?_⟩
    rw [ite_self, ih.2 _ (Nat.mod_lt _ (Nat.two_pow_pos _)), Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (Nat.le_add_right n j))]

/-- All bits below `2^k`, except those of `A`. -/
def other (k A : Nat) : Nat := Nat.sub (Nat.sub (Nat.pow 2 (Nat.pow 2 k)) 1) A

/-- `other k A` has exactly the marks below `2^k` that `A` does not have. -/
theorem testBit_other {k A : Nat} (hA : A < 2 ^ 2 ^ k) :
    other k A < 2 ^ 2 ^ k ∧ ∀ x < 2 ^ k, (other k A).testBit x = !A.testBit x := by
  refine ⟨show 2 ^ 2 ^ k - 1 - A < _ by omega, fun x hx => ?_⟩
  show (2 ^ 2 ^ k - 1 - A).testBit x = _
  rw [Nat.sub_sub, Nat.add_comm, Nat.testBit_two_pow_sub_succ hA, decide_eq_true hx, Bool.true_and]

/-- `M` marks indices with `n + j` bits on which some table before was wrong.  Add the tables for the next bits. -/
def wrongs (n : Nat) : List Nat → Nat → Nat → Nat
  | [], _, M => M
  | T :: Ts, j, M => wrongs n Ts (Nat.add j 1)
      (join (Nat.add n j) (Nat.lor M (widen n T j)) (Nat.lor M (other (Nat.add n j) (widen n T j))))

private theorem testBit_wrongs {n : Nat} {Ts : List Nat} (hT : ∀ T ∈ Ts, T < 2 ^ 2 ^ n) {j M : Nat}
    (hM : M < 2 ^ 2 ^ (n + j)) : wrongs n Ts j M < 2 ^ 2 ^ (n + j + Ts.length) ∧ ∀ x < 2 ^ (n + j + Ts.length),
      ((wrongs n Ts j M).testBit x = true ↔ M.testBit (x % 2 ^ (n + j)) = true ∨
        ∃ i T, Ts[i]? = some T ∧ T.testBit (x % 2 ^ n) ≠ x.testBit (n + j + i)) := by
  induction Ts generalizing j M with
  | nil => exact ⟨hM, fun x hx => by rw [Nat.mod_eq_of_lt (show x < 2 ^ (n + j) from hx)]; simp [wrongs]⟩
  | cons T Ts ih =>
    rw [List.forall_mem_cons] at hT
    obtain ⟨wide, copy⟩ := testBit_widen hT.1 j
    obtain ⟨rest, flip⟩ := testBit_other wide
    obtain ⟨lt, bits⟩ := testBit_join (Nat.or_lt_two_pow hM wide) (Nat.or_lt_two_pow hM rest)
    obtain ⟨lt', bits'⟩ := ih hT.2 (j := j + 1) lt
    have len : n + (j + 1) + Ts.length = n + j + (T :: Ts).length := by rw [List.length_cons]; omega
    rw [len] at lt' bits'
    refine ⟨lt', fun x hx => (bits' x hx).trans ?_⟩
    have low := Nat.mod_lt x (Nat.two_pow_pos (n + j))
    have nest : x % 2 ^ (n + j) % 2 ^ n = x % 2 ^ n := Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (Nat.le_add_right n j))
    have nest' : x % 2 ^ (n + (j + 1)) % 2 ^ (n + j) = x % 2 ^ (n + j) :=
      Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (by omega))
    have top : (x % 2 ^ (n + (j + 1))).testBit (n + j) = x.testBit (n + j) := by
      rw [Nat.testBit_mod_two_pow, decide_eq_true (by omega), Bool.true_and]
    have first : (join (n + j) (M ||| widen n T j) (M ||| other (n + j) (widen n T j))).testBit (x % 2 ^ (n + (j + 1)))
        = true ↔ M.testBit (x % 2 ^ (n + j)) = true ∨ T.testBit (x % 2 ^ n) ≠ x.testBit (n + j) := by
      have value := bits (x % 2 ^ (n + (j + 1))) (Nat.mod_lt _ (Nat.two_pow_pos _))
      rw [value, top, nest', Nat.testBit_or, Nat.testBit_or, flip _ low, copy _ low, nest]
      cases x.testBit (n + j) <;> cases M.testBit (x % 2 ^ (n + j)) <;> cases T.testBit (x % 2 ^ n) <;> simp
    refine (or_congr_left first).trans ?_
    constructor
    · rintro ((h | h) | ⟨i, T', hi, h⟩)
      · exact .inl h
      · exact .inr ⟨0, T, rfl, h⟩
      · exact .inr ⟨i + 1, T', by simpa using hi, by rwa [show n + j + (i + 1) = n + (j + 1) + i by omega]⟩
    · rintro (h | ⟨i, T', hi, h⟩)
      · exact .inl (.inl h)
      · cases i with
        | zero => cases hi; exact .inl (.inr h)
        | succ i => exact .inr ⟨i, T', by simpa using hi, by rwa [show n + (j + 1) + i = n + j + (i + 1) by omega]⟩

/-! ## The view of the folded circuit -/

/-- The detectors to look at in the folded circuit: those of the decoder, then `m` observables, numbered from `c` on. -/
def foldSel (sel : List Nat) (c m : Nat) : List Nat := sel ++ (List.range m).map (Nat.add c)

private theorem foldSel_low {sel : List Nat} {c m j : Nat} (h : j < sel.length) : (foldSel sel c m)[j]? = sel[j]? :=
  List.getElem?_append_left h

private theorem foldSel_high {sel : List Nat} {c m i : Nat} :
    (foldSel sel c m)[sel.length + i]? = if i < m then some (c + i) else none := by
  rw [foldSel, List.getElem?_append_right (Nat.le_add_right ..), Nat.add_sub_cancel_left, List.getElem?_map]
  by_cases h : i < m
  · rw [if_pos h, List.getElem?_range h]; rfl
  · rw [if_neg h, List.getElem?_eq_none (by simpa using h)]; rfl

private theorem foldSel_length (sel : List Nat) (c m : Nat) : (foldSel sel c m).length = sel.length + m := by
  simp [foldSel]

/-- What the folded circuit shows: the syndrome as the decoder sees it, and all observables. -/
private theorem seen_fold {sel : List Nat} {c m : Nat} (hc : ∀ d ∈ sel, d < c) {s l : Nat} (hs : s < 2 ^ (c + m)) :
    seen (foldSel sel c m) s l < 2 ^ (sel.length + (m + 1)) ∧
      seen (foldSel sel c m) s l % 2 ^ sel.length = select sel (s % 2 ^ c) ∧
      ∀ i ≤ m, (seen (foldSel sel c m) s l).testBit (sel.length + i) = (s / 2 ^ c + 2 ^ m * l).testBit i := by
  have quot : s / 2 ^ c < 2 ^ m := Nat.div_lt_of_lt_mul (by rwa [← Nat.pow_add])
  refine ⟨?_, ?_, fun i hi => ?_⟩
  · refine Nat.lt_pow_two_of_testBit _ fun j hj => ?_
    rw [testBit_seen, testBit_select, foldSel_length, List.getElem?_eq_none (by rw [foldSel_length]; omega)]
    simp; omega
  · refine Nat.eq_of_testBit_eq fun j => ?_
    rw [Nat.testBit_mod_two_pow, testBit_seen, testBit_select, testBit_select, foldSel_length]
    by_cases h : j < sel.length
    · have hd := hc _ (List.getElem_mem h)
      rw [foldSel_low h, List.getElem?_eq_getElem h, decide_eq_true h, decide_eq_false (by omega)]
      simp [Nat.testBit_mod_two_pow, hd]
    · rw [decide_eq_false h, List.getElem?_eq_none (Nat.le_of_not_lt h)]; rfl
  · rw [testBit_seen, testBit_select, foldSel_length, foldSel_high, Nat.add_comm (s / _), Nat.testBit_two_pow_mul_add _ quot]
    by_cases h : i < m
    · rw [if_pos h, if_pos h, decide_eq_false (by omega), Nat.testBit_div_two_pow]
      simp [Nat.add_comm]
    · obtain rfl : i = m := Nat.le_antisymm hi (Nat.le_of_not_lt h)
      rw [if_neg h, if_neg h, decide_eq_true rfl, Nat.sub_self]; rfl

/-- `wrongs` marks exactly the views in which a decoder given by tables errs. -/
private theorem wrongs_signs {sel Ts : List Nat} {c m : Nat} (hm : Ts.length = m + 1) (hc : ∀ d ∈ sel, d < c)
    (hT : ∀ T ∈ Ts, T < 2 ^ 2 ^ sel.length) :
    Signs (foldSel sel c m) (fun s l => s < 2 ^ (c + m) ∧ l < 2)
      (fun s l => lookAll sel Ts (s % 2 ^ c) ≠ s / 2 ^ c + 2 ^ m * l)
      (wrongs sel.length Ts 0 0) (other (sel.length + (m + 1)) (wrongs sel.length Ts 0 0)) := by
  obtain ⟨lt, bits⟩ := testBit_wrongs hT (j := 0) (M := 0) (Nat.two_pow_pos _)
  rw [Nat.add_zero, hm] at lt bits
  obtain ⟨lt', flip⟩ := testBit_other lt
  have main (s l : Nat) (hs : s < 2 ^ (c + m) ∧ l < 2) :
      (wrongs sel.length Ts 0 0).testBit (seen (foldSel sel c m) s l) = true ↔
        lookAll sel Ts (s % 2 ^ c) ≠ s / 2 ^ c + 2 ^ m * l := by
    obtain ⟨small, low, high⟩ := seen_fold hc hs.1
    rw [bits _ small, Nat.zero_testBit, low]
    simp only [Bool.false_eq_true, false_or]
    constructor
    · rintro ⟨i, T, hi, h⟩ e
      have hi' : i ≤ m := Nat.le_of_lt_succ (show i < m + 1 from hm ▸ (List.getElem?_eq_some_iff.1 hi).1)
      refine h ?_
      rw [high i hi', ← e, testBit_lookAll, hi]; rfl
    · intro h
      refine Classical.byContradiction fun none => h (Nat.eq_of_testBit_eq fun i => ?_)
      rw [testBit_lookAll]
      cases hi : Ts[i]? with
      | some T =>
        have hi' : i ≤ m := Nat.le_of_lt_succ (show i < m + 1 from hm ▸ (List.getElem?_eq_some_iff.1 hi).1)
        rw [← high i hi']
        exact Classical.byContradiction fun ne => none ⟨i, T, hi, ne⟩
      | none =>
        have quot : s / 2 ^ c < 2 ^ m := Nat.div_lt_of_lt_mul (by rw [← Nat.pow_add]; exact hs.1)
        have hi' := List.getElem?_eq_none_iff.1 hi
        rw [hm] at hi'
        have top : s / 2 ^ c + 2 ^ m * l < 2 ^ (m + 1) := by
          have := Nat.mul_le_mul_left (2 ^ m) (Nat.le_of_lt_succ hs.2)
          rw [Nat.pow_succ]; omega
        exact (Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le top (Nat.pow_le_pow_right Nat.two_pos hi'))).symm
  refine ⟨?_, ?_, fun s l hs h => (main s l hs).1 h, fun s l hs h => ?_⟩
  · rw [foldSel_length]; exact lt
  · rw [foldSel_length]; exact lt'
  · rw [flip _ (seen_fold hc hs.1).1, Bool.not_eq_true'] at h
    exact fun wrong => by rw [(main s l hs).2 wrong] at h; cases h

/-- The tables `Ts` fit the circuit and the layout. -/
def tablesOk (C : Circuit) (L : Layout) (sel Ts : List Nat) : Bool :=
  let m := Nat.sub Ts.length 1
  let c := C.detectors.length
  Nat.beq C.observables.length (Nat.add m 1) && Nat.beq Ts.length (Nat.add m 1) && L.sel == foldSel sel c m
    && sel.all (Nat.blt · c) && Ts.all fun T => Nat.blt T (Nat.pow 2 (Nat.pow 2 sel.length))

/-- **One decoder for several observables**, given by its tables. -/
theorem Small.tables {C : Circuit} {L : Layout} {P : Nat} (h : Small C.fold.expect C.fold.Occurs L P) {sel Ts : List Nat}
    {a b ten : Nat} (hT : tablesOk C L sel Ts = true)
    (hr : boundsOk L P (wrongs sel.length Ts 0 0) (other L.sel.length.succ (wrongs sel.length Ts 0 0)) a b ten = true) :
    (a : Rat) / ten ≤ C.ler (lookAll sel Ts) ∧ C.ler (lookAll sel Ts) ≤ (b : Rat) / ten := by
  simp only [tablesOk, Bool.and_eq_true, Nat.beq_eq, beq_iff_eq, List.all_eq_true, Nat.blt_eq] at hT
  obtain ⟨⟨⟨⟨hC, hm⟩, hs⟩, hc⟩, hT⟩ := hT
  generalize Nat.sub Ts.length 1 = m at *
  have signs := wrongs_signs hm hc hT
  have len : C.fold.detectors.length = C.detectors.length + m := by
    show (C.detectors ++ C.observables.dropLast).length = _
    rw [List.length_append, List.length_dropLast, hC]; rfl
  have occurs : C.fold.Occurs = fun s l => s < 2 ^ (C.detectors.length + m) ∧ l < 2 := by
    funext s l; rw [Circuit.Occurs, len]
  rw [ler_fold, hC]
  rw [hs, foldSel_length] at hr
  refine h.event (F := wrongs sel.length Ts 0 0) ?_ hr
  rw [hs, occurs]
  exact signs

/-! ## No decoder does better -/

private theorem tot_add (a b : Nat) (f : Nat → Nat) : tot (a + b) f = tot a f + tot b fun y => f (a + y) := by
  induction b with
  | zero => rfl
  | succ b ih => show f (a + b) + tot (a + b) f = tot a f + (f (a + b) + _); rw [ih]; omega

private theorem tot_plus (n : Nat) (f g : Nat → Nat) : (tot n fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tot, ih]; omega

/-- A sum over blocks of length `N`, taken across the blocks first. -/
private theorem tot_blocks (N M : Nat) (f : Nat → Nat) : tot (N * M) f = tot N fun y => tot M fun l => f (N * l + y) := by
  induction M with
  | zero =>
    show tot 0 f = _
    induction N with
    | zero => rfl
    | succ N ih => simp only [tot] at ih ⊢; rw [← ih]
  | succ M ih => rw [Nat.mul_succ, tot_add, ih, Nat.add_comm, ← tot_plus]; rfl

/-- A sum without one of its terms. -/
private theorem tot_except {M a : Nat} (h : a < M) (f : Nat → Nat) : tot M f = (tot M fun l => if a ≠ l then f l else 0) + f a := by
  induction M with
  | zero => omega
  | succ M ih =>
    simp only [tot]
    rcases Nat.lt_or_ge a M with lt | ge
    · rw [ih lt, if_pos (by omega)]; omega
    · obtain rfl : a = M := by omega
      rw [if_neg (by simp), tot_congr' (g := f) fun i hi => if_pos (by omega)]
      omega

/-- Add up `2^j` blocks of `2^n` lanes. -/
def gather (k n : Nat) : Nat → Nat → Nat
  | 0, P => P
  | j + 1, P =>
    gather k n j (Nat.add (Nat.mod P (Nat.pow 2 (Nat.mul k (Nat.pow 2 (Nat.add n j)))))
      (Nat.shiftRight P (Nat.mul k (Nat.pow 2 (Nat.add n j)))))

private theorem lane_gather {k n c : Nat} (hk : 0 < k) {j P : Nat} (hP : P < 2 ^ (k * 2 ^ (n + j)))
    (hc : ∀ x, lane k P x ≤ c) (room : c * 2 ^ j < 2 ^ k) :
    ∀ y < 2 ^ n, lane k (gather k n j P) y = tot (2 ^ j) fun l => lane k P (2 ^ n * l + y) := by
  induction j generalizing P c with
  | zero => intro y _; show lane k P y = lane k P (2 ^ n * 0 + y) + 0; simp
  | succ j ih =>
    intro y hy
    have two : 2 ^ (n + (j + 1)) = 2 ^ (n + j) + 2 ^ (n + j) := by rw [← Nat.add_assoc, Nat.pow_succ, Nat.mul_two]
    have two' : 2 ^ (j + 1) = 2 ^ j + 2 ^ j := by rw [Nat.pow_succ, Nat.mul_two]
    rw [two'] at room
    have one := Nat.two_pow_pos j
    have twice : c + c < 2 ^ k := by
      have := Nat.mul_le_mul_left c (show 2 ≤ 2 ^ j + 2 ^ j by omega)
      omega
    have fit (x : Nat) : lane k (P % 2 ^ (k * 2 ^ (n + j))) x + lane k (P >>> (k * 2 ^ (n + j))) x < 2 ^ k := by
      rw [lane_mod, lane_shiftRight]
      have := hc x; have := hc (x + 2 ^ (n + j))
      split <;> omega
    have both (x : Nat) : lane k (P % 2 ^ (k * 2 ^ (n + j)) + P >>> (k * 2 ^ (n + j))) x =
        if x < 2 ^ (n + j) then lane k P x + lane k P (x + 2 ^ (n + j)) else 0 := by
      rw [lane_add fit, lane_mod, lane_shiftRight]
      by_cases h : x < 2 ^ (n + j)
      · rw [if_pos h, if_pos h]
      · rw [if_neg h, if_neg h, lane_eq_zero hP (by omega)]
    have less : P % 2 ^ (k * 2 ^ (n + j)) + P >>> (k * 2 ^ (n + j)) < 2 ^ (k * 2 ^ (n + j)) := by
      refine Vec.lt_of_lanes hk fun x hx => ?_
      rw [both, if_neg (Nat.not_lt.2 hx)]
    refine (ih (c := c + c) less (fun x => ?_) (by rw [Nat.add_mul, ← Nat.mul_add]; exact room) y hy).trans ?_
    · rw [both]; have := hc x; have := hc (x + 2 ^ (n + j)); split <;> omega
    · rw [two', tot_add, ← tot_plus]
      refine tot_congr' fun l hl => ?_
      have inside : 2 ^ n * l + y < 2 ^ (n + j) := by
        have := Nat.mul_le_mul_left (2 ^ n) (Nat.succ_le_of_lt hl)
        rw [Nat.mul_succ] at this
        rw [Nat.pow_add]; omega
      rw [both, if_pos inside]
      congr 2
      rw [Nat.mul_add, ← Nat.pow_add]; omega

/-- For each of the `2^j` answers, `Q` and the lanes of the answer together are at most the sum over all answers. -/
def floorsOk (L : Layout) (n j P Q : Nat) : Bool :=
  let N := Nat.pow 2 n
  let H := rep L.k (Nat.pow 2 (Nat.sub L.k 1)) n
  let S := gather L.k n j P
  Nat.beq L.n.succ (Nat.add n j) && Nat.blt (Nat.add L.s (Nat.add j 1)) L.k && Nat.blt Q (Nat.pow 2 (Nat.mul L.k N))
    && lanesLe L.k N H Q S && (List.range (Nat.pow 2 j)).all fun a =>
      lanesLe L.k N H (Nat.add Q (Nat.mod (Nat.shiftRight P (Nat.mul L.k (Nat.mul N a))) (Nat.pow 2 (Nat.mul L.k N)))) S

/-- `Q` is a lower bound for the lanes of all answers but one. -/
private theorem floorsOk_lanes {L : Layout} (hk : 0 < L.k) {n j P Q : Nat} (hP : P < 2 ^ (L.k * 2 ^ (L.n + 1)))
    (hc : ∀ x, lane L.k P x ≤ 2 ^ L.s) (h : floorsOk L n j P Q = true) :
    L.n + 1 = n + j ∧ Q < 2 ^ (L.k * 2 ^ n) ∧ ∀ y < 2 ^ n, ∀ a,
      lane L.k Q y ≤ tot (2 ^ j) fun l => if a ≠ l then lane L.k P (2 ^ n * l + y) else 0 := by
  simp only [floorsOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, List.all_eq_true, List.mem_range, rep_eq] at h
  obtain ⟨⟨⟨⟨len, room⟩, hQ⟩, below⟩, each⟩ := h
  have len : L.n + 1 = n + j := len
  have room : L.s + (j + 1) < L.k := room
  have fits : 2 ^ L.s * 2 ^ j + 2 ^ L.s * 2 ^ j < 2 ^ L.k := by
    rw [← Nat.mul_two, Nat.mul_assoc, ← Nat.pow_succ, ← Nat.pow_add]
    exact Nat.pow_lt_pow_right (by decide) room
  have sums := lane_gather hk (len ▸ hP) hc (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) fits)
  have most (y : Nat) (hy : y < 2 ^ n) : lane L.k (gather L.k n j P) y ≤ 2 ^ L.s * 2 ^ j := by
    rw [sums y hy, Nat.mul_comm]; exact tot_le_mul fun _ _ => hc _
  have low := lanesLe_sound hk below
  refine ⟨len, hQ, fun y hy a => ?_⟩
  by_cases ha : a < 2 ^ j
  · have sum (x : Nat) : lane L.k Q x + lane L.k (P >>> (L.k * (2 ^ n * a)) % 2 ^ (L.k * 2 ^ n)) x < 2 ^ L.k := by
      rw [lane_mod, lane_shiftRight]
      by_cases hx : x < 2 ^ n
      · rw [if_pos hx]
        have := low x hx; have := most x hx; have := hc (x + 2 ^ n * a)
        have := Nat.mul_le_mul_left (2 ^ L.s) (Nat.two_pow_pos j)
        omega
      · rw [if_neg hx, lane_eq_zero hQ (Nat.le_of_not_lt hx)]
        exact Nat.two_pow_pos _
    have le : lane L.k (Q + P >>> (L.k * (2 ^ n * a)) % 2 ^ (L.k * 2 ^ n)) y ≤ lane L.k (gather L.k n j P) y :=
      lanesLe_sound hk (each a ha) y hy
    rw [lane_add sum, lane_mod, if_pos hy, lane_shiftRight, sums y hy, tot_except ha, Nat.add_comm y] at le
    exact Nat.le_of_add_le_add_right le
  · have := low y hy
    rw [sums y hy] at this
    rwa [tot_congr' (g := fun l => lane L.k P (2 ^ n * l + y)) fun l hl => if_pos (by omega)]

/-- The layout looks at the detectors `sel` and at all `m + 1` observables. -/
def selOk (C : Circuit) (L : Layout) (sel : List Nat) (m : Nat) : Bool :=
  Nat.beq C.observables.length (Nat.add m 1) && L.sel == foldSel sel C.detectors.length m
    && sel.all (Nat.blt · C.detectors.length)

/-- **Every decoder** for several observables that looks at the detectors `sel` only. -/
theorem Small.floors {C : Circuit} {L : Layout} {P Q : Nat} (h : Small C.fold.expect C.fold.Occurs L P) {sel : List Nat}
    {m a ten : Nat} (hs : selOk C L sel m = true) (hQ : floorsOk L sel.length (m + 1) P Q = true)
    (hr : floorAt L Q a ten = true) {D : Nat → Nat} (hD : ∀ s s', select sel s = select sel s' → D s = D s') :
    (a : Rat) / ten ≤ C.ler D := by
  simp only [selOk, Bool.and_eq_true, Nat.beq_eq, beq_iff_eq, List.all_eq_true, Nat.blt_eq] at hs
  obtain ⟨⟨hC, hs⟩, hc⟩ := hs
  have hk : 0 < L.k := Nat.zero_lt_of_lt (layoutOk_sound h.layout).1
  obtain ⟨len, hQ, low⟩ := floorsOk_lanes hk h.covers.1 h.covers.2.1 hQ
  obtain ⟨A, hA⟩ : ∃ A : Nat → Nat, ∀ s, D s = A (select sel s) :=
    ⟨fun y => D (Classical.epsilon fun s => select sel s = y), fun s =>
      hD _ _ (Classical.epsilon_spec (p := fun s' => select sel s' = select sel s) ⟨s, rfl⟩).symm⟩
  let g (x : Nat) : Nat := if A (x % 2 ^ sel.length) ≠ x / 2 ^ sel.length then lane L.k P x else 0
  have count : C.fold.detectors.length = C.detectors.length + m := by
    show (C.detectors ++ C.observables.dropLast).length = _
    rw [List.length_append, List.length_dropLast, hC]; rfl
  have event := h.covers.le_event h.trial (B := fun x => A (x % 2 ^ sel.length) ≠ x / 2 ^ sel.length)
    (A := fun s l => D (s % 2 ^ C.detectors.length) ≠ s / 2 ^ C.detectors.length + 2 ^ m * l) fun s l occ => by
      have occ : s < 2 ^ (C.detectors.length + m) ∧ l < 2 := count ▸ occ
      obtain ⟨small, view, high⟩ := seen_fold hc occ.1 (l := l)
      rw [hs, view, ← hA]
      have quot : s / 2 ^ C.detectors.length < 2 ^ m := Nat.div_lt_of_lt_mul (by rw [← Nat.pow_add]; exact occ.1)
      have top : s / 2 ^ C.detectors.length + 2 ^ m * l < 2 ^ (m + 1) := by
        have := Nat.mul_le_mul_left (2 ^ m) (Nat.le_of_lt_succ occ.2)
        rw [Nat.pow_succ]; omega
      have : seen (foldSel sel C.detectors.length m) s l / 2 ^ sel.length =
          s / 2 ^ C.detectors.length + 2 ^ m * l := by
        refine Nat.eq_of_testBit_eq fun i => ?_
        rw [Nat.testBit_div_two_pow]
        by_cases hi : i ≤ m
        · rw [Nat.add_comm i]; exact high i hi
        · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right Nat.two_pos (by omega))),
            Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le top (Nat.pow_le_pow_right Nat.two_pos (by omega)))]
      rw [this]; exact id
  have sum : rsum (List.range (2 ^ (L.n + 1))) (fun x => (lane L.k P x : Rat) / 2 ^ L.s *
      ind (A (x % 2 ^ sel.length) ≠ x / 2 ^ sel.length)) = (tot (2 ^ (L.n + 1)) g : Nat) / 2 ^ L.s := by
    rw [← rsum_tot, Rat.div_def, Rat.mul_comm, ← rsum_mul]
    refine rsum_congr fun x _ => ?_
    show _ = _ * ((if A (x % 2 ^ sel.length) ≠ x / 2 ^ sel.length then lane L.k P x else 0 : Nat) : Rat)
    by_cases hx : A (x % 2 ^ sel.length) ≠ x / 2 ^ sel.length
    · rw [ind_true hx, if_pos hx, Rat.mul_one, Rat.div_def, Rat.mul_comm]
    · rw [ind_false hx, if_neg hx, Rat.mul_zero, Rat.natCast_ofNat, Rat.mul_zero]
  have total : Vec.total L.k Q ≤ tot (2 ^ (L.n + 1)) g := by
    refine Nat.le_trans (Vec.total_le hQ) ?_
    rw [len, Nat.pow_add, tot_blocks]
    refine tot_mono fun y hy => Nat.le_trans (low y hy (A y)) (Nat.le_of_eq (tot_congr' fun l _ => ?_))
    show _ = if A ((2 ^ sel.length * l + y) % 2 ^ sel.length) ≠ (2 ^ sel.length * l + y) / 2 ^ sel.length then _ else 0
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hy, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt hy, Nat.add_zero]
  rw [ler_fold, hC]
  rw [sum] at event
  exact Rat.le_trans (floorAt_sound hr) (Rat.le_trans (scale_le total L.s) event)

/-- **Every decoder at all**, if there are no other detectors. -/
theorem Small.anyone {C : Circuit} {L : Layout} {P Q : Nat} (h : Small C.fold.expect C.fold.Occurs L P) {sel : List Nat}
    {m a ten : Nat} (hs : selOk C L sel m = true) (hQ : floorsOk L sel.length (m + 1) P Q = true)
    (hr : floorAt L Q a ten = true) (all : seesAll { L with sel } C.detectors.length = true) (D : Nat → Nat) :
    (a : Rat) / ten ≤ C.ler D := by
  have all : (2 ^ C.detectors.length - 1) &&& scope sel = 2 ^ C.detectors.length - 1 := Nat.eq_of_beq_eq_true all
  let D' (s : Nat) : Nat := D (s &&& (2 ^ C.detectors.length - 1))
  have same : C.ler D = C.ler D' := by
    show outcome C.den _ C.ops .none = outcome C.den _ C.ops .none
    congr 1; funext s
    show _ = if D (parities s.m C.detectors &&& (2 ^ C.detectors.length - 1)) = _ then _ else _
    rw [Nat.and_two_pow_sub_one_of_lt_two_pow (parities_lt s.m C.detectors)]
  rw [same]
  refine h.floors hs hQ hr fun s s' e => congrArg D ?_
  have inside (t : Nat) : (t &&& (2 ^ C.detectors.length - 1)) &&& scope sel = t &&& (2 ^ C.detectors.length - 1) := by
    rw [Nat.and_assoc, all]
  refine select_inj (sel := sel) (inside s) (inside s') ?_
  have cut (t : Nat) : select sel (t &&& (2 ^ C.detectors.length - 1)) =
      select sel t &&& select sel (2 ^ C.detectors.length - 1) := by
    refine Nat.eq_of_testBit_eq fun j => ?_
    rw [Nat.testBit_and, testBit_select, testBit_select, testBit_select]
    cases sel[j]? <;> simp [Bool.and_comm]
  rw [cut, cut, e]

end Exact
end LerProof
