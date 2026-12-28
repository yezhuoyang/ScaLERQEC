import LerProof.Allowed
/-!
# Answers that are right after every run with few faults

A decoder that corrects `t` faults has to answer correctly after every run with at most `t` faults.  Which answers does this
demand allow?  A backward pass as in `Joint` finds out what the faults that are still to come can change in the view of the
decoder.  No probabilities are needed: the bit `2^n * j + x` of the table `K` says whether some run with `j` faults changes
the view by `x`.  Each noisy operation adds copies of the table that are shifted by the effects of its faults, as the runs
with one more fault.

In the end, a view that at most `t` faults can cause forbids the answer that would be wrong for it.  If some syndrome has no
answer left, then no decoder corrects `t` faults.
-/
namespace LerProof
open DecoderProof
namespace Exact
open Sweep

/-! ## The checker -/

/-- Add `e` to a list without repetitions. -/
def enlist (e : Nat) : List Nat → List Nat
  | [] => [e]
  | a :: l => cond (Nat.beq a e) (a :: l) (a :: enlist e l)

/-- The effects of the faults that are possible. -/
def possible (W : Sweep) (X Z : Nat) : List Fault → List Nat
  | [] => []
  | a :: l => cond (Nat.ble 1 a.p) (enlist (W.effect X Z a) (possible W X Z l)) (possible W X Z l)

/-- The union of the copies of `K` that are shifted by one of the effects.  Views have `n` bits, and `m` more bits count the
faults. -/
def copies (n m K : Nat) : List Nat → Nat
  | [] => 0
  | e :: es => Nat.lor (Vec.perm 1 (Nat.add n m) (bitsBelow e n) K) (copies n m K es)

/-- Add the runs in which the operation with these effects causes one more fault. -/
def onceMore (n m K : Nat) (es : List Nat) : Nat :=
  Nat.lor K (Nat.mod (Nat.shiftLeft (copies n m K es) (Nat.pow 2 n)) (Nat.pow 2 (Nat.pow 2 (Nat.add n m))))

/-- One operation, backwards. -/
noncomputable def fewBack (W : Sweep) (m : Nat) (op : Op) (X Z K : Nat) (k : Nat → Nat → Nat → Bool) : Bool :=
  match op with
  | .noise l =>
    let Q := onceMore W.K m K (possible W X Z l)
    cond (Nat.ble 0 Q) (k X Z Q) false
  | op => W.back 1 op X Z [] 0 fun X Z _ _ => k X Z K

/-- All operations, from the last to the first. -/
noncomputable def fewAll (W : Sweep) (m : Nat) (ops : List Op) :
    Nat → Nat → Nat → (Nat → Nat → Nat → Bool) → Bool :=
  List.rec (fun X Z K k => k X Z K) (fun op _ ih X Z K k => ih X Z K fun X Z K => fewBack W m op X Z K k) ops

/-- The runs with at most `t` faults together. -/
def upTo (n K : Nat) : Nat → Nat
  | 0 => Nat.mod K (Nat.pow 2 (Nat.pow 2 n))
  | t + 1 => Nat.lor (upTo n K t)
      (Nat.mod (Nat.shiftRight K (Nat.mul (Nat.pow 2 n) (Nat.succ t))) (Nat.pow 2 (Nat.pow 2 n)))

/-- `U` marks the views that some run with at most `t` faults leads to. -/
noncomputable def fewOk (C : Circuit) (W : Sweep) (m t U : Nat) : Bool :=
  Nat.blt t (Nat.pow 2 m) && fewAll W m C.ops 0 0 1 fun _ _ K => Nat.beq (upTo W.K K t) U

/-- The answers in the table `A` that are right whenever one of the views in `U` occurs.  An answer is wrong for the view
with the other value of the observable. -/
def spared (n A U : Nat) : Nat := Nat.land A (other (n + 1) (Weigh.swap n U))

/-! ## Bits of the tables -/

private theorem mem_enlist {e x : Nat} {l : List Nat} : x ∈ enlist e l ↔ x = e ∨ x ∈ l := by
  induction l with
  | nil => simp [enlist]
  | cons a l ih =>
    rw [enlist, Bool.cond_eq_ite]
    split
    · rename_i h
      obtain rfl := Nat.eq_of_beq_eq_true h
      simp
    · rw [List.mem_cons, List.mem_cons, ih]; exact or_left_comm

private theorem mem_possible {W : Sweep} {X Z e : Nat} {l : List Fault} :
    e ∈ possible W X Z l ↔ ∃ a ∈ l, 0 < a.p ∧ W.effect X Z a = e := by
  induction l with
  | nil => simp [possible]
  | cons a l ih =>
    rw [possible, Bool.cond_eq_ite]
    split
    · rename_i h
      have pos : 0 < a.p := Nat.le_of_ble_eq_true h
      rw [mem_enlist, ih]
      constructor
      · rintro (rfl | ⟨b, hb, fits⟩)
        · exact ⟨a, List.mem_cons_self, pos, rfl⟩
        · exact ⟨b, List.mem_cons_of_mem _ hb, fits⟩
      · rintro ⟨b, hb, fits⟩
        rcases List.mem_cons.1 hb with rfl | hb
        · exact .inl fits.2.symm
        · exact .inr ⟨b, hb, fits⟩
    · rename_i h
      have zero : ¬0 < a.p := fun pos => h (Nat.ble_eq_true_of_le pos)
      rw [ih]
      constructor
      · rintro ⟨b, hb, fits⟩; exact ⟨b, List.mem_cons_of_mem _ hb, fits⟩
      · rintro ⟨b, hb, fits⟩
        rcases List.mem_cons.1 hb with rfl | hb
        · exact absurd fits.1 zero
        · exact ⟨b, hb, fits⟩

/-- Lanes of one bit. -/
private theorem lane_bit (K x : Nat) : lane 1 K x = (K.testBit x).toNat := by
  rw [lane, Nat.one_mul, Nat.pow_one, Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]

/-- One copy. -/
private theorem testBit_perm {n m K e : Nat} (hK : K < 2 ^ 2 ^ (n + m)) (he : e < 2 ^ n) :
    Vec.perm 1 (n + m) (bitsBelow e n) K < 2 ^ 2 ^ (n + m) ∧ ∀ x < 2 ^ (n + m),
      (Vec.perm 1 (n + m) (bitsBelow e n) K).testBit x = K.testBit (x ^^^ e) := by
  obtain ⟨lt, lanes⟩ := Vec.lane_perm (k := 1) (n := n + m) (bs := bitsBelow e n) Nat.one_pos
    (fun b hb => Nat.lt_of_lt_of_le (bitsBelow_lt e hb) (Nat.le_add_right n m)) (by rwa [Nat.one_mul])
  rw [Nat.one_mul] at lt
  refine ⟨lt, fun x hx => ?_⟩
  have := lanes x hx
  rw [lane_bit, lane_bit, mask_bitsBelow, Nat.mod_eq_of_lt he] at this
  revert this
  cases (Vec.perm 1 (n + m) (bitsBelow e n) K).testBit x <;> cases K.testBit (x ^^^ e) <;> simp

/-- All copies. -/
private theorem testBit_copies {n m K : Nat} (hK : K < 2 ^ 2 ^ (n + m)) {es : List Nat} (he : ∀ e ∈ es, e < 2 ^ n) :
    ∀ x < 2 ^ (n + m), (copies n m K es).testBit x = true ↔ ∃ e ∈ es, K.testBit (x ^^^ e) = true := by
  induction es with
  | nil => simp [copies]
  | cons e es ih =>
    rw [List.forall_mem_cons] at he
    intro x hx
    show (Vec.perm 1 (n + m) (bitsBelow e n) K ||| copies n m K es).testBit x = true ↔ _
    rw [Nat.testBit_or, Bool.or_eq_true, (testBit_perm hK he.1).2 x hx, ih he.2 x hx]
    simp only [List.mem_cons, exists_eq_or_imp]

/-- One more fault, or none. -/
private theorem testBit_onceMore {n m K : Nat} (hK : K < 2 ^ 2 ^ (n + m)) {es : List Nat} (he : ∀ e ∈ es, e < 2 ^ n) :
    onceMore n m K es < 2 ^ 2 ^ (n + m) ∧ ∀ j < 2 ^ m, ∀ x < 2 ^ n,
      ((onceMore n m K es).testBit (2 ^ n * j + x) = true ↔ K.testBit (2 ^ n * j + x) = true ∨
        ∃ i, j = i + 1 ∧ ∃ e ∈ es, K.testBit (2 ^ n * i + (x ^^^ e)) = true) := by
  have pos := Nat.two_pow_pos n
  have index {i y : Nat} (hi : i < 2 ^ m) (hy : y < 2 ^ n) : 2 ^ n * i + y < 2 ^ (n + m) := by
    have := Nat.mul_le_mul_left (2 ^ n) (Nat.succ_le_of_lt hi)
    rw [Nat.mul_succ] at this
    rw [Nat.pow_add]; omega
  refine ⟨Nat.or_lt_two_pow hK (Nat.mod_lt _ (Nat.two_pow_pos _)), fun j hj x hx => ?_⟩
  show (K ||| (copies n m K es <<< 2 ^ n) % 2 ^ 2 ^ (n + m)).testBit _ = true ↔ _
  rw [Nat.testBit_or, Bool.or_eq_true, Nat.testBit_mod_two_pow, decide_eq_true (index hj hx), Bool.true_and,
    Nat.testBit_shiftLeft, Bool.and_eq_true, decide_eq_true_eq]
  refine or_congr Iff.rfl ?_
  cases j with
  | zero => exact ⟨fun h => by omega, fun ⟨i, h, _⟩ => by omega⟩
  | succ i =>
    have back : 2 ^ n * (i + 1) + x - 2 ^ n = 2 ^ n * i + x := by rw [Nat.mul_succ]; omega
    have shift (e : Nat) (h : e < 2 ^ n) : (2 ^ n * i + x) ^^^ e = 2 ^ n * i + (x ^^^ e) := by
      rw [Nat.two_pow_add_eq_or_of_lt hx, Nat.two_pow_add_eq_or_of_lt (Nat.xor_lt_two_pow hx h)]
      refine Nat.eq_of_testBit_eq fun b => ?_
      by_cases hb : b < n
      · simp [Nat.testBit_two_pow_mul, Nat.not_le.2 hb]
      · have := Nat.pow_le_pow_right Nat.two_pos (Nat.le_of_not_lt hb)
        simp [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h this), Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx this)]
    rw [back, testBit_copies hK he _ (index (by omega) hx)]
    constructor
    · rintro ⟨_, e, h, bit⟩; exact ⟨i, rfl, e, h, shift e (he e h) ▸ bit⟩
    · rintro ⟨i', same, e, h, bit⟩
      obtain rfl : i = i' := Nat.succ.inj same
      exact ⟨by rw [Nat.mul_succ]; omega, e, h, (shift e (he e h)).symm ▸ bit⟩

/-- The union over the numbers of faults. -/
private theorem testBit_upTo (n K t : Nat) : upTo n K t < 2 ^ 2 ^ n ∧ ∀ x < 2 ^ n,
    ((upTo n K t).testBit x = true ↔ ∃ j ≤ t, K.testBit (2 ^ n * j + x) = true) := by
  induction t with
  | zero =>
    refine ⟨Nat.mod_lt _ (Nat.two_pow_pos _), fun x hx => ?_⟩
    show (K % 2 ^ 2 ^ n).testBit x = true ↔ _
    rw [Nat.testBit_mod_two_pow, decide_eq_true hx, Bool.true_and]
    exact ⟨fun h => ⟨0, Nat.le_refl 0, by simpa using h⟩, fun ⟨j, hj, h⟩ => by
      obtain rfl : j = 0 := by omega
      simpa using h⟩
  | succ t ih =>
    refine ⟨Nat.or_lt_two_pow ih.1 (Nat.mod_lt _ (Nat.two_pow_pos _)), fun x hx => ?_⟩
    show (upTo n K t ||| (K >>> (2 ^ n * (t + 1))) % 2 ^ 2 ^ n).testBit x = true ↔ _
    rw [Nat.testBit_or, Bool.or_eq_true, ih.2 x hx, Nat.testBit_mod_two_pow, decide_eq_true hx, Bool.true_and,
      Nat.testBit_shiftRight]
    constructor
    · rintro (⟨j, hj, h⟩ | h)
      · exact ⟨j, by omega, h⟩
      · exact ⟨t + 1, Nat.le_refl _, h⟩
    · rintro ⟨j, hj, h⟩
      rcases Nat.lt_or_ge t j with lt | ge
      · obtain rfl : j = t + 1 := by omega
        exact .inr h
      · exact .inl ⟨j, ge, h⟩

/-! ## What the pass collects -/

/-- Bit `2^n * j + x` of `K` says whether some run of the operations with `j` faults changes the view `V` by `x`. -/
private structure Few (n m : Nat) (V : PauliFrame → Nat) (ops : List Op) (K : Nat) : Prop where
  lt : K < 2 ^ 2 ^ (n + m)
  iff : ∀ s, ∀ j < 2 ^ m, ∀ x < 2 ^ n, (K.testBit (2 ^ n * j + x) = true ↔
    ∃ s', Runs ops s j s' ∧ V s' = V (finish ops s) ^^^ x)

section
variable {W : Sweep} {n m : Nat} {V : PauliFrame → Nat} {ops : List Op} {X Z K : Nat}

/-- At the end of the circuit there are no more faults. -/
private theorem Few.nil : Few n m V [] 1 := by
  refine ⟨Nat.one_lt_two_pow (Nat.ne_of_gt (Nat.two_pow_pos _)), fun s j _ x _ => ?_⟩
  have pos := Nat.two_pow_pos n
  have bit : (1 : Nat).testBit (2 ^ n * j + x) = true ↔ j = 0 ∧ x = 0 := by
    rw [show (1 : Nat) = 2 ^ 0 from rfl, Nat.testBit_two_pow, decide_eq_true_eq]
    constructor
    · intro h
      have : 2 ^ n * j = 0 := by omega
      exact ⟨(Nat.mul_eq_zero.1 this).resolve_left (by omega), by omega⟩
    · rintro ⟨rfl, rfl⟩; simp
  rw [bit]
  constructor
  · rintro ⟨rfl, rfl⟩; exact ⟨s, .done s, (Nat.xor_zero _).symm⟩
  · rintro ⟨s', run, e⟩
    cases run
    have : V s ^^^ V s = V s ^^^ (V s ^^^ x) := congrArg (V s ^^^ ·) e
    rw [Nat.xor_self, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
    exact ⟨rfl, this.symm⟩

/-- A gate causes no faults. -/
private theorem Few.gate (h : Few n m V ops K) {op : Op} (hop : ∀ l, op ≠ .noise l) : Few n m V (op :: ops) K :=
  ⟨h.lt, fun s j hj x hx => (h.iff (op.spread s) j hj x hx).trans
    ⟨fun ⟨s', run, e⟩ => ⟨s', .step run, e⟩, fun ⟨s', run, e⟩ => by
      cases run with
      | step rest => exact ⟨s', rest, e⟩
      | fault => exact absurd rfl (hop _)⟩⟩

/-- A noisy operation causes one of its faults, or none. -/
private theorem Few.noise (h : Few W.K m V ops K) (hT : Tracks W (fun s => V (finish ops s)) X Z)
    (hV : ∀ s, V s < 2 ^ W.K) (l : List Fault) :
    Few W.K m V (.noise l :: ops) (onceMore W.K m K (possible W X Z l)) := by
  have small (a : Fault) : W.effect X Z a < 2 ^ W.K := by
    have := congrArg (V (finish ops .none) ^^^ ·) (hT.hit .none a)
    simp only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
    exact this ▸ Nat.xor_lt_two_pow (hV _) (hV _)
  obtain ⟨lt, bits⟩ := testBit_onceMore h.lt (es := possible W X Z l) fun e he => by
    obtain ⟨a, _, _, rfl⟩ := mem_possible.1 he; exact small a
  have cancel (u x e : Nat) : u ^^^ e ^^^ (x ^^^ e) = u ^^^ x := by
    rw [Nat.xor_comm x, ← Nat.xor_assoc, Nat.xor_assoc u, Nat.xor_self, Nat.xor_zero]
  refine ⟨lt, fun s j hj x hx => (bits j hj x hx).trans ⟨?_, ?_⟩⟩
  · rintro (bit | ⟨i, rfl, e, he, bit⟩)
    · obtain ⟨s', run, e⟩ := (h.iff s j hj x hx).1 bit
      exact ⟨s', .step run, e⟩
    · obtain ⟨a, listed, pos, rfl⟩ := mem_possible.1 he
      obtain ⟨s', run, e⟩ := (h.iff (s.hit a) i (by omega) _ (Nat.xor_lt_two_pow hx (small a))).1 bit
      exact ⟨s', .fault listed pos run, e.trans ((congrArg (· ^^^ _) (hT.hit s a)).trans (cancel ..))⟩
  · rintro ⟨s', run, e⟩
    cases run with
    | step rest => exact .inl ((h.iff s j hj x hx).2 ⟨s', rest, e⟩)
    | @fault _ _ _ _ i a listed pos rest =>
      refine .inr ⟨i, rfl, _, mem_possible.2 ⟨a, listed, pos, rfl⟩, ?_⟩
      exact (h.iff (s.hit a) i (by omega) _ (Nat.xor_lt_two_pow hx (small a))).2
        ⟨s', rest, e.trans ((cancel ..).symm.trans (congrArg (· ^^^ _) (hT.hit s a)).symm)⟩

/-- The whole pass. -/
private theorem fewAll_sound (hV : ∀ s, V s < 2 ^ W.K) (hT : Tracks W V X Z) (hK : Few W.K m V [] K)
    {k : Nat → Nat → Nat → Bool} (h : fewAll W m ops X Z K k = true) :
    ∃ X' Z' K', Tracks W (fun s => V (finish ops s)) X' Z' ∧ Few W.K m V ops K' ∧ k X' Z' K' = true := by
  induction ops generalizing k with
  | nil => exact ⟨X, Z, K, hT, hK, h⟩
  | cons op ops ih =>
    obtain ⟨X₁, Z₁, K₁, hT₁, hK₁, h⟩ := ih (k := fun X Z K => fewBack W m op X Z K k) h
    by_cases gate : ∀ l, op ≠ .noise l
    · have h : W.back 1 op X₁ Z₁ [] 0 (fun X Z _ _ => k X Z K₁) = true := by
        cases op <;> first | exact h | exact absurd rfl (gate _)
      obtain ⟨X₂, Z₂, hT₂, h⟩ := hT₁.gate gate h
      exact ⟨X₂, Z₂, K₁, hT₂, hK₁.gate gate, h⟩
    · obtain ⟨l, rfl⟩ : ∃ l, op = .noise l := by
        cases op <;> first | exact ⟨_, rfl⟩ | exact absurd (fun l h => nomatch h) gate
      have h : cond (Nat.ble 0 (onceMore W.K m K₁ (possible W X₁ Z₁ l)))
        (k X₁ Z₁ (onceMore W.K m K₁ (possible W X₁ Z₁ l))) false = true := h
      rw [Nat.ble_eq_true_of_le (Nat.zero_le _), cond_true] at h
      exact ⟨X₁, Z₁, _, hT₁, hK₁.noise hT₁ hV l, h⟩

end

/-- Without inverted results, all parities are even. -/
private theorem parities_none (sets : List (List Nat)) : parities PauliFrame.none.m sets = 0 := by
  have even (l : List Nat) : l.foldr (fun i b => PauliFrame.none.m i ^^ b) false = false := by
    induction l with
    | nil => rfl
    | cons i l ih => rw [List.foldr_cons, ih]; rfl
  induction sets with
  | nil => rfl
  | cons l sets ih => rw [parities, even, ih]; rfl

/-- **The views after few faults.**  `U` marks exactly the views that some run with at most `t` faults leads to. -/
theorem fewOk_sound {C : Circuit} {W : Sweep} {L : Layout} {m t U : Nat} (hC : C.properOk = true)
    (hL : layoutOk L = true) (hV : viewsOk C W L = true) (h : fewOk C W m t U = true) :
    U < 2 ^ 2 ^ (L.n + 1) ∧ ∀ x < 2 ^ (L.n + 1),
      (U.testBit x = true ↔ ∃ j ≤ t, ∃ f, Runs C.ops .none j f ∧ sight C L f.m = x) := by
  have hn := (layoutOk_sound hL).2
  obtain ⟨wide, views⟩ := viewsOk_sound (properOk_sound hC).2.1 hn hV
  simp only [fewOk, Bool.and_eq_true, Nat.blt_eq] at h
  obtain ⟨few, h⟩ := h
  have few : t < 2 ^ m := few
  have bound (s : PauliFrame) : sight C L s.m < 2 ^ W.K := by rw [wide, ← hn]; exact Weigh.seen_lt ..
  have zero (m : Nat → Bool) (j : Nat) : sight C L m = sight C L m ^^^ lane W.K 0 j := by simp [lane]
  have start : Tracks W (fun s => sight C L s.m) 0 0 := ⟨fun s => zero s.m, fun s => zero s.m, fun s => views s.m⟩
  obtain ⟨X, Z, K, _, hK, h⟩ := fewAll_sound bound start .nil h
  obtain rfl := Nat.eq_of_beq_eq_true h
  have none : sight C L (finish C.ops .none).m = 0 := by
    rw [finish_none, sight, parities_none, parities_none, seen_zero]
  obtain ⟨lt, bits⟩ := testBit_upTo W.K K t
  rw [← wide]
  refine ⟨lt, fun x hx => (bits x hx).trans (exists_congr fun j => and_congr_right fun hj => ?_)⟩
  refine (hK.iff .none j (by omega) x hx).trans (exists_congr fun f => and_congr_right fun _ => ?_)
  show sight C L f.m = sight C L (finish C.ops .none).m ^^^ x ↔ _
  rw [none, Nat.zero_xor]

/-! ## The allowed answers -/

/-- A view determines the selected detectors and the observable. -/
private theorem seen_inj {sel : List Nat} {s s' l l' : Nat} (h : seen sel s l = seen sel s' l') :
    select sel s = select sel s' ∧ l % 2 = l' % 2 := by
  have lt := select_lt sel s
  have lt' := select_lt sel s'
  have pos := Nat.two_pow_pos sel.length
  rw [seen_eq_add, seen_eq_add] at h
  have rest := congrArg (· % 2 ^ sel.length) h
  have top := congrArg (· / 2 ^ sel.length) h
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt lt, Nat.mod_eq_of_lt lt'] at rest
  simp only [Nat.mul_add_div pos, Nat.div_eq_of_lt lt, Nat.div_eq_of_lt lt', Nat.add_zero] at top
  exact ⟨rest, top⟩

/-- **The answers of a decoder that corrects `t` faults.**  `Q` is a specification that already asks for bits.  Together with
the demand to correct `t` faults it allows an answer unless `U` marks the view with the other value of the observable. -/
theorem Allows.corrects {C : Circuit} {W : Sweep} {L : Layout} {m t U A : Nat} {Q : Spec} (hC : C.properOk = true)
    (hL : layoutOk L = true) (hV : viewsOk C W L = true) (h : fewOk C W m t U = true)
    (all : seesAll L C.detectors.length = true) (hA : Allows L.sel C.Occurs Q A) :
    Allows L.sel C.Occurs (Q.both (Spec.corrects C t)) (spared L.n A U) := by
  have hn := (layoutOk_sound hL).2
  have single := (properOk_sound hC).2.1
  obtain ⟨hU, views⟩ := fewOk_sound hC hL hV h
  have opposite := Weigh.testBit_swap (sel := L.sel) (F := U) (hn ▸ hU)
  rw [hn] at opposite
  obtain ⟨-, flip⟩ := testBit_other opposite.1
  have inside {s : Nat} (hs : s < 2 ^ C.detectors.length) : s &&& scope L.sel = s := by
    have all : (2 ^ C.detectors.length - 1) &&& scope L.sel = 2 ^ C.detectors.length - 1 := Nat.eq_of_beq_eq_true all
    rw [← Nat.and_two_pow_sub_one_of_lt_two_pow hs, Nat.and_assoc, all]
  refine ⟨Nat.lt_of_le_of_lt Nat.and_le_left hA.lt, fun {s l} hs b => ?_⟩
  show Q s b ∧ Spec.corrects C t s b ↔ b < 2 ∧ (A &&& other (L.n + 1) (Weigh.swap L.n U)).testBit _ = true
  rw [hA.iff hs, Nat.testBit_and, Bool.and_eq_true, and_assoc]
  refine and_congr_right fun hb => and_congr_right fun _ => ?_
  have lt (l : Nat) : seen L.sel s l < 2 ^ (L.n + 1) := hn ▸ Weigh.seen_lt ..
  rw [flip _ (lt b), Bool.not_eq_true', Bool.eq_false_iff, opposite.2 s b hb, ne_eq, views _ (lt _)]
  have bit (f : PauliFrame) : parities f.m C.observables < 2 := by
    have := Tables.parities_lt f.m C.observables; rwa [single] at this
  constructor
  · rintro right ⟨j, hj, f, run, e⟩
    obtain ⟨same, obs⟩ := seen_inj e
    have := right j hj f run (select_inj (inside (Tables.parities_lt ..)) (inside hs.1) same)
    have := bit f
    omega
  · intro never j hj f run e
    refine Classical.byContradiction fun wrong => never ⟨j, hj, f, run, ?_⟩
    have := bit f
    rw [sight, e, show parities f.m C.observables = 1 - b by omega]

/-- No run yields a syndrome with more bits than there are detectors, so correcting faults demands nothing there. -/
theorem corrects_rest {C : Circuit} {Q : Spec} {t s : Nat} (hQ : ∃ b, Q s b) (hs : ∀ l, ¬C.Occurs s l) :
    ∃ b, (Q.both (Spec.corrects C t)) s b := by
  obtain ⟨b, hb⟩ := hQ
  exact ⟨b, hb, fun _ _ f _ e => absurd ⟨e ▸ Tables.parities_lt f.m C.detectors, Nat.two_pos⟩ (hs 0)⟩

/-- **Too many faults.**  If `t` faults can cause the same syndrome with both values of the observable, no decoder corrects
them all. -/
theorem none_corrects {C : Circuit} {W : Sweep} {L : Layout} {m t U s : Nat} (hC : C.properOk = true)
    (hL : layoutOk L = true) (hV : viewsOk C W L = true) (h : fewOk C W m t U = true)
    (all : seesAll L C.detectors.length = true) (h₀ : U.testBit (seen L.sel s 0) = true)
    (h₁ : U.testBit (seen L.sel s 1) = true) : ¬∃ D, C.Corrects D t := by
  rintro ⟨D, hD⟩
  have hn := (layoutOk_sound hL).2
  have lt (l : Nat) : seen L.sel s l < 2 ^ (L.n + 1) := hn ▸ Weigh.seen_lt ..
  obtain ⟨-, views⟩ := fewOk_sound hC hL hV h
  obtain ⟨j, hj, f, run, e⟩ := (views _ (lt 0)).1 h₀
  obtain ⟨j', hj', f', run', e'⟩ := (views _ (lt 1)).1 h₁
  have inside {s : Nat} (hs : s < 2 ^ C.detectors.length) : s &&& scope L.sel = s := by
    have all : (2 ^ C.detectors.length - 1) &&& scope L.sel = 2 ^ C.detectors.length - 1 := Nat.eq_of_beq_eq_true all
    rw [← Nat.and_two_pow_sub_one_of_lt_two_pow hs, Nat.and_assoc, all]
  have same := select_inj (inside (Tables.parities_lt f.m C.detectors)) (inside (Tables.parities_lt f'.m C.detectors))
    ((seen_inj e).1.trans (seen_inj e').1.symm)
  have right := hD j hj f run
  rw [same, hD j' hj' f' run'] at right
  have := (seen_inj e).2
  have := (seen_inj e').2
  omega

end Exact
end LerProof
