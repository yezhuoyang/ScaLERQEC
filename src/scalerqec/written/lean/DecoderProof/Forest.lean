import DecoderProof.Clusters
/-!
# Forests

A union-find decoder takes its correction from a forest: from a leaf to the next one, and never back.  A set of edges is a forest here
(`Forest`) if each part of it that is not empty has a leaf, and a second one: whichever node one names, there is a leaf that is another
one.  So the boundary can be left out.
-/
namespace DecoderProof.Net
variable {N : Net}

/-- How many of these edges are at the node. -/
def degree (N : Net) (x : Choice) (v : Nat) : Nat := tot N.m fun e => (x e && (decide (N.one e = v) || decide (N.two e = v))).toNat

/-- Each part that is not empty has a leaf other than `r`. -/
def Forest (N : Net) (F : Choice) : Prop := ∀ S : Choice, (∀ e < N.m, S e = true → F e = true) → (∃ e < N.m, S e = true) →
  ∀ r, ∃ v ≤ N.n, v ≠ r ∧ N.degree S v = 1

theorem Forest.fewer {F F' : Choice} (h : N.Forest F) (s : ∀ e < N.m, F' e = true → F e = true) : N.Forest F' :=
  fun S i => h S fun e he t => s e he (i e he t)

theorem forest_none : N.Forest quiet := fun _ i ⟨e, he, t⟩ => nomatch i e he t

/-- One more edge. -/
def add (F : Choice) (e : Nat) : Choice := fun i => F i || decide (e = i)
/-- One edge less. -/
def drop (F : Choice) (e : Nat) : Choice := fun i => F i && !decide (e = i)

theorem degree_congr {x y : Choice} {v : Nat} (h : ∀ e < N.m, (N.one e = v ∨ N.two e = v) → x e = y e) : N.degree x v = N.degree y v :=
  tot_congr fun e he => by
    by_cases p : N.one e = v ∨ N.two e = v
    · rw [h e he p]
    · simp [not_or.1 p]

/-- An edge that is new at a node counts one more. -/
theorem degree_add {F : Choice} {e v : Nat} (he : e < N.m) (new : F e = false) :
    N.degree (add F e) v = N.degree F v + if N.one e = v ∨ N.two e = v then 1 else 0 := by
  have := tot_one (m := N.m) he (f := fun i => (F i && (decide (N.one i = v) || decide (N.two i = v))).toNat)
    (g := fun i => (add F e i && (decide (N.one i = v) || decide (N.two i = v))).toNat) fun j hj => by simp [add, hj.symm]
  simp only [new, add, decide_true, Bool.or_true, Bool.true_and, Bool.false_and, Bool.toNat_false, Nat.add_zero] at this
  unfold degree add
  rw [this]
  by_cases p : N.one e = v <;> by_cases q : N.two e = v <;> simp [p, q]

theorem add_drop {F : Choice} {e : Nat} (h : F e = true) : add (drop F e) e = F := by
  funext i; unfold add drop
  by_cases p : e = i
  · subst p; simp [h]
  · simp [p]

theorem degree_drop {F : Choice} {e v : Nat} (he : e < N.m) (h : F e = true) :
    N.degree F v = N.degree (drop F e) v + if N.one e = v ∨ N.two e = v then 1 else 0 := by
  have := degree_add (N := N) (F := drop F e) (v := v) he (by simp [drop])
  rwa [add_drop h] at this

theorem degree_zero {F : Choice} {v : Nat} (h : ∀ e < N.m, F e = true → N.one e ≠ v ∧ N.two e ≠ v) : N.degree F v = 0 := by
  unfold degree
  rw [tot_congr (g := fun _ => 0) fun e he => ?_, tot_none]
  cases p : F e with
  | false => rfl
  | true => simp [h e he p]

/-- **An edge between two clusters makes no cycle**, if all others are inside of clusters. -/
theorem Forest.join {F : Choice} {c : Nat → Nat} {e : Nat} (h : N.Forest F) (inside : ∀ i < N.m, F i = true → c (N.one i) = c (N.two i))
    (he : e < N.m) (between : N.Between c e) : N.Forest (add F e) := by
  intro S sub some r
  by_cases without : S e = false
  · refine h S (fun i hi t => ?_) some r
    have := sub i hi t
    by_cases p : e = i
    · subst p; rw [without] at t; cases t
    · simpa [add, p] using this
  have with_e : S e = true := by simpa using without
  -- the end `x` of the new edge whose cluster does not have `r`, and the other end `y`
  obtain ⟨x, y, hx, far, ends, xy⟩ : ∃ x y, x ≤ N.n ∧ c r ≠ c x ∧ (∀ v, (N.one e = v ∨ N.two e = v) ↔ (x = v ∨ y = v)) ∧ c x ≠ c y := by
    by_cases p : c r = c (N.one e)
    · exact ⟨N.two e, N.one e, N.two_le e he, fun q => between (p.symm.trans q), fun v => Or.comm, fun q => between q.symm⟩
    · exact ⟨N.one e, N.two e, N.one_le e he, p, fun v => Iff.rfl, between⟩
  let T : Choice := fun i => drop S e i && decide (c (N.one i) = c x)
  have old {i : Nat} (hi : i < N.m) (t : S i = true) (n : e ≠ i) : c (N.one i) = c (N.two i) :=
    inside i hi (by simpa [add, n] using sub i hi t)
  have here {v : Nat} (cv : c v = c x) (n : v ≠ x) : N.degree S v = N.degree T v := by
    refine degree_congr fun i hi at' => ?_
    by_cases p : e = i
    · subst p
      rcases (ends v).1 at' with q | q
      · exact absurd q.symm n
      · exact absurd (q ▸ cv).symm xy
    · cases t : S i with
      | false => simp [T, drop, t]
      | true =>
        have := old hi t p
        rcases at' with q | q <;> simp [T, drop, t, p, q, cv, this]
  by_cases empty : ∃ i < N.m, T i = true
  · obtain ⟨v, hv, n, one⟩ := h T (fun i hi t => by
      simp only [T, drop, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at t
      simpa [add, t.1.2] using sub i hi t.1.1) empty x
    have cv : c v = c x := by
      refine Classical.byContradiction fun no => ?_
      have : N.degree T v = 0 := degree_zero fun i hi t => by
        simp only [T, drop, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq] at t
        have := old hi t.1.1 t.1.2
        exact ⟨fun q => no (q ▸ t.2), fun q => no (q ▸ this ▸ t.2)⟩
      omega
    exact ⟨v, hv, fun q => far (q ▸ cv), (here cv n).trans one⟩
  · refine ⟨x, hx, fun q => far (q ▸ rfl), ?_⟩
    rw [degree_drop he with_e, if_pos ((ends x).2 (.inl rfl)), degree_zero fun i hi t => ?_]
    simp only [drop, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at t
    have := old hi t.1 t.2
    have no : c (N.one i) ≠ c x := fun q => empty ⟨i, hi, by simp [T, drop, t, q]⟩
    exact ⟨fun q => no (q ▸ rfl), fun q => no (this.trans (q ▸ rfl))⟩

/-- **A forest without a leaf other than the boundary is empty.** -/
theorem Forest.empty {F : Choice} (h : N.Forest F) (none : ∀ v < N.n, N.degree F v ≠ 1) : ∀ e < N.m, F e = false := by
  intro e he
  cases t : F e with
  | false => rfl
  | true =>
    obtain ⟨v, hv, n, one⟩ := h F (fun _ _ t => t) ⟨e, he, t⟩ N.n
    exact absurd one (none v (by omega))

/-- An edge of a forest has two different ends. -/
theorem Forest.proper {F : Choice} (h : N.Forest F) {e : Nat} (he : e < N.m) (t : F e = true) : N.one e ≠ N.two e := by
  intro same
  obtain ⟨v, _, ne, one⟩ := h (only e) (fun i _ q => by rw [← of_decide_eq_true q]; exact t) ⟨e, he, by simp [only]⟩ (N.one e)
  have : N.degree (only e) v = 0 := degree_zero fun i _ q => by
    rw [← of_decide_eq_true q]; exact ⟨ne.symm, by rw [← same]; exact ne.symm⟩
  omega

/-! ## Taking a leaf -/

/-- The part `y` of the forest explains the syndrome `s`. -/
def Explains (N : Net) (y : Choice) (s : Nat → Bool) : Prop := ∀ v < N.n, N.sees y v = s v

theorem sees_leaf {F y : Choice} {e v : Nat} (he : e < N.m) (sub : ∀ i < N.m, y i = true → F i = true) (one : N.degree F v = 1) (t : F e = true)
    (at' : N.one e = v ∨ N.two e = v) (proper : N.one e ≠ N.two e) : N.sees y v = y e := by
  have rest : N.degree (drop F e) v = 0 := by have := degree_drop (v := v) he t; rw [if_pos at'] at this; omega
  have : ∀ i < N.m, (drop F e i && (decide (N.one i = v) || decide (N.two i = v))) = false := by
    intro i hi
    refine Classical.byContradiction fun no => ?_
    have := tot_lt (m := N.m) (f := fun _ => 0) (g := fun i => (drop F e i && (decide (N.one i = v) || decide (N.two i = v))).toNat)
      (fun _ _ => Nat.zero_le _) hi (by simp only [Bool.not_eq_false] at no; simp only [no]; decide)
    rw [tot_none] at this
    exact absurd rest (Nat.ne_of_gt this)
  unfold sees
  rw [par_congr (g := fun i => y i && decide (e = i)) fun i hi => ?_, par_pick he]
  by_cases p : e = i
  · subst p
    rcases at' with q | q
    · have : N.two e ≠ v := fun h => proper (q.trans h.symm)
      simp [q, this]
    · have : N.one e ≠ v := fun h => proper (h.trans q.symm)
      simp [q, this]
  · have q := this i hi
    cases r : y i with
    | false => simp [r]
    | true =>
      simp only [drop, sub i hi r, p, decide_false, Bool.not_false, Bool.true_and, Bool.or_eq_false_iff] at q
      simp [q, p]

/-- **Take the edge of a leaf if the leaf needs it, and what is left still explains the rest.** -/
theorem take_leaf {F : Choice} {s : Nat → Bool} {e v w : Nat} (he : e < N.m) (one : N.degree F v = 1) (t : F e = true)
    (ends : (N.one e = v ∧ N.two e = w) ∨ (N.one e = w ∧ N.two e = v)) (proper : v ≠ w) (hv : v < N.n)
    (h : ∃ y : Choice, (∀ i < N.m, y i = true → F i = true) ∧ N.Explains y s) :
    ∃ y : Choice, (∀ i < N.m, y i = true → drop F e i = true) ∧ N.Explains y fun u => s u ^^ (s v && (decide (v = u) ^^ decide (w = u))) := by
  obtain ⟨y, sub, ex⟩ := h
  have ye : y e = s v := by
    rw [← ex v hv]
    refine (sees_leaf he sub one t (ends.elim (fun h => .inl h.1) fun h => .inr h.2) ?_).symm
    rcases ends with h | h <;> rw [h.1, h.2]
    · exact proper
    · exact proper.symm
  refine ⟨fun i => y i ^^ (s v && only e i), fun i hi q => ?_, fun u hu => ?_⟩
  · by_cases p : e = i
    · subst p; simp [ye, only] at q
    · have : y i = true := by simpa [only, p] using q
      simp [drop, sub i hi this, p]
  · rw [sees_xor, ex u hu]
    congr 1
    cases s v with
    | false => exact sees_none
    | true =>
      show N.sees (fun i => true && only e i) u = _
      simp only [Bool.true_and]
      rw [sees_only he]
      rcases ends with h | h <;> rw [h.1, h.2]
      exact Bool.xor_comm _ _

/-! ## The edges at a node -/

/-- XOR of `f` below `m`. -/
def xors : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | m + 1, f => f m ^^^ xors m f

theorem xors_congr {m : Nat} {f g : Nat → Nat} (h : ∀ i < m, f i = g i) : xors m f = xors m g := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [xors, h m (by omega), ih fun i hi => h i (by omega)]

theorem xors_none {m : Nat} : xors m (fun _ => 0) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [xors, ih]; rfl

/-- After a change at one position. -/
theorem xors_one {m i : Nat} (hi : i < m) {f g : Nat → Nat} (h : ∀ j, j ≠ i → g j = f j) : xors m g = xors m f ^^^ (f i ^^^ g i) := by
  induction m with
  | zero => omega
  | succ m ih =>
    by_cases e : i = m
    · subst e
      rw [xors, xors, xors_congr fun j hj => h j (by omega)]
      ac_nf; rw [← Nat.xor_assoc (f i), Nat.xor_self, Nat.zero_xor]
    · rw [xors, xors, h m (by omega), ih (by omega), Nat.xor_assoc]

/-- The sum of the numbers of the edges at a node.  A program keeps only this and the degree.  At a leaf the sum is the edge. -/
def link (N : Net) (x : Choice) (v : Nat) : Nat := xors N.m fun e => if x e && (decide (N.one e = v) || decide (N.two e = v)) then e else 0

theorem link_congr {x y : Choice} {v : Nat} (h : ∀ e < N.m, x e = y e) : N.link x v = N.link y v :=
  xors_congr fun e he => by rw [h e he]

theorem link_add {F : Choice} {e v : Nat} (he : e < N.m) (new : F e = false) :
    N.link (add F e) v = N.link F v ^^^ if N.one e = v ∨ N.two e = v then e else 0 := by
  unfold link
  rw [xors_one he (f := fun i => if F i && (decide (N.one i = v) || decide (N.two i = v)) then i else 0) fun j hj => by simp [add, hj.symm]]
  by_cases p : N.one e = v <;> by_cases q : N.two e = v <;> simp [p, q, new, add]

theorem link_drop {F : Choice} {e v : Nat} (he : e < N.m) (h : F e = true) :
    N.link (drop F e) v = N.link F v ^^^ if N.one e = v ∨ N.two e = v then e else 0 := by
  have := link_add (N := N) (F := drop F e) (v := v) he (by simp [drop])
  rw [add_drop h] at this
  rw [this, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- **At a leaf there is one edge, and its number is what the program has kept.** -/
theorem leaf {F : Choice} {v : Nat} (one : N.degree F v = 1) :
    N.link F v < N.m ∧ F (N.link F v) = true ∧ (N.one (N.link F v) = v ∨ N.two (N.link F v) = v) := by
  obtain ⟨e, he, t, _⟩ := tot_take (k := 0) (m := N.m) (f := fun e => F e && (decide (N.one e = v) || decide (N.two e = v))) (by
    rw [show (tot N.m fun e => (F e && (decide (N.one e = v) || decide (N.two e = v))).toNat) = 1 from one]; decide)
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at t
  have rest : N.degree (drop F e) v = 0 := by have := degree_drop (v := v) he t.1; rw [if_pos t.2] at this; omega
  have none : N.link (drop F e) v = 0 := by
    unfold link
    rw [xors_congr (g := fun _ => 0) fun i hi => ?_, xors_none]
    refine if_neg fun no => ?_
    have := tot_lt (m := N.m) (f := fun _ => 0) (g := fun i => (drop F e i && (decide (N.one i = v) || decide (N.two i = v))).toNat)
      (fun _ _ => Nat.zero_le _) hi (by simp only [no]; decide)
    rw [tot_none] at this
    exact absurd rest (Nat.ne_of_gt this)
  have : N.link F v = e := by
    have := link_add (N := N) (F := drop F e) (v := v) he (by simp [drop])
    rwa [add_drop t.1, none, Nat.zero_xor, if_pos t.2] at this
  rw [this]; exact ⟨he, t.1, t.2⟩

end DecoderProof.Net
