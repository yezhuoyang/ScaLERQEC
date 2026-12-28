import DecoderProof.Forest
/-!
# What is true before each turn of union-find

`Grown` says what the numbers of the decoder have to do with the errors: `c v` is the cluster of a node, `odd k` is 1 if the cluster `k`
has to grow, `g e` is how far an edge is filled (twice its weight is full), and `F` are the edges over which clusters were joined.

* `start`: it is true at the start;
* `grow`: it stays true if the edges at all odd clusters grow by the same length;
* `join`: it stays true if a full edge joins two clusters;
* `right`: if no cluster is odd, a correction inside of `F` is right, unless the errors weigh half as much as a set of edges without
  syndrome that flips an observable.
-/
namespace DecoderProof.Net
variable {N : Net}

/-- How many clusters there are without that of the boundary. -/
def roots (N : Net) (c : Nat → Nat) : Nat := tot N.n fun v => (decide (c v = v)).toNat

/-- `w` are the weights, `O i` says which edges flip the observable `i`, and `E` are the errors. -/
structure Grown (N : Net) (w : Nat → Nat) (O : Nat → Nat → Bool) (E : Choice) (c odd g : Nat → Nat) (F : Choice) : Prop where
  root : ∀ v ≤ N.n, c v ≤ N.n ∧ c (c v) = c v
  rim : c N.n = N.n
  /-- A cluster is odd if an odd number of errors goes out of it, and that of the boundary never is. -/
  parity : ∀ k < N.n, c k = k → odd k = (par N.m fun e => E e && N.out c k e).toNat
  calm : ∀ k ≤ N.n, c k ≠ k ∨ k = N.n → odd k = 0
  full : ∀ e < N.m, g e ≤ 2 * w e
  /-- The edges in `F` are full, connect each cluster, and have no cycle. -/
  inside : ∀ e < N.m, F e = true → c (N.one e) = c (N.two e) ∧ g e = 2 * w e
  joined : ∀ u v, u ≤ N.n → v ≤ N.n → c u = c v →
    ∃ y : Choice, (∀ e < N.m, y e = true → F e = true) ∧ ∀ x, N.sees y x = (decide (u = x) ^^ decide (v = x))
  forest : N.Forest F
  few : (tot N.m fun e => (F e).toNat) + N.roots c ≤ N.n
  /-- Between two odd clusters an edge is filled by an even number, so it can be full after a whole number. -/
  even : ∃ (p : Nat → Nat) (P : Nat), (∀ e < N.m, N.Between c e → (g e + p (c (N.one e)) + p (c (N.two e))) % 2 = 0) ∧
    ∀ k ≤ N.n, odd k ≠ 0 → p k % 2 = P % 2
  /-- `Y` is how much all clusters have grown.  The errors have become shorter by at least `Y`, and a set of edges without syndrome that
  flips an observable by at most `2·Y`. -/
  short : ∃ Y, N.length (fun e => 2 * w e - g e) E + Y ≤ 2 * N.length w E ∧ ∀ i D,
    (∀ Z : Choice, (∀ v ≤ N.n, N.sees Z v = false) → par N.m (fun e => Z e && O i e) = true → D ≤ N.length w Z) →
    ∀ Z : Choice, (∀ v ≤ N.n, N.sees Z v = false) → par N.m (fun e => Z e && O i e) = true →
      2 * D ≤ N.length (fun e => 2 * w e - g e) Z + 2 * Y

variable {w : Nat → Nat} {O : Nat → Nat → Bool} {E F : Choice} {c odd g : Nat → Nat}

theorem length_mul {l : Nat → Nat} {a : Nat} {x : Choice} : N.length (fun e => a * l e) x = a * N.length l x := by
  unfold length
  rw [← tot_mul]
  exact tot_congr fun e _ => by split <;> simp

theorem Grown.start (h : ∀ v < N.n, odd v = (N.sees E v).toNat) (rim : odd N.n = 0) :
    N.Grown w O E id odd (fun _ => 0) quiet where
  root v hv := ⟨hv, rfl⟩
  rim := rfl
  parity k hk _ := (h k hk).trans rfl
  calm k _ no := no.elim (fun h => absurd rfl h) fun h => h ▸ rim
  full _ _ := Nat.zero_le _
  inside _ _ h := nomatch h
  joined u v _ _ same := ⟨quiet, fun _ _ h => (nomatch h), fun x => by rw [sees_none, show u = v from same]; simp⟩
  forest := forest_none
  few := by
    rw [show (tot N.m fun e => (quiet e).toNat) = 0 from tot_none]
    have := tot_le_tot (n := N.n) (f := fun v => (decide (id v = v)).toNat) (g := fun _ => 1) fun _ _ => by simp
    have ones : ∀ m, tot m (fun _ => 1) = m := fun m => by
      induction m with
      | zero => rfl
      | succ m ih => rw [tot, ih]; omega
    rw [ones] at this
    unfold roots; omega
  even := ⟨fun _ => 0, 0, fun _ _ _ => rfl, fun _ _ _ => rfl⟩
  short := ⟨0, by simp only [Nat.sub_zero, length_mul]; omega, fun i D h Z z o => by
    simp only [Nat.sub_zero, length_mul]; have := h Z z o; omega⟩

namespace Grown

theorem odd_le (h : N.Grown w O E c odd g F) {k : Nat} (hk : k ≤ N.n) : odd k ≤ 1 := by
  by_cases r : c k ≠ k ∨ k = N.n
  · rw [h.calm k hk r]; omega
  · have := not_or.1 r
    rw [h.parity k (by omega) (Classical.not_not.1 this.1)]
    cases par N.m fun e => E e && N.out c k e <;> decide

theorem clusters (h : N.Grown w O E c odd g F) : ∀ v ≤ N.n, c v ≤ N.n := fun v hv => (h.root v hv).1

/-- **While a cluster is odd, an error goes out of it, so an edge can grow.** -/
theorem more (h : N.Grown w O E c odd g F) (some : tot (N.n + 1) odd ≠ 0) : ∃ e < N.m, N.rate c odd e ≠ 0 := by
  obtain ⟨k, hk, o⟩ : ∃ k ≤ N.n, odd k ≠ 0 := by
    refine Classical.byContradiction fun no => some ?_
    rw [tot_congr (g := fun _ => 0) fun k hk => ?_, tot_none]
    exact Classical.byContradiction fun o => no ⟨k, by omega, o⟩
  have r : ¬ (c k ≠ k ∨ k = N.n) := fun r => o (h.calm k hk r)
  have r := not_or.1 r
  have p := h.parity k (by omega) (Classical.not_not.1 r.1)
  have : par N.m (fun e => E e && N.out c k e) = true := by
    cases q : par N.m fun e => E e && N.out c k e with
    | true => rfl
    | false => rw [q] at p; exact absurd p o
  obtain ⟨e, he, t⟩ := par_true this
  have t := (Bool.and_eq_true_iff.1 t).2
  refine ⟨e, he, ?_⟩
  unfold rate
  rw [if_neg (between_of_out t)]
  unfold out at t
  by_cases q : c (N.one e) = k
  · rw [q]; omega
  · have : c (N.two e) = k := by simpa [q] using t
    rw [this]; omega

/-- An edge that grows at both ends is filled by an even number. -/
theorem two_even (h : N.Grown w O E c odd g F) {e : Nat} (he : e < N.m) (two : N.rate c odd e = 2) : g e % 2 = 0 := by
  obtain ⟨p, P, hp, hP⟩ := h.even
  unfold rate at two
  split at two
  · omega
  · rename_i b
    have h₁ := h.clusters _ (N.one_le e he)
    have h₂ := h.clusters _ (N.two_le e he)
    have o₁ := h.odd_le h₁
    have o₂ := h.odd_le h₂
    have := hp e he b
    have := hP _ h₁ (by omega)
    have := hP _ h₂ (by omega)
    omega

theorem rate_le (h : N.Grown w O E c odd g F) {e : Nat} (he : e < N.m) : N.rate c odd e ≤ 2 := by
  unfold rate
  split
  · omega
  · have := h.odd_le (h.clusters _ (N.one_le e he))
    have := h.odd_le (h.clusters _ (N.two_le e he))
    omega

/-- **All odd clusters grow by `a`.** -/
theorem grow (h : N.Grown w O E c odd g F) {a : Nat} (fits : ∀ e < N.m, g e + N.rate c odd e * a ≤ 2 * w e) :
    N.Grown w O E c odd (fun e => g e + N.rate c odd e * a) F where
  root := h.root
  rim := h.rim
  parity := h.parity
  calm := h.calm
  full := fits
  inside e he t := by
    have := h.inside e he t
    exact ⟨this.1, by unfold rate; rw [if_pos this.1, this.2]; omega⟩
  joined := h.joined
  forest := h.forest
  few := h.few
  even := by
    obtain ⟨p, P, hp, hP⟩ := h.even
    refine ⟨fun k => p k + odd k * a, P + a, fun e he b => ?_, fun k hk o => ?_⟩
    · have := hp e he b
      unfold rate
      rw [if_neg b, Nat.add_mul]
      dsimp only
      generalize odd (c (N.one e)) * a = x, odd (c (N.two e)) * a = y
      omega
    · have := hP k hk o
      have : odd k = 1 := by have := h.odd_le hk; omega
      simp only [this, Nat.one_mul]; omega
  short := by
    obtain ⟨Y, errs, all⟩ := h.short
    have grown : ∀ e < N.m, 2 * w e - g e = (2 * w e - (g e + N.rate c odd e * a)) + a * N.rate c odd e := fun e he => by
      have := fits e he; rw [Nat.mul_comm a]; omega
    have joined : N.Joined (fun e => 2 * w e - (g e + N.rate c odd e * a)) c := fun u v hu hv same => by
      obtain ⟨y, sub, sees⟩ := h.joined u v hu hv same
      refine ⟨y, sees, fun e he t => ?_⟩
      have := h.inside e he (sub e he t)
      exact ⟨by dsimp only; omega, fun b => b this.1⟩
    refine ⟨Y + a * tot (N.n + 1) odd, ?_, fun i D far Z even flips => ?_⟩
    · have := errors (N := N) (E := E) h.clusters grown fun k hk o => by
        have r := not_or.1 fun r => o (h.calm k hk r)
        have p := h.parity k (by omega) (Classical.not_not.1 r.1)
        cases q : par N.m fun e => E e && N.out c k e with
        | true => rfl
        | false => rw [q] at p; exact absurd p o
      omega
    · have := Net.short (D := 2 * D - 2 * Y) joined h.clusters grown (fun Z z o => by have := all i D far Z z o; omega) even flips
      omega

/-- When the cluster `i` goes to the cluster `j`, there is one cluster less. -/
theorem roots_join {i j : Nat} (hi : i < N.n) (ri : c i = i) (rj : c j = j) (ne : i ≠ j) :
    N.roots (fun v => if c v = i then j else c v) + 1 = N.roots c := by
  have := tot_one (m := N.n) hi (f := fun v => (decide (c v = v)).toNat)
    (g := fun v => (decide ((if c v = i then j else c v) = v)).toNat) fun v hv => by
      congr 1
      by_cases p : c v = i
      · have : j ≠ v := fun q => ne (by rw [← q, rj] at p; exact p.symm)
        simp [p, this, hv.symm]
      · simp [p]
  simp only [ri, if_pos, decide_true, Bool.toNat_true, Bool.toNat_false, ne.symm, decide_false] at this
  unfold roots; omega

/-- If a cluster is not that of the boundary, there is one. -/
theorem roots_pos {k : Nat} (hk : k < N.n) (rk : c k = k) : 0 < N.roots c := by
  have := tot_one (m := N.n) hk (f := fun v => (decide (c v = v)).toNat) (g := fun v => if v = k then 0 else (decide (c v = v)).toNat)
    fun v hv => if_neg hv
  simp only [rk, decide_true, Bool.toNat_true, if_true] at this
  unfold roots; omega

/-- Between two clusters there is one that is not that of the boundary. -/
theorem pos_of_between (h : N.Grown w O E c odd g F) {e : Nat} (he : e < N.m) (between : N.Between c e) : 0 < N.roots c := by
  have h₁ := h.root _ (N.one_le e he)
  have h₂ := h.root _ (N.two_le e he)
  by_cases p : c (N.one e) = N.n
  · exact roots_pos (k := c (N.two e)) (by have : c (N.two e) ≠ N.n := fun q => between (p.trans q.symm)
                                           omega) h₂.2
  · exact roots_pos (k := c (N.one e)) (by omega) h₁.2

/-- **A full edge joins the cluster `i` with the cluster `j`.** -/
theorem join (h : N.Grown w O E c odd g F) {e i j : Nat} (he : e < N.m) (full : g e = 2 * w e)
    (ends : (c (N.one e) = i ∧ c (N.two e) = j) ∨ (c (N.one e) = j ∧ c (N.two e) = i)) (ne : i ≠ j) (hi : i ≠ N.n) :
    N.Grown w O E (fun v => if c v = i then j else c v)
      (fun k => if k = j then (if j < N.n then (odd i + odd j) % 2 else 0) else if k = i then 0 else odd k) g (add F e) := by
  have between : N.Between c e := by rcases ends with t | t <;> (unfold Between; rw [t.1, t.2]); exact ne; exact ne.symm
  have rooted {v : Nat} (hv : v ≤ N.n) : c v ≤ N.n ∧ c (c v) = c v := h.root v hv
  obtain ⟨hin, ri⟩ : i ≤ N.n ∧ c i = i := by
    rcases ends with t | t
    · have := rooted (N.one_le e he); rw [t.1] at this; exact this
    · have := rooted (N.two_le e he); rw [t.2] at this; exact this
  obtain ⟨hjn, rj⟩ : j ≤ N.n ∧ c j = j := by
    rcases ends with t | t
    · have := rooted (N.two_le e he); rw [t.2] at this; exact this
    · have := rooted (N.one_le e he); rw [t.1] at this; exact this
  have new : F e = false := by
    cases t : F e with
    | false => rfl
    | true => exact absurd (h.inside e he t).1 between
  have outs {k f : Nat} (kj : k ≠ j) (ki : k ≠ i) : N.out (fun v => if c v = i then j else c v) k f = N.out c k f := by
    have (x : Nat) : decide ((if c x = i then j else c x) = k) = decide (c x = k) := by
      by_cases p : c x = i
      · simp [p, kj.symm, ki.symm]
      · simp [p]
    unfold out; rw [this, this]
  have outj {f : Nat} : N.out (fun v => if c v = i then j else c v) j f = (N.out c i f ^^ N.out c j f) := by
    have (x : Nat) : decide ((if c x = i then j else c x) = j) = (decide (c x = i) ^^ decide (c x = j)) := by
      by_cases p : c x = i
      · simp [p, ne]
      · simp [p]
    unfold out; rw [this, this]
    cases decide (c (N.one f) = i) <;> cases decide (c (N.one f) = j) <;> cases decide (c (N.two f) = i) <;> cases decide (c (N.two f) = j) <;> rfl
  refine ⟨fun v hv => ?_, ?_, fun k hk r => ?_, fun k hk r => ?_, h.full, fun f hf t => ?_, fun u v hu hv same => ?_,
    h.forest.join (fun f hf t => (h.inside f hf t).1) he between, ?_, ?_, h.short⟩
  · by_cases p : c v = i
    · simp [p, hjn, rj, ne.symm]
    · simp [p, rooted hv]
  · rw [h.rim, if_neg hi.symm]
  · by_cases kj : k = j
    · subst kj
      rw [if_pos rfl, if_pos hk, h.parity i (by omega) ri, h.parity k hk rj]
      simp only [outj, Bool.and_xor_distrib_left, par_xor]
      cases par N.m (fun e => E e && N.out c i e) <;> cases par N.m (fun e => E e && N.out c k e) <;> rfl
    · by_cases ki : k = i
      · subst ki; rw [ri, if_pos rfl] at r; exact absurd r.symm ne
      · rw [if_neg kj, if_neg ki]
        have : c k = k := by
          split at r
          · exact absurd r.symm kj
          · exact r
        rw [h.parity k hk this]
        simp only [outs kj ki]
  · by_cases kj : k = j
    · subst kj
      rw [if_pos rfl]
      rcases r with r | r
      · rw [rj, if_neg ne.symm] at r; exact absurd rfl r
      · rw [if_neg (by omega)]
    · rw [if_neg kj]
      split
      · rfl
      · rename_i ki
        refine h.calm k hk (r.imp_left fun r => ?_)
        split at r
        · rename_i p; exact fun q => ki (q.symm.trans p)
        · exact r
  · by_cases p : e = f
    · subst p
      refine ⟨?_, full⟩
      rcases ends with t | t <;> simp [t.1, t.2]
    · have := h.inside f hf (by simpa [add, p] using t)
      exact ⟨by rw [this.1], this.2⟩
  · have wider {y : Choice} (s : ∀ e < N.m, y e = true → F e = true) : ∀ f < N.m, y f = true → add F e f = true := fun f hf t => by
      simp [add, s f hf t]
    -- a way over the new edge
    have over {u v : Nat} (hu : u ≤ N.n) (hv : v ≤ N.n) (cu : c u = i) (cv : c v = j) : ∃ y : Choice, (∀ f < N.m, y f = true → add F e f = true) ∧
        ∀ x, N.sees y x = (decide (u = x) ^^ decide (v = x)) := by
      obtain ⟨a, b, ha, hb, ca, cb, sees⟩ : ∃ a b, a ≤ N.n ∧ b ≤ N.n ∧ c a = i ∧ c b = j ∧
          ∀ x, N.sees (only e) x = (decide (a = x) ^^ decide (b = x)) := by
        rcases ends with t | t
        · exact ⟨_, _, N.one_le e he, N.two_le e he, t.1, t.2, fun x => sees_only he⟩
        · exact ⟨_, _, N.two_le e he, N.one_le e he, t.2, t.1, fun x => (sees_only he).trans (Bool.xor_comm _ _)⟩
      obtain ⟨y, sy, py⟩ := h.joined u a hu ha (cu.trans ca.symm)
      obtain ⟨z, sz, pz⟩ := h.joined b v hb hv (cb.trans cv.symm)
      refine ⟨fun f => (y f ^^ only e f) ^^ z f, fun f hf t => ?_, fun x => ?_⟩
      · by_cases p : e = f
        · simp [add, p]
        · by_cases q : y f = true
          · exact wider sy f hf q
          · exact wider sz f hf (by simpa [q, only, p] using t)
      · rw [sees_xor, sees_xor, py, pz, sees]
        cases decide (u = x) <;> cases decide (a = x) <;> cases decide (b = x) <;> cases decide (v = x) <;> rfl
    by_cases p : c u = i <;> by_cases q : c v = i
    · obtain ⟨y, s, sees⟩ := h.joined u v hu hv (p.trans q.symm); exact ⟨y, wider s, sees⟩
    · rw [if_pos p, if_neg q] at same; exact over hu hv p same.symm
    · rw [if_neg p, if_pos q] at same
      obtain ⟨y, s, sees⟩ := over hv hu q same
      exact ⟨y, s, fun x => (sees x).trans (Bool.xor_comm _ _)⟩
    · rw [if_neg p, if_neg q] at same
      obtain ⟨y, s, sees⟩ := h.joined u v hu hv same; exact ⟨y, wider s, sees⟩
  · have edges := tot_one (m := N.m) he (f := fun f => (F f).toNat) (g := fun f => (add F e f).toNat) fun f hf => by simp [add, hf.symm]
    have rest := roots_join (N := N) (by omega) ri rj ne
    have := h.few
    simp only [new, add, decide_true, Bool.or_true, Bool.toNat_true, Bool.toNat_false] at edges
    simp only [add]
    omega
  · obtain ⟨p, P, hp, hP⟩ := h.even
    have same : p i % 2 = p j % 2 := by
      have := hp e he between
      rcases ends with t | t <;> rw [t.1, t.2, full] at this <;> omega
    have moved (v : Nat) : p (if c v = i then j else c v) % 2 = p (c v) % 2 := by
      split
      · rename_i q; rw [q, same]
      · rfl
    refine ⟨p, P, fun f hf b => ?_, fun k hk o => ?_⟩
    · have : N.Between c f := fun q => b (by dsimp only; rw [q])
      have := hp f hf this
      have := moved (N.one f)
      have := moved (N.two f)
      omega
    · split at o
      · rename_i q; subst q
        split at o
        · by_cases z : odd i = 0
          · exact hP k hk fun q => o (by rw [z, q])
          · rw [← same]; exact hP i hin z
        · exact absurd rfl o
      · split at o
        · exact absurd rfl o
        · exact hP k hk o

/-! ## The end -/

/-- **If no cluster is odd, the forest explains the syndrome.** -/
theorem explained (h : N.Grown w O E c odd g F) (none : ∀ k ≤ N.n, odd k = 0) :
    ∃ y : Choice, (∀ e < N.m, y e = true → F e = true) ∧ N.Explains y (N.sees E) := by
  have way (v : Nat) : ∃ y : Choice, v ≤ N.n → (∀ e < N.m, y e = true → F e = true) ∧ ∀ x, N.sees y x = (decide (v = x) ^^ decide (c v = x)) := by
    by_cases hv : v ≤ N.n
    · obtain ⟨y, p⟩ := h.joined v (c v) hv (h.root v hv).1 (h.root v hv).2.symm
      exact ⟨y, fun _ => p⟩
    · exact ⟨quiet, fun h => absurd h hv⟩
  let ways v := Classical.choose (way v)
  have ways_ok v := Classical.choose_spec (way v)
  refine ⟨fun e => par (N.n + 1) fun v => N.sees E v && ways v e, fun e he t => ?_, fun x hx => ?_⟩
  · obtain ⟨v, hv, t⟩ := par_true t
    exact (ways_ok v (by omega)).1 e he (Bool.and_eq_true_iff.1 t).2
  · have : N.sees (fun e => par (N.n + 1) fun v => N.sees E v && ways v e) x = par (N.n + 1) fun v => N.sees E v && N.sees (ways v) x := by
      unfold sees
      simp only [← par_and]
      rw [par_swap]
      refine par_congr fun e _ => ?_
      rw [Bool.and_comm, ← par_and]
      exact par_congr fun v _ => by
        cases ways v e <;> cases (decide (N.one e = x) ^^ decide (N.two e = x)) <;> simp
    rw [this, par_congr (g := fun v => (N.sees E v && decide (x = v)) ^^ (decide (c v = x) && N.sees E v)) fun v hv => ?_,
      par_xor, par_pick (by omega), sees_nodes (S := fun v => decide (c v = x))]
    · have : par N.m (fun e => E e && (decide (c (N.one e) = x) ^^ decide (c (N.two e) = x))) = false := by
        by_cases r : c x = x
        · have := h.parity x hx r
          rw [none x (by omega)] at this
          show par N.m (fun e => E e && N.out c x e) = false
          cases q : par N.m fun e => E e && N.out c x e with
          | false => rfl
          | true => rw [q] at this; cases this
        · rw [par_congr (g := fun _ => false) fun e he => ?_, par_false]
          have (v : Nat) (hv : v ≤ N.n) : decide (c v = x) = false := decide_eq_false fun q => r (q ▸ (h.root v hv).2)
          rw [this _ (N.one_le e he), this _ (N.two_le e he)]; simp
      rw [this, Bool.xor_false]
    · show _ = ((N.sees E v && decide (x = v)) ^^ (decide (c v = x) && N.sees E v))
      rw [(ways_ok v (by omega)).2 x, Bool.and_xor_distrib_left, Bool.and_comm (decide (c v = x))]
      congr 3; exact propext eq_comm

/-- **A correction inside of the forest is right**, if a set of edges without syndrome that flips an observable weighs more than twice as
much as the errors. -/
theorem right (h : N.Grown w O E c odd g F) {x : Choice} (sub : ∀ e < N.m, x e = true → F e = true) (explains : N.Explains x (N.sees E))
    {i : Nat} (far : ∀ Z : Choice, (∀ v ≤ N.n, N.sees Z v = false) → par N.m (fun e => Z e && O i e) = true → 2 * N.length w E < N.length w Z) :
    par N.m (fun e => x e && O i e) = par N.m fun e => E e && O i e := by
  obtain ⟨Y, errs, all⟩ := h.short
  have even : ∀ v ≤ N.n, N.sees (fun e => E e ^^ x e) v = false := fun v hv => even_all (fun v hv => by
    rw [sees_xor, explains v hv, Bool.xor_self]) hv
  refine Classical.byContradiction fun no => ?_
  have := all i (2 * N.length w E + 1) (fun Z z o => far Z z o) (fun e => E e ^^ x e) even (by
    simp only [Bool.and_xor_distrib_right, par_xor]
    revert no
    cases par N.m (fun e => x e && O i e) <;> cases par N.m (fun e => E e && O i e) <;> simp)
  have : N.length (fun e => 2 * w e - g e) (fun e => E e ^^ x e) ≤ N.length (fun e => 2 * w e - g e) E := tot_le_tot fun e he => by
    cases t : x e with
    | false => simp only [t, Bool.xor_false, Nat.le_refl]
    | true =>
      have := (h.inside e he (sub e he t)).2
      have : 2 * w e - g e = 0 := by omega
      simp [this]
  omega

end Grown
end DecoderProof.Net
