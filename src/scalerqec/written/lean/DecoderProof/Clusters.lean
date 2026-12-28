import DecoderProof.Hills
/-!
# Clusters that grow

A union-find decoder shortens the edges at some clusters of nodes, and joins clusters when the edge between them has no length left.
This file says what that does to the lightest set of edges that the decoder must not mistake for nothing:

* `thin`: such a set can be chosen so that it goes into each cluster and out of it at most once, because inside of a cluster every way
  costs nothing;
* `short`: so if the edges at `k` clusters become shorter by `a`, it becomes shorter by at most `2·k·a`.

Edges have two ends.  An edge with one detector ends at the boundary, which is a node, too.
-/
namespace DecoderProof

/-! ## Parities and sums -/

theorem par_false {m : Nat} : par m (fun _ => false) = false := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [par, ih]; rfl

theorem par_and {m : Nat} {a : Bool} {f : Nat → Bool} : par m (fun i => a && f i) = (a && par m f) := by
  cases a with
  | false => simp only [Bool.false_and, par_false]
  | true => simp only [Bool.true_and]

theorem par_swap {m n : Nat} {f : Nat → Nat → Bool} : par m (fun i => par n (f i)) = par n fun j => par m fun i => f i j := by
  induction m with
  | zero => exact par_false.symm
  | succ m ih => simp only [par, ih, par_xor]

theorem par_pick {n v : Nat} (h : v < n) {S : Nat → Bool} : par n (fun i => S i && decide (v = i)) = S v := by
  induction n with
  | zero => omega
  | succ n ih =>
    by_cases e : v = n
    · subst e
      rw [par, par_congr (g := fun _ => false) fun i hi => by simp; omega, par_false]; simp
    · rw [par, ih (by omega)]; simp [e]

theorem par_true {n : Nat} {f : Nat → Bool} (h : par n f = true) : ∃ i < n, f i = true := by
  induction n with
  | zero => cases h
  | succ n ih =>
    by_cases e : f n = true
    · exact ⟨n, by omega, e⟩
    · obtain ⟨i, hi, e'⟩ := ih (by simpa [par, e] using h)
      exact ⟨i, by omega, e'⟩


theorem tot_none {m : Nat} : tot m (fun _ => 0) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [tot, ih]

theorem tot_mul {m a : Nat} {f : Nat → Nat} : tot m (fun i => a * f i) = a * tot m f := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [tot, ih, Nat.mul_add]

theorem tot_swap {m n : Nat} {f : Nat → Nat → Nat} : tot m (fun i => tot n (f i)) = tot n fun j => tot m fun i => f i j := by
  induction m with
  | zero => exact tot_none.symm
  | succ m ih => simp only [tot, ih, tot_add]


theorem tot_lt {m : Nat} {f g : Nat → Nat} (h : ∀ i < m, f i ≤ g i) {i : Nat} (hi : i < m) (l : f i < g i) : tot m f < tot m g := by
  induction m with
  | zero => omega
  | succ m ih =>
    simp only [tot]
    have := h m (by omega)
    by_cases e : i = m
    · subst e; have := tot_le_tot (n := i) fun j hj => h j (by omega); omega
    · have := ih (fun i hi => h i (by omega)) (by omega); omega

theorem tot_one' {n v : Nat} (h : v < n) {f : Nat → Nat} : tot n (fun i => if v = i then f i else 0) = f v := by
  have := tot_one (m := n) h (f := fun _ => 0) (g := fun i => if v = i then f i else 0) fun j hj => if_neg fun e => hj e.symm
  simpa [tot_none] using this

/-- If more than `k` of them hold, one does, and more than `k - 1` of the others. -/
theorem tot_take {m k : Nat} {f : Nat → Bool} (h : k < tot m fun i => (f i).toNat) :
    ∃ i < m, f i = true ∧ k ≤ tot m fun j => (f j && decide (j ≠ i)).toNat := by
  have : ∃ i < m, f i = true := by
    refine Classical.byContradiction fun no => ?_
    have : (tot m fun i => (f i).toNat) = 0 := by
      rw [tot_congr (g := fun _ => 0) fun i hi => ?_, tot_none]
      cases e : f i with
      | false => rfl
      | true => exact absurd ⟨i, hi, e⟩ no
    omega
  obtain ⟨i, hi, e⟩ := this
  refine ⟨i, hi, e, ?_⟩
  have := tot_one (m := m) hi (f := fun j => (f j).toNat) (g := fun j => (f j && decide (j ≠ i)).toNat) fun j hj => by simp [hj]
  simp [e] at this
  simp only [ne_eq, decide_not] at this ⊢
  omega

/-! ## Nets -/

/-- A graph in which every edge has two ends.  The nodes are `0, ..., n`, and the last one is the boundary. -/
structure Net where
  m : Nat
  n : Nat
  one : Nat → Nat
  two : Nat → Nat
  one_le : ∀ e < m, one e ≤ n
  two_le : ∀ e < m, two e ≤ n

namespace Net
variable (N : Net)

/-- Whether an odd number of these edges is at the node. -/
def sees (x : Choice) (v : Nat) : Bool := par N.m fun e => x e && (decide (N.one e = v) ^^ decide (N.two e = v))

/-- How long the edges are together. -/
def length (l : Nat → Nat) (x : Choice) : Nat := tot N.m fun e => if x e then l e else 0

variable {N}

theorem sees_xor {x y : Choice} {v : Nat} : N.sees (fun e => x e ^^ y e) v = (N.sees x v ^^ N.sees y v) := by
  unfold sees; rw [← par_xor]
  exact par_congr fun e _ => Bool.and_xor_distrib_right _ _ _

theorem sees_none {v : Nat} : N.sees quiet v = false := (par_congr fun _ _ => Bool.false_and _).trans par_false

/-- One edge. -/
def only (e : Nat) : Choice := fun i => decide (e = i)

theorem sees_only {e v : Nat} (h : e < N.m) : N.sees (only e) v = (decide (N.one e = v) ^^ decide (N.two e = v)) := by
  unfold sees only
  rw [par_congr (g := fun i => (decide (N.one i = v) ^^ decide (N.two i = v)) && decide (e = i)) fun i _ => Bool.and_comm _ _, par_pick h]

/-- What a set of nodes sees of the edges: those with one end in it. -/
theorem sees_nodes {x : Choice} {S : Nat → Bool} :
    par (N.n + 1) (fun v => S v && N.sees x v) = par N.m fun e => x e && (S (N.one e) ^^ S (N.two e)) := by
  unfold sees
  simp only [← par_and]
  rw [par_swap]
  refine par_congr fun e he => ?_
  have (v : Nat) : (S v && (x e && (decide (N.one e = v) ^^ decide (N.two e = v)))) =
      (x e && ((S v && decide (N.one e = v)) ^^ (S v && decide (N.two e = v)))) := by
    cases S v <;> cases x e <;> simp
  simp only [this, par_and, par_xor]
  rw [par_pick (Nat.lt_succ_of_le (N.one_le e he)), par_pick (Nat.lt_succ_of_le (N.two_le e he))]

/-- If all detectors see an even number of the edges, the boundary does, too. -/
theorem even_all {x : Choice} (h : ∀ v < N.n, N.sees x v = false) {v : Nat} (hv : v ≤ N.n) : N.sees x v = false := by
  by_cases e : v < N.n
  · exact h v e
  · have := sees_nodes (N := N) (x := x) (S := fun _ => true)
    simp only [Bool.xor_self, Bool.and_false, par_false, Bool.true_and, par] at this
    rw [par_congr (g := fun _ => false) h, par_false, Bool.xor_false] at this
    rwa [show v = N.n by omega]

/-! ## One way in and one way out -/

/-- The edge joins two clusters. -/
def Between (N : Net) (c : Nat → Nat) (e : Nat) : Prop := c (N.one e) ≠ c (N.two e)

instance {c : Nat → Nat} {e : Nat} : Decidable (N.Between c e) := inferInstanceAs (Decidable (_ ≠ _))

/-- The edge goes out of the cluster `k`. -/
def out (N : Net) (c : Nat → Nat) (k e : Nat) : Bool := decide (c (N.one e) = k) ^^ decide (c (N.two e) = k)

theorem between_of_out {c : Nat → Nat} {k e : Nat} (h : N.out c k e = true) : N.Between c e := by
  intro same; simp [out, same] at h

/-- Inside of a cluster every way costs nothing. -/
def Joined (N : Net) (l c : Nat → Nat) : Prop := ∀ u v, u ≤ N.n → v ≤ N.n → c u = c v →
  ∃ y : Choice, (∀ w, N.sees y w = (decide (u = w) ^^ decide (v = w))) ∧ ∀ e < N.m, y e = true → l e = 0 ∧ ¬ N.Between c e

/-- A set of edges without syndrome that goes out of the cluster `k` at three edges has a part without syndrome.  Both the part and the
rest use fewer edges between clusters, and edges that cost nothing. -/
theorem part {l c : Nat → Nat} {Z : Choice} {k e₀ e₁ e₂ : Nat} (joined : N.Joined l c) (even : ∀ v ≤ N.n, N.sees Z v = false)
    (h₀ : e₀ < N.m ∧ Z e₀ = true ∧ N.out c k e₀ = true) (h₁ : e₁ < N.m ∧ Z e₁ = true ∧ N.out c k e₁ = true)
    (h₂ : e₂ < N.m ∧ Z e₂ = true ∧ N.out c k e₂ = true) (d₁ : e₁ ≠ e₀) (d₂ : e₂ ≠ e₀) (d : e₂ ≠ e₁) :
    ∃ A y : Choice, (∀ v, N.sees (fun e => A e ^^ y e) v = false) ∧ (∀ e < N.m, A e = true → Z e = true ∧ N.Between c e) ∧
      (∀ e < N.m, y e = true → l e = 0 ∧ ¬ N.Between c e) ∧ (∃ e < N.m, A e = true) ∧
      ∃ e < N.m, Z e = true ∧ N.Between c e ∧ A e = false := by
  -- the ends of such an edge: `a` in the cluster and `u` outside
  have ends (e : Nat) (h : e < N.m) (o : N.out c k e = true) : ∃ a u, a ≤ N.n ∧ u ≤ N.n ∧ c a = k ∧ c u ≠ k ∧
      ∀ S : Nat → Bool, (S (N.one e) ^^ S (N.two e)) = (S a ^^ S u) := by
    unfold out at o
    by_cases i : c (N.one e) = k
    · exact ⟨_, _, N.one_le e h, N.two_le e h, i, by simpa [i] using o, fun _ => rfl⟩
    · exact ⟨_, _, N.two_le e h, N.one_le e h, by simpa [i] using o, i, fun _ => Bool.xor_comm _ _⟩
  obtain ⟨a, u, ha, hu, ka, ku, swap⟩ := ends e₀ h₀.1 h₀.2.2
  -- the nodes to which a way leads from `u` that does not touch the cluster
  let Way (v : Nat) (A y : Choice) : Prop := (∀ w, N.sees (fun e => A e ^^ y e) w = (decide (u = w) ^^ decide (v = w))) ∧
    (∀ e < N.m, A e = true → Z e = true ∧ N.Between c e ∧ N.out c k e = false) ∧ ∀ e < N.m, y e = true → l e = 0 ∧ ¬ N.Between c e
  let S (v : Nat) : Bool := @decide (∃ A y, Way v A y) (Classical.propDecidable _)
  have reached {v : Nat} : S v = true ↔ ∃ A y, Way v A y := @decide_eq_true_iff _ (Classical.propDecidable _)
  have start : S u = true := reached.2 ⟨quiet, quiet, fun w => by
    rw [sees_xor, sees_none]; simp, fun _ _ h => (nomatch h), fun _ _ h => (nomatch h)⟩
  have away {v : Nat} (hv : v ≤ N.n) (h : S v = true) : c v ≠ k := by
    intro kv
    obtain ⟨A, y, bd, hA, hy⟩ := reached.1 h
    have := sees_nodes (N := N) (x := fun e => A e ^^ y e) (S := fun v => decide (c v = k))
    rw [par_congr (g := fun w => (decide (c w = k) && decide (u = w)) ^^ (decide (c w = k) && decide (v = w)))
        fun w _ => by rw [bd w]; exact Bool.and_xor_distrib_left _ _ _,
      par_xor, par_pick (S := fun w => decide (c w = k)) (Nat.lt_succ_of_le hu), par_pick (S := fun w => decide (c w = k)) (Nat.lt_succ_of_le hv),
      par_congr (g := fun _ => false) fun e he => ?_, par_false] at this
    · simp [kv, ku] at this
    · have a' := hA e he
      have y' := hy e he
      unfold Between at y'; unfold out at a'
      cases p : A e <;> cases q : y e <;> simp_all
  have jump {v w : Nat} (hv : v ≤ N.n) (hw : w ≤ N.n) (same : c v = c w) (h : S v = true) : S w = true := by
    obtain ⟨A, y, bd, hA, hy⟩ := reached.1 h
    obtain ⟨z, bz, hz⟩ := joined v w hv hw same
    refine reached.2 ⟨A, fun e => y e ^^ z e, fun i => ?_, hA, fun e he t => ?_⟩
    · have : (fun e => A e ^^ (y e ^^ z e)) = fun e => (A e ^^ y e) ^^ z e := funext fun e => (Bool.xor_assoc _ _ _).symm
      rw [this, sees_xor, bd, bz]
      cases decide (u = i) <;> cases decide (v = i) <;> cases decide (w = i) <;> rfl
    · by_cases q : y e = true
      · exact hy e he q
      · exact hz e he (by simpa [q] using t)
  have cross {f v w : Nat} (hf : f < N.m) (z : Z f = true) (b : N.Between c f) (o : N.out c k f = false)
      (hs : ∀ i, (decide (N.one f = i) ^^ decide (N.two f = i)) = (decide (v = i) ^^ decide (w = i))) (h : S v = true) : S w = true := by
    obtain ⟨A, y, bd, hA, hy⟩ := reached.1 h
    refine reached.2 ⟨fun e => A e ^^ only f e, y, fun i => ?_, fun e he t => ?_, hy⟩
    · have : (fun e => (A e ^^ only f e) ^^ y e) = fun e => (A e ^^ y e) ^^ only f e :=
        funext fun e => by cases A e <;> cases only f e <;> cases y e <;> rfl
      rw [this, sees_xor, bd, sees_only hf, hs]
      cases decide (u = i) <;> cases decide (v = i) <;> cases decide (w = i) <;> rfl
    · by_cases q : A e = true
      · exact hA e he q
      · have : f = e := by simpa [q, only] using t
        exact this ▸ ⟨z, b, o⟩
  -- these nodes see an even number of edges, so a second edge leads from them into the cluster
  have sa : S a = false := by
    cases q : S a with
    | false => rfl
    | true => exact absurd ka (away ha q)
  obtain ⟨f, hf, zf, ff, sf⟩ : ∃ f < N.m, Z f = true ∧ f ≠ e₀ ∧ (S (N.one f) ^^ S (N.two f)) = true := by
    have all := sees_nodes (N := N) (x := Z) (S := S)
    rw [par_congr (g := fun _ => false) fun v hv => by rw [even v (Nat.le_of_lt_succ hv), Bool.and_false], par_false] at all
    have : par N.m (fun e => (Z e && (S (N.one e) ^^ S (N.two e))) ^^ (true && decide (e₀ = e))) = true := by
      rw [par_xor, ← all, par_pick (S := fun _ => true) h₀.1]; rfl
    obtain ⟨f, hf, t⟩ := par_true this
    have first : (Z e₀ && (S (N.one e₀) ^^ S (N.two e₀))) = true := by rw [h₀.2.1, swap S, sa, start]; rfl
    have ne : f ≠ e₀ := by rintro rfl; rw [first] at t; simp at t
    have : (Z f && (S (N.one f) ^^ S (N.two f))) = true := by simpa [ne.symm] using t
    have := Bool.and_eq_true_iff.1 this
    exact ⟨f, hf, this.1, ne, this.2⟩
  have bf : N.Between c f := by
    intro same
    have p := jump (N.one_le f hf) (N.two_le f hf) same
    have q := jump (N.two_le f hf) (N.one_le f hf) same.symm
    revert p q sf; cases S (N.one f) <;> cases S (N.two f) <;> simp
  have of : N.out c k f = true := by
    cases o : N.out c k f with
    | true => rfl
    | false =>
      have p := cross hf zf bf o (v := N.one f) (w := N.two f) fun _ => rfl
      have q := cross hf zf bf o (v := N.two f) (w := N.one f) fun _ => Bool.xor_comm _ _
      revert p q sf; cases S (N.one f) <;> cases S (N.two f) <;> simp
  obtain ⟨a', u', ha', hu', ka', ku', swap'⟩ := ends f hf of
  have su : S u' = true := by
    have sa' : S a' = false := by
      cases q : S a' with
      | false => rfl
      | true => exact absurd ka' (away ha' q)
    simpa [swap' S, sa'] using sf
  obtain ⟨A, y, bd, hA, hy⟩ := reached.1 su
  obtain ⟨z, bz, hz⟩ := joined a a' ha ha' (ka.trans ka'.symm)
  have no (e : Nat) (h : e < N.m) (o : N.out c k e = true) : A e = false := by
    cases q : A e with
    | false => rfl
    | true => have := (hA e h q).2.2; rw [o] at this; cases this
  refine ⟨fun e => (A e ^^ only e₀ e) ^^ only f e, fun e => y e ^^ z e, fun i => ?_, fun e he t => ?_, fun e he t => ?_, ⟨e₀, h₀.1, ?_⟩, ?_⟩
  · have : (fun e => ((A e ^^ only e₀ e) ^^ only f e) ^^ (y e ^^ z e)) = fun e => (((A e ^^ y e) ^^ only e₀ e) ^^ only f e) ^^ z e :=
      funext fun e => by cases A e <;> cases only e₀ e <;> cases only f e <;> cases y e <;> cases z e <;> rfl
    rw [this, sees_xor, sees_xor, sees_xor, bd, bz, sees_only h₀.1, sees_only hf, swap fun x => decide (x = i), swap' fun x => decide (x = i)]
    cases decide (u = i) <;> cases decide (u' = i) <;> cases decide (a = i) <;> cases decide (a' = i) <;> rfl
  · by_cases q : A e = true
    · exact ⟨(hA e he q).1, (hA e he q).2.1⟩
    · by_cases i : e₀ = e
      · exact i ▸ ⟨h₀.2.1, between_of_out h₀.2.2⟩
      · have : f = e := by simpa [q, i, only] using t
        exact this ▸ ⟨zf, bf⟩
  · by_cases q : y e = true
    · exact hy e he q
    · exact hz e he (by simpa [q] using t)
  · simp [no e₀ h₀.1 h₀.2.2, only, ff]
  · by_cases i : f = e₁
    · exact ⟨e₂, h₂.1, h₂.2.1, between_of_out h₂.2.2, by simp [no e₂ h₂.1 h₂.2.2, only, d₂.symm, i, d.symm]⟩
    · exact ⟨e₁, h₁.1, h₁.2.1, between_of_out h₁.2.2, by simp [no e₁ h₁.1 h₁.2.2, only, d₁.symm, i]⟩

/-- **A set of edges without syndrome that flips an observable can be made one that goes out of each cluster at most twice**, and that is
not longer.  `o` says which edges flip the observable. -/
theorem thin {l c : Nat → Nat} {o : Nat → Bool} (joined : N.Joined l c) {Z : Choice} (even : ∀ v ≤ N.n, N.sees Z v = false)
    (odd : par N.m (fun e => Z e && o e) = true) : ∃ X : Choice, (∀ v ≤ N.n, N.sees X v = false) ∧ par N.m (fun e => X e && o e) = true ∧
      N.length l X ≤ N.length l Z ∧ ∀ k, (tot N.m fun e => (X e && N.out c k e).toNat) ≤ 2 := by
  generalize most : (tot N.m fun e => (Z e && decide (N.Between c e)).toNat) = j
  induction j using Nat.strongRecOn generalizing Z with
  | ind j ih =>
    by_cases all : ∀ k, (tot N.m fun e => (Z e && N.out c k e).toNat) ≤ 2
    · exact ⟨Z, even, odd, Nat.le_refl _, all⟩
    obtain ⟨k, many⟩ := Classical.not_forall.1 all
    obtain ⟨e₀, h₀, t₀, more⟩ := tot_take (Nat.lt_of_not_le many)
    obtain ⟨e₁, h₁, t₁, more⟩ := tot_take (Nat.lt_of_succ_le more)
    obtain ⟨e₂, h₂, t₂, _⟩ := tot_take (Nat.lt_of_succ_le more)
    simp only [Bool.and_eq_true, decide_eq_true_eq] at t₀ t₁ t₂
    obtain ⟨A, y, zero, hA, hy, ⟨i, hi, inside⟩, ⟨i', hi', zi, bi, outside⟩⟩ :=
      part joined even ⟨h₀, t₀⟩ ⟨h₁, t₁.1⟩ ⟨h₂, t₂.1.1⟩ t₁.2 t₂.1.2 t₂.2
    have parts : (par N.m (fun e => (A e ^^ y e) && o e) ^^ par N.m (fun e => (Z e ^^ (A e ^^ y e)) && o e)) = true := by
      rw [← par_xor, ← odd]
      exact par_congr fun e _ => by cases A e <;> cases y e <;> cases Z e <;> cases o e <;> rfl
    by_cases first : par N.m (fun e => (A e ^^ y e) && o e) = true
    · obtain ⟨X, h, h', le, two⟩ := ih _ (by
        rw [← most]
        refine tot_lt (fun e he => ?_) hi' ?_
        · have := hA e he; have := hy e he
          cases p : A e <;> cases q : y e <;> simp_all
        · have := hy i' hi'
          cases q : y i' <;> simp_all) (fun v _ => zero v) first rfl
      refine ⟨X, h, h', Nat.le_trans le (tot_le_tot fun e he => ?_), two⟩
      have := hA e he; have := hy e he
      cases p : A e <;> cases q : y e <;> simp_all
    · obtain ⟨X, h, h', le, two⟩ := ih _ (by
        rw [← most]
        refine tot_lt (fun e he => ?_) hi ?_
        · have := hA e he; have := hy e he
          cases p : A e <;> cases q : y e <;> simp_all
        · have := hA i hi; have := hy i hi
          cases q : y i <;> simp_all) (Z := fun e => Z e ^^ (A e ^^ y e)) (fun v hv => by rw [sees_xor, even v hv, zero v]; rfl)
          (by simpa [Bool.not_eq_true _ ▸ first] using parts) rfl
      refine ⟨X, h, h', Nat.le_trans le (tot_le_tot fun e he => ?_), two⟩
      have := hA e he; have := hy e he
      cases p : A e <;> cases q : y e <;> simp_all

/-! ## Growing -/

/-- At how many of its ends an edge grows, if the clusters with `odd k = 1` grow. -/
def rate (N : Net) (c odd : Nat → Nat) (e : Nat) : Nat := if c (N.one e) = c (N.two e) then 0 else odd (c (N.one e)) + odd (c (N.two e))

theorem rate_sum {c odd : Nat → Nat} (clusters : ∀ v ≤ N.n, c v ≤ N.n) {e : Nat} (h : e < N.m) :
    N.rate c odd e = tot (N.n + 1) fun k => odd k * (N.out c k e).toNat := by
  have h₁ := clusters _ (N.one_le e h)
  have h₂ := clusters _ (N.two_le e h)
  unfold rate; split
  · rename_i same
    rw [tot_congr (g := fun _ => 0) fun k _ => by simp [out, same], tot_none]
  · rename_i ne
    rw [tot_congr (g := fun k => (if c (N.one e) = k then odd k else 0) + if c (N.two e) = k then odd k else 0) fun k _ => ?_, tot_add,
      tot_one' (Nat.lt_succ_of_le h₁), tot_one' (Nat.lt_succ_of_le h₂)]
    unfold out
    by_cases p : c (N.one e) = k <;> by_cases q : c (N.two e) = k <;> simp [p, q]
    exact absurd (p.trans q.symm) ne

theorem length_grown {l l' c odd : Nat → Nat} {a : Nat} (clusters : ∀ v ≤ N.n, c v ≤ N.n) (grown : ∀ e < N.m, l e = l' e + a * N.rate c odd e)
    (X : Choice) : N.length l X = N.length l' X + a * tot (N.n + 1) fun k => odd k * tot N.m fun e => (X e && N.out c k e).toNat := by
  simp only [← tot_mul]
  rw [← tot_swap (m := N.m) (n := N.n + 1) (f := fun e k => a * (odd k * (X e && N.out c k e).toNat))]
  unfold length
  rw [← tot_add]
  refine tot_congr fun e he => ?_
  rw [tot_mul]
  cases p : X e with
  | false => simp [tot_none]
  | true => simp only [if_true, Bool.true_and, ← rate_sum clusters he, grown e he]

/-- **If the edges at some clusters become shorter by `a`, a set of edges without syndrome that flips an observable becomes shorter by at
most `2·a` for each of these clusters.** -/
theorem short {l l' c odd : Nat → Nat} {o : Nat → Bool} {a D : Nat} (joined : N.Joined l' c) (clusters : ∀ v ≤ N.n, c v ≤ N.n)
    (grown : ∀ e < N.m, l e = l' e + a * N.rate c odd e)
    (all : ∀ Z : Choice, (∀ v ≤ N.n, N.sees Z v = false) → par N.m (fun e => Z e && o e) = true → D ≤ N.length l Z)
    {Z : Choice} (even : ∀ v ≤ N.n, N.sees Z v = false) (flips : par N.m (fun e => Z e && o e) = true) :
    D ≤ N.length l' Z + 2 * (a * tot (N.n + 1) odd) := by
  obtain ⟨X, h, h', le, two⟩ := thin joined even flips
  have := all X h h'
  rw [length_grown clusters grown] at this
  have : tot (N.n + 1) (fun k => odd k * tot N.m fun e => (X e && N.out c k e).toNat) ≤ 2 * tot (N.n + 1) odd := by
    rw [← tot_mul]
    exact tot_le_tot fun k _ => Nat.mul_comm 2 _ ▸ Nat.mul_le_mul_left _ (two k)
  have := Nat.mul_le_mul_left a this
  rw [Nat.mul_left_comm] at this
  omega

/-- **If an odd number of the errors go out of each of these clusters, the errors become shorter by at least `a` for each one.** -/
theorem errors {l l' c odd : Nat → Nat} {a : Nat} (clusters : ∀ v ≤ N.n, c v ≤ N.n) (grown : ∀ e < N.m, l e = l' e + a * N.rate c odd e)
    {E : Choice} (out : ∀ k ≤ N.n, odd k ≠ 0 → par N.m (fun e => E e && N.out c k e) = true) :
    N.length l' E + a * tot (N.n + 1) odd ≤ N.length l E := by
  rw [length_grown clusters grown]
  refine Nat.add_le_add_left (Nat.mul_le_mul_left a (tot_le_tot fun k hk => ?_)) _
  by_cases z : odd k = 0
  · omega
  · obtain ⟨e, he, t⟩ := par_true (out k (Nat.le_of_lt_succ hk) z)
    have : 0 < tot N.m fun e => (E e && N.out c k e).toNat :=
      tot_none (m := N.m) ▸ tot_lt (fun _ _ => Nat.zero_le _) he (by simp only [t]; decide)
    exact Nat.le_mul_of_pos_right _ this

end Net
end DecoderProof
