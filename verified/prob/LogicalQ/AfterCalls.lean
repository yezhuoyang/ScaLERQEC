import LogicalQ.RepeatRules
/-!
# A call after other calls with errors

After a call with errors nobody knows the values of the checks, but each of them is still 1 or −1.  So if two calls do the same for all these values, they do it after any number of other calls.

* `signed_through`: if an operator goes back through a call to itself, then it is 1 or −1 after the call if it was before, whatever the errors are.
* `Model.after_like`: a part of a program does the same from two places with the same state, and what it says about its own results has the same probability.
-/
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

/-! ## Operators that are 1 or −1 -/

/-- `Q` is 1 or −1 in this state. -/
def Signed (Q : Product) (ψ : Clifford.State) : Prop := ∃ s, Stabilized Q s ψ

/-- No operation of this kind looks at a result. -/
def Blind : Op → Bool
  | .feedback .. => false
  | _ => true

/-- What `Q` after these operations is before them, up to its sign -/
def through : List Op → Product → Option Product
  | [], Q => some Q
  | op :: c, Q => bif Blind op then (through c Q).bind fun R => (Back.stepBack op false R).map (·.1) else none

theorem signed_op {n : ℕ} {op : Op} {p : Pos} {b b' : Branch} {P Q : Product} {e : Bool} (hop : op.physical n) (blind : Blind op = true) (d : Q.distinct) (low : ∀ a ∈ Q, a.qubit < n)
    (h : Back.stepBack op false Q = some (P, e)) (before : Signed P b.state) (hb : b' ∈ op.act 0 p b) : Signed Q b'.state := by
  obtain ⟨-, -, flow⟩ := Back.stepBack_right (p := p) hop d low h
  obtain ⟨s, hs⟩ := before
  -- results that are not there yet are 0
  have := flow.holds 0 ⟨fun m => decide (m < p.recs) && b.recs m, b.out, b.state⟩ (fun m hm => by simp [Nat.not_lt.2 hm]) s hs
  have all : ∀ b'' ∈ op.act 0 p ⟨fun m => decide (m < p.recs) && b.recs m, b.out, b.state⟩, Signed Q b''.state := fun b'' hb'' => ⟨_, this b'' (by simpa [Clifford.branches] using hb'')⟩
  cases op <;> simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hb all
  case measure => rcases hb with rfl | rfl <;> [exact all.1; exact all.2]
  case reset => rcases hb with rfl | rfl <;> [exact all.1; exact all.2]
  case feedback => cases blind
  all_goals subst hb; exact all

/-- **An operator stays 1 or −1** if it goes back through the operations to one that is 1 or −1, whatever the errors are. -/
theorem signed_through {n : ℕ} {Q : Product} (d : Q.distinct) (low : ∀ a ∈ Q, a.qubit < n) : ∀ {c : List Op}, (∀ op ∈ c, op.physical n) → ∀ {P : Product}, through (ideal c) Q = some P →
    (P.distinct ∧ ∀ a ∈ P, a.qubit < n) ∧ ∀ (p : Pos) (b : Branch), Signed P b.state → ∀ b' ∈ Clifford.branches 0 c p b, Signed Q b'.state
  | [], _, P, h => by
    obtain rfl := Option.some.inj h
    exact ⟨⟨d, low⟩, fun p b hb b' hb' => by rw [List.mem_singleton.1 hb']; exact hb⟩
  | op :: c, hc, P, h => by
    have one := hc op List.mem_cons_self
    have rest : ∀ o ∈ c, o.physical n := fun o ho => hc o (List.mem_cons_of_mem _ ho)
    by_cases fault : op.isFault = true
    · rw [show ideal (op :: c) = ideal c by simp [ideal, fault]] at h
      obtain ⟨fine, all⟩ := signed_through d low rest h
      refine ⟨fine, fun p b hb b' hb' => ?_⟩
      rw [Clifford.branches, List.mem_flatMap] at hb'
      obtain ⟨b₁, h1, h2⟩ := hb'
      refine all _ b₁ ?_ b' h2
      cases op <;> simp only [Op.isFault, Bool.false_eq_true] at fault
      case pos.error E =>
        rw [List.mem_singleton.1 h1]
        obtain ⟨s, hs⟩ := hb
        refine ⟨s ^^ P.anti (Frame.ofProduct E), ?_⟩
        show P.act (E.act b.state) = scale _ (E.act b.state)
        rw [product_anti fine.2 one.2, hs, Product.act_scale, scale_scale]
        congr 1
        cases s <;> cases P.anti (Frame.ofProduct E) <;> rfl
      case pos.flip => rw [List.mem_singleton.1 h1]; exact hb
    · rw [show ideal (op :: c) = op :: ideal c by simp [ideal, fault], through] at h
      cases blind : Blind op <;> rw [blind] at h <;> [cases h; skip]
      obtain ⟨R, h1, h⟩ := Option.bind_eq_some_iff.1 h
      obtain ⟨⟨P', e⟩, h2, rfl⟩ := Option.map_eq_some_iff.1 h
      obtain ⟨fine, all⟩ := signed_through d low rest h1
      obtain ⟨d', low', -⟩ := Back.stepBack_right (p := {}) one fine.1 fine.2 h2
      refine ⟨⟨d', low'⟩, fun p b hb b' hb' => ?_⟩
      rw [Clifford.branches, List.mem_flatMap] at hb'
      obtain ⟨b₁, h3, h4⟩ := hb'
      exact all _ b₁ (signed_op one blind fine.1 fine.2 h2 hb h3) b' h4

/-- Results that are not there yet are 0, also after errors. -/
theorem later_zero : ∀ {c : List Op} {p : Pos} {b : Branch}, 0 < p.recs → (∀ m, p.recs ≤ m → b.recs m = false) → ∀ b' ∈ Clifford.branches 0 c p b, ∀ m, (after c p).recs ≤ m → b'.recs m = false
  | [], p, b, _, zero, b', hb', m, hm => by rw [List.mem_singleton.1 hb']; exact zero m hm
  | op :: c, p, b, p0, zero, b', hb', m, hm => by
    rw [Clifford.branches, List.mem_flatMap] at hb'
    obtain ⟨b₁, h1, h2⟩ := hb'
    have more : p.recs ≤ (op.next p).recs := by cases op <;> simp [Op.next]
    refine later_zero (lt_of_lt_of_le p0 more) (fun m hm => ?_) b' h2 m hm
    have old := zero m (more.trans hm)
    cases op <;> simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at h1
    case measure => rcases h1 with rfl | rfl <;> simp only [Branch.measure, toggle, only, old, Op.next] at hm ⊢ <;> rw [decide_eq_false (by omega)] <;> rfl
    case pad => subst h1; simp only [toggle, only, old, Op.next] at hm ⊢; rw [decide_eq_false (by omega)]; rfl
    case reset => rcases h1 with rfl | rfl <;> exact old
    case flip => subst h1; simp only [toggle, only, old, Op.next] at hm ⊢; rw [decide_eq_false (by omega)]; rfl
    all_goals subst h1; exact old

/-- **All these operators are the same before and after the operations**, up to their signs. -/
def keepsSigns (n : ℕ) (K : List Product) (c : List Op) : Bool := K.all fun Q => decide (Q.distinct = true ∧ ∀ a ∈ Q, a.qubit < n) && (through c Q).any fun P => P.isPerm Q

/-- The errors in these operations change each of these operators at most by a sign. -/
def Steady (n : ℕ) (K : List Product) (c : List Op) : Prop := ∀ c' : List Op, (∀ op ∈ c', op.physical n) → ideal c' = c → ∀ (p : Pos) (b : Branch), (∀ Q ∈ K, Signed Q b.state) →
  ∀ b' ∈ Clifford.branches 0 c' p b, ∀ Q ∈ K, Signed Q b'.state
theorem Steady.of {n : ℕ} {K : List Product} {c : List Op} (keeps : keepsSigns n K c = true) : Steady n K c := fun c' hc is p b signed b' hb' Q hQ => by
  have one := List.all_eq_true.1 keeps Q hQ
  rw [Bool.and_eq_true, decide_eq_true_eq] at one
  obtain ⟨⟨d, low⟩, one⟩ := one
  obtain ⟨P, found, perm⟩ := (Option.any_eq_true _ _).1 one
  rw [List.isPerm_iff] at perm
  rw [← is] at found
  obtain ⟨⟨d', -⟩, all⟩ := signed_through d low hc found
  refine all p b ?_ b' hb'
  obtain ⟨s, hs⟩ := signed Q hQ
  exact ⟨s, by rw [Stabilized, Back.act_perm perm d']; exact hs⟩
theorem Steady.append {n : ℕ} {K : List Product} {c₁ c₂ : List Op} (h₁ : Steady n K c₁) (h₂ : Steady n K c₂) : Steady n K (c₁ ++ c₂) := fun c' hc is p b signed b' hb' => by
  obtain ⟨l₁, l₂, rfl, is₁, is₂⟩ := List.filter_eq_append_iff.1 is
  rw [branches_append, List.mem_flatMap] at hb'
  obtain ⟨b₁, h1, h2⟩ := hb'
  exact h₂ l₂ (fun o ho => hc o (List.mem_append_right _ ho)) is₂ _ b₁ (h₁ l₁ (fun o ho => hc o (List.mem_append_left _ ho)) is₁ p b signed b₁ h1) b' h2

/-! ## A part that runs later -/

/-- The same state, and the same results after the first `k` and the first `k'` -/
structure Like (k k' : ℕ) (b b' : Branch) : Prop where
  state : b.state = b'.state
  recs : ∀ m, b.recs (k + m) = b'.recs (k' + m)

theorem like_act {k k' : ℕ} (k0 : 0 < k) (k0' : 0 < k') {op : Op} (blind : Blind op = true) {t d d' : ℕ} {b b' : Branch} (h : Like k k' b b') :
    List.Forall₂ (Like k k') (op.act 0 ⟨k + t, d⟩ b) (op.act 0 ⟨k' + t, d'⟩ b') := by
  have one (j m : ℕ) (v : Bool) : toggle b.recs (k + j) v (k + m) = toggle b'.recs (k' + j) v (k' + m) := by simp only [toggle, only, h.recs, Nat.add_left_cancel_iff]
  cases op <;> simp only [Op.act, List.forall₂_cons, List.Forall₂.nil, and_true]
  case measure => exact ⟨⟨by simp only [Branch.measure, h.state], fun m => one _ _ _⟩, ⟨by simp only [Branch.measure, h.state], fun m => one _ _ _⟩⟩
  case reset => exact ⟨⟨by simp only [Branch.reset, h.state], h.recs⟩, ⟨by simp only [Branch.reset, h.state], h.recs⟩⟩
  case pad => exact ⟨h.state, fun m => one _ _ _⟩
  case feedback => cases blind
  case flip =>
    refine ⟨h.state, fun m => ?_⟩
    cases t with
    | zero =>
      have (r : ℕ → Bool) (q : ℕ) (q0 : 0 < q) : toggle r (q + 0 - 1) true (q + m) = r (q + m) := by simp only [toggle, only]; rw [decide_eq_false (by omega)]; simp
      exact (this _ k k0).trans ((h.recs m).trans (this _ k' k0').symm)
    | succ t => exact one t m true
  all_goals exact ⟨by simp only [h.state], h.recs⟩

theorem like_branches {k k' : ℕ} (k0 : 0 < k) (k0' : 0 < k') : ∀ {c : List Op}, (∀ op ∈ c, Blind op = true) → ∀ {t d d' : ℕ} {b b' : Branch}, Like k k' b b' →
    List.Forall₂ (Like k k') (Clifford.branches 0 c ⟨k + t, d⟩ b) (Clifford.branches 0 c ⟨k' + t, d'⟩ b')
  | [], _, _, _, _, _, _, h => .cons h .nil
  | op :: c, blind, t, d, d', b, b', h => by
    have next : ∃ t' e e', op.next ⟨k + t, d⟩ = ⟨k + t', e⟩ ∧ op.next ⟨k' + t, d'⟩ = ⟨k' + t', e'⟩ := by
      cases op <;> first | exact ⟨t, _, _, rfl, rfl⟩ | exact ⟨t + 1, _, _, rfl, rfl⟩
    obtain ⟨t', e, e', h1, h2⟩ := next
    rw [Clifford.branches, Clifford.branches, h1, h2]
    refine flat (like_act k0 k0' (blind op List.mem_cons_self) h) fun x y h => like_branches k0 k0' (fun o ho => blind o (List.mem_cons_of_mem _ ho)) h
where
  flat {l l' : List Branch} {f g : Branch → List Branch} (h : List.Forall₂ (Like k k') l l') (each : ∀ x y, Like k k' x y → List.Forall₂ (Like k k') (f x) (g y)) :
      List.Forall₂ (Like k k') (l.flatMap f) (l'.flatMap g) := by
    induction h with
    | nil => exact .nil
    | cons h _ ih => rw [List.flatMap_cons, List.flatMap_cons]; exact List.rel_append (each _ _ h) ih

theorem average_like {n k k' : ℕ} {f f' : Branch → ℝ} (same : ∀ b b', Like k k' b b' → f b = f' b') {l l' : List Branch} (h : List.Forall₂ (Like k k') l l') : average n l f = average n l' f' := by
  have : (l.map fun b => (norm n b.state : ℝ) * f b) = l'.map (fun b => (norm n b.state : ℝ) * f' b) ∧ (l.map fun b => (norm n b.state : ℝ)) = l'.map fun b => (norm n b.state : ℝ) := by
    induction h with
    | nil => exact ⟨rfl, rfl⟩
    | cons h _ ih => simp only [List.map_cons, ih.1, ih.2, same _ _ h, h.state, and_self]
  rw [average, average, this.1, this.2]

theorem blind_errors {n : ℕ} (E : Errors) : ∀ {c : List Step} (_ : ∀ op ∈ allOps c, Blind op = true) (i : ℕ), ∀ op ∈ withErrors n E i c, Blind op = true := by
  have errors (g : Gap) : ∀ op ∈ errorsAt E g n, Blind op = true := fun op hop => by
    simp only [errorsAt, List.mem_flatMap, List.mem_append] at hop
    obtain ⟨q, -, h | h⟩ := hop <;> split_ifs at h <;> simp only [List.mem_singleton, List.not_mem_nil] at h <;> subst h <;> rfl
  have misread (i : ℕ) : ∀ {c : List Op} (_ : ∀ op ∈ c, Blind op = true) (j : ℕ), ∀ op ∈ misread E i j c, Blind op = true := fun {c} => by
    induction c with
    | nil => intro _ _ op hop; cases hop
    | cons o c ih =>
      intro h j op hop
      have rest : ∀ op ∈ c, Blind op = true := fun op hop => h op (List.mem_cons_of_mem _ hop)
      cases o with
      | measure neg P =>
        simp only [Noise.misread, List.mem_cons, List.mem_append] at hop
        rcases hop with rfl | hop | hop
        · rfl
        · split_ifs at hop <;> simp only [List.mem_singleton, List.not_mem_nil] at hop; subst hop; rfl
        · exact ih rest _ op hop
      | _ =>
        simp only [Noise.misread, List.mem_cons] at hop
        rcases hop with rfl | hop
        · exact h _ List.mem_cons_self
        · exact ih rest _ op hop
  intro c
  induction c with
  | nil => exact fun _ i => errors _
  | cons s c ih =>
    intro h i op hop
    rw [allOps_cons] at h
    simp only [List.mem_append] at h
    simp only [Noise.withErrors, List.mem_append] at hop
    rcases hop with hop | hop | hop | hop | hop
    · exact errors _ op hop
    · exact misread i (fun o ho => h o (.inl ho)) 0 op hop
    · exact errors _ op hop
    · exact h op (.inr (.inl hop))
    · exact ih (fun o ho => h o (.inr (.inr ho))) _ op hop

section
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {a : Straight}

/-- **From two places with the same state** a part has the same mean, if `f` is about its results and the state alone. -/
theorem Model.after_like (blind : ∀ op ∈ allOps a.does, Blind op = true) {k k' d d' : ℕ} (k0 : 0 < k) (k0' : 0 < k') {b b' : Branch} (h : Like k k' b b') {f f' : Branch → ℝ}
    (same : ∀ b b', Like k k' b b' → f b = f' b') : M.after V resting n a ⟨k, d⟩ b f = M.after V resting n a ⟨k', d'⟩ b' f' :=
  meanOver_congr _ fun E _ => average_like same (like_branches (t := 0) k0 k0' (blind_errors E blind 0) h)

/-- After a part that changes some operators at most by a sign, these are still 1 or −1, and later results are still 0. -/
theorem Model.after_signed (ha : a.Right n) {K : List Product} (steady : Steady n K (allOps a.does)) {p : Pos} {b : Branch} (p0 : 0 < p.recs) (zero : ∀ m, p.recs ≤ m → b.recs m = false)
    (signed : ∀ Q ∈ K, Signed Q b.state) {f g : Branch → ℝ}
    (h : ∀ b', norm n b'.state ≠ 0 → (∀ m, (Clifford.after (allOps a.does) p).recs ≤ m → b'.recs m = false) → (∀ Q ∈ K, Signed Q b'.state) → f b' = g b') : M.after V resting n a p b f = M.after V resting n a p b g :=
  meanOver_congr _ fun E _ => average_congr fun b' hb' h0 => h b' h0 (fun m hm => later_zero p0 zero b' hb' m (by rw [ha.after]; exact hm))
    (steady _ (ha.physical E 0) (ideal_withErrors (fun op hop => (ha op hop).1) E 0) p b signed b' hb')

/-! ## Sums with both signs -/

theorem average_most (l : List Branch) {f : Branch → ℝ} {B : ℝ} (h : ∀ b, |f b| ≤ B) : |average n l f| ≤ B := by
  have B0 : 0 ≤ B := (abs_nonneg _).trans (h ⟨fun _ => false, fun _ => false, fun _ => 0⟩)
  have minus : average n l (fun b => (-1) * f b) = (-1) * average n l f := by simp only [average, mul_left_comm _ (-1 : ℝ), List.sum_map_mul_left, mul_div_assoc]
  exact abs_le.2 ⟨by have := average_le (n := n) l B0 (f := fun b => (-1) * f b) fun b => by linarith [neg_le_abs (f b), h b]
                     rw [minus] at this; linarith, average_le l B0 fun b => (le_abs_self _).trans (h b)⟩
theorem Model.after_plus {p : Pos} {b : Branch} {f g : Branch → ℝ} {B B' : ℝ} (hf : ∀ b, |f b| ≤ B) (hg : ∀ b, |g b| ≤ B') :
    M.after V resting n a p b (fun b => f b + g b) = M.after V resting n a p b f + M.after V resting n a p b g := by
  have summable {f : Branch → ℝ} {B : ℝ} (hf : ∀ b, |f b| ≤ B) : Summable fun E => (M.errors V resting a.circuit E).toReal * average n (Clifford.branches 0 (withErrors n E 0 a.does) p b) f :=
    ((summable_real _).mul_right B).of_norm_bounded fun E => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg ENNReal.toReal_nonneg]
      exact mul_le_mul_of_nonneg_left (average_most _ hf) ENNReal.toReal_nonneg
  simp only [Model.after, average_add, mul_add]
  exact (summable hf).tsum_add (summable hg)
theorem Model.after_mono {p : Pos} {b : Branch} {f g : Branch → ℝ} {B B' : ℝ} (hf : ∀ b, |f b| ≤ B) (hg : ∀ b, |g b| ≤ B') (le : ∀ b, f b ≤ g b) : M.after V resting n a p b f ≤ M.after V resting n a p b g := by
  have := Model.after_plus (M := M) (V := V) (resting := resting) (n := n) (a := a) (p := p) (b := b) hf (g := fun b => g b - f b) (B' := B' + B) fun b => (abs_sub _ _).trans (add_le_add (hg b) (hf b))
  simp only [add_sub_cancel] at this
  rw [this]
  exact le_add_of_nonneg_right (Model.after_nonneg fun b => sub_nonneg.2 (le b))
/-- A sum of multiples of events -/
theorem Model.after_events {α : Type*} (φ : α → Branch → Bool) (k : α → ℝ) {p : Pos} {b : Branch} : ∀ l : List α,
    (∃ B, ∀ b, |(l.map fun x => k x * if φ x b then 1 else 0).sum| ≤ B) ∧
      M.after V resting n a p b (fun b => (l.map fun x => k x * if φ x b then 1 else 0).sum) = (l.map fun x => k x * M.after V resting n a p b fun b => if φ x b then 1 else 0).sum
  | [] => ⟨⟨0, by simp⟩, Model.after_zero⟩
  | x :: l => by
    obtain ⟨⟨B, bound⟩, ih⟩ := Model.after_events φ k (p := p) (b := b) l
    have one : ∀ b, |k x * if φ x b then (1 : ℝ) else 0| ≤ |k x| := fun b => by split_ifs <;> simp
    simp only [List.map_cons, List.sum_cons]
    exact ⟨⟨|k x| + B, fun b => (abs_add_le _ _).trans (add_le_add (one b) (bound b))⟩, by rw [Model.after_plus one bound, ih, Model.after_mul]⟩
end

/-! ## All signs at once -/

/-- The sign of each operator is a bit of its own. -/
def signsOf (K : List Product) : SignSums := K.zipIdx.map fun x => (x.1, ⟨2 ^ x.2, false⟩)

theorem signsOf_length (K : List Product) : (signsOf K).length = K.length := by simp [signsOf]

/-- **Whatever the signs are**, they are one case of `signsOf`. -/
theorem signed_start {n : ℕ} {K : List Product} {ψ : Clifford.State} (hn : norm n ψ ≠ 0) (signed : ∀ Q ∈ K, Signed Q ψ) : ∃ x : List Bool, ((signsOf K).at K.length x).Of n ψ := by
  classical
  let s (Q : Product) : Bool := if h : Signed Q ψ then h.choose else false
  refine ⟨K.map s, hn, fun y hy => ?_⟩
  obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hy
  obtain ⟨⟨Q, i⟩, hQ, rfl⟩ := List.mem_map.1 hz
  obtain ⟨hi, e⟩ := List.getElem?_eq_some_iff.1 (List.mem_zipIdx_iff_getElem?.1 hQ)
  have mem : Q ∈ K := List.mem_of_getElem e
  have bit : SignSum.at K.length (K.map s) ⟨2 ^ i, false⟩ = s Q := by
    rw [SignSum.at_eq, Bool.false_xor]
    have (l : List ℕ) (nodup : l.Nodup) : l.foldr (fun j b => ((2 ^ i).testBit j && (K.map s).getD j false) ^^ b) false = (decide (i ∈ l) && (K.map s).getD i false) := by
      induction l with
      | nil => rfl
      | cons j l ih =>
        rw [List.nodup_cons] at nodup
        rw [List.foldr_cons, ih nodup.2, Nat.testBit_two_pow]
        by_cases h : i = j
        · subst h; simp [nodup.1]
        · simp [h]
    rw [this _ List.nodup_range, decide_eq_true (List.mem_range.2 hi), Bool.true_and, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi, e]; rfl
  show Stabilized Q (SignSum.at K.length (K.map s) ⟨2 ^ i, false⟩) ψ
  rw [bit, show s Q = (signed Q mem).choose from dif_pos (signed Q mem)]
  exact (signed Q mem).choose_spec
end LogicalQ.Noise
