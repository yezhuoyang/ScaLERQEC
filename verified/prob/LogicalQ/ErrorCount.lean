import LogicalQ.FinalState
import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
import Mathlib.Algebra.Polynomial.Roots
/-!
# How many places have an error

`{known} circuit ∥ noise {ℙ[φ | |T| = k] = r}`: the probability of an event, given that the noise puts errors at exactly `k` places.

**`T` is the set of the places at which the noise does something** (`hit`).  It comes from the noise itself, before anybody asks what the errors do to the state: `T` is defined for
every noise, and a place with `X`, one with `Y` and one with a wrong result count one each.  A place is one operation, one idle qubit, or one qubit at `at round`.  Two errors that undo
each other are two.

The theorem here (`Model.share_of_rates`) is only about noise with at most one kind of error at each place, and with the same rate `p` at all places that have one (`Model.kindAt`), such as
`Flip(p)`: then `T` says all that has happened.  For other noise nothing is claimed.

The proof: with `n` such places, both the rate of the program and the one of the logic are `Σ cₖ·pᵏ·(1 − p)ⁿ⁻ᵏ`.  They are equal for all small `p`, so they have the same numbers `cₖ`, and
`ℙ[φ | |T| = k] = cₖ/(n choose k)`.  There is no `p` in it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford ScalerProb Finset
open scoped ENNReal

/-! ## What the condition means -/

open Classical in
/-- **`T`**: the places at which something happens. -/
noncomputable def hit {n : ℕ} (f : Fin n → Event) : Finset (Fin n) := univ.filter fun i => f i ≠ []

open Classical in
/-- **`ℙ[φ | |T| = k] = ℙ[φ ∧ |T| = k] / ℙ[|T| = k]` is `r`**, for each state with the known values, where `ℙ[|T| = k]` is not 0.  Everything else is as in `Model.Ends`. -/
def Model.Share (M : Model) (resting : List ℕ) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (V : Values) (Ps : List Product)
    (φ : (ℕ → Bool) → List Bool → Prop) (k : ℕ) (r : ℝ) : Prop :=
  ∃ c, steps given (clean circuit) = some c ∧ together Ps = true ∧ ∀ ψ, start.Of n ψ → ∀ results,
    let S := placed resting (clean circuit)
    let μ := M.noise V (Placed.sites S) results
    let both := ∑' f, (μ f).toReal * if (hit f).card = k then (born n Ps φ (finalState n start c (Placed.all S f) ψ) : ℝ) else 0
    let all := ∑' f, (μ f).toReal * if (hit f).card = k then 1 else 0
    0 < all ∧ both / all = r

/-! ## Noise with one kind of error at each place -/

section Sum
variable {A B : Type*}

/-- A sum over a law that has only the points `s`. -/
theorem tsum_points [DecidableEq A] (P : PMF A) (s : Finset A) (h : ∀ a, P a ≠ 0 → a ∈ s) (g : A → ℝ) : ∑' a, (P a).toReal * g a = ∑ a ∈ s, (P a).toReal * g a :=
  tsum_eq_sum fun a ha => by rw [show P a = 0 from by_contra fun ne => ha (h a ne)]; simp

theorem tsum_map (P : PMF A) (s : Finset A) (h : ∀ a, P a ≠ 0 → a ∈ s) (F : A → B) (g : B → ℝ) :
    ∑' b, (P.map F b).toReal * g b = ∑' a, (P a).toReal * g (F a) := by
  classical
  rw [tsum_points P s h, tsum_points (P.map F) (s.image F) fun b hb => ?_]
  · simp only [← sum_law, tsum_points P s h, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a ha => ?_
    rw [Finset.sum_eq_single (F a)]
    · simp
    · intro b _ ne; simp [Ne.symm ne]
    · intro no; exact absurd (Finset.mem_image_of_mem F ha) no
  · obtain ⟨a, ha, rfl⟩ := (PMF.mem_support_map_iff F P b).1 hb
    exact Finset.mem_image_of_mem F (h a ha)
end Sum

/-- With probability `t` this event, otherwise nothing; `none`: always nothing. -/
def IsKind (P : PMF Event) (e : Option Event) (t : ℝ) : Prop := match e with
  | none => P = PMF.pure []
  | some e => e ≠ [] ∧ (P e).toReal = t ∧ (P []).toReal = 1 - t ∧ ∀ x, P x ≠ 0 → x = e ∨ x = []

section Independent
variable {n : ℕ} (e : Fin n → Option Event)

/-- The places that can have an error -/
def able : Finset (Fin n) := univ.filter fun i => (e i).isSome
/-- What happens if the places in `T` have their errors. -/
def happen (T : Finset (Fin n)) (i : Fin n) : Event := if i ∈ T then (e i).getD [] else []

variable {e} {P : Fin n → PMF Event} {t : ℝ} (is : ∀ i, IsKind (P i) (e i) t)
include is

theorem hit_happen {T : Finset (Fin n)} (hT : T ⊆ able e) : hit (happen e T) = T := by
  classical
  ext i
  simp only [hit, happen, mem_filter, mem_univ, true_and]
  constructor
  · intro h; by_contra no; simp [no] at h
  · intro h
    have some' := hT h
    simp only [able, mem_filter, mem_univ, true_and] at some'
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.1 some'
    have := is i
    rw [hx] at this
    simp [h, hx, this.1]

/-- Nothing else can happen. -/
theorem happen_of {f : Fin n → Event} (h : indep P f ≠ 0) : hit f ⊆ able e ∧ f = happen e (hit f) := by
  classical
  have one : ∀ i, f i = [] ∨ (e i).isSome ∧ f i = (e i).getD [] := fun i => by
    have hi := indep_support h i
    have := is i
    cases hx : e i with
    | none => rw [hx] at this; rw [show P i = PMF.pure [] from this, PMF.pure_apply] at hi; left; by_contra no; simp [no] at hi
    | some x => rw [hx] at this; exact (this.2.2.2 _ hi).symm.imp id fun h => ⟨rfl, h⟩
  constructor
  · intro i hi
    simp only [hit, mem_filter, mem_univ, true_and] at hi
    simpa [able] using ((one i).resolve_left hi).1
  · funext i
    by_cases hi : f i = []
    · simp [happen, hit, hi]
    · rw [happen, if_pos (by simpa [hit] using hi)]; exact ((one i).resolve_left hi).2

theorem prob_happen {T : Finset (Fin n)} (hT : T ⊆ able e) : (indep P (happen e T)).toReal = t ^ T.card * (1 - t) ^ ((able e).card - T.card) := by
  classical
  rw [indep_apply, ENNReal.toReal_prod]
  have each : ∀ i, (P i (happen e T i)).toReal = (if i ∈ T then t else 1) * if i ∈ able e \ T then 1 - t else 1 := fun i => by
    have := is i
    cases hx : e i with
    | none =>
      have no : i ∉ able e := by simp [able, hx]
      rw [hx] at this
      have out : i ∉ T := fun h => no (hT h)
      rw [show P i = PMF.pure [] from this]
      simp [happen, no, out]
    | some x =>
      have yes : i ∈ able e := by simp [able, hx]
      rw [hx] at this
      by_cases h : i ∈ T
      · simp [happen, h, hx, this.2.1]
      · simp [happen, h, yes, this.2.2.1]
  rw [Finset.prod_congr rfl fun i _ => each i, Finset.prod_mul_distrib, Finset.prod_ite_mem, Finset.prod_ite_mem, univ_inter, univ_inter, prod_const, prod_const,
    card_sdiff_of_subset hT]

open Classical in
/-- The points of the law -/
theorem indep_points (f : Fin n → Event) (h : indep P f ≠ 0) : f ∈ (able e).powerset.image (happen e) :=
  mem_image.2 ⟨hit f, mem_powerset.2 (happen_of is h).1, (happen_of is h).2.symm⟩

/-- **A sum over all that can happen**, by the number of places with an error. -/
theorem sum_happen (g : (Fin n → Event) → ℝ) : ∑' f, (indep P f).toReal * g f =
    ∑ k ∈ range ((able e).card + 1), (∑ T ∈ powersetCard k (able e), g (happen e T)) * (t ^ k * (1 - t) ^ ((able e).card - k)) := by
  classical
  rw [tsum_points _ _ (indep_points is), sum_image fun S hS T hT same => ?_, sum_powerset]
  · refine sum_congr rfl fun k _ => ?_
    rw [sum_mul]
    refine sum_congr rfl fun T hT => ?_
    obtain ⟨sub, card⟩ := mem_powersetCard.1 hT
    rw [prob_happen is sub, card, mul_comm]
  · rw [← hit_happen is (mem_powerset.1 hS), same, hit_happen is (mem_powerset.1 hT)]

open Classical in
/-- The same with exactly `k` of them -/
theorem sum_just (g : (Fin n → Event) → ℝ) {k : ℕ} (hk : k ≤ (able e).card) : ∑' f, ((indep P f).toReal * if (hit f).card = k then g f else 0) =
    (∑ T ∈ powersetCard k (able e), g (happen e T)) * (t ^ k * (1 - t) ^ ((able e).card - k)) := by
  rw [sum_happen is, sum_eq_single k]
  · congr 1
    refine sum_congr rfl fun T hT => ?_
    obtain ⟨sub, card⟩ := mem_powersetCard.1 hT
    rw [hit_happen is sub, if_pos card]
  · intro j _ ne
    rw [sum_eq_zero, zero_mul]
    intro T hT
    obtain ⟨sub, card⟩ := mem_powersetCard.1 hT
    rw [hit_happen is sub, if_neg (card ▸ ne)]
  · intro no; exact absurd (mem_range.2 (Nat.lt_succ_of_le hk)) no
end Independent

/-! ## Equal for all `p`, so equal for each number of errors -/

theorem same_numbers {n : ℕ} {b c : ℕ → ℝ} {r : ℝ} (h0 : 0 < r) (h1 : r < 1)
    (same : ∀ t, 0 < t → t ≤ r → ∑ k ∈ range (n + 1), b k * (t ^ k * (1 - t) ^ (n - k)) = ∑ k ∈ range (n + 1), c k * (t ^ k * (1 - t) ^ (n - k))) {k : ℕ} (hk : k ≤ n) : b k = c k := by
  let P : Polynomial ℝ := ∑ k ∈ range (n + 1), Polynomial.C (b k - c k) * Polynomial.X ^ k
  have zero : P = 0 := by
    refine Polynomial.eq_zero_of_infinite_isRoot P ((Set.Ioo_infinite h0).mono fun x hx => ?_)
    obtain ⟨x0, x1⟩ := hx
    have pos : 0 < 1 + x := by linarith
    have t1 : x / (1 + x) ≤ r := by rw [div_le_iff₀ pos]; nlinarith
    have := same (x / (1 + x)) (div_pos x0 pos) t1
    have q : 1 - x / (1 + x) = (1 + x)⁻¹ := by field_simp; ring
    rw [← sub_eq_zero, ← sum_sub_distrib] at this
    show P.eval x = 0
    have value : P.eval x = (1 + x) ^ n * ∑ k ∈ range (n + 1), (b k * ((x / (1 + x)) ^ k * (1 - x / (1 + x)) ^ (n - k)) - c k * ((x / (1 + x)) ^ k * (1 - x / (1 + x)) ^ (n - k))) := by
      simp only [P, Polynomial.eval_finset_sum, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow, Polynomial.eval_X, mul_sum]
      refine sum_congr rfl fun k hk => ?_
      have le : k ≤ n := Nat.lt_succ_iff.1 (mem_range.1 hk)
      have ne : (1 + x) ≠ 0 := pos.ne'
      have split : (1 + x) ^ n = (1 + x) ^ k * (1 + x) ^ (n - k) := by rw [← pow_add, Nat.add_sub_cancel' le]
      rw [q, split, div_pow, inv_pow]
      field_simp
    rw [value, this, mul_zero]
  have coeff : P.coeff k = b k - c k := by
    simp only [P, Polynomial.finset_sum_coeff, Polynomial.coeff_C_mul_X_pow]
    rw [sum_eq_single k]
    · simp
    · intro j _ ne; simp [Ne.symm ne]
    · intro no; exact absurd (mem_range.2 (Nat.lt_succ_of_le hk)) no
  rw [zero, Polynomial.coeff_zero] at coeff
  linarith

/-! ## Which models have one kind of error -/

/-- `X : p` for the qubits of a place: at each of them this error with the rate `p`.  `none`: another channel. -/
def Channel.kinds (x : String) (names : List String) (qs : List ℕ) (side : Side) : Channel → Option (List Event)
  | .choice parts others => match Noise.words (if alone names parts then [""] else names) parts others with
    | [(w, .name y)] => if y = x then some (if alone names parts then qs.map fun q => put side w [q] else [put side w qs]) else none
    | _ => none
  | _ => none

/-- The errors that the first rule for such a place has. -/
def Model.kindsOf (M : Model) (x : String) (qs : List ℕ) (a : Ask) : Option (List Event) := match M.rules.find? fun r => r.about a qs.length with
  | some r => gather (fun h => h.channel.kinds x r.qubits qs h.side) (r.happens.filter (·.counts r.spot.names a))
  | none => some []

/-- **The kind of error at a place**: `some none` if it never has one, `none` if this is not such a model. -/
def Model.kindAt (M : Model) (x : String) (s : Site) : Option (Option Event) :=
  if M.rules.all fun r => r.cond.isNone then match gather (M.kindsOf x s.qubits) s.asks with
    | some [] => some none
    | some [e] => if e.isEmpty then none else some (some e)
    | _ => none
  else none

/-- One event with the rate `t`. -/
noncomputable def oneOf (t : ℝ) (e : Event) : Choice := ⟨[(e, t)], 1⟩

theorem Channel.kinds_right {V : Values} {x : String} {basis : Letter} {names : List String} {qs : List ℕ} {side : Side} {c : Channel} {y : List Event}
    (h : c.kinds x names qs side = some y) : c.choices V basis names qs side = y.map (oneOf (V.number x)) := by
  cases c with
  | choice parts others =>
    simp only [Channel.kinds] at h
    split at h
    · rename_i w z hw
      split_ifs at h with h1 h2 h2 <;> simp only [Option.some.injEq] at h <;> subst h h1
      · simp only [h2, if_true] at hw
        simp only [Channel.choices, h2, if_true, List.map_map]
        refine List.map_congr_left fun q _ => ?_
        simp [choose, hw, oneOf, Rate.at]
      · rw [if_neg h2] at hw
        rw [Channel.choices, if_neg h2, choose, hw]; rfl
    · simp at h
  | _ => simp [Channel.kinds] at h

theorem Model.kindsOf_right {M : Model} {V : Values} {x : String} {qs : List ℕ} {a : Ask} {y : List Event} (plain : M.rules.all (fun r => r.cond.isNone) = true)
    (h : M.kindsOf x qs a = some y) : M.answer V qs a = y.map (oneOf ((M.values V).number x)) := by
  classical
  have first : M.first V qs a = M.rules.find? fun r => r.about a qs.length := by
    unfold Model.first
    generalize M.rules = l at plain
    induction l with
    | nil => rfl
    | cons r l ih =>
      rw [List.all_cons, Bool.and_eq_true] at plain
      have fit : decide (M.Fits V qs a r) = r.about a qs.length := by simp [Model.Fits, Option.isNone_iff_eq_none.1 plain.1]
      rw [List.find?_cons, List.find?_cons, fit, ih plain.2]
  unfold Model.answer
  rw [first]
  unfold Model.kindsOf at h
  split at h
  · rename_i r hr
    rw [hr]
    exact (gather_right h fun b _ z hz => (Channel.kinds_right (V := (M.values V).bind r.qubits qs) hz).symm).1.symm
  · rename_i hr
    simp only [Option.some.injEq] at h; subst h
    rw [hr]; rfl

theorem oneOf_law {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) {e : Event} (ne : e ≠ []) : IsKind (law [oneOf t e]) (some e) t := by
  classical
  have valid : (oneOf t e).Valid := by refine ⟨fun o ho => ?_, ?_, ?_⟩ <;> simp_all [oneOf, Choice.sum]
  have eq : law [oneOf t e] = (oneOf t e).law := by
    simp only [law]
    conv_rhs => rw [← PMF.bind_pure (oneOf t e).law]
    congr 1; funext a; rw [PMF.pure_map, List.append_nil]
  have nil := Choice.law_nil (c := oneOf t e) valid
  have support : ∀ x, (oneOf t e).law x ≠ 0 → x = e ∨ x = [] := fun x hx => by
    by_cases h : x = []
    · exact .inr h
    · obtain ⟨-, o, ho, rfl, -⟩ := Choice.law_support hx h
      simp only [oneOf, List.mem_singleton] at ho
      exact .inl (by rw [ho])
  refine ⟨ne, ?_, ?_, by rw [eq]; exact support⟩
  · have all := (oneOf t e).law.tsum_coe
    rw [tsum_eq_sum (s := {e, []}) fun x hx => by_contra fun h => hx (by simpa using support x h), sum_pair ne] at all
    have := congrArg ENNReal.toReal all
    rw [ENNReal.toReal_add (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _), nil, ENNReal.toReal_one] at this
    rw [eq]
    have some' : (oneOf t e).some = t := by simp [Choice.some, oneOf, ne]
    rw [some'] at this; linarith
  · rw [eq, nil]
    have some' : (oneOf t e).some = t := by simp [Choice.some, oneOf, ne]
    rw [some']

/-- **What the check says about the law of a place.** -/
theorem Model.kindAt_right {M : Model} {V : Values} {x : String} {s : Site} {e : Option Event} (h : M.kindAt x s = some e) (h0 : 0 ≤ (M.values V).number x) (h1 : (M.values V).number x ≤ 1) :
    IsKind (law (M.choices V s)) e ((M.values V).number x) := by
  unfold Model.kindAt at h
  split_ifs at h with plain
  have all : ∀ y, gather (M.kindsOf x s.qubits) s.asks = some y → M.choices V s = y.map (oneOf ((M.values V).number x)) := fun y hy =>
    (gather_right hy fun a _ z hz => (Model.kindsOf_right plain hz).symm).1.symm
  split at h
  · rename_i hy; simp only [Option.some.injEq] at h; subst h
    rw [all _ hy]; rfl
  · rename_i y hy
    split_ifs at h with ne
    simp only [Option.some.injEq] at h; subst h
    rw [all _ hy]
    exact oneOf_law h0 h1 (by simpa using ne)
  · simp at h

/-- **The check**: at each of these places at most one kind of error, always with the rate `x`, and `n` places have one. -/
def Model.oneKind (M : Model) (x : String) (S : List Site) (n : ℕ) : Bool := (S.all fun s => (M.kindAt x s).isSome) && S.countP (fun s => ((M.kindAt x s).getD none).isSome) == n

theorem countP_places {A : Type*} (l : List A) (p : A → Bool) : l.countP p = (univ.filter fun i : Fin l.length => p l[i] = true).card := by
  rw [card_filter]
  induction l with
  | nil => simp
  | cons a l ih =>
    refine Eq.trans ?_ (Fin.sum_univ_succ (n := l.length) fun i => if p (a :: l)[i] = true then 1 else 0).symm
    rw [List.countP_cons, ih, add_comm]; rfl

/-! ## The link -/

/-- **From the rates for all `p` to the share of the errors at `k` places.**  `c k` is what the logic counts: so many of the sets with `k` errors have the event.  -/
theorem Model.share_of_rates {M : Model} {resting : List ℕ} {n N : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product}
    {φ : (ℕ → Bool) → List Bool → Prop} {x : String} {W : ℝ → Values} {c : ℕ → ℝ} {r : ℝ} (r0 : 0 < r) (r1 : r < 1) (number : ∀ t, (M.values (W t)).number x = t)
    (kinds : M.oneKind x (Placed.sites (placed resting (clean circuit))) N = true)
    (rates : ∀ t, 0 < t → t ≤ r → M.Ends resting n start given circuit (W t) Ps φ .eq (∑ k ∈ range (N + 1), c k * (t ^ k * (1 - t) ^ (N - k))))
    {k : ℕ} (hk : k ≤ N) {t : ℝ} (t0 : 0 < t) (t1 : t ≤ r) : M.Share resting n start given circuit (W t) Ps φ k (c k / N.choose k) := by
  classical
  obtain ⟨d, hd, fine, -⟩ := rates t t0 t1
  refine ⟨d, hd, fine, fun ψ hψ results => ?_⟩
  set S := placed resting (clean circuit) with hS
  simp only [Model.oneKind, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at kinds
  obtain ⟨some', count⟩ := kinds
  let e : Fin (Placed.sites S).length → Option Event := fun i => (M.kindAt x (Placed.sites S)[i]).getD none
  have is : ∀ s, 0 < s → s ≤ r → ∀ i : Fin (Placed.sites S).length, IsKind (law (M.choices (W s) (Placed.sites S)[i])) (e i) s := fun s s0 s1 i => by
    obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1 (some' _ (List.getElem_mem i.2))
    have := M.kindAt_right (V := W s) hy (by rw [number]; exact s0.le) (by rw [number]; linarith)
    rw [number] at this
    simpa only [e, Fin.getElem_fin, hy, Option.getD_some] using this
  have card : (able e).card = N := by
    rw [← count, List.countP_eq_length_filter, able]
    rw [← List.countP_eq_length_filter]
    exact (countP_places (Placed.sites S) fun s => ((M.kindAt x s).getD none).isSome).symm
  let g : (Fin (Placed.sites S).length → Event) → ℝ := fun f => (born n Ps φ (finalState n start d (Placed.all S f) ψ) : ℝ)
  let b : ℕ → ℝ := fun k => ∑ T ∈ powersetCard k (able e), g (happen e T)
  have same : b k = c k := by
    refine same_numbers r0 r1 (fun s s0 s1 => ?_) hk
    obtain ⟨d', hd', -, h⟩ := rates s s0 s1
    obtain rfl := Option.some.inj (hd.symm.trans hd')
    have h := h ψ hψ results
    have h : ∑' E, (((M.noise (W s) (Placed.sites S) results).map (Placed.all S)) E).toReal * (born n Ps φ (finalState n start d E ψ) : ℝ) = _ := h
    rw [show M.noise (W s) (Placed.sites S) results = indep fun i => law (M.choices (W s) (Placed.sites S)[i]) from rfl,
      tsum_map _ _ (indep_points (is s s0 s1)) (Placed.all S) fun E => (born n Ps φ (finalState n start d E ψ) : ℝ)] at h
    have := sum_happen (is s s0 s1) g
    rw [card] at this
    exact this.symm.trans h
  have pos : 0 < t ^ k * (1 - t) ^ (N - k) := mul_pos (pow_pos t0 _) (pow_pos (by linarith) _)
  have all := sum_just (is t t0 t1) (fun _ => 1) (k := k) (by rwa [card])
  have both := sum_just (is t t0 t1) g (k := k) (by rwa [card])
  rw [card] at all both
  simp only [sum_const, card_powersetCard, card, nsmul_eq_mul, mul_one] at all
  have choose' : (0 : ℝ) < N.choose k := by exact_mod_cast Nat.choose_pos hk
  refine ⟨lt_of_lt_of_eq (mul_pos choose' pos) all.symm, ?_⟩
  refine (congrArg₂ (· / ·) both all).trans ?_
  rw [← same]
  exact mul_div_mul_right _ _ pos.ne'
end LogicalQ.Noise
