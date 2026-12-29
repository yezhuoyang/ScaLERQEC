import LogicalQ.Ways
import LogicalQ.Leading
import LogicalQ.SetNoise
/-!
# What a group of ways loses

`lostOf g`: the parts of all ways of the group but those of its largest class.  So many are lost with each answer (`lost_right`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Noise (happenedAt isIn flipsAt flipsAt_xor flipsAt_congr flipsAt_none chosen_flips)
open LogicalQ.Noise.Flips (flipsAt_one)

/-! ## Sums for the kernel -/

/-- `Σ f x` -/
noncomputable def sumOf {α : Type} (f : α → ℕ) (l : List α) : ℕ := List.rec 0 (fun x _ ih => Nat.add (f x) ih) l
theorem sumOf_eq {α : Type} (f : α → ℕ) : ∀ l : List α, sumOf f l = (l.map f).sum
  | [] => rfl
  | x :: l => by rw [List.map_cons, List.sum_cons, ← sumOf_eq f l]; rfl

noncomputable def mostOf {α : Type} (f : α → ℕ) (l : List α) : ℕ := List.rec 0 (fun x _ ih => Nat.max (f x) ih) l
theorem mostOf_right {α : Type} (f : α → ℕ) : ∀ {l : List α}, ∀ x ∈ l, f x ≤ mostOf f l
  | y :: l, x, h => by
    show _ ≤ max (f y) (mostOf f l)
    rcases List.mem_cons.1 h with rfl | h
    · exact le_max_left _ _
    · exact (mostOf_right f x h).trans (le_max_right _ _)

noncomputable def allOf {α : Type} (f : α → Bool) (l : List α) : Bool := List.rec true (fun x _ ih => Bool.and (f x) ih) l
theorem allOf_right {α : Type} (f : α → Bool) : ∀ {l : List α}, allOf f l = true → ∀ x ∈ l, f x = true
  | y :: l, h, x, hx => by
    have h : Bool.and (f y) (allOf f l) = true := h
    rw [Bool.and_eq_true] at h
    rcases List.mem_cons.1 hx with rfl | hx
    · exact h.1
    · exact allOf_right f h.2 x hx

/-- The parts of a way: the product of the shares. -/
def partsOf (e : ℕ) : ℕ := share1 e * (share2 e * share3 e)
/-- The sum of its shares. -/
def sharesOf (e : ℕ) : ℕ := share1 e + (share2 e + share3 e)
/-- The parts of all ways of a group. -/
noncomputable def allParts (g : List (List ℕ)) : ℕ := sumOf (sumOf partsOf) g
noncomputable def lostOf (g : List (List ℕ)) : ℕ := Nat.sub (allParts g) (mostOf (sumOf partsOf) g)
noncomputable def nearOf (g : List (List ℕ)) : ℕ := sumOf (sumOf sharesOf) g

section
variable {t : Table} {n D : ℕ}

/-- What the errors at all places flip. -/
noncomputable def values (t : Table) (n : ℕ) : List ℕ := (List.range n).map (valueAt t)
theorem values_length : (values t n).length = n := by simp [values]
theorem values_get {i : ℕ} (h : i < n) : (values t n)[i]? = some (valueAt t i) := by simp [values, h]

/-! ## Errors at some places -/

noncomputable def flipsIn (t : Table) (n : ℕ) (T : Finset (Fin n)) : ℕ := (happenedAt (values t n) T).flips
theorem flipsIn_eq (T : Finset (Fin n)) : flipsIn t n T = flipsAt (values t n) (isIn T) := chosen_flips

theorem flipsIn_union {A B : Finset (Fin n)} (h : Disjoint A B) : flipsIn t n (A ∪ B) = flipsIn t n A ^^^ flipsIn t n B := by
  rw [flipsIn_eq, flipsIn_eq, flipsIn_eq, ← flipsAt_xor]
  refine flipsAt_congr fun j hj => ?_
  rw [values_length] at hj
  have no : (⟨j, hj⟩ : Fin n) ∈ A → (⟨j, hj⟩ : Fin n) ∉ B := fun a => disjoint_left.1 h a
  simp only [isIn, hj, exists_true_left, mem_union]
  by_cases a : (⟨j, hj⟩ : Fin n) ∈ A <;> by_cases b : (⟨j, hj⟩ : Fin n) ∈ B
  · exact absurd b (no a)
  all_goals simp [a, b]

theorem flipsIn_one (i : Fin n) : flipsIn t n {i} = valueAt t i := by
  rw [flipsIn_eq, ← flipsAt_one (values_get (t := t) i.2)]
  refine flipsAt_congr fun j hj => ?_
  rw [values_length] at hj
  simp [isIn, hj, Fin.ext_iff]

theorem Way.flips {e : ℕ} (w : Way t n e) : flipsIn t n (wayOf n e) = flipsOf t e := by
  have h1 := w.less; have h2 := w.less'
  rw [w.places, insert_eq, insert_eq, flipsIn_union (by simp [Fin.ext_iff]; omega), flipsIn_union (by simp [Fin.ext_iff]; omega), flipsIn_one, flipsIn_one, flipsIn_one]
  show t.look _ / 2 ^ 8 ^^^ (t.look _ / 2 ^ 8 ^^^ t.look _ / 2 ^ 8) = (t.look _ ^^^ t.look _ ^^^ t.look _) / 2 ^ 8
  simp only [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib, Nat.xor_assoc]

theorem Way.parts {e : ℕ} (w : Way t n e) : ∏ i ∈ wayOf n e, shareAt t i = partsOf e := by rw [w.prod, w.one, w.two, w.three, partsOf]
theorem Way.shares {e : ℕ} (w : Way t n e) : ∑ i ∈ wayOf n e, shareAt t i = sharesOf e := by rw [w.sum, w.one, w.two, w.three, sharesOf]

/-! ## The ways of a group as sets -/

/-- The sets of a list of ways. -/
def setsOf (n : ℕ) (l : List ℕ) : Finset (Finset (Fin n)) := l.toFinset.image (wayOf n)

theorem mem_setsOf {l : List ℕ} {h : Finset (Fin n)} : h ∈ setsOf n l ↔ ∃ e ∈ l, wayOf n e = h := by simp [setsOf]

theorem sum_sets {l : List ℕ} (way : ∀ e ∈ l, Way t n e) (once : l.Nodup) (f : Finset (Fin n) → ℕ) : ∑ h ∈ setsOf n l, f h = (l.map fun e => f (wayOf n e)).sum := by
  rw [setsOf, sum_image fun e he e' he' h => (way e (List.mem_toFinset.1 he)).same (way e' (List.mem_toFinset.1 he')) h, List.sum_toFinset _ once]

variable {g : List (List ℕ)}

theorem Group.way (G : Group t n D g) {e : ℕ} (he : e ∈ g.flatten) : Way t n e := by
  obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he; exact (G.each l hl).way e he

theorem Group.syndrome (G : Group t n D g) {e : ℕ} (he : e ∈ g.flatten) : flipsOf t e % 2 ^ D = syndromeOf t D g := by
  obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he; exact (G.each l hl).syndrome e he

theorem Group.once (G : Group t n D g) : g.flatten.Nodup := by
  refine List.nodup_flatten.2 ⟨fun l hl => (G.each l hl).once, G.apart.imp_of_mem fun {l l'} hl hl' less => ?_⟩
  exact fun e he he' => less.ne (((G.each l hl).same e he).symm.trans ((G.each l' hl').same e he'))

theorem sum_flatten (f : ℕ → ℕ) : ∀ g : List (List ℕ), (g.flatten.map f).sum = (g.map fun l => (l.map f).sum).sum := fun g => by rw [List.map_flatten, List.sum_flatten, List.map_map]; rfl

theorem allParts_eq (g : List (List ℕ)) : allParts g = (g.flatten.map partsOf).sum := by
  rw [allParts, sumOf_eq, sum_flatten]; exact congrArg List.sum (List.map_congr_left fun l _ => sumOf_eq _ l)
theorem nearOf_eq (g : List (List ℕ)) : nearOf g = (g.flatten.map sharesOf).sum := by
  rw [nearOf, sumOf_eq, sum_flatten]; exact congrArg List.sum (List.map_congr_left fun l _ => sumOf_eq _ l)

theorem Group.sum (G : Group t n D g) : ∑ h ∈ setsOf n g.flatten, ∏ i ∈ h, shareAt t i = allParts g := by
  rw [sum_sets (fun e he => G.way he) G.once fun h => ∏ i ∈ h, shareAt t i, allParts_eq]
  congr 1
  exact List.map_congr_left fun e he => (G.way he).parts

theorem Group.near (G : Group t n D g) : ∑ i ∈ (setsOf n g.flatten).biUnion id, shareAt t i ≤ nearOf g := by
  refine (Layers.Far.sum_biUnion_most (fun i : Fin n => shareAt t i) _ _).trans (le_of_eq ?_)
  simp only [id]
  rw [sum_sets (fun e he => G.way he) G.once fun h => ∑ i ∈ h, shareAt t i, nearOf_eq]
  congr 1
  exact List.map_congr_left fun e he => (G.way he).shares

/-- The parts of one class are not more than those of the largest. -/
theorem class_most (c : ℕ) : ∀ {g : List (List ℕ)}, (∀ l ∈ g, ∀ e ∈ l, classOf t D e = classOf t D (head l)) → (g.Pairwise fun l l' => classOf t D (head l) < classOf t D (head l')) →
    ((g.flatten.filter fun e => classOf t D e = c).map partsOf).sum ≤ mostOf (sumOf partsOf) g
  | [], _, _ => by simp
  | l :: g, same, apart => by
    obtain ⟨less, apart⟩ := List.pairwise_cons.1 apart
    have ih := class_most c (fun l hl => same l (List.mem_cons_of_mem _ hl)) apart
    show _ ≤ max (sumOf partsOf l) (mostOf (sumOf partsOf) g)
    rw [List.flatten_cons, List.filter_append, List.map_append, List.sum_append]
    have here := same l (by simp)
    by_cases h : classOf t D (head l) = c
    · have none : g.flatten.filter (fun e => classOf t D e = c) = [] := List.filter_eq_nil_iff.2 fun e he => by
        obtain ⟨l', hl', he⟩ := List.mem_flatten.1 he
        have a := less l' hl'
        rw [← same l' (List.mem_cons_of_mem _ hl') e he, h] at a
        simpa using a.ne'
      rw [none, List.filter_eq_self.2 fun e he => by simp [here e he, h], ← sumOf_eq]
      simp
    · rw [List.filter_eq_nil_iff.2 fun e he => by simp [here e he, h]]
      simpa using Or.inr ih

/-- **Lost with each answer**: the ways of all classes but one. -/
theorem Group.lost (G : Group t n D g) (c : ℕ) : lostOf g ≤ ∑ h ∈ setsOf n g.flatten with flipsIn t n h / 2 ^ D ≠ c, ∏ i ∈ h, shareAt t i := by
  have split := sum_filter_add_sum_filter_not (setsOf n g.flatten) (fun h => flipsIn t n h / 2 ^ D = c) fun h => ∏ i ∈ h, shareAt t i
  have one : ∑ h ∈ setsOf n g.flatten with flipsIn t n h / 2 ^ D = c, ∏ i ∈ h, shareAt t i ≤ mostOf (sumOf partsOf) g := by
    rw [sum_filter, sum_sets (fun e he => G.way he) G.once fun h => if flipsIn t n h / 2 ^ D = c then ∏ i ∈ h, shareAt t i else 0]
    refine le_trans (le_of_eq ?_) (class_most (t := t) (D := D) c (fun l hl => (G.each l hl).same) G.apart)
    have : ∀ l : List ℕ, (∀ e ∈ l, Way t n e) → (l.map fun e => if flipsIn t n (wayOf n e) / 2 ^ D = c then ∏ i ∈ wayOf n e, shareAt t i else 0).sum =
        ((l.filter fun e => classOf t D e = c).map partsOf).sum := fun l => by
      induction l with
      | nil => simp
      | cons e l ih =>
        intro way
        have w := way e (by simp)
        rw [List.map_cons, List.sum_cons, ih fun e he => way e (List.mem_cons_of_mem _ he), w.flips, w.parts, List.filter_cons]
        by_cases h : classOf t D e = c
        · rw [if_pos (by exact h), if_pos (by simpa using h), List.map_cons, List.sum_cons]
        · rw [if_neg (by exact h), if_neg (by simpa using h), zero_add]
    exact this _ fun e he => G.way he
  rw [G.sum] at split
  show allParts g - _ ≤ _
  simp only [ne_eq]
  omega

theorem Group.lost_all (G : Group t n D g) : lostOf g ≤ ∑ h ∈ setsOf n g.flatten, ∏ i ∈ h, shareAt t i := by rw [G.sum]; exact Nat.sub_le _ _
end
end LogicalQ.Ways
