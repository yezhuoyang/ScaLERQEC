import LerProof.Window
import LerProof.Channel
/-!
# Windows along a line

A *line* is a list of slots whose effects add up to a flip of the observable alone, like the edges of a logical operator.
Several noisy operations can serve one slot: each of them has some outcomes, the *listed* ones, that do what the slot
does.  A slot is *on* in a draw if exactly one of its operations shows a listed outcome and the others show no fault, and
*off* if none of its operations shows a fault.

A *pattern* tells for each slot of the line whether it is on or off.  A pattern and its complement lead to the same
detectors and to different observables, so every decoder fails on one of the two.  The window lists the patterns with
exactly `h` slots on, where `h` is more than half of the slots, together with their complements.  So

    f = Σ_{|a| = h} min (P a) (P aᶜ),    W = Σ_{|a| = h} (P a + P aᶜ)

are a floor and a mass in the sense of `Floor` (`Line.floor`).  `Line.bounds` bounds them by elementary symmetric
polynomials in the probabilities of the slots, which a short recurrence computes (`esym`).
-/
namespace LerProof
open DecoderProof

/-- A noisy operation that serves a slot: its number `j`, the slot, the listed outcomes `ks`, the numerator `q` of their
probability, and the numerator `m` of the probability of all faults of the operation. -/
structure Entry where
  j : Nat
  slot : Nat
  q : Nat
  m : Nat
  ks : List Nat

/-- The entry is right for the law `π`, if what is seen in a draw is `S` and slot `r` flips `name r`. -/
structure Entry.Ok (den : Nat) (π : Nat → Nat → Rat) (S : Draw → Nat) (name : Nat → Nat) (e : Entry) : Prop where
  none : π e.j 0 = 1 - (e.m : Rat) / den
  some : rsum e.ks (π e.j) = (e.q : Rat) / den
  nodup : e.ks.Nodup
  pos : 0 ∉ e.ks
  effect : ∀ o : Draw, o e.j ∈ e.ks → S o = S (o.set e.j 0) ^^^ name e.slot
  le : e.m ≤ den

/-! ## Sums -/

theorem rsum_mul_right {α : Type} (l : List α) (f : α → Rat) (c : Rat) : rsum l (fun a => f a * c) = rsum l f * c := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [rsum_cons, ih]; grind

/-- Exactly one of the outcomes in a list without repetitions is shown, or none. -/
theorem shows_sum (j : Nat) (o : Draw) {l : List Nat} (nodup : l.Nodup) :
    rsum l (fun k => shows j k o) = ind (o j ∈ l) := by
  induction l with
  | nil => simp [ind]
  | cons k l ih =>
    obtain ⟨hk, nodup⟩ := List.nodup_cons.1 nodup
    rw [rsum_cons, ih nodup, shows]
    by_cases e : o j = k
    · have a : ind (o j ∈ k :: l) = 1 := ind_true (by simp [e])
      have b : ind (o j ∈ l) = 0 := ind_false (by rw [e]; exact hk)
      rw [if_pos e, a, b]; grind
    · rw [if_neg e]
      by_cases h : o j ∈ l
      · have a : ind (o j ∈ k :: l) = 1 := ind_true (by simp [h])
        rw [ind_true h, a]; grind
      · have a : ind (o j ∈ k :: l) = 0 := ind_false (by simp [e, h])
        rw [ind_false h, a]; grind

theorem Draw.clear_append (o : Draw) (A B : List Nat) : o.clear (A ++ B) = (o.clear A).clear B := by
  funext i; simp only [Draw.clear, List.mem_append]
  by_cases a : i ∈ A <;> by_cases b : i ∈ B <;> simp [a, b]

/-! ## One slot -/

namespace Slot

/-- No operation of the slot shows a fault. -/
def off : List Entry → Draw → Rat
  | [], _ => 1
  | e :: es, o => shows e.j 0 o * off es o

/-- Exactly one operation of the slot shows a listed outcome, and the others show no fault. -/
def on : List Entry → Draw → Rat
  | [], _ => 0
  | e :: es, o => shows e.j 0 o * on es o + rsum e.ks (fun k => shows e.j k o) * off es o

/-- The probability that the slot is off. -/
def offP (π : Nat → Nat → Rat) : List Entry → Rat
  | [] => 1
  | e :: es => π e.j 0 * offP π es

/-- The probability that the slot is on. -/
def onP (π : Nat → Nat → Rat) : List Entry → Rat
  | [] => 0
  | e :: es => π e.j 0 * onP π es + rsum e.ks (π e.j) * offP π es

/-- The numbers of the operations. -/
def ops (es : List Entry) : List Nat := es.map (·.j)

/-- The numerators of a slot. -/
def qsum : List Entry → Nat
  | [] => 0
  | e :: es => e.q + qsum es
def msum : List Entry → Nat
  | [] => 0
  | e :: es => e.m + msum es

/-- The lists of outcomes are in order. -/
def Good (es : List Entry) : Prop := ∀ e ∈ es, e.ks.Nodup ∧ 0 ∉ e.ks

private theorem parts {e : Entry} (good : e.ks.Nodup ∧ 0 ∉ e.ks) (o : Draw) :
    0 ≤ rsum e.ks (fun k => shows e.j k o) ∧ shows e.j 0 o + rsum e.ks (fun k => shows e.j k o) ≤ 1 := by
  have all := shows_sum e.j o (List.nodup_cons.2 ⟨good.2, good.1⟩)
  rw [rsum_cons] at all
  exact ⟨rsum_nonneg fun k _ => shows_nonneg .., all ▸ ind_le_one _⟩

theorem off_nonneg (es : List Entry) (o : Draw) : 0 ≤ off es o := by
  induction es with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons e es ih => exact Rat.mul_nonneg (shows_nonneg ..) ih

theorem on_nonneg {es : List Entry} (good : Good es) (o : Draw) : 0 ≤ on es o := by
  induction es with
  | nil => show (0 : Rat) ≤ 0; grind
  | cons e es ih =>
    obtain ⟨g, good⟩ := List.forall_mem_cons.1 good
    exact Rat.add_nonneg (Rat.mul_nonneg (shows_nonneg ..) (ih good)) (Rat.mul_nonneg (parts g o).1 (off_nonneg es o))

theorem on_off_le {es : List Entry} (good : Good es) (o : Draw) : on es o + off es o ≤ 1 := by
  induction es with
  | nil => show (0 : Rat) + 1 ≤ 1; grind
  | cons e es ih =>
    obtain ⟨g, good⟩ := List.forall_mem_cons.1 good
    obtain ⟨b₀, ab⟩ := parts g o
    have a₀ := shows_nonneg e.j 0 o
    have x₀ := on_nonneg good o
    have y₀ := off_nonneg es o
    have xy := ih good
    have one := Rat.mul_le_mul_of_nonneg_left xy a₀
    have two := Rat.mul_le_mul_of_nonneg_left (show off es o ≤ 1 by grind) b₀
    simp only [on, off]; grind

theorem off_skips {es : List Entry} {j : Nat} (hj : ∀ e ∈ es, e.j ≠ j) : Skips (off es) j := by
  induction es with
  | nil => exact fun _ _ => rfl
  | cons e es ih =>
    obtain ⟨ne, hj⟩ := List.forall_mem_cons.1 hj
    intro o k
    show shows e.j 0 (o.set j k) * off es (o.set j k) = shows e.j 0 o * off es o
    rw [shows_skips ne 0 o k, ih hj o k]

theorem on_skips {es : List Entry} {j : Nat} (hj : ∀ e ∈ es, e.j ≠ j) : Skips (on es) j := by
  induction es with
  | nil => exact fun _ _ => rfl
  | cons e es ih =>
    obtain ⟨ne, hj⟩ := List.forall_mem_cons.1 hj
    intro o k
    show shows e.j 0 (o.set j k) * on es (o.set j k) + rsum e.ks (fun c => shows e.j c (o.set j k)) * off es (o.set j k)
      = shows e.j 0 o * on es o + rsum e.ks (fun c => shows e.j c o) * off es o
    rw [shows_skips ne 0 o k, ih hj o k, off_skips hj o k, rsum_congr fun c _ => shows_skips ne c o k]

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π)
include h

/-- The slot is off, independently of what does not look at its operations. -/
theorem off_expect {es : List Entry} (distinct : es.Pairwise fun a b => a.j ≠ b.j) {H : Draw → Rat}
    (hH : ∀ e ∈ es, Skips H e.j) : E (fun o => off es o * H o) = offP π es * E H := by
  induction es with
  | nil => simp only [off, offP, Rat.one_mul]
  | cons e es ih =>
    obtain ⟨ne, distinct⟩ := List.pairwise_cons.1 distinct
    obtain ⟨he, hH⟩ := List.forall_mem_cons.1 hH
    have form : (fun o => off (e :: es) o * H o) = fun o => shows e.j 0 o * (off es o * H o) :=
      funext fun o => by show shows e.j 0 o * off es o * H o = _; grind
    rw [form, h.indep e.j 0 _ (Skips.mul (off_skips fun a ha => (ne a ha).symm) he), ih distinct hH, offP, Rat.mul_assoc]

/-- The slot is on, independently of what does not look at its operations. -/
theorem on_expect {es : List Entry} (distinct : es.Pairwise fun a b => a.j ≠ b.j) {H : Draw → Rat}
    (hH : ∀ e ∈ es, Skips H e.j) : E (fun o => on es o * H o) = onP π es * E H := by
  induction es with
  | nil => simp only [on, onP, Rat.zero_mul]; exact h.zero
  | cons e es ih =>
    obtain ⟨ne, distinct⟩ := List.pairwise_cons.1 distinct
    obtain ⟨he, hH⟩ := List.forall_mem_cons.1 hH
    have other : ∀ a ∈ es, a.j ≠ e.j := fun a ha => (ne a ha).symm
    have form : (fun o => on (e :: es) o * H o) = fun o =>
        shows e.j 0 o * (on es o * H o) + rsum e.ks fun k => shows e.j k o * (off es o * H o) := funext fun o => by
      show (shows e.j 0 o * on es o + rsum e.ks (fun c => shows e.j c o) * off es o) * H o = _
      rw [rsum_mul_right]; grind
    have each (k : Nat) : E (fun o => shows e.j k o * (off es o * H o)) = π e.j k * (offP π es * E H) := by
      rw [h.indep e.j k _ (Skips.mul (off_skips other) he), off_expect h distinct hH]
    rw [form, h.add, h.indep e.j 0 _ (Skips.mul (on_skips other) he), ih distinct hH, h.sum,
      rsum_congr fun k _ => each k, rsum_mul_right, onP]
    grind

/-- Bounds for the probabilities of a slot, from the numerators of its operations. -/
theorem bounds {den : Nat} {es : List Entry}
    (ok : ∀ e ∈ es, π e.j 0 = 1 - (e.m : Rat) / den ∧ rsum e.ks (π e.j) = (e.q : Rat) / den ∧ e.m ≤ den) :
    0 ≤ offP π es ∧ offP π es ≤ 1 ∧ 1 - (msum es : Rat) / den ≤ offP π es ∧ 0 ≤ onP π es ∧
      onP π es ≤ (qsum es : Rat) / den ∧ (qsum es : Rat) / den * (1 - (msum es : Rat) / den) ≤ onP π es := by
  have zero : ((0 : Nat) : Rat) / den = 0 := by rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def]; grind
  induction es with
  | nil => simp only [offP, onP, msum, qsum, zero]; grind
  | cons e es ih =>
    obtain ⟨⟨none, some, le⟩, ok⟩ := List.forall_mem_cons.1 ok
    obtain ⟨y₀, y₁, yM, x₀, xQ, xl⟩ := ih ok
    have a₀ : 0 ≤ π e.j 0 := h.prob_nonneg e.j 0
    have a₁ : π e.j 0 ≤ 1 := h.prob_le_one e.j 0
    have b₀ : 0 ≤ rsum e.ks (π e.j) := rsum_nonneg fun k _ => h.prob_nonneg e.j k
    have m₀ := ratio_nonneg e.m den
    have M₀ := ratio_nonneg (msum es) den
    have Q₀ := ratio_nonneg (qsum es) den
    have qs : ((e.q + qsum es : Nat) : Rat) / den = (e.q : Rat) / den + (qsum es : Rat) / den := by
      rw [Rat.natCast_add]; grind
    have ms : ((e.m + msum es : Nat) : Rat) / den = (e.m : Rat) / den + (msum es : Rat) / den := by
      rw [Rat.natCast_add]; grind
    simp only [offP, onP, msum, qsum, qs, ms]
    rw [← some] at *
    rw [none] at a₀ a₁ ⊢
    generalize rsum e.ks (π e.j) = b at *
    generalize (e.m : Rat) / den = a at *
    generalize (msum es : Rat) / den = M at *
    generalize (qsum es : Rat) / den = Q at *
    generalize offP π es = y at *
    generalize onP π es = x at *
    have p₁ := Rat.mul_nonneg a₀ y₀
    have p₂ := Rat.mul_le_mul_of_nonneg_left y₁ a₀
    have p₃ := Rat.mul_le_mul_of_nonneg_left yM a₀
    have p₄ := Rat.mul_nonneg m₀ M₀
    have p₅ := Rat.mul_nonneg a₀ x₀
    have p₆ := Rat.mul_nonneg b₀ y₀
    have p₇ := Rat.mul_le_mul_of_nonneg_left xQ a₀
    have p₈ := Rat.mul_le_mul_of_nonneg_left y₁ b₀
    have p₉ := Rat.mul_le_mul_of_nonneg_left xl a₀
    have p₁₀ := Rat.mul_le_mul_of_nonneg_left yM b₀
    have p₁₁ := Rat.mul_nonneg m₀ (Rat.mul_nonneg Q₀ M₀)
    have p₁₂ := Rat.mul_nonneg m₀ b₀
    have p₁₃ := Rat.mul_nonneg m₀ Q₀
    refine ⟨p₁, ?_, ?_, Rat.add_nonneg p₅ p₆, ?_, ?_⟩ <;> grind

end

/-- If the slot is off, there is nothing to clear. -/
theorem off_clear {es : List Entry} {o : Draw} (ne : off es o ≠ 0) : o.clear (ops es) = o := by
  induction es with
  | nil => funext i; simp [Draw.clear, ops]
  | cons e es ih =>
    have first : shows e.j 0 o ≠ 0 := fun z => ne (by show shows e.j 0 o * off es o = 0; rw [z, Rat.zero_mul])
    have rest : off es o ≠ 0 := fun z => ne (by show shows e.j 0 o * off es o = 0; rw [z, Rat.mul_zero])
    have none : o e.j = 0 := by
      unfold shows at first; split at first
      · assumption
      · exact absurd rfl first
    show o.clear (e.j :: ops es) = o
    rw [Draw.clear_cons, ih rest, ← none, Draw.set_self]

/-- If the slot is on, what is seen is what would be seen without the faults of the slot, and what the slot flips. -/
theorem on_sees {den : Nat} {π : Nat → Nat → Rat} {S : Draw → Nat} {name : Nat → Nat} {es : List Entry} {r : Nat}
    (ok : ∀ e ∈ es, e.Ok den π S name) (same : ∀ e ∈ es, e.slot = r) {o : Draw} (ne : on es o ≠ 0) :
    S o = S (o.clear (ops es)) ^^^ name r := by
  induction es with
  | nil => exact absurd rfl ne
  | cons e es ih =>
    obtain ⟨oke, ok⟩ := List.forall_mem_cons.1 ok
    obtain ⟨se, same⟩ := List.forall_mem_cons.1 same
    show S o = S (o.clear (e.j :: ops es)) ^^^ name r
    rw [Draw.clear_cons]
    by_cases quiet : shows e.j 0 o * on es o = 0
    · have other : rsum e.ks (fun k => shows e.j k o) * off es o ≠ 0 := fun z => ne (by
        show shows e.j 0 o * on es o + rsum e.ks (fun k => shows e.j k o) * off es o = 0
        rw [quiet, z]; grind)
      have listed : o e.j ∈ e.ks := by
        apply Classical.byContradiction; intro no
        exact other (by rw [shows_sum e.j o oke.nodup, ind_false no, Rat.zero_mul])
      have rest : off es o ≠ 0 := fun z => other (by rw [z, Rat.mul_zero])
      rw [off_clear rest, oke.effect o listed, se]
    · have first : shows e.j 0 o ≠ 0 := fun z => quiet (by rw [z, Rat.zero_mul])
      have rest : on es o ≠ 0 := fun z => quiet (by rw [z, Rat.mul_zero])
      have none : o e.j = 0 := by
        unfold shows at first; split at first
        · assumption
        · exact absurd rfl first
      have same : (o.clear (ops es)).set e.j 0 = o.clear (ops es) := by
        funext i; simp only [Draw.set, Draw.clear]
        by_cases hi : i = e.j
        · subst hi; simp [none]
        · simp [hi]
      rw [same, ih ok ‹_› rest]

end Slot

/-! ## Patterns -/

/-- The entries of slot `r`. -/
def Entry.of (es : List Entry) (r : Nat) : List Entry := es.filter fun e => e.slot == r

/-- Operations with different numbers. -/
abbrev Entry.Distinct (es : List Entry) : Prop := es.Pairwise fun a b => a.j ≠ b.j

theorem Entry.Distinct.inj {es : List Entry} (distinct : Entry.Distinct es) {a b : Entry} (ha : a ∈ es) (hb : b ∈ es)
    (same : a.j = b.j) : a = b := by
  induction es with
  | nil => cases ha
  | cons x es ih =>
    obtain ⟨ne, distinct⟩ := List.pairwise_cons.1 distinct
    cases List.mem_cons.1 ha with
    | inl ax => cases List.mem_cons.1 hb with
      | inl bx => rw [ax, bx]
      | inr hb => exact absurd (show x.j = b.j by rw [← ax]; exact same) (ne b hb)
    | inr ha => cases List.mem_cons.1 hb with
      | inl bx => exact absurd (show x.j = a.j by rw [← bx]; exact same.symm) (ne a ha)
      | inr hb => exact ih distinct ha hb

namespace Line

/-- All patterns of `n` slots. -/
def all : Nat → List (List Bool)
  | 0 => [[]]
  | n + 1 => (all n).map (false :: ·) ++ (all n).map (true :: ·)

/-- The number of slots that are on. -/
def cnt : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + cnt bs

/-- The slots `rs` show the pattern `bs`. -/
def shown (es : List Entry) : List Nat → List Bool → Draw → Rat
  | [], _, _ => 1
  | r :: rs, bs, o => (if bs.headD false then Slot.on (Entry.of es r) o else Slot.off (Entry.of es r) o) * shown es rs bs.tail o

/-- The probability of a pattern. -/
def prob (π : Nat → Nat → Rat) (es : List Entry) : List Nat → List Bool → Rat
  | [], _ => 1
  | r :: rs, bs => (if bs.headD false then Slot.onP π (Entry.of es r) else Slot.offP π (Entry.of es r)) * prob π es rs bs.tail

/-- What a pattern flips. -/
def flips (name : Nat → Nat) : List Nat → List Bool → Nat
  | [], _ => 0
  | r :: rs, bs => (if bs.headD false then name r else 0) ^^^ flips name rs bs.tail

/-- What all slots together flip. -/
def whole (name : Nat → Nat) : List Nat → Nat
  | [] => 0
  | r :: rs => name r ^^^ whole name rs

/-- The operations of the slots. -/
def ops (es : List Entry) (rs : List Nat) : List Nat := rs.flatMap fun r => Slot.ops (Entry.of es r)

/-- Is the pattern listed: `h` slots are on, or `h` slots are off. -/
noncomputable def sel (n h : Nat) (bs : List Bool) : Rat := ind (cnt bs = h) + ind (cnt bs = n - h)

/-- A listed pattern is shown. -/
noncomputable def listed (es : List Entry) (rs : List Nat) (h : Nat) (o : Draw) : Rat :=
  rsum (all rs.length) fun bs => sel rs.length h bs * shown es rs bs o

/-- The probability of the listed patterns. -/
noncomputable def mass (π : Nat → Nat → Rat) (es : List Entry) (rs : List Nat) (h : Nat) : Rat :=
  rsum (all rs.length) fun bs => sel rs.length h bs * prob π es rs bs

/-! ### Sums over patterns -/

theorem sum_succ (n : Nat) (F : List Bool → Rat) :
    rsum (all (n + 1)) F = rsum (all n) (fun bs => F (false :: bs)) + rsum (all n) (fun bs => F (true :: bs)) := by
  rw [all, rsum_append, rsum_map, rsum_map]

/-- Every pattern is the complement of another one. -/
theorem sum_not (n : Nat) (F : List Bool → Rat) : rsum (all n) F = rsum (all n) fun bs => F (bs.map not) := by
  induction n generalizing F with
  | zero => rfl
  | succ n ih =>
    rw [sum_succ, sum_succ, ih fun bs => F (false :: bs), ih fun bs => F (true :: bs)]
    simp only [List.map_cons, Bool.not_false, Bool.not_true]
    exact Rat.add_comm _ _

theorem length_of_mem {n : Nat} {bs : List Bool} (h : bs ∈ all n) : bs.length = n := by
  induction n generalizing bs with
  | zero => simp [all] at h; simp [h]
  | succ n ih =>
    simp only [all, List.mem_append, List.mem_map] at h
    obtain ⟨a, ha, rfl⟩ | ⟨a, ha, rfl⟩ := h <;> simp [ih ha]

theorem cnt_not (bs : List Bool) : cnt (bs.map not) + cnt bs = bs.length := by
  induction bs with
  | nil => rfl
  | cons b bs ih => cases b <;> simp only [List.map_cons, cnt, List.length_cons] <;> simp <;> omega

theorem cnt_le (bs : List Bool) : cnt bs ≤ bs.length := by have := cnt_not bs; omega

/-- A pattern and its complement flip everything together. -/
theorem flips_not (name : Nat → Nat) {rs : List Nat} {bs : List Bool} (len : bs.length = rs.length) :
    flips name rs (bs.map not) = flips name rs bs ^^^ whole name rs := by
  have cancel (a b c : Nat) : (a ^^^ b) ^^^ (a ^^^ c) = b ^^^ c := by
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_xor]
    cases a.testBit i <;> cases b.testBit i <;> cases c.testBit i <;> rfl
  induction rs generalizing bs with
  | nil => simp [flips, whole]
  | cons r rs ih =>
    cases bs with
    | nil => cases len
    | cons b bs =>
      have := ih (bs := bs) (by simpa using len)
      cases b
      · simp only [List.map_cons, flips, whole, List.headD_cons, List.tail_cons, this, Bool.not_false,
          if_true, Bool.false_eq_true, if_false, Nat.zero_xor]
        ac_rfl
      · simp only [List.map_cons, flips, whole, List.headD_cons, List.tail_cons, this, Bool.not_true,
          if_true, Bool.false_eq_true, if_false, Nat.zero_xor, cancel]

/-! ### What a pattern shows -/

section
variable {es : List Entry}

theorem mem_ops {rs : List Nat} {j : Nat} : j ∈ ops es rs ↔ ∃ e ∈ es, e.slot ∈ rs ∧ e.j = j := by
  simp only [ops, Slot.ops, Entry.of, List.mem_flatMap, List.mem_map, List.mem_filter, beq_iff_eq]
  constructor
  · rintro ⟨r, hr, e, ⟨he, rfl⟩, rfl⟩; exact ⟨e, he, hr, rfl⟩
  · rintro ⟨e, he, hr, rfl⟩; exact ⟨_, hr, e, ⟨he, rfl⟩, rfl⟩

/-- Another slot has other operations. -/
theorem other_slot (distinct : Entry.Distinct es) {r : Nat} {rs : List Nat} (hr : r ∉ rs) {e : Entry}
    (he : e ∈ Entry.of es r) : e.j ∉ ops es rs := fun mem => by
  obtain ⟨a, ha, slot, same⟩ := mem_ops.1 mem
  obtain ⟨he, r_eq⟩ := List.mem_filter.1 he
  obtain rfl := distinct.inj ha he same
  exact hr (by rwa [← beq_iff_eq.1 r_eq])

theorem good_of {den : Nat} {π : Nat → Nat → Rat} {S : Draw → Nat} {name : Nat → Nat} (ok : ∀ e ∈ es, e.Ok den π S name)
    (r : Nat) : Slot.Good (Entry.of es r) := fun e he => ⟨(ok e (List.mem_filter.1 he).1).nodup, (ok e (List.mem_filter.1 he).1).pos⟩

theorem shown_skips {rs : List Nat} {j : Nat} (hj : j ∉ ops es rs) (bs : List Bool) : Skips (shown es rs bs) j := by
  induction rs generalizing bs with
  | nil => exact fun _ _ => rfl
  | cons r rs ih =>
    have here : ∀ e ∈ Entry.of es r, e.j ≠ j := fun e he same =>
      hj (List.mem_flatMap.2 ⟨r, List.mem_cons_self, List.mem_map.2 ⟨e, he, same⟩⟩)
    have rest : j ∉ ops es rs := fun mem => by
      obtain ⟨a, ha, slot, same⟩ := mem_ops.1 mem
      exact hj (mem_ops.2 ⟨a, ha, List.mem_cons_of_mem _ slot, same⟩)
    intro o k
    show (if bs.headD false then Slot.on (Entry.of es r) (o.set j k) else Slot.off (Entry.of es r) (o.set j k))
        * shown es rs bs.tail (o.set j k)
      = (if bs.headD false then Slot.on (Entry.of es r) o else Slot.off (Entry.of es r) o) * shown es rs bs.tail o
    rw [ih rest bs.tail o k, Slot.on_skips here o k, Slot.off_skips here o k]

theorem shown_nonneg (good : ∀ r, Slot.Good (Entry.of es r)) (rs : List Nat) (bs : List Bool) (o : Draw) :
    0 ≤ shown es rs bs o := by
  induction rs generalizing bs with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons r rs ih =>
    refine Rat.mul_nonneg ?_ (ih bs.tail)
    split
    · exact Slot.on_nonneg (good r) o
    · exact Slot.off_nonneg _ o

/-- At most one pattern is shown. -/
theorem shown_sum_le (good : ∀ r, Slot.Good (Entry.of es r)) (rs : List Nat) (o : Draw) :
    rsum (all rs.length) (fun bs => shown es rs bs o) ≤ 1 := by
  induction rs with
  | nil => simp only [List.length_nil, all, rsum_cons, rsum_nil, shown]; grind
  | cons r rs ih =>
    rw [List.length_cons, sum_succ]
    simp only [shown, List.headD_cons, List.tail_cons, Bool.false_eq_true, if_false, if_true, rsum_mul]
    have t₀ : 0 ≤ rsum (all rs.length) (fun bs => shown es rs bs o) := rsum_nonneg fun bs _ => shown_nonneg good rs bs o
    have x₀ := Slot.on_nonneg (good r) o
    have y₀ := Slot.off_nonneg (Entry.of es r) o
    have xy := Slot.on_off_le (good r) o
    have one := Rat.mul_le_mul_of_nonneg_left ih y₀
    have two := Rat.mul_le_mul_of_nonneg_left ih x₀
    grind

/-- If a pattern is shown, what is seen is what would be seen without the faults of the slots, and what the pattern
flips. -/
theorem shown_sees {den : Nat} {π : Nat → Nat → Rat} {S : Draw → Nat} {name : Nat → Nat} (ok : ∀ e ∈ es, e.Ok den π S name)
    (distinct : Entry.Distinct es) {rs : List Nat} (nodup : rs.Nodup) (bs : List Bool) {o : Draw}
    (ne : shown es rs bs o ≠ 0) : S o = S (o.clear (ops es rs)) ^^^ flips name rs bs := by
  induction rs generalizing bs o with
  | nil =>
    have : o.clear (ops es []) = o := funext fun i => by simp [Draw.clear, ops]
    rw [this]; exact (Nat.xor_zero _).symm
  | cons r rs ih =>
    obtain ⟨hr, nodup⟩ := List.nodup_cons.1 nodup
    have oks : ∀ e ∈ Entry.of es r, e.Ok den π S name := fun e he => ok e (List.mem_filter.1 he).1
    have slot : ∀ e ∈ Entry.of es r, e.slot = r := fun e he => beq_iff_eq.1 (List.mem_filter.1 he).2
    have first : (if bs.headD false then Slot.on (Entry.of es r) o else Slot.off (Entry.of es r) o) ≠ 0 := fun z =>
      ne (by show _ * shown es rs bs.tail o = 0; rw [z, Rat.zero_mul])
    have rest : shown es rs bs.tail o ≠ 0 := fun z => ne (by show _ * shown es rs bs.tail o = 0; rw [z, Rat.mul_zero])
    have skip : shown es rs bs.tail (o.clear (Slot.ops (Entry.of es r))) = shown es rs bs.tail o :=
      clear_skips (fun j hj => by
        obtain ⟨e, he, rfl⟩ := List.mem_map.1 hj
        exact shown_skips (other_slot distinct hr he) _) o
    have step := ih nodup bs.tail (o := o.clear (Slot.ops (Entry.of es r))) (by rw [skip]; exact rest)
    show S o = S (o.clear (Slot.ops (Entry.of es r) ++ ops es rs)) ^^^ ((if bs.headD false then name r else 0) ^^^ flips name rs bs.tail)
    rw [Draw.clear_append, Nat.xor_comm (if bs.headD false then name r else 0) (flips name rs bs.tail), ← Nat.xor_assoc, ← step]
    by_cases b : bs.headD false = true
    · rw [if_pos b] at first ⊢; exact Slot.on_sees oks slot first
    · rw [if_neg b] at first ⊢; rw [Slot.off_clear first, Nat.xor_zero]

end

/-- A pattern is shown, independently of what does not look at the operations of the slots. -/
theorem shown_expect {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {es : List Entry}
    (distinct : Entry.Distinct es) {rs : List Nat} (nodup : rs.Nodup) (bs : List Bool) {H : Draw → Rat}
    (hH : ∀ j ∈ ops es rs, Skips H j) : E (fun o => shown es rs bs o * H o) = prob π es rs bs * E H := by
  induction rs generalizing bs H with
  | nil => simp only [shown, prob, Rat.one_mul]
  | cons r rs ih =>
    obtain ⟨hr, nodup⟩ := List.nodup_cons.1 nodup
    have here : ∀ e ∈ Entry.of es r, Skips (fun o => shown es rs bs.tail o * H o) e.j := fun e he =>
      Skips.mul (shown_skips (other_slot distinct hr he) _)
        (hH _ (List.mem_flatMap.2 ⟨r, List.mem_cons_self, List.mem_map.2 ⟨e, he, rfl⟩⟩))
    have rest : ∀ j ∈ ops es rs, Skips H j := fun j hj => by
      obtain ⟨a, ha, slot, same⟩ := mem_ops.1 hj
      exact hH j (mem_ops.2 ⟨a, ha, List.mem_cons_of_mem _ slot, same⟩)
    have own : Entry.Distinct (Entry.of es r) := List.Pairwise.filter _ distinct
    have form : (fun o => shown es (r :: rs) bs o * H o) = fun o =>
        (if bs.headD false then Slot.on (Entry.of es r) o else Slot.off (Entry.of es r) o) * (shown es rs bs.tail o * H o) :=
      funext fun o => by
        show (if bs.headD false then Slot.on (Entry.of es r) o else Slot.off (Entry.of es r) o) * shown es rs bs.tail o * H o = _
        exact Rat.mul_assoc _ _ _
    rw [form, prob]
    by_cases b : bs.headD false = true
    · simp only [b, if_true]; rw [Slot.on_expect h own here, ih nodup bs.tail rest, Rat.mul_assoc]
    · simp only [b, Bool.false_eq_true, if_false]; rw [Slot.off_expect h own here, ih nodup bs.tail rest, Rat.mul_assoc]

/-! ### The window -/

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {den : Nat} {S : Draw → Nat} {name : Nat → Nat}
  {es : List Entry} {rs : List Nat} {h : Nat}

theorem sel_nonneg (n h : Nat) (bs : List Bool) : 0 ≤ sel n h bs := Rat.add_nonneg (ind_nonneg _) (ind_nonneg _)

theorem sel_le_one {n h : Nat} (half : n < 2 * h) (bs : List Bool) : sel n h bs ≤ 1 := by
  unfold sel
  by_cases a : cnt bs = h
  · rw [ind_true a, ind_false (by omega)]; grind
  · rw [ind_false a]; have := ind_le_one (cnt bs = n - h); grind

/-- The probability of the listed patterns, next to anything that does not look at the slots. -/
theorem listed_expect (hE : Draws E π) (distinct : Entry.Distinct es) (nodup : rs.Nodup) {G : Draw → Rat}
    (hG : ∀ j ∈ ops es rs, Skips G j) : E (fun o => listed es rs h o * G o) = mass π es rs h * E G := by
  have form : (fun o => listed es rs h o * G o) = fun o =>
      rsum (all rs.length) fun bs => sel rs.length h bs * (shown es rs bs o * G o) := funext fun o => by
    rw [listed, ← rsum_mul_right]; exact rsum_congr fun bs _ => Rat.mul_assoc _ _ _
  rw [form, hE.sum, mass, ← rsum_mul_right]
  exact rsum_congr fun bs _ => by rw [hE.mul, shown_expect hE distinct nodup bs hG, Rat.mul_assoc]

theorem listed_nonneg (ok : ∀ e ∈ es, e.Ok den π S name) (o : Draw) : 0 ≤ listed es rs h o :=
  rsum_nonneg fun bs _ => Rat.mul_nonneg (sel_nonneg ..) (shown_nonneg (good_of ok) rs bs o)

theorem listed_le_one (ok : ∀ e ∈ es, e.Ok den π S name) (half : rs.length < 2 * h) (o : Draw) : listed es rs h o ≤ 1 := by
  refine Rat.le_trans (rsum_le fun bs _ => ?_) (shown_sum_le (good_of ok) rs o)
  have := Rat.mul_le_mul_of_nonneg_right (sel_le_one half bs) (shown_nonneg (good_of ok) rs bs o)
  rwa [Rat.one_mul] at this

/-- The listed patterns have at most the probability one. -/
theorem mass_le_one (hE : Draws E π) (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (nodup : rs.Nodup)
    (half : rs.length < 2 * h) : mass π es rs h ≤ 1 := by
  have eq := listed_expect (h := h) hE distinct nodup (G := fun _ => 1) fun _ _ => Skips.const 1 _
  have le := hE.mono (F := fun o => listed es rs h o * 1) (G := fun _ => 1) fun o => by
    rw [Rat.mul_one]; exact listed_le_one ok half o
  rwa [eq, hE.one, Rat.mul_one] at le

/-- **The window of a line.**  `Bad` tells from what is seen whether the decoder fails, and it does so for one of any two
runs that differ in the observable alone.  If the slots `rs` together flip the observable alone, and `low` bounds the
probabilities of a pattern with `h` slots on and of its complement from below, then the sum of `low` over these patterns
is a floor of the window. -/
theorem floor (hE : Draws E π) {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (nodup : rs.Nodup) (line : whole name rs = 1)
    (half : rs.length < 2 * h) (most : h ≤ rs.length) {low : List Bool → Rat}
    (low_nonneg : ∀ bs, 0 ≤ low bs)
    (low_le : ∀ bs ∈ all rs.length, cnt bs = h → low bs ≤ prob π es rs bs ∧ low bs ≤ prob π es rs (bs.map not)) :
    Floor E (fun o => Bad (S o)) (ops es rs) (listed es rs h)
      (rsum (all rs.length) fun bs => ind (cnt bs = h) * low bs) (mass π es rs h) where
  nonneg := listed_nonneg ok
  le_one := listed_le_one ok half
  inside j hj := fun o k => by
    show rsum _ _ = rsum _ _
    exact rsum_congr fun bs _ => by rw [shown_skips hj bs o k]
  mass G _ hG := by rw [listed_expect hE distinct nodup hG]; exact Rat.le_refl
  floor G G₀ hG := by
    -- what the decoder does if the pattern `bs` is shown
    let β (bs : List Bool) (o : Draw) : Rat := ind (Bad (S (o.clear (ops es rs)) ^^^ flips name rs bs))
    have βskips (bs : List Bool) : ∀ j ∈ ops es rs, Skips (fun o => β bs o * G o) j := fun j hj =>
      Skips.mul (fun o k => by show ind _ = ind _; rw [Draw.clear_set o hj]) (hG j hj)
    let T (bs : List Bool) : Rat := prob π es rs bs * E fun o => β bs o * G o
    have form : (fun o => ind (Bad (S o)) * (listed es rs h o * G o)) = fun o =>
        rsum (all rs.length) fun bs => sel rs.length h bs * (shown es rs bs o * (β bs o * G o)) := funext fun o => by
      rw [listed, ← rsum_mul_right, ← rsum_mul]
      refine rsum_congr fun bs _ => ?_
      by_cases z : shown es rs bs o = 0
      · rw [z]; grind
      · show _ = sel rs.length h bs * (shown es rs bs o * (ind (Bad (S (o.clear (ops es rs)) ^^^ flips name rs bs)) * G o))
        rw [← shown_sees ok distinct nodup bs z]; grind
    have sum : (E fun o => ind (Bad (S o)) * (listed es rs h o * G o)) = rsum (all rs.length) fun bs => sel rs.length h bs * T bs := by
      rw [form, hE.sum]
      exact rsum_congr fun bs _ => by rw [hE.mul, shown_expect hE distinct nodup bs (βskips bs)]
    -- a pattern with its complement
    have both : (rsum (all rs.length) fun bs => sel rs.length h bs * T bs)
        = rsum (all rs.length) fun bs => ind (cnt bs = h) * (T bs + T (bs.map not)) := by
      have split : (rsum (all rs.length) fun bs => sel rs.length h bs * T bs)
          = rsum (all rs.length) (fun bs => ind (cnt bs = h) * T bs)
            + rsum (all rs.length) (fun bs => ind (cnt bs = rs.length - h) * T bs) := by
        rw [← rsum_add]; exact rsum_congr fun bs _ => by unfold sel; grind
      rw [split, sum_not _ fun bs => ind (cnt bs = rs.length - h) * T bs, ← rsum_add]
      refine rsum_congr fun bs hbs => ?_
      have len := length_of_mem hbs
      have := cnt_not bs
      have same : ind (cnt (bs.map not) = rs.length - h) = ind (cnt bs = h) := by
        by_cases a : cnt bs = h
        · rw [ind_true a, ind_true (by omega)]
        · rw [ind_false a, ind_false (by omega)]
      rw [same]; grind
    rw [sum, both, ← rsum_mul_right]
    refine rsum_le fun bs hbs => ?_
    by_cases a : cnt bs = h
    · obtain ⟨l₁, l₂⟩ := low_le bs hbs a
      have len := length_of_mem hbs
      have e₁ : 0 ≤ E fun o => β bs o * G o := hE.nonneg fun o => Rat.mul_nonneg (ind_nonneg _) (G₀ o)
      have e₂ : 0 ≤ E fun o => β (bs.map not) o * G o := hE.nonneg fun o => Rat.mul_nonneg (ind_nonneg _) (G₀ o)
      have one : E G ≤ (E fun o => β bs o * G o) + E fun o => β (bs.map not) o * G o := by
        rw [← hE.add]
        refine hE.mono fun o => ?_
        show G o ≤ ind (Bad (S (o.clear (ops es rs)) ^^^ flips name rs bs)) * G o
          + ind (Bad (S (o.clear (ops es rs)) ^^^ flips name rs (bs.map not))) * G o
        rw [flips_not name len, line, ← Nat.xor_assoc]
        have := Rat.mul_le_mul_of_nonneg_right (pair (S (o.clear (ops es rs)) ^^^ flips name rs bs)) (G₀ o)
        grind
      have p₁ := Rat.mul_le_mul_of_nonneg_right l₁ e₁
      have p₂ := Rat.mul_le_mul_of_nonneg_right l₂ e₂
      have p₃ := Rat.mul_le_mul_of_nonneg_left one (low_nonneg bs)
      rw [ind_true a]
      show 1 * low bs * E G ≤ 1 * (prob π es rs bs * (E fun o => β bs o * G o)
        + prob π es rs (bs.map not) * E fun o => β (bs.map not) o * G o)
      grind
    · rw [ind_false a]; grind

end

/-! ## Elementary symmetric polynomials -/

/-- The product of the values at the slots that are on. -/
def pick (v : List Rat) : List Bool → Rat :=
  match v with
  | [] => fun _ => 1
  | x :: v => fun bs => (if bs.headD false then x else 1) * pick v bs.tail

/-- The sum of the products of `j` of the values. -/
def esym : List Rat → Nat → Rat
  | [], j => if j = 0 then 1 else 0
  | _ :: v, 0 => esym v 0
  | x :: v, j + 1 => esym v (j + 1) + x * esym v j

/-- The sum over the patterns with `j` slots on. -/
theorem esym_eq (v : List Rat) (j : Nat) : rsum (all v.length) (fun bs => ind (cnt bs = j) * pick v bs) = esym v j := by
  induction v generalizing j with
  | nil =>
    simp only [List.length_nil, all, rsum_cons, rsum_nil, cnt, pick, esym]
    by_cases e : j = 0
    · rw [if_pos e, ind_true e.symm]; grind
    · rw [if_neg e, ind_false fun x => e x.symm]; grind
  | cons x v ih =>
    rw [List.length_cons, sum_succ]
    simp only [cnt, pick, List.headD_cons, List.tail_cons, Bool.false_eq_true, if_false, if_true, Nat.zero_add,
      Rat.one_mul]
    cases j with
    | zero =>
      have none : (rsum (all v.length) fun bs => ind (1 + cnt bs = 0) * (x * pick v bs)) = 0 := by
        rw [← rsum_zero (all v.length)]
        exact rsum_congr fun bs _ => by rw [ind_false (by omega), Rat.zero_mul]
      rw [none, ih, esym, Rat.add_zero]
    | succ j =>
      have some : (rsum (all v.length) fun bs => ind (1 + cnt bs = j + 1) * (x * pick v bs))
          = x * rsum (all v.length) fun bs => ind (cnt bs = j) * pick v bs := by
        rw [← rsum_mul]
        refine rsum_congr fun bs _ => ?_
        have : ind (1 + cnt bs = j + 1) = ind (cnt bs = j) := by
          by_cases a : cnt bs = j
          · rw [ind_true a, ind_true (by omega)]
          · rw [ind_false a, ind_false (by omega)]
        rw [this]; grind
      rw [some, ih, ih, esym]

/-- A power, by recursion. -/
def rpow (c : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => c * rpow c n

theorem rpow_nonneg {c : Rat} (h : 0 ≤ c) (n : Nat) : 0 ≤ rpow c n := by
  induction n with
  | zero => show (0 : Rat) ≤ 1; grind
  | succ n ih => exact Rat.mul_nonneg h ih

theorem pick_nonneg {v : List Rat} (h : ∀ x ∈ v, 0 ≤ x) (bs : List Bool) : 0 ≤ pick v bs := by
  induction v generalizing bs with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons x v ih =>
    obtain ⟨hx, h⟩ := List.forall_mem_cons.1 h
    refine Rat.mul_nonneg ?_ (ih h bs.tail)
    split
    · exact hx
    · grind

/-- Values that are at most `c`. -/
theorem pick_le {v : List Rat} {c : Rat} (h : ∀ x ∈ v, 0 ≤ x ∧ x ≤ c) {bs : List Bool} (len : bs.length = v.length) :
    pick v bs ≤ rpow c (cnt bs) := by
  induction v generalizing bs with
  | nil => cases bs with
    | nil => simp only [pick, cnt, rpow]; grind
    | cons _ _ => cases len
  | cons x v ih =>
    obtain ⟨⟨x₀, xc⟩, h⟩ := List.forall_mem_cons.1 h
    cases bs with
    | nil => cases len
    | cons b bs =>
      have rest := ih h (bs := bs) (by simpa using len)
      have p₀ := pick_nonneg (fun y hy => (h y hy).1) bs
      cases b
      · simp only [pick, cnt, List.headD_cons, List.tail_cons, Bool.false_eq_true, if_false, Nat.zero_add]; grind
      · simp only [pick, cnt, List.headD_cons, List.tail_cons, if_true, Nat.add_comm 1, rpow]
        have one := Rat.mul_le_mul_of_nonneg_left rest x₀
        have two := Rat.mul_le_mul_of_nonneg_right xc (rpow_nonneg (Rat.le_trans x₀ xc) (cnt bs))
        grind

/-- Values that are at least `c`. -/
theorem le_pick {v : List Rat} {c : Rat} (c₀ : 0 ≤ c) (h : ∀ x ∈ v, c ≤ x) {bs : List Bool} (len : bs.length = v.length) :
    rpow c (cnt bs) ≤ pick v bs := by
  induction v generalizing bs with
  | nil => cases bs with
    | nil => simp only [pick, cnt, rpow]; grind
    | cons _ _ => cases len
  | cons x v ih =>
    obtain ⟨cx, h⟩ := List.forall_mem_cons.1 h
    cases bs with
    | nil => cases len
    | cons b bs =>
      have rest := ih h (bs := bs) (by simpa using len)
      cases b
      · simp only [pick, cnt, List.headD_cons, List.tail_cons, Bool.false_eq_true, if_false, Nat.zero_add]; grind
      · simp only [pick, cnt, List.headD_cons, List.tail_cons, if_true, Nat.add_comm 1, rpow]
        have one := Rat.mul_le_mul_of_nonneg_left rest c₀
        have two := Rat.mul_le_mul_of_nonneg_right cx (Rat.le_trans (rpow_nonneg c₀ (cnt bs)) rest)
        grind

/-- Larger values. -/
theorem pick_mono {x y : Nat → Rat} {rs : List Nat} (h : ∀ r ∈ rs, 0 ≤ x r ∧ x r ≤ y r) (bs : List Bool) :
    pick (rs.map x) bs ≤ pick (rs.map y) bs := by
  induction rs generalizing bs with
  | nil => exact Rat.le_refl
  | cons r rs ih =>
    obtain ⟨hr, h⟩ := List.forall_mem_cons.1 h
    have p₀ := pick_nonneg (v := rs.map x) (fun a ha => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 ha; exact (h r hr).1) bs.tail
    have rest := ih h bs.tail
    show (if bs.headD false then x r else 1) * pick (rs.map x) bs.tail ≤ (if bs.headD false then y r else 1) * pick (rs.map y) bs.tail
    split
    · have one := Rat.mul_le_mul_of_nonneg_left rest hr.1
      have two := Rat.mul_le_mul_of_nonneg_right hr.2 (Rat.le_trans p₀ rest)
      grind
    · grind

/-! ## Bounds for a line -/

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {den : Nat} {S : Draw → Nat} {name : Nat → Nat} {es : List Entry}

/-- The probability that a slot is on is at most `x r`, and next to the probability `u r` that it is off, at least
`x r * u r`. -/
structure Rates (π : Nat → Nat → Rat) (es : List Entry) (x u : Nat → Rat) : Prop where
  x_nonneg : ∀ r, 0 ≤ x r
  u_nonneg : ∀ r, 0 ≤ u r
  off_le : ∀ r, Slot.offP π (Entry.of es r) ≤ 1
  off_ge : ∀ r, u r ≤ Slot.offP π (Entry.of es r)
  on_le : ∀ r, Slot.onP π (Entry.of es r) ≤ x r
  on_ge : ∀ r, x r * u r ≤ Slot.onP π (Entry.of es r)

/-- The product of the `u`. -/
def quiet (u : Nat → Rat) : List Nat → Rat
  | [] => 1
  | r :: rs => u r * quiet u rs

theorem quiet_nonneg {u : Nat → Rat} (h : ∀ r, 0 ≤ u r) (rs : List Nat) : 0 ≤ quiet u rs := by
  induction rs with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons r rs ih => exact Rat.mul_nonneg (h r) ih

variable {x u : Nat → Rat}

theorem prob_nonneg (R : Rates π es x u) (rs : List Nat) (bs : List Bool) : 0 ≤ prob π es rs bs := by
  induction rs generalizing bs with
  | nil => show (0 : Rat) ≤ 1; grind
  | cons r rs ih =>
    refine Rat.mul_nonneg ?_ (ih bs.tail)
    split
    · exact Rat.le_trans (Rat.mul_nonneg (R.x_nonneg r) (R.u_nonneg r)) (R.on_ge r)
    · exact Rat.le_trans (R.u_nonneg r) (R.off_ge r)

/-- A pattern is at most as likely as the product over its slots that are on. -/
theorem prob_le (R : Rates π es x u) (rs : List Nat) (bs : List Bool) : prob π es rs bs ≤ pick (rs.map x) bs := by
  induction rs generalizing bs with
  | nil => exact Rat.le_refl
  | cons r rs ih =>
    have p₀ := prob_nonneg R rs bs.tail
    have rest := ih bs.tail
    show (if bs.headD false then Slot.onP π (Entry.of es r) else Slot.offP π (Entry.of es r)) * prob π es rs bs.tail
      ≤ (if bs.headD false then x r else 1) * pick (rs.map x) bs.tail
    split
    · have one := Rat.mul_le_mul_of_nonneg_left rest (R.x_nonneg r)
      have two := Rat.mul_le_mul_of_nonneg_right (R.on_le r) p₀
      grind
    · have two := Rat.mul_le_mul_of_nonneg_right (R.off_le r) p₀
      grind

/-- A pattern is at least as likely as that product, next to the probability that all slots are off. -/
theorem le_prob (R : Rates π es x u) (rs : List Nat) (bs : List Bool) :
    quiet u rs * pick (rs.map x) bs ≤ prob π es rs bs := by
  induction rs generalizing bs with
  | nil => show (1 : Rat) * 1 ≤ 1; grind
  | cons r rs ih =>
    have rest := ih bs.tail
    have q₀ := quiet_nonneg R.u_nonneg rs
    have k₀ := pick_nonneg (v := rs.map x) (fun y hy => by obtain ⟨r, _, rfl⟩ := List.mem_map.1 hy; exact R.x_nonneg r) bs.tail
    have low₀ := Rat.mul_nonneg q₀ k₀
    show u r * quiet u rs * ((if bs.headD false then x r else 1) * pick (rs.map x) bs.tail)
      ≤ (if bs.headD false then Slot.onP π (Entry.of es r) else Slot.offP π (Entry.of es r)) * prob π es rs bs.tail
    split
    · have one := Rat.mul_le_mul_of_nonneg_left rest (Rat.mul_nonneg (R.x_nonneg r) (R.u_nonneg r))
      have two := Rat.mul_le_mul_of_nonneg_right (R.on_ge r) (Rat.le_trans low₀ rest)
      grind
    · have one := Rat.mul_le_mul_of_nonneg_left rest (R.u_nonneg r)
      have two := Rat.mul_le_mul_of_nonneg_right (R.off_ge r) (Rat.le_trans low₀ rest)
      grind

/-- **The numbers of a line.**  The values `x'` are the `x`, capped at `c`, and none of them is below `l`.  If `h` values of
`c` multiply to at most what the other values of `l` multiply to, then a pattern with `h` slots on is less likely than its
complement, up to the bounds that are used here.  So the floor is at least `quiet · esym x' h`, and the mass is at most
`esym x h + esym x (n - h)`. -/
theorem bounds (hE : Draws E π) {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (R : Rates π es x u) {rs : List Nat}
    (nodup : rs.Nodup) (line : whole name rs = 1) {h : Nat} (half : rs.length < 2 * h) (most : h ≤ rs.length)
    {x' : Nat → Rat} {c l : Rat} (l₀ : 0 ≤ l) (capped : ∀ r ∈ rs, l ≤ x' r ∧ x' r ≤ c ∧ x' r ≤ x r)
    (dominated : rpow c h ≤ rpow l (rs.length - h)) :
    Floor E (fun o => Bad (S o)) (ops es rs) (listed es rs h) (quiet u rs * esym (rs.map x') h) (mass π es rs h) ∧
      0 ≤ quiet u rs * esym (rs.map x') h ∧ mass π es rs h ≤ esym (rs.map x) h + esym (rs.map x) (rs.length - h) := by
  have x'₀ (r : Nat) (hr : r ∈ rs) : 0 ≤ x' r := Rat.le_trans l₀ (capped r hr).1
  have q₀ := quiet_nonneg R.u_nonneg rs
  have k₀ (bs : List Bool) : 0 ≤ pick (rs.map x') bs :=
    pick_nonneg (fun y hy => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; exact x'₀ r hr) bs
  have below (bs : List Bool) : quiet u rs * pick (rs.map x') bs ≤ prob π es rs bs := by
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (pick_mono (fun r hr => ⟨x'₀ r hr, (capped r hr).2.2⟩) bs) q₀)
      (le_prob R rs bs)
  have value : (rsum (all rs.length) fun bs => ind (cnt bs = h) * (quiet u rs * pick (rs.map x') bs))
      = quiet u rs * esym (rs.map x') h := by
    rw [← esym_eq, List.length_map, ← rsum_mul]; exact rsum_congr fun bs _ => by grind
  have F := floor (h := h) hE pair ok distinct nodup line half most
    (low := fun bs => quiet u rs * pick (rs.map x') bs) (fun bs => Rat.mul_nonneg q₀ (k₀ bs)) fun bs hbs a => by
      refine ⟨below bs, Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ?_ q₀) (below (bs.map not))⟩
      have len := length_of_mem hbs
      have := cnt_not bs
      have up := pick_le (v := rs.map x') (c := c) (fun y hy => by
        obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; exact ⟨x'₀ r hr, (capped r hr).2.1⟩) (bs := bs) (by simpa using len)
      have down := le_pick (v := rs.map x') l₀ (fun y hy => by
        obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; exact (capped r hr).1) (bs := bs.map not) (by simpa using len)
      rw [a] at up
      rw [show cnt (bs.map not) = rs.length - h by omega] at down
      exact Rat.le_trans up (Rat.le_trans dominated down)
  rw [value] at F
  refine ⟨F, ?_, ?_⟩
  · rw [← value]
    exact rsum_nonneg fun bs _ => Rat.mul_nonneg (ind_nonneg _) (Rat.mul_nonneg q₀ (k₀ bs))
  · rw [← esym_eq, ← esym_eq, List.length_map, ← rsum_add, mass]
    refine rsum_le fun bs _ => ?_
    have p := prob_le R rs bs
    have a₀ := ind_nonneg (cnt bs = h)
    have b₀ := ind_nonneg (cnt bs = rs.length - h)
    have one := Rat.mul_le_mul_of_nonneg_left p a₀
    have two := Rat.mul_le_mul_of_nonneg_left p b₀
    unfold sel; grind

end

end Line
end LerProof
