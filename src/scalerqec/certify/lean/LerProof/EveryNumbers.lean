import LerProof.EveryCount
import LerProof.EveryCircuit
/-!
# The numbers of the count

`count d n` is a sum over all ways from side to side.  The kernel computes it for given `d` and all `n ≤ M`:

* A sum over ways of `price · Z ^ (free steps)` is one number.  If there are fewer ways than `Z - 1`, then its remainders by
  `Z ^ (n + 1)` and `Z - 1` are the sum over the ways with at most `n` free steps (`Adds.low`).
* This number needs one state for each check of a layer, and `n` turns.  `numbers` is the program, `numbers_eq` says what it computes.
* The same program with `Z = 1` adds up all prices, and so says which `Z` is large enough.

`memory_count` is the end for the circuit, for every number of rounds and every smaller `p`.
-/
namespace LerProof
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## Reading a sum off one number -/

section
variable {α : Type} {s s' : (Nat → Nat) → Nat}

/-- `s f = v₁ · f g₁ + v₂ · f g₂ + …`, with the same `v` and `g` for every `f`. -/
def Adds (s : (Nat → Nat) → Nat) : Prop := ∃ l : List (Nat × Nat), ∀ f, s f = nsum l fun x => x.1 * f x.2

theorem Adds.one (g : Nat) : Adds fun f => f g := ⟨[(1, g)], fun f => by simp⟩
theorem Adds.zero : Adds fun _ => 0 := ⟨[], fun _ => rfl⟩

theorem Adds.times (c : Nat) (h : Adds s) : Adds fun f => c * s f := by
  obtain ⟨l, h⟩ := h
  refine ⟨l.map fun x => (c * x.1, x.2), fun f => ?_⟩
  show c * s f = _
  rw [h, ← nsum_mul]; simp only [nsum, List.map_map, Function.comp_def, Nat.mul_assoc]

theorem Adds.add (h : Adds s) (h' : Adds s') : Adds fun f => s f + s' f := by
  obtain ⟨l, h⟩ := h; obtain ⟨l', h'⟩ := h'
  exact ⟨l ++ l', fun f => by show s f + s' f = _; rw [h, h', nsum_append]⟩

theorem Adds.sum (l : List α) {s : α → (Nat → Nat) → Nat} (h : ∀ a ∈ l, Adds (s a)) : Adds fun f => nsum l fun a => s a f := by
  induction l with
  | nil => exact .zero
  | cons a l ih => exact (h a List.mem_cons_self).add (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

/-- **One number has the sum**, if all prices together are less than `Z - 1`. -/
theorem Adds.low (h : Adds s) {Z n : Nat} (few : s (fun _ => 1) + 1 < Z) :
    s (fun g => if g ≤ n then 1 else 0) = s (fun g => Z ^ g) % Z ^ (n + 1) % (Z - 1) := by
  obtain ⟨l, h⟩ := h
  rw [h] at few ⊢; rw [h]
  let low := nsum l fun x => if x.2 ≤ n then x.1 * Z ^ x.2 else 0
  have a : (nsum l fun x => x.1 * Z ^ x.2) % Z ^ (n + 1) = low % Z ^ (n + 1) := by
    clear h few
    induction l with
    | nil => rfl
    | cons x l ih =>
      simp only [low, nsum_cons] at ih ⊢
      rw [Nat.add_mod, ih, ← Nat.add_mod]
      split
      · rfl
      · obtain ⟨c, hc⟩ : Z ^ (n + 1) ∣ x.1 * Z ^ x.2 := Nat.dvd_mul_left_of_dvd (Nat.pow_dvd_pow _ (by omega)) _
        rw [hc, Nat.mul_add_mod, Nat.zero_add]
  have b : low ≤ (nsum l fun x => x.1 * 1) * Z ^ n := by
    clear h a
    have pos : 0 < Z := by omega
    clear few
    induction l with
    | nil => simp [low]
    | cons x l ih =>
      simp only [low, nsum_cons, Nat.mul_one, Nat.add_mul] at ih ⊢
      refine Nat.add_le_add ?_ ih
      split
      · next h => exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right pos h)
      · exact Nat.zero_le _
  have c : low % (Z - 1) = (nsum l fun x => x.1 * if x.2 ≤ n then 1 else 0) % (Z - 1) := by
    clear h a b
    obtain ⟨y, rfl⟩ : ∃ y, Z = y + 1 := ⟨Z - 1, by omega⟩
    clear few
    rw [Nat.add_sub_cancel]
    have power : ∀ g, (y + 1) ^ g % y = 1 % y := fun g => by rw [Nat.pow_mod, Nat.add_mod_left, ← Nat.pow_mod, Nat.one_pow]
    induction l with
    | nil => rfl
    | cons x l ih =>
      simp only [low, nsum_cons] at ih ⊢
      rw [Nat.add_mod, ih, ← Nat.add_mod]
      split
      · rw [Nat.add_mod, Nat.mul_mod, power, ← Nat.mul_mod, ← Nat.add_mod]
      · simp
  have e : (nsum l fun x => x.1 * if x.2 ≤ n then 1 else 0) ≤ nsum l fun x => x.1 * 1 := by
    clear h a b c few low
    induction l with
    | nil => exact Nat.le_refl _
    | cons x l ih => simp only [nsum_cons]; refine Nat.add_le_add (Nat.mul_le_mul_left _ ?_) ih; split <;> omega
  have lt : low < Z ^ (n + 1) := by
    refine Nat.lt_of_le_of_lt b ?_
    rw [Nat.pow_succ, Nat.mul_comm]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (Nat.pow_pos (by omega))
  rw [a, Nat.mod_eq_of_lt lt, c, Nat.mod_eq_of_lt (by omega)]

theorem nsum_range_more {a b : Nat} {f : Nat → Nat} (le : a ≤ b) (h : ∀ i, a ≤ i → f i = 0) :
    nsum (List.range b) f = nsum (List.range a) f := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le le
  rw [List.range_add, nsum_append, nsum_zero (l := List.map _ _), Nat.add_zero]
  intro i hi; obtain ⟨j, -, rfl⟩ := List.mem_map.1 hi; exact h _ (by omega)
end

namespace Memory
variable (d M : Nat)

/-! ## Any weight of the free steps -/

/-- The ways on from a check with `n` more errors, after `g` free steps.  Each counts `f (free steps)`. -/
def follow (f : Nat → Nat) : Nat → Nat → Option Check → Nat
  | 0, g, none => f g
  | 0, g, some P => f (g + (d - P.1))
  | _ + 1, _, none => 0
  | n + 1, g, some P => nsum (checks d) fun Q => nsum (errors d Q) fun e => e.1 * nsum (List.range (M + 1)) fun i =>
      layers ((Q.1 : Int) - P.1).natAbs i * follow f n (g + (least P Q + i)) e.2

/-- The ways from side to side with `n + 1` errors. -/
def ways (f : Nat → Nat) (n : Nat) : Nat :=
  nsum (nearErrors d) (fun e => e.1 * follow d M f n 0 (some e.2)) +
    nsum (checks d) fun Q => nsum (errors d Q) fun e => e.1 * follow d M f n Q.1 e.2

variable {d M}

theorem follow_adds (n : Nat) : ∀ g o, Adds fun f => follow d M f n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact .one _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact .zero
    | some P => exact .sum _ fun Q _ => .sum _ fun e _ => .times _ (.sum _ fun i _ => .times _ (ih _ _))

theorem ways_adds (n : Nat) : Adds fun f => ways d M f n :=
  .add (.sum _ fun _ _ => .times _ (follow_adds n _ _)) (.sum _ fun _ _ => .sum _ fun _ _ => .times _ (follow_adds n _ _))

theorem follow_onward {m : Nat} (hm : m ≤ M) (n : Nat) : ∀ g o,
    follow d M (fun g => if g ≤ m then 1 else 0) n g o = if g ≤ m then onward d n (m - g) o else 0 := by
  induction n with
  | zero =>
    intro g o
    cases o with
    | none => rfl
    | some P => simp only [follow, onward]; split <;> split <;> (try split) <;> first | rfl | omega
  | succ n ih =>
    intro g o
    cases o with
    | none => simp [follow, onward]
    | some P =>
      simp only [follow, onward, ih]
      split
      · next h =>
        refine nsum_congr fun Q _ => nsum_congr fun e _ => ?_
        rw [nsum_range_more (a := m - g + 1) (by omega) fun i hi => by rw [if_neg (by omega), Nat.mul_zero]]
        refine congrArg _ (nsum_congr fun i _ => congrArg _ ?_)
        by_cases c : g + (least P Q + i) ≤ m
        · rw [if_pos c, if_pos (by omega), Nat.sub_sub]
        · rw [if_neg c, if_neg (by omega)]
      · next h =>
        refine nsum_zero fun Q _ => nsum_zero fun e _ => ?_
        rw [nsum_zero fun i _ => by rw [if_neg (by omega), Nat.mul_zero], Nat.mul_zero]

/-- The count is such a sum. -/
theorem ways_count {n : Nat} (hn : n + 1 ≤ M) : ways d M (fun g => if g ≤ n + 1 then 1 else 0) n = count d (n + 1) := by
  simp only [ways, follow_onward hn, count, crossings, Nat.add_sub_cancel, Nat.zero_le, if_true, Nat.sub_zero]

theorem follow_power (z n : Nat) : ∀ g o, follow d M (z ^ ·) n g o = z ^ g * follow d M (z ^ ·) n 0 o := by
  induction n with
  | zero => intro g o; cases o <;> simp [follow, Nat.pow_add]
  | succ n ih =>
    intro g o
    cases o with
    | none => rfl
    | some P =>
      simp only [follow]
      rw [← nsum_mul]; refine nsum_congr fun Q _ => ?_
      rw [← nsum_mul]; refine nsum_congr fun e _ => ?_
      rw [Nat.mul_left_comm]; refine congrArg _ ?_
      rw [← nsum_mul]; refine nsum_congr fun i _ => ?_
      rw [ih, ih (0 + _), Nat.zero_add, Nat.pow_add]; simp only [Nat.mul_left_comm, Nat.mul_assoc]

/-! ## The program -/

section
variable {α β γ : Type}

/-! The loops are written with `List.rec`, because the kernel then does the same work for each entry of a list. -/

/-- Compute a value for each entry of a list, then go on with the list of them. -/
noncomputable def each (f : α → (β → γ) → γ) (l : List α) : (List β → γ) → γ :=
  l.rec (fun k => k []) fun a _ more k => f a fun x => more fun xs => k (x :: xs)

theorem each_eq {f : α → (β → γ) → γ} {g : α → β} (h : ∀ a k, f a k = k (g a)) (l : List α) : ∀ k, each f l k = k (l.map g) := by
  induction l with
  | nil => intro k; rfl
  | cons a l ih => intro k; exact (h _ _).trans (ih _)

/-- The entry `i`, and zero behind the end. -/
noncomputable def nth (i : Nat) (l : List Nat) : Nat :=
  l.rec (fun _ => 0) (fun a _ more i => Nat.rec a (fun i _ => more i) i) i

/-- The sum of the products of two lists, and `s`. -/
noncomputable def dot (l : List Nat) : List Nat → Nat → Nat :=
  l.rec (fun _ s => s) fun a _ more k s => List.rec s (fun b k _ => force (a * b + s) (more k)) k

/-- The sum of `c · S[i]` over the pairs `(c, i)`, and `s`. -/
noncomputable def gather (S : List Nat) (l : List (Nat × Nat)) : Nat → Nat :=
  l.rec (fun s => s) fun e _ more s => force (e.1 * nth e.2 S + s) more

theorem dot_map (f g : α → Nat) (l : List α) : ∀ s, dot (l.map f) (l.map g) s = nsum l (fun a => f a * g a) + s := by
  induction l with
  | nil => intro s; exact (Nat.zero_add s).symm
  | cons a l ih => intro s; refine (force_eq _ _).trans ((ih _).trans ?_); rw [nsum_cons]; omega

theorem gather_map (S : List Nat) (f : α → Nat × Nat) (l : List α) : ∀ s, gather S (l.map f) s = nsum l (fun a => (f a).1 * nth (f a).2 S) + s := by
  induction l with
  | nil => intro s; exact (Nat.zero_add s).symm
  | cons a l ih => intro s; refine (force_eq _ _).trans ((ih _).trans ?_); rw [nsum_cons]; omega
end

theorem nth_getD (l : List Nat) : ∀ i, nth i l = l.getD i 0 := by
  induction l with
  | nil => intro i; cases i <;> rfl
  | cons a l ih => intro i; cases i with
    | zero => rfl
    | succ i => exact (ih i).trans (List.getD_cons_succ ..).symm

/-- The errors at a check as a row with one price for each place of the state. -/
def spread (E : List (Nat × Nat)) (i : Nat) : Nat := nsum E fun e => cond (Nat.beq e.2 i) e.1 0

theorem nsum_comm {α β : Type} (l : List α) (k : List β) (f : α → β → Nat) :
    nsum l (fun a => nsum k fun b => f a b) = nsum k fun b => nsum l fun a => f a b := by
  induction l with
  | nil => exact (nsum_zero fun _ _ => rfl).symm
  | cons a l ih =>
    rw [nsum_cons, ih]; clear ih
    induction k with
    | nil => rfl
    | cons b k ih => simp only [nsum_cons] at ih ⊢; omega

theorem dot_spread (E : List (Nat × Nat)) {S : List Nat} {n : Nat} (hS : S.length = n) :
    dot ((List.range n).map (spread E)) S 0 = nsum E fun e => e.1 * nth e.2 S := by
  subst hS
  have self : S = (List.range S.length).map fun i => nth i S := by
    refine List.ext_getElem (by simp) fun i h _ => ?_
    rw [List.getElem_map, List.getElem_range, nth_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; rfl
  conv => lhs; rw [self]
  rw [List.length_map, List.length_range, dot_map, Nat.add_zero]
  simp only [spread, Nat.mul_comm, ← nsum_mul]
  rw [nsum_comm]
  refine nsum_congr fun e _ => ?_
  by_cases h : e.2 < S.length
  · obtain ⟨u, v, uv⟩ := List.append_of_mem (List.mem_range.2 h)
    have nodup := uv ▸ List.nodup_range (n := S.length)
    have off : ∀ l : List Nat, e.2 ∉ l → nsum l (fun i => cond (Nat.beq e.2 i) e.1 0 * nth i S) = 0 := fun l hl => nsum_zero fun i hi => by
      have : Nat.beq e.2 i = false := by rw [← Bool.not_eq_true, Nat.beq_eq]; exact fun h => hl (h ▸ hi)
      rw [this]; exact Nat.zero_mul _
    have apart := List.nodup_append.1 nodup
    rw [uv, nsum_append, nsum_cons, off u fun h => apart.2.2 _ h _ List.mem_cons_self rfl, off v (List.nodup_cons.1 apart.2.1).1, Nat.beq_refl]
    simp
  · rw [nsum_zero fun i hi => ?_, nth_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.not_lt.1 h)]
    · simp
    · have : Nat.beq e.2 i = false := by rw [← Bool.not_eq_true, Nat.beq_eq]; have := List.mem_range.1 hi; omega
      rw [this]; exact Nat.zero_mul _

/-- The turns.  `S` has the ways on from the far side and from each check; `links` has the errors at each check, `K` the free steps from check
to check, `near` the errors at the near side, and `ends` the free steps from there. -/
noncomputable def turns (B : Nat) (links K : List (List Nat)) (near : List (Nat × Nat)) (ends : List Nat) :
    Nat → List Nat → List Nat
  | 0, _ => []
  | m + 1, S => each (fun row k => force (dot row S 0) k) links fun G =>
      force (dot ends G (gather S near 0)) fun x => x :: each (fun row k => force (dot row G 0 % B) k) K fun F => turns B links K near ends m (0 :: F)

variable (d M) in
/-- For `n < M` the number `ways d M (z ^ ·) n`, up to multiples of `B`. -/
noncomputable def numbers (z B : Nat) : List Nat :=
  each (fun (Q : Check) k => force Q.1 fun l => force Q.2 fun a => k (l, a)) (checks d) fun C =>
  each (fun Q k => each (fun e k => force e.1 fun c => force (e.2.elim 0 fun P => C.idxOf P + 1) fun i => k (c, i)) (errors d Q) fun E =>
    each (fun i k => force (spread E i) k) (List.range (C.length + 1)) k) C fun links =>
  each (fun L k => force (nsum (List.range (M + 1)) fun i => layers L i * z ^ i) k) (List.range d) fun series =>
  each (fun P : Check => each (fun (Q : Check) k => force (z ^ least P Q * nth ((Q.1 : Int) - P.1).natAbs series % B) k) C) C fun K =>
  each (fun e k => force e.1 fun c => force (C.idxOf e.2 + 1) fun i => k (c, i)) (nearErrors d) fun near =>
  each (fun Q k => force (z ^ Q.1) k) C fun ends =>
  each (fun P k => force (z ^ (d - P.1) % B) k) C fun S => turns B links K near ends M (1 :: S)

/-! ## What the program computes -/

theorem nth_idxOf {f : Check → Nat} {P : Check} {l : List Check} (h : P ∈ l) : nth (l.idxOf P) (l.map f) = f P := by
  have lt := List.idxOf_lt_length_iff.2 h
  rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem lt, List.getElem_idxOf]; rfl

theorem nsum_mod {α : Type} {B : Nat} {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a % B = g a % B) : nsum l f % B = nsum l g % B := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [nsum_cons, nsum_cons, Nat.add_mod, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb), ← Nat.add_mod]

theorem mul_mod_right {B x y : Nat} (c : Nat) (h : x % B = y % B) : c * x % B = c * y % B := by rw [Nat.mul_mod, h, ← Nat.mul_mod]

/-- The place of a check in the state; the far side is the first one. -/
def slot (d : Nat) (o : Option Check) : Nat := o.elim 0 fun P => (checks d).idxOf P + 1

/-- Where an error can lead to. -/
def Seen (d : Nat) (o : Option Check) : Prop := ∀ P, o = some P → P ∈ checks d

theorem errors_seen {Q : Check} (hQ : Q ∈ checks d) {e : Nat × Option Check} (he : e ∈ errors d Q) : Seen d e.2 := by
  intro P hP
  have h := mem_checks.1 hQ
  obtain ⟨δ, -, he⟩ := List.mem_flatMap.1 he
  rcases List.mem_append.1 he with he | he
  · split at he
    · next c =>
      cases List.mem_singleton.1 he
      simp only at hP
      split at hP
      · cases hP
      · cases hP
        have := c.1
        exact mem_checks.2 ⟨by simp only; omega, by simp only; omega, c⟩
    · cases he
  · split at he
    · next c =>
      cases List.mem_singleton.1 he
      cases hP
      exact mem_checks.2 ⟨by simp only; omega, by simp only; omega, c.2.2⟩
    · cases he

theorem near_seen (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Nat × Check} (he : e ∈ nearErrors d) : e.2 ∈ checks d := by
  obtain ⟨j, hj, he⟩ := List.mem_flatMap.1 he
  obtain ⟨δ, -, he⟩ := List.mem_flatMap.1 he
  split at he
  · cases List.mem_singleton.1 he
    have := List.mem_range.1 hj
    exact mem_checks.2 ⟨Nat.le_refl _, by simp only; omega, by unfold Column; simp only; omega⟩
  · cases he

/-- The state after `n` errors. -/
def Holds (d M z B n : Nat) (S : List Nat) : Prop := ∀ o, Seen d o → nth (slot d o) S % B = follow d M (z ^ ·) n 0 o % B

theorem turns_ways (odd : d % 2 = 1) (hd : 2 ≤ d) {z B : Nat} {links K near ends}
    (hl : links = (checks d).map fun Q => (List.range ((checks d).length + 1)).map (spread ((errors d Q).map fun e => (e.1, slot d e.2))))
    (hK : K = (checks d).map fun P => (checks d).map fun Q =>
      z ^ least P Q * nsum (List.range (M + 1)) (fun i => layers ((Q.1 : Int) - P.1).natAbs i * z ^ i) % B)
    (hn : near = (nearErrors d).map fun e => (e.1, slot d (some e.2))) (he : ends = (checks d).map fun Q => z ^ Q.1)
    (m : Nat) : ∀ n S, S.length = (checks d).length + 1 → Holds d M z B n S → ∀ i < m, nth i (turns B links K near ends m S) % B = ways d M (z ^ ·) (n + i) % B := by
  induction m with
  | zero => intro n S _ _ i hi; exact absurd hi (Nat.not_lt_zero _)
  | succ m ih =>
    intro n S len hS i hi
    let G (Q : Check) : Nat := nsum (errors d Q) fun e => e.1 * nth (slot d e.2) S
    have G_eq : ∀ Q ∈ checks d, G Q % B = (nsum (errors d Q) fun e => e.1 * follow d M (z ^ ·) n 0 e.2) % B := fun Q hQ =>
      nsum_mod fun e he => mul_mod_right _ (hS _ (errors_seen hQ he))
    have step : turns B links K near ends (m + 1) S =
        (nsum (checks d) (fun Q => z ^ Q.1 * G Q) + nsum (nearErrors d) fun e => e.1 * nth (slot d (some e.2)) S) ::
          turns B links K near ends m (0 :: (checks d).map fun P => nsum (checks d) (fun Q =>
            z ^ least P Q * nsum (List.range (M + 1)) (fun i => layers ((Q.1 : Int) - P.1).natAbs i * z ^ i) % B * G Q) % B) := by
      rw [turns, each_eq (g := fun l => dot l S 0) fun a k => force_eq .., force_eq, each_eq (g := fun row => dot row _ 0 % B) fun a k => force_eq ..]
      subst hl hK hn he
      simp only [List.map_map, Function.comp_def, gather_map, dot_map, dot_spread _ len, Nat.add_zero, nsum, List.map_map]
      rfl
    rw [step]
    cases i with
    | zero =>
      show (_ + _) % B = _
      rw [ways, Nat.add_comm, Nat.add_mod, Nat.add_mod (nsum _ _)]
      congr 2
      · exact nsum_mod fun e he => mul_mod_right _ (hS _ fun P hP => by cases hP; exact near_seen odd hd he)
      · refine nsum_mod fun Q hQ => ?_
        rw [mul_mod_right _ (G_eq Q hQ), ← nsum_mul]
        refine congrArg (· % B) (nsum_congr fun e _ => ?_)
        rw [follow_power z _ Q.1, Nat.mul_left_comm]; rfl
    | succ i =>
      show nth i (turns ..) % B = _
      rw [ih (n + 1) _ (by simp) ?_ i (by omega), Nat.add_right_comm n 1 i]; rfl
      intro o ho
      cases o with
      | none => rfl
      | some P =>
        have hP := ho P rfl
        show nth ((checks d).idxOf P) (List.map _ _) % B = _
        rw [nth_idxOf hP, Nat.mod_mod, follow]
        refine nsum_mod fun Q hQ => ?_
        rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, mul_mod_right _ (G_eq Q hQ), ← nsum_mul]
        refine congrArg (· % B) (nsum_congr fun e _ => ?_)
        rw [Nat.mul_left_comm]
        refine congrArg _ ?_
        rw [Nat.mul_right_comm, ← nsum_mul]
        refine nsum_congr fun i _ => ?_
        rw [follow_power z _ (0 + _), Nat.zero_add, Nat.pow_add]
        simp only [Nat.mul_left_comm, Nat.mul_assoc, Nat.mul_comm]

/-- **The program computes the ways.** -/
theorem numbers_eq (odd : d % 2 = 1) (hd : 2 ≤ d) (z B : Nat) {n : Nat} (hn : n < M) :
    nth n (numbers d M z B) % B = ways d M (z ^ ·) n % B := by
  have two (f : List Check → List Nat) :
      each (fun (Q : Check) k => force Q.1 fun l => force Q.2 fun a => k (l, a)) (checks d) f = f (checks d) := by
    rw [each_eq (g := id) fun a k => by rw [force_eq, force_eq]; rfl, List.map_id]
  rw [numbers, two,
    each_eq (g := fun Q => (List.range ((checks d).length + 1)).map (spread ((errors d Q).map fun e => (e.1, slot d e.2)))) fun Q k => by
      rw [each_eq (g := fun e : Nat × Option Check => (e.1, slot d e.2)) fun e k => by rw [force_eq, force_eq]; rfl]
      exact each_eq (fun _ _ => force_eq ..) _ _,
    each_eq (g := fun L => nsum (List.range (M + 1)) fun i => layers L i * z ^ i) fun _ _ => force_eq ..,
    each_eq (g := fun P : Check => (checks d).map fun Q : Check => z ^ least P Q * nth ((Q.1 : Int) - P.1).natAbs
      ((List.range d).map fun L => nsum (List.range (M + 1)) fun i => layers L i * z ^ i) % B) fun P k =>
        each_eq (fun _ _ => force_eq ..) _ _,
    each_eq (g := fun e : Nat × Check => (e.1, slot d (some e.2))) fun e k => by rw [force_eq, force_eq]; rfl,
    each_eq (g := fun Q : Check => z ^ Q.1) fun _ _ => force_eq .., each_eq (g := fun P : Check => z ^ (d - P.1) % B) fun _ _ => force_eq ..]
  have := turns_ways (M := M) odd hd (z := z) (B := B) rfl (K := (checks d).map fun P : Check => (checks d).map fun Q : Check =>
      z ^ least P Q * nth ((Q.1 : Int) - P.1).natAbs ((List.range d).map fun L => nsum (List.range (M + 1)) fun i => layers L i * z ^ i) % B)
    (List.map_congr_left fun P hP => List.map_congr_left fun Q hQ => ?_) rfl rfl M 0 (1 :: (checks d).map fun P => z ^ (d - P.1) % B) (by simp) ?_ n hn
  · rwa [Nat.zero_add] at this
  · have := mem_checks.1 hP; have := mem_checks.1 hQ
    rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega)]; rfl
  · intro o ho
    cases o with
    | none => show 1 % B = z ^ 0 % B; rw [Nat.pow_zero]
    | some P =>
      show nth ((checks d).idxOf P) (List.map _ _) % B = _
      rw [nth_idxOf (ho P rfl), Nat.mod_mod, follow, Nat.zero_add]

/-- **The count, read off a number.** -/
theorem count_numbers (odd : d % 2 = 1) (hd : 2 ≤ d) {Z n : Nat} (hn : n < M) (few : nth n (numbers d M 1 0) + 1 < Z) :
    count d (n + 1) = nth n (numbers d M Z (Z ^ (M + 1))) % Z ^ (n + 2) % (Z - 1) := by
  have one := numbers_eq (M := M) odd hd 1 0 hn
  simp only [Nat.mod_zero, Nat.one_pow] at one
  have all := numbers_eq (M := M) odd hd Z (Z ^ (M + 1)) hn
  have down : ∀ x, x % Z ^ (M + 1) % Z ^ (n + 2) = x % Z ^ (n + 2) := fun x =>
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (by omega))
  rw [← ways_count (M := M) (by omega), (ways_adds n).low (one ▸ few), ← down, ← all, down]

/-! ## The end for the circuit -/

/-- For one layer: `count d k · (p/15)^k + … + count d M · (p/15)^M`, with the counts read off the numbers `A`, and what more than `M` errors can do. -/
noncomputable def layerSum (d M Z : Nat) (A : List Nat) (p : Rat) : Rat :=
  rsum (List.range' ((d + 1) / 2) (M + 1 - (d + 1) / 2)) (fun n => (nth (n - 1) A % Z ^ (n + 1) % (Z - 1) : Nat) * (p / 15) ^ n) +
    (d / 2 + 1 : Nat) * (3 / 16) * (600 * p) ^ (M + 1) / (5 / 4) ^ d

/-- The number `Z` with room for `w` bits.  Any large one would do, but not a power of 2: the kernel finds numbers that it has seen by their last
64 bits, and these would be zero for all multiples of `Z`. -/
def room (w : Nat) : Nat := 2 ^ w + 11400714819323198485

/-- What the kernel computes: `w` bits are wide enough for the sum of all prices, and the sum for one layer is at most `c`. -/
noncomputable def Fits (d M w : Nat) (p c : Rat) : Bool :=
  force (room w) fun Z => force (Z ^ (M + 1)) fun B =>
    each (fun a k => force a k) (numbers d M 1 0) (fun T => decide (1 < Z ∧ (d + 1) / 2 ≤ M) && T.all fun t => decide (t + 1 < Z)) &&
      each (fun a k => force a k) (numbers d M Z B) fun A => decide (0 < p ∧ 600 * p ≤ 1 ∧ layerSum d M Z A p ≤ c)

theorem fits_spec {w : Nat} {p c : Rat} (h : Fits d M w p c = true) : 0 < p ∧ 600 * p ≤ 1 ∧ (d + 1) / 2 ≤ M ∧
    (∀ n < M, nth n (numbers d M 1 0) + 1 < room w) ∧ layerSum d M (room w) (numbers d M (room w) (room w ^ (M + 1))) p ≤ c := by
  have id_eq (l : List Nat) {γ : Type} (k : List Nat → γ) : each (fun a k => force a k) l k = k l := by
    rw [each_eq (g := fun a => a) (fun _ _ => force_eq _ _), List.map_id']
  rw [Fits, force_eq, force_eq, id_eq, id_eq, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄, h₅, h₆⟩ := h
  refine ⟨h₄, h₅, h₂, fun n _ => ?_, h₆⟩
  by_cases hn : n < (numbers d M 1 0).length
  · have := of_decide_eq_true (h₃ _ (List.getElem_mem hn))
    rwa [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hn]
  · rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.not_lt.1 hn)]; exact h₁

/-- The numbers of the kernel are the counts. -/
theorem fits_sum {w : Nat} {p c : Rat} (h : Fits d M w p c = true) (odd : d % 2 = 1) (hd : 3 ≤ d) :
    rsum (List.range' ((d + 1) / 2) (M + 1 - (d + 1) / 2)) (fun n => count d n * (p / 15) ^ n) +
      (d / 2 + 1 : Nat) * (3 / 16) * (600 * p) ^ (M + 1) / (5 / 4) ^ d ≤ c := by
  obtain ⟨-, -, -, few, le⟩ := fits_spec h
  refine Rat.le_trans (le_of_same ?_) le
  rw [layerSum]; refine congrArg (· + _) (rsum_congr fun n hn => ?_)
  obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by have := List.mem_range'_1.1 hn; omega⟩
  have := List.mem_range'_1.1 hn
  rw [count_numbers odd (by omega) (by omega) (few n (by omega)), Nat.add_sub_cancel]

/-- A power of a smaller number, compared with one that has fewer factors. -/
theorem pow_split {t : Rat} (t₀ : 0 ≤ t) (t₁ : t ≤ 1) {k n : Nat} (h : k ≤ n) : t ^ n ≤ t ^ k := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  induction m with
  | zero => exact Rat.le_refl
  | succ m ih =>
    rw [← Nat.add_assoc, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left t₁ (Rat.pow_nonneg t₀)) (by rw [Rat.mul_one]; exact ih (by omega))

/-- The end on the graph, for every number of rounds and every `p ≤ p₀`. -/
theorem net_numbers {w : Nat} {p₀ c : Rat} (H : Fits d M w p₀ c = true) (odd : d % 2 = 1) (hd : 3 ≤ d) (r : Nat) {p : Rat} (p₁ : 0 ≤ p)
    (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * c * (p / p₀) ^ ((d + 1) / 2) := by
  obtain ⟨pos, top, long, -, -⟩ := fits_spec H
  have closes : Closes (19 / 2) (5 / 4) (1 / 600) (99 / 15) (95 / 15 * (5 / 4) + 132 / 15 + 91 / 15 * (4 / 5)) (3 / 16) := by
    constructor <;> decide +kernel
  refine Rat.le_trans (net_count d r ((d + 1) / 2) M odd hd (by omega) (by omega) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    closes p₁ (by grind) cover) ?_
  let t := p / p₀
  have ne : p₀ ≠ 0 := Rat.ne_of_gt pos
  have inv₀ : 0 ≤ p₀⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pos)
  have t₀ : 0 ≤ t := by show 0 ≤ p / p₀; rw [Rat.div_def]; exact Rat.mul_nonneg p₁ inv₀
  have t₁ : t ≤ 1 := by
    show p / p₀ ≤ 1
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ ne]; exact Rat.mul_le_mul_of_nonneg_right p₂ inv₀
  have p_eq : p = p₀ * t := by show p = p₀ * (p / p₀); grind
  have q₀ : 0 ≤ p₀ / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have T₀ : 0 ≤ t ^ ((d + 1) / 2) := Rat.pow_nonneg t₀
  have sum : rsum (List.range' ((d + 1) / 2) (M + 1 - (d + 1) / 2)) (fun n => count d n * (p / 15) ^ n) ≤
      t ^ ((d + 1) / 2) * rsum (List.range' ((d + 1) / 2) (M + 1 - (d + 1) / 2)) (fun n => count d n * (p₀ / 15) ^ n) := by
    rw [← rsum_mul]
    refine rsum_le fun n hn => ?_
    rw [show p / 15 = p₀ / 15 * t by rw [p_eq]; grind, mul_pow]
    have := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (List.mem_range'_1.1 hn).1)
      (Rat.mul_nonneg (Rat.natCast_nonneg (a := count d n)) (Rat.pow_nonneg (n := n) q₀))
    grind
  have six : (0 : Rat) ≤ (600 * p₀) ^ (M + 1) := Rat.pow_nonneg (by grind)
  have rest : (p / (1 / 600)) ^ (M + 1) ≤ t ^ ((d + 1) / 2) * (600 * p₀) ^ (M + 1) := by
    rw [show p / (1 / 600) = 600 * p₀ * t by rw [p_eq]; grind, mul_pow, Rat.mul_comm (t ^ _)]
    exact Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (by omega)) six
  have k₀ : (0 : Rat) ≤ (d / 2 + 1 : Nat) * (3 / 16) * ((5 / 4) ^ d)⁻¹ :=
    Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel)) (Rat.le_of_lt (Rat.inv_pos.2 (Rat.pow_pos (by decide +kernel))))
  have tail := Rat.mul_le_mul_of_nonneg_left rest k₀
  have whole := Rat.mul_le_mul_of_nonneg_left (fits_sum H odd hd) T₀
  have all := Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (add_le sum tail) (Rat.le_trans (le_of_same (by rw [Rat.div_def]; grind)) whole)) r₀
  refine Rat.le_trans (le_of_same ?_) (Rat.le_trans all (le_of_same (by show _ = (r + 1) * c * t ^ _; grind)))
  rw [Rat.div_def, Rat.natCast_mul, Rat.natCast_add r 1]; grind

end Memory

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching`**, for one odd distance `d ≥ 3`, every number of rounds `r ≥ 1`
that fits into the memory of the program, and every `p = a / b ≤ p₀`.  The answer is another value than the flip of `Z̄` with
probability at most `(r + 1) · c · (p / p₀) ^ ((d + 1) / 2)`.  The kernel computes one sum for `d` and `p₀`, and compares it with `c`. -/
theorem memory_count {d M w : Nat} {p₀ c : Rat} (H : Memory.Fits d M w p₀ c = true) (r a b long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).otherAnswer .le
      ((r + 1) * c * (a / b / p₀) ^ ((d + 1) / 2)) :=
  Memory.matching_end odd (by omega) hr pos small fits (Memory.net_numbers H odd hd r (ratio_nonneg a b) low
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) propose

end LerProof
