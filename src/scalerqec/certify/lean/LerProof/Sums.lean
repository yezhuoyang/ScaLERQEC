import LerProof.Eval
/-!
# Sums, masks and counting

`tot n f` is the sum of `f` below `n`, and `flips l` is the mask with the bits in the list `l`.  This file has the rules for
them that the proofs about the search need, and an argument by counting: if each member of a list has its own partner in a
second list, which is not longer, then the second list has nothing but partners.
-/
namespace LerProof
open DecoderProof

/-! ## Sums -/

/-- A sum of zeros. -/
theorem tot_zero (n : Nat) : (tot n fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ih]

/-- The sum of `f + g`, and that of `c * f`. -/
theorem tot_plus (n : Nat) (f g : Nat → Nat) : (tot n fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tot, ih]; omega

theorem tot_scale (c n : Nat) (f : Nat → Nat) : (tot n fun i => c * f i) = c * tot n f := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, tot, ih, Nat.mul_add]

/-- The first summand, and then the others. -/
theorem tot_first (n : Nat) (f : Nat → Nat) : tot (n + 1) f = f 0 + tot n fun i => f (i + 1) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ih, tot]; omega

/-- Only one summand is not zero. -/
theorem tot_single {n a : Nat} (ha : a < n) (f : Nat → Nat) : (tot n fun i => if i = a then f i else 0) = f a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [tot]
    by_cases e : a = n
    · subst e
      rw [if_pos rfl, tot_congr fun i hi => if_neg (by omega), tot_zero, Nat.add_zero]
    · rw [if_neg (by omega), ih (by omega), Nat.zero_add]

/-- A geometric sum. -/
theorem tot_powers (p w n : Nat) : ((2 ^ w - 1) * tot n fun i => 2 ^ (p + w * i)) = 2 ^ p * (2 ^ (w * n) - 1) := by
  induction n with
  | zero => simp [tot]
  | succ n ih =>
    have := Nat.two_pow_pos (w * n)
    have := Nat.le_mul_of_pos_left (2 ^ (w * n)) (Nat.two_pow_pos w)
    rw [tot, Nat.mul_add, ih, Nat.pow_add, Nat.mul_left_comm, ← Nat.mul_add, Nat.mul_succ, Nat.pow_add, Nat.sub_mul,
      Nat.one_mul, Nat.mul_comm (2 ^ (w * n))]
    congr 1; omega

/-- If each summand of `f` is at most that of `g`, but the sum is not smaller, then the summands agree. -/
theorem eq_of_tot_le {n : Nat} {f g : Nat → Nat} (h : ∀ i < n, f i ≤ g i) (sum : tot n g ≤ tot n f) :
    ∀ i < n, g i = f i := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    have := h n (by omega)
    have := tot_mono fun i hi => h i (Nat.lt_succ_of_lt hi)
    simp only [tot] at sum
    intro i hi
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact ih (fun i hi => h i (Nat.lt_succ_of_lt hi)) (by omega) i hi
    · omega

/-- A sum over the numbers below `n` that have a property is a sum over the list of these numbers. -/
theorem tot_filter (n : Nat) (p : Nat → Bool) (f : Nat → Nat) :
    (tot n fun i => if p i then f i else 0) = (((List.range n).filter p).map f).sum := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [tot, ih, List.range_succ, List.filter_append, List.map_append, List.sum_append, Nat.add_comm]
    cases h : p n <;> simp [h]

/-- The number of the numbers below `n` that have a property. -/
theorem tot_count (n : Nat) (p : Nat → Bool) : (tot n fun i => (p i).toNat) = ((List.range n).filter p).length := by
  have := tot_filter n p fun _ => 1
  rw [List.map_const', List.sum_replicate_nat, Nat.mul_one] at this
  rw [← this]
  exact tot_congr fun i _ => by cases p i <;> rfl

/-! ## Masks -/

section
variable {l : List Nat} (hl : l.Nodup)
include hl

/-- If no number occurs twice in `l`, then the bits of `flips l` are the members of `l`. -/
theorem testBit_flips (c : Nat) : (flips l).testBit c = decide (c ∈ l) := by
  induction l with
  | nil => simp [flips]
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    rw [flips, Nat.testBit_xor, Nat.testBit_two_pow, ih hl]
    by_cases e : a = c
    · subst e; simp [ha]
    · simp [e, Ne.symm e]

/-- A sum over the bits of such a mask is a sum over the list. -/
theorem tot_flips {m : Nat} (hm : ∀ i ∈ l, i < m) (f : Nat → Nat) :
    (tot m fun c => if (flips l).testBit c then f c else 0) = (l.map f).sum := by
  simp only [testBit_flips hl, decide_eq_true_eq]
  induction l with
  | nil => simp [tot_zero]
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    rw [List.forall_mem_cons] at hm
    have split (c : Nat) : (if c ∈ a :: l then f c else 0) = (if c = a then f c else 0) + if c ∈ l then f c else 0 := by
      by_cases e : c = a
      · subst e; simp [ha]
      · simp [e]
    rw [funext split, tot_plus, tot_single hm.1, ih hl hm.2, List.map_cons, List.sum_cons]

/-- The mask has as many bits as the list has members. -/
theorem tot_flips_toNat {m : Nat} (hm : ∀ i ∈ l, i < m) : (tot m fun c => ((flips l).testBit c).toNat) = l.length := by
  have := tot_flips hl hm fun _ => 1
  rw [List.map_const', List.sum_replicate_nat, Nat.mul_one] at this
  rw [← this]
  exact tot_congr fun c _ => by cases (flips l).testBit c <;> rfl

/-- Such a mask has no bits from `m` on, if the members of the list are below `m`. -/
theorem flips_lt {m : Nat} (hm : ∀ i ∈ l, i < m) : flips l < 2 ^ m :=
  Nat.lt_pow_two_of_testBit _ fun i hi => by
    rw [testBit_flips hl]; exact decide_eq_false fun h => Nat.not_le.2 (hm i h) hi

/-- Such a mask is the sum of its bits. -/
theorem flips_sum {m : Nat} (hm : ∀ i ∈ l, i < m) : flips l = (l.map (2 ^ ·)).sum := by
  have bits (x m : Nat) : (tot m fun c => if x.testBit c then 2 ^ c else 0) = x % 2 ^ m := by
    induction m with
    | zero => simp [tot, Nat.mod_one]
    | succ m ih => rw [tot, ih, Nat.pow_succ, Nat.mod_mul, ← Nat.toNat_testBit]; cases x.testBit m <;> simp [Nat.add_comm]
  rw [← tot_flips hl hm, bits, Nat.mod_eq_of_lt (flips_lt hl hm)]

end

/-! ## Counting -/

/-- `R a b` says that `b` is a partner of `a`, and different `a` have different partners.  If each member of `l` has a
partner in `k`, then `k` is at least as long as `l`.  If it is not longer, then all members of `k` are partners, and sums
over both lists agree. -/
theorem partners {α β : Type} {R : α → β → Prop} (one : ∀ a a' b, R a b → R a' b → a = a') {l : List α} (hl : l.Nodup)
    {k : List β} (h : ∀ a ∈ l, ∃ b ∈ k, R a b) : l.length ≤ k.length ∧ (k.length ≤ l.length → (∀ b ∈ k, ∃ a ∈ l, R a b) ∧
      ∀ (f : α → Nat) (g : β → Nat), (∀ a b, R a b → g b = f a) → (k.map g).sum = (l.map f).sum) := by
  induction l generalizing k with
  | nil =>
    refine ⟨Nat.zero_le _, fun short => ?_⟩
    obtain rfl := List.length_eq_zero_iff.1 (Nat.le_zero.1 short)
    simp
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    obtain ⟨b, hb, r⟩ := h a List.mem_cons_self
    -- take `b` out of the list
    obtain ⟨s, t, rfl⟩ := List.append_of_mem hb
    obtain ⟨le, rest⟩ := ih hl (k := s ++ t) fun a' ha' => by
      obtain ⟨b', hb', r'⟩ := h a' (List.mem_cons_of_mem a ha')
      have other : b' ≠ b := fun e => ha (one a a' b r (e ▸ r') ▸ ha')
      exact ⟨b', by simpa [other] using hb', r'⟩
    simp only [List.length_append, List.length_cons] at le rest ⊢
    refine ⟨by omega, fun short => ?_⟩
    obtain ⟨all, sum⟩ := rest (by omega)
    refine ⟨fun b' hb' => ?_, fun f g hfg => ?_⟩
    · by_cases e : b' = b
      · exact ⟨a, List.mem_cons_self, e ▸ r⟩
      · obtain ⟨a', ha', r'⟩ := all b' (by simpa [e] using hb')
        exact ⟨a', List.mem_cons_of_mem a ha', r'⟩
    · have := sum f g hfg
      simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons] at this ⊢
      rw [hfg a b r]; omega

end LerProof
