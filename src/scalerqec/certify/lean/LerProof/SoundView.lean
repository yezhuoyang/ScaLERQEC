import LerProof.SoundPass
import LerProof.SoundExtract
/-!
# Soundness of the backward pass: measurement results

The pass looks at a run through `view`, the set of the followed detectors and of the observable that are flipped in the
run.  The table `results` tells what inverting one result changes in this view.  The check of the table goes through the
sets of results that belong to the detectors.  Each of their members has the bit of the detector in the table, and the
sum of all entries shows that there are no other bits.
-/
namespace LerProof
open DecoderProof

/-! ## Tables of numbers -/

namespace Bin

/-- The entries of a node are those of its left side and then those of its right side. -/
private theorem fills_node (k : Nat) (l r : Bin) (lo hi : Nat) :
    (node k l r).fills lo hi = true ↔ l.fills lo k = true ∧ r.fills k hi = true := test_iff

/-- Where a node has its entries. -/
private theorem get_node (k : Nat) (l r : Bin) (i : Nat) : (node k l r).get i = if k ≤ i then r.get i else l.get i := by
  change (if! (Nat.ble k i) then (r.get i) else (l.get i) : Nat) = _
  rw [choose_eq]; simp only [Nat.ble_eq]

/-- A table has at least one entry. -/
private theorem fills_lt {t : Bin} {lo hi : Nat} (h : t.fills lo hi = true) : lo < hi := by
  induction t generalizing lo hi with
  | leaf => exact Nat.le_of_eq (Nat.eq_of_beq_eq_true h)
  | node k l r il ir => obtain ⟨h₁, h₂⟩ := (fills_node ..).1 h; exact Nat.lt_trans (il h₁) (ir h₂)

/-- Numbers beyond the last entry give the last entry. -/
private theorem get_beyond {t : Bin} {lo hi : Nat} (h : t.fills lo hi = true) {i j : Nat} (hi' : hi ≤ i + 1)
    (hj : hi ≤ j + 1) : t.get i = t.get j := by
  induction t generalizing lo hi with
  | leaf => rfl
  | node k l r il ir =>
    obtain ⟨_, h₂⟩ := (fills_node ..).1 h
    have := fills_lt h₂
    rw [get_node, get_node, if_pos (by omega), if_pos (by omega)]; exact ir h₂ hi' hj

/-- The sum of a table is the sum over its numbers. -/
private theorem sum_eq {t : Bin} {lo hi : Nat} (h : t.fills lo hi = true) {g : Nat → Nat}
    (hg : ∀ i, lo ≤ i → i < hi → g i = t.get i) : tot hi g = tot lo g + t.sum := by
  induction t generalizing lo hi with
  | leaf a =>
    obtain rfl : lo + 1 = hi := Nat.eq_of_beq_eq_true h
    rw [tot, hg lo (Nat.le_refl _) (Nat.lt_succ_self _), Nat.add_comm]; rfl
  | node k l r il ir =>
    obtain ⟨h₁, h₂⟩ := (fills_node ..).1 h
    have := fills_lt h₁; have := fills_lt h₂
    rw [ir h₂ fun i a b => by rw [hg i (by omega) b, get_node, if_pos a],
      il h₁ fun i a b => by rw [hg i a (by omega), get_node, if_neg (by omega)], Nat.add_assoc]
    rfl

end Bin

namespace Backward
open Tables (odd odd_xor parities_cons two_pow_and)
variable {P : Backward}

/-- The followed detectors, and the observable, that are flipped if the results `m` are inverted. -/
def view (P : Backward) (Ci : Circuit) (m : Nat → Bool) : Nat :=
  (parities m Ci.observables ^^^ parities m Ci.detectors <<< 2) &&& P.keep

/-! ## Sums -/

/-- The sum of two functions. -/
private theorem tot_add (n : Nat) (f g : Nat → Nat) : (tot n fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, tot, tot, ih]; omega

/-- The sum of a function that is zero except at `a`. -/
private theorem tot_single {n a : Nat} (ha : a < n) (c : Nat) : (tot n fun i => if i = a then c else 0) = c := by
  have none : ∀ k, k ≤ a → (tot k fun i => if i = a then c else 0) = 0 := fun k => by
    induction k with
    | zero => exact fun _ => rfl
    | succ k ih => intro h; rw [tot, ih (by omega), if_neg (by omega)]
  induction n with
  | zero => omega
  | succ n ih =>
    rw [tot]
    by_cases e : n = a
    · rw [if_pos e, none n (by omega), Nat.add_zero]
    · rw [if_neg e, ih (by omega), Nat.zero_add]

/-- Two functions agree if the first one is never larger than the second one and their sums are equal. -/
private theorem eq_of_tot {n : Nat} {f g : Nat → Nat} (le : ∀ i, f i ≤ g i) (h : tot n f = tot n g) {i : Nat} (hi : i < n) :
    f i = g i := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [tot, tot] at h
    have := le n; have := tot_mono (m := n) fun i _ => le i
    by_cases e : i = n
    · subst e; omega
    · exact ih (by omega) (by omega)

/-! ## Bits -/

/-- The XOR of two numbers without a common bit is their sum. -/
theorem xor_eq_add {x y : Nat} (h : x &&& y = 0) : x ^^^ y = x + y := by
  induction x using Nat.strongRecOn generalizing y with
  | ind x ih =>
    by_cases z : x = 0
    · subst z; simp
    have e₁ : (x ^^^ y) % 2 = x % 2 ^^^ y % 2 := Nat.xor_mod_two_pow (n := 1)
    have e₂ : (x &&& y) % 2 = x % 2 &&& y % 2 := Nat.and_mod_two_pow (n := 1)
    have half := ih (x / 2) (by omega) (y := y / 2) (by rw [← Nat.and_div_two, h])
    rw [← Nat.xor_div_two] at half
    rw [h] at e₂
    rcases Nat.mod_two_eq_zero_or_one x with a | a <;> rcases Nat.mod_two_eq_zero_or_one y with b | b <;>
      rw [a, b] at e₁ e₂ <;> simp only [Nat.xor_self, Nat.and_self, Nat.xor_zero, Nat.zero_xor] at e₁ e₂ <;> omega

/-- A mask holds a number if all bits of the number are in it. -/
theorem inside_iff {x p : Nat} : x &&& p = x ↔ ∀ i, x.testBit i = true → p.testBit i = true := by
  refine ⟨fun h i hi => ?_, fun h => Nat.eq_of_testBit_eq fun i => ?_⟩
  · rw [← h, Nat.testBit_and, Bool.and_eq_true] at hi; exact hi.2
  · rw [Nat.testBit_and]; cases hi : x.testBit i with
    | false => rfl
    | true => rw [h i hi]; rfl

/-- Reading one bit. -/
theorem bit_eq (x j : Nat) : Nat.land (Nat.shiftRight x j) 1 = if x.testBit j then 1 else 0 := by
  show x >>> j &&& 1 = _
  rw [Nat.testBit, Nat.one_and_eq_mod_two, Nat.and_one_is_mod]
  rcases Nat.mod_two_eq_zero_or_one (x >>> j) with h | h <;> simp [h]

/-- The test of one bit. -/
theorem bit_one (x j : Nat) : Nat.beq (Nat.land (Nat.shiftRight x j) 1) 1 = x.testBit j := by
  rw [bit_eq]; cases x.testBit j <;> rfl

/-! ## The sets of results -/

/-- What `membersOk` says: every listed result has the bit `j` in the table, none is listed twice, and the check goes on
with their number. -/
private theorem members_sound {j : Nat} {k : Nat → Bool} {l : List Nat} {seen c : Nat}
    (h : P.membersOk j k l seen c = true) :
    k (c + l.length) = true ∧ (∀ i ∈ l, (P.results.get i).testBit j = true ∧ seen.testBit i = false) ∧ l.Nodup := by
  induction l generalizing seen c with
  | nil => exact ⟨h, nofun, .nil⟩
  | cons i l ih =>
    obtain ⟨h₁, h⟩ := test_iff.1 h
    obtain ⟨h₂, h⟩ := test_iff.1 h
    obtain ⟨hk, all, nodup⟩ := ih h
    rw [Nat.beq_eq, bit_eq] at h₁ h₂
    have new (a : Nat) : (seen ||| 2 ^ i).testBit a = (seen.testBit a || decide (i = a)) := by
      rw [Nat.testBit_or, Nat.testBit_two_pow]
    refine ⟨by rw [List.length_cons, Nat.add_comm l.length, ← Nat.add_assoc]; exact hk, fun a ha => ?_, ?_⟩
    · rcases List.mem_cons.1 ha with rfl | ha
      · exact ⟨by simpa using h₁, by simpa using h₂⟩
      · have := all a ha
        exact ⟨this.1, by have e := new a; rw [show (seen ||| 2 ^ i).testBit a = false from this.2] at e; simp_all⟩
    · refine List.nodup_cons.2 ⟨fun hi => ?_, nodup⟩
      have e := new i
      rw [show (seen ||| 2 ^ i).testBit i = false from (all i hi).2] at e; simp at e

/-- A result that is not listed changes no parity. -/
private theorem odd_outside {a : Nat} {l : List Nat} (h : a ∉ l) : odd (a == ·) l = false := by
  induction l with
  | nil => rfl
  | cons b l ih =>
    show ((a == b) ^^ odd (a == ·) l) = false
    rw [ih fun hm => h (.tail _ hm), beq_false_of_ne fun e : a = b => h (e ▸ .head _)]; rfl

/-- The sum over the results of a set counts them. -/
private theorem tot_set {M : Nat} (c : Nat) {l : List Nat} (h : l.Nodup) (lt : ∀ i ∈ l, i < M) :
    (tot M fun i => if odd (i == ·) l then c else 0) = l.length * c := by
  induction l with
  | nil =>
    have : ∀ M, (tot M fun _ => 0) = 0 := fun M => by induction M with
      | zero => rfl
      | succ M ih => rw [tot, ih]
    simpa [odd] using this M
  | cons a l ih =>
    obtain ⟨out, h⟩ := List.nodup_cons.1 h
    have first := tot_single (lt a (.head _)) c
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm, ← ih h fun i hi => lt i (.tail _ hi)]
    refine Eq.trans (tot_congr fun i _ => ?_) ((tot_add M _ _).trans (congrArg (· + _) first))
    show (if (i == a) ^^ odd (i == ·) l then c else 0) = _
    by_cases e : i = a
    · subst e; simp [odd_outside out]
    · simp [e, beq_false_of_ne e]

/-- The first of the sets that are numbered from `j` on. -/
private theorem followed_cons (keep j : Nat) (m : Nat → Bool) (l : List Nat) (sets : List (List Nat)) :
    parities m (l :: sets) <<< j &&& keep =
      (if odd m l then 2 ^ j &&& keep else 0) ^^^ (parities m sets <<< (j + 1) &&& keep) := by
  rw [parities_cons, Nat.shiftLeft_xor_distrib, ← Nat.shiftLeft_add, Nat.add_comm 1 j, Nat.and_xor_distrib_right]
  cases odd m l <;> simp [Nat.one_shiftLeft]

/-- The same as a sum. -/
private theorem followed_sum (keep j : Nat) (m : Nat → Bool) (l : List Nat) (sets : List (List Nat)) :
    parities m (l :: sets) <<< j &&& keep =
      (if odd m l then 2 ^ j &&& keep else 0) + (parities m sets <<< (j + 1) &&& keep) := by
  rw [followed_cons, xor_eq_add]
  apply Nat.eq_of_testBit_eq; intro i
  cases odd m l
  · simp
  · by_cases e : j = i
    · subst e; simp [show ¬ j + 1 ≤ j by omega]
    · simp [Nat.testBit_two_pow_of_ne e]

/-- What `setsOk` says.  The first claim is about the sum, and the second one tells that the table has all bits that it
needs. -/
private theorem sets_sound {k : Nat → Nat → Bool} {M : Nat} (beyond : ∀ i, M ≤ i → P.results.get i = 0)
    {sets : List (List Nat)} {j T : Nat} (h : P.setsOk k sets j T = true) :
    k (j + sets.length) (T + tot M fun i => parities (i == ·) sets <<< j &&& P.keep) = true ∧
      ∀ i b, (parities (i == ·) sets <<< j &&& P.keep).testBit b = true → (P.results.get i).testBit b = true := by
  induction sets generalizing j T with
  | nil =>
    have none : (tot M fun i => parities (i == ·) [] <<< j &&& P.keep) = 0 * 0 :=
      (tot_congr fun i _ => by simp [parities, odd]).trans (tot_set (M := M) 0 .nil nofun)
    exact ⟨by rw [none]; exact h, fun i b => by simp [parities]⟩
  | cons l sets ih =>
    change (if! (Nat.beq (Nat.land (Nat.shiftRight P.keep j) 1) 1) then _ else _ : Bool) = true at h
    rw [bit_one, choose_eq] at h
    have bits (i b : Nat) := congrArg (Nat.testBit · b) (followed_cons P.keep j (i == ·) l sets)
    simp only [Nat.testBit_xor, two_pow_and] at bits
    simp only [followed_sum, tot_add, two_pow_and]
    simp only [← two_pow_and, ← followed_sum]
    rw [List.length_cons, Nat.add_comm sets.length, ← Nat.add_assoc, ← Nat.add_assoc]
    by_cases hj : P.keep.testBit j = true
    · rw [if_pos hj] at h
      obtain ⟨h, all, nodup⟩ := members_sound h
      rw [Nat.ble_eq_true_of_le (Nat.zero_le _)] at h
      obtain ⟨h₁, h₂⟩ := ih h
      have lt : ∀ i ∈ l, i < M := fun i hi => Nat.lt_of_not_le fun le => by
        have := (all i hi).1; rw [beyond i le] at this; simp at this
      rw [two_pow_and, if_pos hj, tot_set _ nodup lt, ← Nat.shiftLeft_eq, ← Nat.zero_add l.length]
      refine ⟨h₁, fun i b hb => ?_⟩
      rw [bits, if_pos hj] at hb
      cases e : odd (i == ·) l
      · exact h₂ i b (by simpa [e] using hb)
      · have mem : i ∈ l := Classical.byContradiction fun out => by rw [odd_outside out] at e; cases e
        by_cases hb' : j = b
        · exact hb' ▸ (all i mem).1
        · exact h₂ i b (by simpa [e, Nat.testBit_two_pow_of_ne hb'] using hb)
    · rw [if_neg hj] at h
      obtain ⟨h₁, h₂⟩ := ih h
      have none : (tot M fun _ => 0) = 0 * 0 := (tot_congr fun i _ => by simp [odd]).trans (tot_set (M := M) 0 .nil nofun)
      simp only [two_pow_and, if_neg hj, ite_self, none]
      exact ⟨h₁, fun i b hb => h₂ i b (by simpa [bits, hj] using hb)⟩

/-- What is seen adds up. -/
private theorem view_xor (Ci : Circuit) (m m' : Nat → Bool) :
    view P Ci (fun i => m i ^^ m' i) = view P Ci m ^^^ view P Ci m' := by
  have add (sets : List (List Nat)) : parities (fun i => m i ^^ m' i) sets = parities m sets ^^^ parities m' sets := by
    induction sets with
    | nil => simp [parities]
    | cons l sets ih =>
      have : (if (odd m l ^^ odd m' l) then 1 else 0) = (if odd m l then 1 else 0) ^^^ if odd m' l then 1 else 0 := by
        cases odd m l <;> cases odd m' l <;> rfl
      rw [parities_cons, parities_cons, parities_cons, odd_xor, ih, this, Nat.shiftLeft_xor_distrib]; ac_rfl
  rw [view, view, view, add, add, ← Nat.and_xor_distrib_right, Nat.shiftLeft_xor_distrib]; congr 1; ac_rfl

/-- Nothing is seen if no result is inverted. -/
theorem view_none (Ci : Circuit) : view P Ci (fun _ => false) = 0 := by
  have := view_xor (P := P) Ci (fun _ => false) fun _ => false
  rwa [Nat.xor_self] at this

/-- **What `resultsOk` says.**  There is one observable, and the table of the results is right. -/
theorem results_sound {N : Nat} {Ci : Circuit} (h : P.resultsOk N Ci = true) :
    Ci.detectors.length = P.count ∧ Ci.observables.length = 1 ∧ Track.Views P.results.get (view P Ci) := by
  obtain ⟨fills, h⟩ := test_iff.1 h
  obtain ⟨zero, h⟩ := test_iff.1 h
  rw [Nat.beq_eq] at zero
  have beyond (i : Nat) (hi : N + 1 ≤ i) : P.results.get i = 0 := by
    rw [← zero]; exact Bin.get_beyond fills (by omega) (by omega)
  match hO : Ci.observables, h with
  | [], h => cases h
  | O :: _ :: _, h => cases h
  | [O], h =>
    obtain ⟨h, bits⟩ := sets_sound beyond (sets := O :: [] :: Ci.detectors) h
    obtain ⟨count, sum⟩ := test_iff.1 h
    rw [Nat.beq_eq] at count sum
    have shape (m : Nat → Bool) : parities m (O :: [] :: Ci.detectors) <<< 0 &&& P.keep = view P Ci m := by
      rw [view, hO, Nat.shiftLeft_zero, parities_cons, parities_cons, parities_cons]
      simp [parities, odd, ← Nat.shiftLeft_add]
    simp only [shape] at sum bits
    refine ⟨?_, rfl, fun m i => ?_⟩
    · have : 0 + (Ci.detectors.length + 1 + 1) = P.count + 2 := count
      omega
    · have le (i : Nat) : view P Ci (i == ·) ≤ P.results.get i := by
        rw [← inside_iff.2 (bits i)]; exact Nat.and_le_right
      have sums : (tot (N + 1) fun i => view P Ci (i == ·)) = tot (N + 1) P.results.get := by
        rw [Bin.sum_eq fills fun _ _ _ => rfl, ← sum, Nat.zero_add]; exact (Nat.zero_add _).symm
      have entry : view P Ci (i == ·) = P.results.get i := by
        by_cases hi : i < N + 1
        · exact eq_of_tot le sums hi
        · have := le i; rw [beyond i (by omega)] at this ⊢; omega
      have flip : invert m [i] = fun j => m j ^^ (i == j) := by
        funext j; by_cases e : j = i <;> simp [invert, e, Bool.beq_eq_decide_eq, Ne.symm]
      rw [flip, view_xor, entry]

end Backward
end LerProof
