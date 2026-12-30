import LogicalQ.Digits
import LerProof.SyndromesEnds
/-!
# The table of all patterns, with digits

The kernel keeps how likely each pattern `v` of the bits is that count, `2^n` entries in one number, and goes from place to place:

    new(v) = Σ (weight of the case) · old(v ⊕ what it flips)

The weights are values at `B = 2^β` (see `Digits.lean`), so an entry is a polynomial in the odds, and only the digits `0 … M` are kept.  `means` is the same sum as a function, for numbers of any kind, and
the theorems say what may be done with the places: read only some bits of them (`means_seen`), order them (`means_perm`) and join two of them (`means_join`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Finset Noise
open LerProof hiding Fault Circuit
open DecoderProof (tot)

/-! ## The mean of a function over all cases -/
section means
variable {R : Type*} [CommSemiring R]

/-- The mean of `g` if the places `T` flip bits of `v`: at each place one of the cases happens, with its weight. -/
def means : List (List (R × ℕ)) → (ℕ → R) → ℕ → R
  | [], g, v => g v
  | c :: T, g, v => (c.map fun a => a.1 * means T g (v ^^^ a.2)).sum

/-- The cases of a row: nothing happens, or one of the errors. -/
def casesOf (r : R × List (ℕ × R)) : List (R × ℕ) := (r.1, 0) :: r.2.map fun a => (a.2, a.1)

/-- Two places that give the same for every function -/
def Alike (c d : List (R × ℕ)) : Prop := ∀ f : ℕ → R, (c.map fun a => a.1 * f a.2).sum = (d.map fun a => a.1 * f a.2).sum

theorem means_alike {c d : List (R × ℕ)} (h : Alike c d) (T : List (List (R × ℕ))) (g : ℕ → R) (v : ℕ) : means (c :: T) g v = means (d :: T) g v := h fun e => means T g (v ^^^ e)

theorem means_congr {f g : ℕ → R} (T : List (List (R × ℕ))) (same : ∀ v, f v = g v) (v : ℕ) : means T f v = means T g v := by rw [funext same]

/-- **Only some bits are read.** -/
theorem means_seen {π : ℕ → ℕ} (hom : ∀ a b, π (a ^^^ b) = π a ^^^ π b) (g : ℕ → R) (T : List (List (R × ℕ))) (v : ℕ) :
    means T (fun v => g (π v)) v = means (T.map fun c => c.map fun a => (a.1, π a.2)) g (π v) := by
  induction T generalizing v with
  | nil => rfl
  | cons c T ih => simp only [means, List.map_cons, List.map_map, Function.comp_def, ih, hom]

/-- A place that flips nothing -/
theorem means_nothing {c : List (R × ℕ)} (T : List (List (R × ℕ))) (g : ℕ → R) (v : ℕ) (zero : ∀ a ∈ c, a.2 = 0) (one : (c.map (·.1)).sum = 1) : means (c :: T) g v = means T g v := by
  rw [means, List.map_congr_left (g := fun a => a.1 * means T g v) fun a ha => by rw [zero a ha, Nat.xor_zero], List.sum_map_mul_right, one, one_mul]

private theorem sum_swap {A B : Type*} (l : List A) (m : List B) (f : A → B → R) : (l.map fun a => (m.map fun b => f a b).sum).sum = (m.map fun b => (l.map fun a => f a b).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih, List.sum_map_add]

theorem means_perm {T T' : List (List (R × ℕ))} (h : T.Perm T') (g : ℕ → R) (v : ℕ) : means T g v = means T' g v := by
  induction h generalizing v with
  | nil => rfl
  | cons c _ ih => simp only [means, ih]
  | swap c d T =>
    simp only [means, ← List.sum_map_mul_left]
    rw [sum_swap]
    refine congrArg _ (List.map_congr_left fun a _ => congrArg _ (List.map_congr_left fun b _ => ?_))
    rw [show v ^^^ b.2 ^^^ a.2 = v ^^^ a.2 ^^^ b.2 by rw [Nat.xor_assoc, Nat.xor_comm b.2, ← Nat.xor_assoc]]; ring
  | trans _ _ h₁ h₂ => rw [h₁, h₂]

/-- One case more, together with the one that flips the same -/
def putCase (k : R) (e : ℕ) : List (R × ℕ) → List (R × ℕ)
  | [] => [(k, e)]
  | a :: c => if a.2 = e then (a.1 + k, e) :: c else a :: putCase k e c

theorem putCase_sum (k : R) (e : ℕ) (f : ℕ → R) (c : List (R × ℕ)) : ((putCase k e c).map fun a => a.1 * f a.2).sum = k * f e + (c.map fun a => a.1 * f a.2).sum := by
  induction c with
  | nil => simp [putCase]
  | cons a c ih =>
    unfold putCase
    split_ifs with h
    · simp only [List.map_cons, List.sum_cons, h]; ring
    · simp only [List.map_cons, List.sum_cons, ih]; ring

/-- The cases with the same flips as one case -/
def tidy (c : List (R × ℕ)) : List (R × ℕ) := c.foldr (fun a s => putCase a.1 a.2 s) []

theorem tidy_alike (c : List (R × ℕ)) : Alike (tidy c) c := fun f => by
  induction c with
  | nil => rfl
  | cons a c ih => rw [tidy, List.foldr_cons, putCase_sum, List.map_cons, List.sum_cons, ← ih]; rfl

/-- Two places as one: each case of the first with each case of the second -/
def join (c d : List (R × ℕ)) : List (R × ℕ) := c.foldr (fun a s => d.foldr (fun b s => putCase (a.1 * b.1) (a.2 ^^^ b.2) s) s) []

theorem join_sum (c d : List (R × ℕ)) (f : ℕ → R) : ((join c d).map fun a => a.1 * f a.2).sum = (c.map fun a => (d.map fun b => a.1 * b.1 * f (a.2 ^^^ b.2)).sum).sum := by
  have inner (a : R × ℕ) (s : List (R × ℕ)) : ((d.foldr (fun b s => putCase (a.1 * b.1) (a.2 ^^^ b.2) s) s).map fun a => a.1 * f a.2).sum =
      (d.map fun b => a.1 * b.1 * f (a.2 ^^^ b.2)).sum + (s.map fun a => a.1 * f a.2).sum := by
    induction d with
    | nil => simp
    | cons b d ih => simp only [List.foldr_cons, putCase_sum, List.map_cons, List.sum_cons, ih]; ring
  induction c with
  | nil => rfl
  | cons a c ih => rw [join, List.foldr_cons, inner, List.map_cons, List.sum_cons, ← ih]; rfl

theorem means_join (c d : List (R × ℕ)) (T : List (List (R × ℕ))) (g : ℕ → R) (v : ℕ) : means (join c d :: T) g v = means (c :: d :: T) g v := by
  rw [means, join_sum c d fun e => means T g (v ^^^ e)]
  simp only [means, ← List.sum_map_mul_left, mul_assoc, Nat.xor_assoc]

/-- Several places as one -/
def joined (l : List (List (R × ℕ))) : List (R × ℕ) := l.foldr join [(1, 0)]

theorem means_joined (g : ℕ → R) (T : List (List (R × ℕ))) : ∀ (l : List (List (R × ℕ))) (v : ℕ), means (joined l :: T) g v = means (l ++ T) g v
  | [], v => by simp [joined, means]
  | c :: l, v => by
    rw [joined, List.foldr_cons, means_join, List.cons_append]
    simp only [means]
    exact congrArg _ (List.map_congr_left fun a _ => congrArg _ (means_joined g T l _))

theorem means_groups (g : ℕ → R) : ∀ (l : List (List (List (R × ℕ)))) (v : ℕ), means (l.map joined) g v = means l.flatten g v
  | [], _ => rfl
  | c :: l, v => by
    rw [List.map_cons, List.flatten_cons, ← means_joined]
    simp only [means]
    exact congrArg _ (List.map_congr_left fun a _ => congrArg _ (means_groups g l _))

/-- How much weight the pattern `v` has -/
def weightOf (T : List (List (R × ℕ))) : ℕ → R := means T fun v => if v = 0 then 1 else 0

theorem xor_eq_zero {a b : ℕ} : a ^^^ b = 0 ↔ a = b :=
  ⟨fun h => by rw [← Nat.xor_zero a, ← Nat.xor_self b, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩

/-- **The mean is a sum over all patterns.** -/
theorem means_sum {n : ℕ} (g : ℕ → R) {T : List (List (R × ℕ))} (small : ∀ c ∈ T, ∀ a ∈ c, a.2 < 2 ^ n) {v : ℕ} (hv : v < 2 ^ n) :
    ∑ u ∈ range (2 ^ n), g u * weightOf T (u ^^^ v) = means T g v := by
  induction T generalizing v with
  | nil =>
    simp only [weightOf, means, xor_eq_zero, mul_ite, mul_one, mul_zero]
    rw [sum_ite_eq' _ _ g, if_pos (mem_range.2 hv)]
  | cons c T ih =>
    obtain ⟨hc, small⟩ := List.forall_mem_cons.1 small
    have ih := @ih small
    have swap (c : List (R × ℕ)) (hc : ∀ a ∈ c, a.2 < 2 ^ n) : ∑ u ∈ range (2 ^ n), g u * (c.map fun a => a.1 * weightOf T (u ^^^ v ^^^ a.2)).sum = (c.map fun a => a.1 * means T g (v ^^^ a.2)).sum := by
      induction c with
      | nil => simp
      | cons a c ih' =>
        obtain ⟨ha, hc⟩ := List.forall_mem_cons.1 hc
        have ih' := ih' hc
        simp only [List.map_cons, List.sum_cons, mul_add, sum_add_distrib]
        rw [ih', ← ih (Nat.xor_lt_two_pow hv ha), mul_sum]
        congr 1
        exact sum_congr rfl fun u _ => by rw [Nat.xor_assoc]; ring
    exact swap c hc

theorem means_weight {n : ℕ} (g : ℕ → R) {T : List (List (R × ℕ))} (small : ∀ c ∈ T, ∀ a ∈ c, a.2 < 2 ^ n) : ∑ u ∈ range (2 ^ n), g u * weightOf T u = means T g 0 := by
  simpa using means_sum g small (Nat.two_pow_pos n)

/-- For the rows of a table this is `weight`. -/
theorem weightOf_rows (T : List (R × List (ℕ × R))) (v : ℕ) : weightOf (T.map casesOf) v = Noise.weight T v := by
  induction T generalizing v with
  | nil => rfl
  | cons r T ih =>
    obtain ⟨q, l⟩ := r
    have ih' : ∀ v, means (T.map casesOf) (fun v => if v = 0 then 1 else 0) v = Noise.weight T v := ih
    simp only [weightOf, means, List.map_cons, casesOf, List.sum_cons, List.map_map, Function.comp_def, Nat.xor_zero, Noise.weight, ih']
end means

/-! ## What the kernel does -/
section kernel
open Syndromes hiding Kind

/-- A place for the kernel: the weights of its cases, and what they flip -/
abbrev Place := List (ℕ × ℕ)

/-- The highest bit that the cases flip -/
noncomputable def topOf (c : Place) : ℕ := Nat.log2 (List.rec 0 (fun a _ ih => Nat.lor a.2 ih) c)

/-- The widths: entries have `w` bits, and `s` of them are kept. -/
abbrev wide (w : ℕ) : Sizes := ⟨0, w, 0, 0, 1, 0⟩

/-- **The table**, place after place, from the last one to the first: `2 ^ n` entries with `w` bits, and of each one the last `s` bits -/
noncomputable def lanesOf (w s : ℕ) (T : List Place) : (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun k => k 0 1) (fun c _ ih k => ih fun n P => force (Nat.succ (topOf c)) fun t => force (bif Nat.ble n t then t else n) fun m =>
    if! (Nat.ble (Nat.mul (mass c) (Nat.pow 2 s)) (Nat.pow 2 w)) then
      (shares (wide w) m P c 0 fun Q => force (Nat.land Q (rep w (Nat.sub (Nat.pow 2 s) 1) m)) fun Q => k m Q) else false) T

/-- What the table says -/
structure Holds (w s : ℕ) (T : List Place) (n P : ℕ) : Prop where
  small : ∀ c ∈ T, ∀ a ∈ c, a.2 < 2 ^ n
  packs : Packs w (2 ^ n) P fun v => weightOf T v % 2 ^ s

theorem weightOf_far {T : List Place} {n : ℕ} (small : ∀ c ∈ T, ∀ a ∈ c, a.2 < 2 ^ n) : ∀ {v : ℕ}, 2 ^ n ≤ v → weightOf T v = 0 := by
  induction T with
  | nil => intro v hv; exact if_neg (by have := Nat.two_pow_pos n; omega)
  | cons c T ih =>
    intro v hv
    obtain ⟨hc, small⟩ := List.forall_mem_cons.1 small
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
    refine mul_eq_zero_of_right _ (ih small (Nat.le_of_not_lt fun lt => absurd (Nat.xor_lt_two_pow lt (hc a ha)) ?_))
    rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; omega

theorem Holds.grow {w s n m P : ℕ} {T : List Place} (h : Holds w s T n P) (hm : n ≤ m) : Holds w s T m P where
  small c hc a ha := (h.small c hc a ha).trans_le (Nat.pow_le_pow_right two_pos hm)
  packs j := by
    have grow := Nat.pow_le_pow_right (n := 2) two_pos hm
    rw [h.packs j]
    by_cases hj : j < 2 ^ n
    · rw [if_pos hj, if_pos (by omega)]
    · dsimp only; rw [if_neg hj, weightOf_far h.small (by omega), Nat.zero_mod, ite_self]

theorem Holds.start {w s : ℕ} (hs : 0 < s) (hw : 0 < w) : Holds w s [] 0 1 where
  small c hc := absurd hc List.not_mem_nil
  packs j := by
    have one : 1 < 2 ^ s := Nat.one_lt_two_pow hs.ne'
    have : lane w 1 j = if j = 0 then 1 else 0 := by simpa using lane_single (k := w) (c := 1) (Nat.one_lt_two_pow hw.ne') 0 j
    rw [this]
    simp only [pow_zero, Nat.lt_one_iff, weightOf, means]
    split_ifs <;> simp [Nat.mod_eq_of_lt one]

theorem brought_sum (T : ℕ → ℕ) (c : Place) (v : ℕ) : brought T c v = (c.map fun a => a.1 * T (v ^^^ a.2)).sum := by
  induction c with
  | nil => rfl
  | cons a c ih => simp [brought, ← ih]

theorem mass_sum (c : Place) : mass c = (c.map (·.1)).sum := by
  induction c with
  | nil => rfl
  | cons a c ih => show a.1 + mass c = _; rw [ih]; simp

theorem topOf_lt (c : Place) : ∀ a ∈ c, a.2 < 2 ^ (topOf c + 1) := by
  have or_lt : ∀ c : Place, ∀ a ∈ c, a.2 ≤ (List.rec 0 (fun a _ ih => Nat.lor a.2 ih) c : ℕ) := by
    intro c
    induction c with
    | nil => intro a ha; exact absurd ha List.not_mem_nil
    | cons b c ih =>
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · exact Nat.left_le_or
      · exact (ih a ha).trans Nat.right_le_or
  intro a ha
  exact (or_lt c a ha).trans_lt Nat.lt_log2_self

/-- **The kernel computes what `weightOf` says**, up to multiples of `2 ^ s`. -/
theorem lanesOf_sound {w s : ℕ} (hs : 0 < s) (hsw : s ≤ w) (T : List Place) {k : ℕ → ℕ → Bool} (ok : lanesOf w s T k = true) : ∃ n P, Holds w s T n P ∧ k n P = true := by
  have hw : 0 < w := by omega
  induction T generalizing k with
  | nil => exact ⟨0, 1, .start hs hw, ok⟩
  | cons c T ih =>
    obtain ⟨n, P, table, ok⟩ := ih ok
    rw [force_true, force_true] at ok
    obtain ⟨room, ok⟩ := if_true'.1 ok
    replace room : mass c * 2 ^ s ≤ 2 ^ w := Nat.ble_eq ▸ room
    set m := bif Nat.ble n (Nat.succ (topOf c)) then Nat.succ (topOf c) else n with hm
    have m₁ : n ≤ m ∧ topOf c + 1 ≤ m := by
      rw [hm]; cases h : Nat.ble n (Nat.succ (topOf c))
      · have : ¬ n ≤ topOf c + 1 := fun le => by rw [Nat.ble_eq_true_of_le le] at h; cases h
        exact ⟨le_rfl, by show topOf c + 1 ≤ n; omega⟩
      · exact ⟨Nat.ble_eq ▸ h, le_rfl⟩
    have pos := Nat.two_pow_pos s
    have bound (v : ℕ) : weightOf T v % 2 ^ s ≤ 2 ^ s - 1 := by have := Nat.mod_lt (weightOf T v) pos; omega
    have less : mass c * (2 ^ s - 1) < 2 ^ w := by
      rcases Nat.eq_zero_or_pos (mass c) with h | h
      · rw [h, Nat.zero_mul]; exact Nat.two_pow_pos _
      · exact (Nat.mul_lt_mul_of_pos_left (by omega) h).trans_le room
    obtain ⟨small, Q, hQ, ok⟩ := shares_sound (L := wide w) (n := m) hw (table.grow m₁.1).packs bound c (A := 0) (f := fun _ => 0) Packs.zero (u := 0) (fun _ => le_rfl)
      (by show 0 + 1 * (mass c * (2 ^ s - 1)) < 2 ^ w; omega) ok
    rw [force_true] at ok
    refine ⟨m, _, ⟨List.forall_mem_cons.2 ⟨fun a ha => (topOf_lt c a ha).trans_le (Nat.pow_le_pow_right two_pos m₁.2), (table.grow m₁.1).small⟩, fun j => ?_⟩, ok⟩
    show lane w (Q &&& rep w (2 ^ s - 1) m) j = _
    have cut : 2 ^ s - 1 < 2 ^ w := by have := Nat.pow_le_pow_right (n := 2) two_pos hsw; omega
    rw [lane_and, rep_eq, lane_fill cut, hQ j]
    split_ifs with hj
    · rw [Nat.and_two_pow_sub_one_eq_mod]
      show (0 + 1 * brought _ c j) % 2 ^ s = _
      rw [Nat.zero_add, Nat.one_mul, brought_sum]
      show _ = (c.map fun a => a.1 * weightOf T (j ^^^ a.2)).sum % 2 ^ s
      have mods (c : Place) : (c.map fun a => a.1 * (weightOf T (j ^^^ a.2) % 2 ^ s)).sum % 2 ^ s = (c.map fun a => a.1 * weightOf T (j ^^^ a.2)).sum % 2 ^ s := by
        induction c with
        | nil => rfl
        | cons a c ih => simp only [List.map_cons, List.sum_cons]; rw [Nat.add_mod, ih, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]
      exact mods c
    · simp

/-- The sum of the entries where the lanes of `y` are one -/
noncomputable def pick (w P y : ℕ) : ℕ := Nat.mod (Nat.land P (Nat.mul (Nat.sub (Nat.pow 2 w) 1) y)) (Nat.sub (Nat.pow 2 w) 1)

/-- **What is picked**, up to multiples of `2 ^ s`: the mean over all cases of an event. -/
theorem pick_sound {w s n N P y : ℕ} {T : List Place} (table : Holds w s T n P) (hn : n ≤ N) (hw : 0 < w) (room : s + N < w) {on : ℕ → Prop} [DecidablePred on]
    (hy : Packs w (2 ^ N) y fun v => if on v then 1 else 0) : pick w P y % 2 ^ s = means T (fun v => if on v then 1 else 0) 0 % 2 ^ s := by
  have table := table.grow hn
  have keep := (table.packs.keep hy fun j _ => by split <;> omega).congr (g := fun v => if on v then weightOf T v % 2 ^ s else 0) fun j _ => by
    dsimp only; by_cases h : on j <;> simp [h]
  have pos := Nat.two_pow_pos s
  have less : tot (2 ^ N) (fun v => if on v then weightOf T v % 2 ^ s else 0) < 2 ^ w - 1 := by
    have le := tot_le_mul (m := 2 ^ N) (c := 2 ^ s - 1) (f := fun v => if on v then weightOf T v % 2 ^ s else 0) fun v _ => by
      dsimp only; split
      · have := Nat.mod_lt (weightOf T v) pos; omega
      · omega
    refine le.trans_lt ?_
    have h1 : 2 ^ N * (2 ^ s - 1) + 2 ^ N = 2 ^ (s + N) := by rw [Nat.mul_sub, Nat.mul_one, Nat.sub_add_cancel (Nat.le_mul_of_pos_right _ pos), Nat.pow_add, Nat.mul_comm]
    have h2 : 2 ^ (s + N) < 2 ^ w := Nat.pow_lt_pow_right (by norm_num) room
    have := Nat.two_pow_pos N
    omega
  have sum : pick w P y = tot (2 ^ N) fun v => if on v then weightOf T v % 2 ^ s else 0 := keep.sum hw less
  rw [sum, ← means_weight _ table.small]
  have tots : ∀ (m : ℕ) (f : ℕ → ℕ), tot m f = ∑ v ∈ range m, f v := fun m f => by
    induction m with
    | zero => rfl
    | succ m ih => rw [tot, ih, sum_range_succ, Nat.add_comm]
  rw [tots, sum_nat_mod, sum_nat_mod (range (2 ^ N)) _ fun v => (if on v then 1 else 0) * weightOf T v]
  refine congrArg (· % 2 ^ s) (sum_congr rfl fun v _ => ?_)
  by_cases h : on v <;> simp [h]
end kernel
end LogicalQ.Digits
