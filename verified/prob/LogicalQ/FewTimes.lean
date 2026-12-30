import LogicalQ.Certificate
import LogicalQ.FewErrors
import LogicalQ.KeptRange
/-!
# The cases with one or two errors, counted exactly

`counts E κ W 0 k` are the numbers of `ℙ[ E ] = P₀·Σ Nₖ·pᵏ`.  A sum over all sets of bits finds them if `E` is about a few bits.  For the bits of a decoder there are too many, but
the first two numbers need only the errors `(e, s)` and their pairs:

    N₁ = Σ_e s·[E(e)]          N₂ = Σ_c ρ(c)·Σ_{e ∈ c} s·[E(e)] + Σ_{two errors at different places} s·s′·[E(e ⊕ e′)]

`ρ(c)` is how likely an error at the place `c` is, in the same unit.  If `E(v)` needs that the first bits of `v` are 0, only pairs with the same first bits count.  So the errors are sorted by these bits,
and few pairs are left (`two_right`).

What is known about `E(v)` stands in a tree: for each value of the last bits that one or two errors give, the answer of every decoder that is close to a lightest set (`answers_right`).  Here the kernel
runs no decoder.  It looks at a set `C′` of edges that gives the answer, and searches the graph for a set that gives the other one and is not much heavier than `C′`, or has fewer edges.
-/
namespace LogicalQ.FewTimes
open Noise hiding Kind Choice
open Noise.Curves
open DecoderProof (Graph Choice)
open LerProof.Syndromes (Kind Sub)

/-! ## Sums over errors and pairs of errors -/

/-- `Σ s·h(e)` over the errors `(e, s)` of a list -/
def total (h : ℕ → ℕ) (l : List (ℕ × ℕ)) : ℕ := (l.map fun a => a.2 * h a.1).sum
/-- 1 if `E(v)` -/
def one (E : ℕ → Bool) (v : ℕ) : ℕ := if E v = true then 1 else 0
/-- `Σ s·s′·[E(e ⊕ e′)]` over the pairs of a list -/
def half (E : ℕ → Bool) : List (ℕ × ℕ) → ℕ
  | [] => 0
  | a :: l => a.2 * total (fun v => one E (a.1 ^^^ v)) l + half E l

section
variable {E : ℕ → Bool} {g h : ℕ → ℕ} {l l' : List (ℕ × ℕ)}
theorem total_nil : total h [] = 0 := rfl
theorem total_cons (a : ℕ × ℕ) : total h (a :: l) = a.2 * h a.1 + total h l := rfl
theorem total_append : total h (l ++ l') = total h l + total h l' := by rw [total, List.map_append, List.sum_append]; rfl
theorem total_perm (p : l.Perm l') : total h l = total h l' := (p.map _).sum_eq
theorem total_add : total (fun v => g v + h v) l = total g l + total h l := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [total_cons, total_cons, total_cons, ih]; ring
theorem total_mul (c : ℕ) : total (fun v => c * h v) l = c * total h l := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [total_cons, total_cons, ih]; ring
theorem total_zero : total (fun _ => 0) l = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [total_cons, ih]; ring

/-- Every pair stands twice in the sum over both errors. -/
theorem half_twice (zero : E 0 = false) : ∀ l, 2 * half E l = total (fun v => total (fun u => one E (v ^^^ u)) l) l
  | [] => rfl
  | a :: l => by
    have ih := half_twice zero l
    have turn : total (fun v => a.2 * one E (v ^^^ a.1) + total (fun u => one E (v ^^^ u)) l) l = a.2 * total (fun v => one E (a.1 ^^^ v)) l + total (fun v => total (fun u => one E (v ^^^ u)) l) l := by
      rw [total_add, total_mul]; simp only [Nat.xor_comm a.1]
    simp only [total_cons, half]
    rw [turn, ← ih, Nat.xor_self, show one E 0 = 0 by simp [one, zero]]; ring
/-- Only the sums over each list matter. -/
theorem half_same (zero : E 0 = false) (same : ∀ h, total h l = total h l') : half E l = half E l' := by
  have a := half_twice zero l
  have b := half_twice zero l'
  rw [same] at a
  simp only [same] at a
  omega
theorem half_append : ∀ l, half E (l ++ l') = half E l + half E l' + total (fun v => total (fun u => one E (v ^^^ u)) l') l
  | [] => by simp [half, total_nil]
  | a :: l => by rw [List.cons_append, half, half, half_append l, total_append, total_cons]; ring
end

/-! ## The first numbers of a probability -/
section
variable {E : ℕ → Bool} {κ : List (ℕ × ℕ) → ℕ}
theorem counts_zero : ∀ (W : Shares) (v : ℕ), counts E κ W v 0 = one E v
  | [], v => by simp [counts, one]
  | c :: W, v => by rw [counts, counts_zero W]; rfl
theorem counts_one : ∀ (W : Shares), (∀ c ∈ W, κ c = rate c) → ∀ v, counts E κ W v 1 = total (fun a => one E (v ^^^ a)) W.flatten
  | [], _, v => by simp [counts, total_nil]
  | c :: W, h, v => by
    rw [counts, counts_one W fun c hc => h c (.tail _ hc)]
    simp only [later, counts_zero, h c (.head _), Nat.sub_self, Nat.zero_mul, Nat.zero_add, Nat.mul_zero]
    rw [List.flatten_cons, total_append, Nat.add_comm]; rfl
/-- **The number for two errors** -/
theorem counts_two (zero : E 0 = false) : ∀ (W : Shares), (∀ c ∈ W, κ c = rate c) →
    counts E κ W 0 2 + (W.map (half E)).sum = (W.map fun c => rate c * total (one E) c).sum + half E W.flatten
  | [], _ => by simp [counts, half]
  | c :: W, h => by
    have ih := counts_two zero W fun c hc => h c (.tail _ hc)
    rw [counts]
    simp only [later, counts_zero, counts_one W fun c hc => h c (.tail _ hc), h c (.head _), Nat.sub_self, Nat.zero_mul, Nat.zero_add, Nat.mul_zero, Nat.zero_xor]
    rw [List.flatten_cons, half_append, List.map_cons, List.map_cons, List.sum_cons, List.sum_cons,
      show (c.map fun a => a.2 * one E a.1).sum = total (one E) c from rfl,
      show (c.map fun a => a.2 * total (fun b => one E (a.1 ^^^ b)) W.flatten).sum = total (fun v => total (fun u => one E (v ^^^ u)) W.flatten) c from rfl]
    omega
end

/-! ## The same sums for the kernel -/

/-- `Σ s` over the errors of the list with `E(e)` -/
noncomputable def addK (E : ℕ → Bool) (l : List (ℕ × ℕ)) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun s k => k s) (fun a _ ih s k => Bool.rec (motive := fun _ => Bool) (ih s k) (force (Nat.add s a.2) fun s => ih s k) (E a.1)) l
theorem addK_eq (E : ℕ → Bool) (l : List (ℕ × ℕ)) (s : ℕ) (k : ℕ → Bool) : addK E l s k = k (s + total (one E) l) := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    change Bool.rec (motive := fun _ => Bool) (addK E l s k) (force (s + a.2) fun s => addK E l s k) (E a.1) = _
    rw [force_eq, ih, ih, total_cons, one]
    cases E a.1 <;> simp [Nat.add_assoc]
/-- `half E l` -/
noncomputable def halfK (E : ℕ → Bool) (l : List (ℕ × ℕ)) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun s k => k s) (fun a l ih s k => addK (fun v => force (Nat.xor a.1 v) E) l 0 fun y => force (Nat.add s (Nat.mul a.2 y)) fun s => ih s k) l
theorem halfK_eq (E : ℕ → Bool) (l : List (ℕ × ℕ)) (s : ℕ) (k : ℕ → Bool) : halfK E l s k = k (s + half E l) := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    change addK (fun v => force (Nat.xor a.1 v) E) l 0 (fun y => force (s + a.2 * y) fun s => halfK E l s k) = _
    rw [addK_eq, force_eq, ih, half, Nat.zero_add, Nat.add_assoc]
    simp only [force_eq]; rfl
/-- For all places together: `Σ ρ(c)`, `Σ s·[E(e)]`, `Σ ρ(c)·Σ s·[E(e)]`, and the pairs at the same place -/
noncomputable def placesK (E : ℕ → Bool) (W : Shares) : ℕ → ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ → ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ → ℕ → Bool) → Bool) (fun t p q h k => k t p q h) (fun c _ ih t p q h k => addK (fun _ => true) c 0 fun r => addK E c 0 fun y => halfK E c h fun h =>
    force (Nat.add t r) fun t => force (Nat.add p y) fun p => force (Nat.add q (Nat.mul r y)) fun q => ih t p q h k) W
theorem placesK_eq (E : ℕ → Bool) (W : Shares) (t p q h : ℕ) (k : ℕ → ℕ → ℕ → ℕ → Bool) : placesK E W t p q h k =
    k (t + (W.map rate).sum) (p + total (one E) W.flatten) (q + (W.map fun c => rate c * total (one E) c).sum) (h + (W.map (half E)).sum) := by
  induction W generalizing t p q h with
  | nil => rfl
  | cons c W ih =>
    change addK (fun _ => true) c 0 (fun r => addK E c 0 fun y => halfK E c h fun h => force (t + r) fun t => force (p + y) fun p => force (q + r * y) fun q => placesK E W t p q h k) = _
    simp only [addK_eq, halfK_eq, force_eq, ih, Nat.zero_add, List.map_cons, List.sum_cons, List.flatten_cons, total_append, Nat.add_assoc]
    rw [show total (one fun _ => true) c = rate c by simp [total, one, rate]]

/-- Errors that flip the same and stand side by side become one. -/
noncomputable def squeezeK (l : List (ℕ × ℕ)) : ℕ → ℕ → List (ℕ × ℕ) → (List (ℕ × ℕ) → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → List (ℕ × ℕ) → (List (ℕ × ℕ) → Bool) → Bool) (fun m s out k => k ((m, s) :: out)) (fun a _ ih m s out k => force a.1 fun v =>
    Bool.rec (motive := fun _ => Bool) (force a.2 fun t => ih v t ((m, s) :: out) k) (force (Nat.add s a.2) fun s => ih m s out k) (Nat.beq v m)) l
theorem squeezeK_right (l : List (ℕ × ℕ)) {m s : ℕ} {out : List (ℕ × ℕ)} {k : List (ℕ × ℕ) → Bool} (ok : squeezeK l m s out k = true) :
    ∃ L, k L = true ∧ ∀ h, total h L = s * h m + total h out + total h l := by
  induction l generalizing m s out with
  | nil => exact ⟨_, ok, fun h => by rw [total_cons, total_nil, Nat.add_zero]⟩
  | cons a l ih =>
    change force a.1 (fun v => Bool.rec (motive := fun _ => Bool) (force a.2 fun t => squeezeK l v t ((m, s) :: out) k) (force (s + a.2) fun s => squeezeK l m s out k) (Nat.beq v m)) = true at ok
    simp only [force_eq] at ok
    cases e : Nat.beq a.1 m with
    | false =>
      rw [e] at ok
      obtain ⟨L, ok, same⟩ := ih ok
      exact ⟨L, ok, fun h => by rw [same, total_cons, total_cons]; ring⟩
    | true =>
      rw [e] at ok
      obtain ⟨L, ok, same⟩ := ih ok
      exact ⟨L, ok, fun h => by rw [same, total_cons, Nat.eq_of_beq_eq_true e]; ring⟩

/-- The errors stand in the order of their first bits, the largest ones first.  `M` is a power of 2. -/
noncomputable def orderK (M : ℕ) (l : List (ℕ × ℕ)) : ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → Bool) (fun _ => true) (fun a _ ih p => force (Nat.mod a.1 M) fun q => Bool.rec (motive := fun _ => Bool) false (ih q) (Nat.ble q p)) l
theorem orderK_right {M : ℕ} (l : List (ℕ × ℕ)) {p : ℕ} (ok : orderK M l p = true) : (∀ a ∈ l, a.1 % M ≤ p) ∧ l.Pairwise fun a b => b.1 % M ≤ a.1 % M := by
  induction l generalizing p with
  | nil => exact ⟨nofun, .nil⟩
  | cons a l ih =>
    change force (a.1 % M) (fun q => Bool.rec (motive := fun _ => Bool) false (orderK M l q) (Nat.ble q p)) = true at ok
    rw [force_eq] at ok
    cases e : Nat.ble (a.1 % M) p with
    | false => rw [e] at ok; cases ok
    | true =>
      rw [e] at ok
      have le := Nat.le_of_ble_eq_true e
      obtain ⟨all, rest⟩ := ih ok
      exact ⟨List.forall_mem_cons.2 ⟨le, fun b hb => (all b hb).trans le⟩, .cons all rest⟩

/-- `Σ s·[E(a ⊕ e)]`, as long as the errors have the first bits `q` -/
noncomputable def nearK (E : ℕ → Bool) (M a q : ℕ) (l : List (ℕ × ℕ)) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun s k => k s) (fun b _ ih s k => Bool.rec (motive := fun _ => Bool) (k s)
    (Bool.rec (motive := fun _ => Bool) (ih s k) (force (Nat.add s b.2) fun s => ih s k) (force (Nat.xor a b.1) E)) (Nat.beq (Nat.mod b.1 M) q)) l
/-- `half E l` for a list in this order -/
noncomputable def groupsK (E : ℕ → Bool) (M : ℕ) (l : List (ℕ × ℕ)) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun s k => k s) (fun a l ih s k => force (Nat.mod a.1 M) fun q => nearK E M a.1 q l 0 fun y => force (Nat.add s (Nat.mul a.2 y)) fun s => ih s k) l

section
variable {E : ℕ → Bool} {first : ℕ} (only : ∀ v, E v = true → v % 2 ^ first = 0)
include only
theorem nearK_eq {a : ℕ} (l : List (ℕ × ℕ)) (small : ∀ b ∈ l, b.1 % 2 ^ first ≤ a % 2 ^ first) (order : l.Pairwise fun a b => b.1 % 2 ^ first ≤ a.1 % 2 ^ first) (s : ℕ) (k : ℕ → Bool) :
    nearK E (2 ^ first) a (a % 2 ^ first) l s k = k (s + total (fun v => one E (a ^^^ v)) l) := by
  have other {b : ℕ} (ne : b % 2 ^ first ≠ a % 2 ^ first) : one E (a ^^^ b) = 0 := if_neg fun on => ne (by
    have := only _ on; rw [Nat.xor_mod_two_pow] at this; exact (Spectrum.both_same.1 this).symm)
  induction l generalizing s with
  | nil => rfl
  | cons b l ih =>
    obtain ⟨here, small⟩ := List.forall_mem_cons.1 small
    obtain ⟨below, order⟩ := List.pairwise_cons.1 order
    change Bool.rec (motive := fun _ => Bool) (k s) (Bool.rec (motive := fun _ => Bool) (nearK E (2 ^ first) a (a % 2 ^ first) l s k)
      (force (s + b.2) fun s => nearK E (2 ^ first) a (a % 2 ^ first) l s k) (force (a ^^^ b.1) E)) (Nat.beq (b.1 % 2 ^ first) (a % 2 ^ first)) = _
    cases e : Nat.beq (b.1 % 2 ^ first) (a % 2 ^ first) with
    | false =>
      have ne : b.1 % 2 ^ first ≠ a % 2 ^ first := fun h => by rw [h, Nat.beq_refl] at e; cases e
      have none : total (fun v => one E (a ^^^ v)) l = 0 := by
        rw [total, List.map_congr_left (g := fun _ => 0) fun c hc => by rw [other (by have := below c hc; omega), Nat.mul_zero]]; simp
      show k s = _
      rw [total_cons, other ne, none]; rfl
    | true =>
      show Bool.rec (motive := fun _ => Bool) _ _ _ = _
      simp only [force_eq, ih small order, total_cons, one]
      cases E (a ^^^ b.1) <;> simp [Nat.add_assoc]
theorem groupsK_eq (l : List (ℕ × ℕ)) (order : l.Pairwise fun a b => b.1 % 2 ^ first ≤ a.1 % 2 ^ first) (s : ℕ) (k : ℕ → Bool) : groupsK E (2 ^ first) l s k = k (s + half E l) := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    obtain ⟨below, order⟩ := List.pairwise_cons.1 order
    change force (a.1 % 2 ^ first) (fun q => nearK E (2 ^ first) a.1 q l 0 fun y => force (s + a.2 * y) fun s => groupsK E (2 ^ first) l s k) = _
    rw [force_eq, nearK_eq only l below order, force_eq, ih order, half, Nat.zero_add, Nat.add_assoc]
end

/-- **The check of the kernel**: `A` and `B` are the numbers for one and two errors at the places `W`.  With the numbers `ms` the errors are sorted by their first bits. -/
noncomputable def twoK (E : ℕ → Bool) (first : ℕ) (units : List (ℕ × ℕ)) (ms : List ℕ) (W : Shares) (A B : ℕ) : Bool :=
  Spectrum.dealt ms W.flatten fun L => squeezeK L 0 0 [] fun L => force (Nat.pow 2 first) fun M => Bool.rec (motive := fun _ => Bool) false (groupsK E M L 0 fun g => placesK E W 0 0 0 0 fun t p q h =>
    Nat.beq t ((units.map fun u => u.2 * u.1).sum) && (Nat.beq p A && Nat.beq (Nat.add B h) (Nat.add q g))) (orderK M L M)

theorem all_same {α : Type} {f g : α → ℕ} : ∀ {l : List α}, (∀ a ∈ l, f a ≤ g a) → (l.map g).sum = (l.map f).sum → ∀ a ∈ l, g a = f a
  | [], _, _ => nofun
  | a :: l, le, h => by
    obtain ⟨here, le⟩ := List.forall_mem_cons.1 le
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons] at h
    have := List.sum_le_sum le
    exact List.forall_mem_cons.2 ⟨by omega, all_same le (by omega)⟩

theorem two_right {E : ℕ → Bool} {first : ℕ} (only : ∀ v, E v = true → v % 2 ^ first = 0) (zero : E 0 = false) {units : List (ℕ × ℕ)} {ms : List ℕ} {W : Shares} {A B : ℕ}
    (tallied : Spectrum.tally units (W.map (Spectrum.kindOf (units.map (·.1)))) = true) (ok : twoK E first units ms W A B = true) :
    ∀ k < 3, counts E (Spectrum.kindOf (units.map (·.1))) W 0 k = [0, A, B].getD k 0 := by
  obtain ⟨L, perm, ok⟩ := Spectrum.dealt_perm ms _ ok
  obtain ⟨L', ok, same⟩ := squeezeK_right L ok
  rw [force_eq] at ok
  change Bool.rec (motive := fun _ => Bool) false _ (orderK (2 ^ first) L' (2 ^ first)) = true at ok
  cases order : orderK (2 ^ first) L' (2 ^ first) with
  | false => rw [order] at ok; cases ok
  | true =>
    rw [order] at ok
    change groupsK E (2 ^ first) L' 0 _ = true at ok
    rw [groupsK_eq only L' (orderK_right L' order).2, placesK_eq] at ok
    simp only [Bool.and_eq_true, Nat.beq_eq, Nat.zero_add] at ok
    obtain ⟨rates, a, b⟩ := ok
    have exact_ : ∀ c ∈ W, Spectrum.kindOf (units.map (·.1)) c = rate c := all_same (fun c _ => Spectrum.rate_le_kindOf _ c) (by rw [Spectrum.tally_sum tallied, rates])
    rw [half_same zero (l' := W.flatten) fun h => by rw [same, total_nil, Nat.zero_mul, Nat.zero_add, total_perm perm]] at b
    change B + _ = _ + _ at b
    have two := counts_two zero W exact_
    intro k hk
    rcases (by omega : k = 0 ∨ k = 1 ∨ k = 2) with rfl | rfl | rfl
    · rw [counts_zero, one, zero]; rfl
    · rw [counts_one W exact_]; simp only [Nat.zero_xor]; exact a
    · show _ = B
      omega
end LogicalQ.FewTimes
