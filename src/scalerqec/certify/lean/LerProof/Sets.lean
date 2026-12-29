import LerProof.DerivesCircuit
import LerProof.Couple
/-!
# Sets of edges

The faults of a circuit flip edges of the matching graph, and each edge `e` has a price `p(e)`: at least the probability of the faults that flip it.

| rule | says |
| --- | --- |
| H-union | an event that needs all edges of a set `F` of a list `𝓕` has at most the probability `Σ F, ∏ e ∈ F, p(e)` (`Derives.union_sets`) |

With it, two events are bounded: that the edges contain a chain of a table (`LerProof.Ends`), and that many detectors fire: an edge has at most two
detectors, so more than `2·k` of them need `k + 1` edges (`exists_set`), and the sum over all sets of so many edges is at most `(Σ e, p(e))^(k + 1) / (k + 1)!`
(`sets_sum`).
-/
namespace LerProof
open DecoderProof

/-! ## Rules -/

section
variable {D : Nat → Option Nat} {X : Experiment}

/-- H-union, and a larger number. -/
theorem Derives.union_le {A B : X.Event} {a b q : Rat} (h : Derives D X A .le a) (g : Derives D X B .le b) (le : a + b ≤ q) :
    Derives D X (fun T c => A T c ∨ B T c) .le q := .upper (s := .le) nofun (fun _ _ x => x) (.union h g) le

/-- H-promise, where `R` are the errors for which the promise is not enough. -/
theorem Derives.promise_rest {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {S : Nat → Prop}
    {spec : Nat → Option Nat → Prop} (promises : Promises C S spec) {R : X.Error → Prop} {B : X.Event} {q : Rat} (inside : ∀ T, ¬ R T → S (X.seen T))
    (follows : ∀ T, ¬ R T → ∀ c, spec (X.seen T) c → ¬ B T c) (rest : Derives D X (fun T _ => R T) .le q) : Derives D X B .le q :=
  .promise_spec (A := fun T => ¬ R T) is promises inside follows (.upper (s := .le) nofun (fun _ _ => Classical.not_not.1) rest Rat.le_refl)

/-- **H-union** for sets of edges.  If the event `A` about what is seen and flipped needs all edges of one of the sets `𝓕`, it is at most as likely as the
sum of the products of their prices. -/
theorem Derives.union_sets {C : Circuit} {look : Nat → Nat} {Shows : Nat → Nat → Choice → Prop} {price : Nat → Rat} (noise : C.Coupling Shows price)
    (shows : C.Shows X look) (𝓕 : List (List Nat)) {A : Nat → Nat → Prop}
    (needs : ∀ s l E, Shows s l E → A (look s) l → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, E i = true) :
    Derives D X (fun T _ => A (X.seen T) (X.flips T)) .le (rsum 𝓕 (wgt price)) :=
  .upper (s := .eq) nofun (fun _ _ h => h) (.sum fun T => A (X.seen T) (X.flips T))
    (by
      rw [show X.ℙ (fun T => A (X.seen T) (X.flips T)) = _ from shows.law fun s l => ind (A s l)]
      exact Rat.le_trans (noise.event_le needs) (noise.cover 𝓕 fun _ h => h))
end

/-! ## All sets of `k` edges -/

/-- The parts of `l` with `k` entries. -/
def sets {α : Type} : Nat → List α → List (List α)
  | 0, _ => [[]]
  | _ + 1, [] => []
  | k + 1, a :: l => (sets k l).map (a :: ·) ++ sets (k + 1) l

theorem mem_sets {α : Type} {F l : List α} (h : F.Sublist l) : F ∈ sets F.length l := by
  induction h with
  | slnil => exact List.mem_singleton.2 rfl
  | @cons F l a h ih =>
    cases F with
    | nil => exact List.mem_singleton.2 rfl
    | cons b F => exact List.mem_append_right _ ih
  | _ => rename_i ih; exact List.mem_append_left _ (List.mem_map_of_mem ih)

/-- `n!` -/
def factorial : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * factorial n

theorem factorial_pos : ∀ n, 0 < factorial n
  | 0 => Nat.one_pos
  | n + 1 => Nat.mul_pos (Nat.succ_pos n) (factorial_pos n)

private theorem binomial {p S : Rat} (hp : 0 ≤ p) (hS : 0 ≤ S) (k : Nat) : S ^ (k + 1) + (k + 1 : Nat) * p * S ^ k ≤ (p + S) ^ (k + 1) := by
  induction k with
  | zero => simp only [Rat.pow_succ, Rat.pow_zero]; grind
  | succ k ih =>
    have pos : 0 ≤ (k + 1 : Nat) * p * p * S ^ k :=
      Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg hp) hp) (Rat.pow_nonneg hS)
    have := Rat.mul_le_mul_of_nonneg_right ih (Rat.add_nonneg hp hS)
    rw [Rat.pow_succ (p + S)]
    refine Rat.le_trans ?_ this
    have cast : ((k + 1 + 1 : Nat) : Rat) = (k + 1 : Nat) + 1 := by rw [Rat.natCast_add]; rfl
    rw [cast, Rat.pow_succ S (k + 1), Rat.pow_succ S k]
    generalize ((k + 1 : Nat) : Rat) = m at *
    generalize S ^ k = s at *
    grind

/-- **The sum over all sets of `k` edges** is at most `(Σ e, p(e))^k / k!`. -/
theorem sets_sum {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i) (k : Nat) (l : List Nat) : (factorial k : Rat) * rsum (sets k l) (wgt q) ≤ rsum l q ^ k := by
  induction l generalizing k with
  | nil => cases k with
    | zero => simp [sets, factorial, wgt, Rat.pow_zero, Rat.add_zero]
    | succ k => simp [sets, Rat.pow_succ]
  | cons a l ih => cases k with
    | zero => simp [sets, factorial, wgt, Rat.pow_zero, Rat.add_zero]
    | succ k =>
      have S : 0 ≤ rsum l q := rsum_nonneg fun i _ => hq i
      have one := Rat.mul_le_mul_of_nonneg_left (ih k) (Rat.mul_nonneg (Rat.natCast_nonneg (a := k + 1)) (hq a))
      have two := ih (k + 1)
      have both := binomial (hq a) S k
      rw [rsum_cons]
      refine Rat.le_trans ?_ both
      rw [sets, rsum_append, rsum_map, show (rsum (sets k l) fun F => wgt q (a :: F)) = q a * rsum (sets k l) (wgt q) from rsum_mul _ _ _]
      rw [factorial, Rat.natCast_mul] at two ⊢
      grind

/-! ## Many detectors -/

/-- So many of the detectors below `n` are in `s`. -/
def fired (n s : Nat) : Nat := tot n fun v => (s.testBit v).toNat

theorem fired_xor (n a b : Nat) : fired n (a ^^^ b) ≤ fired n a + fired n b := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    simp only [fired, tot] at ih ⊢
    rw [Nat.testBit_xor]
    have : (a.testBit n ^^ b.testBit n).toNat ≤ (a.testBit n).toNat + (b.testBit n).toNat := by cases a.testBit n <;> cases b.testBit n <;> decide
    omega

private theorem fired_none (n : Nat) : fired n 0 = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [fired, tot] at ih ⊢; rw [ih, Nat.zero_testBit]; rfl

private theorem fired_one (n i : Nat) : fired n (2 ^ i) ≤ 1 ∧ (n ≤ i → fired n (2 ^ i) = 0) := by
  induction n with
  | zero => exact ⟨Nat.zero_le _, fun _ => rfl⟩
  | succ n ih =>
    simp only [fired, tot] at ih ⊢
    rw [Nat.testBit_two_pow]
    by_cases h : i = n
    · rw [ih.2 (by omega)]; simp [h]
    · simp only [h, decide_false, Bool.toNat_false]; exact ⟨by omega, fun le => by rw [ih.2 (by omega)]⟩

private theorem fired_flips (n : Nat) (l : List Nat) : fired n (flips l) ≤ l.length := by
  induction l with
  | nil => exact Nat.le_of_eq (fired_none n)
  | cons i l ih =>
    have := fired_xor n (2 ^ i) (flips l)
    have := (fired_one n i).1
    simp only [flips, List.length_cons]; omega

/-- An edge has at most two detectors, so `m` edges flip at most `2·m`. -/
theorem fired_edges {G : Graph} (two : ∀ g ∈ G, g.D.length ≤ 2) (n : Nat) (E : Choice) : fired n (G.syndrome E) ≤ 2 * Graph.count G E := by
  induction G generalizing E with
  | nil => exact Nat.le_of_eq (fired_none n)
  | cons g G ih =>
    rw [List.forall_mem_cons] at two
    have rest := ih two.2 fun i => E (i + 1)
    have count : Graph.count (g :: G) E = (if E 0 then 1 else 0) + Graph.count G (fun i => E (i + 1)) := by
      simp only [Graph.count, List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
      have same : E ∘ Nat.succ = fun i => E (i + 1) := rfl
      split <;> simp only [List.length_cons, List.length_map, same] <;> omega
    have := fired_xor n (if E 0 then g.dets else 0) (Graph.syndrome G fun i => E (i + 1))
    have one := fired_flips n g.D
    rw [count, Graph.syndrome]
    split at this <;> simp only [*, if_true, if_false, Edge.dets, fired_none, Bool.false_eq_true] at * <;> omega

/-- **More than `2·k` detectors need `k + 1` edges.** -/
theorem exists_set {G : Graph} (two : ∀ g ∈ G, g.D.length ≤ 2) {n k : Nat} {E : Choice} (many : 2 * k < fired n (G.syndrome E)) :
    ∃ F ∈ sets (k + 1) (List.range G.length), F.Nodup ∧ ∀ i ∈ F, E i = true := by
  have enough : k + 1 ≤ ((List.range G.length).filter E).length := by
    have := fired_edges two n E
    unfold Graph.count at this
    omega
  have part : (((List.range G.length).filter E).take (k + 1)).Sublist (List.range G.length) := (List.take_sublist _ _).trans List.filter_sublist
  refine ⟨_, ?_, part.nodup List.nodup_range, fun i hi => (List.mem_filter.1 (List.mem_of_mem_take hi)).2⟩
  have := mem_sets part
  rwa [List.length_take, Nat.min_eq_left enough] at this

end LerProof
