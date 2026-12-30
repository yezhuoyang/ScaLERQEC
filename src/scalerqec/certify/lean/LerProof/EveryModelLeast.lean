import LerProof.EveryModel
/-!
# A memory with a noise model of your own: a lower end for every decoder, for every distance

`memory_least_at` is about SD6, which flips each data qubit in each layer with the probability `2 p / 3` at least.  For the rates `N` this probability is
`N.shakes / N.unit` times `p`: the smallest one of a preparation, of a measurement, and of the strongest layer of errors while the data qubits wait.  The rest is as
before: the `d` data qubits on a line from side to side are a chain, and there are `(r + 1) d` chains.
-/
namespace LerProof
open DecoderProof
namespace Rates

/-- The largest number of a list. -/
def largest : List Nat → Nat
  | [] => 0
  | w :: l => max w (largest l)

/-- What flips every data qubit in every layer at least. -/
def shakes (N : Rates) : Nat := min N.reset (min N.measure (2 * largest N.waits))

/-- Each kind of flips has at most the probability 1/2. -/
def Mild (N : Rates) : Prop := 2 * N.reset ≤ N.unit ∧ 2 * N.measure ≤ N.unit ∧ ∀ w ∈ N.waits, 4 * w ≤ N.unit
instance (N : Rates) : Decidable N.Mild := by unfold Mild; infer_instance

/-- Rates that are mild at `p = a / b` are mild for every smaller `p`. -/
theorem Mild.smaller {N : Rates} {a b a' b' : Nat} (h : (N.times a b).Mild) (pos : 0 < b) (le : a' * b ≤ a * b') : (N.times a' b').Mild := by
  obtain ⟨reset, measure, waits⟩ := h
  have scale {c n : Nat} (h : c * (n * a) ≤ N.unit * b) : c * (n * a') ≤ N.unit * b' := by
    refine Nat.le_of_mul_le_mul_right ?_ pos
    calc c * (n * a') * b = c * n * (a' * b) := by ac_rfl
      _ ≤ c * n * (a * b') := Nat.mul_le_mul_left _ le
      _ = c * (n * a) * b' := by ac_rfl
      _ ≤ N.unit * b * b' := Nat.mul_le_mul_right _ h
      _ = N.unit * b' * b := by ac_rfl
  refine ⟨scale reset, scale measure, fun w hw => ?_⟩
  obtain ⟨n, hn, rfl⟩ := List.mem_map.1 hw
  exact scale (waits _ (List.mem_map_of_mem hn))

private theorem largest_le {l : List Nat} {w : Nat} (h : w ∈ l) : w ≤ largest l := by
  induction l with
  | nil => cases h
  | cons v l ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

private theorem largest_mem {l : List Nat} (h : 0 < largest l) : largest l ∈ l := by
  induction l with
  | nil => exact absurd h (Nat.lt_irrefl 0)
  | cons v l ih =>
    by_cases big : largest l ≤ v
    · rw [largest, Nat.max_eq_left big]; exact List.mem_cons_self
    · have := Nat.le_of_lt (Nat.not_le.1 big)
      rw [largest, Nat.max_eq_right this]; exact List.mem_cons_of_mem _ (ih (by omega))
end Rates

namespace Memory
open DecoderProof Track

variable {N : Rates} {d r t : Nat} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)} {ρ : Rat}

/-! ## The pass through the circuit -/

variable (N d r) in
abbrev ShakenOf (ops : List Op) (F : Cell → Nat) (fs : List (Rat × Nat)) : Prop :=
  Shakes d N.unit (memory d r 0 0).seen (memory d r 0 0).turns ops F fs

theorem ShakenOf.drop_flips {n : Nat} (small : n ≤ N.unit) {l : List Cell} (h : ShakenOf N d r ops F fs) :
    ShakenOf N d r (l.map (fun q => .flipX n (num d q)) ++ ops) F fs ∧ ShakenOf N d r (l.map (fun q => .flipZ n (num d q)) ++ ops) F fs := by
  constructor <;> refine h.drops (faults := fun q => _) fun q _ => ?_ <;> simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;> omega

theorem shakenOf_step (hd : 0 < d) {s : Nat} (hs : s < 4) (fine : N.Fine) (h : ShakenOf N d r ops (flip d r t (s + 1)) fs) :
    ShakenOf N d r (stepOf N d s ++ ops) (flip d r t s) fs := by
  obtain ⟨-, gate, idle, -, -, -⟩ := fine
  rw [stepOf, List.append_assoc, List.append_assoc]
  refine (Shakes.through _).step hd hs ((h.drops (faults := fun q => _) fun q _ => ?_).drops (faults := fun g => _) fun g _ => ?_) <;>
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;> omega

theorem shakenOf_round (hd : 0 < d) (fine : N.Fine) (h : ShakenOf N d r ops (flip d r t 4) fs) :
    ShakenOf N d r (stepOf N d 0 ++ (stepOf N d 1 ++ (stepOf N d 2 ++ (stepOf N d 3 ++ ops)))) (flip d r t 0) fs :=
  shakenOf_step hd (by omega) fine (shakenOf_step hd (by omega) fine (shakenOf_step hd (by omega) fine (shakenOf_step hd (by omega) fine h)))

/-- A flip with the probability `v` is one with a smaller probability `ρ`, and then once more one with some other probability. -/
theorem flip_more {v : Rat} (le : ρ ≤ v) (half : 2 * v ≤ 1) : ∃ θ : Rat, 0 ≤ θ ∧ θ ≤ 1 ∧ v = ρ + θ * (1 - 2 * ρ) := by
  by_cases e : 2 * ρ = 1
  · exact ⟨0, Rat.le_refl, by decide, by grind⟩
  have big : 0 < 1 - 2 * ρ := by grind
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt big)
  have inv₀ := Rat.le_of_lt (Rat.inv_pos.2 big)
  refine ⟨(v - ρ) * (1 - 2 * ρ)⁻¹, Rat.mul_nonneg (by grind) inv₀, ?_, by grind⟩
  have := Rat.mul_le_mul_of_nonneg_right (show v - ρ ≤ 1 - 2 * ρ by grind) inv₀
  rwa [inv] at this

/-- A part of 1 that is at most one half. -/
private theorem half_part {n den : Nat} (half : 2 * n ≤ den) : 2 * ((n : Rat) / den) ≤ 1 := by
  by_cases zero : den = 0
  · subst zero
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.inv_zero, Rat.mul_zero, Rat.mul_zero]; decide
  have b₀ : (0 : Rat) < den := by exact_mod_cast Nat.pos_of_ne_zero zero
  have h : (2 * n : Rat) ≤ den := by exact_mod_cast half
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rwa [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀), ← Rat.div_def] at this

/-- The data qubits wait, and one of the layers of errors is kept. -/
theorem shakenOf_wait {l : List Nat} {w : Nat} (mem : w ∈ l) (small : ∀ w ∈ l, 4 * w ≤ N.unit) (le : ρ ≤ 2 * ((w : Rat) / N.unit))
    (h : ShakenOf N d r ops (flip d r t 0) fs) :
    ShakenOf N d r (waitOf d l ++ ops) (flip d r t 0) ((datas d).map (fun c => (ρ, across d r t c)) ++ fs) := by
  -- a layer that is not needed
  have drop {v : Nat} (hv : 4 * v ≤ N.unit) {ops : List Op} {fs : List (Rat × Nat)} (h : ShakenOf N d r ops (flip d r t 0) fs) :
      ShakenOf N d r ((datas d).map (fun q => .depolarize1 v (num d q)) ++ ops) (flip d r t 0) fs :=
    h.drops (faults := fun q => _) fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  have drops {l : List Nat} (hl : ∀ w ∈ l, 4 * w ≤ N.unit) : ShakenOf N d r (waitOf d l ++ ops) (flip d r t 0) fs := by
    induction l with
    | nil => exact h
    | cons v l ih =>
      obtain ⟨hv, hl⟩ := List.forall_mem_cons.1 hl
      rw [waitOf, List.flatMap_cons, List.append_assoc]; exact drop hv (ih hl)
  induction l with
  | nil => cases mem
  | cons v l ih =>
    obtain ⟨hv, hl⟩ := List.forall_mem_cons.1 small
    rw [waitOf, List.flatMap_cons, List.append_assoc]
    by_cases e : w = v
    · subst e
      obtain ⟨θ, θ₀, θ₁, is⟩ := flip_more le (by
        have := half_part (n := 2 * w) (den := N.unit) (by omega)
        rwa [Rat.natCast_mul, Rat.div_def, Rat.mul_assoc, ← Rat.div_def] at this)
      exact Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r t) (drops hl) θ₀ θ₁ is fun q hq f => by
        rw [← flip_first (r := r) (t := t) (mem_datas.1 hq)]; exact depolarize1_options (p := w) (right_data hq) f
    · exact drop hv (ih ((List.mem_cons.1 mem).resolve_left e) hl)

section
variable (odd : d % 2 = 1) (fine : N.Fine) (mild : N.Mild) (reset : ρ ≤ N.reset / N.unit) (measure : ρ ≤ N.measure / N.unit)
  {w : Nat} (mem : w ∈ N.waits) (wait : ρ ≤ 2 * ((w : Rat) / N.unit))
include odd fine mild

include measure in
theorem shakenOf_finish (ht : t + 1 = r) : ShakenOf N d r (finishOf N d t) (flip d r t 4) (layers d r ρ (t + 1) 1) := by
  obtain ⟨-, -, -, -, small, -⟩ := fine
  obtain ⟨θ, θ₀, θ₁, is⟩ := flip_more measure (half_part mild.2.1)
  have nothing : ShakenOf N d r [] (fun _ => 0) [] := .nil (memory d r 0 0).seen_views
  have results := (Shakes.through _).finishZ odd ht nothing
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r (t + 1)) results θ₀ θ₁ is fun q hq f => by
    rw [← flip_last (r := r) (t := t) (mem_datas.1 hq)]; exact flipX_options (p := N.measure) (right_data hq) f
  have := (ShakenOf.drop_flips small (l := checksX d) ((Shakes.through _).finishX (t := t) odd (ShakenOf.drop_flips small (l := checksZ d) data).1)).2
  rw [layers_succ]
  rw [finishOf, List.map_append, List.append_assoc]
  exact this

include mem wait in
theorem shakenOf_between (ht : t + 1 < r) (h : ShakenOf N d r ops (flip d r (t + 1) 0) fs) :
    ShakenOf N d r (betweenOf N d t ++ ops) (flip d r t 4) ((datas d).map (fun c => (ρ, across d r (t + 1) c)) ++ fs) := by
  obtain ⟨-, -, -, -, small, small'⟩ := fine
  have data := shakenOf_wait mem mild.2.2 wait h
  have results := (Shakes.through _).betweenZ odd (show t < r by omega) (ShakenOf.drop_flips small' (l := checksZ d) data).1
  have turned := (Shakes.through _).betweenX (t := t) odd (ShakenOf.drop_flips small' (l := checksX d) (ShakenOf.drop_flips small (l := checksZ d) results).1).2
  simp only [betweenOf, List.append_assoc]
  exact (ShakenOf.drop_flips small (l := checksX d) turned).2

include measure mem wait in
theorem shakenOf_rounds (n : Nat) : ∀ t, t + n + 1 = r → ShakenOf N d r (roundsOf N d t n) (flip d r t 0) (layers d r ρ (t + 1) (n + 1)) := by
  induction n with
  | zero => exact fun t ht => shakenOf_round (by omega) fine (shakenOf_finish odd fine mild measure ht)
  | succ n ih => exact fun t ht => layers_succ (d := d) (r := r) _ _ _ ▸ shakenOf_round (by omega) fine (shakenOf_between odd fine mild mem wait (by omega) (ih (t + 1) (by omega)))

include reset measure mem wait in
/-- **The noise flips every data qubit in each of the `r + 1` layers** with the probability `ρ` or more, independently. -/
theorem memoryOf_shakes (hr : 1 ≤ r) : ∃ F, ShakenOf N d r (memoryOf N d r).ops F (layers d r ρ 0 (r + 1)) := by
  obtain ⟨θ, θ₀, θ₁, is⟩ := flip_more reset (half_part mild.1)
  have all := shakenOf_rounds (r := r) odd fine mild measure mem wait (r - 1) 0 (by omega)
  obtain ⟨-, -, -, -, -, small⟩ := fine
  rw [show r - 1 + 1 = r by omega] at all
  have checks := (Shakes.through _).startX (ShakenOf.drop_flips small (l := checksX d) ((Shakes.through _).startZ (ShakenOf.drop_flips small (l := checksZ d) all).1)).2
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r 0) checks θ₀ θ₁ is fun q hq f => by
    have here := mem_datas.1 hq
    rw [← flip_first here, ← show flipData d r q = flip d r 0 0 q from if_neg fun z => not_data_Z z here]
    exact flipX_options (p := N.reset) (right_data hq) f
  refine ⟨fun q => if Data d q then 0 else flipData d r q, ?_⟩
  rw [layers_succ]
  simp only [memoryOf, startOf, List.append_assoc]
  exact (Shakes.through _).startData data

include reset measure mem wait in
/-- What one straight row of data qubits in one layer loses, for all rows and layers together. -/
theorem rowsOf_lose (hd : 3 ≤ d) (hr : 1 ≤ r) {k : Nat} (hk : d + 1 = 2 * k) (ρ₀ : 0 ≤ ρ) :
    Loses (fun f => outcome (memoryOf N d r).den (fun s => f ((memoryOf N d r).seen s.m)) (memoryOf N d r).ops .none) (2 ^ (memoryOf N d r).detectors.length)
      ((1 - (1 - 2 * (choose d k * (ρ ^ k * (1 - ρ) ^ (k - 1)))) ^ ((r + 1) * d)) / 2) := by
  obtain ⟨F, -, μ, nonneg, one, law⟩ := memoryOf_shakes (r := r) odd fine mild reset measure mem wait hr
  have half : 2 * ρ ≤ 1 := by have := half_part mild.1; grind
  have chains := Loses.chains (q := ρ) ρ₀ (by grind) hk (css := chains d r) (Λ := 2 ^ (places d r).length) fun cs hcs => by
      obtain ⟨t, _, h⟩ := List.mem_flatMap.1 hcs
      obtain ⟨j, _, rfl⟩ := List.mem_map.1 h
      exact ⟨by rw [chain, List.length_map, List.length_range], chain_crosses (by omega) t j⟩
  rw [← layers_chains, chains_length] at chains
  have size : (memoryOf N d r).detectors.length = (places d r).length := List.length_map _
  refine size ▸ ((Loses.zero nonneg _).piece chains ?_ (flipping_one _)).congr (fun f => ?_) ?_
  · simp only [Rat.mul_one, one]
  · refine (law f .none).trans ?_
    have zero : (memory d r 0 0).seen PauliFrame.none.m = 0 := (memory d r 0 0).seen_none
    simp only [Sweep.finish_none, zero, Nat.zero_xor]
  · grind
end
end Memory

/-- **Any rates, every distance, every number of rounds, every decoder.**  With `d = 2 k - 1`: whatever the decoder is, it answers `⊥` or another value than `L(T)` with
at least this probability, where `c` is `N.shakes / N.unit`. -/
theorem memory_least_of {N : Rates} {c : Rat} (some : 0 < N.shakes) (is : c = N.shakes / N.unit) (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : d + 1 = 2 * k)
    (fine : (N.times a b).Fine) (mild : (N.times a b).Mild) (D : Nat → Option Nat) :
    Derives D ((memoryOf (N.times a b) d r).withNoise (Memory.memoryOf_proper odd (by omega) hr fine))
      ((memoryOf (N.times a b) d r).withNoise (Memory.memoryOf_proper odd (by omega) hr fine)).noneOrOther .ge
      ((1 - (1 - 2 * (choose d k * ((c * (a / b)) ^ k * (1 - c * (a / b)) ^ (k - 1)))) ^ ((r + 1) * d)) / 2) := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast Nat.pos_of_mul_pos_left fine.1
  have u₀ : (0 : Rat) < N.unit := by exact_mod_cast Nat.pos_of_mul_pos_right fine.1
  have b₁ : (b : Rat) ≠ 0 := Rat.ne_of_gt b₀
  have u₁ : (N.unit : Rat) ≠ 0 := Rat.ne_of_gt u₀
  -- the flips with these numerators are at least as likely
  have more {n : Nat} (le : N.shakes ≤ n) : c * (a / b) ≤ ((n * a : Nat) : Rat) / ((N.unit * b : Nat) : Rat) := by
    rw [is, Rat.natCast_mul, Rat.natCast_mul, show (N.shakes : Rat) / N.unit * (a / b) = N.shakes * a / (N.unit * b) by grind, Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.mul_le_mul_right a le) (Rat.le_of_lt (Rat.inv_pos.2 (Rat.mul_pos u₀ b₀)))
  have ρ₀ : 0 ≤ c * ((a : Rat) / b) := is ▸ Rat.mul_nonneg (ratio_nonneg _ _) (ratio_nonneg _ _)
  have mem : Rates.largest N.waits ∈ N.waits := Rates.largest_mem (by unfold Rates.shakes at some; omega)
  refine Loses.derives _ (Memory.rowsOf_lose odd fine mild (more (Nat.min_le_left _ _)) (more (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)))
    (List.mem_map_of_mem mem) ?_ hd hr hk ρ₀) D
  have waits := more (n := 2 * Rates.largest N.waits) (Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _))
  have twice : ((2 * Rates.largest N.waits * a : Nat) : Rat) / ((N.unit * b : Nat) : Rat) = 2 * (((Rates.largest N.waits * a : Nat) : Rat) / ((N.unit * b : Nat) : Rat)) := by
    rw [Nat.mul_assoc, Rat.natCast_mul, Rat.div_def, Rat.div_def, Rat.mul_assoc]; rfl
  rwa [twice] at waits

end LerProof
