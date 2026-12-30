import LerProof.EveryShakes
import LerProof.EveryCircuit
/-!
# A memory of the rotated surface code, a lower end for every decoder, for every distance

    { any errors of the noise SD6 of strength p }  s := memory d r;  c ← any decoder(s)  { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ (1 - (1 - 2 A)^((r + 1) d)) / 2 }

with `A = choose d k · (2p/3)^k · (1 - 2p/3)^(k-1)` and `d = 2k - 1`.

In each of the `r + 1` layers of changes, the `d` data qubits with the same `y` are a chain from side to side.  If `k` given
qubits of it are flipped, or the other `k - 1`, then the decoder gets the same changes, and `L(T)` differs.
-/
namespace LerProof

/-! ## From the law to the logic -/

/-- What a value and its twin say to a decoder that gets the lowest `n` bits. -/
private theorem twin_values (u n : Nat) : (u ^^^ 2 ^ n) % 2 ^ n = u % 2 ^ n ∧ (u ^^^ 2 ^ n) / 2 ^ n ≠ u / 2 ^ n := by
  constructor
  · refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_two_pow]
    by_cases h : i < n
    · rw [decide_eq_false (show ¬ n = i by omega), Bool.xor_false]
    · rw [decide_eq_false h]; rfl
  · intro e
    have := congrArg (·.testBit 0) e
    simp only [Nat.testBit_div_two_pow, Nat.zero_add, Nat.testBit_xor, Nat.testBit_two_pow_self] at this
    cases h : u.testBit n <;> simp [h] at this

/-- What a circuit loses with these pairs `T` and this rest `V`, every decoder loses. -/
private theorem derives_pairs {C : Circuit} (proper : C.Proper) {A : Rat} (T V : List (Rat × Nat)) (T₀ : ∀ a ∈ T, 0 ≤ a.1) (V₀ : ∀ a ∈ V, 0 ≤ a.1)
    (weight : rsum T (·.1) = A) (is : ∀ f : Nat → Rat, outcome C.den (fun s => f (C.seen s.m)) C.ops .none =
      rsum T (fun a => a.1 * (f a.2 + f (a.2 ^^^ 2 ^ C.detectors.length))) + rsum V fun a => a.1 * f a.2) (D : Nat → Option Nat) :
    Derives D (C.withNoise proper) (C.withNoise proper).noneOrOther .ge A := by
  have law (g : Nat → Nat → Rat) : (C.withNoise proper).E (fun T => g ((C.withNoise proper).seen T) ((C.withNoise proper).flips T)) =
      outcome C.den (fun s => g (C.seen s.m % 2 ^ C.detectors.length) (C.seen s.m / 2 ^ C.detectors.length)) C.ops .none :=
    (Draw.law C.seen_views C.seen_none C.den (fun v => g (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) C.ops).symm
  let E : (Nat → Rat) → Rat := fun f => rsum T (fun a => a.1 * (f a.2 + f (a.2 ^^^ 2 ^ C.detectors.length))) + rsum V fun a => a.1 * f a.2
  let Y : Experiment := {
    Error := Nat
    E := E
    one := ((is fun _ => 1).symm.trans (law fun _ _ => 1).symm).trans (C.withNoise proper).one
    add := fun f g => by
      simp only [E]
      have l : (fun a : Rat × Nat => a.1 * (f a.2 + g a.2 + (f (a.2 ^^^ 2 ^ C.detectors.length) + g (a.2 ^^^ 2 ^ C.detectors.length)))) =
          fun a => a.1 * (f a.2 + f (a.2 ^^^ 2 ^ C.detectors.length)) + a.1 * (g a.2 + g (a.2 ^^^ 2 ^ C.detectors.length)) := funext fun a => by grind
      have r : (fun a : Rat × Nat => a.1 * (f a.2 + g a.2)) = fun a => a.1 * f a.2 + a.1 * g a.2 := funext fun a => by grind
      rw [l, r, rsum_add, rsum_add]; grind
    mono := fun {f g} le => by
      have pairs := rsum_le (l := T) fun a ha => Rat.mul_le_mul_of_nonneg_left
        (show f a.2 + f (a.2 ^^^ 2 ^ C.detectors.length) ≤ g a.2 + g (a.2 ^^^ 2 ^ C.detectors.length) by
          have := le a.2; have := le (a.2 ^^^ 2 ^ C.detectors.length); grind) (T₀ a ha)
      have rest := rsum_le (l := V) fun a ha => Rat.mul_le_mul_of_nonneg_left (le a.2) (V₀ a ha)
      simp only [E]; grind
    seen := (· % 2 ^ C.detectors.length)
    flips := (· / 2 ^ C.detectors.length) }
  have rest₀ {f : Nat → Rat} (hf : ∀ u, 0 ≤ f u) : 0 ≤ rsum V fun a => a.1 * f a.2 := rsum_nonneg fun a ha => Rat.mul_nonneg (V₀ a ha) (hf _)
  let share : Y.Shares (Y.Twin Y.noneOrOther) := Experiment.Shares.ofList T (·.1) (·.2) (fun a => a.2 ^^^ 2 ^ C.detectors.length) T₀
    (fun a _ => Experiment.twin_of (X := Y) (twin_values a.2 _).1.symm fun e => (twin_values a.2 _).2 e.symm)
    fun f hf => by have := rest₀ hf; show _ ≤ E f; simp only [E]; grind
  have := Derives.pairs (D := D) share
  refine .noise (Y := Y) (B := fun _ l c => c ≠ some l) (fun g => (law g).trans (is fun v => g (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length))) ?_
  refine .lower (s := .ge) nofun (fun _ _ h => h) this ?_
  show A ≤ rsum T fun a => a.1 * 1
  simp only [Rat.mul_one, weight]; exact Rat.le_refl

/-- **What a circuit loses, every decoder loses**: by H-twins and H-noise. -/
theorem Loses.derives {C : Circuit} (proper : C.Proper) {A : Rat}
    (h : Loses (fun f => outcome C.den (fun s => f (C.seen s.m)) C.ops .none) (2 ^ C.detectors.length) A) (D : Nat → Option Nat) :
    Derives D (C.withNoise proper) (C.withNoise proper).noneOrOther .ge A :=
  have found := h.choose_spec.choose_spec
  derives_pairs proper h.choose h.choose_spec.choose found.1 found.2.1 found.2.2.1 found.2.2.2 D

namespace Memory
open DecoderProof Track

variable {d r a b t : Nat}

/-! ## The flips of the data qubits -/

variable (d r) in
/-- What one more `X` on the data qubit at `q` changes in layer `t`. -/
def across (t : Nat) (q : Cell) : Nat :=
  if (q.1 + q.2) % 4 = 2 then code d r (seen (q.1 - 1) (q.2 - 1) t) ^^^ code d r (seen (q.1 + 1) (q.2 + 1) t)
  else code d r (seen (q.1 - 1) (q.2 + 1) t) ^^^ code d r (seen (q.1 + 1) (q.2 - 1) t)

theorem flip_first {q : Cell} (h : Data d q) : flip d r t 0 q = across d r t q := by
  rcases data_or h with m | m
  · rw [flip_A h m, across, if_pos m]; rfl
  · rw [flip_B h m, across, if_neg (show ¬ (q.1 + q.2) % 4 = 2 by omega)]; rfl

theorem flip_last {q : Cell} (h : Data d q) : flip d r t 4 q = across d r (t + 1) q :=
  (flip_next fun z => not_data_Z z h).trans (flip_first h)

variable (d r) in
/-- The flips of the data qubits in `n` layers from layer `t` on. -/
def layers (q : Rat) (t n : Nat) : List (Rat × Nat) := (List.range' t n).flatMap fun t => (datas d).map fun c => (q, across d r t c)

theorem layers_succ (q : Rat) (t n : Nat) : layers d r q t (n + 1) = (datas d).map (fun c => (q, across d r t c)) ++ layers d r q (t + 1) n := by
  rw [layers, List.range'_succ, List.flatMap_cons]; rfl

/-! ## The pass through the circuit -/

variable (d r a b) in
abbrev Shaken (ops : List Op) (F : Cell → Nat) (fs : List (Rat × Nat)) : Prop :=
  Shakes d (15 * b) (memory d r a b).seen (memory d r a b).turns ops F fs

section
variable {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

theorem Shaken.drop_flips (small : a ≤ b) {l : List Cell} (h : Shaken d r a b ops F fs) :
    Shaken d r a b (l.map (fun q => .flipX (15 * a) (num d q)) ++ ops) F fs ∧ Shaken d r a b (l.map (fun q => .flipZ (15 * a) (num d q)) ++ ops) F fs := by
  constructor <;> refine h.drops (faults := fun q => _) fun q _ => ?_ <;>
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;> omega

theorem shaken_step (hd : 0 < d) {s : Nat} (hs : s < 4) (small : a ≤ b) (h : Shaken d r a b ops (flip d r t (s + 1)) fs) :
    Shaken d r a b (step d a s ++ ops) (flip d r t s) fs := by
  rw [step, List.append_assoc, List.append_assoc]
  refine (Shakes.through _).step hd hs ((h.drops (faults := fun q => _) fun q _ => ?_).drops (faults := fun g => _) fun g _ => ?_) <;>
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] <;> omega

theorem shaken_round (hd : 0 < d) (small : a ≤ b) (h : Shaken d r a b ops (flip d r t 4) fs) :
    Shaken d r a b (step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ ops)))) (flip d r t 0) fs :=
  shaken_step hd (by omega) small (shaken_step hd (by omega) small (shaken_step hd (by omega) small (shaken_step hd (by omega) small h)))
end

/-- The probability `2 p / 3`. -/
def rate (a b : Nat) : Rat := 2 * (((5 * a : Nat) : Rat) / ((15 * b : Nat) : Rat))

section
variable (pos : 0 < b)
include pos

theorem rate_eq : rate a b = 2 / 3 * (a / b) := by
  have b₀ : (b : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast pos)
  rw [rate, Rat.natCast_mul, Rat.natCast_mul]
  have : ((5 : Nat) : Rat) = 5 := rfl
  have : ((15 : Nat) : Rat) = 15 := rfl
  grind

theorem rate_bounds (half : 2 * a ≤ b) : 0 ≤ (a : Rat) / b ∧ 2 * ((a : Rat) / b) ≤ 1 := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have h : (2 * a : Rat) ≤ b := by exact_mod_cast half
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀), ← Rat.div_def] at this
  exact ⟨ratio_nonneg _ _, this⟩

/-- An error with the probability `p` is one with the probability `2 p / 3`, and then once more one with some other probability. -/
theorem rate_more (half : 2 * a ≤ b) :
    ∃ θ : Rat, 0 ≤ θ ∧ θ ≤ 1 ∧ ((15 * a : Nat) : Rat) / ((15 * b : Nat) : Rat) = rate a b + θ * (1 - 2 * rate a b) := by
  obtain ⟨p₀, p₁⟩ := rate_bounds pos half
  have b₀ : (b : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast pos)
  have same : ((15 * a : Nat) : Rat) / ((15 * b : Nat) : Rat) = a / b := by
    rw [Rat.natCast_mul, Rat.natCast_mul]
    have : ((15 : Nat) : Rat) = 15 := rfl
    grind
  rw [same, rate_eq pos]
  generalize (a : Rat) / b = p at *
  have big : 0 < 3 - 4 * p := by grind
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt big)
  have inv₀ := Rat.le_of_lt (Rat.inv_pos.2 big)
  refine ⟨p * (3 - 4 * p)⁻¹, Rat.mul_nonneg p₀ inv₀, ?_, by grind⟩
  have := Rat.mul_le_mul_of_nonneg_right (show p ≤ 3 - 4 * p by grind) inv₀
  rwa [inv] at this
end

theorem shaken_finish (odd : d % 2 = 1) (ht : t + 1 = r) (pos : 0 < b) (half : 2 * a ≤ b) :
    Shaken d r a b (finish d a t) (flip d r t 4) (layers d r (rate a b) (t + 1) 1) := by
  obtain ⟨θ, θ₀, θ₁, is⟩ := rate_more pos half
  have nothing : Shaken d r a b [] (fun _ => 0) [] := .nil (memory d r a b).seen_views
  have results := (Shakes.through _).finishZ odd ht nothing
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r (t + 1)) results θ₀ θ₁ is fun q hq f => by
    rw [← flip_last (r := r) (t := t) (mem_datas.1 hq)]; exact flipX_options (p := 15 * a) (right_data hq) f
  have small : a ≤ b := by omega
  have := (Shaken.drop_flips small (l := checksX d) ((Shakes.through _).finishX (t := t) odd (Shaken.drop_flips small (l := checksZ d) data).1)).2
  rw [layers_succ]
  rw [finish, List.map_append, List.append_assoc]
  exact this

theorem shaken_between (odd : d % 2 = 1) (ht : t + 1 < r) (small : a ≤ b) {ops : List Op} {fs : List (Rat × Nat)} (h : Shaken d r a b ops (flip d r (t + 1) 0) fs) :
    Shaken d r a b (between d a t ++ ops) (flip d r t 4) ((datas d).map (fun c => (rate a b, across d r (t + 1) c)) ++ fs) := by
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r (t + 1)) (ρ := rate a b) (q := rate a b) (θ := 0) h Rat.le_refl (by decide) (by grind) fun q hq f => by
    rw [← flip_first (r := r) (t := t + 1) (mem_datas.1 hq)]; exact depolarize1_options (p := 5 * a) (right_data hq) f
  have results := (Shakes.through _).betweenZ odd (show t < r by omega) (Shaken.drop_flips small (l := checksZ d) data).1
  have turned := (Shakes.through _).betweenX (t := t) odd (Shaken.drop_flips small (l := checksX d) (Shaken.drop_flips small (l := checksZ d) results).1).2
  simp only [between, List.append_assoc]
  exact (Shaken.drop_flips small (l := checksX d) turned).2

theorem shaken_rounds (odd : d % 2 = 1) (pos : 0 < b) (half : 2 * a ≤ b) (n : Nat) : ∀ t, t + n + 1 = r →
    Shaken d r a b (rounds d a t n) (flip d r t 0) (layers d r (rate a b) (t + 1) (n + 1)) := by
  induction n with
  | zero => exact fun t ht => shaken_round (by omega) (by omega) (shaken_finish odd ht pos half)
  | succ n ih => exact fun t ht => layers_succ (d := d) (r := r) _ _ _ ▸ shaken_round (by omega) (by omega) (shaken_between odd (by omega) (by omega) (ih (t + 1) (by omega)))

/-- **SD6 flips every data qubit in each of the `r + 1` layers** with the probability `2 p / 3` or more, independently. -/
theorem memory_shakes (odd : d % 2 = 1) (hr : 1 ≤ r) (pos : 0 < b) (half : 2 * a ≤ b) :
    ∃ F, Shaken d r a b (memory d r a b).ops F (layers d r (rate a b) 0 (r + 1)) := by
  obtain ⟨θ, θ₀, θ₁, is⟩ := rate_more pos half
  have small : a ≤ b := by omega
  have all := shaken_rounds (r := r) odd pos half (r - 1) 0 (by omega)
  rw [show r - 1 + 1 = r by omega] at all
  have checks := (Shakes.through _).startX (Shaken.drop_flips small (l := checksX d) ((Shakes.through _).startZ (Shaken.drop_flips small (l := checksZ d) all).1)).2
  have data := Shakes.keeps (l := datas d) (faults := fun q => _) (E := across d r 0) checks θ₀ θ₁ is fun q hq f => by
    have here := mem_datas.1 hq
    rw [← flip_first here, ← show flipData d r q = flip d r 0 0 q from if_neg fun z => not_data_Z z here]
    exact flipX_options (p := 15 * a) (right_data hq) f
  refine ⟨fun q => if Data d q then 0 else flipData d r q, ?_⟩
  rw [layers_succ]
  simp only [memory, start, List.append_assoc]
  exact (Shakes.through _).startData data

/-! ## The chains -/

/-- The odd numbers in a list of numbers. -/
private theorem odd_numbers {β : Type} (G : Nat → List β) (n : Nat) :
    ((List.range (2 * n + 1)).flatMap fun y => if y % 2 = 1 then G y else []) = (List.range n).flatMap fun j => G (2 * j + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [show 2 * (n + 1) + 1 = 2 * n + 1 + 1 + 1 by omega, List.range_succ, List.range_succ, List.flatMap_append, List.flatMap_append, ih, List.range_succ,
      List.flatMap_append]
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, show (2 * n + 1) % 2 = 1 by omega, if_true, show ¬ (2 * n + 1 + 1) % 2 = 1 by omega, if_false]

private theorem flatMap_same {α β : Type} {l : List α} {f g : α → List β} (h : ∀ x ∈ l, f x = g x) : l.flatMap f = l.flatMap g := by
  rw [List.flatMap_def, List.flatMap_def, List.map_congr_left h]

private theorem filter_flatMap' {α : Type} (l : List α) (p : α → Bool) : l.filter p = l.flatMap fun x => if p x then [x] else [] := by
  induction l with
  | nil => rfl
  | cons x l ih => rw [List.filter_cons, List.flatMap_cons, ← ih]; split <;> rfl

/-- The data qubits, one chain after the other. -/
theorem datas_eq : datas d = (List.range d).flatMap fun j => (List.range d).map fun i => (2 * i + 1, 2 * j + 1) := by
  have row (y : Nat) (hy : y ≤ 2 * d) : ((List.range (2 * d + 1)).map fun x => (x, y)).filter (fun q => Data d q) =
      if y % 2 = 1 then (List.range d).map fun i => (2 * i + 1, y) else [] := by
    rw [filter_flatMap', List.flatMap_map]
    split
    · next odd =>
      rw [List.map_eq_flatMap, ← odd_numbers fun x => [(x, y)]]
      refine flatMap_same fun x hx => ?_
      have := List.mem_range.1 hx
      by_cases h : x % 2 = 1
      · rw [if_pos h, if_pos (decide_eq_true (by unfold Data; simp only; omega))]
      · rw [if_neg h, if_neg (by simp only [decide_eq_true_eq]; unfold Data; simp only; omega)]
    · next even =>
      refine List.flatMap_eq_nil_iff.2 fun x _ => if_neg ?_
      simp only [decide_eq_true_eq]; unfold Data; simp only; omega
  rw [datas, board, List.filter_flatMap, ← odd_numbers fun y => (List.range d).map fun i => (2 * i + 1, y)]
  exact flatMap_same fun y hy => row y (by have := List.mem_range.1 hy; omega)

/-- What the qubits of a chain flip together: only its two ends count. -/
private theorem ends_only (w : Nat → Nat) (n : Nat) : ((List.range n).map fun i => w i ^^^ w (i + 1)).foldr (· ^^^ ·) 0 = w 0 ^^^ w n := by
  induction n generalizing w with
  | zero => exact (Nat.xor_self _).symm
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_map, List.foldr_cons]
    have : ((fun i => w i ^^^ w (i + 1)) ∘ Nat.succ) = fun i => w (i + 1) ^^^ w (i + 1 + 1) := rfl
    rw [this, ih fun i => w (i + 1), Nat.xor_assoc, ← Nat.xor_assoc (w (0 + 1)), Nat.xor_self, Nat.zero_xor]

variable (d r) in
/-- The data qubits with the same `y`, in one layer. -/
def chain (t j : Nat) : List Nat := (List.range d).map fun i => across d r t (2 * i + 1, 2 * j + 1)

/-- **A chain from side to side**: together its qubits change no check, and they flip `Z̄`. -/
theorem chain_crosses (hd : 0 < d) (t j : Nat) : (chain d r t j).foldr (· ^^^ ·) 0 = 2 ^ (places d r).length := by
  let w : Nat → Nat := fun i => code d r (seen (2 * i) (if (i + j) % 2 = 0 then 2 * j else 2 * j + 2) t)
  have step (i : Nat) : across d r t (2 * i + 1, 2 * j + 1) = w i ^^^ w (i + 1) := by
    simp only [across, w, Nat.add_sub_cancel]
    by_cases h : (i + j) % 2 = 0
    · rw [if_pos (show (2 * i + 1 + (2 * j + 1)) % 4 = 2 by omega), if_pos h, if_neg (show ¬ (i + 1 + j) % 2 = 0 by omega)]; rfl
    · rw [if_neg (show ¬ (2 * i + 1 + (2 * j + 1)) % 4 = 2 by omega), if_neg h, if_pos (show (i + 1 + j) % 2 = 0 by omega)]; rfl
  rw [chain, funext step, ends_only w d]
  simp only [w, Nat.mul_zero, code_near, code_far hd (Nat.le_refl _), Nat.xor_zero]

variable (d r) in
/-- All chains. -/
def chains : List (List Nat) := (List.range (r + 1)).flatMap fun t => (List.range d).map (chain d r t)

theorem chains_length : (chains d r).length = (r + 1) * d := by
  rw [chains, List.length_flatMap]
  simp only [List.length_map, List.length_range, List.map_const', List.sum_replicate_nat]

theorem layers_chains (q : Rat) : layers d r q 0 (r + 1) = (chains d r).flatten.map (q, ·) := by
  rw [layers, chains, ← List.range_eq_range', List.flatten_eq_flatMap, List.flatMap_assoc, List.map_flatMap]
  refine flatMap_same fun t _ => ?_
  rw [List.flatMap_map, List.map_flatMap, datas_eq, List.map_flatMap]
  refine flatMap_same fun j _ => ?_
  simp only [chain, id, List.map_map]; rfl

end Memory

/-- **SD6, every distance, every number of rounds, every decoder.**  `memory d r` with the noise SD6 of strength `p = a / b ≤ 1 / 2`, with
`d = 2 k - 1`: whatever the decoder is, it answers `⊥` or another value than `L(T)` with at least this probability. -/
theorem memory_least (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : d + 1 = 2 * k) (pos : 0 < b) (half : 2 * a ≤ b)
    (D : Nat → Option Nat) :
    Derives D ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega)))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega))).noneOrOther .ge
      ((1 - (1 - 2 * (choose d k * ((2 / 3 * (a / b)) ^ k * (1 - 2 / 3 * (a / b)) ^ (k - 1)))) ^ ((r + 1) * d)) / 2) := by
  obtain ⟨F, -, μ, nonneg, one, law⟩ := Memory.memory_shakes (r := r) odd hr pos half
  obtain ⟨p₀, p₁⟩ := Memory.rate_bounds pos half
  have chains := Loses.chains (q := Memory.rate a b) (by rw [Memory.rate_eq pos]; grind) (by rw [Memory.rate_eq pos]; grind) hk
    (css := Memory.chains d r) (Λ := 2 ^ (Memory.places d r).length) fun cs hcs => by
      obtain ⟨t, _, h⟩ := List.mem_flatMap.1 hcs
      obtain ⟨j, _, rfl⟩ := List.mem_map.1 h
      exact ⟨by rw [Memory.chain, List.length_map, List.length_range], Memory.chain_crosses (by omega) t j⟩
  rw [← Memory.layers_chains, Memory.chains_length, Memory.rate_eq pos] at chains
  have size : (memory d r a b).detectors.length = (Memory.places d r).length := List.length_map _
  refine Loses.derives _ (size ▸ ((Loses.zero nonneg _).piece chains ?_ (flipping_one _)).congr (fun f => ?_) ?_) D
  · simp only [Rat.mul_one, one]
  · refine (law f .none).trans ?_
    have zero : (memory d r a b).seen PauliFrame.none.m = 0 := (memory d r a b).seen_none
    simp only [Sweep.finish_none, zero, Nat.zero_xor, Memory.rate_eq pos]
  · grind

end LerProof
