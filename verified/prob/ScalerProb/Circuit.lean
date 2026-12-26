import ScalerCore.FrameSampler
import ScalerProb.Groups

/-!
# From a noisy circuit to its fault table

`sampler_law` in `ScalerCore/FrameSampler.lean` says what quantum mechanics predicts for a circuit with given faults. In a noisy
circuit the faults are random. Here such a circuit is a list `c` of operations with every fault that can happen, and the law `μ`
of the set of those that do happen. For example, `DEPOLARIZE1` on a qubit is an X error and a Z error at the same place, of which
none, one, or both happen; both together are Y.

* `noisy_law`: averaged over the faults, the outputs are the XOR of three independent parts: what the random faults flip, the
  coins of the certificate, and the reference sample.
* `product_channel`, `exclusive_channel`, `coin_channel`: the ways in which `compile.cpp` writes the law of one noise channel.
* `channels_law`: channels that are independent of each other can be written one by one.
* `circuit_law`: so the outputs of the noisy circuit have the law that `faults.hpp` gives to its fault table.
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore.Clifford
open scoped ENNReal NNReal

/-! ### What the faults that happen flip together -/

/-- The faults in a circuit are numbered in their order, from `k` on. This is the circuit with only those that `x` chooses. -/
def choose (x : ℕ → Bool) : ℕ → List Op → List Op
  | _, [] => []
  | k, op :: c =>
    if op.isFault then (if x k then op :: choose x (k + 1) c else choose x (k + 1) c) else op :: choose x k c

theorem ideal_choose (x : ℕ → Bool) (k : ℕ) (c : List Op) : ideal (choose x k c) = ideal c := by
  induction c generalizing k with
  | nil => rfl
  | cons op c ih =>
    simp only [ideal] at ih
    cases h : op.isFault <;> cases hx : x k <;> simp [choose, ideal, h, hx, ih]

theorem mem_choose {x : ℕ → Bool} {k : ℕ} {c : List Op} {op : Op} (h : op ∈ choose x k c) : op ∈ c := by
  induction c generalizing k with
  | nil => exact h
  | cons a c ih =>
    rw [choose] at h
    split_ifs at h
    · exact (List.mem_cons.1 h).elim (fun h => h ▸ List.mem_cons_self) fun h => List.mem_cons_of_mem _ (ih h)
    · exact List.mem_cons_of_mem _ (ih h)
    · exact (List.mem_cons.1 h).elim (fun h => h ▸ List.mem_cons_self) fun h => List.mem_cons_of_mem _ (ih h)

theorem xorAll_succ {n : ℕ} (f : Fin (n + 1) → Bool) : xorAll f = (f 0 ^^ xorAll fun i : Fin n => f i.succ) := by
  apply sgn_injective
  rw [sgn_xor, sgn_xorAll, sgn_xorAll, Fin.prod_univ_succ]

/-- The faults that happen flip the XOR of what each of them flips alone. -/
theorem flips_choose (D : ℕ) {c₀ : List Op} (h₀ : IsIdeal c₀) (x : ℕ → Bool) (k : ℕ) (c : List Op) (i : ℕ) :
    ScalerCore.Clifford.flips D (c₀ ++ choose x k c) i =
      xorAll fun f : Fin (alone c₀ c).length => x (k + f) && ScalerCore.Clifford.flips D ((alone c₀ c).get f) i := by
  induction c generalizing c₀ k with
  | nil => simp [choose, alone, ScalerCore.Clifford.flips, run_zero D h₀, xorAll]
  | cons op c ih =>
    cases h : op.isFault with
    | true =>
      have e : alone c₀ (op :: c) = (c₀ ++ op :: ideal c) :: alone c₀ c := by simp [alone, h]
      rw [e]
      refine Eq.trans ?_ (xorAll_succ (n := (alone c₀ c).length) fun f => x (k + f) &&
        ScalerCore.Clifford.flips D (((c₀ ++ op :: ideal c) :: alone c₀ c).get f) i).symm
      have ih := ih h₀ (k + 1)
      simp only [choose, h, if_true]
      split_ifs with hx
      · rw [flips_insert D c₀ _ h, ih, ideal_eq h₀, ideal_choose]
        simp [hx, Bool.xor_comm, Nat.add_assoc, Nat.add_comm 1]
      · rw [ih]
        simp [hx, Nat.add_assoc, Nat.add_comm 1]
    | false =>
      have := ih (c₀ := c₀ ++ [op]) (fun o ho => by
        rcases List.mem_append.1 ho with ho | ho
        · exact h₀ o ho
        · rw [List.mem_singleton.1 ho]; exact h) k
      have e : alone c₀ (op :: c) = alone (c₀ ++ [op]) c := by simp [alone, h]
      rw [e]
      simpa [choose, h] using this

theorem ideal_alone {c₀ : List Op} (h₀ : IsIdeal c₀) (c : List Op) : ∀ c' ∈ alone c₀ c, ideal c' = c₀ ++ ideal c := by
  induction c generalizing c₀ with
  | nil => simp [alone]
  | cons op c ih =>
    cases h : op.isFault with
    | true =>
      intro c' hc'
      simp only [alone, h, if_true, List.mem_cons] at hc'
      have e : ideal (op :: c) = ideal c := by simp [ideal, h]
      rcases hc' with rfl | hc'
      · rw [e]
        have := ideal_eq h₀
        have := ideal_eq (isIdeal_ideal c)
        simp_all [ideal]
      · rw [e]; exact ih h₀ c' hc'
    | false =>
      intro c' hc'
      simp only [alone, h, Bool.false_eq_true, if_false] at hc'
      rw [ih (fun o ho => by
        rcases List.mem_append.1 ho with ho | ho
        · exact h₀ o ho
        · rw [List.mem_singleton.1 ho]; exact h) c' hc']
      simp [ideal, h]

/-- The number of faults in the circuit. -/
abbrev faults (c : List Op) : ℕ := (alone [] c).length

/-- The outputs that fault number `f` of the circuit `c` flips if it is the only one. By `check_sound`, these are the sets in an
accepted certificate. (For an error on several qubits, they are XORs of such sets, by `flips_product`.) -/
def symptoms (c : List Op) (f : Fin (faults c)) (i : ℕ) : Bool := outputs ((alone [] c).get f) i

/-- Which faults happen, for all numbers. -/
def happens {F : ℕ} (x : Fin F → Bool) (k : ℕ) : Bool := if h : k < F then x ⟨k, h⟩ else false

theorem outputs_choose (c : List Op) (x : Fin (faults c) → Bool) (i : ℕ) :
    outputs (choose (happens x) 0 c) i = xorAll fun f => x f && symptoms c f i := by
  have dets : ∀ c', ideal c' = ideal c → (after c').dets = (after c).dets := fun c' h => by
    rw [← after_ideal, h, after_ideal]
  have h := flips_choose (after c).dets (c₀ := []) (by simp [IsIdeal]) (happens x) 0 c i
  rw [List.nil_append] at h
  rw [outputs, dets _ (ideal_choose ..), h]
  congr 1
  funext f
  rw [symptoms, outputs, dets ((alone [] c).get f) (by simpa using ideal_alone (by simp [IsIdeal]) c _ (List.get_mem _ f))]
  simp [happens]

/-! ### Quantum mechanics with random faults -/

variable {ι κ β : Type*}

/-- **Quantum mechanics of a noisy circuit.** The probability that the outputs `0, …, D - 1` (first the detectors, then the
observables) are `y`. The set `x` of faults that happen has probability `μ x`. The circuit with these faults runs on `n` qubits in
the state `|0…0⟩`, and its measurements obey Born's rule. -/
noncomputable def quantum (n D : ℕ) (c : List Op) (μ : PMF (Fin (faults c) → Bool)) (y : Fin D → Bool) : ℝ :=
  ∑ x, (μ x).toReal *
    ((mean n (choose (happens x) 0 c) (zeros n) fun _ o => if ∀ i : Fin D, o i = y i then 1 else 0 : ℚ) : ℝ)

theorem sumCoins_eq_sum (l : List (ℕ → Bool)) (φ : (ℕ → Bool) → ℤ) (o : ℕ → Bool) :
    sumCoins l φ o = ∑ x : Fin l.length → Bool, φ fun i => (xorAll fun k => x k && l.get k i) ^^ o i := by
  induction l generalizing o with
  | nil => simp [sumCoins, xorAll]
  | cons s l ih =>
    have h := (Fin.consEquiv fun _ : Fin (l.length + 1) => Bool).sum_comp
      fun x => φ fun i => (xorAll fun k => x k && (s :: l).get k i) ^^ o i
    refine Eq.trans ?_ h
    rw [Fintype.sum_prod_type, Fintype.sum_bool, sumCoins, ih, ih, add_comm]
    congr 1 <;> refine sum_congr rfl fun x _ => congrArg φ (funext fun i => ?_) <;> rw [xorAll_succ] <;>
      simp [Fin.consEquiv, Bool.xor_comm, Bool.xor_left_comm]

theorem toReal_map [Fintype ι] [Fintype β] [DecidableEq β] (P : PMF ι) (f : ι → β) (y : β) :
    ((P.map f) y).toReal = ∑ x, (P x).toReal * if f x = y then 1 else 0 := by
  rw [← sum_map P f fun y' => if y' = y then 1 else 0]; simp

theorem toReal_conv [Fintype β] [DecidableEq β] (P Q : PMF (β → Bool)) (y : β → Bool) :
    (conv P Q y).toReal = ∑ x, (P x).toReal * (Q fun i => x i ^^ y i).toReal := by
  rw [conv, PMF.bind_apply, tsum_fintype,
    ENNReal.toReal_sum fun x _ => ENNReal.mul_ne_top (P.apply_ne_top x) (PMF.apply_ne_top _ _)]
  refine sum_congr rfl fun x _ => ?_
  rw [ENNReal.toReal_mul, toReal_map, sum_eq_single fun i => x i ^^ y i]
  · simp
  · intro z _ hz
    rw [if_neg fun h => hz (by rw [← h]; simp), mul_zero]
  · simp

/-- The coins of `sampler_law`, as a law. -/
theorem sumCoins_eq (l : List (ℕ → Bool)) {D : ℕ} (o t : ℕ → Bool) (y : Fin D → Bool) :
    ((sumCoins l (fun o => if ∀ i : Fin D, o i = y i then 1 else 0) fun i => o i ^^ t i : ℤ) : ℝ) / 2 ^ l.length =
      (conv (coins fun k (i : Fin D) => l.get k i) (PMF.pure fun i : Fin D => o i) fun i => t i ^^ y i).toReal := by
  have h : ∀ x : Fin l.length → Bool, (indep (fun _ => PMF.uniformOfFintype Bool) x).toReal = 1 / 2 ^ l.length := fun x => by
    simp [indep_apply]
  rw [conv, coins, noise, PMF.bind_map, sumCoins_eq_sum]
  simp only [Function.comp_def, PMF.pure_map]
  rw [show ((indep fun _ : Fin l.length => PMF.uniformOfFintype Bool).bind fun x => PMF.pure fun i : Fin D =>
      (xorAll fun k => x k && l.get k i) ^^ o i) = (indep fun _ => PMF.uniformOfFintype Bool).map fun x (i : Fin D) =>
      (xorAll fun k => x k && l.get k i) ^^ o i from rfl, toReal_map]
  simp only [h]
  rw [← mul_sum, div_eq_mul_one_div, mul_comm]
  congr 1
  push_cast
  refine sum_congr rfl fun x _ => if_congr ?_ rfl rfl
  rw [funext_iff]
  refine forall_congr' fun i => ?_
  cases o i <;> cases t i <;> cases y i <;> simp

/-- The gauge sets of a certificate, as coins for the outputs `0, …, D - 1`. -/
def gaugeCoins (cert : Certificate) (D : ℕ) (k : Fin (coinsOf cert).length) (i : Fin D) : Bool := (coinsOf cert).get k i

/-- **The law of a noisy circuit.** Let the checker accept a certificate, and let `c` be its circuit with any faults in it, each
of which may happen. Let `o` be outputs that are possible without faults (the reference sample). Then the outputs of the noisy
circuit, as quantum mechanics predicts them, are the XOR of three independent parts: what the faults that happen flip, a uniformly
random subset of the coins, and `o`. This holds for every law `μ` of the set of faults that happen. -/
theorem noisy_law {cert : Certificate} (h : check cert = none) {c : List Op} (hc : ideal c = circuitOf cert) {n : ℕ}
    (hn : ∀ op ∈ c, op.physical n) {o : ℕ → Bool} (ho : Possible n (ideal c) o) {D : ℕ}
    (μ : PMF (Fin (faults c) → Bool)) (y : Fin D → Bool) :
    quantum n D c μ y = (conv (μ.map fun x (i : Fin D) => xorAll fun f => x f && symptoms c f i)
      (conv (coins (gaugeCoins cert D)) (PMF.pure fun i : Fin D => o i)) y).toReal := by
  rw [toReal_conv, sum_map μ (fun x (i : Fin D) => xorAll fun f => x f && symptoms c f i) fun z =>
    (conv (coins (gaugeCoins cert D)) (PMF.pure fun i : Fin D => o i) fun i => z i ^^ y i).toReal, quantum]
  refine sum_congr rfl fun x _ => ?_
  rw [sampler_law h (by rw [ideal_choose, hc]) (fun op h => hn op (mem_choose h)) (by rwa [ideal_choose])]
  simp only [outputs_choose]
  rw [show gaugeCoins cert D = fun k (i : Fin D) => (coinsOf cert).get k i from rfl,
    ← sumCoins_eq (coinsOf cert) o (fun i => xorAll fun f => x f && symptoms c f i) y]
  push_cast
  rfl

/-! ### One channel

A noise channel picks a set of its basis errors, for example of an X and a Z error on each of its qubits. The next theorems are
about the law of the outputs that it flips, and say in which ways `add_channel` and `add_exclusive` in `compile.cpp` can write
such a law: as independent faults, as the first event of an exclusive group, or with a coin. -/

section Channels

variable {ι κ ν β : Type*}

/-- **A product of independent faults**, one for each set `b` of basis errors; `channel_rates` says when a channel is one, and
which rates it has. It flips outputs as independent faults do, one for each set `s` of outputs. The rate of `s` is the sum of the
rates of all `b` that flip `s`. -/
theorem product_channel [Fintype κ] [DecidableEq κ] [Fintype β] [DecidableEq β] {P : PMF (κ → Bool)}
    {rate : (κ → Bool) → ℝ≥0} (h : noise (fun b => flipLaw (rate b)) (fun b k => b k) = P) (sym : κ → β → Bool) :
    P.map (fun x i => xorAll fun k => x k && sym k i) =
      noise (fun s => flipLaw (∑ b with (fun i => xorAll fun k => b k && sym k i) = s, rate b)) fun s => s := by
  rw [channel_symptoms P _ h sym]
  exact noise_merge _ _ _ _ fun s _ => by simp [filter_eq']

/-- The outputs that the first event of a group flips, if the events are sets of outputs. -/
def firstOf (l : List (β → Bool)) (i : β) : Bool := firstFlip (fun s => s i) l.head?

theorem first_channel [Fintype β] [DecidableEq β] (P : PMF (β → Bool)) {q0 : ℝ} (h0 : 0 < q0) (h1 : q0 < 1)
    (hq : (P fun _ => false).toReal = q0) (rate : (β → Bool) → ℝ≥0) (hr0 : rate (fun _ => false) = 0)
    (hrate : ∀ s, s ≠ (fun _ => false) → (rate s : ℝ) = -Real.log q0 * (P s).toReal / (1 - q0)) :
    (events rate).map firstOf = P := by
  classical
  let q : (β → Bool) → ℝ≥0 := fun s => if s = fun _ => false then 0 else (P s).toNNReal
  have q_zero : q (fun _ => false) = 0 := if_pos rfl
  have q_other : ∀ s, s ≠ (fun _ => false) → q s = (P s).toNNReal := fun s hs => if_neg hs
  have hsum : ∑ s, (q s : ℝ) = 1 - q0 := by
    have := sum_toReal P
    rw [← add_sum_erase univ _ (mem_univ fun _ => false), hq] at this
    rw [← add_sum_erase univ _ (mem_univ fun _ => false), q_zero, NNReal.coe_zero, zero_add, ← this, add_sub_cancel_left]
    exact sum_congr rfl fun s hs => by rw [q_other s (ne_of_mem_erase hs)]; rfl
  obtain ⟨hnone, hsome⟩ := exclusive_rates h0 h1 q hsum rate fun s => by
    by_cases hs : s = fun _ => false
    · rw [hs, hr0, q_zero]; simp
    · rw [hrate s hs, q_other s hs]; rfl
  ext s
  rw [show (events rate).map firstOf = ((events rate).map List.head?).map fun o i => firstFlip (fun s => s i) o from
    (PMF.map_comp List.head? (events rate) fun o (i : β) => firstFlip (fun s : β → Bool => s i) o).symm, PMF.map_apply]
  by_cases hs : s = fun _ => false
  · subst hs
    rw [tsum_eq_single none]
    · rw [if_pos (by rfl), hnone, ← hq, ENNReal.ofReal_toReal (P.apply_ne_top _)]
    · intro o ho
      obtain ⟨s, rfl⟩ := Option.ne_none_iff_exists'.1 ho
      split_ifs with h
      · have : s = fun _ => false := h.symm
        rw [hsome, this, q_zero]; rfl
      · rfl
  · rw [tsum_eq_single (some s)]
    · rw [if_pos (by rfl), hsome, q_other s hs, ENNReal.coe_toNNReal (P.apply_ne_top _)]
    · intro o ho
      refine if_neg fun h => ho ?_
      cases o with
      | none => exact absurd h hs
      | some s' => exact congrArg some h.symm

theorem conv_pure (P : PMF (β → Bool)) (c : β → Bool) : conv P (PMF.pure c) = P.map fun x i => x i ^^ c i := by
  rw [conv]; simp only [PMF.pure_map]; rfl

/-- **An exclusive channel** picks at most one of several faults. Let `Q` be the law of what it flips, and `always` one of the
possible sets, with the probability `q0`. If these outputs are always flipped, then the rest is the first event of a group, in
which the set `s` has the rate `-ln q0 / (1 - q0)` times the probability of `s ⊕ always`. (`compile.cpp` takes the empty set for
`always`, unless a fault is likelier than no fault. The latter keeps the rates small.) -/
theorem exclusive_channel [Fintype β] [DecidableEq β] (Q : PMF (β → Bool)) (always : β → Bool) {q0 : ℝ} (h0 : 0 < q0)
    (h1 : q0 < 1) (hq : (Q always).toReal = q0) (rate : (β → Bool) → ℝ≥0) (hr0 : rate (fun _ => false) = 0)
    (hrate : ∀ s, s ≠ (fun _ => false) → (rate s : ℝ) = -Real.log q0 * (Q fun i => s i ^^ always i).toReal / (1 - q0)) :
    conv ((events rate).map firstOf) (PMF.pure always) = Q := by
  have h : ∀ s, (Q.map fun x i => x i ^^ always i) s = Q fun i => s i ^^ always i := fun s => by
    rw [PMF.map_apply, tsum_eq_single fun i => s i ^^ always i]
    · simp
    · exact fun x hx => if_neg fun h => hx (by rw [h]; simp)
  rw [first_channel (Q.map fun x i => x i ^^ always i) h0 h1 (by rw [h]; simpa using hq) rate hr0
    fun s hs => by rw [h]; exact hrate s hs, conv_pure, PMF.map_comp]
  convert PMF.map_id Q using 2
  funext x i
  simp

/-- **A coin in a channel.** Let flipping the set `v` in addition not change the law `Q`. Then `v` is a coin in it. The rest `Q'`
is any law that gives every pair `s`, `s ⊕ v` the same probability as `Q`. -/
theorem coin_channel [Fintype β] [DecidableEq β] (Q Q' : PMF (β → Bool)) (v : β → Bool)
    (same : ∀ s, Q (fun i => s i ^^ v i) = Q s)
    (pairs : ∀ s, Q' s + Q' (fun i => s i ^^ v i) = Q s + Q (fun i => s i ^^ v i)) :
    conv Q' (coins fun _ : Unit => v) = Q := by
  have hv : Function.Involutive fun (s : β → Bool) i => s i ^^ v i := fun s => by simp
  have shift : ∀ F : (β → Bool) → ℝ, ∑ s : β → Bool, F (fun i => s i ^^ v i) = ∑ s, F s := Equiv.sum_comp hv.toPerm
  have twice : ∀ (P : PMF (β → Bool)) (a : β → Bool), chi a v = 1 →
      2 * char P a = ∑ s, ((P s).toReal + (P fun i => s i ^^ v i).toReal) * chi a s := fun P a ha => by
    simp only [add_mul, sum_add_distrib]
    rw [two_mul, char, ← shift fun s => (P fun i => s i ^^ v i).toReal * chi a s]
    simp [chi_xor, ha]
  refine char_injective fun a => ?_
  rw [char_conv, char_coins]
  rcases chi_or a v with ha | ha
  · rw [if_pos fun _ => ha, mul_one]
    refine mul_left_cancel₀ two_ne_zero ((twice Q' a ha).trans (Eq.trans ?_ (twice Q a ha).symm))
    refine sum_congr rfl fun s _ => ?_
    rw [← ENNReal.toReal_add (Q'.apply_ne_top _) (Q'.apply_ne_top _), pairs,
      ENNReal.toReal_add (Q.apply_ne_top _) (Q.apply_ne_top _)]
  · rw [if_neg fun h => by have := h (); rw [ha] at this; norm_num at this, mul_zero]
    have h := shift fun s => (Q s).toReal * chi a s
    simp only [same, chi_xor, ha, mul_neg, mul_one, sum_neg_distrib] at h
    rw [char]; linarith

/-! ### All channels -/

/-- The law of the set of faults that happen, if they come in independent channels: fault `f` is the basis error `(e f).2` of the
channel `(e f).1`, and channel `j` picks a set of its basis errors with law `P j`. (Every channel has the same number of basis
errors here. Faults that do nothing can fill it up.) -/
noncomputable def faultLaw [Fintype ι] {F : ℕ} (e : Fin F ≃ ι × κ) (P : ι → PMF (κ → Bool)) : PMF (Fin F → Bool) :=
  (indep P).map fun x f => x (e f).1 (e f).2

/-- The law of the outputs that channel `j` flips, if fault `f` flips the outputs `sym f`. -/
noncomputable def channelLaw [Fintype κ] {F : ℕ} (e : Fin F ≃ ι × κ) (P : ι → PMF (κ → Bool)) (sym : Fin F → β → Bool) (j : ι) :
    PMF (β → Bool) := (P j).map fun x i => xorAll fun k => x k && sym (e.symm (j, k)) i

/-- **What the compiler makes of independent channels**: a fault table `T`, and for each channel coins and a set of outputs that
are always flipped. The channels in `ι` have no group in `T`, and channel `g : Fin G` has the group number `g + 1`. -/
structure Compiled [Fintype ι] [Fintype κ] [Fintype ν] {C G D F : ℕ} (e : Fin F ≃ (ι ⊕ Fin G) × κ)
    (P : ι ⊕ Fin G → PMF (κ → Bool)) (sym : Fin F → Fin D → Bool) (T : FaultTable C G (Fin D))
    (rate : ι → (Fin D → Bool) → ℝ≥0) (coin : ι → ν → Fin D → Bool) (always : ι ⊕ Fin G → Fin D → Bool) : Prop where
  /-- A channel without a group flips the outputs as independent faults, one with the rate `rate j s` for every set `s`, coins,
  and constant flips do. (`product_channel`, `coin_channel`) -/
  plain : ∀ j, channelLaw e P sym (.inl j) =
    conv (conv (noise (fun s => flipLaw (rate j s)) fun s => s) (coins (coin j))) (PMF.pure (always (.inl j)))
  /-- Columns without a group that flip the same set are merged: their total rate is the sum over all channels. -/
  single : ∀ s, s ≠ (fun _ => false) → T.total 0 s = ∑ j, rate j s
  /-- Any other channel flips the first event of its group, and constant flips. (`exclusive_channel`) -/
  grouped : ∀ g : Fin G, channelLaw e P sym (.inr g) =
    conv ((events (T.total (g + 1))).map firstOf) (PMF.pure (always (.inr g)))

theorem chi_xorAll' [Fintype ι] [Fintype β] (a : β → Bool) (y : ι → β → Bool) :
    chi a (fun i => xorAll fun j => y j i) = ∏ j, chi a (y j) := by
  simp only [chi_eq_prod, Bool.and_comm (a _), sgn_xorAll_and]
  exact prod_comm

/-- The characters of the XOR of independent bit vectors. -/
theorem char_xorAll [Fintype ι] [Fintype β] [DecidableEq β] (Q : ι → PMF (β → Bool)) (a : β → Bool) :
    char ((indep Q).map fun y i => xorAll fun j => y j i) a = ∏ j, char (Q j) a := by
  classical
  rw [char, sum_map (indep Q) (fun y i => xorAll fun j => y j i) (chi a)]
  simp only [chi_xorAll', indep_apply, ENNReal.toReal_prod, ← prod_mul_distrib]
  have := (prod_univ_sum (fun _ : ι => (univ : Finset (β → Bool))) fun j z => (Q j z).toReal * chi a z).symm
  rwa [Fintype.piFinset_univ] at this

/-- **From independent channels to a fault table.** Then all faults together flip the outputs with the law of `T`, of all coins,
and of the XOR of all constant flips. -/
theorem channels_law [Fintype ι] [Fintype κ] [Fintype ν] {C G D F : ℕ} {e : Fin F ≃ (ι ⊕ Fin G) × κ}
    {P : ι ⊕ Fin G → PMF (κ → Bool)} {sym : Fin F → Fin D → Bool} {T : FaultTable C G (Fin D)}
    {rate : ι → (Fin D → Bool) → ℝ≥0} {coin : ι → ν → Fin D → Bool} {always : ι ⊕ Fin G → Fin D → Bool}
    (h : Compiled e P sym T rate coin always) : (faultLaw e P).map (fun x i => xorAll fun f => x f && sym f i) =
      conv T.law (conv (coins fun a : ι × ν => coin a.1 a.2) (PMF.pure fun i => xorAll fun j => always j i)) := by
  classical
  have hl : (faultLaw e P).map (fun x i => xorAll fun f => x f && sym f i) =
      (indep (channelLaw e P sym)).map fun y i => xorAll fun j => y j i := by
    rw [show channelLaw e P sym = fun j => (P j).map fun x i => xorAll fun k => x k && sym (e.symm (j, k)) i from rfl,
      ← indep_map P fun j x i => xorAll fun k => x k && sym (e.symm (j, k)) i, faultLaw, PMF.map_comp, PMF.map_comp]
    congr 1
    funext x i
    apply sgn_injective
    simp only [Function.comp_apply, sgn_xorAll]
    rw [← e.symm.prod_comp, Fintype.prod_prod_type]
    simp
  have hT : T.groupLaw =
      (indep fun g : Fin G => (events (T.total (g + 1))).map firstOf).map fun y i => xorAll fun g => y g i := by
    have h : ∀ g : Fin G, (events (T.total (g + 1))).map firstOf =
        (events (T.rateOf g.succ)).map fun l i => firstFlip (fun c => T.flips c i) l.head? := fun g => by
      rw [show T.total (g + 1) = fun s => ∑ c with T.flips c = s, T.rateOf g.succ c from
        funext fun s => (T.sum_rateOf g.succ s).symm, ← events_map, PMF.map_comp]
      congr 1
      funext l i
      simp only [Function.comp_apply, firstOf, List.head?_map, firstFlip_map]
    simp only [h]
    rw [FaultTable.groupLaw, ← indep_map (fun g : Fin G => events (T.rateOf g.succ)) fun _ => List.head?, PMF.map_comp,
      ← indep_map (fun g : Fin G => events (T.rateOf g.succ)) fun _ l i => firstFlip (fun c => T.flips c i) l.head?, PMF.map_comp]
    rfl
  have hc : ∀ a : Fin D → Bool, char (coins fun p : ι × ν => coin p.1 p.2) a = ∏ j, char (coins (coin j)) a := fun a => by
    simp only [coins, char_noise_eq_prod, Fintype.prod_prod_type]
  have hr : ∀ a : Fin D → Bool, ∑ c, (T.rateOf 0 c : ℝ) * (chi a (T.flips c) - 1) =
      ∑ j, ∑ s, (rate j s : ℝ) * (chi a s - 1) := fun a => by
    rw [sum_by_symptoms (T.rateOf 0) T.flips fun s => chi a s - 1, sum_comm]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : s = fun _ => false
    · rw [hs]; simp
    · rw [T.sum_rateOf 0 s, show T.total ((0 : Fin (G + 1)) : ℕ) s = T.total 0 s from rfl, h.single s hs, NNReal.coe_sum,
        sum_mul]
  refine char_injective fun a => ?_
  rw [hl, char_xorAll, Fintype.prod_sum_type, FaultTable.law, char_conv, char_conv, char_conv, hT, char_xorAll, char_noise, hr,
    Real.exp_sum, hc, char_pure, chi_xorAll', Fintype.prod_sum_type]
  simp only [h.plain, h.grouped, char_conv, char_noise, char_pure, prod_mul_distrib]
  ring

/-- **From a noisy circuit to its fault table**: `noisy_law` and `channels_law` together. The noise of the circuit `c` comes from
independent channels, and `T` is what the compiler makes of them. `coin` spans the same space as the gauge sets of the certificate
and the coins of the channels together (use `coins_span`), and `constant` is the XOR of the constant flips. Then the probability of
the outputs `y`, according to quantum mechanics, is the probability that the law in `faults.hpp` gives to the flips `y ⊕ o`, where
`o` is the reference sample. -/
theorem circuit_law [Fintype ι] [Fintype κ] [Fintype ν] {cert : Certificate} (h : check cert = none) {c : List Op}
    (hc : ideal c = circuitOf cert) {n : ℕ} (hn : ∀ op ∈ c, op.physical n) {o : ℕ → Bool} (ho : Possible n (ideal c) o)
    {C G K D : ℕ} {e : Fin (faults c) ≃ (ι ⊕ Fin G) × κ} {P : ι ⊕ Fin G → PMF (κ → Bool)} {T : FaultTable C G (Fin D)}
    {rate : ι → (Fin D → Bool) → ℝ≥0} {channelCoin : ι → ν → Fin D → Bool} {always : ι ⊕ Fin G → Fin D → Bool}
    (compiled : Compiled e P (fun f i => symptoms c f i) T rate channelCoin always) (coin : Fin K → Fin D → Bool)
    (span : coins coin = coins (Sum.elim (gaugeCoins cert D) fun a : ι × ν => channelCoin a.1 a.2))
    (constant : Fin D → Bool) (const : constant = fun i => xorAll fun j => always j i) (y : Fin D → Bool) :
    quantum n D c (faultLaw e P) y = (T.shot coin constant fun i => y i ^^ o i).toReal := by
  classical
  have hs : T.shot coin constant =
      (conv (conv T.law (conv (coins fun a : ι × ν => channelCoin a.1 a.2) (PMF.pure constant)))
        (conv (coins (gaugeCoins cert D)) (PMF.pure fun i : Fin D => o i))).map fun x (i : Fin D) => x i ^^ o i := by
    rw [← conv_pure]
    refine char_injective fun a => ?_
    have twice : chi a (fun i : Fin D => o i) * chi a (fun i : Fin D => o i) = 1 := by
      rcases chi_or a fun i : Fin D => o i with h | h <;> rw [h] <;> norm_num
    have both : char (coins coin) a =
        char (coins (gaugeCoins cert D)) a * char (coins fun a : ι × ν => channelCoin a.1 a.2) a := by
      rw [span]; simp only [coins, char_noise_eq_prod, Fintype.prod_sum_type, Sum.elim_inl, Sum.elim_inr]
    simp only [FaultTable.shot, char_conv, char_pure, both]
    linear_combination (-(char T.law a * char (coins (gaugeCoins cert D)) a *
      char (coins fun a : ι × ν => channelCoin a.1 a.2) a * chi a constant)) * twice
  rw [noisy_law h hc hn ho, channels_law compiled, ← const, hs, PMF.map_apply, tsum_eq_single y]
  · simp
  · exact fun x hx => if_neg fun h => hx (funext fun i => by simpa using (congrFun h i).symm)

end Channels

end ScalerProb
