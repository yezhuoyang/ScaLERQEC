import LerProof.SoundSymptoms
import LerProof.Product
import LerProof.Sums
/-!
# Circuits whose symptoms are independent

In a detector error model the mechanisms are independent.  In a circuit, the faults of one noisy operation exclude each
other, so its symptoms are not independent in general.  They are if each noisy operation has only one symptom and different
operations have different symptoms, as with `X_ERROR`, with a measurement that reports the wrong result, and with a memory
experiment in which every qubit is hit once before each round.

`Sweep.exact` gives the channels of the noisy operations.  If each of them flips one mark, and if there are as many marks
with faults as there are channels, the channels flip different marks (`apart_of_count`).  Such channels give a product law
(`Apart.product`), with the probabilities that the list of symptoms has.  The kernel only has to look at the circuit and
count (`lawOk`).

The result is `Independent C dets obs π`: the detectors and the observables of the circuit `C` have the law of independent
symptoms.  `Independent.ler_eq` says the same for the logical error rate of each decoder: it is the probability, under such
a product law, of the choices of symptoms on which the decoder errs.  (The equation with `ler M D` of `Spec` for the detector
error model with these symptoms as mechanisms is not stated.)
-/
namespace LerProof
open DecoderProof

/-- The detectors and observables that are flipped in the circuit `C` have the law of independent symptoms.  Symptom `i`
flips the detectors `dets[i]` and the observables `obs[i]`, and it occurs with probability `π i`. -/
def Independent (C : Circuit) (dets obs : List Nat) (π : Nat → Rat) : Prop :=
  ∃ E : (Choice → Rat) → Rat, Product E π ∧
    ∀ A : Nat → Nat → Prop, C.expect (fun s l => ind (A s l)) = E fun y => ind (A (pick dets y) (pick obs y))

/-- The logical error rate is the probability of the choices of symptoms on which the decoder errs. -/
theorem Independent.ler_eq {C : Circuit} {dets obs : List Nat} {π : Nat → Rat} (h : Independent C dets obs π) :
    ∃ E : (Choice → Rat) → Rat, Product E π ∧ ∀ D : Nat → Nat, C.ler D = E fun y => ind (D (pick dets y) ≠ pick obs y) :=
  have ⟨E, product, same⟩ := h
  ⟨E, product, fun D => (C.ler_expect D).trans (same fun s l => D s ≠ l)⟩

/-! ## Channels that flip one mark -/

/-- All options of the channel flip the mark `j`, or nothing. -/
def OneMark (c : Channel) (j : Nat) : Prop := ∀ a ∈ c, a.2 = none ∨ a.2 = some j

/-- Each channel flips one mark, and no channel after it flips the same mark. -/
inductive Apart : List Channel → Prop
  | nil : Apart []
  | cons {c : Channel} {cs : List Channel} (j : Nat) (one : OneMark c j) (free : load j cs = 0) (rest : Apart cs) :
      Apart (c :: cs)

private theorem zero_div (den : Nat) : ((0 : Nat) : Rat) / den = 0 := by
  rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul]

private theorem add_div (p q den : Nat) : ((p + q : Nat) : Rat) / den = (p : Rat) / den + (q : Rat) / den := by
  rw [Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]

/-- A channel with one mark flips it with the total probability of its options. -/
theorem oneEdge_one {c : Channel} {j : Nat} (h : OneMark c j) (den : Nat) (H : Choice →
    Rat) (y : Choice) (rest : Rat) :
    oneEdge den H y c rest = (share j c : Rat) / den * H (toggle y (some j)) + (rest - (share j c : Rat) / den) * H y := by
  induction c generalizing rest with
  | nil => rw [oneEdge, share, zero_div]; grind
  | cons a c ih =>
    rw [oneEdge, ih (fun b hb => h b (List.mem_cons_of_mem a hb)), share, add_div]
    rcases h a List.mem_cons_self with e | e
    · rw [e, if_neg nofun, zero_div, toggle]; grind
    · rw [e, if_pos rfl]; grind

/-- A channel with the mark `j` does not flip any other mark. -/
theorem share_other {c : Channel} {j i : Nat} (h : OneMark c j) (ne : i ≠ j) : share i c = 0 := by
  induction c with
  | nil => rfl
  | cons a c ih =>
    rw [share, ih fun b hb => h b (List.mem_cons_of_mem a hb), Nat.add_zero]
    rcases h a List.mem_cons_self with e | e <;> rw [e]
    · exact if_neg nofun
    · exact if_neg fun x => ne (Option.some.inj x).symm

/-! ## Linearity -/

private theorem oneEdge_add (den : Nat) (f g : Choice → Rat) (y : Choice) (c : Channel) (rest : Rat) :
    oneEdge den (fun y => f y + g y) y c rest = oneEdge den f y c rest + oneEdge den g y c rest := by
  induction c generalizing rest with
  | nil => simp only [oneEdge]; grind
  | cons a c ih => simp only [oneEdge, ih]; grind

private theorem oneEdge_mul (den : Nat) (k : Rat) (f : Choice → Rat) (y : Choice) (c : Channel) (rest : Rat) :
    oneEdge den (fun y => k * f y) y c rest = k * oneEdge den f y c rest := by
  induction c generalizing rest with
  | nil => simp only [oneEdge]; grind
  | cons a c ih => simp only [oneEdge, ih]; grind

theorem flipped_add (den : Nat) (cs : List Channel) (f g : Choice → Rat) (y : Choice) :
    flipped den (fun y => f y + g y) cs y = flipped den f cs y + flipped den g cs y := by
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => simp only [flipped, funext ih, oneEdge_add]

theorem flipped_mul (den : Nat) (cs : List Channel) (k : Rat) (f : Choice → Rat) (y : Choice) :
    flipped den (fun y => k * f y) cs y = k * flipped den f cs y := by
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => simp only [flipped, funext ih, oneEdge_mul]

private theorem flipped_one (den : Nat) (cs : List Channel) (y : Choice) : flipped den (fun _ => 1) cs y = 1 := by
  have one (y : Choice) (c : Channel) (rest : Rat) : oneEdge den (fun _ => 1) y c rest = rest := by
    induction c generalizing rest with
    | nil => rw [oneEdge, Rat.mul_one]
    | cons a c ih => rw [oneEdge, ih]; grind
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => rw [flipped, funext ih, one]

/-! ## Independence -/

/-- Toggling the mark `i` is putting the opposite value there. -/
private theorem toggle_self (y : Choice) (i : Nat) : toggle y (some i) = put y i (!y i) := rfl

private theorem toggle_put (y : Choice) (i : Nat) (b : Bool) (e : Option Nat) :
    toggle (put y i b) e = if e = some i then put y i (!b) else put (toggle y e) i b := by
  cases e with
  | none => rfl
  | some j =>
    by_cases eq : j = i
    · subst eq; rw [if_pos rfl]; funext k; by_cases k = j <;> simp_all [toggle, put]
    · rw [if_neg fun x => eq (Option.some.inj x)]; funext k; simp only [toggle, put]; grind

/-- A quantity that does not look at the mark `i` does not do so after a channel. -/
private theorem oneEdge_free {den : Nat} {i : Nat} {G : Choice → Rat} (hG : ∀ y b,
    G (put y i b) = G y) (y : Choice) (b : Bool)
    (c : Channel) (rest : Rat) : oneEdge den G (put y i b) c rest = oneEdge den G y c rest := by
  induction c generalizing rest with
  | nil => rw [oneEdge, oneEdge, hG]
  | cons a c ih =>
    have : G (toggle (put y i b) a.2) = G (toggle y a.2) := by
      rw [toggle_put]
      split
      · next e => rw [hG, e, toggle_self, hG]
      · rw [hG]
    rw [oneEdge, oneEdge, ih, this]

private theorem flipped_free {den : Nat} {i : Nat} {G : Choice → Rat} (hG : ∀ y b, G (put y i b) = G y) (cs : List Channel)
    (y : Choice) (b : Bool) : flipped den G cs (put y i b) = flipped den G cs y := by
  induction cs generalizing G y b with
  | nil => exact hG y b
  | cons c cs ih => exact oneEdge_free (fun y b => ih hG y b) y b c 1

/-- From any choice on, the mark `i` is toggled with the probability of its channel, independently of a quantity that does
not look at it. -/
private theorem Apart.indep {den : Nat} {cs : List Channel} (h : Apart cs) (i : Nat) {G : Choice → Rat}
    (hG : ∀ y b, G (put y i b) = G y) (y : Choice) :
    flipped den (fun y => if y i then G y else 0) cs y =
      (if y i then 1 - (load i cs : Rat) / den else (load i cs : Rat) / den) * flipped den G cs y := by
  induction h generalizing y with
  | nil => simp only [flipped, load, zero_div]; split <;> grind
  | @cons c cs j one free _ ih =>
    rw [flipped, flipped, funext ih, oneEdge_one one, oneEdge_one one, load, add_div]
    by_cases e : j = i
    · subst e
      have same : flipped den G cs (toggle y (some j)) = flipped den G cs y := by rw [toggle_self, flipped_free hG]
      have flip : toggle y (some j) j = !y j := by simp [toggle, put]
      rw [same, flip, free, zero_div]
      cases y j <;> simp <;> grind
    · have other : toggle y (some j) i = y i := by simp [toggle, put, Ne.symm e]
      rw [other, share_other one (Ne.symm e), zero_div]
      split <;> grind

/-- **Channels that flip different marks give a product law.**  The probability of a mark is the load of its channel. -/
theorem Apart.product {den : Nat} {cs : List Channel} (h : Apart cs) (proper : Exclusive den cs) :
    Product (fun F => flipped den F cs quiet) fun i => (load i cs : Rat) / den where
  mono hf := flipped_mono proper hf quiet
  add f g := flipped_add den cs f g quiet
  mul k f := flipped_mul den cs k f quiet
  one := flipped_one den cs quiet
  indep i G hG := by simpa [quiet] using h.indep (den := den) i hG quiet

/-! ## Counting marks -/

/-- A sum changes by at most `d` if one term changes by at most `d`. -/
private theorem tot_le_of_one {m j d : Nat} {f g : Nat → Nat} (other : ∀ i < m, i ≠ j → f i ≤ g i) (here : f j ≤ g j + d) :
    tot m f ≤ tot m g + d := by
  induction m with
  | zero => exact Nat.zero_le _
  | succ m ih =>
    simp only [tot]
    by_cases e : m = j
    · subst e
      have := tot_mono (m := m) (f := f) (g := g) fun i hi => other i (Nat.lt_succ_of_lt hi) (Nat.ne_of_lt hi)
      omega
    · have := ih fun i hi => other i (Nat.lt_succ_of_lt hi)
      have := other m (Nat.lt_succ_self m) e
      omega

/-- The number of marks below `m` that some channel flips with a positive probability. -/
def flippedMarks (m : Nat) (cs : List Channel) : Nat := tot m fun i => (decide (0 < load i cs)).toNat

private theorem flippedMarks_cons {c : Channel} {j : Nat} (one : OneMark c j) (m : Nat) (cs : List Channel) :
    flippedMarks m (c :: cs) ≤ flippedMarks m cs + (decide (load j cs = 0)).toNat := by
  refine tot_le_of_one (j := j) (fun i _ ne => ?_) ?_
  · rw [load, share_other one ne, Nat.zero_add]; exact Nat.le_refl _
  · by_cases z : load j cs = 0
    · have : (decide (0 < load j (c :: cs))).toNat ≤ 1 := Bool.toNat_le _
      simp only [z, decide_true, Bool.toNat_true]; omega
    · have pos : 0 < load j cs := Nat.pos_of_ne_zero z
      have : 0 < load j (c :: cs) := by rw [load]; omega
      simp [this, pos, z]

/-- **Different channels flip different marks**, if each channel flips one mark and there are as many marks with a positive
probability as there are channels. -/
theorem apart_of_count {m : Nat} {cs : List Channel} (one : ∀ c ∈ cs, ∃ j, OneMark c j)
    (count : cs.length ≤ flippedMarks m cs) : Apart cs := by
  have few : ∀ cs : List Channel, (∀ c ∈ cs, ∃ j, OneMark c j) → flippedMarks m cs ≤ cs.length := by
    intro cs one
    induction cs with
    | nil => exact Nat.le_of_eq (tot_zero m)
    | cons c cs ih =>
      obtain ⟨j, hj⟩ := one c List.mem_cons_self
      have := flippedMarks_cons hj m cs
      have := ih fun c hc => one c (List.mem_cons_of_mem _ hc)
      have : (decide (load j cs = 0)).toNat ≤ 1 := Bool.toNat_le _
      rw [List.length_cons]; omega
  induction cs with
  | nil => exact .nil
  | cons c cs ih =>
    have rest := fun c hc => one c (List.mem_cons_of_mem _ hc)
    obtain ⟨j, hj⟩ := one c List.mem_cons_self
    have step := flippedMarks_cons hj m cs
    have := few cs rest
    rw [List.length_cons] at count
    by_cases z : load j cs = 0
    · exact .cons j hj z (ih rest (by simp only [z, decide_true, Bool.toNat_true] at step; omega))
    · simp only [z, decide_false, Bool.toNat_false] at step; omega

/-! ## The test for the kernel -/

/-- A noisy operation with at most one fault, or another operation. -/
def Op.single : Op → Bool
  | .noise (_ :: _ :: _) => false
  | _ => true

/-- The number of noisy operations. -/
def noisy : List Op → Nat
  | [] => 0
  | .noise _ :: ops => noisy ops + 1
  | _ :: ops => noisy ops

/-- The number of symptoms with a positive probability. -/
def likely : Graph → Nat
  | [] => 0
  | g :: G => (if 0 < g.w then 1 else 0) + likely G

/-- **The test for the kernel**: each noisy operation has one fault, and there are as many symptoms as noisy operations.
Then each noisy operation flips its own symptom. -/
def lawOk (ops : List Op) (S : Graph) : Bool := ops.all Op.single && Nat.ble (noisy ops) (likely S)

namespace Sweep
variable {W : Sweep}

/-- The channel of an operation with at most one fault flips at most one mark. -/
private theorem one_of_single {names : List Nat} {v : Fault → Nat} {l : List Fault} {c : Channel} (h : Options names v l c)
    (single : Op.single (.noise l) = true) : ∃ j, OneMark c j := by
  cases h with
  | nil => exact ⟨0, nofun⟩
  | @cons a l e c _ rest =>
    cases rest with
    | nil =>
      cases e with
      | none => exact ⟨0, fun b hb => .inl (by simp_all)⟩
      | some j => exact ⟨j, fun b hb => .inr (by simp_all)⟩
    | cons => cases single

theorem booked_single {names : List Nat} {den : Nat} {ops : List Op} {cs : List Channel}
    (h : Booked W names den ops cs) (single : ops.all Op.single = true) :
    cs.length = LerProof.noisy ops ∧ ∀ c ∈ cs, ∃ j, OneMark c j := by
  induction h with
  | nil => exact ⟨rfl, nofun⟩
  | @gate op ops cs hop _ ih =>
    rw [List.all_cons, Bool.and_eq_true] at single
    obtain ⟨len, one⟩ := ih single.2
    refine ⟨?_, one⟩
    cases op <;> first | exact len | exact absurd rfl (hop _)
  | noise _ _ h _ _ ih =>
    rw [List.all_cons, Bool.and_eq_true] at single
    obtain ⟨len, one⟩ := ih single.2
    exact ⟨by rw [List.length_cons, len, LerProof.noisy], List.forall_mem_cons.2 ⟨one_of_single h single.1, one⟩⟩

private theorem likely_eq (S : Graph) : likely S = tot S.length fun i => (decide (0 < (S.map (·.w)).getD i 0)).toNat := by
  induction S with
  | nil => rfl
  | cons g S ih =>
    rw [List.length_cons, tot_first, likely, ih]
    congr 1
    by_cases h : 0 < g.w <;> simp [h]

/-- **The symptoms of the circuit are independent** if it passes the test.  Symptom `i` occurs with the probability
`priceOf G C.den i`, which is the number in the list of symptoms over the denominator of the circuit. -/
theorem independent {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C) (h₂ : W.Rows A m 0 G)
    (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) (ok : lawOk C.ops G = true) :
    Independent C (G.map (·.dets)) (G.map (·.obs)) (priceOf G C.den) := by
  obtain ⟨names, cs, pos, booked, -, -, loads, same⟩ := exact h₁ h₂ h₃ h₄
  rw [lawOk, Bool.and_eq_true, Nat.ble_eq] at ok
  obtain ⟨len, one⟩ := booked_single booked ok.1
  have count : cs.length ≤ flippedMarks G.length cs := by
    have e : (fun i => (decide (0 < load i cs)).toNat) = fun i => (decide (0 < (G.map (·.w)).getD i 0)).toNat :=
      funext fun i => by rw [loads i]
    rw [len, flippedMarks, e, ← likely_eq]; exact ok.2
  have product := (apart_of_count one count).product ⟨pos, booked.mass_le⟩
  have e : (fun i => (load i cs : Rat) / C.den) = priceOf G C.den := funext fun i => by rw [loads i]; rfl
  exact ⟨_, e ▸ product, fun E => same fun s l => ind (E s l)⟩

end Sweep
end LerProof
