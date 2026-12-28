import ScalerCore.FrameUniform

/-!
# The law of the sampler

The samplers never look at a quantum state. They take the outputs of one run of the ideal circuit, the *reference
sample*, XOR the sets that the random faults flip, and XOR every gauge set (a *coin* of the certificate) with
probability 1/2. Theorem `sampler_law` says that the outputs of the real circuit have exactly this distribution, if
the checker has accepted the certificate of the circuit.

What the faults do is `mean_faults`. The rest of the proof is about the ideal circuit. Its possible outputs differ by XORs of
gauge sets only (`possible_outputs`). And each of them is as likely as the others: inserting a gauge operator where it
stabilizes the state changes nothing (`weight_absorbed`), and by `mean_faults` it adds its gauge set to all outputs
(`weight_gauge`).
-/

namespace ScalerCore.Clifford

open Frame

/-! ### The gauge sets are symmetries of the ideal circuit -/

theorem branches_append (D : Nat) (c₁ c₂ : List Op) (p : Pos) (b : Branch) :
    branches D (c₁ ++ c₂) p b = (branches D c₁ p b).flatMap (branches D c₂ (after c₁ p)) := by
  induction c₁ generalizing p b with
  | nil => simp [branches, after]
  | cons op c ih =>
    simp only [List.cons_append, branches, List.flatMap_assoc]
    congr 1; funext b; exact ih ..

theorem weight_flatMap {n : Nat} {φ : (Nat → Bool) → (Nat → Bool) → Int} {l : List Branch} {F G : Branch → List Branch}
    (h : ∀ b ∈ l, weight n φ (F b) = weight n φ (G b)) : weight n φ (l.flatMap F) = weight n φ (l.flatMap G) := by
  induction l with
  | nil => rfl
  | cons b l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.flatMap_cons, List.flatMap_cons, weight_append, weight_append, h.1, ih h.2]

/-- An error that every branch at some point of the circuit absorbs has no influence on anything. -/
theorem weight_absorbed {n : Nat} (D : Nat) {c₁ c₂ : List Op} (h₂ : IsIdeal c₂) (hc : ∀ op ∈ c₂, op.physical n) {P : Product}
    (hP : (Op.error P).physical n) (p : Pos) (b₀ : Branch)
    (h : ∀ b ∈ branches D c₁ p b₀, Shifted n (ofProduct P) b b) (φ : (Nat → Bool) → (Nat → Bool) → Int) :
    weight n φ (branches D (c₁ ++ .error P :: c₂) p b₀) = weight n φ (branches D (c₁ ++ c₂) p b₀) := by
  rw [branches_append, branches_append]
  refine weight_flatMap fun b hb => ?_
  obtain ⟨b', hb', hs⟩ := fault_shifted D (op := .error P) rfl hP (after c₁ p) (h b hb)
  rw [branches, hb', List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [show step D (.error P) (after c₁ p) (ofProduct P) = 0 by simp [step]] at hs
  have := branches_shifted D hc (after c₁ p) hs
  rw [ideal_eq h₂, run_zero D h₂] at this
  simpa [Op.next] using weight_shifted (fun _ _ => ⟨rfl, rfl⟩) this φ

/-- The state `|0…0⟩` absorbs Z errors. -/
theorem zeros_fixed (n : Nat) {f : Frame} (hx : f.x = fun _ => false) (hr : f.recs = fun _ => false)
    (ho : f.out = fun _ => false) (b : Branch) (hb : b.state = zeros n) : Shifted n f b b := by
  refine ⟨by simp [hr], by simp [ho], 1, by decide, ?_⟩
  rw [hb]
  funext s
  simp only [scale, Frame.act, hx, Bool.xor_false, zeros]
  split
  · grind
  · rename_i h
    have : dot n f.z s = false := by
      rw [dot_congr (z' := f.z) (s' := fun _ => false), dot_zero]
      intro q hq
      have : s q = false := by simpa using fun hs => h (List.any_eq_true.2 ⟨q, List.mem_range.2 hq, hs⟩)
      rw [this]
    rw [this, sgn_false]; grind

/-- The branches at a place where `P` is a gauge operator absorb it. -/
theorem gauge_fixed {n : Nat} (D : Nat) {c c₁ c₂ : List Op} {P : Product} (hc : ∀ op ∈ c, op.physical n)
    (hg : Gauge c c₁ P c₂) (r o : Nat → Bool) : ∀ b ∈ branches D c₁ {} ⟨r, o, zeros n⟩, Shifted n (ofProduct P) b b := by
  intro b hb
  cases hg with
  | start q =>
    simp only [branches, List.mem_singleton] at hb
    subst hb
    exact zeros_fixed n (by funext r; simp [ofProduct, ofFactor]) (by funext r; simp) (by funext r; simp) _ rfl
  | behind c₁ op c₂ h =>
    rw [branches_append] at hb
    simp only [List.mem_flatMap, branches] at hb
    obtain ⟨b', -, b'', hb'', hb⟩ := hb
    simp only [List.mem_singleton] at hb
    subst hb
    have hop : op.physical n := hc op (by rw [h]; simp)
    cases op with
    | measure neg P =>
      simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb''
      rcases hb'' with rfl | rfl <;> exact measure_fixed _ _ _ hop.1 hop.2 _
    | reset a =>
      simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb''
      rcases hb'' with rfl | rfl <;> exact reset_fixed _ hop.1 hop.2 _
    | _ => exact shifted_self ..

theorem gauge_append {c c₁ c₂ : List Op} {P : Product} (h : Gauge c c₁ P c₂) : c = c₁ ++ c₂ := by
  cases h with
  | start q => rfl
  | behind c₁ op c₂ h => simpa using h

/-! ### All possible outputs differ by gauge sets -/

/-- The Z errors on the first `n` qubits. -/
def zErrors (n : Nat) : Frame → Prop := fun f =>
  f.x = (fun _ => false) ∧ f.recs = (fun _ => false) ∧ f.out = (fun _ => false) ∧ ∀ q, n ≤ q → f.z q = false

theorem known_start (n : Nat) (b : Branch) (hb : b.state = zeros n) : Known n (zErrors n) (zErrors n) b b := by
  have xor {f g : Frame} (hf : zErrors n f) (hg : zErrors n g) : zErrors n (f ^^^ g) := by
    obtain ⟨h₁, h₂, h₃, h₄⟩ := hf
    obtain ⟨g₁, g₂, g₃, g₄⟩ := hg
    refine ⟨?_, ?_, ?_, fun q hq => by simp [h₄ q hq, g₄ q hq]⟩ <;> funext i <;> simp [h₁, h₂, h₃, g₁, g₂, g₃]
  have below {f : Frame} (hf : zErrors n f) : f.Below n := fun q hq => ⟨by rw [hf.1], hf.2.2.2 q hq⟩
  refine ⟨⟨xor, below, fun hf => zeros_fixed n hf.1 hf.2.1 hf.2.2.1 b hb, ?_⟩, ⟨xor, below⟩, id,
    ⟨0, ⟨rfl, rfl, rfl, fun _ _ => rfl⟩, shifted_self n b⟩⟩
  intro f hf h
  have hx : f.x = fun _ => false := by
    funext q
    by_cases hq : q < n
    · have := h (ofZ q) ⟨rfl, rfl, rfl, fun r hr => by simp; omega⟩
      simpa [Frame.anti, ofZ, zero_def, dot_zero, dot_only hq] using this
    · exact (hf q (by omega)).1
  exact ⟨{ (0 : Frame) with z := f.z }, ⟨rfl, rfl, rfl, fun q hq => (hf q hq).2⟩, hx.symm, rfl⟩

/-- A set of output sets that is closed under XOR. -/
structure XorClosed (G : (Nat → Bool) → Prop) : Prop where
  zero : G fun _ => false
  xor : ∀ {s t}, G s → G t → G fun i => s i ^^ t i

/-- The outputs that the final group of frames can flip are the XORs of gauge sets. -/
theorem finalGroup_out {G : (Nat → Bool) → Prop} (hG : XorClosed G) (D : Nat) {c : List Op} (hi : IsIdeal c) (p : Pos)
    {T : Frame → Prop} (hT : ∀ f, T f → G (run D c p f).out)
    (hg : ∀ c₁ op c₂, c = c₁ ++ op :: c₂ → G (run D c₂ (after (c₁ ++ [op]) p) (ofProduct op.gauge)).out) :
    ∀ f, finalGroup D c p T f → G f.out := by
  induction c generalizing p T with
  | nil => exact hT
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at hi
    refine ih hi.2 _ ?_ fun c₁ op' c₂ h => hg (op :: c₁) op' c₂ (by rw [h]; rfl)
    rintro _ ⟨f, hf, e, rfl⟩
    rw [run_xor D hi.2, run_keep D hi.2]
    have h₁ := hT f hf
    have h₂ := hg [] op c rfl
    cases e
    · simpa [run] using h₁
    · exact hG.xor h₁ h₂

theorem run_zErrors {G : (Nat → Bool) → Prop} (hG : XorClosed G) {D : Nat} {c : List Op} (h : IsIdeal c) {n : Nat}
    (hq : ∀ q < n, G (run D c {} (ofZ q)).out) : ∀ f, zErrors n f → G (run D c {} f).out := by
  induction n with
  | zero =>
    intro f hf
    have : f = 0 := by
      apply Frame.ext
      · exact hf.1
      · funext q; exact hf.2.2.2 q (Nat.zero_le q)
      · exact hf.2.1
      · exact hf.2.2.1
    rw [this, run_zero D h]; exact hG.zero
  | succ n ih =>
    intro f hf
    have e : f = { f with z := put f.z n false } ^^^ keep (f.z n) (ofZ n) := by
      apply Frame.ext <;> funext q <;> simp [put]
      by_cases hq : q = n <;> simp [hq]
    rw [e, run_xor D h, run_keep D h]
    have h₁ := ih (fun q hq' => hq q (by omega)) { f with z := put f.z n false }
      ⟨hf.1, hf.2.1, hf.2.2.1, fun q hq' => by
        simp only [put]; split
        · rfl
        · exact hf.2.2.2 q (by omega)⟩
    have h₂ := hq n (by omega)
    cases f.z n
    · simpa using h₁
    · exact hG.xor h₁ h₂

/-- **What is random without noise.** The outputs of two courses of events that are both possible in an ideal circuit
differ by an XOR of gauge sets. -/
theorem possible_outputs {n : Nat} {c : List Op} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n)
    {G : (Nat → Bool) → Prop} (hG : XorClosed G)
    (hg : ∀ c₁ P c₂, Gauge c c₁ P c₂ → G (outputs (c₁ ++ .error P :: c₂))) {r o : Nat → Bool} {d' d : Branch}
    (hd' : d' ∈ branches (after c).dets c {} ⟨r, o, zeros n⟩) (hd : d ∈ branches (after c).dets c {} ⟨r, o, zeros n⟩)
    (h' : norm n d'.state ≠ 0) (h : norm n d.state ≠ 0) : G fun i => d'.out i ^^ d.out i := by
  have out {c₁ P c₂} (g : Gauge c c₁ P c₂) :
      outputs (c₁ ++ .error P :: c₂) = (run (after c).dets c₂ (after c₁) (ofProduct P)).out := by
    have hc := gauge_append g
    have h₁ : IsIdeal c₁ := fun op h => hi op (by rw [hc]; simp [h])
    rw [outputs, flips_one _ h₁, after_append, show after (.error P :: c₂) (after c₁) = after c₂ (after c₁) from rfl,
      ← after_append, ← hc]
  obtain ⟨f, hf, hs⟩ := known_all _ hi hc {} (known_start n _ rfl) hd' hd h' h
  have := finalGroup_out hG _ hi {} (run_zErrors hG hi fun q _ => by
      have := hg _ _ _ (.start q)
      rw [out (.start q)] at this
      simpa [ofProduct, ofFactor, after] using this)
    (fun c₁ op c₂ e => by
      have := hg _ _ _ (.behind c₁ op c₂ e)
      rwa [out (.behind c₁ op c₂ e)] at this) f hf
  have e : (fun i => d'.out i ^^ d.out i) = f.out := by
    funext i; simp only [hs.out]; cases d.out i <;> cases f.out i <;> rfl
  rwa [e]

/-! ### The law of the sampler -/

/-- The sum of `φ` over the outputs `o` XOR every one of the `2 ^ l.length` subsets of the list `l`. -/
def sumCoins : List (Nat → Bool) → ((Nat → Bool) → Int) → (Nat → Bool) → Int
  | [], φ, o => φ o
  | s :: l, φ, o => sumCoins l φ o + sumCoins l φ fun i => o i ^^ s i

/-- The XORs of subsets of `l`. -/
inductive CoinSpan (l : List (Nat → Bool)) : (Nat → Bool) → Prop
  | zero : CoinSpan l fun _ => false
  | add {s g} : s ∈ l → CoinSpan l g → CoinSpan l fun i => g i ^^ s i

theorem sumCoins_mem {l : List (Nat → Bool)} {s : Nat → Bool} (h : s ∈ l) (φ : (Nat → Bool) → Int) (o : Nat → Bool) :
    sumCoins l φ (fun i => o i ^^ s i) = sumCoins l φ o := by
  induction l generalizing o with
  | nil => simp at h
  | cons t l ih =>
    simp only [sumCoins]
    rcases List.mem_cons.1 h with rfl | h
    · simp only [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]; exact Int.add_comm ..
    · rw [ih h, ← ih h fun i => o i ^^ t i]
      simp only [Bool.xor_right_comm]

theorem sumCoins_span {l : List (Nat → Bool)} {g : Nat → Bool} (h : CoinSpan l g) (φ : (Nat → Bool) → Int) (o : Nat → Bool) :
    sumCoins l φ (fun i => o i ^^ g i) = sumCoins l φ o := by
  induction h with
  | zero => simp
  | add hs _ ih => simp only [← Bool.xor_assoc]; exact (sumCoins_mem hs φ _).trans ih

theorem sumCoins_shift (l : List (Nat → Bool)) (φ : (Nat → Bool) → Int) (o t : Nat → Bool) :
    sumCoins l (fun o => φ fun i => o i ^^ t i) o = sumCoins l φ fun i => o i ^^ t i := by
  induction l generalizing o with
  | nil => rfl
  | cons s l ih => simp only [sumCoins, ih, Bool.xor_right_comm]

theorem span_closed (l : List (Nat → Bool)) : XorClosed (CoinSpan l) where
  zero := .zero
  xor := by
    intro s t hs ht
    induction ht with
    | zero => simpa using hs
    | add h _ ih => simpa only [← Bool.xor_assoc] using CoinSpan.add h ih

/-- The outputs in the coin lines of a certificate. -/
def coinsOf (c : Certificate) : List (Nat → Bool) :=
  c.filterMap fun | .coin s => some fun i => decide (i ∈ s) | _ => none

theorem flips_fun {c : List Op} {s : List Nat} (h : Flips c s) : outputs c = fun i => decide (i ∈ s) := by
  funext i; exact Bool.eq_iff_iff.2 (by simpa using (h.2 i).symm)

/-- The mean of a function of the outputs in the ideal circuit does not change if a gauge set is added to them. -/
theorem weight_gauge {n : Nat} {c c₁ c₂ : List Op} {P : Product} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n)
    (hg : Gauge c c₁ P c₂) (hP : (Op.error P).physical n) (φ : (Nat → Bool) → Int) (r o : Nat → Bool) :
    let l := branches (after c).dets c {} ⟨r, o, zeros n⟩
    weight n (fun _ o => φ fun i => o i ^^ outputs (c₁ ++ .error P :: c₂) i) l = weight n (fun _ o => φ o) l := by
  have e := gauge_append hg
  have hi' : IsIdeal c₁ ∧ IsIdeal c₂ := by rw [e] at hi; exact ⟨fun op h => hi op (by simp [h]), fun op h => hi op (by simp [h])⟩
  have hc₂ : ∀ op ∈ c₂, op.physical n := fun op h => hc op (by rw [e]; simp [h])
  have hc' : ∀ op ∈ c₁ ++ .error P :: c₂, op.physical n := by
    intro op h
    simp only [List.mem_append, List.mem_cons] at h
    rcases h with h | rfl | h
    · exact hc op (by rw [e]; simp [h])
    · exact hP
    · exact hc₂ op h
  have h₁ := weight_absorbed (after c).dets hi'.2 hc₂ hP {} _ (gauge_fixed _ hc hg r o) fun _ o => φ o
  have h₂ := weight_shifted (run_below (after c).dets hc' {} fun _ _ => ⟨rfl, rfl⟩)
    (branches_shifted (after c).dets hc' {} (shifted_self n ⟨r, o, zeros n⟩)) fun _ o => φ o
  have id : ideal (c₁ ++ .error P :: c₂) = c := by
    rw [show ideal (c₁ ++ .error P :: c₂) = ideal c₁ ++ ideal c₂ by simp [ideal, Op.isFault], ideal_eq hi'.1,
      ideal_eq hi'.2, ← e]
  have d : (after (c₁ ++ .error P :: c₂)).dets = (after c).dets := by rw [← after_ideal, id]
  rw [id] at h₂
  rw [← e] at h₁
  simp only [outputs, flips, d]
  rw [← h₁, h₂]

/-- **Without noise the outputs are uniformly distributed** over the outputs of one possible course of events `d`, XOR all
subsets of the coins. The coins are any list of all gauge sets; empty ones may be left out. -/
theorem weight_uniform {n : Nat} {c : List Op} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n) {coins : List (Nat → Bool)}
    (h₁ : ∀ s ∈ coins, ∃ c₁ P c₂, Gauge c c₁ P c₂ ∧ (Op.error P).physical n ∧ s = outputs (c₁ ++ .error P :: c₂))
    (h₂ : ∀ c₁ P c₂, Gauge c c₁ P c₂ → outputs (c₁ ++ .error P :: c₂) = (fun _ => false) ∨
      outputs (c₁ ++ .error P :: c₂) ∈ coins) {r o₀ : Nat → Bool} {d : Branch}
    (hd : d ∈ branches (after c).dets c {} ⟨r, o₀, zeros n⟩) (h : norm n d.state ≠ 0) (φ : (Nat → Bool) → Int) :
    let l := branches (after c).dets c {} ⟨r, o₀, zeros n⟩
    2 ^ coins.length * weight n (fun _ o => φ o) l = sumCoins coins φ d.out * weight n (fun _ _ => 1) l := by
  intro l
  -- averaging over the coins changes nothing, because each of them is a symmetry
  have average (L : List (Nat → Bool)) (hL : ∀ s ∈ L, s ∈ coins) :
      weight n (fun _ o => sumCoins L φ o) l = 2 ^ L.length * weight n (fun _ o => φ o) l := by
    induction L with
    | nil => simp [sumCoins]
    | cons s L ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at hL
      obtain ⟨c₁, P, c₂, hg, hP, hs⟩ := h₁ s hL.1
      have add (l : List Branch) : weight n (fun _ o => sumCoins (s :: L) φ o) l =
          weight n (fun _ o => sumCoins L φ o) l + weight n (fun _ o => sumCoins L φ fun i => o i ^^ s i) l := by
        induction l with
        | nil => rfl
        | cons b l ih => simp only [weight, List.map_cons, List.sum_cons, sumCoins] at ih ⊢; rw [ih]; grind
      have sym := weight_gauge hi hc hg hP (sumCoins L φ) r o₀
      rw [← hs] at sym
      rw [add, sym, ih hL.2, List.length_cons, Int.pow_succ]
      grind
  rw [← average coins fun _ h => h]
  -- and the average is the same for all outputs that are possible
  have same : ∀ d' ∈ l, sumCoins coins φ d'.out * norm n d'.state = sumCoins coins φ d.out * norm n d'.state := by
    intro d' hd'
    by_cases h' : norm n d'.state = 0
    · rw [h', Int.mul_zero, Int.mul_zero]
    · have hG := possible_outputs hi hc (span_closed coins) (fun c₁ P c₂ g => by
        rcases h₂ c₁ P c₂ g with e | e
        · rw [e]; exact .zero
        · simpa using CoinSpan.add e .zero) hd' hd h' h
      have := sumCoins_span hG φ d.out
      rw [← this]
      congr 2
      funext i
      cases d.out i <;> cases d'.out i <;> rfl
  clear_value l
  have (l : List Branch) (same : ∀ d' ∈ l, sumCoins coins φ d'.out * norm n d'.state = sumCoins coins φ d.out * norm n d'.state) :
      weight n (fun _ o => sumCoins coins φ o) l = sumCoins coins φ d.out * weight n (fun _ _ => 1) l := by
    induction l with
    | nil => simp [weight]
    | cons b l ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at same
      have ih := ih same.2
      simp only [weight, List.map_cons, List.sum_cons] at ih ⊢
      rw [same.1, ih]; grind
  exact this l same

/-! ### The law of the sampler for a checked certificate -/

/-- An error on a qubit that the circuit does not use does nothing. -/
theorem run_outside {n : Nat} (D : Nat) {c : List Op} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n) {q : Nat} (hq : n ≤ q)
    (p : Pos) : run D c p (ofZ q) = ofZ q := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at hi hc
    have anti {P : Product} (h : ∀ a ∈ P, a.qubit < n) : P.anti (ofZ q) = false := by
      induction P with
      | nil => rfl
      | cons a P ih =>
        simp only [List.mem_cons, forall_eq_or_imp] at h
        have ih := ih h.2
        simp only [Product.anti, List.foldr_cons] at ih ⊢
        rw [ih]; simp [show a.qubit ≠ q by omega]
    have h : step D op p (ofZ q) = ofZ q := by
      have hop := hc.1
      cases op with
      | gate1 g a => rw [(step_gate1 D g a q p).2, if_neg (by have := hop.2.2; omega)]
      | gate2 g a b =>
        rw [(step_gate2 D g hop.2.2.1 q p).2, if_neg (by have := hop.2.2.2.2; omega), if_neg (by have := hop.2.2.2.1; omega)]
      | reset a => rw [(step_reset D a q p).2, if_neg (by have := hop.2; omega)]
      | spp _ P => simp [step, anti hop.2]
      | measure _ P => simp [step, anti hop.2]
      | detector ks => rw [step, (lookback_ofX p.recs q ks).2]; simp
      | observable j ks P => rw [step, (lookback_ofX p.recs q ks).2, show P = [] from hop]; simp [Product.anti]
      | feedback k P => simp [step]
      | pad v => rfl
      | _ => simp [Op.isFault] at hi
    rw [run, h, ih hi.2 hc.2]

theorem gauge_physical {n : Nat} {op : Op} (h : op.physical n) : (Op.error op.gauge).physical n := by
  cases op with
  | measure neg P => exact h
  | reset a => exact ⟨by simp [Op.gauge, Product.distinct], by simpa [Op.gauge] using h.2⟩
  | _ => exact ⟨rfl, by simp [Op.gauge]⟩

theorem norm_zeros (n : Nat) : norm n (zeros n) = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [← ih]
    simp only [norm, sumStates]
    congr 1
    funext s
    have h₀ : zeros (n + 1) (put s n false) = zeros n s := by
      have : (List.range n).any (put s n false) = (List.range n).any s := by
        rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
        refine exists_congr fun q => and_congr_right fun hq => ?_
        rw [put_other s (by have := List.mem_range.1 hq; omega)]
      simp [zeros, List.range_succ, this]
    have h₁ : zeros (n + 1) (put s n true) = 0 := by simp [zeros, List.range_succ]
    rw [h₀, h₁]
    exact Int.add_zero _

theorem table_scale : ∀ g ∈ table, g.scale ≠ 0 := by decide

/-- Something happens. -/
theorem total_ne_zero {n : Nat} (D : Nat) {c : List Op} (hc : ∀ op ∈ c, op.physical n) (r o : Nat → Bool) :
    weight n (fun _ _ => 1) (branches D c {} ⟨r, o, zeros n⟩) ≠ 0 := by
  rw [weight_total D hc, norm_zeros, Int.mul_one]
  induction c with
  | nil => simp
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    rw [List.map_cons, List.foldr_cons]
    refine Int.mul_ne_zero ?_ (ih hc.2)
    have hop := hc.1
    cases op with
    | gate1 g q => exact Int.ofNat_ne_zero.2 (table_scale g hop.1)
    | gate2 g a b => exact Int.ofNat_ne_zero.2 (table_scale g hop.1)
    | _ => simp [Op.factor]

/-- `o` is a possible output of the circuit `c` when its `n` qubits start in the state `|0…0⟩`. -/
def Possible (n : Nat) (c : List Op) (o : Nat → Bool) : Prop :=
  ∃ b ∈ branches (after c).dets c {} ⟨fun _ => false, fun _ => false, zeros n⟩, b.out = o ∧ norm n b.state ≠ 0

theorem exists_possible {n : Nat} {c : List Op} (hc : ∀ op ∈ c, op.physical n) : ∃ o, Possible n c o := by
  have h := total_ne_zero (after c).dets hc (fun _ => false) (fun _ => false)
  simp only [Possible]
  generalize branches (after c).dets c {} ⟨fun _ => false, fun _ => false, zeros n⟩ = l at h ⊢
  refine Classical.byContradiction fun no => h ?_
  have all : ∀ b ∈ l, norm n b.state = 0 := fun b hb => Classical.byContradiction fun hn => no ⟨_, b, hb, rfl, hn⟩
  clear h no
  induction l with
  | nil => rfl
  | cons b l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at all
    have := ih all.2
    simp only [weight, List.map_cons, List.sum_cons, all.1] at this ⊢
    rw [this]; rfl

theorem ratio {k : Nat} {w s t : Int} (h : 2 ^ k * w = s * t) (ht : t ≠ 0) : (w : Rat) / t = s / 2 ^ k := by
  have h₁ : (2 : Rat) ^ k * w = s * t := by exact_mod_cast h
  have h₂ : (t : Rat) ≠ 0 := by exact_mod_cast ht
  have h₃ : (2 : Rat) ^ k ≠ 0 := by
    have : 2 ^ k ≠ 0 := Nat.ne_of_gt (Nat.two_pow_pos k)
    exact_mod_cast this
  grind

/-- **The law of the sampler.** Let the checker accept a certificate, and put any faults into its circuit; call the result
`c`. Let its `n` qubits start in the state `|0…0⟩`, and let `o` be outputs that are possible without faults (the reference
sample). Then quantum mechanics gives the outputs of `c` the distribution of

    o ⊕ (what the faults flip in the frame simulation) ⊕ (every coin of the certificate with probability 1/2),

that is, the expectation value of every function `φ` of the outputs is its average over all subsets of the coins. What the faults
flip is the XOR of sets in the certificate, by `check_sound`, `flips_alone` and `flips_product`. -/
theorem sampler_law {cert : Certificate} (h : check cert = none) {c : List Op} (hc : ideal c = circuitOf cert) {n : Nat}
    (hn : ∀ op ∈ c, op.physical n) {o : Nat → Bool} (ho : Possible n (ideal c) o) (φ : (Nat → Bool) → Int) :
    mean n c (zeros n) (fun _ o' => φ o') =
      sumCoins (coinsOf cert) φ (fun i => o i ^^ outputs c i) / 2 ^ (coinsOf cert).length := by
  have right := check_sound h
  have hi := (wellFormed_ideal right.wellFormed).1
  have hn' : ∀ op ∈ circuitOf cert, op.physical n := fun op h => by
    rw [← hc] at h; exact hn op (List.mem_filter.1 h).1
  rw [mean_faults hn, hc]
  rw [hc] at ho
  obtain ⟨d, hd, rfl, h₀⟩ := ho
  have law := weight_uniform hi hn' (coins := coinsOf cert) ?_ ?_ hd h₀ fun o => φ fun i => o i ^^ outputs c i
  · rw [sumCoins_shift] at law
    exact ratio law (total_ne_zero (after (circuitOf cert)).dets hn' (fun _ => false) (fun _ => false))
  · intro s hs
    simp only [coinsOf, List.mem_filterMap] at hs
    obtain ⟨l, hl, hs⟩ := hs
    cases l <;> simp at hs
    rename_i t
    obtain ⟨ht, c₁, P, c₂, hg, hf⟩ := right.coin t hl
    refine ⟨c₁, P, c₂, hg, ?_, by rw [flips_fun hf, hs]⟩
    cases hg with
    | start q =>
      by_cases hq : q < n
      · exact ⟨by simp [Product.distinct], by simpa using hq⟩
      · -- this coin would be empty
        exfalso
        have out : outputs ([] ++ .error [⟨q, false, true⟩] :: circuitOf cert) = fun _ => false := by
          rw [outputs, flips_one _ (by simp [IsIdeal])]
          have : ofProduct [⟨q, false, true⟩] = ofZ q := by simp [ofProduct, ofFactor]
          rw [this, run_outside _ hi hn' (Nat.le_of_not_lt hq)]; rfl
        rw [flips_fun hf] at out
        cases t with
        | nil => exact ht rfl
        | cons a t => simpa using congrFun out a
    | behind c₁ op c₂ e => exact gauge_physical (hn' op (by rw [e]; simp))
  · intro c₁ P c₂ hg
    rcases right.coins c₁ P c₂ hg with hf | ⟨s, hs, hf⟩
    · left; rw [flips_fun hf]; funext i; simp
    · right
      rw [flips_fun hf, coinsOf, List.mem_filterMap]
      exact ⟨_, hs, rfl⟩

end ScalerCore.Clifford
