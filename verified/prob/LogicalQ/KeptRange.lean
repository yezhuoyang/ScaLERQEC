import LogicalQ.SpectrumEvents
import LogicalQ.CurveUnits
import LogicalQ.RangeLines
import LogicalQ.StepsKeptNear
/-!
# The shots that are kept, with a decoder for the rest, for every p

An experiment throws a shot away if one of the first bits of `d` is 1, and a decoder answers the few bits that are left.  `d₀` are the first bits of `d`, and `near(s, p′)` are the sets of edges with
`∂C = s` that are close to a lightest one, with the weights for `p′`:

    ∀ s with s₀ = 0, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s)
    ℙ[ ∂T₀ = 0 ] = P₀·Σ Nₖ·pᵏ          ℙ[ ∂T₀ = 0, L(T) ≠ a(∂T) ] = P₀·Σ Aₖ·pᵏ          0 ≤ Aₖ ≤ Nₖ
    ──────────────────────────────────────────────────────────────────────────────
    P₀(p)·k(p) ≤ ℙ[ d₀ = 0 ] ≤ P₀(p)·K(p),    f(p)/K(p) ≤ ℙ[ c ≠ L | d₀ = 0 ] ≤ F(p)/k(p)

* **What a decoder answers** in the few cases that are left does not depend on `p`, or on the `p′` that it was made for.  The kernel shows this once (`H_kept_range_known`), and then no decoder is needed.
* **Both sums** are about the bits that errors flip: `SpectrumEvents` has the first numbers of an event about the last bits, for every `p`.
* If two answers are possible for some `s`, there are two events: `no` are the patterns `(s, l)` for which no decoder answers `l`, and `yes` those for which one does not.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Finset
open DecoderProof (Graph)
variable {n : ℕ}

/-! ## The answers that are sure -/
namespace Digits
open LerProof hiding Fault Circuit
open Syndromes hiding Kind

/-- **The check of the kernel**: the answer is sure for all patterns in `must`.  One place flips each of them once, so none of them is among those without a sure answer. -/
noncomputable def settled (w b κ : ℕ) (sel : List ℕ) (G : Graph) (l : List (ℕ × ℕ)) (must lo hi : List ℕ) : Bool :=
  (decide (G.length = l.length) && decide ((l.map (·.2)).sum < 2 ^ b) && decide (l.length * 2 ^ b + 2 ^ b ≤ far) && Nat.blt (must.length + 1) (2 ^ w - 1) && Nat.beq (hi.getD 1 1) 0) &&!
    settleRows [(0, must.map (·, 1))] fun T => sums w b κ 1 sel (refined G (l.map fun a => 2 ^ b + a.2)) (refined G (l.map (·.1))) T lo hi

open Polynomial in
theorem count_one (must : List ℕ) (v : ℕ) : count [(0, must.map (·, 1))] 1 v = must.countP (· = v) := by
  rw [count_cons, show count [] 1 v = 0 by simp [count, rowsAt, Noise.weight, coeff_one, apply_ite (fun p : ℕ[X] => p.coeff 1)], Nat.zero_add, brought_sum']
  have start (u : ℕ) : before [] 1 u = if u = 0 then 1 else 0 := by simp [before, count, rowsAt, Noise.weight, apply_ite (fun p : ℕ[X] => p.coeff 0)]
  rw [show kindOf (0, must.map (·, 1)) = must.map fun a => (1, a) by simp [kindOf]]
  simp only [List.map_map, Function.comp_def, one_mul, start]
  induction must with
  | nil => rfl
  | cons a must ih =>
    rw [List.map_cons, List.sum_cons, ih, List.countP_cons, Nat.add_comm]
    refine congrArg _ ?_
    by_cases h : a = v
    · simp [h]
    · rw [if_neg (by simpa [both_same] using fun e : v = a => h e.symm), if_neg (by simpa using h)]

theorem settled_right {w b κ K : ℕ} {sel : List ℕ} {G : Graph} {l : List (ℕ × ℕ)} {must lo hi : List ℕ} (ok : settled w b κ sel G l must lo hi = true) :
    ∃ S : ℕ → Prop, Means G sel l K κ S ∧ ∀ v ∈ must, v < 2 ^ (sel.length + 1) → S v := by
  obtain ⟨fine, ok⟩ := if_true'.1 ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, Nat.beq_eq] at fine
  obtain ⟨⟨⟨⟨length, few⟩, light⟩, room⟩, none⟩ := fine
  rw [settleRows_eq] at ok
  obtain ⟨S, dec, means, -, high⟩ := sums_sound (K := K) (m := must.length) length few light (fun r hr => by obtain rfl := List.mem_singleton.1 hr; simp [Function.comp_def])
    (fun k hk => by rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;> simp <;> omega) ok
  refine ⟨S, means, fun v hv lt => ?_⟩
  by_contra no
  rw [high] at none
  have none : (polyOf [(0, must.map (·, 1))] ((range (2 ^ (sel.length + 1))).filter fun v => ¬ S v)).coeff 1 = 0 := none
  rw [polyOf, Polynomial.finset_sum_coeff] at none
  have := (Finset.sum_eq_zero_iff.1 none) v (mem_filter.2 ⟨mem_range.2 lt, no⟩)
  have := (count_one must v).symm.trans this
  exact absurd (List.countP_eq_zero.1 this v hv) (by simp)
end Digits

/-! ## The lines of the derivation -/

/-- The number of a pattern: the bits of `s` from `first` on, and then the value `l` -/
def pattern (first D s l : ℕ) : ℕ := s / 2 ^ first + 2 ^ (D - first) * l

/-- What a line of the derivation says. -/
inductive KeptRangeFact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `for one p′, ∀ s with s₀ = 0: { s = d } D { c = L(C) for a C ∈ near(s, p′) }`: these are the decoders `D`. -/
  | takes
  /-- The decoder that the assertion names is one of them. -/
  | own
  /-- `∀ s with s₀ = 0, ∀ p′, ∀ C ∈ near(s, p′): L(C) ≠ l` for the patterns `(s, l)` in `no`, and `L(C) = l` for those that are not in `yes` -/
  | known (no yes : ℕ)
  /-- `ℙ[ ∂T₀ = 0 ] = P₀·Σ Nₖ·(p/L)ᵏ` and `ℙ[ ∂T₀ = 0, (∂T, L(T)) ∈ J ] = P₀·Σ Aₖ·(p/L)ᵏ` with `Aₖ ≤ Nₖ`, and these are the first numbers. -/
  | numbers (J : ℕ) (T A : List ℕ)
  /-- `ℙ[ ∂T₀ = 0 ] ≤ q` at the largest p -/
  | top (q : Rate)
  /-- `ℙ[ ∂T₀ = 0 ] ⋈ q` -/
  | often (s : Sign) (q : Rate)
  /-- `ℙ[ (∂T, L(T)) ∈ J | ∂T₀ = 0 ] ⋈ q` -/
  | given (J : ℕ) (s : Sign) (q : Rate)
  /-- `ℙ[ E | ∂T₀ = 0 ] ⋈ q` -/
  | bound (s : Sign) (q : Rate)

/-- `ℙ[ ∂T₀ = 0, (∂T, L(T)) ∈ J ]`, where the patterns have `r` bits -/
noncomputable def Curved.picks (c : Curved) (first r J : ℕ) (p : ℝ) : ℝ := ℙ (c.shares.map (times (p / c.L))) fun T => picked first r J T.flips = true
/-- `ℙ[ ∂T₀ = 0, E ]` with this decoder -/
noncomputable def Curved.fails (c : Curved) (A : Asked) (first : ℕ) (decoder : ℕ → Option ℕ) (p : ℝ) : ℝ :=
  ℙ (c.shares.map (times (p / c.L))) fun T => A.reads (fun d a => A.at a (decoder d) && decide (d % 2 ^ first = 0)) T.flips = true

section
variable (e : Experiment n) (f : Found) (S : Priced) (c : Curved) (like : List (List Rate)) (first : ℕ)

/-- **What `D` is**, for one `p′`, in the shots that count -/
def Priced.TakesKept (T : List Fault) (decoder : ℕ → Option ℕ) : Prop := ∃ V', e.MadeFor like V' ∧ ∀ s < 2 ^ f.asked.bits.length, s % 2 ^ first = 0 →
  ∃ C, S.Near e V' T s C ∧ decoder s = Option.some (S.weighs.graph.observables C)
/-- A decoder that answers as one of the class in the shots that count -/
def Priced.KeptFor (T : List Fault) (decoder : ℕ → Option ℕ) : Prop := ∃ one, e.CloseFor like S.weighs S.δ T f.asked.bits.length one ∧ ∀ s, s % 2 ^ first = 0 → decoder s = one s

def KeptRangeFact.Holds (V : Values) : KeptRangeFact → Prop
  | flow => Fact.flow.Holds e f V
  | takes => ∀ T, S.Table f T → ∀ decoder, S.KeptFor e f like first T decoder → S.TakesKept e f like first T decoder
  | own => RangeFact.own.Holds e f S like V
  | known no yes => ∀ T, S.Table f T → ∀ s < 2 ^ f.asked.bits.length, s % 2 ^ first = 0 → ∀ V', e.MadeFor like V' → ∀ C, S.Near e V' T s C → ∀ l < 2,
      (no.testBit (pattern first f.asked.bits.length s l) = true → S.weighs.graph.observables C ≠ l) ∧ (yes.testBit (pattern first f.asked.bits.length s l) = false → S.weighs.graph.observables C = l)
  | numbers J T A => ∃ N M : ℕ → ℕ, (∀ k < T.length, N k = T.getD k 0) ∧ (∀ k < T.length, M k = A.getD k 0) ∧ T.length = A.length ∧ (∀ k, M k ≤ N k) ∧
      Curve (fun x => c.zeros first (c.L * x)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ)) ∧
      Curve (fun x => c.picks first (f.asked.bits.length + 1 - first) J (c.L * x)) (noErrors c.units) id (fun k => M k) (1 / (c.L * c.P : ℕ))
  | top q => c.zeros first (1 / c.P) ≤ q.at V
  | often s q => s.Holds (c.zeros first (V.number c.x)) (q.at V)
  | given J s q => 0 < c.zeros first (V.number c.x) ∧ s.Holds (c.picks first (f.asked.bits.length + 1 - first) J (V.number c.x) / c.zeros first (V.number c.x)) (q.at V)
  | bound s q => ∀ T, S.Table f T → ∀ decoder, S.KeptFor e f like first T decoder →
      0 < c.zeros first (V.number c.x) ∧ s.Holds (c.fails f.asked first decoder (V.number c.x) / c.zeros first (V.number c.x)) (q.at V)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Priced} {c : Curved} {like : List (List Rate)} {first : ℕ} {V : Values}

/-- **What `D` is**: the text says it, for each `d` that counts. -/
theorem H_kept_range_class : KeptRangeFact.takes.Holds e f S c like first V := fun _ _ _ ⟨_, ⟨V', made, near⟩, as_one⟩ => ⟨V', made, fun s hs zero => by
  obtain ⟨C, flips, answer, least⟩ := near s hs
  exact ⟨C, ⟨flips, least⟩, (as_one s zero).trans answer⟩⟩

/-- **The decoder of the text**, from a line about the `p′` that it was made for -/
theorem H_kept_range_own (V' : Values) (made : e.MadeFor like V') (own : NearFact.own.Holds e f S V') : KeptRangeFact.own.Holds e f S c like first V := H_range_own (V := V) V' made own

/-- The patterns that need a sure answer: for each `s` with `s₀ = 0` and each value `l`, as the decoder sees them -/
noncomputable def mustOf (sel : List ℕ) (first D no yes : ℕ) : List ℕ := (List.range (2 ^ (D - first))).flatMap fun w => [0, 1].flatMap fun l =>
  (bif no.testBit (w + 2 ^ (D - first) * l) then [LerProof.Syndromes.look sel (w * 2 ^ first) (l ^^^ 1)] else []) ++ bif yes.testBit (w + 2 ^ (D - first) * l) then [] else [LerProof.Syndromes.look sel (w * 2 ^ first) l]

/-- **By the kernel**, for every `p′` at once: what every decoder of the class answers in the shots that count -/
theorem H_kept_range_known {w b κ K D no yes : ℕ} {sel : List ℕ} {l : List (ℕ × ℕ)} {Q : Shares} {lo hi : List ℕ} {x : String}
    (ok : Digits.settled w b κ sel S.weighs.graph l (mustOf sel first D no yes) lo hi = true) (bits : f.asked.bits.length = D) (less : first ≤ D)
    (fitted : S.weighs.fits S.den D S.shares Q = true) (ranged : Weighs.ranged S.den Q K l = true) (unit : S.den * S.α = S.L * S.β) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true)
    (hα : 0 < S.α) (room : ∀ V', e.MadeFor like V' → K * S.δ.at (e.noise.values V') ≤ κ) (made : ∀ V', e.MadeFor like V' → S.Value e V' (V'.number x) ∧ 0 < V'.number x) :
    (KeptRangeFact.known no yes).Holds e f S c like first V := by
  subst bits
  intro T is s hs zero V' hV' C near l' hl
  obtain ⟨S', means, all⟩ := Digits.settled_right (K := K) ok
  obtain ⟨value, pos⟩ := made V' hV'
  obtain ⟨μ, μ0, between⟩ := Weighs.ranged_right fitted is unit hα ranged value.value pos value.high
  have sure (o : ℕ) (ho : o < 2) (hS : S' (LerProof.Syndromes.look sel s o)) : S.weighs.graph.observables C = o :=
    means _ μ _ μ0 between (room V' hV') s o ho hS C near.1 (observables_small small C) near.2
  have back : s / 2 ^ first * 2 ^ first = s := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero zero)
  have small : s / 2 ^ first < 2 ^ (f.asked.bits.length - first) := Nat.div_lt_of_lt_mul (by rwa [← pow_add, Nat.add_sub_cancel' less])
  have inside (v : ℕ) (h : v ∈ (bif no.testBit (pattern first f.asked.bits.length s l') then [LerProof.Syndromes.look sel s (l' ^^^ 1)] else []) ++
      bif yes.testBit (pattern first f.asked.bits.length s l') then [] else [LerProof.Syndromes.look sel s l']) : v ∈ mustOf sel first f.asked.bits.length no yes :=
    List.mem_flatMap.2 ⟨_, List.mem_range.2 small, List.mem_flatMap.2 ⟨l', by rcases (by omega : l' = 0 ∨ l' = 1) with rfl | rfl <;> simp, by rw [back]; exact h⟩⟩
  constructor
  · intro on
    have other : l' ^^^ 1 < 2 := Nat.xor_lt_two_pow (n := 1) hl (by norm_num)
    rw [sure _ other (all _ (inside _ (by rw [on]; exact List.mem_append_left _ (List.mem_singleton.2 rfl))) (LerProof.Syndromes.look_lt ..))]
    rcases (by omega : l' = 0 ∨ l' = 1) with rfl | rfl <;> decide
  · intro off
    exact sure _ hl (all _ (inside _ (by rw [off]; exact List.mem_append_right _ (List.mem_singleton.2 rfl))) (LerProof.Syndromes.look_lt ..))

/-! ### The numbers -/

theorem later_mono (κ : ℕ) {g h : ℕ → ℕ} (le : ∀ k, g k ≤ h k) : ∀ k, later κ g k ≤ later κ h k
  | 0 => le_rfl
  | k + 1 => Nat.add_le_add (Nat.mul_le_mul_left _ (later_mono κ le k)) (le k)
/-- An event that says more has fewer ways. -/
theorem counts_mono {E E' : ℕ → Bool} (h : ∀ v, E v = true → E' v = true) (κ : List (ℕ × ℕ) → ℕ) : ∀ (W : Shares) (v k : ℕ), counts E κ W v k ≤ counts E' κ W v k
  | [], v, k => by
    unfold counts
    by_cases a : k = 0 ∧ E v = true
    · rw [if_pos a, if_pos ⟨a.1, h v a.2⟩]
    · rw [if_neg a]; exact Nat.zero_le _
  | c :: W, v, k => by
    unfold counts
    refine Nat.add_le_add (counts_mono h κ W v k) (later_mono _ (fun j => Nat.add_le_add (Nat.mul_le_mul_left _ (counts_mono h κ W v j)) ?_) k)
    exact List.sum_le_sum fun a _ => Nat.mul_le_mul_left _ (counts_mono h κ W _ j)

theorem Curved.picks_eq {N r J : ℕ} (low : ∀ r ∈ c.shares, ∀ a ∈ r, a.1 < 2 ^ N) (p : ℝ) : c.picks first r J p = likely (picked first r J) (p / c.L) c.shares 0 := (likely_eq low _ _).symm

/-- **H-numbers**: two lists that the kernel has read as digits, one for `d₀` alone, and one for the patterns in `J`, too -/
theorem H_kept_numbers {m α β X b J r : ℕ} {kinds : List (ℕ × ℕ)} {T T' A : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (all : ∀ k < T.length, counts (quiet first) (kindOf (kinds.map (·.1))) (seen (cut first c.shares)) 0 k = T.getD k 0)
    (some : ∀ k < A.length, counts (picked first r J) (kindOf (c.units.map (·.1))) (seen c.shares) 0 k = A.getD k 0) (bits : r = f.asked.bits.length + 1 - first) (long : Nat.beq T'.length A.length = true)
    (counted : tally kinds ((seen (cut first c.shares)).map (kindOf (kinds.map (·.1)))) = true) (counted' : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true)
    (change : changes b kinds c.units T T' = true) (small : smaller X c.units = true) (unit : X = c.L * c.P) : (KeptRangeFact.numbers J T' A).Holds e f S c like first V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit bits
  have long := Nat.eq_of_beq_eq_true long
  have back (x : ℝ) : (c.L : ℝ) * x / c.L = x := mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')
  refine ⟨_, _, (counts_changed counted counted' change all).2, fun k hk => some k (long ▸ hk), long, fun k => counts_mono (fun v h => ?_) _ _ _ _, ?_, ?_⟩
  · simp only [picked, Bool.and_eq_true] at h; exact h.1
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (quiet first) counted' small)
    rw [Curved.zeros_eq low, back]
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (picked first (f.asked.bits.length + 1 - first) J) counted' small)
    rw [Curved.picks_eq low, back]

/-- **H-top**, by the kernel: one sum at the largest value of the parameter -/
theorem H_kept_top {m α β X s t w y : ℕ} {steps : List Spectrum.Step} {ms : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (places : matched (cut first c.shares) steps ms = true)
    (unit : X = c.L * c.P) (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll first X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    (KeptRangeFact.top (.num q.1 q.2)).Holds e f S c like first V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  show c.zeros _ _ ≤ (q.1 : ℝ) / 10 ^ q.2
  rw [Curved.zeros_eq low, div_div, show (c.P : ℝ) * c.L = (c.L * c.P : ℕ) by push_cast; ring, ← likely_cut, Nat.zero_mod]
  refine (zeros_at places numbers value).trans ?_
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast Nat.le_of_ble_eq_true le

/-- **From the first numbers to both ends of both numbers**, for two events, the second one a part of the first -/
theorem Curved.rates_right {z o : ℝ → ℝ} {N M : ℕ → ℕ} {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)} (first : ∀ k < T.length, N k = T.getD k 0) (second : ∀ k < T.length, M k = A.getD k 0)
    (long : T.length = A.length) (le : ∀ k, M k ≤ N k) (curve : Curve (fun x => z (c.L * x)) (noErrors c.units) id (fun k => N k) (1 / (c.L * c.P : ℕ)))
    (curve' : Curve (fun x => o (c.L * x)) (noErrors c.units) id (fun k => M k) (1 / (c.L * c.P : ℕ))) (one : z (1 / c.P) ≤ (top.1 : ℝ) / 10 ^ top.2) (ok : c.rates T A C top k K g G = true)
    (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P) :
    ((Rate.curve c.x c.kinds k).at V ≤ z (V.number c.x) ∧ z (V.number c.x) ≤ (Rate.curve c.x c.kinds K).at V) ∧ 0 < z (V.number c.x) ∧
      (Rate.div (.sums c.x g) (.sums c.x K)).at V ≤ o (V.number c.x) / z (V.number c.x) ∧ o (V.number c.x) / z (V.number c.x) ≤ (Rate.div (.sums c.x G) (.sums c.x k)).at V := by
  simp only [Curved.rates, Bool.and_eq_true, Nat.blt_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨L₀, kinds⟩, hk⟩, hK⟩, hg⟩, hG⟩, k₀⟩, K₀⟩, last⟩ := ok
  have L' : (0 : ℝ) < c.L := Nat.cast_pos.2 L₀
  obtain ⟨p0, p1⟩ := inside
  have := last
  simp only [covers, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at this
  obtain ⟨⟨⟨X₀, -⟩, below⟩, -⟩ := this
  replace X₀ : 0 < c.L * c.P := X₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 (Nat.pos_of_mul_pos_left X₀)
  set y := V.number c.x / c.L with hy
  have y0 : 0 ≤ y := by positivity
  have y1 : y ≤ 1 / (c.L * c.P : ℕ) := by
    rw [show (1 : ℝ) / (c.L * c.P : ℕ) = 1 / c.P / c.L by push_cast; field_simp]; exact div_le_div_of_nonneg_right p1 L'.le
  have back : (c.L : ℝ) * y = V.number c.x := mul_div_cancel₀ _ L'.ne'
  have some : 0 < noErrors c.units y := noErrors_pos fun a ha => by
    have X' : (0 : ℝ) < (c.L * c.P : ℕ) := Nat.cast_pos.2 X₀
    have : (a.1 : ℝ) < (c.L * c.P : ℕ) := Nat.cast_lt.2 (below a ha)
    calc (a.1 : ℝ) * y ≤ a.1 * (1 / (c.L * c.P : ℕ)) := mul_le_mul_of_nonneg_left y1 (Nat.cast_nonneg _)
      _ < 1 := by rwa [mul_one_div, div_lt_one X']
  have both := zeros_ends_for curve first (most := top.1) (den := 10 ^ top.2) (by
    rwa [show (c.L : ℝ) * (1 / (c.L * c.P : ℕ)) = 1 / c.P by push_cast; field_simp, Nat.cast_pow, Nat.cast_ofNat]) last y0 y1
  have sums (T : List ℕ) {N : ℕ → ℕ} (h : ∀ k < T.length, N k = T.getD k 0) : ∑ k ∈ range T.length, (N k : ℝ) * id y ^ k = poly T y := by
    rw [poly_eq]; exact sum_congr rfl fun k hk => by rw [h k (mem_range.1 hk)]; rfl
  have low' := curve'.lower (m := T.length) (c := fun k => (M k : ℝ)) (fun _ _ => le_rfl) y0 y1
  have high' := curve.part curve' (m := T.length) (C := C * y ^ T.length) (fun k => Nat.cast_le.2 (le k)) y0 y1 some (by rw [sums T first]; exact both.2)
  rw [long, sums A (long ▸ second)] at low' high'
  try dsimp only at both low' high'
  rw [back] at both low' high'
  rw [← poly_more] at both high'
  have e₁ : decimals k (V.number c.x) ≤ poly T y := by simpa using decimals_le L₀ p0 hk
  have e₂ : poly (T ++ [C]) y ≤ decimals K (V.number c.x) := by simpa using le_decimals L₀ p0 hK
  have e₃ : decimals g (V.number c.x) ≤ poly A y := by simpa using decimals_le L₀ p0 hg
  have e₄ : poly (A ++ [C]) y ≤ decimals G (V.number c.x) := by simpa using le_decimals L₀ p0 hG
  have pk := begins_pos p0 k₀
  have pK := begins_pos p0 K₀
  set z := z (V.number c.x)
  set o := o (V.number c.x)
  set Q := noErrors c.units y
  have z₁ : Q * decimals k (V.number c.x) ≤ z := (mul_le_mul_of_nonneg_left e₁ some.le).trans both.1
  have z₂ : z ≤ Q * decimals K (V.number c.x) := both.2.trans (mul_le_mul_of_nonneg_left e₂ some.le)
  have o₁ : Q * decimals g (V.number c.x) ≤ o := (mul_le_mul_of_nonneg_left e₃ some.le).trans low'
  have o₂ : o ≤ Q * decimals G (V.number c.x) := high'.trans (mul_le_mul_of_nonneg_left e₄ some.le)
  have pos : 0 < z := (mul_pos some pk).trans_le z₁
  have g₀ := decimals_nonneg p0 g
  have G₀ := decimals_nonneg p0 G
  refine ⟨⟨?_, ?_⟩, pos, ?_, ?_⟩
  · rw [Rate.curve_at L₀ kinds]; exact z₁
  · rw [Rate.curve_at L₀ kinds]; exact z₂
  · rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pK pos]
    calc _ ≤ decimals g (V.number c.x) * (Q * decimals K (V.number c.x)) := mul_le_mul_of_nonneg_left z₂ g₀
      _ = Q * decimals g (V.number c.x) * decimals K (V.number c.x) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right o₁ pK.le
  · rw [Rate.at_div, Rate.sums_at, Rate.sums_at, div_le_div_iff₀ pos pk]
    calc _ ≤ Q * decimals G (V.number c.x) * decimals k (V.number c.x) := mul_le_mul_of_nonneg_right o₂ pk.le
      _ = decimals G (V.number c.x) * (Q * decimals k (V.number c.x)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left z₁ G₀

section
variable {J : ℕ} {T A : List ℕ} {C : ℕ} {top : ℕ × ℕ} {k K g G : List (ℕ × ℕ)} (numbers : (KeptRangeFact.numbers J T A).Holds e f S c like first V)
  (one : (KeptRangeFact.top (.num top.1 top.2)).Holds e f S c like first V) (ok : c.rates T A C top k K g G = true) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ 1 / c.P)
include numbers one ok inside
theorem H_kept_often_low : (KeptRangeFact.often .ge (.curve c.x c.kinds k)).Holds e f S c like first V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5, h6⟩ := numbers; exact (Curved.rates_right h1 h2 h3 h4 h5 h6 one ok inside).1.1
theorem H_kept_often_high : (KeptRangeFact.often .le (.curve c.x c.kinds K)).Holds e f S c like first V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5, h6⟩ := numbers; exact (Curved.rates_right h1 h2 h3 h4 h5 h6 one ok inside).1.2
theorem H_kept_given_low : (KeptRangeFact.given J .ge (.div (.sums c.x g) (.sums c.x K))).Holds e f S c like first V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5, h6⟩ := numbers; have := Curved.rates_right h1 h2 h3 h4 h5 h6 one ok inside; exact ⟨this.2.1, this.2.2.1⟩
theorem H_kept_given_high : (KeptRangeFact.given J .le (.div (.sums c.x G) (.sums c.x k))).Holds e f S c like first V := by
  obtain ⟨N, M, h1, h2, h3, h4, h5, h6⟩ := numbers; have := Curved.rates_right h1 h2 h3 h4 h5 h6 one ok inside; exact ⟨this.2.1, this.2.2.2⟩
end

/-! ### From the patterns to the event -/

/-- An event that says more is less likely, if this holds for all bits that the errors can flip. -/
theorem Found.likely_mono {names : Terms} {L m α β : ℕ} {W : Shares} (shared : f.shared e names L m α β W = true) {t : ℝ} (value : names.Right (e.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β)
    {E E' : ℕ → Bool} (h : ∀ v < 2 ^ (f.asked.bits.length + f.asked.parts.length), E v = true → E' v = true) : (ℙ (W.map (times (t / L))) fun T => E T.flips = true) ≤ ℙ (W.map (times (t / L))) fun T => E' T.flips = true := by
  unfold Found.shared at shared
  split at shared <;> [rename_i W' found; cases shared]
  obtain rfl := of_decide_eq_true shared
  obtain ⟨start, -, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, -, is⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨-, -, low, fine, rows⟩ := sharesOf_rows is value h0 h1
  have small : ∀ l ∈ W'.map (times (t / L)), ∀ a ∈ l, a.1 < 2 ^ (f.asked.bits.length + f.asked.parts.length) := fun l hl a ha => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hl
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
    exact low r hr b hb
  rw [prob_flips small, prob_flips small, ← rows]
  have pos := weight_nonneg (T := T.map (Fault.row (e.noise.values V))) fun r hr => by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hr
    obtain ⟨h1, h2, -⟩ := fine g hg
    exact ⟨sub_nonneg.2 h2, fun a ha => by obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ha; exact h1 x hx⟩
  refine sum_le_sum fun v hv => ?_
  by_cases a : E v = true
  · rw [if_pos a, if_pos (h v (mem_range.1 hv) a)]
  · rw [if_neg a]; split_ifs <;> [exact pos v; exact le_rfl]

/-- The pattern of what is flipped -/
theorem pattern_of {D v : ℕ} (less : first ≤ D) (hv : v < 2 ^ (D + 1)) : v / 2 ^ first % 2 ^ (D + 1 - first) = pattern first D (v % 2 ^ D) (v / 2 ^ D) ∧ (v % 2 ^ D) % 2 ^ first = v % 2 ^ first := by
  have split : 2 ^ D = 2 ^ first * 2 ^ (D - first) := by rw [← pow_add, Nat.add_sub_cancel' less]
  constructor
  · rw [Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul (by rwa [← pow_add, show first + (D + 1 - first) = D + 1 by omega])), pattern]
    conv_lhs => rw [← Nat.mod_add_div v (2 ^ D), split, Nat.mul_assoc, Nat.add_mul_div_left _ _ (Nat.two_pow_pos first)]
    rw [split]
  · exact Nat.mod_mod_of_dvd _ (pow_dvd_pow 2 less)

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true) (less : first ≤ f.asked.bits.length)
  {m α β no yes : ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true) (value : (e.noise.values V).number c.x = V.number c.x) (inside : 0 ≤ V.number c.x ∧ V.number c.x ≤ α / β) {q : Rate}
include each one small less shared value inside

/-- **H-weaken**: `E` happens if no decoder answers `L(T)`. -/
theorem H_kept_range_weaken_low (takes : KeptRangeFact.takes.Holds e f S c like first V) (known : (KeptRangeFact.known no yes).Holds e f S c like first V)
    (given : (KeptRangeFact.given no .ge q).Holds e f S c like first V) : (KeptRangeFact.bound .ge q).Holds e f S c like first V := fun T is decoder kept => by
  obtain ⟨V', made, takes⟩ := takes T is decoder kept
  refine ⟨given.1, given.2.trans (div_le_div_of_nonneg_right (Found.likely_mono shared (by simpa [Terms.Right] using value) inside.1 inside.2 fun v hv on => ?_) given.1.le)⟩
  rw [one] at hv
  obtain ⟨same, zeros⟩ := pattern_of less hv
  simp only [picked, Bool.and_eq_true, Nat.beq_eq, same] at on
  rw [← zeros] at on
  have hs := Nat.mod_lt v (Nat.two_pow_pos f.asked.bits.length)
  have hl : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (by rwa [← pow_succ])
  obtain ⟨C, near, answer⟩ := takes _ hs on.1
  simp only [Asked.reads, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨?_, on.1⟩
  rw [answer, Asked.one_at each one _ hl _ (observables_small small C)]
  exact decide_eq_true ((known T is _ hs on.1 V' made C near _ hl).1 on.2)
/-- **H-weaken**: if `E` happens, then not every decoder answers `L(T)`. -/
theorem H_kept_range_weaken_high (takes : KeptRangeFact.takes.Holds e f S c like first V) (known : (KeptRangeFact.known no yes).Holds e f S c like first V)
    (given : (KeptRangeFact.given yes .le q).Holds e f S c like first V) : (KeptRangeFact.bound .le q).Holds e f S c like first V := fun T is decoder kept => by
  obtain ⟨V', made, takes⟩ := takes T is decoder kept
  refine ⟨given.1, (div_le_div_of_nonneg_right (Found.likely_mono shared (by simpa [Terms.Right] using value) inside.1 inside.2 fun v hv on => ?_) given.1.le).trans given.2⟩
  rw [one] at hv
  obtain ⟨same, zeros⟩ := pattern_of less hv
  have hs := Nat.mod_lt v (Nat.two_pow_pos f.asked.bits.length)
  have hl : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (by rwa [← pow_succ])
  simp only [Asked.reads, Bool.and_eq_true, decide_eq_true_eq] at on
  obtain ⟨C, near, answer⟩ := takes _ hs on.2
  rw [answer, Asked.one_at each one _ hl _ (observables_small small C)] at on
  simp only [picked, Bool.and_eq_true, Nat.beq_eq, same]
  refine ⟨zeros ▸ on.2, ?_⟩
  by_contra off
  exact of_decide_eq_true on.1 ((known T is _ hs on.2 V' made C near _ hl).2 (Bool.eq_false_iff.2 off))
end
end

/-! ## The assertion -/
namespace Experiment
variable (e : Experiment n) (like : List (List Rate))

/-- **What the assertion means**: as `Experiment.Holds` for shots that are kept, for all decoders that are made for one `p′` of the range `like`. -/
def HoldsForKeptRange : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = Option.some (asked, operators) ∧ ∃ w δ first often, e.whose = .keptSets w first often ∧ w.takes = .near δ ∧
  0 < first ∧ first ≤ asked.bits.length ∧ often ≠ [] ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = Option.some start ∧
    let zero := fun r _ => asked.word r % 2 ^ first = 0
    (∀ b ∈ often, e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators zero b.1 (b.2.at V)) ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = Option.some T ∧
      w.Whole T asked.bits.length ∧ e.CloseFor like w δ T asked.bits.length e.decoder.decoder ∧
      ∀ decoder one, e.CloseFor like w δ T asked.bits.length one → (∀ s, s % 2 ^ first = 0 → decoder s = one s) → ∀ b ∈ e.ends,
        e.noise.EndsIf e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) zero b.1 (b.2.at V)
end Experiment

/-- **Born's rule**: from the lines to the assertion about the final state, for all values of the parameter in the range -/
theorem Experiment.holds_kept_range (e : Experiment n) (f : Found) (S : Priced) (c : Curved) (like : List (List Rate)) (first : ℕ) {often : List (Sign × Rate)} (weighs : e.whose = .keptSets S.weighs first often)
    (near : S.weighs.takes = .near S.δ) (bits : 0 < first ∧ first ≤ f.asked.bits.length) (told : often ≠ []) (same : f.same e = true) (known : f.known e = true)
    (names : S.names = [(c.x, 1, 1, 1)]) (alike : S.shares = c.shares ∧ S.L = c.L) (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {Q : Shares} (fitted : S.weighs.fits S.den f.asked.bits.length S.shares Q = true)
    (inside : ∀ V, e.InRange V → 0 ≤ V.number c.x ∧ V.number c.x ≤ S.α / S.β) (value : ∀ V, e.InRange V → (e.noise.values V).number c.x = V.number c.x)
    (own : ∀ V, e.data.Fits V → e.InRange V → KeptRangeFact.own.Holds e f S c like first V) (much : ∀ V, e.InRange V → ∀ b ∈ often, (KeptRangeFact.often b.1 b.2).Holds e f S c like first V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (KeptRangeFact.bound b.1 b.2).Holds e f S c like first V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.HoldsForKeptRange like := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, S.weighs, S.δ, first, often, weighs, near, bits.1, bits.2, told, fun V fits_V range x hx => ?_⟩
  have right : S.names.Right (e.noise.values V) (V.number c.x) := by rw [names]; simpa [Terms.Right] using value V range
  obtain ⟨start, is, prob⟩ := e.told_errors f known shared fits (inside V range).1 (inside V range).2 right fits_V x
  have zero := prob fun d _ => decide (d % 2 ^ first = 0)
  rw [show f.asked.tells (fun d _ => decide (d % 2 ^ first = 0)) = fun r _ => f.asked.word r % 2 ^ first = 0 by funext r v; simp [Asked.tells],
    show f.asked.reads (fun d _ => decide (d % 2 ^ first = 0)) = quiet first by
      funext v; rw [Asked.reads, quiet, Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq, Nat.mod_mod_of_dvd _ (pow_dvd_pow 2 bits.2)]] at zero
  -- the table of the errors
  unfold Found.shared at shared
  split at shared <;> [rename_i W' found; cases shared]
  obtain eqW := of_decide_eq_true shared
  obtain ⟨start', h2, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, table, shares⟩ := Option.bind_eq_some_iff.1 found
  rw [eqW] at shares
  unfold Found.known at known
  split at known <;> [rename_i signs c' h3 h4; cases known]
  rw [e.start_signs, h3, Option.map_some, Option.some.injEq] at h2
  subst h2
  have table := Asked.quick_right table
  rw [Asked.table_signs _ _ _ _ [] x] at table
  rw [e.start_signs, h3, Option.map_some, Option.some.injEq] at is
  rw [← is] at zero prob
  have in_table : S.Table f T := shares
  refine ⟨signs.at e.bits.length x, by rw [e.start_signs, h3, Option.map_some], fun b hb => ?_, T, table, in_table.whole ⟨right, (inside V range).1, (inside V range).2⟩ fitted, ?_, fun decoder one close like' b hb => ?_⟩
  · refine zero.of_eq ?_
    have := much V range b hb
    rw [alike.1, alike.2]; exact this
  · obtain ⟨V', made, all⟩ := own V fits_V range T in_table
    exact ⟨V', made, fun s hs => by obtain ⟨C, close, answer⟩ := all s hs; exact ⟨C, close.1, answer, close.2⟩⟩
  · have two := prob fun d a => f.asked.at a (decoder d) && decide (d % 2 ^ first = 0)
    rw [show f.asked.tells (fun d a => f.asked.at a (decoder d) && decide (d % 2 ^ first = 0)) = fun r v => f.asked.holds decoder r v ∧ f.asked.word r % 2 ^ first = 0 by
      funext r v; simp [Asked.tells, Asked.holds]] at two
    obtain ⟨pos, h⟩ := ends V range b hb T in_table decoder ⟨one, close, like'⟩
    rw [alike.1, alike.2] at two zero
    exact Model.ends_if two zero pos h

/-! ## One value of p -/

/-- The same assertion at `p = a/b`, with other ends -/
def Experiment.keptAt (e : Experiment n) (w : Weighs) (first : ℕ) (name x : String) (p few many low high : ℕ × ℕ) : Experiment n :=
  { e with
    name := name
    range := [[.div (.num p.1 0) (.num p.2 0), .name x, .div (.num p.1 0) (.num p.2 0)]]
    whose := .keptSets w first [(.ge, .num few.1 few.2), (.le, .num many.1 many.2)]
    ends := [(.ge, .num low.1 low.2), (.le, .num high.1 high.2)] }
theorem Experiment.keptAt_asked (e : Experiment n) {w : Weighs} {first : ℕ} {name x : String} {p few many low high : ℕ × ℕ} : (e.keptAt w first name x p few many low high).asked = e.asked := by
  have parts (size k : ℕ) (l : List (Option Compared)) : (e.keptAt w first name x p few many low high).partsFrom size k l = e.partsFrom size k l := by
    induction l generalizing k with
    | nil => rfl
    | cons c l ih => unfold Experiment.partsFrom; simp only [ih]; rfl
  unfold Experiment.asked; simp only [parts]; rfl

/-- **One published value of p**, from the curve: the decoders are the same. -/
theorem Experiment.HoldsForKeptRange.point {e : Experiment n} {like : List (List Rate)} (h : e.HoldsForKeptRange like) (c : Curved) {k K g G : List (ℕ × ℕ)} {w : Weighs} {first : ℕ}
    (kept : e.whose = .keptSets w first [(.ge, .curve c.x c.kinds k), (.le, .curve c.x c.kinds K)])
    (ends : e.ends = [(.ge, .div (.sums c.x g) (.sums c.x K)), (.le, .div (.sums c.x G) (.sums c.x k))]) (range : e.range = [[.num 0 0, .name c.x, .div (.num 1 0) (.num c.P 0)]])
    {name : String} {p few many low high : ℕ × ℕ} (allowed : (e.keptAt w first name c.x p few many low high).allowed = true) (point : c.ratePoint k K g G p few many low high = true) :
    (e.keptAt w first name c.x p few many low high).HoldsForKeptRange like := by
  simp only [Curved.ratePoint, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at point
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨small, b₀⟩, L₀⟩, P₀⟩, kinds⟩, h1⟩, h2⟩, h3⟩, h4⟩ := point
  obtain ⟨right, given, asked, operators, same, is, w', δ, first', often, whose, takes, bits, less, -, h⟩ := h
  rw [kept] at whose
  injection whose with e₁ e₂ e₃
  subst e₁ e₂ e₃
  refine ⟨right, given, asked, operators, ?_, e.keptAt_asked.trans is, w, δ, first, _, rfl, takes, bits, less, List.cons_ne_nil _ _, fun V fits_V inside x hx => ?_⟩
  · simp only [Experiment.same, Bool.and_eq_true] at same ⊢
    exact ⟨⟨⟨⟨⟨same.1.1.1.1.1, same.1.1.1.1.2⟩, allowed⟩, same.1.1.2⟩, same.1.2⟩, same.2⟩
  have is : V.number c.x = ((p.1 / p.2 : ℚ) : ℝ) := by
    have := inside _ (List.mem_singleton.2 rfl)
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at_div, Rate.at_num, Rate.at_name] at this
    rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
    exact le_antisymm this.2.1 this.1.1
  have b' : (0 : ℝ) < p.2 := Nat.cast_pos.2 b₀
  have P' : (0 : ℝ) < c.P := Nat.cast_pos.2 P₀
  have range : e.InRange V := (Experiment.inside range V).2 ⟨by rw [is]; positivity, by
    rw [is, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_le_div_iff₀ b' P', one_mul]; exact_mod_cast (show p.1 * c.P ≤ p.2 from small)⟩
  replace h1 := (Rat.cast_le (K := ℝ)).2 h1
  replace h2 := (Rat.cast_le (K := ℝ)).2 h2
  replace h3 := (Rat.cast_le (K := ℝ)).2 h3
  replace h4 := (Rat.cast_le (K := ℝ)).2 h4
  rw [curveAt_cast, ← is, ← Rate.curve_at L₀ kinds] at h1 h2
  have cast (a b : List (ℕ × ℕ)) : ((decimals a (p.1 / p.2 : ℚ) / decimals b (p.1 / p.2 : ℚ) : ℚ) : ℝ) = (Rate.div (.sums c.x a) (.sums c.x b)).at V := by
    rw [Rate.at_div, Rate.sums_at, Rate.sums_at, is, ← decimals_cast, ← decimals_cast, ← Rat.cast_div]
  rw [cast] at h3 h4
  obtain ⟨start, begins, often, T, table, whole, own, rate⟩ := h V fits_V range x hx
  rw [ends] at rate
  refine ⟨start, begins, List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩, T, table, whole, own, fun decoder one close as_one =>
    List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩⟩
  · exact (often _ (.head _)).less (.inl ⟨rfl, by simpa [Rate.at] using h1⟩)
  · exact (often _ (.tail _ (.head _))).less (.inr ⟨rfl, by simpa [Rate.at] using h2⟩)
  · exact (rate decoder one close as_one _ (.head _)).less (.inl ⟨rfl, by simpa [Rate.at] using h3⟩)
  · exact (rate decoder one close as_one _ (.tail _ (.head _))).less (.inr ⟨rfl, by simpa [Rate.at] using h4⟩)

/-! ## The text -/
namespace Experiment
/-- Both ends of both numbers.  Those of a curve have names, and their lines follow. -/
def keptEnds (e : Experiment n) : List String :=
  let x := Noise.given e.numbers
  match e.whose, e.ends with
  | .keptSets _ first [(.ge, .mul P k), (.le, .mul P' K)], [(.ge, .div g K'), (.le, .div G k')] =>
    if P' = P ∧ K' = K ∧ k' = k then ["{ " ++ s!"P₀{x}·k{x} ≤ ℙ[ {e.firsts first} ] ≤ P₀{x}·K{x},", s!"  f{x}/K{x} ≤ {e.asks} ≤ F{x}/k{x}" ++ " }",
      s!"  P₀{x} ≔ {P.text}", s!"  k{x} ≔ {k.text}", s!"  K{x} ≔ {K.text}", s!"  f{x} ≔ {g.text}", s!"  F{x} ≔ {G.text}"] else ["?"]
  | .keptSets _ _ [(.ge, .num ..), (.le, .num ..)], [(.ge, .num ..), (.le, .num ..)] => e.endsText
  | _, _ => ["?"]
/-- **The assertion that people read.** -/
def textForKeptRange (e : Experiment n) (like : List (List Rate)) : List String := match e.whose with
  | .keptSets ⟨_, _, .near _⟩ first _ => e.text.take 3 ++ e.keptEnds ++ e.programs.dropLast.dropLast ++
      [s!"  an edge weighs ln((1 − P)/P), where P is its probability under {e.noise.name}{Noise.given ((e.noise.parameters.flatMap (·.1)).map fun x => if e.numbers.contains x then x ++ "′" else x)}, for one {comma (e.numbers.map (· ++ "′"))} with {likeText like}",
        s!"only the shots with {e.firsts first} count"]
  | _ => ["?"]
/-- The lines of this text that change for a published `p`: its value, what begins, and both ends of both numbers -/
def textAtKept (e : Experiment n) (like : List (List Rate)) : List String := ((e.textForKeptRange like).drop 1).take 4
end Experiment

namespace KeptRangeFact
variable (e : Experiment n) (f : Found) (c : Curved) (first no yes : ℕ)
/-- `s[11..14]` as a word: its first letter is the first of these bits. -/
def word (bits w : ℕ) : String := String.ofList ((List.range bits).map fun i => if w.testBit i then '1' else '0')
/-- **`a(s)`**: what every decoder answers, and `?` if two answers are possible -/
def answers : List String :=
  let D := f.asked.bits.length
  let all := List.range (2 ^ (D - first))
  let on (J w l : ℕ) := J.testBit (w + 2 ^ (D - first) * l)
  let is (φ : ℕ → Bool) := (all.filter φ).map (word (D - first))
  let bits := if first + 1 = D then s!"s[{first}]" else s!"s[{first}..{D - 1}]"
  let ones := is fun w => !on yes w 1 && on no w 0
  let zeros := is fun w => !on yes w 0 && on no w 1
  let rest := is fun w => !(!on yes w 1 && on no w 0) && !(!on yes w 0 && on no w 1)
  if first = D then [s!"a(s) ≔ {if !on yes 0 0 then "0" else if !on yes 0 1 then "1" else "?"}"] else
  (if ones.isEmpty then ["a(s) ≔ 0" ++ if rest.isEmpty then "" else " or ?"] else commas s!"a(s) ≔ 1 if {bits} is one of " ones) ++
    (if rest.isEmpty then [] else commas s!"a(s) ≔ ? if {bits} is one of " rest) ++ (if ones.isEmpty || zeros.isEmpty then [] else ["a(s) ≔ 0 otherwise"])
/-- `L(T) ≠ a(∂T)` -/
def event (J : ℕ) : String := if no = yes || J = yes then "L(T) ≠ a(∂T)" else if J = no then "a(∂T) ≠ ?, L(T) ≠ a(∂T)" else "?"
def text : KeptRangeFact → String
  | flow => Fact.flow.text e f
  | takes => s!"for one p′, ∀ s with {ofS}: \{ s = {e.gets} } D \{ {e.answer.1} = L(C) for a C ∈ near(s, p′) }"
  | own => RangeFact.own.text e f
  | known a b => if a = no ∧ b = yes then s!"∀ s with {ofS}, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s)" ++ (if no = yes then "" else " if a(s) ≠ ?") else "?"
  | numbers J T A => s!"ℙ[ {zero} ] = P₀{x}·Σ Nₖ·{y}ᵏ,  ℙ[ {zero}, {event no yes J} ] = P₀{x}·Σ Aₖ·{y}ᵏ,  0 ≤ Aₖ ≤ Nₖ,  N₀, N₁, … = {comma (T.map toString)}, …,  A₀, A₁, … = {comma (A.map toString)}, …"
  | top q => s!"ℙ[ {zero} ] ≤ {q.short}  for {c.x} = 1/{c.P}"
  | often s q => s!"ℙ[ {zero} ] {Fact.sign s} {match e.whose with | .keptSets _ _ l => named q s!"P₀{x}·k{x}" s!"P₀{x}·K{x}" l | _ => q.text}"
  | given J s q => s!"ℙ[ {event no yes J} | {zero} ] {Fact.sign s} {named q s!"f{x}/K{x}" s!"F{x}/k{x}" e.ends}"
  | bound s q => s!"ℙ[ E | {zero} ] {Fact.sign s} {named q s!"f{x}/K{x}" s!"F{x}/k{x}" e.ends}"
where
  zero : String := firstBits first
  ofS : String := (firstBits first).replace "∂T" "s"
  x : String := Noise.given e.numbers
  y : String := if c.L = 1 then c.x else s!"({c.x}/{c.L})"
  /-- The name of an end of the assertion.  Another number has no name. -/
  named (q : Rate) (low high : String) : List (Sign × Rate) → String
    | [(_, a), (_, b)] => if q = a then low else if q = b then high else q.text
    | _ => q.text
end KeptRangeFact

/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)`, `C`, `near(s, p′)` and `a(s)` are -/
def Priced.textForKeptRange (e : Experiment n) (f : Found) (S : Priced) (like : List (List Rate)) (first no yes : ℕ) : List String :=
  S.textForRange e like ++ KeptRangeFact.answers f first no yes

end LogicalQ
