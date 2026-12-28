import LerProof.Scatter
import LerProof.Price
/-!
# Errors on two qubits as independent flips

A value of `AsFlips` is the noise of one operation on two qubits, with a list of independent flips and a table of what is left.
The products of Pauli matrices have the numbers 0 … 15, one bit for each of `X` on the first and on the second
qubit and `Z` on the first and on the second one, so that the product of two of them has the XOR of their numbers.  The
check starts with the table, applies the flips one after the other, and compares the result with the probabilities of the
operation (`AsFlips.ok`).

`scatterOk` goes through a circuit and through the circuit with independent flips side by side.
-/
namespace LerProof
open DecoderProof

/-- The product of Pauli matrices with the number `c` on the qubits `a` and `b`, with the numerator `p`. -/
def pauliAt (a b c p : Nat) : Fault where
  p := p
  x := (bif c.testBit 0 then [a] else []) ++ bif c.testBit 1 then [b] else []
  z := (bif c.testBit 2 then [a] else []) ++ bif c.testBit 3 then [b] else []
  m := []

structure AsFlips where
  /-- The numbers of the products and the numerators of their probabilities. -/
  rates : List (Nat × Nat)
  /-- The independent flips. -/
  flips : List (Nat × Nat)
  /-- What is left, for each of the 16 products, in any unit. -/
  left : List Nat
  /-- What one unit of the probabilities has become after the flips. -/
  scale : Nat

namespace AsFlips

def faults (P : AsFlips) (a b : Nat) : List Fault := P.rates.map fun r => pauliAt a b r.1 r.2
def block (P : AsFlips) (a b : Nat) : List Op := P.flips.map fun r => .noise [pauliAt a b r.1 r.2]

/-- The probability of the product `i`, as a numerator. -/
def rateAt (P : AsFlips) (den i : Nat) : Nat :=
  (P.rates.map fun r => bif Nat.beq r.1 i then r.2 else 0).sum + bif Nat.beq i 0 then den - (P.rates.map (·.2)).sum else 0

def places : List Nat := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

/-- The table after a flip with the number `c` and the numerator `q`. -/
def mix (den : Nat) (V : List Nat) (c q : Nat) : List Nat := places.map fun i => (den - q) * V.getD i 0 + q * V.getD (i ^^^ c) 0

/-- Go on with this table, in written-out numbers. -/
noncomputable def mixK (den : Nat) (V : List Nat) (c q : Nat) : List Nat → (List Nat → Bool) → Bool :=
  List.rec (fun k => k []) fun i _ ih k => force ((den - q) * V.getD i 0 + q * V.getD (i ^^^ c) 0) fun v => ih fun l => k (v :: l)

noncomputable def run (den : Nat) : List (Nat × Nat) → List Nat → (List Nat → Bool) → Bool :=
  List.rec (fun V k => k V) fun f _ ih V k => mixK den V f.1 f.2 places fun V => ih V k

/-- **The check of such a table.** -/
noncomputable def ok (P : AsFlips) (den den' : Nat) : Bool :=
  Nat.blt 0 den && Nat.blt 0 den' && Nat.blt 0 P.scale && P.rates.all (fun r => Nat.blt r.1 16) &&
    Nat.ble (P.rates.map (·.2)).sum den && P.flips.all (fun r => Nat.blt r.1 16 && Nat.ble r.2 den') &&
      run den' P.flips P.left fun V => places.all fun i => Nat.beq (V.getD i 0) (P.scale * P.rateAt den i)

/-! ### What the check says -/

private theorem mixK_eq (den : Nat) (V : List Nat) (c q : Nat) (l : List Nat) (k : List Nat → Bool) :
    mixK den V c q l k = k (l.map fun i => (den - q) * V.getD i 0 + q * V.getD (i ^^^ c) 0) := by
  induction l generalizing k with
  | nil => rfl
  | cons i l ih =>
    show force _ (fun v => mixK den V c q l fun l => k (v :: l)) = _
    rw [force_eq, ih]; rfl

private theorem run_eq (den : Nat) (fs : List (Nat × Nat)) (V : List Nat) (k : List Nat → Bool) :
    run den fs V k = k (fs.foldl (fun V f => mix den V f.1 f.2) V) := by
  induction fs generalizing V with
  | nil => rfl
  | cons f fs ih =>
    show mixK den V f.1 f.2 places (fun V => run den fs V k) = _
    rw [mixK_eq, ih]; rfl

private theorem places_eq : places = List.range 16 := by decide

/-- The difference that the product with the number `c` makes. -/
def markAt (a b c : Nat) : PauliFrame := (pauliAt a b c 0).frame

private theorem frame_at (a b c p : Nat) : (pauliAt a b c p).frame = markAt a b c := rfl

private theorem mark_xor (a b c d : Nat) : markAt a b (c ^^^ d) = (markAt a b c).plus (markAt a b d) := by
  have two (q r : Nat) (s t s' t' : Bool) (i : Nat) :
      invert (fun _ => false) ((bif s ^^ s' then [q] else []) ++ bif t ^^ t' then [r] else []) i =
        (invert (fun _ => false) ((bif s then [q] else []) ++ bif t then [r] else []) i ^^
          invert (fun _ => false) ((bif s' then [q] else []) ++ bif t' then [r] else []) i) := by
    rcases (Classical.em (i = q)).imp eq_true eq_false with e | e <;> rcases (Classical.em (i = r)).imp eq_true eq_false with e' | e' <;>
      cases s <;> cases s' <;> cases t <;> cases t' <;>
        simp only [cond_true, cond_false, Bool.xor_true, Bool.xor_false, Bool.not_true, Bool.not_false, List.append_nil, List.nil_append,
          List.cons_append, invert, e, e', if_true, if_false]
  simp only [markAt, Fault.frame, PauliFrame.hit, PauliFrame.none, PauliFrame.plus, pauliAt, Nat.testBit_xor, PauliFrame.mk.injEq]
  exact ⟨funext fun i => two a b _ _ _ _ i, funext fun i => two a b _ _ _ _ i, funext fun _ => rfl⟩

/-- The sum of a function over the differences of a table. -/
def comb (a b : Nat) (V : List Nat) (k : PauliFrame → Rat) (s : PauliFrame) : Rat :=
  rsum (List.range 16) fun i => (V.getD i 0 : Rat) * k (s.plus (markAt a b i))

private theorem swap_range {c : Nat} (hc : c < 16) (g : Nat → Rat) :
    rsum (List.range 16) (fun i => g (i ^^^ c)) = rsum (List.range 16) g := by
  have perm : ∀ c < 16, ((List.range 16).map (· ^^^ c)).isPerm (List.range 16) = true := by decide
  rw [← rsum_perm (List.isPerm_iff.1 (perm c hc)) g, rsum_map]

private theorem getD_map {f : Nat → Nat} {i : Nat} (hi : i < 16) : (places.map f).getD i 0 = f i := by
  rw [places_eq, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl

/-- One flip, seen from the table or from the function. -/
private theorem comb_mix {den c q : Nat} (pos : 0 < den) (hc : c < 16) (hq : q ≤ den) (a b : Nat) (V : List Nat) (k : PauliFrame → Rat)
    (s : PauliFrame) : comb a b (mix den V c q) k s = den * comb a b V (fun u => outcome den k [.noise [pauliAt a b c q]] u) s := by
  have d : (den : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt pos
  have cancel (x : Rat) : (den : Rat) * (x / den) = x := by rw [Rat.div_def]; have := Rat.mul_inv_cancel _ d; grind
  have left : comb a b (mix den V c q) k s =
      rsum (List.range 16) (fun i => ((den - q : Nat) : Rat) * V.getD i 0 * k (s.plus (markAt a b i))) +
      rsum (List.range 16) fun i => (fun j => (q : Rat) * V.getD j 0 * k (s.plus (markAt a b (j ^^^ c)))) (i ^^^ c) := by
    rw [← rsum_add]
    refine rsum_congr fun i hi => ?_
    rw [mix, getD_map (List.mem_range.1 hi), Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul]
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    rw [Rat.add_mul]
  rw [left, swap_range hc fun j => (q : Rat) * V.getD j 0 * k (s.plus (markAt a b (j ^^^ c))), ← rsum_add, comb, ← rsum_mul]
  refine rsum_congr fun i _ => ?_
  have sub : ((den - q : Nat) : Rat) = den - q := by
    have : ((den - q : Nat) : Rat) + q = den := by exact_mod_cast Nat.sub_add_cancel hq
    grind
  simp only [outcome, oneOf]
  rw [mark_xor, ← PauliFrame.plus_assoc, PauliFrame.hit_eq, frame_at, sub]
  have e : (den : Rat) * ((V.getD i 0 : Rat) * ((((pauliAt a b c q).p : Nat) : Rat) / den *
      k ((s.plus (markAt a b i)).plus (markAt a b c)) +
      (1 - (((pauliAt a b c q).p : Nat) : Rat) / den) * k (s.plus (markAt a b i)))) =
    (V.getD i 0 : Rat) * (den * ((q : Rat) / den) * k ((s.plus (markAt a b i)).plus (markAt a b c)) +
      (den - den * ((q : Rat) / den)) * k (s.plus (markAt a b i))) := by
    show (den : Rat) * ((V.getD i 0 : Rat) * ((q : Rat) / den * _ + (1 - (q : Rat) / den) * _)) = _
    grind
  rw [e, cancel]
  grind

/-- All flips, seen from the table or from the function. -/
private theorem comb_flips {den : Nat} (pos : 0 < den) (a b : Nat) (fs : List (Nat × Nat)) (ok : ∀ f ∈ fs, f.1 < 16 ∧ f.2 ≤ den)
    (V : List Nat)
    (k : PauliFrame → Rat) (s : PauliFrame) :
    comb a b (fs.foldl (fun V f => mix den V f.1 f.2) V) k s =
      (den : Rat) ^ fs.length * comb a b V (outcome den k (fs.map fun r => .noise [pauliAt a b r.1 r.2])) s := by
  induction fs generalizing V with
  | nil => simp [Rat.pow_zero]; rfl
  | cons f fs ih =>
    have h := ok f List.mem_cons_self
    rw [List.foldl_cons, ih (fun f hf => ok f (List.mem_cons_of_mem _ hf)), comb_mix pos h.1 h.2,
      List.length_cons, Rat.pow_succ, Rat.mul_assoc]
    congr 3

/-- The probabilities of an operation, as a table. -/
private theorem comb_rates (P : AsFlips) {den : Nat} (pos : 0 < den) (small : ∀ r ∈ P.rates, r.1 < 16)
    (le : (P.rates.map (·.2)).sum ≤ den) (a b : Nat) (k : PauliFrame → Rat) (s : PauliFrame) :
    (rsum (List.range 16) fun i => (P.rateAt den i : Rat) * k (s.plus (markAt a b i))) = den * oneOf den k s (P.faults a b) 1 := by
  have d : (den : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt pos
  have cancel (x : Rat) : (den : Rat) * (x / den) = x := by rw [Rat.div_def]; have := Rat.mul_inv_cancel _ d; grind
  have zero : markAt a b 0 = .none := rfl
  have table (rs : List (Nat × Nat)) (small : ∀ r ∈ rs, r.1 < 16) :
      (rsum (List.range 16) fun i => ((rs.map fun r => bif Nat.beq r.1 i then r.2 else 0).sum : Nat) * k (s.plus (markAt a b i))) =
        rsum rs fun r => (r.2 : Rat) * k (s.plus (markAt a b r.1)) := by
    induction rs with
    | nil => simp [Rat.zero_mul, rsum_zero]
    | cons r rs ih =>
      rw [rsum_cons, ← ih fun r hr => small r (List.mem_cons_of_mem _ hr), ← rsum_unit (small r List.mem_cons_self) fun i =>
        (r.2 : Rat) * k (s.plus (markAt a b i)), ← rsum_add]
      refine rsum_congr fun i _ => ?_
      rw [List.map_cons, List.sum_cons, Rat.natCast_add, Rat.add_mul]
      congr 1
      by_cases e : r.1 = i
      · rw [e, Nat.beq_refl, if_pos rfl, Rat.one_mul]; rfl
      · have : Nat.beq r.1 i = false := Bool.eq_false_iff.2 fun h => e (Nat.eq_of_beq_eq_true h)
        rw [this, if_neg e, Rat.zero_mul]; exact Rat.zero_mul _
  have faults (rs : List (Nat × Nat)) (rest : Rat) : den * oneOf den k s (rs.map fun r => pauliAt a b r.1 r.2) rest =
      (rsum rs fun r => (r.2 : Rat) * k (s.plus (markAt a b r.1))) + (den * rest - ((rs.map (·.2)).sum : Nat)) * k s := by
    induction rs generalizing rest with
    | nil => simp only [List.map_nil, oneOf, rsum_nil, List.sum_nil]; rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind
    | cons r rs ih =>
      have e := cancel (r.2 : Rat)
      rw [List.map_cons, oneOf, Rat.mul_add, ih, rsum_cons, List.map_cons, List.sum_cons, Rat.natCast_add, PauliFrame.hit_eq, frame_at]
      show (den : Rat) * ((r.2 : Rat) / den * _) + (_ + (den * (rest - (r.2 : Rat) / den) - _) * _) = _
      grind
  have rest : ((den - (P.rates.map (·.2)).sum : Nat) : Rat) = den - ((P.rates.map (·.2)).sum : Nat) := by
    have : ((den - (P.rates.map (·.2)).sum : Nat) : Rat) + ((P.rates.map (·.2)).sum : Nat) = den := by exact_mod_cast Nat.sub_add_cancel le
    grind
  rw [AsFlips.faults, faults, ← table P.rates small, Rat.mul_one, ← rest]
  have last := rsum_unit (n := 16) (c := 0) (by decide) fun i => ((den - (P.rates.map (·.2)).sum : Nat) : Rat) * k (s.plus (markAt a b i))
  rw [zero, PauliFrame.plus_none] at last
  rw [← last, ← rsum_add]
  refine rsum_congr fun i _ => ?_
  rw [rateAt, Rat.natCast_add, Rat.add_mul]
  congr 1
  cases i with
  | zero => rw [if_pos rfl, Rat.one_mul]; rfl
  | succ i => rw [if_neg (by omega), Rat.zero_mul]; exact Rat.zero_mul _

/-- **An operation that passes the check has the noise of its flips and something more.** -/
theorem ok_sound {P : AsFlips} {den den' : Nat} (h : P.ok den den' = true) (a b : Nat) :
    More den [.noise (P.faults a b)] den' (P.block a b) := by
  simp only [ok, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨pos, pos'⟩, scale⟩, small⟩, le⟩, flips⟩, h⟩ := h
  rw [run_eq, List.all_eq_true] at h
  have table (k : PauliFrame → Rat) (s : PauliFrame) :
      (P.scale : Rat) * (den * oneOf den k s (P.faults a b) 1) =
        (den' : Rat) ^ P.flips.length * comb a b P.left (outcome den' k (P.block a b)) s := by
    rw [← comb_rates P pos small le, block, ← comb_flips pos' a b P.flips flips, ← rsum_mul, comb]
    refine rsum_congr fun i hi => ?_
    rw [Nat.eq_of_beq_eq_true (h i (places_eq ▸ hi)), Rat.natCast_mul, Rat.mul_assoc]
  have total : (P.scale : Rat) * den = (den' : Rat) ^ P.flips.length * rsum (List.range 16) fun i => (P.left.getD i 0 : Rat) := by
    have one (den : Nat) (ops : List Op) : outcome den (fun _ => 1) ops = fun _ => 1 := by
      have fault (s : PauliFrame) (l : List Fault) (rest : Rat) : oneOf den (fun _ => 1) s l rest = rest := by
        induction l generalizing rest with
        | nil => rw [oneOf, Rat.mul_one]
        | cons a l ih => rw [oneOf, ih]; grind
      induction ops with
      | nil => rfl
      | cons op ops ih =>
        funext s
        cases op with
        | noise l => rw [outcome, ih, fault]
        | _ => rw [outcome, ih] <;> nofun
    have := table (fun _ => 1) .none
    have e := congrFun (one den [.noise (P.faults a b)]) .none
    rw [outcome, funext fun s => show outcome den (fun _ => (1 : Rat)) [] s = 1 from rfl] at e
    rw [e, one, comb] at this
    simpa [Rat.mul_one] using this
  generalize hT : rsum (List.range 16) (fun i => (P.left.getD i 0 : Rat)) = T at total
  have sd : (P.scale : Rat) * den ≠ 0 := by exact_mod_cast Nat.ne_of_gt (Nat.mul_pos scale pos)
  have T0 : T ≠ 0 := fun e => sd (by rw [total, e, Rat.mul_zero])
  have Tpos : 0 ≤ T := hT ▸ rsum_nonneg fun _ _ => Rat.natCast_nonneg
  have quiet (t : PauliFrame) : ∀ fs : List (Nat × Nat), carry (fs.map fun r => .noise [pauliAt a b r.1 r.2]) t = t := fun fs => by
    induction fs with
    | nil => rfl
    | cons f fs ih => exact ih
  refine ⟨(List.range 16).map fun i => ((P.left.getD i 0 : Rat) * T⁻¹, markAt a b i), fun x hx => ?_, ?_, fun f s => ?_⟩
  · obtain ⟨i, -, rfl⟩ := List.mem_map.1 hx
    exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by grind)))
  · rw [rsum_map, rsum_congr (g := fun i => T⁻¹ * (P.left.getD i 0 : Rat)) fun i _ => Rat.mul_comm _ _, rsum_mul, hT, Rat.mul_comm]
    exact Rat.mul_inv_cancel _ T0
  · have t := table f s
    show oneOf den (outcome den f []) s (P.faults a b) 1 = _
    have e : (rsum ((List.range 16).map fun i => ((P.left.getD i 0 : Rat) * T⁻¹, markAt a b i)) fun x =>
        x.1 * outcome den' (fun u => f (u.plus x.2)) (P.block a b) s) = T⁻¹ * comb a b P.left (outcome den' f (P.block a b)) s := by
      rw [rsum_map, comb, ← rsum_mul]
      refine rsum_congr fun i _ => ?_
      rw [outcome_plus, block, quiet]
      grind
    rw [e]
    have inv := Rat.mul_inv_cancel _ T0
    generalize comb a b P.left (outcome den' f (P.block a b)) s = c at t
    have t : (P.scale : Rat) * den * oneOf den f s (P.faults a b) 1 = (den' : Rat) ^ P.flips.length * c := by rw [Rat.mul_assoc]; exact t
    have key : (P.scale : Rat) * den * oneOf den f s (P.faults a b) 1 = (P.scale : Rat) * den * (T⁻¹ * c) := by
      rw [t, total]; grind
    have i2 := Rat.mul_inv_cancel _ sd
    calc oneOf den f s (P.faults a b) 1 = ((P.scale : Rat) * den)⁻¹ * ((P.scale : Rat) * den * oneOf den f s (P.faults a b) 1) := by grind
      _ = T⁻¹ * c := by rw [key]; grind

end AsFlips

/-! ## Two circuits side by side -/

/-- What is left of a list behind these operations. -/
def behind : List Op → List Op → Option (List Op)
  | [], l => some l
  | _ :: _, [] => none
  | op :: ops, op' :: l => if op = op' then behind ops l else none

/-- One operation, and what is left of the other circuit and of the hints behind it.  A fault may be missing or less likely there. -/
def scatterStep (den den' : Nat) (Ps : List AsFlips) (op : Op) (ops' : List Op) (hints : List (Nat × Nat × Nat)) :
    Option (List Op × List (Nat × Nat × Nat)) :=
  match op with
  | .noise [a] =>
    let drop := if a.p ≤ den then some (ops', hints) else none
    match ops' with
    | .noise [a'] :: rest =>
      if (a'.p * den ≤ a.p * den' ∧ a.p * den' + a'.p * den ≤ den * den' ∧ 2 * a'.p < den') ∧ a'.x = a.x ∧ a'.z = a.z ∧ a'.m = a.m
      then some (rest, hints) else drop
    | _ => drop
  | .noise l => match hints with
    | (i, a, b) :: hints => match Ps[i]? with
      | some P => if l = P.faults a b then (behind (P.block a b) ops').map (·, hints) else none
      | none => none
    | [] => none
  | op => match ops' with
    | op' :: rest => if op = op' then some (rest, hints) else none
    | [] => none

/-- **The check that the operations `ops'` are the operations `ops` with independent flips.**  `hints` has the number of the
pattern and the two qubits for each noisy operation with several faults. -/
def scatterOk (den den' : Nat) (Ps : List AsFlips) : List Op → List Op → List (Nat × Nat × Nat) → Bool
  | [], ops', _ => ops'.isEmpty
  | op :: ops, ops', hints => match scatterStep den den' Ps op ops' hints with
    | some (rest, hints) => scatterOk den den' Ps ops rest hints
    | none => false

private theorem behind_eq {ops l rest : List Op} (h : behind ops l = some rest) : l = ops ++ rest := by
  induction ops generalizing l with
  | nil => exact Option.some.inj h
  | cons op ops ih => cases l with
    | nil => cases h
    | cons op' l =>
      rw [behind] at h
      split at h
      · next e => rw [e, ih h]; rfl
      · cases h

private theorem step_sound {den den' : Nat} (pos : 0 < den) (pos' : 0 < den') {Ps : List AsFlips}
    (patterns : ∀ P ∈ Ps, P.ok den den' = true)
    {op : Op} {ops' : List Op} {hints : List (Nat × Nat × Nat)} {r : List Op × List (Nat × Nat × Nat)}
    (h : scatterStep den den' Ps op ops' hints = some r) : ∃ block, ops' = block ++ r.1 ∧ More den [op] den' block := by
  have drop {a : Fault} {x : Option (List Op × List (Nat × Nat × Nat))} (e : (if a.p ≤ den then some (ops', hints) else none) = x)
      (h : x = some r) : ∃ block, ops' = block ++ r.1 ∧ More den [.noise [a]] den' block := by
    subst e
    split at h
    · next le => cases h; exact ⟨[], rfl, More.drop pos le⟩
    · cases h
  unfold scatterStep at h
  split at h
  · dsimp only at h
    split at h
    · split at h
      · next c =>
        cases h
        exact ⟨[_], rfl, More.weaker pos pos' c.1.1 c.1.2.1 c.1.2.2 c.2.1 c.2.2.1 c.2.2.2⟩
      · exact drop rfl h
    · exact drop rfl h
  · split at h
    · split at h
      · next P hP =>
        split at h
        · next l =>
          obtain ⟨rest, hr, e⟩ := Option.map_eq_some_iff.1 h
          subst e
          exact ⟨_, behind_eq hr, l ▸ AsFlips.ok_sound (patterns P (List.mem_of_getElem? hP)) _ _⟩
        · cases h
      · cases h
    · cases h
  · next _ noisy =>
    split at h
    · split at h
      · next e =>
        cases h
        exact ⟨[_], rfl, e ▸ More.gate fun l hl => noisy l hl⟩
      · cases h
    · cases h

theorem scatter_sound {den den' : Nat} (pos : 0 < den) (pos' : 0 < den') {Ps : List AsFlips} (patterns : ∀ P ∈ Ps, P.ok den den' = true)
    {ops ops' : List Op} {hints : List (Nat × Nat × Nat)} (h : scatterOk den den' Ps ops ops' hints = true) : More den ops den' ops' := by
  induction ops generalizing ops' hints with
  | nil =>
    rw [scatterOk, List.isEmpty_iff] at h
    rw [h]; exact .of_same fun _ _ => rfl
  | cons op ops ih =>
    rw [scatterOk] at h
    split at h
    · next rest hints e =>
      obtain ⟨block, eq, more⟩ := step_sound pos pos' patterns e
      rw [eq]
      exact more.append (ih h)
    · cases h

end LerProof
