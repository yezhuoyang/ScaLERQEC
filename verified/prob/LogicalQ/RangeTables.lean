import LogicalQ.RangeNear
import LogicalQ.StepsNear
/-!
# How many ways there are with `k` errors

The kernel keeps, for each pattern `v` of the bits that count and each `k ≤ M`, in how many ways `k` errors flip `v` together: `M + 1` tables with `2^n` entries, each table in one number.
One more place with the errors `(e, share)` changes them to

    newₖ(v) = oldₖ(v) + Σ share · oldₖ₋₁(v ⊕ e).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Finset Noise
open LerProof hiding Fault Circuit
open DecoderProof (tot Graph Edge)
open Syndromes hiding Kind

/-- A place: the share of what flips nothing, and what the errors flip, each with its share -/
abbrev Row := ℕ × List (ℕ × ℕ)

/-- One more error, together with the one that flips the same -/
def putFlip (e k : ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => [(e, k)]
  | a :: c => if a.1 = e then (e, a.2 + k) :: c else a :: putFlip e k c
/-- The errors that flip something -/
def merged (l : List (ℕ × ℕ)) : List (ℕ × ℕ) := l.foldr (fun a s => if a.1 = 0 then s else putFlip a.1 a.2 s) []
/-- The share of those that flip nothing -/
def idle (l : List (ℕ × ℕ)) : ℕ := (l.map fun a => if a.1 = 0 then a.2 else 0).sum
/-- A place, where only the bits `π` are looked at -/
def seenRow (π : ℕ → ℕ) (r : Row) : Row := let l := r.2.map fun a => (π a.1, a.2); (r.1 + idle l, merged l)

/-- What is looked at of the bits `v`: the first `D` are those that the decoder gets, and then comes the value -/
noncomputable def glimpse (sel : List ℕ) (D v : ℕ) : ℕ := look sel (Nat.mod v (Nat.pow 2 D)) (Nat.shiftRight v D)

section kernel
/-- `f n`, where the kernel computes `n` first and keeps one copy of it -/
noncomputable def touch (n : ℕ) (f : ℕ → Bool) : Bool := Nat.ble 0 n &&! f n

/-- `Syndromes.turn`, `shares`, `least` and `light` with fewer copies of the large numbers -/
noncomputable def turn' (w n e : ℕ) : ℕ → (ℕ → Bool) → Bool :=
  Nat.rec (fun P k => k P) (fun b ih P k => if! (Nat.beq (Nat.mod (Nat.shiftRight e b) 2) 0) then (ih P k) else (touch (Vec.flip w n b P) fun P => ih P k)) n
noncomputable def shares' (w n P : ℕ) (c : Place) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (fun T k => k T) (fun a _ ih T k => if! (Nat.blt a.2 (Nat.pow 2 n)) then (turn' w n a.2 P fun Q => touch (Nat.add T (Nat.mul (Nat.mul 1 a.1) Q)) fun T => ih T k) else false) c
noncomputable def least' (w n x y : ℕ) (k : ℕ → Bool) : Bool :=
  touch (lanesCmp w (Nat.pow 2 n) (rep w (Nat.pow 2 (Nat.sub w 1)) n) x y) fun c =>
    touch (Nat.add (Nat.land x (Nat.mul (Nat.sub (Nat.pow 2 w) 1) c)) (Nat.land y (Nat.mul (Nat.sub (Nat.pow 2 w) 1) (Nat.sub (rep w 1 n) c)))) k
noncomputable def light' (w : ℕ) (E : Place) : ℕ → ℕ → (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun n W k => k n W) (fun a _ ih n W k =>
    force (Nat.succ (Nat.log2 a.2)) fun m => if! (Nat.ble n m) then (if! (Nat.blt a.1 far) then (
      touch (Nat.add W (Nat.sub (rep w far m) (rep w far n))) fun W => turn' w m a.2 W fun U =>
        touch (Nat.add U (rep w a.1 m)) fun U => least' w m W U fun W => ih m W k) else false) else false) E
/-- The kernel computes these numbers once. -/
noncomputable def settle : List (ℕ × ℕ) → (List (ℕ × ℕ) → Bool) → Bool := List.rec (fun k => k []) fun a _ ih k => force a.1 fun x => force a.2 fun e => ih fun c => k ((x, e) :: c)
noncomputable def settleRows : List Row → (List Row → Bool) → Bool := List.rec (fun k => k []) fun r _ ih k => force r.1 fun b => settle r.2 fun c => ih fun T => k ((b, c) :: T)

/-- The errors of a place, as the kernel reads them -/
def kindOf (r : Row) : Place := let l := r.2.map fun a => (a.2, a.1); bif Nat.beq r.1 0 then l else (r.1, 0) :: l

/-- One more place: `old` is the table before the first one of `Ps`. -/
noncomputable def more (w n : ℕ) (c : Place) : List ℕ → ℕ → (List ℕ → Bool) → Bool :=
  List.rec (fun _ k => k []) fun P _ ih old k => shares' w n old c P fun Q => ih P fun Qs => k (Q :: Qs)

/-- The tables for `k = 0, …, M`, place after place, from the last one to the first -/
noncomputable def ways (w M : ℕ) (T : List Row) : (ℕ → List ℕ → Bool) → Bool :=
  List.rec (fun k => k 0 (1 :: List.replicate M 0)) (fun r _ ih k => ih fun n Ps => force (Nat.succ (topOf (kindOf r))) fun t => force (bif Nat.ble n t then t else n) fun m =>
    more w m (kindOf r) Ps 0 fun Qs => k m Qs) T

/-- **The check**: `lo` and `hi` are the sums over all patterns with a sure answer that is another one than that of the errors, and over all without one that is the same. -/
noncomputable def sums (w b κ M : ℕ) (sel : List ℕ) (G₁ G₂ : Graph) (T : List Row) (lo hi : List ℕ) : Bool :=
  force (Nat.succ sel.length) fun N => Nat.ble 43 w &&! Nat.ble (Nat.add κ 1) far &&! Nat.ble (Nat.pow 2 b) far &&! force (scope sel) fun mask =>
    gather sel mask G₁ fun A => gather sel mask G₂ fun A' => light' w A 0 0 fun n W => Nat.beq n N &&! light' w A' 0 0 fun m W' => Nat.beq m N &&!
    turn' w N 1 W fun F => turn' w N 1 W' fun F' => touch (rep w (Nat.pow 2 (Nat.sub w 1)) N) fun H =>
    touch (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N)) fun R =>
    touch (Nat.land (lanesCmp w (Nat.pow 2 N) H (Nat.add R (rep w (Nat.add κ 1) N)) F') (lanesCmp w (Nat.pow 2 N) H W (Nat.add F R))) fun Y =>
    turn' w N 1 Y fun Y' => touch (Nat.sub (rep w 1 N) Y) fun Z => ways w M T fun k Ps => Nat.ble k N &&! decide (Ps.map (pick w · Y') = lo) &&! decide (Ps.map (pick w · Z) = hi)
end kernel

/-! ## What it means -/
section sound
open Polynomial

theorem touch_eq (n : ℕ) (f : ℕ → Bool) : touch n f = f n := by
  show @Bool.rec (fun _ => Bool) false (f n) (Nat.ble 0 n) = _
  rw [Nat.ble_eq_true_of_le (Nat.zero_le n)]

theorem turn_eq (w n e P : ℕ) (k : ℕ → Bool) : turn' w n e P k = turn (wide w) n e P k := by
  simp only [turn', turn, touch_eq, LerProof.force_eq]
theorem shares_eq (w n P : ℕ) (c : Place) : ∀ (A : ℕ) (k : ℕ → Bool), shares' w n P c A k = shares (wide w) n P c A k := by
  induction c with
  | nil => intro A k; rfl
  | cons a c ih =>
    intro A k
    show @Bool.rec (fun _ => Bool) false (turn' w n a.2 P fun Q => touch (Nat.add A (Nat.mul (Nat.mul 1 a.1) Q)) fun T => shares' w n P c T k) (Nat.blt a.2 (Nat.pow 2 n)) =
      @Bool.rec (fun _ => Bool) false (turn (wide w) n a.2 P fun Q => LerProof.force (Nat.add A (Nat.mul (Nat.mul 1 a.1) Q)) fun T => shares (wide w) n P c T k) (Nat.blt a.2 (Nat.pow 2 n))
    rw [turn_eq]; simp only [touch_eq, LerProof.force_eq, ih]
theorem least_eq (w n x y : ℕ) (k : ℕ → Bool) : least' w n x y k = least (wide w) n x y k := by
  simp only [least', least, touch_eq, LerProof.force_eq]
theorem light_eq (w : ℕ) (E : Place) : ∀ (n W : ℕ) (k : ℕ → ℕ → Bool), light' w E n W k = light (wide w) E n W k := by
  induction E with
  | nil => intro n W k; rfl
  | cons a E ih =>
    intro n W k
    show (LerProof.force (Nat.succ (Nat.log2 a.2)) fun m => @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (
      touch (Nat.add W (Nat.sub (rep w far m) (rep w far n))) fun W => turn' w m a.2 W fun U =>
        touch (Nat.add U (rep w a.1 m)) fun U => least' w m W U fun W => light' w E m W k) (Nat.blt a.1 far)) (Nat.ble n m)) =
      (LerProof.force (Nat.succ (Nat.log2 a.2)) fun m => @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false (
      LerProof.force (Nat.add W (Nat.sub (rep w far m) (rep w far n))) fun W => turn (wide w) m a.2 W fun U =>
        LerProof.force (Nat.add U (rep w a.1 m)) fun U => least (wide w) m W U fun W => light (wide w) E m W k) (Nat.blt a.1 far)) (Nat.ble n m))
    simp only [turn_eq, touch_eq, LerProof.force_eq, least_eq, ih]

theorem settle_eq (l : List (ℕ × ℕ)) : ∀ k, settle l k = k l := by
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih =>
    intro k
    show (LerProof.force a.1 fun x => LerProof.force a.2 fun e => settle l fun c => k ((x, e) :: c)) = _
    simp only [LerProof.force_eq, ih]
theorem settleRows_eq (T : List Row) : ∀ k, settleRows T k = k T := by
  induction T with
  | nil => exact fun _ => rfl
  | cons r T ih =>
    intro k
    show (LerProof.force r.1 fun b => settle r.2 fun c => settleRows T fun T => k ((b, c) :: T)) = _
    simp only [LerProof.force_eq, settle_eq, ih]

/-- **In how many ways `k` errors at the places `T` flip `v` together**, with their shares -/
noncomputable def count (T : List Row) (k v : ℕ) : ℕ := (weight (rowsAt (Polynomial.X : ℕ[X]) T) v).coeff k
/-- The table before this one: there is none before the first. -/
noncomputable def before (T : List Row) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, v => count T k v

theorem brought_sum' (f : ℕ → ℕ) (c : Place) (v : ℕ) : brought f c v = (c.map fun a => a.1 * f (v ^^^ a.2)).sum := by
  induction c with
  | nil => rfl
  | cons a c ih => simp [brought, ← ih]

theorem count_cons (r : Row) (T : List Row) (k v : ℕ) : count (r :: T) k v = count T k v + brought (before T k) (kindOf r) v := by
  have kind : brought (before T k) (kindOf r) v = r.1 * before T k v + (r.2.map fun a => a.2 * before T k (v ^^^ a.1)).sum := by
    rw [brought_sum', kindOf]
    cases h : Nat.beq r.1 0
    · simp [List.map_map, Function.comp_def]
    · rw [show r.1 = 0 from Nat.eq_of_beq_eq_true h]; simp [List.map_map, Function.comp_def]
  have step : weight (rowsAt (Polynomial.X : ℕ[X]) (r :: T)) v = weight (rowsAt Polynomial.X T) v + ((r.1 : ℕ[X]) * Polynomial.X * weight (rowsAt Polynomial.X T) v + (r.2.map fun a => (a.2 : ℕ[X]) * Polynomial.X * weight (rowsAt Polynomial.X T) (v ^^^ a.1)).sum) := by
    simp only [rowsAt, List.map_cons, Noise.weight, List.map_map, Function.comp_def, add_mul, one_mul]; ring
  rw [kind, count, step, coeff_add, coeff_add, coeff_list_sum, List.map_map]
  refine congrArg₂ _ rfl ?_
  cases k with
  | zero =>
    have zero (a : ℕ) (Q : ℕ[X]) : ((a : ℕ[X]) * Polynomial.X * Q).coeff 0 = 0 := by simp
    simp [before, Function.comp_def]
  | succ k =>
    have shift (a : ℕ) (Q : ℕ[X]) : ((a : ℕ[X]) * Polynomial.X * Q).coeff (k + 1) = a * Q.coeff k := by
      rw [mul_assoc, ← C_eq_natCast, coeff_C_mul, coeff_X_mul, Nat.cast_id]
    simp only [Function.comp_def, shift, before, count]

theorem count_far {T : List Row} {n : ℕ} (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) : ∀ {k v : ℕ}, 2 ^ n ≤ v → count T k v = 0 := by
  induction T with
  | nil => intro k v hv; have : v ≠ 0 := by have := Nat.two_pow_pos n; omega
           simp [count, rowsAt, Noise.weight, this]
  | cons r T ih =>
    intro k v hv
    obtain ⟨hr, small⟩ := List.forall_mem_cons.1 small
    have ih := @ih small
    have none : ∀ u, 2 ^ n ≤ u → before T k u = 0 := fun u hu => by cases k with
      | zero => rfl
      | succ k => exact ih hu
    rw [count_cons, ih hv, Nat.zero_add, brought_sum']
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
    have low : a.2 < 2 ^ n := by
      have flips : ∀ a ∈ r.2.map fun a => (a.2, a.1), a.2 < 2 ^ n := fun a ha => by obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact hr b hb
      rw [kindOf] at ha
      cases h : Nat.beq r.1 0 <;> rw [h] at ha
      · rcases List.mem_cons.1 ha with rfl | ha
        · exact Nat.two_pow_pos n
        · exact flips a ha
      · exact flips a ha
    rw [none _ (Nat.le_of_not_lt fun lt => absurd (Nat.xor_lt_two_pow lt low) (by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; omega)), Nat.mul_zero]

theorem mass_kind (r : Row) : mass (kindOf r) = r.1 + (r.2.map (·.2)).sum := by
  rw [mass_sum, kindOf]
  cases h : Nat.beq r.1 0
  · simp [List.map_map, Function.comp_def]
  · rw [show r.1 = 0 from Nat.eq_of_beq_eq_true h]; simp [List.map_map, Function.comp_def]

/-- The tables from number `i` on -/
def Planes (w n : ℕ) (T : List Row) : ℕ → List ℕ → Prop
  | _, [] => True
  | i, P :: Ps => Packs w (2 ^ n) P (count T i) ∧ Planes w n T (i + 1) Ps

variable {w m : ℕ}

theorem count_le {T : List Row} (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) (k v : ℕ) : count T k v ≤ T.length.choose k * m ^ k := by
  have := (polyOf_under full {v}).coeff_le k
  rwa [polyOf, sum_singleton] at this

theorem more_sound {n : ℕ} {r : Row} {T : List Row} (hw : 0 < w) (all : r.1 + (r.2.map (·.2)).sum = m) (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) :
    ∀ {Ps : List ℕ} {i old : ℕ} {k : List ℕ → Bool}, (∀ j < i + Ps.length, (T.length + 1).choose j * m ^ j < 2 ^ w) → Packs w (2 ^ n) old (before T i) → Planes w n T i Ps →
      more w n (kindOf r) Ps old k = true → ∃ Qs, Planes w n (r :: T) i Qs ∧ Qs.length = Ps.length ∧ k Qs = true
  | [], i, old, k, _, _, _, ok => ⟨[], trivial, rfl, ok⟩
  | P :: Ps, i, old, k, room, hold, planes, ok => by
    change (shares' w n old (kindOf r) P fun Q => more w n (kindOf r) Ps P fun Qs => k (Q :: Qs)) = true at ok
    rw [shares_eq] at ok
    obtain ⟨here, planes⟩ := planes
    have here' := room i (by simp)
    obtain ⟨b, hb, sum⟩ : ∃ b, (∀ v, before T i v ≤ b) ∧ T.length.choose i * m ^ i + 1 * (mass (kindOf r) * b) < 2 ^ w := by
      cases i with
      | zero => exact ⟨0, fun _ => le_rfl, by simpa using here'⟩
      | succ i =>
        refine ⟨T.length.choose i * m ^ i, fun v => count_le full i v, lt_of_eq_of_lt ?_ here'⟩
        rw [mass_kind, all, Nat.choose_succ_succ]; ring
    obtain ⟨-, Q, hQ, ok⟩ := shares_sound (L := wide w) hw hold hb (kindOf r) here (count_le full i) sum ok
    obtain ⟨Qs, planes, length, ok⟩ := more_sound hw all full (i := i + 1) (Ps := Ps) (old := P) (fun j hj => room j (by simp at hj ⊢; omega)) here planes ok
    exact ⟨Q :: Qs, ⟨hQ.congr fun v _ => by rw [count_cons]; show _ + 1 * _ = _; rw [Nat.one_mul], planes⟩, by simp [length], ok⟩

theorem Planes.grow {n n' : ℕ} {T : List Row} (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) (hn : n ≤ n') : ∀ {Ps : List ℕ} {i : ℕ}, Planes w n T i Ps → Planes w n' T i Ps
  | [], _, _ => trivial
  | P :: Ps, i, h => ⟨fun j => by
      have grow := Nat.pow_le_pow_right (n := 2) two_pos hn
      rw [h.1 j]
      by_cases hj : j < 2 ^ n
      · rw [if_pos hj, if_pos (by omega)]
      · rw [if_neg hj, count_far small (by omega), ite_self], h.2.grow small hn⟩

/-- **The kernel counts what `count` says.** -/
theorem ways_sound {M : ℕ} (hw : 0 < w) : ∀ {T : List Row} {k : ℕ → List ℕ → Bool}, (∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) → (∀ j ≤ M, T.length.choose j * m ^ j < 2 ^ w) →
    ways w M T k = true → ∃ n Ps, (∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) ∧ Planes w n T 0 Ps ∧ Ps.length = M + 1 ∧ k n Ps = true
  | [], k, _, _, ok => by
    refine ⟨0, 1 :: List.replicate M 0, fun r hr => absurd hr List.not_mem_nil, ⟨fun j => ?_, ?_⟩, by simp, ok⟩
    · have : lane w 1 j = if j = 0 then 1 else 0 := by simpa using lane_single (k := w) (c := 1) (Nat.one_lt_two_pow hw.ne') 0 j
      rw [this]
      by_cases h : j = 0 <;> simp [h, count, rowsAt, Noise.weight]
    · have zero : ∀ M i, 0 < i → Planes w 0 [] i (List.replicate M 0) := by
        intro M
        induction M with
        | zero => exact fun _ _ => trivial
        | succ M ih =>
          intro i hi
          refine ⟨fun j => ?_, ih (i + 1) (Nat.succ_pos i)⟩
          have : count [] i j = 0 := by simp only [count, rowsAt, List.map_nil, Noise.weight]; split_ifs <;> simp [coeff_one, hi.ne']
          rw [this]; simp [lane]
      exact zero M 1 Nat.one_pos
  | r :: T, k, full, room, ok => by
    change (ways w M T fun n Ps => LerProof.force (Nat.succ (topOf (kindOf r))) fun t => LerProof.force (bif Nat.ble n t then t else n) fun m => more w m (kindOf r) Ps 0 fun Qs => k m Qs) = true at ok
    obtain ⟨all, full⟩ := List.forall_mem_cons.1 full
    obtain ⟨n, Ps, small, planes, length, ok⟩ := ways_sound hw full (fun j hj => lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.choose_le_choose j (Nat.le_succ _))) (room j hj)) ok
    rw [force_true, force_true] at ok
    set n' := bif Nat.ble n (Nat.succ (topOf (kindOf r))) then Nat.succ (topOf (kindOf r)) else n with hn'
    have le : n ≤ n' ∧ topOf (kindOf r) + 1 ≤ n' := by
      rw [hn']; cases h : Nat.ble n (Nat.succ (topOf (kindOf r)))
      · have : ¬ n ≤ topOf (kindOf r) + 1 := fun le => by rw [Nat.ble_eq_true_of_le le] at h; cases h
        exact ⟨le_rfl, by show topOf (kindOf r) + 1 ≤ n; omega⟩
      · exact ⟨Nat.ble_eq ▸ h, le_rfl⟩
    obtain ⟨Qs, planes, length', ok⟩ := more_sound hw all full (n := n') (fun j hj => room j (by omega)) (fun j => by simp [before, lane]) (planes.grow small le.1) ok
    refine ⟨n', Qs, List.forall_mem_cons.2 ⟨fun a ha => ?_, fun r hr a ha => (small r hr a ha).trans_le (Nat.pow_le_pow_right two_pos le.1)⟩, planes, length'.trans length, ok⟩
    have : (a.2, a.1) ∈ kindOf r := by
      have := List.mem_map_of_mem (f := fun a : ℕ × ℕ => (a.2, a.1)) ha
      rw [kindOf]; cases Nat.beq r.1 0
      · exact List.mem_cons_of_mem _ this
      · exact this
    exact (topOf_lt _ _ this).trans_le (Nat.pow_le_pow_right two_pos le.2)

/-- **What is picked are the coefficients** of the event `on`. -/
theorem planes_pick {n N y : ℕ} {T : List Row} (hw : 0 < w) (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) (hn : n ≤ N) (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) {on : ℕ → Prop} [DecidablePred on]
    (hy : Packs w (2 ^ N) y fun v => if on v then 1 else 0) : ∀ {Ps : List ℕ} {i : ℕ}, (∀ j < i + Ps.length, T.length.choose j * m ^ j < 2 ^ w - 1) → Planes w n T i Ps →
      Ps.map (pick w · y) = (List.range' i Ps.length).map (polyOf T ((range (2 ^ N)).filter on)).coeff
  | [], _, _, _ => rfl
  | P :: Ps, i, room, h => by
    rw [List.map_cons, List.length_cons, List.range'_succ, List.map_cons, planes_pick hw small hn full hy (fun j hj => room j (by simp at hj ⊢; omega)) h.2]
    refine congrArg (· :: _) ?_
    have table : Packs w (2 ^ N) P (count T i) := (Planes.grow (Ps := [P]) (i := i) small hn ⟨h.1, trivial⟩).1
    have keep := (table.keep hy fun j _ => by split <;> omega).congr (g := fun v => if on v then count T i v else 0) fun j _ => by
      dsimp only; by_cases h : on j <;> simp [h]
    have tots : ∀ (m : ℕ) (f : ℕ → ℕ), tot m f = ∑ v ∈ range m, f v := fun m f => by
      induction m with
      | zero => rfl
      | succ m ih => rw [tot, ih, sum_range_succ, Nat.add_comm]
    have value : tot (2 ^ N) (fun v => if on v then count T i v else 0) = (polyOf T ((range (2 ^ N)).filter on)).coeff i := by
      rw [tots, polyOf, finset_sum_coeff, Finset.sum_filter]; rfl
    have less : tot (2 ^ N) (fun v => if on v then count T i v else 0) < 2 ^ w - 1 := by
      rw [value]; exact ((polyOf_under full _).coeff_le i).trans_lt (room i (by simp))
    exact (keep.sum hw less).trans value

/-! ### The edges with their two whole numbers and their weight -/

/-- The edges of `G`, with the whole numbers `l` and the weights `ρ` -/
noncomputable def priced (G : Graph) (l : List (ℕ × ℕ)) (ρ : ℕ → ℝ) (k : ℕ) : List Priced₂ := (G.zip (l.zipIdx k)).map fun x => ⟨x.1, x.2.1.1, x.2.1.2, ρ x.2.2⟩

theorem priced_graph : ∀ {G : Graph} {l : List (ℕ × ℕ)} (ρ : ℕ → ℝ) (k : ℕ), G.length = l.length → (priced G l ρ k).map (·.g) = G
  | [], [], _, _, _ => rfl
  | g :: G, a :: l, ρ, k, h => congrArg (g :: ·) (priced_graph ρ (k + 1) (by simpa using h))
theorem priced_weighs : ∀ {G : Graph} {l : List (ℕ × ℕ)} (ρ : ℕ → ℝ) (k : ℕ) (x : DecoderProof.Choice), G.length = l.length →
    weighs (priced G l ρ k) x = ((G.zipIdx k).map fun e => if x (e.2 - k) then ρ e.2 else 0).sum
  | [], [], _, _, _, _ => rfl
  | g :: G, a :: l, ρ, k, x, h => by
    show (if x 0 then ρ k else 0) + weighs (priced G l ρ (k + 1)) _ = _
    rw [priced_weighs ρ (k + 1) _ (by simpa using h), List.zipIdx_cons, List.map_cons, List.sum_cons, Nat.sub_self]
    refine congrArg _ (congrArg _ (List.map_congr_left fun e he => ?_))
    have := (List.mem_zipIdx he).1
    rw [show e.2 - (k + 1) + 1 = e.2 - k by omega]
theorem priced_mem {G : Graph} {l : List (ℕ × ℕ)} {ρ : ℕ → ℝ} {h : Priced₂} (hh : h ∈ priced G l ρ 0) : ∃ e ∈ l.zipIdx, h.lo = e.1.1 ∧ h.hi = e.1.2 ∧ h.r = ρ e.2 := by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hh
  exact ⟨x.2, (List.of_mem_zip hx).2, rfl, rfl, rfl⟩
theorem priced_length {G : Graph} {l : List (ℕ × ℕ)} (ρ : ℕ → ℝ) (k : ℕ) (h : G.length = l.length) : (priced G l ρ k).length = l.length := by
  simp [priced, h]
theorem priced_his : ∀ {G : Graph} {l : List (ℕ × ℕ)} (ρ : ℕ → ℝ) (k : ℕ), G.length = l.length → (priced G l ρ k).map (·.hi) = l.map (·.2)
  | [], [], _, _, _ => rfl
  | g :: G, a :: l, ρ, k, h => congrArg (a.2 :: ·) (priced_his ρ (k + 1) (by simpa using h))
theorem priced_kind (sel : List ℕ) (f : ℕ × ℕ → ℕ) : ∀ {G : Graph} {l : List (ℕ × ℕ)} (ρ : ℕ → ℝ) (k : ℕ), G.length = l.length →
    ((refined G (l.map f)).filter (inner sel)).map (fun g => (g.w, look sel g.dets g.obs)) = ((priced G l ρ k).filter fun h => inner sel h.g).map fun h => (f (h.lo, h.hi), look sel h.g.dets h.g.obs)
  | [], [], _, _, _ => rfl
  | g :: G, a :: l, ρ, k, h => by
    have ih := priced_kind sel f (G := G) (l := l) ρ (k + 1) (by simpa using h)
    show (List.filter (inner sel) (({ g with w := f a } : Edge) :: refined G (l.map f))).map _ = (List.filter _ ((⟨g, a.1, a.2, ρ k⟩ : Priced₂) :: priced G l ρ (k + 1))).map _
    by_cases h : inner sel g = true
    · rw [List.filter_cons_of_pos (a := { g with w := f a }) (p := inner sel) h, List.filter_cons_of_pos (a := (⟨g, a.1, a.2, ρ k⟩ : Priced₂)) (p := fun h => inner sel h.g) h, List.map_cons, List.map_cons, ih]; rfl
    · rw [List.filter_cons_of_neg (a := { g with w := f a }) (p := inner sel) h, List.filter_cons_of_neg (a := (⟨g, a.1, a.2, ρ k⟩ : Priced₂)) (p := fun h => inner sel h.g) h, ih]

/-- **The answer `l` is sure for `v = (s, l)`**, from the two tables. -/
def Sure (w b κ W W' v : ℕ) : Prop := lane w W v % 2 ^ b + κ < lane w W' (v ^^^ 1) ∧ lane w W v - lane w W v % 2 ^ b ≤ lane w W (v ^^^ 1)
instance {w b κ W W' : ℕ} : DecidablePred (Sure w b κ W W') := fun _ => inferInstanceAs (Decidable (_ ∧ _))

/-- **What a sure answer means**, for all weights `ρ` between the whole numbers: a set of edges that is at most `δ` heavier than any other one with the same syndrome gives this answer. -/
def Means (G : Graph) (sel : List ℕ) (l : List (ℕ × ℕ)) (K κ : ℕ) (S : ℕ → Prop) : Prop :=
  ∀ (ρ : ℕ → ℝ) (μ δ : ℝ), 0 ≤ μ → (∀ e ∈ l.zipIdx, (e.1.1 : ℝ) + μ ≤ K * ρ e.2 ∧ K * ρ e.2 ≤ e.1.2 + μ) → K * δ ≤ κ → ∀ s c, c < 2 → S (look sel s c) → ∀ x, G.syndrome x = s → G.observables x < 2 →
    (∀ y, G.syndrome y = s → (G.zipIdx.map fun e => if x e.2 then ρ e.2 else 0).sum ≤ (G.zipIdx.map fun e => if y e.2 then ρ e.2 else 0).sum + δ) → G.observables x = c

/-- **The check of the kernel.** -/
theorem sums_sound {G : Graph} {l : List (ℕ × ℕ)} {b κ K M : ℕ} {sel : List ℕ} {T : List Row} {lo hi : List ℕ} (length : G.length = l.length) (small : (l.map (·.2)).sum < 2 ^ b)
    (light : l.length * 2 ^ b + 2 ^ b ≤ far) (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) (room : ∀ k ≤ M, T.length.choose k * m ^ k < 2 ^ w - 1)
    (ok : sums w b κ M sel (refined G (l.map fun a => 2 ^ b + a.2)) (refined G (l.map (·.1))) T lo hi = true) :
    ∃ S : ℕ → Prop, ∃ _ : DecidablePred S, Means G sel l K κ S ∧ lo = (List.range (M + 1)).map (polyOf T ((range (2 ^ (sel.length + 1))).filter fun v => S (v ^^^ 1))).coeff ∧
      hi = (List.range (M + 1)).map (polyOf T ((range (2 ^ (sel.length + 1))).filter fun v => ¬ S v)).coeff := by
  rw [sums, force_true] at ok
  obtain ⟨wide', ok⟩ := if_true'.1 ok
  obtain ⟨hκ, ok⟩ := if_true'.1 ok
  obtain ⟨hb, ok⟩ := if_true'.1 ok
  have wide' : 43 ≤ w := Nat.ble_eq ▸ wide'
  have hκ : κ + 1 ≤ far := Nat.ble_eq ▸ hκ
  have hb : 2 ^ b ≤ far := Nat.ble_eq ▸ hb
  have hw : 0 < w := by omega
  rw [force_true] at ok
  obtain ⟨all, E, perm, ok⟩ := gather_perm sel _ ok
  obtain ⟨-, E', perm', ok⟩ := gather_perm sel _ ok
  rw [light_eq] at ok
  obtain ⟨n, W, least, ok⟩ := light_sound (L := wide w) wide' E least_start ok
  obtain ⟨hn, ok'⟩ := if_true'.1 ok
  clear ok
  obtain rfl : n = sel.length + 1 := Nat.eq_of_beq_eq_true hn
  rw [light_eq] at ok'
  obtain ⟨n, W', least', ok⟩ := light_sound (L := wide w) wide' E' least_start ok'
  obtain ⟨hn, ok'⟩ := if_true'.1 ok
  clear ok
  obtain rfl : n = sel.length + 1 := Nat.eq_of_beq_eq_true hn
  rw [List.append_nil] at least least'
  set N := sel.length + 1 with hN
  have one : (1 : ℕ) < 2 ^ N := Nat.one_lt_two_pow (Nat.succ_ne_zero _)
  have pW : Packs w (2 ^ N) W (lane w W) := packs_self least.lt
  have pW' : Packs w (2 ^ N) W' (lane w W') := packs_self least'.lt
  rw [turn_eq] at ok'
  obtain ⟨F, pF, ok⟩ := turn_sound (L := wide w) hw pW one ok'
  rw [turn_eq] at ok
  obtain ⟨F', pF', ok⟩ := turn_sound (L := wide w) hw pW' one ok
  rw [touch_eq, touch_eq, touch_eq, turn_eq] at ok
  have f₀ : far = 1099511627776 := rfl
  have half : 4 * far ≤ 2 ^ (w - 1) := Nat.le_trans (by decide : 4 * far ≤ 2 ^ 42) (Nat.pow_le_pow_right (by decide) (by omega))
  have whole : 2 ^ (w - 1) < 2 ^ w := Nat.pow_lt_pow_right (by decide) (by omega)
  have most (v : ℕ) : lane w W v ≤ far := least.most v
  have most' (v : ℕ) : lane w W' v ≤ far := least'.most v
  have pF : Packs w (2 ^ N) F fun v => lane w W (v ^^^ 1) := pF
  have pF' : Packs w (2 ^ N) F' fun v => lane w W' (v ^^^ 1) := pF'
  have pos := Nat.two_pow_pos b
  have pR : Packs w (2 ^ N) (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N)) fun v => lane w W v % 2 ^ b := fun j => by
    show lane w (W &&& rep w (2 ^ b - 1) N) j = _
    rw [lane_and, rep_eq, lane_fill (by omega)]
    split_ifs with hj
    · rw [Nat.and_two_pow_sub_one_eq_mod]
    · simp
  have low (v : ℕ) : lane w W v % 2 ^ b < far := (Nat.mod_lt _ pos).trans_le hb
  have pK : Packs w (2 ^ N) (rep w (Nat.add κ 1) N) fun _ => κ + 1 := rep_eq .. ▸ Packs.const (show κ + 1 < 2 ^ w by omega)
  have c₁ := Packs.cmp hw (pR.add pK fun j _ => show _ + (κ + 1) < 2 ^ w by have := low j; omega) pF' (fun j _ => show _ + (κ + 1) < _ by have := low j; omega) fun j _ => show lane w W' (j ^^^ 1) < _ by have := most' (j ^^^ 1); omega
  have c₂ := Packs.cmp hw pW (pF.add pR fun j _ => show lane w W (j ^^^ 1) + _ < 2 ^ w by have := low j; have := most (j ^^^ 1); omega) (fun j _ => show lane w W j < _ by have := most j; omega)
    fun j _ => show lane w W (j ^^^ 1) + _ < _ by have := low j; have := most (j ^^^ 1); omega
  set S := Sure w b κ W W' with hS
  have pY : Packs w (2 ^ N) (Nat.land (lanesCmp w (Nat.pow 2 N) (rep w (Nat.pow 2 (Nat.sub w 1)) N) (Nat.add (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N)) (rep w (Nat.add κ 1) N)) F')
      (lanesCmp w (Nat.pow 2 N) (rep w (Nat.pow 2 (Nat.sub w 1)) N) W (Nat.add F (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N))))) fun v => if S v then 1 else 0 := fun j => by
    rw [rep_eq w (Nat.pow 2 (Nat.sub w 1))]
    show lane w (lanesCmp w (2 ^ N) (fill w (2 ^ (w - 1)) (2 ^ N)) _ _ &&& lanesCmp w (2 ^ N) (fill w (2 ^ (w - 1)) (2 ^ N)) _ _) j = _
    rw [lane_and]
    refine (congrArg₂ (· &&& ·) (c₁ j) (c₂ j)).trans ?_
    by_cases hj : j < 2 ^ N
    · simp only [hj, if_true, hS, Sure]
      by_cases a : lane w W j % 2 ^ b + (κ + 1) ≤ lane w W' (j ^^^ 1) <;> by_cases c : lane w W j ≤ lane w W (j ^^^ 1) + lane w W j % 2 ^ b
      · rw [if_pos a, if_pos c, if_pos ⟨by omega, by omega⟩]; rfl
      · rw [if_pos a, if_neg c, if_neg fun h => c (by omega)]; rfl
      · rw [if_neg a, if_pos c, if_neg fun h => a (by omega)]; rfl
      · rw [if_neg a, if_neg c, if_neg fun h => a (by omega)]; rfl
    · simp [hj]
  generalize Nat.land (lanesCmp w (Nat.pow 2 N) (rep w (Nat.pow 2 (Nat.sub w 1)) N) (Nat.add (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N)) (rep w (Nat.add κ 1) N)) F')
      (lanesCmp w (Nat.pow 2 N) (rep w (Nat.pow 2 (Nat.sub w 1)) N) W (Nat.add F (Nat.land W (rep w (Nat.sub (Nat.pow 2 b) 1) N)))) = Y at pY ok
  obtain ⟨Y', pY', ok⟩ := turn_sound (L := wide w) hw pY one ok
  rw [touch_eq] at ok
  have pZ : Packs w (2 ^ N) (Nat.sub (rep w 1 N) Y) fun v => if ¬ S v then 1 else 0 :=
    ((rep_eq w 1 N ▸ Packs.const (by omega) : Packs w (2 ^ N) (rep w 1 N) fun _ => 1).sub pY fun j _ => by split <;> omega).congr fun j _ => by by_cases h : S j <;> simp [h]
  obtain ⟨n, Ps, flips, planes, count, ok⟩ := ways_sound hw full (fun j hj => (room j hj).trans_le (Nat.sub_le _ _)) ok
  obtain ⟨hn, ok⟩ := if_true'.1 ok
  obtain ⟨is, is'⟩ := if_true'.1 ok
  have hn : n ≤ N := Nat.ble_eq ▸ hn
  have room : ∀ j < 0 + Ps.length, T.length.choose j * m ^ j < 2 ^ w - 1 := fun j hj => room j (by omega)
  refine ⟨S, inferInstance, fun ρ μ δ μ0 between room s c hc sure x syndrome bit near => ?_, ?_, ?_⟩
  · have graph := priced_graph ρ 0 length
    have heavy (x : DecoderProof.Choice) : weighs (priced G l ρ 0) x = (G.zipIdx.map fun e => if x e.2 then ρ e.2 else 0).sum := by simpa using priced_weighs ρ 0 x length
    rw [priced_kind sel _ ρ 0 length] at perm perm'
    have inside : ∀ h ∈ priced G l ρ 0, (inner sel h.g = true ∧ h.g.obs < 2) ∨ (inner sel h.g = false ∧ h.g.dets &&& scope sel = 0 ∧ h.g.obs = 0) := fun h hh => by
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hh
      have : ({ y.1 with w := 2 ^ b + y.2.1.2 } : Edge) ∈ refined G (l.map fun a => 2 ^ b + a.2) := by
        rw [refined, List.zip_map_right, List.map_map]
        refine List.mem_map.2 ⟨(y.1, y.2.1), ?_, rfl⟩
        have := List.mem_map_of_mem (f := Prod.map id Prod.fst) hy
        rwa [← List.zip_map_right, List.zipIdx_map_fst] at this
      have := all _ this
      exact this
    have := Digits.sure (H := priced G l ρ 0) (b := b) (κ := κ) (K := K) (δ := δ) (L₁ := wide w) (L₂ := wide w) inside perm perm' least least'
      (by rw [priced_his ρ 0 length]; exact small) (by rw [priced_length ρ 0 length]; exact light) μ0
      (fun h hh => by obtain ⟨e, he, a, a', a''⟩ := priced_mem hh; rw [a, a', a'']; exact between e he) room hc (look_lt s c) sure.1 sure.2 (x := x)
      (by rw [graph]; exact syndrome) (by rw [graph]; exact bit) (by simp only [graph, heavy]; exact near)
    rwa [graph] at this
  · rw [← of_decide_eq_true is, planes_pick hw flips hn full pY' room planes, count, List.range_eq_range']
  · rw [← of_decide_eq_true is', planes_pick hw flips hn full pZ room planes, count, List.range_eq_range']
end sound
end LogicalQ.Digits
