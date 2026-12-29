import LerProof.Fixed
/-!
# Whether the detectors are fixed without noise, for a few of them at a time

`Circuit.fixedOk` goes through the whole circuit with all detectors in one number. For a large circuit these numbers do not fit into the memory. But most
detectors are about two rounds, and nothing before or behind these rounds changes them. Here the kernel takes some detectors at a time, and only the stretches of the
circuit that they are about. Behind this window nothing flips them, and nothing before it does, either.

`Circuit.fixedOk_of_windows` puts the windows together. Its result is the one of the whole pass, so all that follows stays the same.
-/
namespace LerProof.Born

open ScalerCore.Clifford (Pos Frame run)
open ScalerCore.Clifford.Frame (ofX ofZ ofRec)

/-! ## The pass, from any place on -/

section
variable (K low R : Nat)

/-- `pass`, if these sets are known behind the operations. -/
noncomputable def passFrom (ops : List Op) : (Nat → Nat → Bool) → Nat → Nat → Bool :=
  List.rec (fun k X Z => k X Z)
    (fun op _ ih k => ih (back K low R op fun X Z =>
      if! (Nat.ble 0 X) then (if! (Nat.ble 0 Z) then (k X Z) else false) else false)) ops

/-- These two numbers. -/
noncomputable def ends (X' Z' X Z : Nat) : Bool := if! (Nat.beq X X') then (Nat.beq Z Z') else false

end

variable {K low R : Nat}

theorem ends_iff {X' Z' X Z : Nat} : ends X' Z' X Z = true ↔ X = X' ∧ Z = Z' := by
  rw [show ends X' Z' X Z = (if! (Nat.beq X X') then (Nat.beq Z Z') else false : Bool) from rfl, both, Nat.beq_eq, Nat.beq_eq]

theorem guarded (k : Nat → Nat → Bool) (X Z : Nat) :
    (if! (Nat.ble 0 X) then (if! (Nat.ble 0 Z) then (k X Z) else false) else false : Bool) = k X Z := by
  rw [Nat.ble_eq_true_of_le (Nat.zero_le X), Nat.ble_eq_true_of_le (Nat.zero_le Z)]

theorem pass_from (ops : List Op) (k : Nat → Nat → Bool) : pass K low R ops k = passFrom K low R ops k 0 0 := by
  induction ops generalizing k with
  | nil => rfl
  | cons op ops ih => exact ih _

theorem passFrom_append (A B : List Op) (k : Nat → Nat → Bool) (X Z : Nat) :
    passFrom K low R (A ++ B) k X Z = passFrom K low R B (passFrom K low R A k) X Z := by
  induction A generalizing k with
  | nil => rfl
  | cons op A ih => exact ih _

/-- An operation refuses, or it goes on with two numbers. -/
theorem back_or (op : Op) (X Z : Nat) :
    (∀ k, back K low R op k X Z = false) ∨ ∃ X' Z', ∀ k, back K low R op k X Z = k X' Z' := by
  have look (b : Bool) (X' Z' : Nat) : (∀ k : Nat → Nat → Bool, (if! b then (k X' Z') else false : Bool) = false) ∨
      ∃ U V, ∀ k : Nat → Nat → Bool, (if! b then (k X' Z') else false : Bool) = k U V := by
    cases b
    · exact .inl fun _ => rfl
    · exact .inr ⟨X', Z', fun _ => rfl⟩
  cases op with
  | R q => exact look (Nat.beq (lane K low Z q) 0) (mix K X q (lane K low X q)) Z
  | M q i => exact look (Nat.beq (lane K low Z q) 0) (mix K X q (lane K low R i)) Z
  | _ => exact .inr ⟨_, _, fun _ => rfl⟩

theorem passFrom_or (ops : List Op) (X Z : Nat) :
    (∀ k, passFrom K low R ops k X Z = false) ∨ ∃ X' Z', ∀ k, passFrom K low R ops k X Z = k X' Z' := by
  induction ops with
  | nil => exact .inr ⟨X, Z, fun _ => rfl⟩
  | cons op ops ih =>
    rcases ih with h | ⟨X₁, Z₁, h⟩
    · exact .inl fun k => h _
    · rcases back_or (K := K) (low := low) (R := R) op X₁ Z₁ with h' | ⟨X₂, Z₂, h'⟩
      · exact .inl fun k => (h _).trans (h' _)
      · exact .inr ⟨X₂, Z₂, fun k => (h _).trans ((h' _).trans (guarded k X₂ Z₂))⟩

/-- What the kernel finds behind a window holds for all that comes before it. -/
theorem passFrom_ends {ops : List Op} {X Z X' Z' : Nat} (h : passFrom K low R ops (ends X' Z') X Z = true) (k : Nat → Nat → Bool) :
    passFrom K low R ops k X Z = k X' Z' := by
  rcases passFrom_or (K := K) (low := low) (R := R) ops X Z with e | ⟨X₁, Z₁, e⟩
  · rw [e] at h; cases h
  · rw [e] at h ⊢
    obtain ⟨rfl, rfl⟩ := ends_iff.1 h
    rfl

theorem lane_none (q : Nat) : lane K low 0 q = 0 := by
  show (0 >>> (K * q)) &&& low = 0
  simp

theorem mix_none (q : Nat) : mix K 0 q 0 = 0 := by
  show 0 ^^^ (0 <<< (K * q)) = 0
  simp

/-- Where none of these sets is measured, nothing happens. -/
theorem back_dark {op : Op} (h : ∀ q i, op = .M q i → lane K low R i = 0) (k : Nat → Nat → Bool) : back K low R op k 0 0 = k 0 0 := by
  have none : Nat.xor 0 0 = 0 := rfl
  have zero : Nat.beq 0 0 = true := rfl
  cases op with
  | H q =>
    show k (mix K 0 q (Nat.xor (lane K low 0 q) (lane K low 0 q))) (mix K 0 q (Nat.xor (lane K low 0 q) (lane K low 0 q))) = k 0 0
    rw [lane_none, none, mix_none]
  | S q =>
    show k (mix K 0 q (lane K low 0 q)) 0 = k 0 0
    rw [lane_none, mix_none]
  | CX a b =>
    show k (mix K 0 a (lane K low 0 b)) (mix K 0 b (lane K low 0 a)) = k 0 0
    rw [lane_none, lane_none, mix_none, mix_none]
  | CZ a b =>
    show k (mix K (mix K 0 a (lane K low 0 b)) b (lane K low 0 a)) 0 = k 0 0
    rw [lane_none, lane_none, mix_none, mix_none]
  | R q =>
    show (if! (Nat.beq (lane K low 0 q) 0) then (k (mix K 0 q (lane K low 0 q)) 0) else false : Bool) = k 0 0
    rw [lane_none, zero, mix_none]
  | M q i =>
    show (if! (Nat.beq (lane K low 0 q) 0) then (k (mix K 0 q (lane K low R i)) 0) else false : Bool) = k 0 0
    rw [lane_none, h q i rfl, zero, mix_none]
  | noise l => rfl

theorem passFrom_dark {ops : List Op} (h : ∀ q i, Op.M q i ∈ ops → lane K low R i = 0) (k : Nat → Nat → Bool) :
    passFrom K low R ops k 0 0 = k 0 0 := by
  induction ops generalizing k with
  | nil => rfl
  | cons op ops ih =>
    refine (ih (fun q i m => h q i (List.mem_cons_of_mem _ m)) _).trans ?_
    exact (back_dark (fun q i e => h q i (e ▸ List.mem_cons_self)) _).trans (guarded k 0 0)

/-! ## Stretches with the numbers of their results -/

/-- A stretch of the circuit whose results have numbers from `lo` on, below `hi`. -/
structure Part where
  lo : Nat
  hi : Nat
  ops : List Op

/-- The operations of all stretches. -/
noncomputable def allOps (ps : List Part) : List Op := List.rec [] (fun t _ ih => List.append t.ops ih) ps

/-- The results have such numbers. -/
noncomputable def insideOk (lo hi : Nat) (ops : List Op) : Bool :=
  List.rec true (fun op _ ih => Op.rec (fun _ => ih) (fun _ => ih) (fun _ _ => ih) (fun _ _ => ih) (fun _ => ih)
    (fun _ i => if! (Nat.ble lo i) then (if! (Nat.blt i hi) then ih else false) else false) (fun _ => ih) op) ops

noncomputable def partsOk (ps : List Part) : Bool := List.rec true (fun t _ ih => if! (insideOk t.lo t.hi t.ops) then ih else false) ps

/-- All results of these stretches come before number `lo`. -/
noncomputable def beforeOk (lo : Nat) (ps : List Part) : Bool := List.rec true (fun t _ ih => if! (Nat.ble t.hi lo) then ih else false) ps

/-- None of them comes before number `hi`. -/
noncomputable def behindOk (hi : Nat) (ps : List Part) : Bool := List.rec true (fun t _ ih => if! (Nat.ble hi t.lo) then ih else false) ps

noncomputable def numbersOk (lo hi : Nat) (l : List Nat) : Bool :=
  List.rec true (fun i _ ih => if! (Nat.ble lo i) then (if! (Nat.blt i hi) then ih else false) else false) l

noncomputable def setsOk (lo hi : Nat) (G : List (List Nat)) : Bool := List.rec true (fun l _ ih => if! (numbersOk lo hi l) then ih else false) G

/-- The sets of `G` are about results from `lo` to `hi`, which are in the `m` stretches from number `a` on. Before them, a `Z` flips none of the sets, and an `X` flips
those in `X'`: none, unless the circuit starts there. -/
noncomputable def windowOk (K : Nat) (ps : List Part) (G : List (List Nat)) (a m lo hi X' : Nat) : Bool :=
  if! (Nat.ble G.length K) then
    (if! (setsOk lo hi G) then
      (if! (beforeOk lo (ps.take a)) then
        (if! (behindOk hi ((ps.drop a).drop m)) then
          (if! (if! (Nat.beq X' 0) then true else (Nat.beq a 0)) then
            (passFrom K (Nat.sub (Nat.pow 2 K) 1) (table K G 0) (allOps ((ps.drop a).take m)) (ends X' 0) 0 0) else false) else false) else false) else false) else false

theorem allOps_append (A B : List Part) : allOps (A ++ B) = allOps A ++ allOps B := by
  induction A with
  | nil => rfl
  | cons t A ih =>
    show t.ops ++ allOps (A ++ B) = (t.ops ++ allOps A) ++ allOps B
    rw [ih, List.append_assoc]

theorem mem_allOps {ps : List Part} {op : Op} (h : op ∈ allOps ps) : ∃ t ∈ ps, op ∈ t.ops := by
  induction ps with
  | nil => cases h
  | cons t ps ih =>
    rcases List.mem_append.1 (show op ∈ t.ops ++ allOps ps from h) with h | h
    · exact ⟨t, List.mem_cons_self, h⟩
    · obtain ⟨t', m, h⟩ := ih h
      exact ⟨t', List.mem_cons_of_mem _ m, h⟩

theorem insideOk_mem {lo hi : Nat} {ops : List Op} (h : insideOk lo hi ops = true) {q i : Nat} (m : Op.M q i ∈ ops) : lo ≤ i ∧ i < hi := by
  induction ops with
  | nil => cases m
  | cons op ops ih =>
    have rest : insideOk lo hi ops = true := by
      cases op with
      | M q' i' => exact (both.1 (both.1 h).2).2
      | _ => exact h
    rcases List.mem_cons.1 m with e | m
    · subst e
      obtain ⟨h₁, h₂⟩ := both.1 h
      exact ⟨Nat.le_of_ble_eq_true h₁, blt_iff.1 (both.1 h₂).1⟩
    · exact ih rest m

theorem partsOk_mem {ps : List Part} (h : partsOk ps = true) : ∀ t ∈ ps, insideOk t.lo t.hi t.ops = true := by
  induction ps with
  | nil => intro t m; cases m
  | cons t ps ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    intro t' m
    rcases List.mem_cons.1 m with rfl | m
    · exact h₁
    · exact ih h₂ t' m

theorem beforeOk_mem {lo : Nat} {ps : List Part} (h : beforeOk lo ps = true) : ∀ t ∈ ps, t.hi ≤ lo := by
  induction ps with
  | nil => intro t m; cases m
  | cons t ps ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    intro t' m
    rcases List.mem_cons.1 m with rfl | m
    · exact Nat.le_of_ble_eq_true h₁
    · exact ih h₂ t' m

theorem behindOk_mem {hi : Nat} {ps : List Part} (h : behindOk hi ps = true) : ∀ t ∈ ps, hi ≤ t.lo := by
  induction ps with
  | nil => intro t m; cases m
  | cons t ps ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    intro t' m
    rcases List.mem_cons.1 m with rfl | m
    · exact Nat.le_of_ble_eq_true h₁
    · exact ih h₂ t' m

theorem numbersOk_mem {lo hi : Nat} {l : List Nat} (h : numbersOk lo hi l = true) : ∀ i ∈ l, lo ≤ i ∧ i < hi := by
  induction l with
  | nil => intro i m; cases m
  | cons j l ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    obtain ⟨h₂, h₃⟩ := both.1 h₂
    intro i m
    rcases List.mem_cons.1 m with rfl | m
    · exact ⟨Nat.le_of_ble_eq_true h₁, blt_iff.1 h₂⟩
    · exact ih h₃ i m

theorem setsOk_mem {lo hi : Nat} {G : List (List Nat)} (h : setsOk lo hi G = true) : ∀ l ∈ G, ∀ i ∈ l, lo ≤ i ∧ i < hi := by
  induction G with
  | nil => intro l m; cases m
  | cons l G ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    intro l' m
    rcases List.mem_cons.1 m with rfl | m
    · exact numbersOk_mem h₁
    · exact ih h₂ l' m

/-- A result that is not in the set does not flip it. -/
theorem odd_dark {l : List Nat} {i : Nat} (h : i ∉ l) : odd (ofRec i).recs l = false := by
  induction l with
  | nil => rfl
  | cons j l ih =>
    rw [List.mem_cons, not_or] at h
    rw [show odd (ofRec i).recs (j :: l) = (decide (j = i) ^^ odd (ofRec i).recs l) by simp [odd], ih h.2, decide_eq_false (Ne.symm h.1)]
    rfl

/-- A result that is in none of the sets flips none. -/
theorem parities_dark {G : List (List Nat)} {i : Nat} (h : ∀ l ∈ G, i ∉ l) : parities (ofRec i).recs G = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [parities_bit, Nat.zero_testBit]
  rcases Nat.lt_or_ge k G.length with hk | hk
  · rw [show G.getD k [] = G[k] by simp [hk]]; exact odd_dark (h _ (List.getElem_mem hk))
  · rw [show G.getD k [] = [] by simp [List.getElem?_eq_none hk]]; rfl

/-- **A window is enough**: the pass through the whole circuit comes to the same end. -/
theorem windowOk_pass {ps : List Part} {G : List (List Nat)} {a m lo hi X' : Nat} (marked : partsOk ps = true) (h : windowOk K ps G a m lo hi X' = true) :
    G.length ≤ K ∧ pass K (2 ^ K - 1) (table K G 0) (allOps ps) (ends X' 0) = true := by
  obtain ⟨size, h⟩ := both.1 h
  obtain ⟨sets, h⟩ := both.1 h
  obtain ⟨before, h⟩ := both.1 h
  obtain ⟨behind, h⟩ := both.1 h
  obtain ⟨start, h⟩ := both.1 h
  have h : passFrom K (2 ^ K - 1) (table K G 0) (allOps ((ps.drop a).take m)) (ends X' 0) 0 0 = true := h
  have size : G.length ≤ K := Nat.le_of_ble_eq_true size
  have inside := partsOk_mem marked
  have sets := setsOk_mem sets
  have dark {i : Nat} (hi' : i < lo ∨ hi ≤ i) : lane K (2 ^ K - 1) (table K G 0) i = 0 := by
    rw [table_eq size]
    refine parities_dark fun l hl m => ?_
    have := sets l hl i m
    omega
  have first : ∀ q i, Op.M q i ∈ allOps (ps.take a) → lane K (2 ^ K - 1) (table K G 0) i = 0 := by
    intro q i m
    obtain ⟨t, ht, m⟩ := mem_allOps m
    have := insideOk_mem (inside t (List.mem_of_mem_take ht)) m
    have := beforeOk_mem before t ht
    exact dark (.inl (by omega))
  have last : ∀ q i, Op.M q i ∈ allOps ((ps.drop a).drop m) → lane K (2 ^ K - 1) (table K G 0) i = 0 := by
    intro q i m
    obtain ⟨t, ht, m⟩ := mem_allOps m
    have := insideOk_mem (inside t (List.mem_of_mem_drop (List.mem_of_mem_drop ht))) m
    have := behindOk_mem behind t ht
    exact dark (.inr (by omega))
  refine ⟨size, ?_⟩
  have cut : allOps ps = allOps (ps.take a) ++ (allOps ((ps.drop a).take m) ++ allOps ((ps.drop a).drop m)) := by
    rw [← allOps_append, List.take_append_drop, ← allOps_append, List.take_append_drop]
  rw [pass_from, cut, passFrom_append, passFrom_append, passFrom_dark last, passFrom_ends h]
  cases none : Nat.beq X' 0
  · rw [none] at start
    obtain rfl : a = 0 := Nat.eq_of_beq_eq_true start
    exact ends_iff.2 ⟨rfl, rfl⟩
  · obtain rfl : X' = 0 := Nat.eq_of_beq_eq_true none
    rw [passFrom_dark first]
    exact ends_iff.2 ⟨rfl, rfl⟩

/-! ## All sets together -/

theorem silent_flipped {sets : List (List Nat)} {f : Frame} (h : Silent sets f) : flipped sets f = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [flipped, parities_bit, Nat.zero_testBit]
  rcases Nat.lt_or_ge k sets.length with hk | hk
  · rw [show sets.getD k [] = sets[k] by simp [hk]]; exact h _ (List.getElem_mem hk)
  · rw [show sets.getD k [] = [] by simp [List.getElem?_eq_none hk]]; rfl

/-- What the pass finds out about these sets. -/
structure Quietly (sets : List (List Nat)) (ops : List Op) : Prop where
  start : ∀ q, Silent sets (run 0 (quiet ops 0) {} (ofZ q))
  unseen : Unseen sets ops {}

theorem Quietly.of_pass {n X' : Nat} {G : List (List Nat)} {ops : List Op} (size : G.length ≤ K) (fits : Fits n ops 0)
    (h : pass K (2 ^ K - 1) (table K G 0) ops (ends X' 0) = true) : Quietly G ops := by
  obtain ⟨X, Z, sees, unseen, h⟩ := pass_sound size (p := {}) fits h
  obtain ⟨-, rfl⟩ := ends_iff.1 h
  exact ⟨fun q => flipped_silent (by have := sees.z q; rw [lane_zero] at this; exact this.symm), unseen⟩

theorem Silent.append {G H : List (List Nat)} {f : Frame} (hG : Silent G f) (hH : Silent H f) : Silent (G ++ H) f := fun l hl =>
  (List.mem_append.1 hl).elim (hG l) (hH l)

theorem Unseen.append {G H : List (List Nat)} {ops : List Op} : ∀ {p : Pos}, Unseen G ops p → Unseen H ops p → Unseen (G ++ H) ops p := by
  induction ops with
  | nil => intro p _ _; trivial
  | cons op ops ih => intro p hG hH; exact ⟨fun q hq => (hG.1 q hq).append (hH.1 q hq), ih hG.2 hH.2⟩

theorem Quietly.append {G H : List (List Nat)} {ops : List Op} (hG : Quietly G ops) (hH : Quietly H ops) : Quietly (G ++ H) ops :=
  ⟨fun q => (hG.start q).append (hH.start q), hG.unseen.append hH.unseen⟩

theorem Quietly.nil (ops : List Op) : Quietly [] ops := by
  refine ⟨fun q l hl => (by cases hl), ?_⟩
  suffices ∀ p : Pos, Unseen [] ops p from this _
  induction ops with
  | nil => intro p; trivial
  | cons op ops ih => intro p; exact ⟨fun q _ l hl => (by cases hl), ih _⟩

/-- **The pass misses nothing**: if nobody sees the `Z`, it goes on to the start of the circuit. -/
theorem pass_complete {n : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {ops : List Op} : ∀ {p : Pos}, Fits n ops p.recs → Unseen sets ops p →
    ∃ X Z, Sees K sets ops p X Z ∧ ∀ k, pass K (2 ^ K - 1) (table K sets 0) ops k = k X Z := by
  induction ops with
  | nil =>
    intro p _ _
    exact ⟨0, 0, ⟨fun q => by rw [lane_zero]; exact (flipped_none sets rfl).symm,
      fun q => by rw [lane_zero]; exact (flipped_none sets rfl).symm⟩, fun _ => rfl⟩
  | cons op ops ih =>
    intro p fits unseen
    obtain ⟨X, Z, sees, all⟩ := ih (p := op.next p) fits.2 unseen.2
    have zero : ∀ q, op = .R q ∨ (∃ i, op = .M q i) → Nat.beq (lane K (2 ^ K - 1) Z q) 0 = true := by
      intro q hq
      rw [sees.z q, silent_flipped (unseen.1 q hq)]; rfl
    obtain ⟨X', Z', go⟩ : ∃ X' Z', ∀ k, back K (2 ^ K - 1) (table K sets 0) op k X Z = k X' Z' := by
      rcases back_or (K := K) (low := 2 ^ K - 1) (R := table K sets 0) op X Z with h | h
      · exfalso
        have h := h fun _ _ => true
        cases op with
        | R q =>
          have h : (if! (Nat.beq (lane K (2 ^ K - 1) Z q) 0) then true else false : Bool) = false := h
          rw [zero q (.inl rfl)] at h; cases h
        | M q i =>
          have h : (if! (Nat.beq (lane K (2 ^ K - 1) Z q) 0) then true else false : Bool) = false := h
          rw [zero q (.inr ⟨i, rfl⟩)] at h; cases h
        | _ => cases h
      · exact h
    obtain ⟨X'', Z'', sees', same, -⟩ := sees_cons hK fits.1 sees (k := ends X' Z') ((go _).trans (ends_iff.2 ⟨rfl, rfl⟩))
    obtain ⟨rfl, rfl⟩ := ends_iff.1 same
    exact ⟨X'', Z'', sees', fun k => (all _).trans ((go _).trans (guarded k X'' Z''))⟩

theorem zero_of_lanes {Z : Nat} (hK : 0 < K) (h : ∀ q, lane K (2 ^ K - 1) Z q = 0) : Z = 0 := by
  apply Nat.eq_of_testBit_eq
  intro j
  have := congrArg (fun x => Nat.testBit x (j % K)) (h (j / K))
  simp only [lane_bit, Nat.zero_testBit, Nat.mod_lt j hK, decide_true, Bool.true_and, Nat.div_add_mod] at this
  rw [this, Nat.zero_testBit]

/-! ## For a circuit -/

/-- `s` detectors or observables, from number `b` on. -/
def _root_.LerProof.Circuit.some (C : Circuit) (b s : Nat) : List (List Nat) := ((C.detectors ++ C.observables).drop b).take s

/-- All detectors and observables from number `b` on are fixed. -/
def _root_.LerProof.Circuit.QuietFrom (C : Circuit) (b : Nat) : Prop := Quietly ((C.detectors ++ C.observables).drop b) C.ops

theorem _root_.LerProof.Circuit.quiet_end {C : Circuit} {b : Nat} (h : Nat.ble (C.detectors ++ C.observables).length b = true) : C.QuietFrom b := by
  unfold Circuit.QuietFrom
  rw [List.drop_eq_nil_of_le (Nat.le_of_ble_eq_true h)]
  exact Quietly.nil _

theorem _root_.LerProof.Circuit.quiet_step {C : Circuit} {n b s a m lo hi X' : Nat} {ps : List Part} (fits : fitsOk n C.ops 0 = true) (joined : C.ops = allOps ps)
    (marked : partsOk ps = true) (window : windowOk K ps (C.some b s) a m lo hi X' = true) (rest : C.QuietFrom (Nat.add b s)) : C.QuietFrom b := by
  have window := windowOk_pass marked window
  rw [← joined] at window
  have := (Quietly.of_pass window.1 (fits_of_ok fits) window.2).append rest
  unfold Circuit.QuietFrom
  rwa [Circuit.some, show Nat.add b s = b + s from rfl, ← List.drop_drop, List.take_append_drop] at this

/-- **All windows together** say the same as the pass through the whole circuit. -/
theorem _root_.LerProof.Circuit.fixedOk_of_windows {C : Circuit} {n : Nat} (fits : fitsOk n C.ops 0 = true)
    (some : Nat.blt 0 (C.detectors ++ C.observables).length = true) (all : C.QuietFrom 0) : C.fixedOk n = true := by
  have all : Quietly (C.detectors ++ C.observables) C.ops := all
  obtain ⟨X, Z, sees, go⟩ := pass_complete (Nat.le_refl _) (p := {}) (fits_of_ok fits) all.unseen
  refine both.2 ⟨fits, (go _).trans ?_⟩
  rw [zero_of_lanes (blt_iff.1 some) fun q => (sees.z q).trans (silent_flipped (all.start q))]
  rfl

end LerProof.Born
