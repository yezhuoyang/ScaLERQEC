import LerProof.SyndromesEnds
import LogicalQ.Near
import Mathlib.Tactic
/-!
# Both ends from few errors

A sum over all patterns of detectors needs a table with one entry for each of them.  For 24 detectors this is too much for the kernel.  If the expected number of errors is small,
it is enough to add up the cases with two errors at most.  For each of them the kernel searches for the lightest set of edges that flips the same, and for the
lightest one with the other value of the observable:

* if every set close to a lightest one gives another value than the errors do, the case counts for the lower end;
* if every such set gives the same value, the case does not count for the upper end.

All cases with three errors or more count for the upper end, and none of them for the lower one.  So the ends hold for every circuit, and they are close to each other if three errors are
rare.  `few_sound` has the same conclusion as `LerProof.Syndromes.close_sound`, so all rules that use this conclusion can use both.

The kernel gets the list of joined errors, the edges of each bit and the edges themselves as numbers in the text, and compares them with the circuit and the graph.
-/
namespace LogicalQ.Few
open DecoderProof LerProof LerProof.Syndromes

/-! ## The search for a lightest set -/

/-- Entry `n` of a list, and nothing behind its end. -/
noncomputable def nth (T : List Kind) : ℕ → Kind := List.rec (fun _ => []) (fun a _ ih n => Nat.rec a (fun n _ => ih n) n) T

/-- **The smaller one of `best` and `acc` plus the weight of a lightest set that flips `v`.**  Such a set has an edge that flips the highest bit of `v`, and `nth T b` are the edges that flip bit
`b`, the lightest singles first.  With `f` more edges at most. -/
noncomputable def lightest (T : List Kind) (f : ℕ) : ℕ → ℕ → ℕ → (ℕ → Bool) → Bool :=
  Nat.rec (fun _ _ best k => k best) (fun _ ih v acc best k => if! (Nat.beq v 0) then (k acc) else
    (List.rec (motive := fun _ => ℕ → Bool) k (fun a _ next best => force (Nat.add acc a.1) fun x =>
      if! (Nat.blt x best) then (force (Nat.xor v a.2) fun u => ih u x best next) else (k best)) (nth T (Nat.log2 v)) best)) f

/-- The edges of `T` are those of `E`: entry `b` has those that flip bit `b`, sorted.  No edge weighs less than `m`. -/
def listed (m : ℕ) (E : Kind) (T : List Kind) : Bool :=
  (E.all fun a => Nat.ble m a.1) && (E.all fun a => (List.range T.length).all fun b => !a.2.testBit b || (nth' T b).contains a) &&
    (E.all fun a => Nat.blt a.2 (2 ^ T.length)) && T.all fun c => (c.all fun a => E.contains a) && c.Pairwise (·.1 ≤ ·.1)
where nth' (T : List Kind) (b : ℕ) : Kind := T.getD b []

theorem nth_eq (T : List Kind) (n : ℕ) : nth T n = T.getD n [] := by
  induction T generalizing n with
  | nil => rfl
  | cons a T ih => cases n with
    | zero => rfl
    | succ n => exact (ih n).trans rfl

/-- Some of the edges flip `v` and weigh `w` or less. -/
def Reach (E : Kind) (v w : ℕ) : Prop := ∃ u ≤ w, Sub E v u

/-- One edge more or less. -/
theorem Sub.toggle {E : Kind} {a : ℕ × ℕ} (mem : a ∈ E) {v w : ℕ} (s : Sub E v w) : Reach E (v ^^^ a.2) (w + a.1) := by
  induction s with
  | nil => simp at mem
  | @skip b E v w s ih =>
    rcases List.mem_cons.1 mem with rfl | mem
    · exact ⟨_, le_rfl, .take s⟩
    · obtain ⟨u, le, s'⟩ := ih mem; exact ⟨u, le, .skip s'⟩
  | @take b E v w s ih =>
    rcases List.mem_cons.1 mem with rfl | mem
    · exact ⟨w, by omega, by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; exact .skip s⟩
    · obtain ⟨u, le, s'⟩ := ih mem
      exact ⟨u + b.1, by omega, by rw [Nat.xor_assoc, Nat.xor_comm b.2, ← Nat.xor_assoc]; exact .take s'⟩

theorem Reach.toggle {E : Kind} {a : ℕ × ℕ} (mem : a ∈ E) {v w : ℕ} (r : Reach E v w) : Reach E (v ^^^ a.2) (w + a.1) := by
  obtain ⟨u, le, s⟩ := r
  obtain ⟨u', le', s'⟩ := Sub.toggle mem s
  exact ⟨u', by omega, s'⟩

theorem Sub.empty (E : Kind) : Sub E 0 0 := by
  induction E with
  | nil => exact .nil
  | cons a E ih => exact .skip ih

/-- A set that flips a bit has an edge that flips it, and the others are a set, too. -/
theorem Sub.without {E : Kind} {v w b : ℕ} (s : Sub E v w) (bit : v.testBit b = true) : ∃ a ∈ E, a.2.testBit b = true ∧ ∃ u, Sub E (v ^^^ a.2) u ∧ u + a.1 = w := by
  induction s with
  | nil => simp at bit
  | @skip a E v w s ih =>
    obtain ⟨c, mem, hc, u, s', e⟩ := ih bit
    exact ⟨c, .tail _ mem, hc, u, .skip s', e⟩
  | @take a E v w s ih =>
    by_cases ha : a.2.testBit b = true
    · exact ⟨a, .head _, ha, w, by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; exact .skip s, rfl⟩
    · rw [Nat.testBit_xor, Bool.eq_false_iff.2 ha, Bool.xor_false] at bit
      obtain ⟨c, mem, hc, u, s', e⟩ := ih bit
      exact ⟨c, .tail _ mem, hc, u + a.1, by rw [Nat.xor_assoc, Nat.xor_comm a.2, ← Nat.xor_assoc]; exact .take s', by omega⟩

/-- What `listed` says. -/
structure Listed (m : ℕ) (E : Kind) (T : List Kind) : Prop where
  heavy : ∀ a ∈ E, m ≤ a.1
  all : ∀ a ∈ E, ∀ b, a.2.testBit b = true → a ∈ nth T b
  only : ∀ b, ∀ a ∈ nth T b, a ∈ E
  sorted : ∀ b, (nth T b).Pairwise (·.1 ≤ ·.1)

theorem listed_sound {m : ℕ} {E : Kind} {T : List Kind} (h : listed m E T = true) : Listed m E T := by
  simp only [listed, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.mem_range, List.contains_iff_mem, decide_eq_true_eq] at h
  obtain ⟨⟨⟨heavy, all⟩, small⟩, rows⟩ := h
  have row (b : ℕ) : nth T b = [] ∨ nth T b ∈ T := by
    rw [nth_eq]
    by_cases hb : b < T.length
    · exact .inr (by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hb]; exact List.getElem_mem hb)
    · exact .inl (by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (not_lt.1 hb)]; rfl)
  refine ⟨fun a ha => Nat.le_of_ble_eq_true (heavy a ha), fun a ha b bit => ?_, fun b a ha => ?_, fun b => ?_⟩
  · have hb : b < T.length := by
      by_contra ge
      have := Nat.testBit_lt_two_pow ((Nat.blt_eq ▸ small a ha : a.2 < _).trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 ge)))
      rw [this] at bit; cases bit
    rw [nth_eq]
    exact (all a ha b hb).resolve_left (by simp [bit])
  · rcases row b with e | mem
    · rw [e] at ha; cases ha
    · exact (rows _ mem).1 a ha
  · rcases row b with e | mem
    · rw [e]; exact .nil
    · exact (rows _ mem).2

/-- **What the search finds**: nothing smaller, and if the answer is not `best`, there is such a set. -/
theorem lightest_sound {m : ℕ} {E : Kind} {T : List Kind} (h : Listed m E T) (f : ℕ) {v acc best : ℕ} (less : acc < best) (enough : best ≤ acc + m * f) {k : ℕ → Bool}
    (ok : lightest T f v acc best k = true) : ∃ b, k b = true ∧ b ≤ best ∧ (b = best ∨ ∃ w, Reach E v w ∧ acc + w = b) ∧ ∀ w, Sub E v w → b ≤ acc + w := by
  induction f generalizing v acc best k with
  | zero => omega
  | succ f ih =>
    change (if! (Nat.beq v 0) then (k acc) else _) = true at ok
    rw [sel_rec] at ok
    split at ok
    · next zero =>
      obtain rfl := Nat.eq_of_beq_eq_true zero
      exact ⟨acc, ok, less.le, .inr ⟨0, ⟨0, le_rfl, Sub.empty E⟩, rfl⟩, fun w _ => by omega⟩
    · next pos =>
      have pos : v ≠ 0 := fun e => pos (by rw [e]; rfl)
      -- the edges that flip the highest bit, from one of them on
      have walk (l : Kind) (inside : ∀ a ∈ l, a ∈ E) (sorted : l.Pairwise (·.1 ≤ ·.1)) (best : ℕ) (enough : best ≤ acc + m * (f + 1))
          (ok : List.rec (motive := fun _ => ℕ → Bool) k (fun a _ next best => force (Nat.add acc a.1) fun x =>
            if! (Nat.blt x best) then (force (Nat.xor v a.2) fun u => lightest T f u x best next) else (k best)) l best = true) :
          ∃ b, k b = true ∧ b ≤ best ∧ (b = best ∨ ∃ w, Reach E v w ∧ acc + w = b) ∧ ∀ a ∈ l, ∀ w, Sub E (v ^^^ a.2) w → b ≤ acc + (w + a.1) := by
        induction l generalizing best with
        | nil => exact ⟨best, ok, le_rfl, .inl rfl, nofun⟩
        | cons a l go =>
          rw [force_true, sel_rec] at ok
          have hm := h.heavy a (inside a (.head _))
          have step : m * (f + 1) = m * f + m := Nat.mul_succ ..
          split at ok
          · next lt =>
            have lt : acc + a.1 < best := Nat.blt_eq ▸ lt
            obtain ⟨b, ok, le, found, least⟩ := ih lt (by omega) (force_true.1 ok)
            obtain ⟨b', ok, le', found', least'⟩ := go (fun c hc => inside c (.tail _ hc)) (List.pairwise_cons.1 sorted).2 b (by omega) ok
            refine ⟨b', ok, le'.trans le, ?_, fun c hc w s => ?_⟩
            · rcases found' with rfl | found'
              · rcases found with rfl | ⟨w, r, e⟩
                · exact .inl rfl
                · refine .inr ⟨w + a.1, ?_, by omega⟩
                  have := r.toggle (inside a (.head _))
                  rwa [show Nat.xor v a.2 ^^^ a.2 = v from by rw [show Nat.xor v a.2 = v ^^^ a.2 from rfl, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]] at this
              · exact .inr found'
            · rcases List.mem_cons.1 hc with rfl | hc
              · have := least w s; omega
              · exact least' c hc w s
          · next ge =>
            have ge : best ≤ acc + a.1 := not_lt.1 fun lt => ge (Nat.blt_eq ▸ lt)
            refine ⟨best, ok, le_rfl, .inl rfl, fun c hc w _ => ?_⟩
            have : a.1 ≤ c.1 := by
              rcases List.mem_cons.1 hc with rfl | hc
              · exact le_rfl
              · exact (List.pairwise_cons.1 sorted).1 c hc
            omega
      obtain ⟨b, ok, le, found, least⟩ := walk _ (h.only _) (h.sorted _) best enough ok
      refine ⟨b, ok, le, found, fun w s => ?_⟩
      obtain ⟨a, mem, bit, u, s', e⟩ := Sub.without s (Nat.testBit_log2 pos)
      exact e ▸ least a (h.all a mem _ bit) u s'

/-! ## What one case says -/

/-- What stands beside each error: its share, what it flips, and a weight that is enough for the edges that flip this. -/
abbrev Entry := ℕ × ℕ × ℕ

/-- **One case**: the errors flip `v`.  The first way: every set within `κ` of a lightest one flips the same value of the observable, bit `0`.  The second: every such set flips the other one.
The third: this is open. -/
noncomputable def judge (T : List Kind) (f κ v B : ℕ) (same other open_ : Bool) : Bool :=
  lightest T f v 0 (Nat.succ B) fun a => force (Nat.add a κ) fun most => lightest T f (Nat.xor v 1) 0 (Nat.succ most) fun b =>
    if! (Nat.blt most b) then (if! (Nat.ble a B) then same else open_) else (if! (Nat.blt (Nat.add b κ) a) then other else open_)

section
variable (sel : List ℕ) (G : Graph) (κ : ℕ)
/-- Every set of edges within `κ` of a lightest one gives the observable of `v`. -/
def Same (v : ℕ) : Prop := ∀ s x, G.Best s x κ → look sel s (G.observables x) / 2 = v / 2 → look sel s (G.observables x) = v
/-- None of them does. -/
def Other (v : ℕ) : Prop := ∀ s x, G.Best s x κ → look sel s (G.observables x) / 2 = v / 2 → look sel s (G.observables x) ≠ v
end

variable {sel : List ℕ} {G : Graph} {κ : ℕ}

/-- A set of edges within `κ` of a lightest one weighs at most `κ` more than any other set with these bits. -/
theorem weighs {E : Kind} (h : Edges sel G E) {s : ℕ} {x : Choice} (best : G.Best s x κ) {v w : ℕ} (r : Reach E v w) (same : v / 2 = look sel s (G.observables x) / 2) :
    ∃ u, Sub E (look sel s (G.observables x)) u ∧ u ≤ w + κ := by
  obtain ⟨w', le, r⟩ := r
  obtain ⟨w₁, w₂, part, weight, swap⟩ := h.split x
  have part : Sub E (look sel s (G.observables x)) w₁ := best.1 ▸ part
  obtain ⟨y, inner, look, weight'⟩ := swap _ _ r
  have syndrome : G.syndrome y = s := by
    refine (same_of_look (l := G.observables y) (o := G.observables x) inner ?_).trans best.1
    show glance sel G y / 2 = _
    rw [look, same, best.1]
  have := best.2 y syndrome
  exact ⟨w₁, part, by omega⟩

theorem half_flip (v : ℕ) : (v ^^^ 1) / 2 = v / 2 := by rw [Nat.xor_div_two]; exact Nat.xor_zero _
theorem flip_of {u v : ℕ} (half : u / 2 = v / 2) (ne : u ≠ v) : u = v ^^^ 1 := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  cases i with
  | zero =>
    rw [Nat.testBit_xor]
    have : u.testBit 0 ≠ v.testBit 0 := fun e => ne (Nat.eq_of_testBit_eq fun i => by
      cases i with
      | zero => exact e
      | succ i => rw [Nat.testBit_succ, Nat.testBit_succ, half])
    revert this
    cases u.testBit 0 <;> cases v.testBit 0 <;> simp
  | succ i => rw [Nat.testBit_succ, Nat.testBit_succ, half_flip, half]

theorem judge_sound {m f : ℕ} {E : Kind} {T : List Kind} (h : Listed m E T) (edges : Edges sel G E) {v B : ℕ} (enough : B + κ + 2 ≤ m * f) {same other open_ : Bool}
    (ok : judge T f κ v B same other open_ = true) : same = true ∧ Same sel G κ v ∨ other = true ∧ Other sel G κ v ∨ open_ = true := by
  obtain ⟨a, ok, le, found, least⟩ := lightest_sound h f (Nat.succ_pos B) (by omega) ok
  rw [force_true] at ok
  obtain ⟨b, ok, le', found', least'⟩ := lightest_sound h f (Nat.succ_pos _) (by show a + κ + 1 ≤ _; omega) ok
  simp only [Nat.zero_add] at *
  rw [sel_rec] at ok
  split at ok
  · next lt =>
    have lt : a + κ < b := Nat.blt_eq ▸ lt
    rw [sel_rec] at ok
    split at ok
    · next le =>
      have le : a ≤ B := Nat.ble_eq ▸ le
      refine .inl ⟨ok, fun s x best half => by_contra fun ne => ?_⟩
      obtain ⟨w, r, rfl⟩ := found.resolve_left (by omega)
      obtain ⟨u, part, light⟩ := weighs edges best r half.symm
      rw [flip_of half ne] at part
      have := least' u part
      omega
    · exact .inr (.inr ok)
  · rw [sel_rec] at ok
    split at ok
    · next lt =>
      have lt : b + κ < a := Nat.blt_eq ▸ lt
      refine .inr (.inl ⟨ok, fun s x best half is => ?_⟩)
      obtain ⟨w, r, rfl⟩ := found'.resolve_left (by show b ≠ a + κ + 1; omega)
      obtain ⟨u, part, light⟩ := weighs edges best r (by rw [half]; exact half_flip v)
      rw [is] at part
      have := least u part
      omega
    · exact .inr (.inr ok)

/-! ## Two errors at most -/

/-- `Π (1 − m / D)`: nothing happens. -/
noncomputable def idle (D : ℕ) (S : List Kind) : ℚ := (S.map fun c => 1 - (Syndromes.mass c : ℚ) / D).prod

/-- The odds: the entry `a` of an operation with the total `m` becomes `a / (1 − m / D)` or less. -/
noncomputable def odds (D : ℕ) : List Kind → List (List Entry) → Bool
  | [], [] => true
  | c :: S, q :: Q => Nat.blt (Syndromes.mass c) D && each (D - Syndromes.mass c) c q && odds D S Q
  | _, _ => false
where each (left : ℕ) : Kind → List Entry → Bool
  | [], [] => true
  | a :: c, b :: q => Nat.beq a.2 b.2.1 && Nat.ble (b.1 * left) (a.1 * D) && each left c q
  | _, _ => false

/-- `Σ q · g(e)` for the errors of one operation -/
def mine (D : ℕ) (q : List Entry) (g : ℕ → ℚ) : ℚ := (q.map fun b => (b.1 : ℚ) / D * g b.2.1).sum
/-- the same for all operations -/
def singles (D : ℕ) (Q : List (List Entry)) (g : ℕ → ℚ) : ℚ := (Q.map fun q => mine D q g).sum
/-- `Σ q · q' · g(e ⊕ e')` for the errors of two operations -/
def doubles (D : ℕ) : List (List Entry) → (ℕ → ℚ) → ℚ
  | [], _ => 0
  | q :: Q, g => mine D q (fun e => singles D Q fun e' => g (e ^^^ e')) + doubles D Q g

theorem mass_nonneg {D : ℕ} (c : Kind) : (0 : ℚ) ≤ (Syndromes.mass c : ℚ) / D := by positivity

theorem rsum_eq {α : Type} (l : List α) (f : α → ℚ) : rsum l f = (l.map f).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons]

theorem after_sum {D : ℕ} (c : Kind) (g : ℕ → ℚ) (v : ℕ) :
    after D c g v = (1 - (Syndromes.mass c : ℚ) / D) * g v + (c.map fun a => (a.1 : ℚ) / D * g (v ^^^ a.2)).sum := by
  rw [after, rsum_eq]
  have := mass_eq c
  rw [rsum_eq] at this
  rw [this]
  clear this
  induction c with
  | nil => simp
  | cons a c ih =>
    simp only [List.map_cons, List.sum_cons] at ih ⊢
    have : (a.1 + (List.map (fun a : ℕ × ℕ => (a.1 : ℚ)) c).sum) / D = (a.1 : ℚ) / D + (List.map (fun a : ℕ × ℕ => (a.1 : ℚ)) c).sum / D := add_div ..
    rw [this]; linarith

theorem mine_mono {D : ℕ} {q : List Entry} {g h : ℕ → ℚ} (le : ∀ e, g e ≤ h e) : mine D q g ≤ mine D q h := by
  refine List.sum_le_sum fun b _ => ?_
  exact mul_le_mul_of_nonneg_left (le _) (by positivity)

theorem mine_mul {D : ℕ} (q : List Entry) (c : ℚ) (g : ℕ → ℚ) : mine D q (fun e => c * g e) = c * mine D q g := by
  rw [mine, mine, ← List.sum_map_mul_left]
  exact congrArg List.sum (List.map_congr_left fun b _ => by ring)

theorem mine_add {D : ℕ} (q : List Entry) (g h : ℕ → ℚ) : mine D q (fun e => g e + h e) = mine D q g + mine D q h := by
  rw [mine, mine, mine, ← List.sum_map_add]
  exact congrArg List.sum (List.map_congr_left fun b _ => by ring)

theorem mine_nonneg {D : ℕ} (q : List Entry) {g : ℕ → ℚ} (g₀ : ∀ e, 0 ≤ g e) : 0 ≤ mine D q g :=
  List.sum_nonneg fun x hx => by
    obtain ⟨b, _, rfl⟩ := List.mem_map.1 hx
    exact mul_nonneg (by positivity) (g₀ _)

theorem singles_nonneg {D : ℕ} (Q : List (List Entry)) {g : ℕ → ℚ} (g₀ : ∀ e, 0 ≤ g e) : 0 ≤ singles D Q g :=
  List.sum_nonneg fun x hx => by
    obtain ⟨q, _, rfl⟩ := List.mem_map.1 hx
    exact mine_nonneg q g₀

theorem doubles_nonneg {D : ℕ} (Q : List (List Entry)) {g : ℕ → ℚ} (g₀ : ∀ e, 0 ≤ g e) : 0 ≤ doubles D Q g := by
  induction Q with
  | nil => exact le_rfl
  | cons q Q ih => exact add_nonneg (mine_nonneg q fun e => singles_nonneg Q fun e' => g₀ _) ih

theorem each_le {D : ℕ} (D₀ : 0 < D) {left : ℕ} : ∀ {c : Kind} {q : List Entry}, odds.each D left c q = true → ∀ {g : ℕ → ℚ}, (∀ e, 0 ≤ g e) →
    (left : ℚ) / D * mine D q g ≤ (c.map fun a => (a.1 : ℚ) / D * g a.2).sum
  | [], [], _, g, _ => by simp [mine]
  | a :: c, b :: q, h, g, g₀ => by
    simp only [odds.each, Bool.and_eq_true] at h
    obtain ⟨⟨same, le⟩, rest⟩ := h
    have same : a.2 = b.2.1 := Nat.eq_of_beq_eq_true same
    have le : (b.1 : ℚ) * left ≤ a.1 * D := by exact_mod_cast Nat.le_of_ble_eq_true le
    have ih := each_le D₀ rest g₀
    have D' : (0 : ℚ) < D := by exact_mod_cast D₀
    simp only [mine, List.map_cons, List.sum_cons] at ih ⊢
    rw [mul_add, same]
    refine add_le_add ?_ ih
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (g₀ _)
    rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) D']
    nlinarith
  | [], _ :: _, h, _, _ => by simp [odds.each] at h
  | _ :: _, [], h, _, _ => by simp [odds.each] at h

/-- **What two errors at most give is a part of the whole.** -/
theorem few_le {D : ℕ} (D₀ : 0 < D) : ∀ {S : List Kind} {Q : List (List Entry)}, odds D S Q = true → ∀ {g : ℕ → ℚ}, (∀ e, 0 ≤ g e) → ∀ v,
    idle D S * (g v + singles D Q (fun e => g (v ^^^ e)) + doubles D Q fun e => g (v ^^^ e)) ≤ mean D S g v ∧ 0 ≤ idle D S
  | [], [], _, g, _, v => by simp [idle, singles, doubles, mean]
  | c :: S, q :: Q, h, g, g₀, v => by
    simp only [odds, Bool.and_eq_true] at h
    obtain ⟨⟨lt, each⟩, rest⟩ := h
    have lt : Syndromes.mass c < D := Nat.blt_eq ▸ lt
    have D' : (0 : ℚ) < D := by exact_mod_cast D₀
    have ih := few_le D₀ rest g₀
    have W₀ := (ih v).2
    have left : (((D - Syndromes.mass c : ℕ) : ℚ)) / D = 1 - (Syndromes.mass c : ℚ) / D := by rw [Nat.cast_sub lt.le, sub_div, div_self D'.ne']
    have m₁ : 0 ≤ 1 - (Syndromes.mass c : ℚ) / D := by rw [← left]; positivity
    have M₀ : ∀ w, 0 ≤ mean D S g w := fun w => (mul_nonneg W₀ (add_nonneg (add_nonneg (g₀ _) (singles_nonneg Q fun _ => g₀ _)) (doubles_nonneg Q fun _ => g₀ _))).trans (ih w).1
    have here := each_le D₀ each (g := fun e => mean D S g (v ^^^ e)) fun _ => M₀ _
    rw [left] at here
    refine ⟨?_, by rw [idle, List.map_cons, List.prod_cons]; exact mul_nonneg m₁ W₀⟩
    rw [mean, after_sum]
    refine le_trans ?_ (add_le_add (mul_le_mul_of_nonneg_left (ih v).1 m₁) here)
    have some : idle D S * (mine D q (fun e => g (v ^^^ e)) + mine D q fun e => singles D Q fun e' => g (v ^^^ (e ^^^ e'))) ≤ mine D q fun e => mean D S g (v ^^^ e) := by
      rw [← mine_add, ← mine_mul]
      refine mine_mono fun e => (mul_le_mul_of_nonneg_left ?_ W₀).trans (ih (v ^^^ e)).1
      simp only [Nat.xor_assoc]
      exact le_add_of_nonneg_right (doubles_nonneg Q fun _ => g₀ _)
    have e : idle D (c :: S) = (1 - (Syndromes.mass c : ℚ) / D) * idle D S := rfl
    have e₁ : singles D (q :: Q) (fun e => g (v ^^^ e)) = mine D q (fun e => g (v ^^^ e)) + singles D Q fun e => g (v ^^^ e) := by simp [singles]
    rw [e, e₁, doubles, mul_assoc, ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ m₁
    linarith [mul_add (idle D S) (mine D q (fun e => g (v ^^^ e))) (mine D q fun e => singles D Q fun e' => g (v ^^^ (e ^^^ e')))]
  | [], _ :: _, h, _, _, _ => by simp [odds] at h
  | _ :: _, [], h, _, _, _ => by simp [odds] at h

/-! ## The sums -/

/-- One error `a` together with each of `l`.  `x` adds up the cases of the first way, and `y` those of the second. -/
noncomputable def row (T : List Kind) (f κ : ℕ) (a : Entry) (l : List Entry) (k : ℕ → ℕ → Bool) : ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → Bool) k (fun b _ next x y => force (Nat.xor a.2.1 b.2.1) fun v => force (Nat.mul a.1 b.1) fun p => force (Nat.add a.2.2 b.2.2) fun B =>
    judge T f κ v B (force (Nat.add x p) fun x => next x y) (force (Nat.add y p) fun y => next x y) (next x y)) l

/-- All pairs of errors of two operations -/
noncomputable def pairs (T : List Kind) (f κ : ℕ) (Q : List (List Entry)) (k : ℕ → ℕ → Bool) : ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → Bool) k (fun q Q next => List.rec (motive := fun _ => ℕ → ℕ → Bool) next (fun a _ next => row T f κ a Q.flatten next) q) Q

/-- **The check.**  `l / D` is what was lost when the errors were joined, and with the probability `i / D` or more nothing happens. -/
noncomputable def adds (D l i κ m f : ℕ) (T : List Kind) (Q : List (List Entry)) (low high unit : ℕ) : Bool :=
  (Q.flatten.all fun b => Nat.ble (2 * b.2.2 + κ + 2) (m * f)) &&! Nat.ble (κ + 2) (m * f) &&! Nat.blt 0 unit &&! Nat.ble l D &&!
    row T f κ (D, 0, 0) ((D, 0, 0) :: Q.flatten) (pairs T f κ Q fun x y =>
      Nat.ble (low * D ^ 4) ((D - l) * i * y * unit) &&! Nat.ble ((unit - high) * D ^ 4) ((D - l) * i * x * unit)) 0 0

section
variable {m f : ℕ} {E : Kind} {T : List Kind} (h : Listed m E T) (edges : Edges sel G E)
include h edges

theorem row_sound {a : Entry} (ha : 2 * a.2.2 + κ + 2 ≤ m * f) {l : List Entry} (hl : ∀ b ∈ l, 2 * b.2.2 + κ + 2 ≤ m * f) {k : ℕ → ℕ → Bool} {x y : ℕ}
    (ok : row T f κ a l k x y = true) : ∃ x' y', k x' y' = true ∧
      (x' : ℚ) ≤ x + (l.map fun b => (a.1 : ℚ) * (b.1 * ind (Same sel G κ (a.2.1 ^^^ b.2.1)))).sum ∧
      (y' : ℚ) ≤ y + (l.map fun b => (a.1 : ℚ) * (b.1 * ind (Other sel G κ (a.2.1 ^^^ b.2.1)))).sum := by
  induction l generalizing x y with
  | nil => exact ⟨x, y, ok, by simp, by simp⟩
  | cons b l ih =>
    change force _ (fun v => force _ fun p => force _ fun B => judge T f κ v B (force (Nat.add x p) fun x => row T f κ a l k x y)
      (force (Nat.add y p) fun y => row T f κ a l k x y) (row T f κ a l k x y)) = true at ok
    rw [force_true, force_true, force_true] at ok
    have hb := hl b (.head _)
    have ih {x y : ℕ} := ih (x := x) (y := y) fun c hc => hl c (.tail _ hc)
    have pos (P : Prop) : (0 : ℚ) ≤ a.1 * (b.1 * ind P) := mul_nonneg (by positivity) (mul_nonneg (by positivity) (ind_nonneg _))
    simp only [List.map_cons, List.sum_cons]
    rcases judge_sound h edges (show Nat.add a.2.2 b.2.2 + κ + 2 ≤ m * f by show a.2.2 + b.2.2 + κ + 2 ≤ _; omega) ok with ⟨ok, is⟩ | ⟨ok, is⟩ | ok
    · obtain ⟨x', y', ok, le, le'⟩ := ih (x := x + a.1 * b.1) (y := y) (by rw [force_true] at ok; exact ok)
      refine ⟨x', y', ok, le.trans ?_, le'.trans ?_⟩
      · rw [show Nat.xor a.2.1 b.2.1 = a.2.1 ^^^ b.2.1 from rfl] at is
        rw [ind_true is]; push_cast; linarith
      · linarith [pos (Other sel G κ (a.2.1 ^^^ b.2.1))]
    · obtain ⟨x', y', ok, le, le'⟩ := ih (x := x) (y := y + a.1 * b.1) (by rw [force_true] at ok; exact ok)
      refine ⟨x', y', ok, le.trans ?_, le'.trans ?_⟩
      · linarith [pos (Same sel G κ (a.2.1 ^^^ b.2.1))]
      · rw [show Nat.xor a.2.1 b.2.1 = a.2.1 ^^^ b.2.1 from rfl] at is
        rw [ind_true is]; push_cast; linarith
    · obtain ⟨x', y', ok, le, le'⟩ := ih ok
      exact ⟨x', y', ok, le.trans (by linarith [pos (Same sel G κ (a.2.1 ^^^ b.2.1))]), le'.trans (by linarith [pos (Other sel G κ (a.2.1 ^^^ b.2.1))])⟩

omit h edges in
theorem singles_flat {D : ℕ} (Q : List (List Entry)) (g : ℕ → ℚ) : singles D Q g = (Q.flatten.map fun b => (b.1 : ℚ) / D * g b.2.1).sum := by
  induction Q with
  | nil => rfl
  | cons q Q ih => rw [List.flatten_cons, List.map_append, List.sum_append, ← ih]; rfl

omit h edges in
theorem row_singles {D : ℕ} (D₀ : 0 < D) (Q : List (List Entry)) (a : ℚ) (g : ℕ → ℚ) : (Q.flatten.map fun b => a * ((b.1 : ℚ) * g b.2.1)).sum = a * D * singles D Q g := by
  rw [singles_flat, ← List.sum_map_mul_left]
  refine congrArg _ (List.map_congr_left fun b _ => ?_)
  have : (D : ℚ) ≠ 0 := by exact_mod_cast D₀.ne'
  field_simp

theorem pairs_sound {D : ℕ} (D₀ : 0 < D) {Q : List (List Entry)} (hQ : ∀ b ∈ Q.flatten, 2 * b.2.2 + κ + 2 ≤ m * f) {k : ℕ → ℕ → Bool} {x y : ℕ}
    (ok : pairs T f κ Q k x y = true) : ∃ x' y', k x' y' = true ∧
      (x' : ℚ) ≤ x + D * D * doubles D Q (fun e => ind (Same sel G κ e)) ∧ (y' : ℚ) ≤ y + D * D * doubles D Q (fun e => ind (Other sel G κ e)) := by
  induction Q generalizing x y with
  | nil => exact ⟨x, y, ok, by simp [doubles], by simp [doubles]⟩
  | cons q Q ih =>
    rw [List.flatten_cons] at hQ
    have rest : ∀ b ∈ Q.flatten, 2 * b.2.2 + κ + 2 ≤ m * f := fun b hb => hQ b (List.mem_append_right _ hb)
    have each (r : List Entry) (hr : ∀ b ∈ r, 2 * b.2.2 + κ + 2 ≤ m * f) {x y : ℕ}
        (ok : List.rec (motive := fun _ => ℕ → ℕ → Bool) (pairs T f κ Q k) (fun a _ next => row T f κ a Q.flatten next) r x y = true) :
        ∃ x' y', pairs T f κ Q k x' y' = true ∧
          (x' : ℚ) ≤ x + D * D * mine D r (fun e => singles D Q fun e' => ind (Same sel G κ (e ^^^ e'))) ∧
          (y' : ℚ) ≤ y + D * D * mine D r (fun e => singles D Q fun e' => ind (Other sel G κ (e ^^^ e'))) := by
      induction r generalizing x y with
      | nil => exact ⟨x, y, ok, by simp [mine], by simp [mine]⟩
      | cons a r go =>
        obtain ⟨x₁, y₁, ok, l₁, l₁'⟩ := row_sound h edges (hr a (.head _)) rest ok
        obtain ⟨x₂, y₂, ok, l₂, l₂'⟩ := go (fun b hb => hr b (.tail _ hb)) ok
        rw [row_singles D₀ Q (a.1 : ℚ) fun e => ind (Same sel G κ (a.2.1 ^^^ e))] at l₁
        rw [row_singles D₀ Q (a.1 : ℚ) fun e => ind (Other sel G κ (a.2.1 ^^^ e))] at l₁'
        have D' : (D : ℚ) ≠ 0 := by exact_mod_cast D₀.ne'
        have part (g : ℕ → ℚ) : (D : ℚ) * D * mine D (a :: r) g = a.1 * D * g a.2.1 + D * D * mine D r g := by
          simp only [mine, List.map_cons, List.sum_cons]; field_simp
        exact ⟨x₂, y₂, ok, l₂.trans (by rw [part]; linarith), l₂'.trans (by rw [part]; linarith)⟩
    obtain ⟨x₁, y₁, ok, l₁, l₁'⟩ := each q (fun b hb => hQ b (List.mem_append_left _ hb)) ok
    obtain ⟨x₂, y₂, ok, l₂, l₂'⟩ := ih rest ok
    exact ⟨x₂, y₂, ok, l₂.trans (by rw [doubles]; linarith), l₂'.trans (by rw [doubles]; linarith)⟩
end

/-! ## From the circuit to the list of joined errors -/

/-- **The joined errors**: `S` says at most what the circuit says, but for the loss `l / D`. -/
structure Joined (C : Circuit) (sel : List ℕ) (D l : ℕ) (S : List Kind) : Prop where
  pos : 0 < D
  bit : C.observables.length = 1
  le : ∀ g : ℕ → ℚ, (∀ v, 0 ≤ g v) → (1 - (l : ℚ) / D) * mean D S g 0 ≤ C.expect fun s o => g (look sel s o)

/-- The check for it. -/
noncomputable def joins (C : Circuit) (hints : List (List ℕ)) (sel : List ℕ) (D l : ℕ) (S : List Kind) : Bool :=
  Nat.blt 0 C.den &&! Nat.ble 8 D &&! Nat.beq C.observables.length 1 &&! force (Nat.succ sel.length) fun q =>
    pass q (turned C sel) C.ops fun _ _ S' => shorten D C.den hints S' fun F O l' => Nat.ble l' l &&! decide (rest F O = S)

theorem joins_sound {C : Circuit} {hints : List (List ℕ)} {sel : List ℕ} {D l : ℕ} {S : List Kind} (h : joins C hints sel D l S = true) : Joined C sel D l S := by
  obtain ⟨den₀, h⟩ := if_true'.1 h
  obtain ⟨eight, h⟩ := if_true'.1 h
  obtain ⟨bit, h⟩ := if_true'.1 h
  have eight : 8 ≤ D := Nat.ble_eq ▸ eight
  have D₀ : 0 < D := by omega
  rw [force_true] at h
  obtain ⟨X, Z, S', seen, h⟩ := pass_sound (turned_views C sel) (fun i => look_lt _ _) C.ops h
  obtain ⟨-, F, O, l', under, h⟩ := shorten_sound D₀ (Nat.blt_eq ▸ den₀) eight S' h
  obtain ⟨less, same⟩ := if_true'.1 h
  have less : l' ≤ l := Nat.ble_eq ▸ less
  obtain rfl := of_decide_eq_true same
  refine ⟨D₀, Nat.eq_of_beq_eq_true bit, fun g g₀ => ?_⟩
  have law : C.expect (fun s o => g (look sel s o)) = mean C.den S' g 0 := by
    have := seen.law C.den g .none
    rw [Sweep.finish_none] at this
    exact this.trans (congrArg _ (view_none C sel))
  rw [law]
  refine le_trans (mul_le_mul_of_nonneg_right ?_ (mean_nonneg D₀ (fun c hc => ?_) g₀ 0)) (under.le g g₀ 0)
  · have : (l' : ℚ) / D ≤ l / D := div_le_div_of_nonneg_right (by exact_mod_cast less) (by positivity)
    linarith
  · rcases List.mem_append.1 hc with hc | hc
    · obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc
      have := under.flips a ha
      show a.1 + 0 ≤ D; omega
    · exact under.others c hc

/-- With this probability nothing happens, at least. -/
noncomputable def still (D i : ℕ) (S : List Kind) : Bool := Nat.ble (i * D ^ S.length) ((S.map fun c => D - Syndromes.mass c).prod * D)

theorem still_sound {D i : ℕ} (D₀ : 0 < D) {S : List Kind} (fair : ∀ c ∈ S, Syndromes.mass c ≤ D) (h : still D i S = true) : (i : ℚ) / D ≤ idle D S := by
  have D' : (0 : ℚ) < D := by exact_mod_cast D₀
  have e : idle D S = ((S.map fun c => D - Syndromes.mass c).prod : ℕ) / (D : ℚ) ^ S.length := by
    clear h
    induction S with
    | nil => simp [idle]
    | cons c S ih =>
      have ih := ih fun c hc => fair c (.tail _ hc)
      rw [idle, List.map_cons, List.prod_cons, ← idle, ih, List.map_cons, List.prod_cons, List.length_cons, pow_succ, Nat.cast_mul, Nat.cast_sub (fair c (.head _))]
      field_simp
  have h : (i : ℚ) * D ^ S.length ≤ ((S.map fun c => D - Syndromes.mass c).prod : ℕ) * D := by exact_mod_cast Nat.le_of_ble_eq_true h
  rw [e, div_le_div_iff₀ D' (by positivity)]
  exact h

theorem odds_fair {D : ℕ} : ∀ {S : List Kind} {Q : List (List Entry)}, odds D S Q = true → ∀ c ∈ S, Syndromes.mass c ≤ D
  | [], [], _, _, hc => by cases hc
  | c :: S, q :: Q, h, d, hd => by
    simp only [odds, Bool.and_eq_true] at h
    rcases List.mem_cons.1 hd with rfl | hd
    · exact (show _ < D from Nat.blt_eq ▸ h.1.1).le
    · exact odds_fair h.2 d hd
  | [], _ :: _, h, _, _ => by simp [odds] at h
  | _ :: _, [], h, _, _ => by simp [odds] at h

/-! ## Both ends -/

/-- The edges of the graph that flip bits of `sel`, as numbers. -/
theorem edges_of {sel : List ℕ} {G : Graph} {E : Kind} (h : gather sel (scope sel) G (fun E' => decide (E' = E)) = true) : Edges sel G E := by
  obtain ⟨E', edges, same⟩ := gather_sound sel G h
  exact of_decide_eq_true same ▸ edges

/-- **The check of the kernel says both ends**, for all sets of edges that weigh at most `κ` more than a lightest one: the cases with two errors at most are added up, and those with three or more are between the ends. -/
theorem few_sound {C : Circuit} (proper : C.Proper) {sel : List ℕ} {G : Graph} {κ D l i m f low high unit : ℕ} {S : List Kind} {Q : List (List Entry)} {E : Kind} {T : List Kind}
    (joined : Joined C sel D l S) (some : odds D S Q = true) (nothing : still D i S = true) (edges : Edges sel G E) (table : listed m E T = true)
    (ok : adds D l i κ m f T Q low high unit = true) : Syndromes.Near C sel G κ (low / unit) (high / unit) := by
  have D₀ := joined.pos
  have D' : (0 : ℚ) < D := by exact_mod_cast D₀
  have table := listed_sound table
  obtain ⟨enough, ok⟩ := if_true'.1 ok
  obtain ⟨enough₀, ok⟩ := if_true'.1 ok
  obtain ⟨unit₀, ok⟩ := if_true'.1 ok
  obtain ⟨small, ok⟩ := if_true'.1 ok
  have small : l ≤ D := Nat.ble_eq ▸ small
  have unit₀ : (0 : ℚ) < unit := by exact_mod_cast (Nat.blt_eq ▸ unit₀ : 0 < unit)
  have enough₀ : κ + 2 ≤ m * f := Nat.ble_eq ▸ enough₀
  have enough : ∀ b ∈ Q.flatten, 2 * b.2.2 + κ + 2 ≤ m * f := fun b hb => Nat.le_of_ble_eq_true (List.all_eq_true.1 enough b hb)
  obtain ⟨x₁, y₁, ok, hx₁, hy₁⟩ := row_sound table edges (a := (D, 0, 0)) (by show 2 * 0 + κ + 2 ≤ _; omega)
    (fun b hb => by rcases List.mem_cons.1 hb with rfl | hb; exact (by show 2 * 0 + κ + 2 ≤ _; omega); exact enough b hb) ok
  obtain ⟨x, y, ok, hx, hy⟩ := pairs_sound table edges D₀ enough ok
  obtain ⟨hl, hu⟩ := if_true'.1 ok
  have still := still_sound D₀ (odds_fair some) nothing
  -- all cases together, for one of the two ways
  have total {g : ℕ → ℚ} (g₀ : ∀ v, 0 ≤ g v) {z₁ z : ℕ} (h₁ : (z₁ : ℚ) ≤ (0 : ℕ) + (((D, 0, 0) :: Q.flatten).map fun b : Entry => (D : ℚ) * (b.1 * g (0 ^^^ b.2.1))).sum)
      (h₂ : (z : ℚ) ≤ z₁ + D * D * doubles D Q g) {a : ℕ} (le : a * D ^ 4 ≤ (D - l) * i * z * unit) : (a : ℚ) / unit ≤ C.expect fun s o => g (look sel s o) := by
    refine le_trans ?_ (joined.le g g₀)
    have few := (few_le D₀ some g₀ 0)
    simp only [Nat.zero_xor] at few h₁
    rw [List.map_cons, List.sum_cons, row_singles D₀ Q (D : ℚ) g] at h₁
    have W : (z : ℚ) / (D * D) ≤ g 0 + singles D Q g + doubles D Q g := by
      rw [div_le_iff₀ (by positivity)]
      push_cast at h₁ ⊢
      linarith
    have lost : (0 : ℚ) ≤ 1 - l / D := by rw [sub_nonneg, div_le_one D']; exact_mod_cast small
    have le : (a : ℚ) * D ^ 4 ≤ (D - l) * i * z * unit := by
      have : ((a * D ^ 4 : ℕ) : ℚ) ≤ (((D - l) * i * z * unit : ℕ) : ℚ) := by exact_mod_cast le
      rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, Nat.cast_sub small, Nat.cast_pow] at this
      exact this
    calc (a : ℚ) / unit ≤ (1 - l / D) * (i / D * (z / (D * D))) := by
          rw [div_le_iff₀ unit₀]
          have : (1 - (l : ℚ) / D) * (i / D * (z / (D * D))) * unit = (D - l) * i * z * unit / D ^ 4 := by field_simp
          rw [this, le_div_iff₀ (by positivity)]; exact le
      _ ≤ (1 - l / D) * (idle D S * (g 0 + singles D Q g + doubles D Q g)) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul still W (by positivity) few.2) lost
      _ ≤ (1 - l / D) * mean D S g 0 := mul_le_mul_of_nonneg_left few.1 lost
  have mono {f g : ℕ → ℕ → ℚ} (le : ∀ s l, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
    rw [← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _ _
  have part_eq {part : ℕ → ℕ} (same : ∀ s, select sel (part s) = select sel s) (s l : ℕ) : look sel (part s) l = look sel s l := by rw [look_eq, look_eq, same]
  have half (s l o : ℕ) : look sel s l / 2 = look sel s o / 2 := by simp only [look_eq]; omega
  refine ⟨proper, fun part same => ?_, fun part same => ?_⟩
  · refine (total (fun v => ind_nonneg _) hy₁ hy (Nat.ble_eq ▸ hl)).trans (mono fun s l => ind_mono fun other x best equal => ?_)
    have := other (part s) x best (by rw [part_eq same]; exact half ..)
    rw [part_eq same, equal] at this
    exact this rfl
  · have bit : C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l)) = C.expect fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l % 2) := by
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext s
      dsimp only
      rw [Nat.mod_eq_of_lt (one_lt joined.bit)]
    have le := total (fun v => ind_nonneg _) hx₁ hx (Nat.ble_eq ▸ hu)
    have rest : C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l % 2)) ≤ C.expect fun s l => ind (¬ Same sel G κ (look sel s l)) := by
      refine mono fun s l => ind_mono fun some is => some fun x best => ?_
      have := is (part s) x best (by rw [part_eq same]; exact half ..)
      rw [part_eq same, look_eq, look_eq] at this
      have := edges.small x
      omega
    have both := C.expect_not fun s l => Same sel G κ (look sel s l)
    rw [bit]
    have big : 1 - (high : ℚ) / unit ≤ ((unit - high : ℕ) : ℚ) / unit := by
      rw [sub_le_iff_le_add, ← add_div, le_div_iff₀ unit₀, one_mul]
      exact_mod_cast (by omega : unit ≤ unit - high + high)
    linarith

end LogicalQ.Few
