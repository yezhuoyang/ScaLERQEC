import LerProof.Ruler
import LerProof.Vec
/-!
# Many rows in one number

A row of the ruler has one lane for each arc.  Here many rows stand one behind the other in one number, each in a block of its own, a
*frame*.  The kernel then compares all of them with one operation, and `race` sums up the prices of the winners in each frame.
-/
namespace LerProof
open DecoderProof
namespace Grid

/-! ### Numbers in blocks -/

/-- Some numbers one behind the other, with `b` bits each. -/
def stack (b : Nat) : List Nat → Nat
  | [] => 0
  | x :: l => stack b l * 2 ^ b + x

theorem stack_append (b : Nat) (l l' : List Nat) : stack b (l ++ l') = stack b l + stack b l' * 2 ^ (b * l.length) := by
  induction l with
  | nil => simp [stack]
  | cons x l ih =>
    rw [List.cons_append, stack, stack, ih, List.length_cons, Nat.mul_succ, Nat.pow_add, Nat.add_mul, Nat.mul_assoc]; omega

theorem lane_stack {b : Nat} {l : List Nat} (h : ∀ x ∈ l, x < 2 ^ b) (i : Nat) : lane b (stack b l) i = l.getD i 0 := by
  induction l generalizing i with
  | nil => simp [stack, lane]
  | cons x l ih =>
    have hx := h x (by simp)
    cases i with
    | zero =>
      rw [lane_zero, stack, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hx]; rfl
    | succ i =>
      rw [lane_succ, stack, Nat.mul_comm, Nat.mul_add_div (Nat.two_pow_pos b), Nat.div_eq_of_lt hx, Nat.add_zero,
        ih fun y hy => h y (by simp [hy])]
      rfl

/-- The blocks of a function on the first numbers. -/
theorem lane_stack_range {b n : Nat} {g : Nat → Nat} (h : ∀ i < n, g i < 2 ^ b) (i : Nat) :
    lane b (stack b ((List.range n).map g)) i = if i < n then g i else 0 := by
  rw [lane_stack fun x hx => ?_, List.getD_eq_getElem?_getD, List.getElem?_map]
  · by_cases c : i < n
    · rw [if_pos c, List.getElem?_range c]; rfl
    · rw [if_neg c, List.getElem?_eq_none (by simpa using c)]; rfl
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hx
    exact h j (List.mem_range.1 hj)

theorem stack_add (b : Nat) {α : Type} (f g : α → Nat) (l : List α) :
    stack b (l.map fun a => f a + g a) = stack b (l.map f) + stack b (l.map g) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, stack, ih, Nat.add_mul]; omega

theorem stack_mul (b c : Nat) {α : Type} (f : α → Nat) (l : List α) : stack b (l.map fun a => c * f a) = c * stack b (l.map f) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, stack, ih, Nat.mul_add, Nat.mul_assoc]

theorem stack_zero (b : Nat) {α : Type} (l : List α) : stack b (l.map fun _ => 0) = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, stack, ih, Nat.zero_mul]

theorem stack_sum (b : Nat) {α β : Type} (f : β → α → Nat) (l : List α) (m : List β) :
    stack b (l.map fun a => (m.map fun x => f x a).sum) = (m.map fun x => stack b (l.map (f x))).sum := by
  induction m with
  | nil => exact stack_zero b l
  | cons x m ih => simp only [List.map_cons, List.sum_cons]; rw [stack_add, ih]

/-- The lanes of a block. -/
theorem lane_block {w n i q : Nat} (hq : q < n) (x : Nat) : lane w x (n * i + q) = lane w (lane (w * n) x i) q :=
  (Vec.lane_lane w x i hq).symm

/-- `stack` in halves, for the kernel: the first `2 ^ d` values of a list as one number, and the rest of the list.  One value after
the other would need `2 ^ d` numbers of the full size. -/
noncomputable def heap {α : Type} (b : Nat) (g : α → Nat) (d : Nat) : List α → (Nat → List α → Nat) → Nat :=
  Nat.rec (fun L k => List.rec (k 0 []) (fun x l _ => k (g x) l) L)
    (fun d ih L k => ih L fun x L => List.rec (k x [])
      (fun y l _ => ih (y :: l) fun z L => k (Nat.add x (Nat.shiftLeft z (Nat.mul b (Nat.pow 2 d)))) L) L) d

theorem heap_eq {α : Type} (b : Nat) (g : α → Nat) (d : Nat) (L : List α) (k : Nat → List α → Nat) :
    heap b g d L k = k (stack b ((L.take (2 ^ d)).map g)) (L.drop (2 ^ d)) := by
  induction d generalizing L k with
  | zero =>
    cases L with
    | nil => rfl
    | cons x l => show k (g x) l = k (0 * 2 ^ b + g x) l; rw [Nat.zero_mul, Nat.zero_add]
  | succ d ih =>
    show heap b g d L _ = _
    rw [ih, show 2 ^ (d + 1) = 2 ^ d + 2 ^ d by rw [Nat.pow_succ]; omega, List.take_add, List.map_append, stack_append, ← List.drop_drop]
    cases e : L.drop (2 ^ d) with
    | nil => simp [stack]
    | cons y l =>
      show heap b g d (y :: l) _ = _
      have long : 2 ^ d < L.length := by
        rcases Nat.lt_or_ge (2 ^ d) L.length with h | h
        · exact h
        · rw [List.drop_eq_nil_of_le h] at e; cases e
      rw [ih, List.length_map, List.length_take, Nat.min_eq_left (Nat.le_of_lt long), ← Nat.shiftLeft_eq]; rfl

/-- All values of a list as one number. -/
noncomputable def heapAll {α : Type} (b : Nat) (g : α → Nat) (L : List α) : Nat :=
  heap b g (Nat.log2 L.length + 1) L fun x _ => x

theorem heapAll_eq {α : Type} (b : Nat) (g : α → Nat) (L : List α) : heapAll b g L = stack b (L.map g) := by
  rw [heapAll, heap_eq, List.take_of_length_le (Nat.le_of_lt Nat.lt_log2_self)]

/-- The same number in each of `2 ^ d` blocks. -/
noncomputable def double (b x d : Nat) : Nat := Nat.rec x (fun d y => Nat.add y (Nat.shiftLeft y (Nat.mul b (Nat.pow 2 d)))) d

theorem double_eq (b x d : Nat) : double b x d = fill b x (2 ^ d) := by
  rw [← rep_eq]
  induction d with
  | zero => rfl
  | succ d ih => show Nat.add (double b x d) (Nat.shiftLeft (double b x d) _) = _; rw [ih]; rfl

/-- The same number in each of `n` blocks. -/
noncomputable def spread (b n x : Nat) : Nat :=
  Nat.mod (double b x (Nat.succ (Nat.log2 (Nat.pred n)))) (Nat.pow 2 (Nat.mul b n))

theorem spread_eq {b x : Nat} (hb : 0 < b) (hx : x < 2 ^ b) (n : Nat) : spread b n x = fill b x n := by
  rw [spread, double_eq]
  refine fill_mod hb hx ?_
  have := @Nat.lt_log2_self (Nat.pred n)
  have := Nat.succ_pred_eq_of_pos (n := n)
  rw [Nat.succ_eq_add_one]; omega

/-- The same number in all blocks. -/
theorem stack_const {b x : Nat} (hb : 0 < b) (hx : x < 2 ^ b) (n : Nat) : stack b ((List.range n).map fun _ => x) = fill b x n :=
  lane_ext hb fun i => by rw [lane_stack_range fun _ _ => hx, lane_fill hx]

/-- One in each of `n` lanes, with one division. -/
def ones (w n : Nat) : Nat := (2 ^ (w * n) - 1) / (2 ^ w - 1)

theorem ones_eq {w : Nat} (h : 0 < w) (n : Nat) : ones w n = fill w 1 n := by
  have e : fill w 1 n * (2 ^ w - 1) = 2 ^ (w * n) - 1 := by
    induction n with
    | zero => simp [fill]
    | succ n ih =>
      have a := Nat.two_pow_pos w
      have b := Nat.two_pow_pos (w * n)
      rw [fill, Nat.shiftLeft_eq, Nat.add_mul, Nat.one_mul, Nat.mul_right_comm, ih, Nat.sub_mul, Nat.one_mul, ← Nat.pow_add, Nat.mul_succ]
      have : 2 ^ w ≤ 2 ^ (w * n + w) := Nat.pow_le_pow_right (by decide) (by omega)
      omega
  have : 0 < 2 ^ w - 1 := by have := Nat.pow_lt_pow_right (show 1 < 2 by decide) h; omega
  rw [ones, ← e, Nat.mul_div_cancel _ this]

/-! ### The sum in each frame -/

theorem tot_eq_sum (n : Nat) (f : Nat → Nat) : tot n f = ((List.range n).map f).sum := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ih, List.range_succ, List.map_append, List.sum_append, Nat.add_comm]; simp

/-- A function that repeats itself. -/
theorem tot_frames (c n : Nat) (f : Nat → Nat) : tot (c * n) (fun i => f (i % c)) = n * tot c f := by
  have split (a : Nat) (g : Nat → Nat) (b : Nat) : tot (a + b) g = tot a g + tot b fun i => g (a + i) := by
    induction b with
    | zero => rfl
    | succ b ih => rw [← Nat.add_assoc, tot, ih, tot]; omega
  induction n with
  | zero => rw [Nat.mul_zero, Nat.zero_mul]; rfl
  | succ n ih =>
    rw [Nat.mul_succ, split, ih, Nat.succ_mul]
    congr 1
    exact tot_congr fun i hi => by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hi]

/-- Lanes that are empty add nothing. -/
theorem tot_pad (m k : Nat) (f : Nat → Nat) : tot (m + k) (fun i => if i < m then f i else 0) = tot m f := by
  induction k with
  | zero => exact tot_congr fun i hi => if_pos hi
  | succ k ih => rw [← Nat.add_assoc, tot, ih, if_neg (by omega), Nat.zero_add]

/-- The sums of the rests of a list. -/
def rests : List Nat → List Nat
  | [] => []
  | x :: l => (x + l.sum) :: rests l

theorem rests_getD (l : List Nat) (i : Nat) : (rests l).getD i 0 = (l.drop i).sum := by
  induction l generalizing i with
  | nil => simp [rests]
  | cons x l ih =>
    cases i with
    | zero => simp [rests]
    | succ i => exact ih i

theorem rests_le (l : List Nat) : ∀ x ∈ rests l, x ≤ l.sum := by
  induction l with
  | nil => simp [rests]
  | cons a l ih =>
    intro x hx
    rcases List.mem_cons.1 hx with rfl | hx
    · simp
    · have := ih x hx; simp only [List.sum_cons]; omega

/-- A division by `2 ^ w - 1` gives the sums of all rests. -/
theorem stack_rests (w : Nat) (l : List Nat) : stack w (rests l) * (2 ^ w - 1) + l.sum = stack w l * 2 ^ w := by
  have pos := Nat.two_pow_pos w
  induction l with
  | nil => simp [rests, stack]
  | cons x l ih =>
    rw [rests, stack, stack, List.sum_cons]
    generalize 2 ^ w = z at *
    obtain ⟨z, rfl⟩ : ∃ y, z = y + 1 := ⟨z - 1, by omega⟩
    simp only [Nat.add_sub_cancel] at *
    grind

/-- The sums in the frames of `z`. -/
noncomputable def frameSums (w b mask z : Nat) : Nat :=
  (fun t => Nat.sub t (Nat.shiftRight t b)) (Nat.land (Nat.div (Nat.shiftLeft z w) (Nat.sub (Nat.pow 2 w) 1)) mask)

theorem frameSums_eq {w c n z : Nat} {V : Nat → Nat} (hw : 0 < w) (hc : 0 < c) (hz : Packs w (c * n) z V)
    (small : tot (c * n) V < 2 ^ w - 1) :
    frameSums w (w * c) (fill (w * c) (2 ^ w - 1) n) z = stack (w * c) ((List.range n).map fun γ => tot c fun j => V (c * γ + j)) := by
  let l := (List.range (c * n)).map V
  have len : l.length = c * n := by simp [l]
  have sum : l.sum < 2 ^ w - 1 := by rw [← tot_eq_sum]; exact small
  have hb : 0 < w * c := Nat.mul_pos hw hc
  have pos := Nat.two_pow_pos w
  have up : 2 ^ w ≤ 2 ^ (w * c) := Nat.pow_le_pow_right (by decide) (Nat.le_mul_of_pos_right _ hc)
  have ez : z = stack w l := lane_ext hw fun j => by rw [hz j, lane_stack_range fun i hi => hz.lt hi]
  have quot : z <<< w / (2 ^ w - 1) = stack w (rests l) := by
    rw [ez, Nat.shiftLeft_eq, ← stack_rests, Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt sum, Nat.add_zero]
  have rest_lt (i : Nat) : (l.drop i).sum < 2 ^ w - 1 := by
    have : l.sum = (l.take i).sum + (l.drop i).sum := by rw [← List.sum_append, List.take_append_drop]
    omega
  have low (γ : Nat) : lane (w * c) (stack w (rests l)) γ % 2 ^ w = (l.drop (c * γ)).sum := by
    have := Vec.lane_lane (m := c) w (stack w (rests l)) γ hc
    rw [lane_zero, Nat.add_zero] at this
    rw [this, lane_stack fun x hx => by have := rests_le l x hx; omega, rests_getD]
  let A (γ : Nat) := (l.drop (c * γ)).sum
  have A_lt (γ : Nat) : A γ < 2 ^ (w * c) := by have := rest_lt (c * γ); show (l.drop _).sum < _; omega
  have top : A n = 0 := by show (l.drop (c * n)).sum = 0; rw [List.drop_eq_nil_of_le (Nat.le_of_eq len)]; rfl
  have et : stack w (rests l) &&& fill (w * c) (2 ^ w - 1) n = stack (w * c) ((List.range n).map A) := lane_ext hb fun γ => by
    rw [lane_and, lane_fill (by omega), lane_stack_range fun i _ => A_lt i]
    split
    · rw [Nat.and_two_pow_sub_one_eq_mod, low]
    · exact Nat.and_zero _
  have es : stack (w * c) ((List.range n).map A) >>> (w * c) =
      stack (w * c) ((List.range n).map fun γ => A (γ + 1)) := lane_ext hb fun γ => by
    have := lane_shiftRight (w * c) (stack (w * c) ((List.range n).map A)) 1 γ
    rw [Nat.mul_one] at this
    rw [this, lane_stack_range fun i _ => A_lt i, lane_stack_range fun i _ => A_lt _]
    by_cases h : γ < n
    · rw [if_pos h]
      split
      · rfl
      · obtain rfl : n = γ + 1 := by omega
        exact top.symm
    · rw [if_neg h, if_neg (by omega)]
  have step : ∀ γ ∈ List.range n, A γ = (tot c fun j => V (c * γ + j)) + A (γ + 1) := fun γ hγ => by
    have hγ := List.mem_range.1 hγ
    have room : c * γ + c ≤ c * n := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hγ
    show (l.drop (c * γ)).sum = _ + (l.drop (c * (γ + 1))).sum
    rw [Nat.mul_succ, ← List.drop_drop, tot_eq_sum, ← List.sum_append]
    conv => lhs; rw [← List.take_append_drop c (l.drop (c * γ))]
    congr 2
    refine List.ext_getElem (by simp [len]; omega) fun i a b => ?_
    simp [l]
  show (z <<< w / (2 ^ w - 1) &&& fill (w * c) (2 ^ w - 1) n) - (z <<< w / (2 ^ w - 1) &&& fill (w * c) (2 ^ w - 1) n) >>> (w * c) = _
  rw [quot, et, es]
  conv => lhs; arg 1; rw [List.map_congr_left step, stack_add]
  exact Nat.add_sub_cancel _ _

/-- Rows in frames. -/
theorem Packs.stack {w c n : Nat} {x : Nat → Nat} {f : Nat → Nat → Nat} (hw : 0 < w) (hc : 0 < c) (h : ∀ γ < n, Packs w c (x γ) (f γ)) :
    Packs w (c * n) (stack (w * c) ((List.range n).map x)) fun i => f (i / c) (i % c) := fun i => by
  have lt (γ : Nat) (hγ : γ < n) : x γ < 2 ^ (w * c) := Vec.lt_of_lanes hw fun j hj => by rw [h γ hγ j, if_neg (by omega)]
  have hm := Nat.mod_lt i hc
  conv => lhs; rw [← Nat.div_add_mod i c]
  rw [lane_block hm, lane_stack_range lt]
  have iff : i / c < n ↔ i < c * n := by rw [Nat.div_lt_iff_lt_mul hc, Nat.mul_comm]
  by_cases hi : i < c * n
  · rw [if_pos hi, if_pos (iff.2 hi), h _ (iff.2 hi), if_pos hm]
  · rw [if_neg hi, if_neg fun h => hi (iff.1 h)]; simp [lane]

/-- The same row in all frames. -/
theorem Packs.fill {w c n x : Nat} {f : Nat → Nat} (hw : 0 < w) (hc : 0 < c) (h : Packs w c x f) :
    Packs w (c * n) (fill (w * c) x n) fun i => f (i % c) := by
  have lt : x < 2 ^ (w * c) := Vec.lt_of_lanes hw fun j hj => by rw [h j, if_neg (by omega)]
  have := Packs.stack (n := n) hw hc (x := fun _ => x) (f := fun _ => f) fun _ _ => h
  rwa [stack_const (Nat.mul_pos hw hc) lt] at this

/-- The prices of the winners in each frame.  `a` has the limits plus `top` less the first rows, and `y` has the second row in all
frames. -/
noncomputable def race (w b top costs mask a y : Nat) : Nat :=
  frameSums w b mask (Nat.land costs (Nat.mul (Nat.sub (Nat.pow 2 w) 1) (Nat.shiftRight (Nat.land (Nat.sub a y) top) (Nat.sub w 1))))

theorem race_eq {w c n X Y L C : Nat} {F G H K : Nat → Nat} (hw : 0 < w) (hc : 0 < c) (hX : Packs w (c * n) X F) (hY : Packs w (c * n) Y G)
    (hL : Packs w (c * n) L H) (hC : Packs w (c * n) C K) (lx : ∀ i < c * n, F i + G i < 2 ^ (w - 1)) (ll : ∀ i < c * n, H i < 2 ^ (w - 1))
    (small : tot (c * n) K < 2 ^ w - 1) :
    let top := 2 ^ (w - 1) * fill w 1 (c * n)
    race w (w * c) top C (fill (w * c) (2 ^ w - 1) n) ((L ||| top) - X) Y = stack (w * c) ((List.range n).map fun γ =>
      tot c fun j => if F (c * γ + j) + G (c * γ + j) ≤ H (c * γ + j) then K (c * γ + j) else 0) := by
  intro top
  have half : 2 ^ (w - 1) ≤ 2 ^ w := Nat.pow_le_pow_right (by decide) (Nat.sub_le _ _)
  have flags := Packs.test hw (hX.add hY fun i hi => Nat.lt_of_lt_of_le (lx i hi) half) hL lx ll
  have one (i : Nat) (_ : i < c * n) : (if F i + G i ≤ H i then 1 else 0) ≤ 1 := by split <;> omega
  have kept := (hC.keep flags one).congr (g := fun i => if F i + G i ≤ H i then K i else 0) fun i _ => by
    by_cases h : F i + G i ≤ H i <;> simp [h]
  have key := frameSums_eq hw hc kept (Nat.lt_of_le_of_lt (tot_mono fun i _ => by split <;> omega) small)
  rw [← key]
  show frameSums w (w * c) _ (C &&& (2 ^ w - 1) * (((L ||| top) - X - Y &&& top) >>> (w - 1))) = _
  rw [Nat.sub_sub]; rfl

end Grid
end LerProof
