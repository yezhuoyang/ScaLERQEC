import LerProof.Account
import LerProof.Frames
/-!
# Sums over the runs from a door, form by form

The prices of a run depend on its form and on the rows of the next door.  All next doors with the same form have the same factors, so
the kernel first adds up their rows, each with the weights of its runs (`Account.pool`), and then takes the sums with the factors
of the form only once (`poolMix`).  `pools_eq` says that the result is the sum over the next doors.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-! ### Rows in blocks -/

/-- The first half of each of `n` blocks. -/
def halves (w span n : Nat) : Nat := (2 ^ (w * span) - 1) * ones (w * (2 * span)) n

theorem lane_halves {w span n : Nat} (hw : 0 < w) (hs : 0 < span) (x : Nat) (i : Nat) :
    lane (w * (2 * span)) (x &&& halves w span n) i = if i < n then lane (w * (2 * span)) x i % 2 ^ (w * span) else 0 := by
  have pos : 0 < w * (2 * span) := Nat.mul_pos hw (by omega)
  have lt : 2 ^ (w * span) - 1 < 2 ^ (w * (2 * span)) := by
    have := Nat.two_pow_pos (w * span)
    have := Nat.pow_le_pow_right (show 0 < 2 by decide) (Nat.mul_le_mul_left w (show span ≤ 2 * span by omega))
    omega
  rw [lane_and, halves, ones_eq pos, fill_times, lane_fill lt]
  split
  · exact Nat.and_two_pow_sub_one_eq_mod _ _
  · exact Nat.and_zero _

/-! ### Sums over lists -/

theorem list_sum {α : Type} (g : α → Nat) (l : List α) : (List.rec 0 (fun a _ r => Nat.add r (g a)) l : Nat) = (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    show Nat.add (List.rec 0 (fun a _ r => Nat.add r (g a)) l) (g a) = _
    rw [ih, List.map_cons, List.sum_cons]; exact Nat.add_comm _ _

theorem sum_zero {α : Type} {f : α → Nat} {l : List α} (h : ∀ a ∈ l, f a = 0) : (l.map f).sum = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, List.sum_cons, h a (by simp), ih fun b hb => h b (by simp [hb])]

theorem sum_add {α : Type} (g h : α → Nat) (l : List α) : (l.map g).sum + (l.map h).sum = (l.map fun a => g a + h a).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ← ih]; omega

theorem sum_map_le {α : Type} {f g : α → Nat} {l : List α} (h : ∀ a ∈ l, f a ≤ g a) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h a (by simp)) (ih fun b hb => h b (by simp [hb]))

/-- The different numbers in a list. -/
noncomputable def kindsOf (l : List Nat) : List Nat := List.rec [] (fun a _ r => bif r.any (Nat.beq a) then r else a :: r) l

theorem kinds_cons (a : Nat) (l : List Nat) : kindsOf (a :: l) = if a ∈ kindsOf l then kindsOf l else a :: kindsOf l := by
  show (bif (kindsOf l).any (Nat.beq a) then kindsOf l else a :: kindsOf l) = _
  have : (kindsOf l).any (Nat.beq a) = decide (a ∈ kindsOf l) := by
    rw [Bool.eq_iff_iff, List.any_eq_true, decide_eq_true_eq]
    exact ⟨fun ⟨b, hb, e⟩ => by rwa [Nat.eq_of_beq_eq_true e], fun h => ⟨a, h, Nat.beq_refl a⟩⟩
  rw [this]
  by_cases h : a ∈ kindsOf l <;> simp [h]

theorem kinds_mem {a : Nat} {l : List Nat} : a ∈ kindsOf l ↔ a ∈ l := by
  induction l with
  | nil => exact Iff.rfl
  | cons b l ih =>
    rw [kinds_cons, List.mem_cons]
    split
    · rename_i h
      exact ⟨fun h' => Or.inr (ih.1 h'), fun h' => h'.elim (fun e => e ▸ h) ih.2⟩
    · rw [List.mem_cons, ih]

theorem kinds_nodup (l : List Nat) : (kindsOf l).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a l ih =>
    rw [kinds_cons]
    split
    · exact ih
    · rename_i h; exact List.nodup_cons.2 ⟨h, ih⟩

/-- A sum by the kinds of its terms. -/
theorem sum_kinds {α : Type} {key : α → Nat} (F : α → Nat) {K : List Nat} (nodup : K.Nodup) {l : List α} (h : ∀ a ∈ l, key a ∈ K) :
    (K.map fun g => (l.map fun a => if key a = g then F a else 0).sum).sum = (l.map F).sum := by
  have one (k c : Nat) : ∀ {K : List Nat}, K.Nodup → k ∈ K → (K.map fun g => if k = g then c else 0).sum = c := by
    intro K nodup mem
    induction K with
    | nil => exact absurd mem List.not_mem_nil
    | cons g K ih =>
      obtain ⟨out, nodup⟩ := List.nodup_cons.1 nodup
      rw [List.map_cons, List.sum_cons]
      rcases List.mem_cons.1 mem with rfl | mem
      · rw [if_pos rfl, sum_zero fun g hg => if_neg fun e : k = g => out (e ▸ hg)]; rfl
      · rw [if_neg fun e : k = g => out (e ▸ mem), ih nodup mem, Nat.zero_add]
  induction l with
  | nil => exact sum_zero fun _ _ => rfl
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [← sum_add, one _ _ nodup (h a (by simp)), ih fun b hb => h b (by simp [hb])]

/-! ### Terms -/

theorem dot_append (row : Nat → Nat) (a b : List (Nat × Nat)) : dot row (a ++ b) = dot row a + dot row b := by
  rw [dot, List.map_append, List.sum_append]; rfl

theorem dot_cons (row : Nat → Nat) (p : Nat × Nat) (l : List (Nat × Nat)) : dot row (p :: l) = p.2 * row p.1 + dot row l := rfl

theorem dot_congr {row row' : Nat → Nat} {ts : List (Nat × Nat)} (h : ∀ p ∈ ts, row p.1 = row' p.1) : dot row ts = dot row' ts :=
  congrArg List.sum (List.map_congr_left fun p hp => by rw [h p hp])

theorem mul_sum {α : Type} (c : Nat) (g : α → Nat) (l : List α) : c * (l.map g).sum = (l.map fun a => c * g a).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, Nat.mul_add, ih]

theorem dot_sum {α : Type} (F : α → Nat → Nat) (l : List α) (ts : List (Nat × Nat)) :
    dot (fun i => (l.map fun a => F a i).sum) ts = (l.map fun a => dot (F a) ts).sum := by
  induction ts with
  | nil => exact (sum_zero fun _ _ => rfl).symm
  | cons p ts ih =>
    rw [dot_cons, ih, mul_sum, sum_add]; rfl

theorem dot_mul (c : Nat) (row : Nat → Nat) (ts : List (Nat × Nat)) : dot (fun i => c * row i) ts = c * dot row ts := by
  induction ts with
  | nil => rfl
  | cons p ts ih => rw [dot_cons, dot_cons, ih, Nat.mul_add, Nat.mul_left_comm]

/-- The factor of the row 0 in some terms, and the sum of the others for rows in blocks of `b` bits. -/
noncomputable def zeroPart (ts : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun p _ r => Prod.rec (fun i c => bif Nat.beq i 0 then Nat.add r c else r) p) ts
noncomputable def restPart (b x : Nat) (ts : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun p _ r => Prod.rec (fun i c => bif Nat.beq i 0 then r else Nat.add r (Nat.mul c (cut b x i))) p) ts

/-- For each list of terms the sum over the rows in `x`, in blocks.  Many terms are for the row 0, so these are one multiplication. -/
noncomputable def poolMix (b x : Nat) (L : List (List (Nat × Nat))) : Nat :=
  Nat.add (Nat.mul (heapAll b zeroPart L) (cut b x 0)) (heapAll b (restPart b x) L)

theorem poolMix_eq (b x : Nat) (L : List (List (Nat × Nat))) : poolMix b x L = stack b (L.map (dot (cut b x))) := by
  show heapAll b zeroPart L * cut b x 0 + heapAll b (restPart b x) L = _
  rw [heapAll_eq, heapAll_eq, Nat.mul_comm, ← stack_mul, ← stack_add]
  refine congrArg _ (List.map_congr_left fun ts h => ?_)
  clear h
  induction ts with
  | nil => rfl
  | cons p ts ih =>
    obtain ⟨i, c⟩ := p
    rw [dot_cons, ← ih]
    show cut b x 0 * (bif Nat.beq i 0 then zeroPart ts + c else zeroPart ts) +
      (bif Nat.beq i 0 then restPart b x ts else restPart b x ts + c * cut b x i) = _
    cases e : Nat.beq i 0 with
    | true =>
      obtain rfl := Nat.eq_of_beq_eq_true e
      simp only [cond_true, Nat.mul_add]; rw [Nat.mul_comm c]; omega
    | false => simp only [cond_false]; omega

namespace Account

section
variable (A : Account)

/-- The bits of a block: a row and as many empty lanes, which the shifts need. -/
def block : Nat := A.width * (2 * A.span)

/-- `dot` for the rows of a door. -/
noncomputable def rowSum (own : Bool) (t : Nat) (ts : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun p _ r => Prod.rec (fun i c => Nat.add r (Nat.mul c (A.row own t i))) p) ts

/-- The copies for all runs to a door. -/
noncomputable def bundle (own : Bool) (l : List Lot) : Nat := List.rec 0 (fun a _ r => Nat.add r (A.copies own a)) l

/-- The first `n` rows of one kind, in blocks. -/
noncomputable def half (own : Bool) (t n : Nat) : Nat :=
  Nat.land (bif own then A.page t else Nat.shiftRight (A.page t) (Nat.mul A.width A.span)) (halves A.width A.span n)

/-- The sum of these rows for the next doors with the form `g`, each with the copies of its runs. -/
noncomputable def pool (own : Bool) (key : Fan → Nat) (n g : Nat) (l : List Fan) : Nat :=
  List.rec 0 (fun f _ r => bif Nat.beq (key f) g then Nat.add r (Nat.mul (A.bundle own f.lots) (A.half (!own) f.next n)) else r) l

/-- The sums with the factors `T g` of the forms `g`, over all next doors.  The number of the form is computed first, so that the
kernel sees when two doors have the same form. -/
noncomputable def pools (own : Bool) (key : Fan → Nat) (T : Nat → List (List (Nat × Nat))) (n : Nat) (l : List Fan) : Nat :=
  List.rec 0 (fun g _ r => Nat.add r (force g fun g => poolMix A.block (A.pool own key n g l) (T g))) (kindsOf (l.map key))
end

variable {A : Account} {own : Bool} {t : Nat}

theorem block_pos (hw : 0 < A.width) : 0 < A.block := Nat.mul_pos hw (by rw [span]; omega)

theorem rowSum_eq (ts : List (Nat × Nat)) : A.rowSum own t ts = dot (A.row own t) ts := by
  induction ts with
  | nil => rfl
  | cons p ts ih =>
    show A.rowSum own t ts + p.2 * A.row own t p.1 = _
    rw [ih, dot, dot, List.map_cons, List.sum_cons, Nat.add_comm]

theorem bundle_eq (own : Bool) (l : List Lot) : A.bundle own l = (l.map (A.copies own)).sum := list_sum _ _

theorem row_lt (own : Bool) (t i : Nat) : A.row own t i < 2 ^ A.block := by
  refine Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ ?_))
  omega

/-- The rows of a door in the blocks of its number. -/
theorem lane_page (own : Bool) (t i : Nat) :
    lane A.block (bif own then A.page t else A.page t >>> (A.width * A.span)) i % 2 ^ (A.width * A.span) = A.row own t i := by
  show _ >>> (A.width * (2 * A.span) * i) % 2 ^ (A.width * (2 * A.span)) % _ = A.page t >>> _ % _
  rw [Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (Nat.mul_le_mul_left _ (by omega)))]
  cases own with
  | true => simp only [cond_true]; congr 2; rw [Nat.add_zero]; grind
  | false => simp only [cond_false]; rw [← Nat.shiftRight_add]; congr 2; grind

theorem half_eq (hw : 0 < A.width) (own : Bool) (t n : Nat) : A.half own t n = stack A.block ((List.range n).map (A.row own t)) :=
  lane_ext (block_pos hw) fun i => by
    rw [lane_stack_range fun i _ => row_lt own t i]
    refine (lane_halves hw (by rw [span]; omega) _ i).trans ?_
    split
    · exact lane_page own t i
    · rfl

/-- **The rows of the next doors may be added up first.** -/
theorem pools_eq (hw : 0 < A.width) {key : Fan → Nat} {T : Nat → List (List (Nat × Nat))} {n : Nat} {l : List Fan}
    (small : ∀ i < n, (l.map fun f => A.bundle own f.lots * A.row (!own) f.next i).sum < 2 ^ A.block)
    (few : ∀ f ∈ l, ∀ ts ∈ T (key f), ∀ p ∈ ts, p.1 < n) :
    A.pools own key T n l = (l.map fun f => A.bundle own f.lots * stack A.block ((T (key f)).map (dot (A.row (!own) f.next)))).sum := by
  rw [pools, list_sum fun g => force g fun g => poolMix A.block (A.pool own key n g l) (T g)]
  refine Eq.trans ?_ (sum_kinds (key := key) (fun f => A.bundle own f.lots * stack A.block ((T (key f)).map (dot (A.row (!own) f.next))))
    (kinds_nodup (l.map key)) fun f hf => kinds_mem.2 (List.mem_map.2 ⟨f, hf, rfl⟩))
  refine congrArg List.sum (List.map_congr_left fun g hg => ?_)
  rw [force_eq]
  obtain ⟨f₀, h₀, rfl⟩ := List.mem_map.1 (kinds_mem.1 hg)
  have here := few f₀ h₀
  clear few h₀ hg
  generalize key f₀ = g at here ⊢
  let F (f : Fan) (i : Nat) : Nat := if key f = g then A.bundle own f.lots * A.row (!own) f.next i else 0
  have pool : A.pool own key n g l = stack A.block ((List.range n).map fun i => (l.map fun f => F f i).sum) := by
    rw [stack_sum]
    clear small
    induction l with
    | nil => rfl
    | cons f l ih =>
      show (bif Nat.beq (key f) g then A.pool own key n g l + A.bundle own f.lots * A.half (!own) f.next n else A.pool own key n g l) = _
      rw [List.map_cons, List.sum_cons, ← ih]
      cases e : Nat.beq (key f) g with
      | true =>
        have e := Nat.eq_of_beq_eq_true e
        simp only [F, if_pos e, cond_true]
        rw [half_eq hw, stack_mul, Nat.add_comm]
      | false =>
        have e : key f ≠ g := fun h => by rw [h, Nat.beq_refl] at e; exact Bool.noConfusion e
        simp only [F, if_neg e, cond_false]
        rw [stack_zero, Nat.zero_add]
  have le (i : Nat) (hi : i < n) : (l.map fun f => F f i).sum < 2 ^ A.block :=
    Nat.lt_of_le_of_lt (sum_map_le fun f _ => by
      show (if _ then _ else _) ≤ _
      split
      · exact Nat.le_refl _
      · exact Nat.zero_le _) (small i hi)
  have rows (i : Nat) (hi : i < n) : cut A.block (A.pool own key n g l) i = (l.map fun f => F f i).sum := by
    rw [pool]; exact (lane_stack_range le i).trans (if_pos hi)
  rw [poolMix_eq, List.map_congr_left fun ts hts =>
    (dot_congr fun p hp => rows p.1 (here ts hts p hp)).trans (dot_sum F l ts), stack_sum]
  refine congrArg List.sum (List.map_congr_left fun f _ => ?_)
  by_cases e : key f = g
  · simp only [F, if_pos e]
    rw [e]
    exact (congrArg _ (List.map_congr_left fun ts _ => dot_mul _ _ _)).trans (stack_mul _ _ _ _)
  · simp only [F, if_neg e]
    have zero (ts : List (Nat × Nat)) : dot (fun _ => 0) ts = 0 := sum_zero fun _ _ => Nat.mul_zero _
    exact (congrArg _ (List.map_congr_left fun ts _ => zero ts)).trans (stack_zero _ _)

end Account
end Grid
end LerProof
