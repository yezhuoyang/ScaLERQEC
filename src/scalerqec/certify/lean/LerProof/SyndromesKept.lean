import LerProof.SyndromesGroups
/-!
# The exact sum over the syndromes that begin with zeros

Some experiments throw a shot away if one of the first detectors fires, and decode the others.  Then there are two numbers: how often a shot is kept, and how often it is kept and the
answer is not what the errors flip.  Both are sums over the syndromes in which the first detectors are 0.  These detectors are the last ones in `sel`, so their syndromes are the first
entries of the tables.

Only the sum is restricted.  The corrections are lightest among all corrections, as for a decoder that does not know about the choice of shots.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- **The check.**  The entries below `2 ^ (r + 1)` are those in which the detectors of `sel` from number `r` on are 0. -/
noncomputable def kept (κ : Nat) (L : Sizes) (C : Circuit) (hints : List (List Nat)) (sel : List Nat) (r : Nat) (G : Graph) (few many low high unit : Nat) : Bool :=
  tables κ L C hints sel G fun N P W l m => turn L N 1 W fun F => force (rep L.w κ N) fun K =>
    force (Nat.mod P (Nat.pow 2 (Nat.mul L.w (Nat.pow 2 (Nat.succ r))))) fun Q =>
    force (lanesSum L P) fun all => force (lanesSum L Q) fun here =>
    force (total L N Q W (Nat.add F K)) fun less => force (total L N Q F (Nat.add W K)) fun same =>
      between L l m 1 here (Nat.sub all here) few many unit &&! between L l m 1 less (Nat.add (Nat.sub all here) same) low high unit

/-- **What the check means**, for the syndrome `s` and the observables `l` that the errors flip: how likely it is that the first detectors are 0, and that they are 0 while every, or some,
correction that weighs at most `κ` more than a lightest one flips something else. -/
structure Kept (C : Circuit) (first : Nat) (G : Graph) (κ : Nat) (few many low high : Rat) : Prop where
  proper : C.Proper
  few : few ≤ C.expect fun s _ => ind (s % 2 ^ first = 0)
  many : C.expect (fun s _ => ind (s % 2 ^ first = 0)) ≤ many
  lower : low ≤ C.expect fun s l => ind (s % 2 ^ first = 0 ∧ ∀ x, G.Best s x κ → G.observables x ≠ l)
  upper : C.expect (fun s l => ind (s % 2 ^ first = 0 ∧ ¬ ∀ x, G.Best s x κ → G.observables x = l)) ≤ high

private theorem tot_add (n : Nat) (f g : Nat → Nat) : (tot n fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, tot, tot, ih]; omega

/-- The first detectors are 0 for the first entries of the tables. -/
theorem look_first {sel : List Nat} {r first : Nat} (last : sel.drop r = List.range first) (s l : Nat) : look sel s l < 2 ^ (r + 1) ↔ s % 2 ^ first = 0 := by
  have half : look sel s l < 2 ^ (r + 1) ↔ select sel s < 2 ^ r := by rw [look_eq, Nat.pow_succ]; omega
  rw [half]
  constructor
  · intro small
    refine Nat.eq_of_testBit_eq fun d => ?_
    rw [Nat.testBit_mod_two_pow, Nat.zero_testBit]
    by_cases hd : d < first
    · have bit := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) (Nat.le_add_right r d)))
      rw [testBit_select, ← List.getElem?_drop, last, List.getElem?_range hd] at bit
      simpa [hd] using bit
    · simp [hd]
  · intro zero
    refine Nat.lt_pow_two_of_testBit _ fun j hj => ?_
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hj
    rw [testBit_select, ← List.getElem?_drop, last]
    by_cases hd : d < first
    · rw [List.getElem?_range hd]
      have := congrArg (Nat.testBit · d) zero
      simpa [Nat.testBit_mod_two_pow, hd] using this
    · rw [List.getElem?_eq_none (by simpa using hd)]; rfl

/-- The sum of the entries with any property -/
theorem Facts.those {κ : Nat} {L : Sizes} {C : Circuit} {sel : List Nat} {G : Graph} {P W l m : Nat} (f : Facts κ L C sel G P W l m) (g : Nat → Prop) [DecidablePred g] :
    ((tot (2 ^ (sel.length + 1)) fun v => if g v then lane L.w P v else 0 : Nat) : Rat)
      ≤ scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * C.expect fun s l => ind (g (look sel s l)) := by
  refine Rat.le_trans ?_ (f.below (fun v => ind (g v)) fun _ => ind_nonneg _)
  rw [← rsum_tot]
  refine rsum_le fun v _ => ?_
  show ((if g v then lane L.w P v else 0 : Nat) : Rat) ≤ lane L.w P v * ind (g v)
  by_cases lt : g v
  · rw [if_pos lt, ind_true lt, Rat.mul_one]; exact Rat.le_refl
  · rw [if_neg lt, ind_false lt, Rat.mul_zero]; exact Rat.le_refl

private theorem same_half (x : Nat) : (x ^^^ 1) / 2 = x / 2 := by rw [Nat.xor_div_two]; exact Nat.xor_zero _

/-- **The check of the kernel is the sum over the syndromes that begin with zeros.** -/
theorem kept_sound {κ : Nat} {L : Sizes} {C : Circuit} (proper : C.Proper) {hints : List (List Nat)} {sel : List Nat} {r first : Nat} {G : Graph} {few many low high unit : Nat}
    (last : sel.drop r = List.range first) (h : kept κ L C hints sel r G few many low high unit = true) :
    Kept C first G κ (few / unit) (many / unit) (low / unit) (high / unit) := by
  obtain ⟨P, W, l, m, f, h⟩ := tables_sound h
  obtain ⟨E, edges, least⟩ := f.weights
  have hw : 0 < L.w := Nat.lt_of_lt_of_le (by decide) f.fits.wide
  obtain ⟨F, hF, h⟩ := turn_sound hw (packs_self least.lt) (Nat.one_lt_two_pow (Nat.succ_ne_zero _)) h
  simp only [force_true] at h
  have hP := packs_self f.lt
  have most := f.lane_lt
  have small (v : Nat) : lane L.w W v < 2 ^ (L.w - 1) := by have := most v; omega
  have whole : 2 ^ (L.w - 1) < 2 ^ L.w := Nat.pow_lt_pow_right (by decide) (by omega)
  have hK : Packs L.w (2 ^ (sel.length + 1)) (rep L.w κ (sel.length + 1)) fun _ => κ := rep_eq .. ▸ Packs.const (by have := most 0; omega)
  have hF' := hF.add hK fun j _ => Nat.lt_trans (most _) whole
  have hW' := (packs_self (w := L.w) least.lt).add hK fun j _ => Nat.lt_trans (most _) whole
  have room : tot (2 ^ (sel.length + 1)) (lane L.w P) < 2 ^ L.w - 1 := by
    have := f.room
    have : 2 ^ (L.s + 1) < 2 ^ L.w := Nat.pow_lt_pow_right (by decide) (by have := f.fits.room; omega)
    have := Nat.two_pow_pos L.s
    rw [Nat.pow_succ] at *; omega
  -- the entries of the kept shots
  have hQ : Packs L.w (2 ^ (sel.length + 1)) (P % 2 ^ (L.w * 2 ^ (r + 1))) fun v => if v < 2 ^ (r + 1) then lane L.w P v else 0 := fun j => by
    rw [lane_mod, hP j]; by_cases a : j < 2 ^ (r + 1) <;> by_cases b : j < 2 ^ (sel.length + 1) <;> simp [a, b]
  have roomQ : tot (2 ^ (sel.length + 1)) (fun v => if v < 2 ^ (r + 1) then lane L.w P v else 0) < 2 ^ L.w - 1 :=
    Nat.lt_of_le_of_lt (tot_mono fun v _ => by split; exact Nat.le_refl _; exact Nat.zero_le _) room
  have split_all : tot (2 ^ (sel.length + 1)) (lane L.w P) - tot (2 ^ (sel.length + 1)) (fun v => if v < 2 ^ (r + 1) then lane L.w P v else 0)
      = tot (2 ^ (sel.length + 1)) fun v => if ¬ v < 2 ^ (r + 1) then lane L.w P v else 0 := by
    have := tot_add (2 ^ (sel.length + 1)) (fun v => if v < 2 ^ (r + 1) then lane L.w P v else 0) fun v => if ¬ v < 2 ^ (r + 1) then lane L.w P v else 0
    rw [tot_congr' (g := lane L.w P) fun v _ => by by_cases a : v < 2 ^ (r + 1) <;> simp [a]] at this
    omega
  rw [show Nat.mod P (Nat.pow 2 (Nat.mul L.w (Nat.pow 2 (Nat.succ r)))) = P % 2 ^ (L.w * 2 ^ (r + 1)) from rfl,
    show Nat.add F (rep L.w κ (sel.length + 1)) = F + rep L.w κ (sel.length + 1) from rfl, show Nat.add W (rep L.w κ (sel.length + 1)) = W + rep L.w κ (sel.length + 1) from rfl,
    total_sound hw hQ (packs_self least.lt) hF' (fun j _ => small j) (fun j _ => most _) roomQ, total_sound hw hQ hF hW' (fun j _ => small _) (fun j _ => most j) roomQ,
    show lanesSum L P = _ from hP.sum hw room, show lanesSum L (P % 2 ^ (L.w * 2 ^ (r + 1))) = _ from hQ.sum hw roomQ,
    show ∀ a b, Nat.sub a b = a - b from fun _ _ => rfl, split_all, show ∀ a b, Nat.add a b = a + b from fun _ _ => rfl, ← tot_add] at h
  obtain ⟨h₁, h₂⟩ := if_true'.1 h
  have once (x : Rat) : ((1 : Nat) : Rat) * x = x := Rat.one_mul x
  have both (p q : Prop) [Decidable p] [Decidable q] (a : Nat) : (if p then if q then a else 0 else 0) = if q ∧ p then a else 0 := by
    by_cases hp : p <;> by_cases hq : q <;> simp [hp, hq]
  obtain ⟨hf, hm, hm'⟩ := f.between (p := C.expect fun s l => ind (look sel s l < 2 ^ (r + 1))) (q := C.expect fun s l => ind (¬ look sel s l < 2 ^ (r + 1))) h₁ Nat.one_pos
    (by rw [once]; exact f.those fun v => v < 2 ^ (r + 1)) (by rw [once]; exact f.those fun v => ¬ v < 2 ^ (r + 1))
  replace hm := Rat.le_trans hm' hm
  obtain ⟨hl, hu, hu'⟩ := f.between
    (p := C.expect fun s l => ind (look sel s l < 2 ^ (r + 1) ∧ lane L.w W (look sel s l ^^^ 1) + κ < lane L.w W (look sel s l)))
    (q := C.expect fun s l => ind (¬ (look sel s l < 2 ^ (r + 1) ∧ ¬ lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1)))) h₂ Nat.one_pos
    (by rw [once, tot_congr' fun v _ => both ..]; exact f.those fun v => v < 2 ^ (r + 1) ∧ lane L.w W (v ^^^ 1) + κ < lane L.w W v)
    (by
      rw [once, tot_congr' (g := fun v => if ¬ (v < 2 ^ (r + 1) ∧ ¬ lane L.w W v + κ < lane L.w W (v ^^^ 1)) then lane L.w P v else 0) fun v _ => by
        by_cases a : v < 2 ^ (r + 1) <;> by_cases b : lane L.w W v + κ < lane L.w W (v ^^^ 1) <;> simp [a, b]]
      exact f.those fun v => ¬ (v < 2 ^ (r + 1) ∧ ¬ lane L.w W v + κ < lane L.w W (v ^^^ 1)))
  replace hu := Rat.le_trans hu' hu
  have lt (s l : Nat) : look sel s l < 2 ^ (sel.length + 1) := look_lt s l
  have lt' (s l : Nat) : look sel s l ^^^ 1 < 2 ^ (sel.length + 1) := Nat.xor_lt_two_pow (lt s l) (Nat.one_lt_two_pow (Nat.succ_ne_zero _))
  have mono {f g : Nat → Nat → Rat} (le : ∀ s l, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
    rw [← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _ _
  have half_eq (s l : Nat) : (look sel s l ^^^ 1) / 2 = look sel s l / 2 := same_half _
  have halves (s l o : Nat) : look sel s l / 2 = look sel s o / 2 := by simp only [look_eq]; omega
  refine ⟨proper, ?_, ?_, ?_, ?_⟩
  · exact Rat.le_trans hf (mono fun s l => ind_mono (look_first last s l).1)
  · refine Rat.le_trans (mono fun s l => ind_mono (look_first last s l).2) ?_
    have := C.expect_not fun s l => look sel s l < 2 ^ (r + 1)
    grind
  · refine Rat.le_trans hl (mono fun s l => ind_mono fun ⟨zero, less⟩ => ⟨(look_first last s l).1 zero, fun x best equal => ?_⟩)
    have := edges.best least best (lt' s l) ((half_eq s l).trans (halves ..))
    rw [equal] at this
    exact Nat.not_lt.2 this less
  · -- the observable of a run is a bit
    have bit : C.expect (fun s l => ind (s % 2 ^ first = 0 ∧ ¬ ∀ x, G.Best s x κ → G.observables x = l))
        = C.expect fun s l => ind (s % 2 ^ first = 0 ∧ ¬ ∀ x, G.Best s x κ → G.observables x = l % 2) := by
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext s
      dsimp only
      rw [Nat.mod_eq_of_lt (one_lt f.one)]
    have rest : C.expect (fun s l => ind (s % 2 ^ first = 0 ∧ ¬ ∀ x, G.Best s x κ → G.observables x = l % 2))
        ≤ C.expect fun s l => ind (look sel s l < 2 ^ (r + 1) ∧ ¬ lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1)) := by
      refine mono fun s l => ind_mono fun ⟨zero, all⟩ => ⟨(look_first last s l).2 zero, fun less => all fun x best => Classical.byContradiction fun ne => ?_⟩
      have flip := other (Nat.mod_lt l (by decide)) (edges.small x) ne sel s
      have look_mod : look sel s (l % 2) = look sel s l := by simp only [look_eq, Nat.mod_mod]
      rw [look_mod] at flip
      have := edges.best least best (lt s l) (halves ..)
      rw [flip] at this
      exact Nat.not_lt.2 this less
    rw [bit]
    refine Rat.le_trans rest ?_
    have := C.expect_not fun s l => look sel s l < 2 ^ (r + 1) ∧ ¬ lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1)
    grind

end LerProof.Syndromes
