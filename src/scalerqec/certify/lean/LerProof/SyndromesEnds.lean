import LerProof.SyndromesLeast
import LerProof.SyndromesShort
import LerProof.Ends
/-!
# The exact sum over all syndromes: both ends

`Sum` is what the check of the kernel means: how likely it is that every lightest correction flips something else than the errors, and how likely it
is that some lightest correction does.  Between them are the syndromes for which two lightest corrections differ.  There the promise of
the decoder does not say which one it takes.

A decoder enters only with its promise, a triple about its program: `sum_lower` is H-differ, and `sum_upper` is H-promise.
-/
namespace LerProof

open DecoderProof

/-- Every lightest correction of the syndrome flips something else than the errors `T`.  This is about the errors, and not about the answer. -/
def Experiment.apart (X : Experiment) (G : Graph) (T : X.Error) : Prop := ∀ x, G.Best (X.seen T) x 0 → G.observables x ≠ X.flips T

namespace Syndromes

/-- The sum of the entries of `P` where `g` is smaller than `f`. -/
theorem total_sound {L : Sizes} {n P x y : Nat} {T f g : Nat → Nat} (hw : 0 < L.w) (hP : Packs L.w (2 ^ n) P T) (hx : Packs L.w (2 ^ n) x f)
    (hy : Packs L.w (2 ^ n) y g) (lx : ∀ j < 2 ^ n, f j < 2 ^ (L.w - 1)) (ly : ∀ j < 2 ^ n, g j < 2 ^ (L.w - 1)) (room : tot (2 ^ n) T < 2 ^ L.w - 1) :
    total L n P x y = tot (2 ^ n) fun v => if g v < f v then T v else 0 := by
  have w₁ : 1 < 2 ^ L.w := Nat.one_lt_two_pow (by omega)
  have one : ∀ j < 2 ^ n, (if f j ≤ g j then 1 else 0) ≤ 1 := fun j _ => by split <;> omega
  have hc := Packs.cmp hw hx hy lx ly
  have hd := (Packs.const w₁).sub hc one
  have keep := (hP.keep hd fun j _ => Nat.sub_le _ _).congr (g := fun v => if g v < f v then T v else 0) fun j _ => by
    by_cases h : f j ≤ g j
    · simp [h, Nat.not_lt.2 h]
    · simp [h, Nat.lt_of_not_le h]
  have le : tot (2 ^ n) (fun v => if g v < f v then T v else 0) ≤ tot (2 ^ n) T := tot_mono fun v _ => by split; exact Nat.le_refl _; exact Nat.zero_le _
  have := keep.sum hw (Nat.lt_of_le_of_lt le room)
  rw [← this]
  simp only [total, rep_eq]
  rfl

private theorem swap (a b c d : Nat) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc]

/-- What is looked at after a run of the circuit. -/
noncomputable def view (C : Circuit) (sel : List Nat) (m : Nat → Bool) : Nat := look sel (parities m C.detectors) (parities m C.observables)

theorem turned_views (C : Circuit) (sel : List Nat) : Track.Views (turned C sel) (view C sel) := fun m i => by
  have : invert m [i] = fun k => m k ^^ decide (k = i) := funext fun k => by
    simp only [invert]; by_cases e : k = i <;> simp [e]
  rw [this, view, parities_xor, parities_xor, look_xor]; rfl

theorem view_none (C : Circuit) (sel : List Nat) : view C sel (fun _ => false) = 0 := by
  have := look_xor (sel := sel) (parities (fun _ => false) C.detectors) (parities (fun _ => false) C.detectors)
    (parities (fun _ => false) C.observables) (parities (fun _ => false) C.observables)
  rw [Nat.xor_self, Nat.xor_self, Nat.xor_self, look_zero] at this
  have e := parities_xor (fun _ => false) (fun _ => false) C.detectors
  have e' := parities_xor (fun _ => false) (fun _ => false) C.observables
  simp only [Bool.xor_false, Nat.xor_self] at e e'
  rw [view, e, e', look_zero]

/-- **What the check means**, for the syndrome `s` and the observables `l` that the errors flip.  The decoder may get the whole syndrome, or a part
of it that has the detectors of `sel`. -/
structure Sum (C : Circuit) (sel : List Nat) (G : Graph) (low high : Rat) : Prop where
  proper : C.Proper
  lower : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) → low ≤ C.expect fun s l => ind (∀ x, G.Best (part s) x 0 → G.observables x ≠ l)
  upper : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) →
    C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x 0 → G.observables x = l)) ≤ high

/-- **The same with a tolerance**: for all corrections that weigh at most `κ` more than a lightest one. -/
structure Near (C : Circuit) (sel : List Nat) (G : Graph) (κ : Nat) (low high : Rat) : Prop where
  proper : C.Proper
  lower : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) → low ≤ C.expect fun s l => ind (∀ x, G.Best (part s) x κ → G.observables x ≠ l)
  upper : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) →
    C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l)) ≤ high

private theorem one_lt {m : Nat → Bool} {l : List (List Nat)} (h : l.length = 1) : parities m l < 2 := by
  have := Tables.parities_lt m l
  rwa [h] at this

private theorem other {l o : Nat} (hl : l < 2) (ho : o < 2) (ne : o ≠ l) (sel : List Nat) (s : Nat) : look sel s o = look sel s l ^^^ 1 := by
  have : look sel s l ^^^ 1 = look sel (s ^^^ 0) (l ^^^ 1) := by
    rw [look_xor]; congr 1; rw [look_eq, select_zero]
  rw [this, Nat.xor_zero]; congr 1
  rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> rcases (by omega : o = 0 ∨ o = 1) with rfl | rfl <;> first | rfl | exact absurd rfl ne

private theorem same_half (x : Nat) : (x ^^^ 1) / 2 = x / 2 := by rw [Nat.xor_div_two]; exact Nat.xor_zero _

private theorem rational {low less a b unit : Nat} {p : Rat} {A : Rat} (A₀ : 0 < A) (hab : A * b = (a : Rat) * unit) (b₀ : 0 < b) (unit₀ : 0 < unit)
    (le : low * a ≤ less * b) (sum : (less : Rat) ≤ A * p) : (low : Rat) / unit ≤ p := by
  have le : (low : Rat) * a ≤ less * b := by exact_mod_cast le
  have b₀ : (0 : Rat) < b := Rat.natCast_pos.2 b₀
  have u₀ : (0 : Rat) < unit := Rat.natCast_pos.2 unit₀
  have h₁ := Rat.mul_le_mul_of_nonneg_right sum (Rat.le_of_lt b₀)
  have h₂ : (low : Rat) * a ≤ (a * unit) * p := by rw [← hab]; grind
  have a₀ : (0 : Rat) < a := by
    have : (0 : Rat) < a * unit := hab ▸ Rat.mul_pos A₀ b₀
    refine Rat.natCast_pos.2 (Nat.pos_of_ne_zero fun e => ?_)
    rw [e, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul] at this
    exact Rat.lt_irrefl this
  have h₃ : (low : Rat) ≤ unit * p := by
    refine Rat.le_of_mul_le_mul_right ?_ a₀; grind
  refine Rat.le_of_mul_le_mul_right ?_ u₀
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt u₀)]; grind

private theorem scale_eq (L : Sizes) (den : Nat) : ∀ k : Nat, scale L den k * (2 ^ (L.r * k) : Nat) = ((2 ^ L.s * (L.c * den) ^ k : Nat) : Rat)
  | 0 => by simp [scale]
  | k + 1 => by
    have ih := scale_eq L den k
    have r₀ : (2 ^ L.r : Rat) ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (by decide))
    have inv := Rat.inv_mul_cancel _ r₀
    rw [scale, Nat.mul_succ, Nat.pow_add, Nat.pow_succ, ← Nat.mul_assoc, Rat.natCast_mul _ (L.c * den), ← ih, Rat.natCast_mul _ (2 ^ L.r),
      Rat.natCast_pow 2 L.r, Rat.div_def]
    show _ * (_ * (2 ^ L.r : Rat)⁻¹) * (_ * (2 ^ L.r : Rat)) = _
    grind

theorem fits_sound {L : Sizes} {den n : Nat} (h : fits L den n = true) : Fits L den ∧ n ≤ L.q := by
  obtain ⟨h₁, h⟩ := if_true'.1 h
  obtain ⟨h₂, h⟩ := if_true'.1 h
  obtain ⟨h₃, h⟩ := if_true'.1 h
  obtain ⟨h₄, h₅⟩ := if_true'.1 h
  exact ⟨⟨Nat.blt_eq ▸ h₁, Nat.ble_eq ▸ h₂, Nat.ble_eq ▸ h₃, Nat.blt_eq ▸ h₄⟩, Nat.ble_eq ▸ h₅⟩

/-- What the tables say. -/
structure Facts (κ : Nat) (L : Sizes) (C : Circuit) (sel : List Nat) (G : Graph) (P W l m : Nat) : Prop where
  fits : Fits L L.d
  tolerance : κ < far
  small : ∀ v, lane L.w P v ≤ 2 ^ L.s
  one : C.observables.length = 1
  loss : l < L.d
  weights : ∃ E, Edges sel G E ∧ Least L E (sel.length + 1) W
  lt : P < 2 ^ (L.w * 2 ^ (sel.length + 1))
  room : tot (2 ^ (sel.length + 1)) (lane L.w P) ≤ 2 ^ L.s
  below : ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → rsum (List.range (2 ^ (sel.length + 1))) (fun v => (lane L.w P v : Rat) * g v)
    ≤ scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * C.expect fun s l => g (look sel s l)

theorem tables_sound {κ : Nat} {L : Sizes} {C : Circuit} {hints : List (List Nat)} {sel : List Nat} {G : Graph} {k : Nat → Nat → Nat → Nat → Nat → Bool}
    (h : tables κ L C hints sel G k = true) : ∃ P W l m, Facts κ L C sel G P W l m ∧ k (sel.length + 1) P W l m = true := by
  rw [tables, force_true] at h
  obtain ⟨fits, h⟩ := if_true'.1 h
  obtain ⟨tolerance, h⟩ := if_true'.1 h
  obtain ⟨fits, wide⟩ := fits_sound fits
  obtain ⟨eight, h⟩ := if_true'.1 h
  have eight : 8 ≤ L.d := Nat.ble_eq ▸ eight
  obtain ⟨den₀, h⟩ := if_true'.1 h
  have den₀ : 0 < C.den := Nat.blt_eq ▸ den₀
  obtain ⟨one, h⟩ := if_true'.1 h
  obtain ⟨E, edges, h⟩ := gather_sound sel G (force_true.1 h)
  obtain ⟨X, Z, S, seen, h⟩ := pass_sound (turned_views C sel) (fun i => Nat.lt_of_lt_of_le (look_lt _ _) (Nat.pow_le_pow_right (by decide) wide)) C.ops h
  have d₀ : 0 < L.d := Nat.lt_of_lt_of_le (by decide) eight
  obtain ⟨-, O₁, O₂, l, under, h⟩ := shorten_sound d₀ den₀ eight S h
  obtain ⟨small_loss, h⟩ := if_true'.1 h
  have small_loss : l < L.d := Nat.blt_eq ▸ small_loss
  obtain ⟨M, sorted, h⟩ := sorted_sound O₁ O₂ h
  obtain ⟨S', n, P, perm, below, h⟩ := spread_sound fits M (below_start fits) h
  rw [List.append_nil] at perm
  obtain ⟨m, W, least, h⟩ := light_sound fits.wide E least_start h
  rw [List.append_nil] at least
  obtain ⟨hm, rest⟩ := if_true'.1 h
  obtain ⟨hn, last⟩ := if_true'.1 rest
  obtain rfl : m = sel.length + 1 := Nat.eq_of_beq_eq_true hm
  have hn : n ≤ sel.length + 1 := Nat.ble_eq ▸ hn
  have law (g : Nat → Rat) : C.expect (fun s l => g (look sel s l)) = mean C.den S g 0 := by
    have := seen.law C.den g .none
    rw [Sweep.finish_none] at this
    exact this.trans (congrArg _ (view_none C sel))
  refine ⟨P, W, l, M.length, ⟨fits, Nat.blt_eq ▸ tolerance, below.small, Nat.eq_of_beq_eq_true one, small_loss, ⟨E, edges, least⟩, ?_, ?_, fun g g₀ => ?_⟩, last⟩
  · exact Nat.lt_of_lt_of_le below.lt (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hn)))
  · have := below.le _ hn (fun _ => 1) fun _ => (by decide : (0 : Rat) ≤ 1)
    rw [mean_one, Rat.mul_one, rsum_congr fun v _ => Rat.mul_one _, rsum_tot] at this
    exact_mod_cast Rat.le_trans this (scale_le fits _)
  · have := below.le _ hn g g₀
    rw [perm.length_eq, mean_perm _ perm, mean_perm _ sorted] at this
    refine Rat.le_trans this ?_
    rw [law, Rat.mul_assoc]
    exact Rat.mul_le_mul_of_nonneg_left (under.back d₀ small_loss g₀ 0) (Rat.le_of_lt (scale_pos fits _))

section
variable {κ : Nat} {L : Sizes} {C : Circuit} {sel : List Nat} {G : Graph} {P W l m : Nat}

theorem Facts.lane_lt (f : Facts κ L C sel G P W l m) (v : Nat) : lane L.w W v + κ < 2 ^ (L.w - 1) := by
  obtain ⟨E, -, least⟩ := f.weights
  have half : 4 * far ≤ 2 ^ (L.w - 1) := Nat.le_trans (by decide : 4 * far ≤ 2 ^ 42) (Nat.pow_le_pow_right (by decide) (by have := f.fits.wide; omega))
  have := least.most v; have := f.tolerance; have : far = 1099511627776 := rfl; omega

/-- A sum over some of the entries. -/
theorem Facts.sum (f : Facts κ L C sel G P W l m) (g h : Nat → Nat) : ((tot (2 ^ (sel.length + 1)) fun v => if h v < g v then lane L.w P v else 0 : Nat) : Rat)
    ≤ scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * C.expect fun s l => ind (h (look sel s l) < g (look sel s l)) := by
  refine Rat.le_trans ?_ (f.below (fun v => ind (h v < g v)) fun _ => ind_nonneg _)
  rw [← rsum_tot]
  refine rsum_le fun v _ => ?_
  show ((if h v < g v then lane L.w P v else 0 : Nat) : Rat) ≤ lane L.w P v * ind (h v < g v)
  by_cases lt : h v < g v
  · rw [if_pos lt, ind_true lt, Rat.mul_one]; exact Rat.le_refl
  · rw [if_neg lt, ind_false lt, Rat.mul_zero]; exact Rat.le_refl

/-- **From the tables to the two ends**: `p` is the probability of the event, and `q` that of the opposite. -/
theorem Facts.between (f : Facts κ L C sel G P W l m) {k less more low high unit : Nat} {p q : Rat} (h : between L l m k less more low high unit = true) (k₀ : 0 < k)
    (hp : (less : Rat) ≤ scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * (k * p)) (hq : (more : Rat) ≤ scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * (k * q)) :
    (low : Rat) / unit ≤ p ∧ ((unit - high : Nat) : Rat) / unit ≤ q ∧ 1 - (high : Rat) / unit ≤ ((unit - high : Nat) : Rat) / unit := by
  rw [Syndromes.between, force_true, force_true] at h
  obtain ⟨positive, h⟩ := if_true'.1 h
  obtain ⟨hl, hu⟩ := if_true'.1 h
  have hl := Nat.ble_eq ▸ hl
  have hu := Nat.ble_eq ▸ hu
  have t₀ : 0 < L.d - l := by have := f.loss; omega
  have d₀ : 0 < L.d := by have := f.loss; omega
  have b₀ : 0 < unit * 2 ^ (L.r * m) := Nat.mul_pos (Nat.blt_eq ▸ positive) (Nat.two_pow_pos _)
  have unit₀ : 0 < unit := Nat.blt_eq ▸ positive
  have scale := scale_eq L L.d m
  have scale : LerProof.Syndromes.scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * k * (((L.d - l) * (unit * 2 ^ (L.r * m)) : Nat) : Rat)
      = ((k * (L.d * (2 ^ L.s * (L.c * L.d) ^ m)) : Nat) : Rat) * unit := by
    have inv := Rat.inv_mul_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 t₀))
    rw [Rat.natCast_mul k, Rat.natCast_mul L.d, ← scale, Rat.natCast_mul, Rat.natCast_mul unit, Rat.div_def]
    generalize ((L.d - l : Nat) : Rat) = t at *; grind
  have scale₀ : 0 < LerProof.Syndromes.scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) * k :=
    Rat.mul_pos (Rat.mul_pos (scale_pos f.fits _) (by rw [Rat.div_def]; exact Rat.mul_pos (Rat.natCast_pos.2 d₀) (Rat.inv_pos.2 (Rat.natCast_pos.2 t₀))))
      (Rat.natCast_pos.2 k₀)
  rw [← Rat.mul_assoc] at hp hq
  refine ⟨rational scale₀ scale (Nat.mul_pos t₀ b₀) unit₀ hl hp, rational scale₀ scale (Nat.mul_pos t₀ b₀) unit₀ hu hq, ?_⟩
  have u₀ : (0 : Rat) < unit := Rat.natCast_pos.2 unit₀
  have big : (unit : Rat) - high ≤ ((unit - high : Nat) : Rat) := by
    have : unit ≤ unit - high + high := by omega
    have : (unit : Rat) ≤ ((unit - high : Nat) : Rat) + high := by exact_mod_cast this
    grind
  have := Rat.mul_le_mul_of_nonneg_right big (Rat.le_of_lt (Rat.inv_pos.2 u₀))
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt u₀)
  rw [Rat.div_def, Rat.div_def]
  grind
end

/-- **The check of the kernel is the sum over all syndromes**, with a tolerance. -/
theorem close_sound {κ : Nat} {L : Sizes} {C : Circuit} (proper : C.Proper) {hints : List (List Nat)} {sel : List Nat} {G : Graph} {low high unit : Nat}
    (h : close κ L C hints sel G low high unit = true) :
    Near C sel G κ (low / unit) (high / unit) := by
  obtain ⟨P, W, l, m, f, last⟩ := tables_sound h
  obtain ⟨E, edges, least⟩ := f.weights
  have hw : 0 < L.w := Nat.lt_of_lt_of_le (by decide) f.fits.wide
  obtain ⟨F, hF, h⟩ := turn_sound hw (packs_self least.lt) (Nat.one_lt_two_pow (Nat.succ_ne_zero _)) last
  rw [force_true, force_true, force_true] at h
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
  rw [show Nat.add F (rep L.w κ (sel.length + 1)) = F + rep L.w κ (sel.length + 1) from rfl, total_sound hw hP (packs_self least.lt) hF' (fun j _ => small j) (fun j _ => most _) room,
    show Nat.add W (rep L.w κ (sel.length + 1)) = W + rep L.w κ (sel.length + 1) from rfl, total_sound hw hP hF hW' (fun j _ => small _) (fun j _ => most j) room] at h
  have once (x : Rat) : ((1 : Nat) : Rat) * x = x := Rat.one_mul x
  obtain ⟨hl, hq, hu⟩ := f.between (p := C.expect fun s l => ind (lane L.w W (look sel s l ^^^ 1) + κ < lane L.w W (look sel s l)))
    (q := C.expect fun s l => ind (lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1))) h Nat.one_pos
    (by rw [once]; exact f.sum (lane L.w W) fun v => lane L.w W (v ^^^ 1) + κ) (by rw [once]; exact f.sum (fun v => lane L.w W (v ^^^ 1)) fun v => lane L.w W v + κ)
  replace hu := Rat.le_trans hu hq
  have lt (s l : Nat) : look sel s l < 2 ^ (sel.length + 1) := look_lt s l
  have lt' (s l : Nat) : look sel s l ^^^ 1 < 2 ^ (sel.length + 1) := Nat.xor_lt_two_pow (lt s l) (Nat.one_lt_two_pow (Nat.succ_ne_zero _))
  have mono {f g : Nat → Nat → Rat} (le : ∀ s l, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
    rw [← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _ _
  have half_eq (s l : Nat) : (look sel s l ^^^ 1) / 2 = look sel s l / 2 := same_half _
  have halves (s l o : Nat) : look sel s l / 2 = look sel s o / 2 := by simp only [look_eq]; omega
  have part_eq {part : Nat → Nat} (same : ∀ s, select sel (part s) = select sel s) (s l : Nat) : look sel (part s) l = look sel s l := by
    rw [look_eq, look_eq, same]
  refine ⟨proper, fun part same => ?_, fun part same => ?_⟩
  · refine Rat.le_trans hl (mono fun s l => ind_mono fun less x best equal => ?_)
    have := edges.best least best (lt' s l) ((half_eq s l).trans ((halves ..).trans (congrArg (· / 2) (part_eq same s _).symm)))
    rw [part_eq same, equal] at this
    exact Nat.not_lt.2 this less
  · -- the observable of a run is a bit
    have bit : C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l)) = C.expect fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l % 2) := by
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext s
      dsimp only
      rw [Nat.mod_eq_of_lt (one_lt f.one)]
    have rest : C.expect (fun s l => ind (¬ ∀ x, G.Best (part s) x κ → G.observables x = l % 2))
        ≤ C.expect fun s l => ind (¬ lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1)) := by
      refine mono fun s l => ind_mono fun some less => some fun x best => Classical.byContradiction fun ne => ?_
      have flip := other (Nat.mod_lt l (by decide)) (edges.small x) ne sel s
      have look_mod : look sel s (l % 2) = look sel s l := by simp only [look_eq, Nat.mod_mod]
      rw [look_mod] at flip
      have := edges.best least best (lt s l) ((halves ..).trans (congrArg (· / 2) (part_eq same s _).symm))
      rw [part_eq same, flip] at this
      exact Nat.not_lt.2 this less
    rw [bit]
    refine Rat.le_trans rest ?_
    have both := C.expect_not fun s l => lane L.w W (look sel s l) + κ < lane L.w W (look sel s l ^^^ 1)
    grind

/-- **The check of the kernel is the sum over all syndromes.** -/
theorem ok_sound {L : Sizes} {C : Circuit} (proper : C.Proper) {hints : List (List Nat)} {sel : List Nat} {G : Graph} {low high unit : Nat}
    (h : ok L C hints sel G low high unit = true) : Sum C sel G (low / unit) (high / unit) :=
  have near := close_sound proper h
  ⟨near.proper, near.lower, near.upper⟩

/-- The order of the edges does not matter. -/
theorem Near.perm {C : Circuit} {sel : List Nat} {G G' : Graph} {κ : Nat} {low high : Rat} (order : G.Perm G') (near : Near C sel G' κ low high) :
    Near C sel G κ low high := by
  have mono {f g : Nat → Nat → Rat} (le : ∀ s l, f s l ≤ g s l) : C.expect f ≤ C.expect g := by
    rw [← Circuit.withNoise_law near.proper, ← Circuit.withNoise_law near.proper]; exact (C.withNoise near.proper).mono fun T => le _ _
  refine ⟨near.proper, fun part same => Rat.le_trans (near.lower part same) (mono fun s l => ind_mono fun apart x best => ?_),
    fun part same => Rat.le_trans (mono (g := fun s l => ind (¬ ∀ x, G'.Best (part s) x κ → G'.observables x = l)) fun s l =>
      ind_mono fun not all => not fun x best => ?_) (near.upper part same)⟩
  · obtain ⟨y, least, e⟩ := best_perm order best
    exact e ▸ apart y least
  · obtain ⟨y, least, e⟩ := best_perm order best
    exact e.trans (all y least)
theorem Sum.perm {C : Circuit} {sel : List Nat} {G G' : Graph} {low high : Rat} (order : G.Perm G') (sum : Sum C sel G' low high) : Sum C sel G low high :=
  have near := Near.perm order ⟨sum.proper, sum.lower, sum.upper⟩
  ⟨near.proper, near.lower, near.upper⟩

/-! ## The two ends for a decoder -/

/-- A decoder that gets only the detectors in a mask sees those of `sel`, if they are in it. -/
theorem select_mask {sel : List Nat} {mask : Nat} (h : mask &&& scope sel = scope sel) (s : Nat) : select sel (s &&& mask) = select sel s := by
  rw [← select_scope sel (s &&& mask), ← select_scope sel s, Nat.and_assoc, h]

section
variable {C : Circuit} {X : Experiment} {part : Nat → Nat} {sel : List Nat} {G : Graph} {low high : Rat} {D : Nat → Option Nat}

/-- H-sum, and a smaller number: for so many errors every lightest correction flips something else. -/
theorem sum_apart (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s) :
    Derives D X (fun T _ => X.apart G T) .ge low :=
  .lower (s := .eq) nofun (fun _ _ h => h) (.sum (X.apart G)) (by
    have := shows.law fun s l => ind (∀ x, G.Best s x 0 → G.observables x ≠ l)
    exact Rat.le_trans (sum.lower part same) (this ▸ Rat.le_refl))

/-- H-sum, and a larger number: for no more errors than this some lightest correction flips something else. -/
theorem sum_disagree (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s) :
    Derives D X (X.disagree G) .le high :=
  .upper (s := .eq) nofun (fun _ _ h => h) (.sum fun T => ¬ X.agree G T) (by
    have := shows.law fun s l => ind (¬ ∀ x, G.Best s x 0 → G.observables x = l)
    exact Rat.le_trans (this ▸ Rat.le_refl) (sum.upper part same))

variable {W : Type} {P : IR.Decoder W} {words : Nat → W} {S : Nat → Prop}

/-- **The lower end** for a program that promises a lightest correction or no answer: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ low`. -/
theorem sum_lower (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (lightestOrNone G)) (inside : ∀ T, S (X.seen T)) : Derives D X X.noneOrOther .ge low :=
  .differ_spec (A := X.apart G) is promises (fun T _ => inside T)
    (fun _ apart _ answer e => answer.elim (fun none => nomatch none.symm.trans e) fun ⟨x, best, is⟩ => apart x best (Option.some.inj (is.symm.trans e)))
    (sum_apart sum shows same)

/-- **The upper end** for a program that promises a lightest correction or no answer: `ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ high`. -/
theorem sum_upper (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (lightestOrNone G)) (inside : ∀ T, S (X.seen T)) : Derives D X X.otherAnswer .le high :=
  .promise_spec (A := X.agree G) is promises (fun T _ => inside T)
    (fun _ agree _ is ⟨answer, other⟩ => is.elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (agree x best))))
    (sum_disagree sum shows same)

/-- **The lower end** for a program that promises an answer: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ low`. -/
theorem answer_lower (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (lightestAnswer G)) (inside : ∀ T, S (X.seen T)) : Derives D X X.noneOrOther .ge low :=
  .differ_spec (A := X.apart G) is promises (fun T _ => inside T)
    (fun _ apart _ ⟨x, best, is⟩ e => apart x best (Option.some.inj (is.symm.trans e))) (sum_apart sum shows same)

/-- **The upper end** for a program that promises an answer: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ high`. -/
theorem answer_upper (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (lightestAnswer G)) (inside : ∀ T, S (X.seen T)) : Derives D X X.noneOrOther .le high :=
  .promise_spec (A := X.agree G) is promises (fun T _ => inside T)
    (fun _ agree _ ⟨x, best, e⟩ other => other (e.trans (congrArg _ (agree x best)))) (sum_disagree sum shows same)

/-- **Both ends for a program that always answers**, about one event: `low ≤ ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ high`. -/
theorem answer_sum (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (lightestAnswer G)) (inside : ∀ T, S (X.seen T)) :
    Derives D X X.noneOrOther .ge low ∧ Derives D X X.noneOrOther .le high :=
  ⟨answer_lower sum shows same is promises inside, answer_upper sum shows same is promises inside⟩

/-- **The lower end for `matching`** on what it sees of the detectors.  `G'` has the edges of `G` in the order of the table. -/
theorem matching_sum_lower {G' : Graph} {n long : Nat} {propose : Nat → List Nat} (sum : Sum C sel G' low high) (shows : C.Shows X part)
    (same : ∀ s, select sel (part s) = select sel s) (order : G.Perm G') (ready : Checker.ready G' n long = true) (count : C.detectors.length = n) :
    Derives (matching G n long propose) X X.noneOrOther .ge low :=
  sum_lower (sum.perm order) shows same (matching_computes G n long propose) (matching_promises (Checker.ready_perm order ready))
    fun T => count ▸ shows.small T

/-- **The upper end for `matching`** on what it sees of the detectors. -/
theorem matching_sum_upper {G' : Graph} {n long : Nat} {propose : Nat → List Nat} (sum : Sum C sel G' low high) (shows : C.Shows X part)
    (same : ∀ s, select sel (part s) = select sel s) (order : G.Perm G') (ready : Checker.ready G' n long = true) (count : C.detectors.length = n) :
    Derives (matching G n long propose) X X.otherAnswer .le high :=
  sum_upper (sum.perm order) shows same (matching_computes G n long propose) (matching_promises (Checker.ready_perm order ready))
    fun T => count ▸ shows.small T

/-- **Both ends for `matching`** on what it sees of the detectors. -/
theorem matching_sum {G' : Graph} {n long : Nat} {propose : Nat → List Nat} (sum : Sum C sel G' low high) (shows : C.Shows X part)
    (same : ∀ s, select sel (part s) = select sel s) (order : G.Perm G') (ready : Checker.ready G' n long = true) (count : C.detectors.length = n) :
    Derives (matching G n long propose) X X.noneOrOther .ge low ∧ Derives (matching G n long propose) X X.otherAnswer .le high :=
  ⟨matching_sum_lower sum shows same order ready count, matching_sum_upper sum shows same order ready count⟩

end
end Syndromes
end LerProof
