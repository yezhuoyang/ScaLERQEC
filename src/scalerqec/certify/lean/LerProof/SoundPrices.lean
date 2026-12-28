import LerProof.SoundPot
/-! # The tables satisfy the local inequalities -/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables}

/-! ## Scaled numbers -/

/-- One unit in the last place of a table is positive. -/
private theorem ulp_pos (s : Nat) : (0 : Rat) < (2 ^ s)⁻¹ := Rat.inv_pos.2 (Rat.pow_pos (by decide))

/-- The scale of a table and its unit cancel. -/
private theorem ulp_mul (s : Nat) : (2 ^ s : Rat) * (2 ^ s)⁻¹ = 1 :=
  Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.pow_pos (by decide)))

/-- Table entries are not negative. -/
private theorem entry_nonneg (x s : Nat) : 0 ≤ (x : Rat) / 2 ^ s :=
  Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (ulp_pos s))

/-- A sum of products of entries of two tables. -/
private theorem rsum_entries (n t s : Nat) (f g : Nat → Nat) :
    rsum (List.range n) (fun c => (f c : Rat) / 2 ^ t * ((g c : Rat) / 2 ^ s)) =
      (2 ^ t)⁻¹ * (2 ^ s)⁻¹ * (tot n fun c => f c * g c : Nat) := by
  rw [← rsum_tot, ← rsum_mul]
  exact rsum_congr fun c _ => by rw [Rat.natCast_mul]; grind

/-- An inequality between a number scaled by `2^(s+t)` and one scaled by `2^s`. -/
private theorem scaled_le {x y t : Nat} (h : x ≤ y * 2 ^ t) (s : Nat) :
    (2 ^ t)⁻¹ * (2 ^ s)⁻¹ * (x : Rat) ≤ (y : Rat) / 2 ^ s := by
  have h : (x : Rat) ≤ y * 2 ^ t := by exact_mod_cast h
  have e : (2 ^ t : Rat)⁻¹ * (2 ^ s)⁻¹ * (y * 2 ^ t) = y / 2 ^ s := by have := ulp_mul t; grind
  exact e ▸ Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt (Rat.mul_pos (ulp_pos t) (ulp_pos s)))

/-! ## Starts of runs -/

/-- A run does not begin where the last one ended, except at the near side. -/
private theorem tails_other {n h a : Nat} (ha : a ∈ tails n h) : ¬(a = h ∧ h < n) := by grind [tails]

/-- No start is listed twice. -/
private theorem starts_nodup (n : Nat) (gap : Nat → Nat → Nat) (dip : Nat → Nat) (h : Nat) (b : Int) :
    (starts n gap dip h b).Nodup := by
  refine List.Nodup.sublist List.filter_sublist ?_
  unfold tails
  split
  · simp [List.nodup_range]
  · exact List.nodup_range.sublist List.filter_sublist

/-- The completions that begin with a run from `a`, read from the potential before that run. -/
private theorem start_eq (h : C.Nodes) {g a : Nat} {b : Int} (hg : g ≤ C.shape.n + 1) (hb : -C.shape.z ≤ b)
    (hb' : b ≤ C.cap g) (ha : a ∈ starts C.shape.n C.gap C.dip g b) :
    rsum (List.range (C.shape.n + 1)) (fun c => C.runs a c * C.pot c (min (b - C.gap g a + C.gain a c) (C.cap c))) =
      (2 ^ C.shape.t)⁻¹ * (2 ^ C.shape.s)⁻¹ *
        (if C.shape.B ≤ C.gap g a ∨ (a = g ∧ g < C.shape.n) ∨ (b + C.shape.z).toNat < C.gap g a then 0 else
          lane C.shape.k (C.row a).y ((b + C.shape.z).toNat - C.gap g a) : Nat) := by
  obtain ⟨ha, low⟩ := List.mem_filter.1 ha
  have low := of_decide_eq_true low
  have start := tails_start ha
  have other := tails_other ha
  have dip := (pot_facts h start.1).dip_le
  have cap := (pot_facts h hg).cap_lt
  rw [if_neg (by omega), run_lane h start.1 start.2 (by omega), if_neg (by omega), ← rsum_entries]
  refine rsum_congr fun c _ => ?_
  rw [runs, pot, show (min (b - C.gap g a + C.gain a c) (C.cap c) + C.shape.z : Int).toNat =
    min ((b + C.shape.z).toNat - C.gap g a + C.gain a c) (C.shape.z + C.cap c) by omega]

/-! ## The inequalities -/

theorem prices (h : C.Nodes) : Prices C.net C.gap C.gain C.dip C.cap C.shape.z C.price C.runs C.pot where
  q_nonneg _ := entry_nonneg _ _
  K_nonneg _ _ := entry_nonneg _ _
  X_nonneg _ _ := entry_nonneg _ _
  dip_le _ ha := (pot_facts h ha).dip_le
  K_ge := runs_ge h
  X_stop g b hg hb hb' := by
    simp only [net, Net.far] at hb'
    have := (pot_facts h (Nat.le_succ C.shape.n)).dip_le
    rw [pot, (pot_facts h hg).close _ (by omega) (by omega), Rat.natCast_pow, Rat.natCast_ofNat, Rat.div_def, ulp_mul]
    exact Rat.le_refl
  X_ge g b hg hg' hb hb' stop := by
    simp only [net, Net.far, Net.near] at hg hg' stop ⊢
    rw [rsum_congr fun a ha => start_eq h hg hb hb' ha]
    refine Rat.le_trans (rsum_le_range (n := C.shape.n + 2) (starts_nodup _ _ _ _ _) (fun a ha => ?_) fun a _ => ?_) ?_
    · have := tails_start (List.mem_filter.1 ha).1; omega
    · exact Rat.mul_nonneg (Rat.le_of_lt (Rat.mul_pos (ulp_pos _) (ulp_pos _))) Rat.natCast_nonneg
    · rw [rsum_mul, rsum_tot]
      exact scaled_le (gap_lane h hg hg' (by omega) (by omega)) _

end LerProof.Tables
