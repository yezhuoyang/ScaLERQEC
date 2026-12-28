import LerProof.Eval
/-! # Soundness of the prices of runs -/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables}

/-- What `runOk` says about the row of `a`. -/
private theorem run_checks (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) :
    fits C.shape.kr (C.shape.n + 1) C.Hr (C.row a).run (C.Hr >>> (C.shape.kr - (C.shape.t + 2))) = true ∧
      (C.row a).adj.length * 2 ^ (2 * C.shape.t + 2) < 2 ^ (C.shape.kr - 1) ∧
      le C.shape.kr (C.shape.n + 1) C.Hr (runSum C a (C.row a).adj) ((C.row a).run <<< C.shape.t) = true := by
  have := h.node a ha
  simp only [nodeOk, runOk, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq] at this
  obtain ⟨⟨h₁, h₂⟩, h₃⟩ := this.1.2.resolve_left ha'
  exact ⟨h₁, h₂, h₃⟩

/-- Lanes of the guard constant, shifted down to the largest price of a run. -/
private theorem lane_guard (hs : C.Sizes) (j : Nat) :
    lane C.shape.kr (C.Hr >>> (C.shape.kr - (C.shape.t + 2))) j =
      if j < C.shape.n + 1 then 2 ^ (C.shape.t + 1) else 0 := by
  have hk := hs.kr_ge
  have top := lane_fill (Nat.two_pow_pred_lt_two_pow (w := C.shape.kr) (by omega)) (C.shape.n + 1)
  rw [hs.Hr, lane_shiftRight_part (Nat.sub_le _ _) fun j => ?_, top]
  · split
    · rw [Nat.shiftRight_eq_div_pow, Nat.pow_div (by omega) Nat.zero_lt_two]; congr 1; omega
    · exact Nat.zero_shiftRight _
  · rw [top]; split
    · exact Nat.mod_eq_zero_of_dvd (Nat.pow_dvd_pow 2 (by omega))
    · exact Nat.zero_mod _

/-- No run has a price above two. -/
theorem runs_lane (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) :
    (∀ c, lane C.shape.kr (C.row a).run c ≤ 2 ^ (C.shape.t + 1)) ∧
      ∀ c > C.shape.n, lane C.shape.kr (C.row a).run c = 0 := by
  have hs := sizes_sound h.sizes
  have fit := (run_checks h ha ha').1
  have top := lane_guard hs
  rw [hs.Hr] at fit top
  obtain ⟨lt, le⟩ := fits_sound (by have := hs.kr_ge; omega) (Nat.le_refl _) fit
  have zero : ∀ c > C.shape.n, lane C.shape.kr (C.row a).run c = 0 := fun c hc => lane_eq_zero lt hc
  refine ⟨fun c => ?_, zero⟩
  rcases Nat.lt_or_ge C.shape.n c with hc | hc
  · rw [zero c hc]; exact Nat.zero_le _
  · have := le c (by omega)
    rwa [top, if_pos (by omega)] at this

/-! ## Lanes of the sum over the first fault -/

/-- Lanes of the price of a step to `b` and of the runs from there, whose prices are the lanes of `x`. -/
private theorem lane_step {k t q x : Nat} (hk : 2 * t + 2 < k) (hq : q ≤ 2 ^ t) (hx : ∀ j, lane k x j ≤ 2 ^ (t + 1))
    (b j : Nat) : lane k (q * (2 ^ t <<< (k * b) + x)) j = q * ((if b = j then 2 ^ t else 0) + lane k x j) ∧
      q * ((if b = j then 2 ^ t else 0) + lane k x j) ≤ 2 ^ (2 * t + 2) := by
  have lt : ∀ i < k, 2 ^ i < 2 ^ k := fun i => Nat.pow_lt_pow_right (Nat.lt_succ_self 1)
  have one : ∀ j, lane k (2 ^ t <<< (k * b)) j = if b = j then 2 ^ t else 0 := fun j => by
    rw [lane_single (lt t (by omega))]; simp only [eq_comm]
  have sum : ∀ j, (if b = j then 2 ^ t else 0) + lane k x j ≤ 2 ^ (t + 2) := fun j => by
    have := hx j; rw [Nat.pow_succ] at this ⊢; split <;> omega
  have all : ∀ j, q * ((if b = j then 2 ^ t else 0) + lane k x j) ≤ 2 ^ (2 * t + 2) := fun j => by
    rw [show 2 * t + 2 = t + (t + 2) by omega, Nat.pow_add]; exact Nat.mul_le_mul hq (sum j)
  have add : ∀ j, lane k (2 ^ t <<< (k * b) + x) j = (if b = j then 2 ^ t else 0) + lane k x j := fun j => by
    rw [lane_add fun j => by rw [one]; exact Nat.lt_of_le_of_lt (sum j) (lt _ (by omega)), one]
  exact ⟨by rw [lane_mul fun j => by rw [add]; exact Nat.lt_of_le_of_lt (all j) (lt _ hk), add], all j⟩

/-- Lanes of the price of the runs from `a` that begin with link `i`; `b` is the other end of the link. -/
private theorem lane_link (h : C.Nodes) {a i b : Nat} (hi : i < C.shape.m) (hb : other (C.link i) a = b)
    (hk : 2 * C.shape.t + 2 < C.shape.kr) (c : Nat) :
    lane C.shape.kr (runSum C a [i]) c = (if b = C.shape.n + 1 then 0 else (C.link i).q *
        ((if b = c then 2 ^ C.shape.t else 0) + if b = C.shape.n then 0 else lane C.shape.kr (C.row b).run c)) ∧
      lane C.shape.kr (runSum C a [i]) c ≤ 2 ^ (2 * C.shape.t + 2) := by
  have link := links_sound (sizes_sound h.sizes) h.links i hi
  have hb' : b ≤ C.shape.n + 1 := by
    rw [← hb, other]; cases Nat.beq (C.link i).u a
    · exact link.u_le
    · exact link.v_le
  have sum : runSum C a [i] = if b = C.shape.n + 1 then 0 else (C.link i).q *
      (2 ^ C.shape.t <<< (C.shape.kr * b) + if b = C.shape.n then 0 else (C.row b).run) := by
    rw [← hb]
    simp only [runSum, Bool.cond_eq_ite, Nat.beq_eq, Nat.add_eq, Nat.mul_eq, Nat.zero_add]
    rfl
  have rest : ∀ j, lane C.shape.kr (if b = C.shape.n then 0 else (C.row b).run) j =
      if b = C.shape.n then 0 else lane C.shape.kr (C.row b).run j := by
    intro j; split <;> simp [lane]
  have step := lane_step hk link.q_le (x := if b = C.shape.n then 0 else (C.row b).run) (fun j => by
    rw [rest]; split
    · exact Nat.zero_le _
    · rename_i far; exact (runs_lane h hb' far).1 j) b c
  rw [rest] at step
  rw [sum]; split
  · simp [lane]
  · exact ⟨step.1, step.1 ▸ step.2⟩

/-- Lanes of `runSum` are sums over the links of the list, and none of them overflows. -/
private theorem lane_runSum (h : C.Nodes) (a : Nat) (hk : 2 * C.shape.t + 2 < C.shape.kr) {l : List Nat}
    (hl : ∀ i ∈ l, i < C.shape.m) (room : l.length * 2 ^ (2 * C.shape.t + 2) < 2 ^ (C.shape.kr - 1)) (c : Nat) :
    lane C.shape.kr (runSum C a l) c ≤ l.length * 2 ^ (2 * C.shape.t + 2) ∧
      (lane C.shape.kr (runSum C a l) c : Rat) = rsum l fun i => (lane C.shape.kr (runSum C a [i]) c : Rat) := by
  induction l generalizing c with
  | nil => simp [runSum, lane]
  | cons i l ih =>
    rw [List.forall_mem_cons] at hl
    rw [List.length_cons, Nat.succ_mul] at room ⊢
    have ih := ih hl.2 (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) room)
    have one := fun c => (lane_link h hl.1 (a := a) rfl hk c).2
    have top := Nat.two_pow_pred_lt_two_pow (w := C.shape.kr) (by omega)
    have cons : runSum C a (i :: l) = runSum C a l + runSum C a [i] := by
      simp only [runSum, Nat.add_eq, Nat.zero_add]
    rw [cons, lane_add fun j => by have := (ih j).1; have := one j; omega, rsum_cons, ← (ih c).2, Rat.natCast_add]
    exact ⟨Nat.add_le_add (ih c).1 (one c), Rat.add_comm _ _⟩

/-- The comparison in `runOk`, for the runs that end at `c`. -/
private theorem runSum_le (h : C.Nodes) {a c : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n)
    (hk : 2 * C.shape.t + 2 < C.shape.kr) (hc : c ≤ C.shape.n) :
    lane C.shape.kr (runSum C a (C.row a).adj) c ≤ 2 ^ C.shape.t * lane C.shape.kr (C.row a).run c := by
  have le := (run_checks h ha ha').2.2
  rw [(sizes_sound h.sizes).Hr] at le
  have := le_sound (by omega) (Nat.le_refl _) le c (Nat.lt_succ_of_le hc)
  rwa [Nat.shiftLeft_eq, Nat.mul_comm, lane_mul fun j => ?_] at this
  refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ ((runs_lane h ha ha').1 j)) ?_
  rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)

/-! ## Darts and the links listed at a node -/

/-- The links listed at `a` exist. -/
private theorem adj_lt (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : ∀ i ∈ (C.row a).adj, i < C.shape.m := by
  have := h.node a ha
  simp only [nodeOk, distOk, stepOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at this
  exact fun i hi => (this.1.1.1.1.2 i hi).1.1

/-- A dart at `a` follows a link that is listed at `a`, to its other end. -/
private theorem dart_link (h : C.Nodes) {a : Nat} {d : Nat × Nat} (hd : d ∈ C.net.darts a) :
    d.1 < C.shape.m ∧ d.1 ∈ (C.row a).adj ∧ other (C.link d.1) a = d.2 ∧ d.2 ≠ C.shape.n + 1 := by
  obtain ⟨hi, ends, -, near⟩ := Net.mem_darts.1 hd
  have link := links_sound (sizes_sound h.sizes) h.links d.1 hi
  have ends : (C.link d.1).u = a ∧ (C.link d.1).v = d.2 ∨ (C.link d.1).v = a ∧ (C.link d.1).u = d.2 := ends
  simp only [other, Bool.cond_eq_ite, Nat.beq_eq]
  rcases ends with ⟨rfl, e⟩ | ⟨rfl, e⟩
  · exact ⟨hi, link.at_u, (if_pos rfl).trans e, near⟩
  · exact ⟨hi, link.at_v, (if_neg link.ends).trans e, near⟩

/-- Different darts at a node follow different edges. -/
private theorem darts_nodup {N : Net} (hN : N.Ok) (a : Nat) : ((N.darts a).map Prod.fst).Nodup := by
  rw [List.Nodup, List.pairwise_map, Net.darts, List.pairwise_flatMap]
  refine ⟨fun i hi => ?_, List.nodup_range.imp fun {i j} hij => by grind⟩
  have := hN.loopless i (List.mem_range.1 hi)
  split <;> split <;> simp
  omega

/-- Distinct members of a list contribute at most the full sum. -/
private theorem rsum_subset {l k : List Nat} {f : Nat → Rat} (hl : l.Nodup) (hk : ∀ i ∈ l, i ∈ k)
    (hf : ∀ i, 0 ≤ f i) : rsum l f ≤ rsum k f := by
  induction l generalizing k with
  | nil => exact rsum_nonneg fun i _ => hf i
  | cons i l ih =>
    rw [List.nodup_cons] at hl
    rw [List.forall_mem_cons] at hk
    rw [rsum_perm (List.perm_cons_erase hk.1), rsum_cons, rsum_cons]
    refine Rat.add_le_add_left.2 (ih hl.2 fun j hj => (List.mem_erase_of_ne ?_).2 (hk.2 j hj))
    rintro rfl; exact hl.1 hj

/-- The term of a dart in the recursion, scaled by `2^(2t)`, is a lane of `runSum`. -/
private theorem dart_term (h : C.Nodes) {a : Nat} {d : Nat × Nat} (hd : d ∈ C.net.darts a)
    (hk : 2 * C.shape.t + 2 < C.shape.kr) (c : Nat) :
    2 ^ C.shape.t * 2 ^ C.shape.t *
        (C.price d.1 * ((if d.2 = c then 1 else 0) + if d.2 = C.net.far then 0 else C.runs d.2 c)) =
      (lane C.shape.kr (runSum C a [d.1]) c : Rat) := by
  obtain ⟨hi, -, hb, near⟩ := dart_link h hd
  have pos : (0 : Rat) < 2 ^ C.shape.t := Rat.pow_pos (by decide)
  rw [(lane_link h hi hb hk c).1, if_neg near]
  simp only [price, runs, Net.far, net]
  split <;> split <;> simp only [Rat.natCast_mul, Rat.natCast_add, Rat.natCast_pow, Rat.natCast_ofNat] <;> grind

/-- The price table satisfies its recursion. -/
theorem runs_ge (h : C.Nodes) (a c : Nat) (ha : a ≤ C.net.near) (ha' : a ≠ C.net.far) (hc : c ≤ C.net.far) :
    rsum (C.net.darts a) (fun d => C.price d.1 *
      ((if d.2 = c then 1 else 0) + if d.2 = C.net.far then 0 else C.runs d.2 c)) ≤ C.runs a c := by
  have pos : (0 : Rat) < 2 ^ C.shape.t := Rat.pow_pos (by decide)
  by_cases empty : C.net.darts a = []
  · rw [empty, rsum_nil, runs, Rat.div_def]
    exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 pos))
  obtain ⟨d, hd⟩ := List.exists_mem_of_ne_nil _ empty
  have room := (run_checks h ha ha').2.1
  have hk : 2 * C.shape.t + 2 < C.shape.kr := by
    have := Nat.le_mul_of_pos_left (2 ^ (2 * C.shape.t + 2)) (List.length_pos_of_mem (dart_link h hd).2.1)
    have := (Nat.pow_lt_pow_iff_right (Nat.lt_succ_self 1)).1 (Nat.lt_of_le_of_lt this room)
    omega
  let g i : Rat := lane C.shape.kr (runSum C a [i]) c
  refine Rat.le_of_mul_le_mul_left ?_ (Rat.mul_pos pos pos)
  calc
    _ = rsum ((C.net.darts a).map Prod.fst) g := by
      rw [← rsum_mul, rsum_map]; exact rsum_congr fun d hd => dart_term h hd hk c
    _ ≤ rsum (C.row a).adj g := by
      refine rsum_subset (darts_nodup (net_ok (sizes_sound h.sizes) h.links) a) (fun i hi => ?_) fun _ =>
        Rat.natCast_nonneg
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hi
      exact (dart_link h hd).2.1
    _ = lane C.shape.kr (runSum C a (C.row a).adj) c := (lane_runSum h a hk (adj_lt h ha) room c).2.symm
    _ ≤ (2 ^ C.shape.t * lane C.shape.kr (C.row a).run c : Nat) := Rat.natCast_le_natCast.2 (runSum_le h ha ha' hk hc)
    _ = 2 ^ C.shape.t * 2 ^ C.shape.t * C.runs a c := by
      simp only [runs, Rat.natCast_mul, Rat.natCast_pow, Rat.natCast_ofNat]; grind

end LerProof.Tables
