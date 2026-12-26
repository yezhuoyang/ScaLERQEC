import ScalerCore.RefineLogic
import ScalerCore.Bits

/-!
# The building blocks of the kernels

What the generator step, the alias table lookup, and the XOR of one column do to the machine state.
Each lemma says which value the block computes. That it changes nothing but the variables it assigns
to is known from `exec_frame`.
-/

set_option linter.constructorNameAsVariable false

namespace ScalerCore.Kernel

open ScalerCore.MiniC

/-! ### Expressions as they are written in `Kernel.lean` -/

section
variable (σ : V → UInt64) (a b : Exp V) (n : Nat)

theorem eval_var (x : V) : (Exp.var x).eval σ = some (σ x) := rfl
theorem eval_ofNat : (no_index (OfNat.ofNat n) : Exp V).eval σ = some (UInt64.ofNat n) := rfl
theorem eval_add : (a + b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u + v) := rfl
theorem eval_sub : (a - b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u - v) := rfl
theorem eval_mul : (a * b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u * v) := rfl
theorem eval_xor : (a ^^^ b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u ^^^ v) := rfl
theorem eval_and : (a &&& b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u &&& v) := rfl
theorem eval_or : (a ||| b).eval σ = (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (u ||| v) := rfl
theorem eval_lt : (Exp.bin .lt a b).eval σ =
    (a.eval σ).bind fun u => (b.eval σ).bind fun v => some (if u < v then 1 else 0) := rfl
theorem eval_shl : (a <<< b).eval σ =
    (a.eval σ).bind fun u => (b.eval σ).bind fun v => if v < 64 then some (u <<< v) else none := rfl
theorem eval_shr : (a >>> b).eval σ =
    (a.eval σ).bind fun u => (b.eval σ).bind fun v => if v < 64 then some (u >>> v) else none := rfl
end

/-- Execute straight-line code: turns `(block [...]).Runs ty s Q` into the bounds checks and `Q` of the
final state, written in terms of the variables and arrays of `s`. -/
macro "exec" : tactic => `(tactic| simp only [runs_block, runs_block_one, runs_skip, runs_seq, runs_asgn, runs_load, runs_store,
  eval_var, eval_ofNat, eval_add, eval_sub, eval_mul, eval_xor, eval_and, eval_or, eval_lt, eval_shl, eval_shr,
  Option.bind_some, Option.some.injEq, exists_eq_left', State.set_var, State.set_arr, State.setArr_var,
  State.setArr_arr, reduceCtorEq, if_true, if_false, UInt64.reduceOfNat, UInt64.reduceLT, ty, Ty.trunc])

/-! ### Index arithmetic without overflow -/

theorem toNat_add {a b : UInt64} (h : a.toNat + b.toNat < 2 ^ 64) : (a + b).toNat = a.toNat + b.toNat := by
  rw [UInt64.toNat_add, Nat.mod_eq_of_lt h]

theorem toNat_mul {a b : UInt64} (h : a.toNat * b.toNat < 2 ^ 64) : (a * b).toNat = a.toNat * b.toNat := by
  rw [UInt64.toNat_mul, Nat.mod_eq_of_lt h]

theorem toNat_ofNat {n : Nat} {b : UInt64} (h : n < b.toNat) : (UInt64.ofNat n).toNat = n :=
  UInt64.toNat_ofNat_of_lt' (Nat.lt_trans h b.toNat_lt)

/-! ### Arrays -/

theorem getD_mem {a : Array UInt64} {k : Nat} (h : k < a.size) : a.getD k 0 ∈ a := by
  rw [Array.getD, dif_pos h]; exact Array.getElem_mem h

theorem getD_set {a : Array UInt64} {k : Nat} (h : k < a.size) (v : UInt64) (i : Nat) :
    (a.setIfInBounds k v).getD i 0 = if i = k then v else a.getD i 0 := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds]
  by_cases hi : i = k
  · subst hi; simp [h]
  · simp [hi, Ne.symm hi]

/-- An array is determined by its size and its entries. -/
theorem eq_ofFn {a : Array UInt64} {n : Nat} {f : Nat → UInt64} (size : a.size = n)
    (h : ∀ i < n, a.getD i 0 = f i) : a = Array.ofFn (n := n) fun i => f i := by
  refine Array.ext (by simp [size]) fun i hi _ => ?_
  rw [Array.getElem_ofFn, ← h i (size ▸ hi)]; simp [hi]

/-! ### Random words -/

/-- The generator state in the variables `s0 … s3`. -/
def rng (s : State V A) : Model.Rng := ⟨s.var .s0, s.var .s1, s.var .s2, s.var .s3⟩

theorem rng_frame {xs : List V} {as : List A} {s t : State V A} (f : Frame xs as s t)
    (h : ∀ x ∈ [V.s0, .s1, .s2, .s3], x ∉ xs := by decide) : rng t = rng s := by
  simp only [rng, f.var _ (h .s0 (by decide)), f.var _ (h .s1 (by decide)), f.var _ (h .s2 (by decide)),
    f.var _ (h .s3 (by decide))]

theorem runs_rngStep (s : State V A) :
    rngStep.Runs ty s fun t => rng t = (rng s).next ∧ t.var .r = (rng s).out := by
  unfold rngStep; exec
  exact ⟨rfl, rfl⟩

theorem runs_loadRng (s : State V A) (h : (s.arr .st).size = 4) :
    loadRng.Runs ty s fun t => rng t = .ofArray (s.arr .st) := by
  unfold loadRng; exec
  simp [h, rng, Model.Rng.ofArray]

theorem runs_storeRng (s : State V A) (h : (s.arr .st).size = 4) :
    storeRng.Runs ty s fun t => t.arr .st = (rng s).toArray := by
  obtain ⟨a, b, c, d, h⟩ : ∃ a b c d, s.arr .st = #[a, b, c, d] := by
    rcases hs : s.arr .st with ⟨_ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | _⟩⟩⟩⟩⟩ <;> simp [hs] at h ⊢
  unfold storeRng; exec
  simp [h, Model.Rng.toArray, rng]

/-! ### Alias tables -/

/-- The kernels select without a branch: `0 - 1` has all bits set. -/
theorem select (p : Prop) [Decidable p] (a b : UInt64) :
    (a &&& (0 - if p then 1 else 0)) ||| (b &&& ((0 - if p then 1 else 0) ^^^ 0xffffffffffffffff)) =
      if p then a else b := by
  have h (x : UInt64) : x &&& 0xffffffffffffffff = x := by
    rw [← UInt64.toNat_inj, UInt64.toNat_and]; exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 64) x.toNat_lt
  split
  · rw [show (0 - 1 : UInt64) = 0xffffffffffffffff by decide, UInt64.xor_self, h]; simp
  · simp [h]

/-- The slot number is in range when the table has `2 ^ (64 - shift)` slots. -/
theorem slot_lt {shift : UInt64} (h : shift.toNat < 64) (r : UInt64) :
    (r >>> shift).toNat < 2 ^ (64 - shift.toNat) := by
  rw [UInt64.toNat_shiftRight, Nat.mod_eq_of_lt h, Nat.shiftRight_eq_div_pow, Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _),
    ← Nat.pow_add, Nat.sub_add_cancel (Nat.le_of_lt h)]
  exact r.toNat_lt

theorem runs_pick (tab : A) (shift : V) (s : State V A) (h : (s.var shift).toNat < 64)
    (size : (s.arr tab).size = 2 ^ (64 - (s.var shift).toNat)) :
    (pick tab shift).Runs ty s fun t => t.var .c = Model.pick (s.arr tab) (s.var shift) (s.var .r) := by
  have h' : s.var shift < 64 := h
  unfold pick; exec
  simp only [h', if_true, Option.some.injEq, exists_eq_left']
  exact ⟨size ▸ slot_lt h _, select ..⟩

/-- Draw a random word and look up its outcome in the alias table `tab`. -/
theorem runs_sample {tab : A} {shift : V} (s : State V A) (h : (s.var shift).toNat < 64)
    (size : (s.arr tab).size = 2 ^ (64 - (s.var shift).toNat)) (hs : shift ∉ rngStep.scalars := by decide) :
    (rngStep.seq (pick tab shift)).Runs ty s fun t => rng t = (rng s).next ∧ t.var .r = (rng s).out ∧
      t.var .c = Model.pick (s.arr tab) (s.var shift) (rng s).out := by
  refine runs_seq.2 ((runs_rngStep s).next (p := scatter) (.refl s) fun t _ f ⟨hg, hr⟩ => ?_)
  have hv := f.var _ hs
  have ha := f.arr tab (by simp [rngStep, block, Stmt.arrays])
  rw [← hv] at h size
  rw [← ha] at size
  refine (runs_pick tab shift t h size).next (p := pick .tab .shift) (.refl t) (fun u F _ hc => ⟨?_, ?_, ?_⟩)
    (by show (pick .tab .shift).Part _; decide)
  · rw [rng_frame F, hg]
  · rw [F.var _ (by decide), hr]
  · rw [hc, hr, hv, ha]

/-! ### Columns -/

/-- The columns that the kernels read from `wd` and `mk`. -/
def cols (s : State V A) : Model.Columns := ⟨(s.var .stride).toNat, s.arr .wd, s.arr .mk⟩

theorem cols_frame {xs : List V} {as : List A} {s t : State V A} (f : Frame xs as s t)
    (h : V.stride ∉ xs ∧ A.wd ∉ as ∧ A.mk ∉ as := by decide) : cols t = cols s := by
  simp only [cols, f.var _ h.1, f.arr _ h.2.1, f.arr _ h.2.2]

/-- XOR column `c` into the row that starts at word `base`. -/
theorem runs_flip (s : State V A) (valid : s.Valid ty) (col : (cols s).Has (s.var .c).toNat)
    (word : ∀ w ∈ s.arr .wd, (s.var .base).toNat + w.toNat < (s.arr .out).size) :
    flip.Runs ty s fun t => t.arr .out =
      Model.flip (cols s) (s.var .base).toNat (s.var .c).toNat (s.arr .out) := by
  have hwd := valid.size .wd
  have hout := valid.size .out
  have wd : ((s.var .c).toNat + 1) * (s.var .stride).toNat ≤ (s.arr .wd).size := col.1
  have mk : ((s.var .c).toNat + 1) * (s.var .stride).toNat ≤ (s.arr .mk).size := col.2
  rw [Nat.succ_mul] at wd mk
  unfold flip; exec
  refine runs_loop (p := flip) (m := s.var .stride) (fun j t => t.arr .out =
    (List.range j).foldl (init := s.arr .out) fun o j => Model.xorAt o
      ((s.var .base).toNat + ((s.arr .wd).getD ((s.var .c).toNat * (s.var .stride).toNat + j) 0).toNat)
      ((s.arr .mk).getD ((s.var .c).toNat * (s.var .stride).toNat + j) 0))
    (Stmt.During.set (.refl s) (by decide) _) rfl rfl (fun j t hj F f hjt ht => ?_) fun t _ _ h => h
  have hp : (s.var .c * s.var .stride).toNat = (s.var .c).toNat * (s.var .stride).toNat := toNat_mul (by omega)
  have hpj : (t.var .p + t.var .j).toNat = (s.var .c).toNat * (s.var .stride).toNat + j := by
    rw [f.var .p (by decide), hjt, State.set_var, if_pos rfl, toNat_add] <;> rw [hp, toNat_ofNat hj]; omega
  have hw := word _ (getD_mem (show (s.var .c).toNat * (s.var .stride).toNat + j < (s.arr .wd).size by omega))
  exec
  simp (disch := decide) only [hpj, F.var, F.arr, F.size, toNat_add (Nat.lt_trans hw hout)]
  refine ⟨by omega, by omega, hw, hw, ?_⟩
  rw [List.range_succ, List.foldl_append, ← ht]
  rfl

/-- One event of `scatter`: draw a random word, take the column and the row from it, and XOR. -/
theorem runs_event {s : State V A} (valid : s.Valid ty) (shift : (s.var .shift).toNat < 64)
    (size : (s.arr .tab).size = 2 ^ (64 - (s.var .shift).toNat))
    (col : (cols s).Has (Model.pick (s.arr .tab) (s.var .shift) (rng s).out).toNat)
    (wd : (cols s).Fits (s.var .words).toNat)
    (out : ((s.var .smask).toNat + 1) * (s.var .words).toNat ≤ (s.arr .out).size) :
    (block [rngStep, pick .tab .shift, .asgn .base ((((V.r : Exp V) >>> (40 : Exp V)) &&& V.smask) * V.words), flip]).Runs ty s
      fun t => rng t = (rng s).next ∧ t.arr .out =
        let (row, c) := Model.event (s.arr .tab) (s.var .shift) (s.var .smask) (rng s).out
        Model.flip (cols s) (row * (s.var .words).toNat) c (s.arr .out) := by
  simp only [runs_block, runs_block_one]
  refine runs_seq.1 ((runs_sample s shift size).next (p := block [rngStep, pick .tab .shift, .asgn .base 0]) (.refl s)
    fun t F f ⟨hg, hr, hc⟩ => ?_)
  refine (runs_assign rfl).next F fun u F f' hb => ?_
  simp (disch := decide) only [f.var, hr, UInt64.reduceOfNat] at hb
  rw [← f'.var _ (by decide)] at hc
  rw [← rng_frame f'] at hg
  -- The row is at most `smask`, so its first word is computed without overflow.
  have hrow : ((rng s).out >>> 40 &&& s.var .smask).toNat ≤ (s.var .smask).toNat := by
    rw [UInt64.toNat_and]; exact Nat.and_le_right
  have hend := Nat.le_trans (Nat.mul_le_mul_right (s.var .words).toNat (Nat.succ_le_succ hrow)) out
  rw [Nat.succ_mul] at hend
  have hbase : (u.var .base).toNat = ((rng s).out >>> 40 &&& s.var .smask).toNat * (s.var .words).toNat :=
    hb ▸ toNat_mul (by have := valid.size .out; omega)
  refine (runs_flip u (F.valid valid (by decide)) ?_ ?_).next (p := flip) (.refl u) fun v _ f'' ho => ⟨?_, ?_⟩
  · rw [cols_frame F, hc]; exact col
  · intro w hw
    rw [F.arr _ (by decide)] at hw ⊢
    have := wd w hw
    omega
  · rw [rng_frame f'', hg]
  · rw [ho, cols_frame F, F.arr _ (by decide), hbase, hc]; rfl

end ScalerCore.Kernel
