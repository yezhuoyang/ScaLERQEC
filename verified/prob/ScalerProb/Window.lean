import ScalerProb.Code

/-!
# Long shots: the sliding window

`Sampler::chunk` in `sampler.cpp` holds the rows of short shots as a whole, and `chunk_code` in `Code.lean` is about that. Of a
shot with many words, it holds only a window at a time, and draws the columns in steps: step `t` draws those that begin in the
words `t * step_, …, (t + 1) * step_ - 1`. After that, the first `step_` words of the window are final. They are handed out, and
the others move to the front. The words behind the first `body_` words, which hold the observables and the last few detectors,
have a fixed place at the end of the window. (Columns that touch only these words belong to step 0.)

This changes where bits are stored, and nothing else. `LongSampler.chunk_code` says that the rows that are handed out are, bit
for bit, those that the same blocks would give on whole rows, for the same words of the generator. So `chunk_law` and `run_law`
hold for long shots, too: they apply to `LongSampler.whole`. `LongSampler.noise_eq` says that the noise model is the law of the
fault table.
-/

namespace ScalerProb

open Finset ScalerCore
open scoped ENNReal

variable {m words window D : ℕ}

/-! ### Where a word is stored -/

/-- In the step that begins at word `w`, the window contains word `v` of a row. The words from `body` on are always there. -/
abbrev Seen (body width w v : ℕ) : Prop := body ≤ v ∨ w ≤ v ∧ v < w + width

/-- The place of word `v` in the window: `v < body_ ? v - w : v - body_ + width_` -/
def wordPlace (body width w v : ℕ) : ℕ := if v < body then v - w else v - body + width

/-- The place of bit `j` of a row in the window. -/
def bitPlace (body width w j : ℕ) : ℕ := 64 * wordPlace body width w (j / 64) + j % 64

variable {body width tail w : ℕ}

theorem bitPlace_div (j : ℕ) : bitPlace body width w j / 64 = wordPlace body width w (j / 64) := by unfold bitPlace; omega

theorem bitPlace_mod (j : ℕ) : bitPlace body width w j % 64 = j % 64 := by unfold bitPlace; omega

theorem bitPlace_lt {j : ℕ} (hj : j < 64 * (body + tail)) (h : Seen body width w (j / 64)) :
    bitPlace body width w j < 64 * (width + tail) := by
  unfold bitPlace wordPlace
  split <;> omega

theorem wordPlace_inj {v v' : ℕ} (h : Seen body width w v) (h' : Seen body width w v')
    (e : wordPlace body width w v = wordPlace body width w v') : v = v' := by
  unfold wordPlace at e
  split at e <;> split at e <;> omega

/-! ### Blocks -/

/-- A block of a long sampler. `columns` are its columns with the words of a whole row. What the program stores is `stored`, the
same columns with the words of the window. -/
structure LongBlock (m words window : ℕ) extends Block m words where
  stored : Model.Columns
  stored_packed : Packed stored size window

/-- Bit `u` of row `i`, or false behind the end of the row. -/
def look {n E : ℕ} (F : Fin n → Fin E → Bool) (i : Fin n) (u : ℕ) : Bool := if h : u < E then F i ⟨u, h⟩ else false

theorem xorList_congr {α : Type*} {f g : α → Bool} {l : List α} (h : ∀ e ∈ l, f e = g e) : xorList f l = xorList g l := by
  rw [xorList, xorList, List.countP_congr fun e he => by rw [h e he]]

namespace LongBlock

/-- The block as the program has it. -/
def inWindow (b : LongBlock m words window) : Block m window :=
  { b.toBlock with columns := b.stored, packed := b.stored_packed }

/-- What `pack(masks, columns, place)` makes for the step that begins at word `w`: the masks are the same, and every word whose
mask is not 0 is in the window and is stored with its place there. -/
structure Moved (b : LongBlock m words window) (body width w : ℕ) : Prop where
  stride : b.stored.stride = b.columns.stride
  mask : b.stored.mask = b.columns.mask
  word : ∀ c < b.size, ∀ i < b.columns.stride,
    b.columns.mask.getD (c * b.columns.stride + i) 0 = 0 ∨
      Seen body width w (b.columns.word.getD (c * b.columns.stride + i) 0).toNat ∧
      (b.stored.word.getD (c * b.columns.stride + i) 0).toNat =
        wordPlace body width w (b.columns.word.getD (c * b.columns.stride + i) 0).toNat

theorem flips_stored {b : LongBlock m words window} (h : b.Moved body width w) {c : ℕ} (hc : c < b.size) (j : ℕ) :
    b.columns.flips c j = (decide (Seen body width w (j / 64)) && b.stored.flips c (bitPlace body width w j)) := by
  rw [Model.Columns.flips, Model.Columns.flips, ← Model.foldl_xor_and, h.stride, h.mask, bitPlace_div, bitPlace_mod]
  refine List.foldl_ext _ _ _ fun p i hi => congrArg (p ^^ ·) ?_
  rcases h.word c hc i (List.mem_range.1 hi) with h0 | ⟨hs, hp⟩
  · simp [h0]
  · rw [hp, Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    constructor
    · rintro ⟨e, hb⟩
      exact ⟨e ▸ hs, by rw [e], hb⟩
    · rintro ⟨hs', e, hb⟩
      exact ⟨wordPlace_inj hs hs' e, hb⟩

/-- The kernel reads the same words for both forms of a block, and what it flips in the window is what it would flip in whole rows,
as far as they are in the window. The other words of the rows are not flipped. -/
theorem run_flips {b : LongBlock m words window} (h : b.Moved body width w) (r : ℕ → UInt64) :
    ((b.toBlock.flips D).run r).2 = ((b.inWindow.flips (64 * window)).run r).2 ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D),
      (Seen body width w (j / 64) → bitPlace body width w j < 64 * window) → ((b.toBlock.flips D).run r).1 i j =
        (decide (Seen body width w (j / 64)) && look ((b.inWindow.flips (64 * window)).run r).1 i (bitPlace body width w j)) := by
  simp only [Block.flips, Reader.run_map, Reader.run, Reader.run_list]
  refine ⟨rfl, fun i j hj => ?_⟩
  have hc : ∀ e ∈ (List.range (b.count.pick (r 0))).map fun k => Model.event b.event.slots b.event.shift (rowMask m) (r (k + 1)),
      e.2 < b.size := by
    intro e he
    obtain ⟨k, _, rfl⟩ := List.mem_map.1 he
    exact (b.drawn _ (b.event.table.pick (r (k + 1)))).1
  by_cases hs : Seen body width w (j / 64)
  · rw [decide_eq_true hs, Bool.true_and, look, dif_pos (hj hs)]
    refine xorList_congr fun e he => ?_
    rw [flips_stored h (hc e he), decide_eq_true hs, Bool.true_and]
    rfl
  · rw [decide_eq_false hs, Bool.false_and]
    refine (xorList_congr (g := fun _ => false) fun e he => ?_).trans (by simp [xorList])
    rw [flips_stored h (hc e he), decide_eq_false hs, Bool.false_and, Bool.and_false]

end LongBlock

namespace Sampler

theorem run_flips_cons (s : Stage m words) (S : Sampler m words) (r : ℕ → UInt64) : (Sampler.flips D (s :: S)).run r =
    (fun i j => ((s.flips D).run r).1 i j ^^ ((S.flips D).run fun k => r (((s.flips D).run r).2 + k)).1 i j,
      ((s.flips D).run r).2 + ((S.flips D).run fun k => r (((s.flips D).run r).2 + k)).2) := by
  rw [flips, List.foldr_cons, ← flips, Reader.xor, Reader.run_bind, Reader.run_map]

theorem run_flips_append (S S' : Sampler m words) (r : ℕ → UInt64) : (Sampler.flips D (S ++ S')).run r =
    (fun i j => ((S.flips D).run r).1 i j ^^ ((S'.flips D).run fun k => r (((S.flips D).run r).2 + k)).1 i j,
      ((S.flips D).run r).2 + ((S'.flips D).run fun k => r (((S.flips D).run r).2 + k)).2) := by
  induction S generalizing r with
  | nil => simp [flips, Reader.run]
  | cons s S ih =>
    rw [List.cons_append, run_flips_cons, ih, run_flips_cons]
    simp only [Bool.xor_assoc, Nat.add_assoc]

/-- Blocks need no stamps, so any number of them can follow each other. -/
theorem blocks_implement (bs : List (Block m words)) (hD : D ≤ 64 * words) :
    Implements (2 ^ m) words D 0 (Sampler.exec (bs.map .block)) (Sampler.flips D (bs.map .block)) := by
  induction bs with
  | nil => exact Implements.nothing
  | cons b bs ih => exact (b.implements hD).seq ih

end Sampler

/-- The blocks of a step with the words of whole rows … -/
def wholeRows (bs : List (LongBlock m words window)) : Sampler m words := (bs.map LongBlock.toBlock).map .block

/-- … and as the program has them. -/
def inWindow (bs : List (LongBlock m words window)) : Sampler m window := (bs.map LongBlock.inWindow).map .block

theorem run_wholeRows (bs : List (LongBlock m words window)) (bss : List (List (LongBlock m words window))) (r : ℕ → UInt64)
    (i : Fin (2 ^ m)) (j : Fin D) : (((wholeRows (bs :: bss).flatten).flips D).run r).1 i j =
      ((((wholeRows bs).flips D).run r).1 i j ^^
        (((wholeRows bss.flatten).flips D).run fun k => r ((((wholeRows bs).flips D).run r).2 + k)).1 i j) := by
  rw [List.flatten_cons, wholeRows, List.map_append, List.map_append, Sampler.run_flips_append]
  rfl

theorem run_step {bs : List (LongBlock m words window)} (h : ∀ b ∈ bs, b.Moved body width w) (r : ℕ → UInt64) :
    (((wholeRows bs).flips D).run r).2 = (((inWindow bs).flips (64 * window)).run r).2 ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D),
      (Seen body width w (j / 64) → bitPlace body width w j < 64 * window) → (((wholeRows bs).flips D).run r).1 i j =
        (decide (Seen body width w (j / 64)) &&
          look (((inWindow bs).flips (64 * window)).run r).1 i (bitPlace body width w j)) := by
  induction bs generalizing r with
  | nil => exact ⟨rfl, fun i j _ => by simp [wholeRows, inWindow, Sampler.flips, Reader.run, look]⟩
  | cons b bs ih =>
    obtain ⟨n1, f1⟩ := LongBlock.run_flips (D := D) (h b List.mem_cons_self) r
    obtain ⟨n2, f2⟩ := ih (fun b hb => h b (List.mem_cons_of_mem _ hb)) fun k => r (((b.toBlock.flips D).run r).2 + k)
    simp only [wholeRows, inWindow, List.map_cons, Sampler.run_flips_cons, Stage.flips] at n2 f2 ⊢
    refine ⟨by rw [n2, n1], fun i j hj => ?_⟩
    rw [f1 i j hj, f2 i j hj, ← n1, ← Bool.and_xor_distrib_left]
    congr 1
    unfold look
    split <;> rfl

/-! ### Moving words -/

/-- `put(w, n, rows + offset)`: the words `w, …, w + n - 1` of all shots are final, and those of shot `i` are at
`i * window() + offset` in the window `win`. `Sampler::rows` copies them to the rows `out`. -/
def put (words window w n offset : ℕ) (win out : Array UInt64) : Array UInt64 :=
  .ofFn fun x : Fin out.size =>
    if w ≤ x % words ∧ x % words < w + n then win.getD (x / words * window + (offset + (x % words - w))) 0 else out.getD x 0

/-- `std::copy(row + step_, row + width_, row); std::fill(row + width_ - step_, row + width_, 0);` for the rows of the window -/
def slide (window width step : ℕ) (win : Array UInt64) : Array UInt64 :=
  .ofFn fun x : Fin win.size =>
    if x % window + step < width then win.getD (x + step) 0 else if x % window < width then 0 else win.getD x 0

theorem div_row {i v : ℕ} (hv : v < words) : (i * words + v) / words = i := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hv, Nat.add_zero]

theorem mod_row {i v : ℕ} (hv : v < words) : (i * words + v) % words = v := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hv]

theorem getD_ofFn {n k : ℕ} (hk : k < n) (f : Fin n → UInt64) : (Array.ofFn f).getD k 0 = f ⟨k, hk⟩ := by
  simp [Array.getD_eq_getD_getElem?, hk]

theorem bit_put {n offset i j : ℕ} {win out : Array UInt64} (hj : j / 64 < words) (hout : i * words + j / 64 < out.size) :
    Model.bit words (put words window w n offset win out) i j = if w ≤ j / 64 ∧ j / 64 < w + n then
      Model.bit window win i (64 * (offset + (j / 64 - w)) + j % 64) else Model.bit words out i j := by
  rw [Model.bit, put, getD_ofFn hout]
  simp only [div_row hj, mod_row hj]
  split
  · rw [Model.bit, show (64 * (offset + (j / 64 - w)) + j % 64) / 64 = offset + (j / 64 - w) by omega,
      show (64 * (offset + (j / 64 - w)) + j % 64) % 64 = j % 64 by omega]
  · simp [Model.bit, Array.getD, hout]

theorem bit_slide {step i u : ℕ} {win : Array UInt64} (hu : u / 64 < window) (hwin : i * window + u / 64 < win.size) :
    Model.bit window (slide window width step win) i u = if u / 64 + step < width then Model.bit window win i (u + 64 * step)
      else if u / 64 < width then false else Model.bit window win i u := by
  rw [Model.bit, slide, getD_ofFn hwin]
  simp only [mod_row hu]
  split
  · rw [Model.bit, show (u + 64 * step) / 64 = u / 64 + step by omega, show (u + 64 * step) % 64 = u % 64 by omega,
      Nat.add_assoc]
  · split
    · rw [UInt64.toNat_zero, Nat.zero_testBit]
    · simp [Model.bit, Array.getD, hwin]

/-! ### The sampler -/

/-- `Sampler` for long shots: what the constructor makes if it sets `width_ = step_ + span`. It does so only if the fault table
has neither groups nor a background. In all other cases `width_ = body_`, so there is one step, which works on whole rows. -/
structure LongSampler (m : ℕ) where
  /-- `body_`, the number of words that hold nothing but detectors -/
  body : ℕ
  /-- the number of words behind them, `layout_.words - body_` -/
  tail : ℕ
  step : ℕ
  width : ℕ
  /-- the blocks of every step, `blocks_[step.first], …, blocks_[step.last - 1]` for the `step` in `steps_` -/
  steps : List (List (LongBlock m (body + tail) (width + tail)))
  step_le : step ≤ width
  /-- The condition of the loop in the constructor, `w == 0 || w < body_`. -/
  starts : ∀ t < steps.length, t = 0 ∨ t * step < body
  ends : body ≤ steps.length * step
  some_step : steps ≠ []
  moved : ∀ (t : ℕ) (ht : t < steps.length), ∀ b ∈ steps[t], b.Moved body width (t * step)

namespace LongSampler

variable (L : LongSampler m)

/-- The sampler with the same blocks that fills whole rows. The program never builds it. -/
def whole : Sampler m (L.body + L.tail) := wholeRows L.steps.flatten

/-- The loop in `Sampler::chunk` from step `t` on, and what follows it. `s.out` is the window, and `out` are the rows as far as
they have been handed out. (If the last words of the body and those behind it are next to each other in the window, the program
joins the last two calls of `put`.) -/
def loop : ℕ → List (List (LongBlock m (L.body + L.tail) (L.width + L.tail))) → Memory → Array UInt64 → Option (Array UInt64)
  | _, [], _, out => some out
  | t, [bs], s, out => ((inWindow bs).exec s).map fun s =>
      put (L.body + L.tail) (L.width + L.tail) L.body L.tail L.width s.out
        (put (L.body + L.tail) (L.width + L.tail) (t * L.step) (L.body - t * L.step) 0 s.out out)
  | t, bs :: bs' :: bss, s, out => ((inWindow bs).exec s).bind fun s =>
      loop (t + 1) (bs' :: bss) { s with out := slide (L.width + L.tail) L.width L.step s.out }
        (put (L.body + L.tail) (L.width + L.tail) (t * L.step) L.step 0 s.out out)

/-- `Sampler::chunk` for a long sampler: `seed_state` puts the generator into some state `st`, and the window is empty. `out` is
the memory that `Sampler::rows` fills. -/
def chunk (st out : Array UInt64) : Option (Array UInt64) :=
  L.loop 0 L.steps ⟨st, Array.replicate (2 ^ m * (L.width + L.tail) + 1) 0, #[], #[], #[], 0⟩ out

/-- The invariant of the loop: `A` are the bits that the steps before `t` flip in whole rows. Those in the window are at their
places, the words before the window are final, and those behind it have not been touched. -/
theorem loop_code (hD : D ≤ 64 * (L.body + L.tail)) (bss : List (List (LongBlock m (L.body + L.tail) (L.width + L.tail))))
    (t : ℕ) (s : Memory) (out : Array UInt64) (A : Fin (2 ^ m) → Fin D → Bool) (some_step : bss ≠ [])
    (starts : ∀ k < bss.length, t + k = 0 ∨ (t + k) * L.step < L.body) (ends : L.body ≤ (t + bss.length) * L.step)
    (moved : ∀ (k : ℕ) (hk : k < bss.length), ∀ b ∈ bss[k], b.Moved L.body L.width ((t + k) * L.step))
    (ok : s.Ok (2 ^ m) (L.width + L.tail) 0) (size : out.size = 2 ^ m * (L.body + L.tail))
    (inside : ∀ (i : Fin (2 ^ m)) (j : Fin D), Seen L.body L.width (t * L.step) (j / 64) →
      Model.bit (L.width + L.tail) s.out i (bitPlace L.body L.width (t * L.step) j) = A i j)
    (before : ∀ (i : Fin (2 ^ m)) (j : Fin D), (j : ℕ) / 64 < t * L.step → Model.bit (L.body + L.tail) out i j = A i j)
    (behind : ∀ (i : Fin (2 ^ m)) (j : Fin D), (j : ℕ) / 64 < L.body → t * L.step + L.width ≤ j / 64 + L.step → A i j = false) :
    ∃ rows, L.loop t bss s out = some rows ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D), Model.bit (L.body + L.tail) rows i j =
      (A i j ^^ (((wholeRows bss.flatten).flips D).run (Model.Rng.ofArray s.st).word).1 i j) := by
  induction bss generalizing t s out A with
  | nil => exact absurd rfl some_step
  | cons bs bss ih =>
    have step_le := L.step_le
    have moved0 : ∀ b ∈ bs, b.Moved L.body L.width ((t + 0) * L.step) := moved 0 (Nat.succ_pos _)
    rw [Nat.add_zero] at moved0
    -- the step draws its blocks
    obtain ⟨s', hs', ok', st', bits'⟩ := Sampler.blocks_implement (bs.map LongBlock.inWindow) le_rfl 0 s ok
    obtain ⟨hn, hF⟩ := run_step (D := D) moved0 (Model.Rng.ofArray s.st).word
    set G := ((wholeRows bs).flips D).run (Model.Rng.ofArray s.st).word with hG
    have row : ∀ (i : Fin (2 ^ m)) (j : Fin D), (j : ℕ) / 64 < L.body + L.tail ∧
        i * (L.body + L.tail) + j / 64 < out.size := fun i j => by
      have hj : (j : ℕ) / 64 < L.body + L.tail := by have := j.2; omega
      have := Nat.mul_le_mul_right (L.body + L.tail) i.2
      rw [Nat.succ_mul] at this
      omega
    have seen : ∀ (i : Fin (2 ^ m)) (j : Fin D), Seen L.body L.width (t * L.step) (j / 64) →
        Model.bit (L.width + L.tail) s'.out i (bitPlace L.body L.width (t * L.step) j) = (A i j ^^ G.1 i j) := fun i j h => by
      have hlt := bitPlace_lt (j.2.trans_le hD) h
      rw [bits' i ⟨_, hlt⟩, inside i j h, hF i j fun _ => hlt, decide_eq_true h, Bool.true_and, look, dif_pos hlt]
      rfl
    have unseen : ∀ (i : Fin (2 ^ m)) (j : Fin D), ¬ Seen L.body L.width (t * L.step) (j / 64) → G.1 i j = false :=
      fun i j h => by rw [hF i j fun h' => absurd h' h, decide_eq_false h, Bool.false_and]
    have place : ∀ j : ℕ, bitPlace L.body L.width (t * L.step) j = 64 * (if j / 64 < L.body then j / 64 - t * L.step
      else j / 64 - L.body + L.width) + j % 64 := fun j => rfl
    cases bss with
    | nil =>
      rw [List.length_singleton, Nat.succ_mul] at ends
      refine ⟨_, by rw [loop]; exact congrArg (Option.map _) hs', fun i j => ?_⟩
      obtain ⟨hj, hin⟩ := row i j
      rw [bit_put hj (by rw [put, Array.size_ofFn]; exact hin), bit_put hj hin, List.flatten_singleton, ← hG]
      by_cases h1 : L.body ≤ j / 64
      · rw [if_pos ⟨h1, hj⟩, ← seen i j (.inl h1), place, if_neg (by omega), Nat.add_comm L.width (_ - _)]
      · rw [if_neg fun h => h1 h.1]
        by_cases h2 : t * L.step ≤ j / 64
        · rw [if_pos ⟨h2, by omega⟩, ← seen i j (.inr ⟨h2, by omega⟩), place, if_pos (by omega), Nat.zero_add]
        · rw [if_neg fun h => h2 h.1, before i j (by omega), unseen i j (by omega), Bool.xor_false]
    | cons bs' bss =>
      have start1 := (starts 1 (by simp)).resolve_left (Nat.succ_ne_zero _)
      rw [Nat.succ_mul] at start1
      obtain ⟨rows, hrows, hbits⟩ := ih (t + 1) { s' with out := slide (L.width + L.tail) L.width L.step s'.out }
        (put (L.body + L.tail) (L.width + L.tail) (t * L.step) L.step 0 s'.out out) (fun i j => A i j ^^ G.1 i j) (by simp)
        (fun k hk => by have := starts (k + 1) (by simpa using hk); rwa [show t + (k + 1) = t + 1 + k by omega] at this)
        (ends.trans_eq (by rw [List.length_cons]; congr 1; omega))
        (fun k hk b hb => by
          have := moved (k + 1) (by simpa using hk) b (by simpa using hb)
          rwa [show t + (k + 1) = t + 1 + k by omega] at this)
        ⟨ok'.st, by rw [slide, Array.size_ofFn]; exact ok'.out, by rw [slide, Array.size_ofFn]; exact ok'.out_size,
          ok'.stamp, ok'.epoch⟩ (by rw [put, Array.size_ofFn, size])
        (fun i j h => by
          show _ = (A i j ^^ G.1 i j)
          have hu := bitPlace_lt (j.2.trans_le hD) h
          have hwin : i * (L.width + L.tail) + bitPlace L.body L.width ((t + 1) * L.step) j / 64 < s'.out.size := by
            have h1 := (Nat.mul_le_mul_right (L.width + L.tail) i.2).trans ok'.out
            rw [Nat.succ_mul] at h1
            omega
          rw [bit_slide (by omega) hwin]
          have next : (t + 1) * L.step = t * L.step + L.step := Nat.succ_mul ..
          simp only [bitPlace, wordPlace, next] at h hu ⊢
          by_cases h1 : (j : ℕ) / 64 < L.body
          · simp only [if_pos h1] at hu ⊢
            by_cases h2 : (j : ℕ) / 64 < t * L.step + L.width
            · rw [if_pos (by omega), ← seen i j (.inr ⟨by omega, h2⟩), place, if_pos h1]
              congr 1
              omega
            · rw [if_neg (by omega), if_pos (by omega), behind i j h1 (by omega), unseen i j (by omega), Bool.false_xor]
          · simp only [if_neg h1] at hu ⊢
            rw [if_neg (by omega), if_neg (by omega), ← seen i j (.inl (by omega)), place, if_neg h1])
        (fun i j h => by
          show _ = (A i j ^^ G.1 i j)
          obtain ⟨hj, hin⟩ := row i j
          rw [Nat.succ_mul] at h
          rw [bit_put hj hin]
          by_cases h2 : t * L.step ≤ j / 64
          · rw [if_pos ⟨h2, h⟩, ← seen i j (.inr ⟨h2, by omega⟩), place, if_pos (by omega), Nat.zero_add]
          · rw [if_neg fun h => h2 h.1, before i j (by omega), unseen i j (by omega), Bool.xor_false])
        (fun i j h1 h2 => by
          show (A i j ^^ G.1 i j) = false
          rw [Nat.succ_mul] at h2
          rw [behind i j h1 (by omega), unseen i j (by omega), Bool.false_xor])
      refine ⟨rows, by rw [loop]; exact (congrArg (Option.bind · _) hs').trans hrows, fun i j => ?_⟩
      rw [hbits i j, run_wholeRows bs, ← hG, ← Bool.xor_assoc]
      dsimp only
      rw [st', ofArray_toArray, funext (word_skip _ _), hn]
      rfl

/-- **`Sampler::chunk` for long shots.** The calls of `scaler_scatter` never do anything undefined, and the rows that are handed
out are the function `L.whole.pattern` of the first words of the generator: what the blocks would flip in whole rows. By
`chunk_law`, this function turns independent uniform words into independent shots of the noise model, up to the error of the
tables. (`D` is the number of output bits, `M` an upper bound of the number of words that a chunk reads; `2^m ≤ 4096` by
`kLongChunk`, and `window() < 2^32` because `Layout` limits the number of words.) -/
theorem chunk_code (hm : m ≤ 12) (hwindow : L.width + L.tail < 2 ^ 32) (hD : D ≤ 64 * (L.body + L.tail)) {M : ℕ}
    (hM : (L.whole.flips D).depth ≤ M) {st out : Array UInt64} (hst : st.size = 4)
    (hout : out.size = 2 ^ m * (L.body + L.tail)) :
    ∃ rows, L.chunk st out = some rows ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D),
      Model.bit (L.body + L.tail) rows i j = L.whole.pattern D (fun k : Fin M => (Model.Rng.ofArray st).word k) i j := by
  have hsize : 2 ^ m * (L.width + L.tail) + 1 < 2 ^ 64 := by
    have := Nat.mul_le_mul (Nat.pow_le_pow_right two_pos hm) hwindow.le
    omega
  obtain ⟨rows, hrows, hbits⟩ := L.loop_code hD L.steps 0
    ⟨st, Array.replicate (2 ^ m * (L.width + L.tail) + 1) 0, #[], #[], #[], 0⟩ out (fun _ _ => false) L.some_step
    (fun k hk => by rw [Nat.zero_add]; exact L.starts k hk) (by rw [Nat.zero_add]; exact L.ends)
    (fun k hk => by rw [Nat.zero_add]; exact L.moved k hk) ⟨hst, by simp, by simpa using hsize, by simp, by simp⟩ hout
    (fun i j _ => bit_zeros ..) (fun i j h => absurd h (by simp)) (fun _ _ _ _ => rfl)
  have h : (L.whole.flips D).run (Model.Rng.ofArray st).word =
      (L.whole.flips D).run (extend fun k : Fin M => (Model.Rng.ofArray st).word k) :=
    Reader.run_congr _ fun k hk => by rw [extend, dif_pos (hk.trans_le hM)]
  exact ⟨rows, hrows, fun i j => by rw [hbits, Bool.false_xor, Sampler.pattern, ← h]; rfl⟩

/-- **The constructor of `Sampler` for long shots.** The fault table has no groups with positive rates, and neither coins nor
constant flips. The noise model of the sampler is the law of the fault table if, for every non-empty set of output bits, the
columns that flip these bits have the same total rate in all steps together as in the fault table. -/
theorem noise_eq {C G K : ℕ} (T : FaultTable C G (Fin D)) (coin : Fin K → Fin D → Bool) (constant : Fin D → Bool)
    (rates : ∀ s, s ≠ (fun _ => false) → (L.steps.flatten.map fun b => b.total D s).sum = T.total 0 s)
    (groups : ∀ c, T.group c ≠ 0 → T.rate c = 0) (coins : ∀ k j, coin k j = false) (const : ∀ j, constant j = false) :
    L.whole.noise D = T.shot coin constant := by
  rw [← Sampler.noise_eq T coin constant (L.steps.flatten.map LongBlock.toBlock) none ⟨[], #[]⟩
    (fun s hs => by rw [List.map_map, ← rates s hs]; rfl) groups
    ⟨fun p => p.1.elim0, fun k => ⟨fun _ => false, funext fun j => by simp [coins, xorAll]⟩⟩
    (fun j => by rw [const]; simp [Model.bit])]
  refine char_injective fun a => ?_
  rw [Sampler.char_blocks, whole, wholeRows, ← List.append_nil (List.map Stage.block _), Sampler.char_blocks]
  simp [Sampler.noise, Stage.noise, Background.noise, char_conv, char_pure, Model.bit]

/-- The output bits of a chunk of the printed code, which are written to the memory `out`. -/
def rows (D : ℕ) (out st : Array UInt64) (i : Fin (2 ^ m)) (j : Fin D) : Bool :=
  ((L.chunk st out).map fun t => Model.bit (L.body + L.tail) t i j).getD false

/-- **The printed code samples the noise model**: `run_code_law` for long shots, with the same assumption about the generator. -/
theorem run_code_law (hm : m ≤ 12) (hwindow : L.width + L.tail < 2 ^ 32) (hD : D ≤ 64 * (L.body + L.tail)) {M K : ℕ}
    (hM : (L.whole.flips D).depth ≤ M) (out : Fin K → Array UInt64) (hout : ∀ k, (out k).size = 2 ^ m * (L.body + L.tail))
    (G : PMF (Fin K → Array UInt64)) (hG : ∀ st ∈ G.support, ∀ k, (st k).size = 4)
    (A : Set (Fin K → Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (G.map fun st k (i : Fin M) => (Model.Rng.ofArray (st k)).word i).toOuterMeasure
        ((fun w k => L.whole.pattern D (w k)) ⁻¹' A) ≤
      (indep fun _ : Fin K => uniformWords M).toOuterMeasure ((fun w k => L.whole.pattern D (w k)) ⁻¹' A) + δ) :
    (G.map fun st k => L.rows D (out k) (st k)).toOuterMeasure A ≤
      (indep fun _ : Fin K => indep fun _ : Fin (2 ^ m) => L.whole.noise D).toOuterMeasure A + (δ + L.whole.error K) :=
  L.whole.law_of_good hM G (rows := fun k => L.rows D (out k)) (fun st hst k => by
    funext i j
    obtain ⟨t, ht, hbits⟩ := L.chunk_code hm hwindow hD hM (hG st hst k) (hout k)
    show L.rows D (out k) (st k) i j = _
    rw [rows, ht]; exact hbits i j) A δ good

end LongSampler

end ScalerProb
