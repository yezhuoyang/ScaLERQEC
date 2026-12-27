import DecoderProof.Compile
/-!
# Running machine code

`Machine.run` says what the processor does.  Its registers and its memory are functions, and each step wraps another function
around them, so it is no good for long runs.  `emulate` does the same with arrays.  Lean can run the code of a decoder with it for
many shots, and `emulate_run` says that this is what the theorems about the machine code speak of.
-/
namespace DecoderProof.Machine
open IR

/-- Write a register; `x0` stays zero. -/
def keep (reg : Array Nat) (d v : Nat) : Array Nat := if d = 0 then reg else reg.setIfInBounds d v

/-- The instruction that is `n` places away. -/
def target (pc : Nat) (n : Int) : Option Nat := if 0 ≤ pc + n then some (pc + n).toNat else none

/-- Run a program with at most `n` instructions, from the instruction `pc`.  The result has the registers and the number of the
instructions that are left. -/
def emulate (code : Array (Option Ins)) : Nat → Nat → Array Nat → Array Nat → Option (Array Nat × Nat)
  | 0, _, _, _ => none
  | n + 1, pc, reg, mem => match code[pc]?.join with
    | none => none
    | some .ebreak => some (reg, n)
    | some (.op o d a b) => match reg[a]?, reg[b]? with
      | some x, some y => emulate code n (pc + 1) (keep reg d (o.eval x y)) mem
      | _, _ => none
    | some (.opi o d a k) => match reg[a]? with
      | some x => emulate code n (pc + 1) (keep reg d (o.eval x k)) mem
      | none => none
    | some (.lui d k) => emulate code n (pc + 1) (keep reg d k) mem
    | some (.lw d a k) => match reg[a]? with
      | some x =>
        let i := (x + k) % size
        if i % 4 = 0 then match mem[i / 4]? with
          | some v => emulate code n (pc + 1) (keep reg d v) mem
          | none => none
        else none
      | none => none
    | some (.sw a b k) => match reg[a]?, reg[b]? with
      | some x, some v =>
        let i := (x + k) % size
        if i % 4 = 0 ∧ i / 4 < mem.size then emulate code n (pc + 1) reg (mem.setIfInBounds (i / 4) v) else none
      | _, _ => none
    | some (.beq a b k) => match reg[a]?, reg[b]? with
      | some x, some y => if x = y then match target pc k with
          | some pc => emulate code n pc reg mem
          | none => none
        else emulate code n (pc + 1) reg mem
      | _, _ => none
    | some (.jump k) => match target pc k with
      | some pc => emulate code n pc reg mem
      | none => none

/-- Start the machine code with this memory, for at most `most` instructions.  The result has the registers at the end and the
number of instructions, without the last one, which stops the processor. -/
def start (code memory : List Nat) (most : Nat) : Option (Array Nat × Nat) :=
  (emulate (code.map decode).toArray most 0 (Array.replicate 32 0) memory.toArray).map fun r => (r.1, most - 1 - r.2)

/-- The arrays hold the registers and the memory. -/
structure Holds (c : CPU) (room : Nat) (reg mem : Array Nat) : Prop where
  room : mem.size = room
  reg : ∀ i v, reg[i]? = some v → c.get i = v
  mem : ∀ i v, mem[i]? = some v → c.mem i = v

theorem Holds.put {c : CPU} {room : Nat} {reg mem : Array Nat} (h : Holds c room reg mem) (d v : Nat) :
    Holds (c.put d v) room (keep reg d v) mem := by
  refine ⟨h.room, fun i w e => ?_, h.mem⟩
  have old := h.reg i w
  unfold CPU.get CPU.put write keep at *
  by_cases i0 : i = 0
  · subst i0
    simp only [if_true] at old ⊢
    by_cases d0 : d = 0
    · rw [if_pos d0] at e; exact old e
    · rw [if_neg d0, Array.getElem?_setIfInBounds_ne d0] at e; exact old e
  · simp only [if_neg i0] at old ⊢
    by_cases d0 : d = 0
    · rw [if_pos d0] at e; rw [if_neg (by omega)]; exact old e
    · rw [if_neg d0, Array.getElem?_setIfInBounds] at e
      by_cases di : d = i
      · subst di
        rw [if_pos rfl] at e ⊢
        split at e
        · exact Option.some.inj e
        · cases e
      · rw [if_neg di] at e; rw [if_neg (Ne.symm di)]; exact old e

theorem Holds.jump {c : CPU} {room : Nat} {reg mem : Array Nat} (h : Holds c room reg mem) (pc : Nat) :
    Holds { c with pc := pc } room reg mem := ⟨h.room, h.reg, h.mem⟩

theorem Holds.store {c : CPU} {room : Nat} {reg mem : Array Nat} (h : Holds c room reg mem) (pc i v : Nat) :
    Holds { c with pc := pc, mem := write c.mem i v } room reg (mem.setIfInBounds i v) := by
  refine ⟨by rw [Array.size_setIfInBounds]; exact h.room, h.reg, fun j w e => ?_⟩
  rw [Array.getElem?_setIfInBounds] at e
  simp only [write]
  by_cases ij : i = j
  · subst ij
    rw [if_pos rfl] at e ⊢
    split at e
    · exact Option.some.inj e
    · cases e
  · rw [if_neg ij] at e; rw [if_neg (Ne.symm ij)]; exact h.mem j w e

private theorem go_target {c : CPU} {k : Int} {pc : Nat} (h : target c.pc k = some pc) : c.go k = some { c with pc := pc } := by
  unfold target at h
  unfold CPU.go
  split at h
  · rename_i le; cases h; rw [if_pos le]
  · cases h

/-- Each step of `emulate` is a step of the processor. -/
theorem emulate_ok {code : List Nat} {room n k : Nat} {c : CPU} {reg mem out : Array Nat} (h : Holds c room reg mem)
    (e : emulate (code.map decode).toArray n c.pc reg mem = some (out, k)) :
    ∃ c', run code room n c = some c' ∧ ∀ i v, out[i]? = some v → c'.get i = v := by
  induction n generalizing c reg mem with
  | zero => cases e
  | succ n ih =>
    have next : (code.map decode).toArray[c.pc]?.join = fetch code c := by
      rw [List.getElem?_toArray, List.getElem?_map, fetch]
      cases code[c.pc]? <;> rfl
    rw [emulate, next] at e
    rw [run]
    cases f : fetch code c with
    | none => rw [f] at e; cases e
    | some i =>
      rw [f] at e
      cases i with
      | ebreak => cases e; exact ⟨c, rfl, h.reg⟩
      | op o d a b =>
        simp only at e ⊢
        split at e
        · rename_i x y ex ey
          rw [Ins.act, h.reg a x ex, h.reg b y ey]
          exact ih (h.put _ _) e
        · cases e
      | opi o d a j =>
        simp only at e ⊢
        split at e
        · rename_i x ex
          rw [Ins.act, h.reg a x ex]
          exact ih (h.put _ _) e
        · cases e
      | lui d j => exact ih (h.put _ _) e
      | lw d a j =>
        simp only at e ⊢
        split at e
        · rename_i x ex
          split at e
          · rename_i four
            split at e
            · rename_i v ev
              have inside : (x + j) % size / 4 < room := by
                rw [← h.room]; exact (Array.getElem?_eq_some_iff.1 ev).1
              simp only [Ins.act, h.reg a x ex]
              rw [if_pos ⟨four, inside⟩, h.mem _ v ev]
              exact ih (h.put _ _) e
            · cases e
          · cases e
        · cases e
      | sw a b j =>
        simp only at e ⊢
        split at e
        · rename_i x y ex ey
          split at e
          · rename_i good
            rw [h.room] at good
            simp only [Ins.act, h.reg a x ex, h.reg b y ey]
            rw [if_pos good]
            exact ih (h.store _ _ _) e
          · cases e
        · cases e
      | beq a b j =>
        simp only at e ⊢
        split at e
        · rename_i x y ex ey
          rw [Ins.act, h.reg a x ex, h.reg b y ey]
          split at e
          · rename_i eq
            rw [if_pos eq]
            split at e
            · rename_i pc t
              rw [go_target t]
              exact ih (h.jump pc) e
            · cases e
          · rename_i ne
            rw [if_neg ne]
            exact ih (h.jump _) e
        · cases e
      | jump j =>
        simp only at e ⊢
        split at e
        · rename_i pc t
          rw [Ins.act, go_target t]
          exact ih (h.jump pc) e
        · cases e

/-- **What `start` finds is what the processor does.** -/
theorem start_run {code memory : List Nat} {most steps : Nat} {out : Array Nat} (h : start code memory most = some (out, steps)) :
    ∃ c, run code memory.length most (boot memory) = some c ∧ ∀ i v, out[i]? = some v → c.get i = v := by
  unfold start at h
  rw [Option.map_eq_some_iff] at h
  obtain ⟨⟨o, k⟩, e, r⟩ := h
  cases r
  refine emulate_ok (c := boot memory) ⟨List.size_toArray, fun i v e => ?_, fun i v e => ?_⟩ e
  · rw [Array.getElem?_replicate] at e
    split at e
    · cases e; simp [CPU.get, boot]
    · cases e
  · show memory.getD i 0 = v
    rw [List.getElem?_toArray] at e
    rw [List.getD_eq_getElem?_getD, e]; rfl

end DecoderProof.Machine
