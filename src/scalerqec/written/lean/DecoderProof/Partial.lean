import DecoderProof.Safe
import DecoderProof.Notation
/-!
# What a program with checks has shown when it ends

A program that checks the work of another one is right if every answer that it gives is right.  It may refuse, or run out of turns.  So
its theorem is about the runs that end, and it needs no bound for the loops and no bound for the addresses: `Stmt.sandbox` takes care
of both.  `wlp p Q s` says that `Q` holds whenever `p`, started in `s`, ends.  A loop needs only an invariant.

`sandbox_answer`: if `wlp` holds for a program, then its postcondition holds for every answer of the program with checks.
-/
namespace DecoderProof.IR

/-- All variables and all words in the memory are numbers below `2^32`. -/
def State.Words (s : State) : Prop := (∀ x, s.var x < size) ∧ ∀ a, s.mem a < size

/-- If the program ends, then with `Q`.  The invariant of a loop may use that all numbers are words, and a write is inside of the
memory. -/
def wlp : Stmt → (State → Prop) → State → Prop
  | .skip, Q, s => Q s
  | .set x e, Q, s => Q { s with var := write s.var x (e.val s) }
  | .store a e, Q, s => a.val s < s.room → Q { s with mem := write s.mem (a.val s) (e.val s) }
  | .seq p q, Q, s => wlp p (wlp q Q) s
  | .ite c p q, Q, s => (c.val s ≠ 0 → wlp p Q s) ∧ (c.val s = 0 → wlp q Q s)
  | .loop c p, Q, s => ∃ I : State → Prop, I s ∧ ∀ t, t.Words → t.room = s.room → I t →
      (c.val t ≠ 0 → wlp p I t) ∧ (c.val t = 0 → Q t)
  | .check c, Q, s => c.val s ≠ 0 → Q s

/-- The variable `x` does not occur. -/
def Exp.avoids (x : Nat) : Exp → Bool
  | .num _ => true
  | .var y => y != x
  | .at a => a.avoids x
  | .op _ a b => a.avoids x && b.avoids x

def Stmt.avoids (x : Nat) : Stmt → Bool
  | .skip => true
  | .set y e => y != x && e.avoids x
  | .store a e => a.avoids x && e.avoids x
  | .seq p q => p.avoids x && q.avoids x
  | .ite c p q => c.avoids x && p.avoids x && q.avoids x
  | .loop c p => c.avoids x && p.avoids x
  | .check c => c.avoids x

/-- The variables with the number of turns do not occur. -/
def Stmt.apart (p : Stmt) : Bool := p.avoids 20 && p.avoids 21

/-- The states differ at most in the number of turns that are left. -/
private def Same (s t : State) : Prop := (∀ y, y ≠ 20 → y ≠ 21 → s.var y = t.var y) ∧ s.mem = t.mem ∧ s.room = t.room

private theorem Same.val {s t : State} (h : Same s t) {e : Exp} (free : e.avoids 20 = true ∧ e.avoids 21 = true) : e.val s = e.val t := by
  induction e with
  | num => rfl
  | var y => exact h.1 y (by simpa [Exp.avoids] using free.1) (by simpa [Exp.avoids] using free.2)
  | «at» a ih => rw [Exp.val, Exp.val, ih free, h.2.1]
  | op o a b ha hb =>
    simp only [Exp.avoids, Bool.and_eq_true] at free
    rw [Exp.val, Exp.val, ha ⟨free.1.1, free.2.1⟩, hb ⟨free.1.2, free.2.2⟩]

private theorem eval_lt (o : Op) {a b : Nat} (ha : a < size) (hb : b < size) : o.eval a b < size := by
  have two : size = 2 ^ 32 := by decide
  cases o <;> simp only [Op.eval]
  case add | sub | mul | sll => exact Nat.mod_lt _ (by decide)
  case and => exact Nat.lt_of_le_of_lt Nat.and_le_left ha
  case or => rw [two] at *; exact Nat.or_lt_two_pow ha hb
  case xor => rw [two] at *; exact Nat.xor_lt_two_pow ha hb
  case srl => exact Nat.lt_of_le_of_lt (by rw [Nat.shiftRight_eq_div_pow]; exact Nat.div_le_self _ _) ha
  case sra =>
    split
    · exact Nat.lt_of_le_of_lt (by rw [Nat.shiftRight_eq_div_pow]; exact Nat.div_le_self _ _) ha
    · exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide)
  case ltu | lt => split <;> decide

theorem val_lt {s : State} (h : s.Words) {e : Exp} {t : Nat} (fits : e.fits t = true) : e.val s < size := by
  induction e generalizing t with
  | num n => simp only [Exp.fits, Bool.and_eq_true, decide_eq_true_eq] at fits; exact fits.2
  | var x => exact h.1 x
  | «at» a => exact h.2 _
  | op o a b ha hb =>
    simp only [Exp.fits, Bool.and_eq_true] at fits
    exact eval_lt o (ha fits.1.2) (hb fits.2)

theorem write_lt {f : Nat → Nat} (h : ∀ x, f x < size) {i v : Nat} (hv : v < size) (x : Nat) : write f i v x < size := by
  unfold write; split
  · exact hv
  · exact h x

/-- All variables and the memory of a program for the compiler stay words. -/
theorem wp_words {p : Stmt} (small : p.small = true) {Q : State → Prop} {s : State} (h : s.Words) (w : wp p Q s) :
    wp p (fun t => Q t ∧ t.Words) s := by
  induction p generalizing Q s with
  | skip => exact ⟨w, h⟩
  | set x e =>
    simp only [Stmt.small, Bool.and_eq_true] at small
    exact ⟨w.1, w.2, write_lt h.1 (val_lt h small.2), h.2⟩
  | store a e =>
    simp only [Stmt.small, Bool.and_eq_true] at small
    exact ⟨w.1, w.2.1, w.2.2.1, w.2.2.2, h.1, write_lt h.2 (val_lt h small.2)⟩
  | seq p q hp hq =>
    simp only [Stmt.small, Bool.and_eq_true] at small
    exact wp_mono (p := p) (fun t ⟨w, h⟩ => hq small.2 h w) s (hp small.1 h w)
  | ite c p q hp hq =>
    simp only [Stmt.small, Bool.and_eq_true] at small
    exact ⟨w.1, fun e => hp small.1.2 h (w.2.1 e), fun e => hq small.2 h (w.2.2 e)⟩
  | loop c p hp =>
    simp only [Stmt.small, Bool.and_eq_true] at small
    obtain ⟨n, w⟩ := w
    refine ⟨n, ?_⟩
    induction n generalizing s with
    | zero => exact ⟨w.1, w.2.1, w.2.2, h⟩
    | succ n ih => exact ⟨w.1, w.2.1, wp_mono (p := p) (fun t ⟨w, h⟩ => ih h w) s (hp small.2 h w.2.2)⟩
  | check c => exact ⟨w.1, fun e => ⟨w.2 e, h⟩⟩

private theorem inside_done {low bound f : Nat} {p : Stmt} {s t : State} :
    ∀ {as : List Exp}, run f (inside low bound as p) s = .done t → run f p s = .done t
  | [], h => h
  | a :: as, h => by
    rw [inside, List.foldr_cons] at h
    split at h
    · exact inside_done h
    · rw [run, run] at h
      split at h
      · rename_i eq
        split at eq
        · split at eq
          · cases eq
          · injection eq with eq; rw [← eq] at h; exact inside_done h
        · cases eq
      · rename_i no; exact absurd h (no t)

private theorem pay_done {f : Nat} {s t : State} (h : run f pay s = .done t) : Same t s := by
  have less {x : Nat} (hx : x = 20 ∨ x = 21) {u v : State} (same : Same u s) (h : run f (.set x (.op .sub (.var x) (.num 1))) u = .done v) :
      Same v s := by
    rw [run] at h
    split at h <;> cases h
    exact ⟨fun y a b => (if_neg (by omega)).trans (same.1 y a b), same.2⟩
  rw [pay, run] at h
  split at h
  · rename_i u e
    refine less (.inr rfl) ?_ h
    rw [run] at e
    split at e
    · split at e
      · rw [run] at e
        split at e
        · rename_i v e'
          rw [run] at e'
          split at e'
          · split at e' <;> cases e'
            exact less (.inl rfl) ⟨fun _ _ _ => rfl, rfl, rfl⟩ e
          · cases e'
        · rename_i no; exact absurd e (no _)
      · rw [run] at e; cases e; exact ⟨fun _ _ _ => rfl, rfl, rfl⟩
    · cases e
  · rename_i no; exact absurd h (no t)

/-- **If a program with checks ends, then `wlp` was right about it.** -/
theorem safe_wlp {low : Nat} {p : Stmt} (small : p.small = true) (h20 : p.avoids 20 = true) (h21 : p.avoids 21 = true) :
    ∀ {f : Nat} {s s' t : State} {Q : State → Prop}, s'.Words → Same s s' → wlp p Q s' →
      run f (p.safe low) s = .done t → ∃ t', t'.Words ∧ t'.room = s'.room ∧ Same t t' ∧ Q t' := by
  induction p with
  | skip => intro f s s' t Q ws same h e; rw [Stmt.safe, run] at e; cases e; exact ⟨s', ws, rfl, same, h⟩
  | set x v =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids, Bool.and_eq_true] at small h20 h21
    have e := inside_done (show run f (inside low 22 v.reads (.set x v)) s = .done t from e)
    rw [run] at e
    split at e <;> cases e
    refine ⟨{ s' with var := write s'.var x (v.val s') }, ⟨write_lt ws.1 (val_lt ws small.2), ws.2⟩, rfl, ⟨fun y hy hy' => ?_, same.2⟩, h⟩
    simp only [write, same.val ⟨h20.2, h21.2⟩]
    split
    · rfl
    · exact same.1 y hy hy'
  | store a v =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids, Bool.and_eq_true] at small h20 h21
    have e := inside_done (show run f (inside low 22 (a.reads ++ (v.reads ++ [a])) (.store a v)) s = .done t from e)
    rw [run] at e
    split at e <;> cases e
    rename_i ok
    rw [same.val ⟨h20.1, h21.1⟩, same.2.2] at ok
    refine ⟨{ s' with mem := write s'.mem (a.val s') (v.val s') }, ⟨ws.1, write_lt ws.2 (val_lt ws small.2)⟩, rfl,
      ⟨same.1, ?_, same.2.2⟩, h ok.2.2⟩
    simp only [same.val ⟨h20.1, h21.1⟩, same.val ⟨h20.2, h21.2⟩, same.2.1]
  | seq p q hp hq =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids, Bool.and_eq_true] at small h20 h21
    rw [Stmt.safe, run] at e
    split at e
    · rename_i u eq
      obtain ⟨u', wu, ru, su, hu⟩ := hp small.1 h20.1 h21.1 ws same h eq
      obtain ⟨t', wt, rt, rest⟩ := hq small.2 h20.2 h21.2 wu su hu e
      exact ⟨t', wt, rt.trans ru, rest⟩
    · rename_i no; exact absurd e (no t)
  | ite c p q hp hq =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids, Bool.and_eq_true] at small h20 h21
    have e := inside_done (show run f (inside low 22 c.reads (.ite c (p.safe low) (q.safe low))) s = .done t from e)
    rw [run, same.val ⟨h20.1.1, h21.1.1⟩] at e
    split at e
    · split at e
      · exact hq small.2 h20.2 h21.2 ws same (h.2 ‹_›) e
      · exact hp small.1.2 h20.1.2 h21.1.2 ws same (h.1 ‹_›) e
    · cases e
  | loop c p hp =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids, Bool.and_eq_true] at small h20 h21
    have free : c.avoids 20 = true ∧ c.avoids 21 = true := ⟨h20.1, h21.1⟩
    obtain ⟨I, first, each⟩ := h
    rw [Stmt.safe, run] at e
    split at e
    · rename_i u eq
      replace eq := inside_done eq
      rw [run] at eq
      injection eq with eq
      subst eq
      obtain ⟨room, hr⟩ : ∃ room, s'.room = room := ⟨_, rfl⟩
      rw [hr] at each ⊢
      -- the turns of the loop
      induction f generalizing s s' with
      | zero =>
        rw [run.eq_def] at e
        simp only [same.val free] at e
        split at e
        · split at e <;> cases e
          exact ⟨s', ws, hr, same, (each s' ws hr first).2 ‹_›⟩
        · cases e
      | succ f ih =>
        rw [run.eq_def] at e
        simp only [same.val free] at e
        split at e
        · split at e
          · cases e; exact ⟨s', ws, hr, same, (each s' ws hr first).2 ‹_›⟩
          · split at e
            · rename_i nz _ u eq
              rw [run] at eq
              split at eq
              · rename_i u₁ paid
                rw [run] at eq
                split at eq
                · rename_i u₃ eq₃
                  have eq := inside_done eq
                  rw [run] at eq
                  injection eq with eq
                  subst eq
                  have less := pay_done paid
                  obtain ⟨v, wv, rv, sv, hv⟩ := hp small.2 h20.2 h21.2 ws ⟨fun y a b => (less.1 y a b).trans (same.1 y a b), less.2.1.trans same.2.1,
                    less.2.2.trans same.2.2⟩ ((each s' ws hr first).1 nz) eq₃
                  exact ih wv sv hv e (rv.trans hr)
                · rename_i no; exact absurd eq (no _)
              · rename_i no; exact absurd eq (no _)
            · rename_i no; exact absurd e (no t)
        · cases e
    · rename_i no; exact absurd e (no t)
  | check c =>
    intro f s s' t Q ws same h e
    simp only [Stmt.small, Stmt.avoids] at small h20 h21
    have e := inside_done (show run f (inside low 22 c.reads (.check c)) s = .done t from e)
    rw [run, same.val ⟨h20, h21⟩] at e
    split at e
    · split at e <;> cases e
      exact ⟨s', ws, rfl, same, h ‹_›⟩
    · cases e

private theorem sandbox_done {p : Stmt} {low turns total f : Nat} {memory : List Nat} {t : State}
    (h : run f (p.sandbox low turns total) (begin memory) = .done t) : run f (p.safe low) (ready memory turns total) = .done t := by
  have set {x : Nat} {e : Exp} {q : Stmt} {s : State} (h : run f (.seq (.set x e) q) s = .done t) :
      run f q { s with var := write s.var x (e.val s) } = .done t := by
    rw [run, run] at h
    split at h
    · rename_i e'
      split at e' <;> cases e'
      exact h
    · rename_i no; exact absurd h (no t)
  exact set (set (set h))

theorem ready_words {memory : List Nat} (words : ∀ w ∈ memory, w < size) (turns total : Nat) : (ready memory turns total).Words := by
  have word (a : Nat) : memory.getD a 0 < size := by
    rw [List.getD_eq_getElem?_getD]
    cases eq : memory[a]? with
    | none => decide
    | some w => exact words w (List.mem_of_getElem? eq)
  exact ⟨write_lt (write_lt (write_lt (fun _ => by decide) (word _)) (word _)) (word _), word⟩

/-- **Every answer of a program with checks has been checked.** -/
theorem sandbox_answer {p : Stmt} {low turns total : Nat} (small : p.small = true) (free : p.apart = true) {memory : List Nat}
    (words : ∀ w ∈ memory, w < size) {Q : State → Prop}
    (h : ∀ v, (State.Words ⟨v, fun a => memory.getD a 0, memory.length⟩) → wlp p Q ⟨v, fun a => memory.getD a 0, memory.length⟩)
    {l : Nat} (e : (p.sandbox low turns total).answer turns memory = some l) : ∃ t, Q t ∧ t.var 15 = l := by
  simp only [Stmt.apart, Bool.and_eq_true] at free
  unfold Stmt.answer at e
  split at e
  · rename_i t eq
    injection e with e
    have ws := ready_words words turns total
    obtain ⟨t', _, _, same, hQ⟩ := safe_wlp small free.1 free.2 ws ⟨fun _ _ _ => rfl, rfl, rfl⟩ (h _ ws) (sandbox_done eq)
    exact ⟨t', hQ, (same.1 15 (by decide) (by decide)).symm.trans e⟩
  · cases e

/-! ## Going through a program -/

open Notation
open Checker (minus minus_eq add_val sub_val xor_val or_val ltu_val var_val at_val num_val holds holds_not fails)

theorem skip_wlp (Q : State → Prop) (s : State) : wlp .skip Q s = Q s := rfl
theorem set_wlp (x : Nat) (e : Exp) (Q : State → Prop) (s : State) :
    wlp (.set x e) Q s = Q ⟨write s.var x (e.val s), s.mem, s.room⟩ := rfl
theorem store_wlp (a e : Exp) (Q : State → Prop) (s : State) :
    wlp (.store a e) Q s = (a.val s < s.room → Q ⟨s.var, write s.mem (a.val s) (e.val s), s.room⟩) := rfl
theorem seq_wlp (p q : Stmt) (Q : State → Prop) (s : State) : wlp (.seq p q) Q s = wlp p (wlp q Q) s := rfl
theorem ite_wlp (c : Exp) (p q : Stmt) (Q : State → Prop) (s : State) :
    wlp (.ite c p q) Q s = ((c.val s ≠ 0 → wlp p Q s) ∧ (c.val s = 0 → wlp q Q s)) := rfl
theorem check_wlp (c : Exp) (Q : State → Prop) (s : State) : wlp (.check c) Q s = (c.val s ≠ 0 → Q s) := rfl
theorem num_val' (s : State) (n : Nat) : (Exp.num n).val s = n := rfl

/-- Replace `wlp` of a program by what it means, up to the first loop, with the given facts. -/
macro "follow" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" place:(Lean.Parser.Tactic.location)? : tactic => `(tactic|
  simp -implicitDefEqProofs (disch := omega) only [skip_wlp, set_wlp, store_wlp, seq_wlp, ite_wlp, check_wlp, assign, write, add_val,
    sub_val, xor_val, or_val, ltu_val, var_val, at_val, num_val, num_val', minus_eq, Nat.mod_eq_of_lt, holds, holds_not, fails,
    ite_true, ite_false, reduceIte, Nat.reduceEqDiff, $hs,*] $[$place]?)

theorem xor_lt {a b : Nat} : a ^^^ b < 1 ↔ a = b := by
  rw [Nat.lt_one_iff]
  constructor
  · intro h
    have : a ^^^ (a ^^^ b) = a := by rw [h, Nat.xor_zero]
    rwa [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, eq_comm] at this
  · rintro rfl; exact Nat.xor_self a

end DecoderProof.IR
