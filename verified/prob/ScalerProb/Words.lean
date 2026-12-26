import ScalerProb.Law
import ScalerProb.Alias

/-!
# Random words

A kernel reads the words of its generator one after the other, and how many it reads may depend on the
words themselves. `Reader` describes such a computation as a tree. If the words are independent and
uniform, reading a word is the same as drawing a uniformly random one (`uniformWords_run`).
-/

namespace ScalerProb

open Finset
open scoped ENNReal NNReal

variable {α β : Type*}

/-- A computation that reads words one at a time. -/
inductive Reader (α : Type*)
  | done (a : α)
  | read (next : UInt64 → Reader α)

namespace Reader

/-- Run on the words `w 0, w 1, …`: the result, and how many words were read. -/
def run : Reader α → (ℕ → UInt64) → α × ℕ
  | done a, _ => (a, 0)
  | read next, w => (((next (w 0)).run fun i => w (i + 1)).1, ((next (w 0)).run fun i => w (i + 1)).2 + 1)

/-- The law of the result if every word is drawn uniformly at random. -/
noncomputable def law : Reader α → PMF α
  | done a => PMF.pure a
  | read next => (PMF.uniformOfFintype UInt64).bind fun r => (next r).law

/-- The largest number of words read. -/
def depth : Reader α → ℕ
  | done _ => 0
  | read next => univ.sup (fun r => (next r).depth) + 1

/-- First `p`, then `f` with the result of `p`. -/
def bind : Reader α → (α → Reader β) → Reader β
  | done a, f => f a
  | read next, f => read fun r => (next r).bind f

/-- `f` reads on where `p` stopped. -/
theorem run_bind (p : Reader α) (f : α → Reader β) (w : ℕ → UInt64) :
    (p.bind f).run w = (((f (p.run w).1).run fun i => w ((p.run w).2 + i)).1,
      (p.run w).2 + ((f (p.run w).1).run fun i => w ((p.run w).2 + i)).2) := by
  induction p generalizing w with
  | done a => simp [bind, run]
  | read next ih =>
    have h : ∀ n, (fun i => w (n + i + 1)) = fun i => w (n + 1 + i) := fun n =>
      funext fun i => by rw [Nat.add_right_comm]
    simp only [bind, run, ih, h]
    rw [Nat.add_right_comm]

theorem law_bind (p : Reader α) (f : α → Reader β) : (p.bind f).law = p.law.bind fun a => (f a).law := by
  induction p with
  | done a => simp [bind, law]
  | read next ih => simp only [bind, law, PMF.bind_bind, ih]

/-- Apply `f` to the result. -/
def map (f : α → β) (p : Reader α) : Reader β := p.bind fun a => .done (f a)

theorem run_map (f : α → β) (p : Reader α) (w : ℕ → UInt64) : (p.map f).run w = (f (p.run w).1, (p.run w).2) := by
  simp [map, run_bind, run]

theorem law_map (f : α → β) (p : Reader α) : (p.map f).law = p.law.map f := law_bind p _

theorem depth_map (f : α → β) (p : Reader α) : (p.map f).depth = p.depth := by
  induction p with
  | done a => rfl
  | read next ih => simp only [map, bind, depth] at ih ⊢; simp only [ih]

/-- Read `n` words and apply `f` to each. -/
def list (f : UInt64 → α) : ℕ → Reader (List α)
  | 0 => .done []
  | n + 1 => .read fun r => (list f n).map (f r :: ·)

theorem run_list (f : UInt64 → α) (n : ℕ) (w : ℕ → UInt64) :
    (list f n).run w = ((List.range n).map fun i => f (w i), n) := by
  induction n generalizing w with
  | zero => rfl
  | succ n ih => simp [list, run, run_map, ih, List.range_succ_eq_map, Function.comp_def]

theorem law_list (f : UInt64 → α) (n : ℕ) :
    (list f n).law = draws ((PMF.uniformOfFintype UInt64).map f) n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [list, law, law_map, ih, draws, PMF.bind_map, Function.comp_def]

/-- Read a list of `n` words for every `n` in `ns`, one after the other. -/
def lists (f : UInt64 → α) : List ℕ → Reader (List (List α))
  | [] => .done []
  | n :: ns => (list f n).bind fun l => (lists f ns).map (l :: ·)

/-- The list number `i` begins where the lists before it end. -/
theorem run_lists (f : UInt64 → α) (ns : List ℕ) (w : ℕ → UInt64) :
    (lists f ns).run w = ((List.range ns.length).map fun i => (List.range (ns.getD i 0)).map fun k =>
      f (w ((ns.take i).sum + k)), ns.sum) := by
  induction ns generalizing w with
  | nil => rfl
  | cons n ns ih =>
    simp [lists, run_bind, run_map, run_list, ih, List.range_succ_eq_map, Function.comp_def, Nat.add_assoc]

theorem law_lists (f : UInt64 → α) (r : PMF ℕ) (n : ℕ) :
    ((draws r n).bind fun ns => (lists f ns).law) = draws (r.bind (draws ((PMF.uniformOfFintype UInt64).map f))) n := by
  induction n with
  | zero => simp [draws, lists, law]
  | succ n ih =>
    simp only [draws, PMF.bind_bind, PMF.bind_map, Function.comp_def, lists, law_bind, law_map, law_list, ← ih,
      PMF.map_bind]
    congr 1
    funext a
    exact PMF.bind_comm _ _ _

/-- Lists of prescribed lengths `ns 0, ns 1, …` are independent draws. -/
theorem law_lists_ofFn (f : UInt64 → α) (F : List α → β) {n : ℕ} (ns : Fin n → ℕ) :
    (lists f (List.ofFn ns)).law.map (fun ls (i : Fin n) => F (ls.getD i [])) =
      indep fun i => (draws ((PMF.uniformOfFintype UInt64).map f) (ns i)).map F := by
  induction n with
  | zero =>
    ext x
    rw [List.ofFn_zero, lists, law, PMF.pure_map, PMF.pure_apply, if_pos (Subsingleton.elim _ _)]
    simp [indep_apply]
  | succ n ih =>
    rw [indep_succ, List.ofFn_succ, lists, law_bind, law_list, PMF.map_bind, PMF.bind_map]
    congr 1
    funext l
    rw [Function.comp_apply, ← ih, law_map, PMF.map_comp, PMF.map_comp]
    congr 1
    funext ls i
    refine Fin.cases ?_ (fun i => ?_) i <;> simp

/-- Only the first `depth` words matter. -/
theorem run_congr (p : Reader α) {v w : ℕ → UInt64} (h : ∀ i < p.depth, v i = w i) : p.run v = p.run w := by
  induction p generalizing v w with
  | done a => rfl
  | read next ih =>
    have hr : (next (w 0)).depth ≤ univ.sup fun r => (next r).depth := le_sup (f := fun r => (next r).depth) (mem_univ _)
    simp only [depth] at h
    simp only [run, h 0 (Nat.succ_pos _), ih (w 0) fun i hi => h (i + 1) (by omega)]

theorem depth_list (f : UInt64 → α) (n : ℕ) : (list f n).depth = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [list, depth, depth_map, ih]
    rw [sup_const univ_nonempty]

end Reader

/-- The law of `M` independent uniform words. -/
noncomputable def uniformWords (M : ℕ) : PMF (Fin M → UInt64) := indep fun _ => PMF.uniformOfFintype UInt64

/-- In other words, all `2^(64 M)` sequences of words are equally likely. -/
theorem uniformWords_eq (M : ℕ) : uniformWords M = PMF.uniformOfFintype (Fin M → UInt64) := by
  ext w
  simp only [uniformWords, indep_apply, PMF.uniformOfFintype_apply, prod_const, card_univ, Fintype.card_fun,
    Fintype.card_fin, Nat.cast_pow, ENNReal.inv_pow]

/-- Continue a finite sequence of words by zeros, to pass it to a function that reads finitely many
words of an infinite sequence. -/
def extend {M : ℕ} (w : Fin M → UInt64) (i : ℕ) : UInt64 := if h : i < M then w ⟨i, h⟩ else 0

theorem extend_push_zero {M : ℕ} (r : UInt64) (w : Fin M → UInt64) : extend (push r w) 0 = r := by
  simp [extend, push]

theorem extend_push_succ {M : ℕ} (r : UInt64) (w : Fin M → UInt64) :
    (fun i => extend (push r w) (i + 1)) = extend w := by
  funext i
  by_cases h : i < M
  · simp only [extend, h, dif_pos, Nat.succ_lt_succ_iff.2 h]
    exact push_succ r w ⟨i, h⟩
  · simp [extend, h]

/-- **Random words.** If the words are independent and uniform, then a computation that reads them one
after the other gives every result with the probability that it would have if each word were freshly
drawn at the moment of reading, however many words it reads (at most `M`). -/
theorem uniformWords_run (p : Reader α) (M : ℕ) (h : p.depth ≤ M) :
    (uniformWords M).map (fun w => (p.run (extend w)).1) = p.law := by
  induction p generalizing M with
  | done a => exact PMF.map_const _ _
  | read next ih =>
    simp only [Reader.depth] at h
    obtain ⟨M, rfl⟩ : ∃ M', M = M' + 1 := ⟨M - 1, by omega⟩
    rw [uniformWords, indep_succ, PMF.map_bind, Reader.law]
    congr 1
    funext r
    have hr : (next r).depth ≤ univ.sup fun r => (next r).depth := le_sup (f := fun r => (next r).depth) (mem_univ r)
    rw [PMF.map_comp, ← ih r M (by omega)]
    congr 1
    funext w
    simp only [Function.comp_apply, Reader.run, extend_push_zero, extend_push_succ]

end ScalerProb
