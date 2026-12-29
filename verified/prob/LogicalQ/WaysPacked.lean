import LogicalQ.WaysRule
/-!
# The table, the groups and the pairs, packed in numbers

A file with a list of many numbers takes Lean long to read.  So the numbers are the digits of a large one, and the kernel takes it apart, by halves.  Nothing has to be proved about this page:
the checks are about its results, whatever they are.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open LogicalQ.Layers.Far (forceB forceB_eq)

/-- `f x`, for the kernel: it computes the number `x` before it goes on. -/
def force {α : Type} (x : ℕ) (f : ℕ → α) : α := Nat.casesOn x (f 0) fun n => f (Nat.succ n)
/-- The low half of `2^(k + 1)` digits with `w` bits, and the high half. -/
def halves {α : Type} (w k N : ℕ) (f : ℕ → ℕ → α) : α := force (Nat.mul w (Nat.pow 2 k)) fun s => force (Nat.mod N (Nat.pow 2 s)) fun a => force (Nat.shiftRight N s) fun b => f a b
/-- Goes through the digits that are not 0, from the last one to the first. -/
def digits {α : Type} (w : ℕ) (leaf : ℕ → α → α) (k : ℕ) : ℕ → α → α :=
  Nat.rec (fun N acc => Bool.rec (leaf N acc) acc (Nat.beq N 0)) (fun k ih N acc => Bool.rec (halves w k N fun a b => ih a (ih b acc)) acc (Nat.beq N 0)) k

/-- A digit has `v·256 + m`: an error that flips `v`, with the share `m`. -/
def tableOf (w k : ℕ) : ℕ → ℕ → Table :=
  Nat.rec (fun _ N => .one N) (fun k ih lo N => halves w k N fun a b => force (Nat.add lo (Nat.pow 2 k)) fun mid => .two mid (ih lo a) (ih mid b)) k

section
variable (t : Table)

/-- A way from its three numbers: `e` with the shares of the table. -/
noncomputable def withShares (e : ℕ) : ℕ := Nat.add e (Nat.add (Nat.shiftLeft (Nat.mod (t.look (first e)) 256) 36)
  (Nat.add (Nat.shiftLeft (Nat.mod (t.look (second e)) 256) 44) (Nat.shiftLeft (Nat.mod (t.look (third e)) 256) 52)))
/-- A digit has three numbers with 12 bits, and then what comes after the way: 0 one of the same class, 1 another class, 2 another group. -/
noncomputable def putWay (x : ℕ) (gs : List (List (List ℕ))) : List (List (List ℕ)) := force (withShares t (Nat.mod x 68719476736)) fun e =>
  Nat.rec (List.rec [] (fun g rest _ => List.rec [] (fun c g _ => ((e :: c) :: g) :: rest) g) gs) (fun y _ => Nat.rec (List.rec [] (fun g rest _ => ([e] :: g) :: rest) gs) (fun _ _ => [[e]] :: gs) y)
    (Nat.shiftRight x 36)
noncomputable def groupsOf (k N : ℕ) : List (List (List ℕ)) := digits 38 (putWay t) k N []

/-- A digit has three numbers with 12 bits, each one more than that of an error, and the share of this place. -/
def putSite (x : ℕ) (l : List Site) : List Site := force (Nat.mod x 4096) fun a => force (Nat.mod (Nat.shiftRight x 12) 4096) fun b => force (Nat.mod (Nat.shiftRight x 24) 4096) fun c =>
  Bool.rec (⟨[valueAt t (Nat.pred a), valueAt t (Nat.pred b), valueAt t (Nat.pred c)], Nat.shiftRight x 36, [Nat.pred a, Nat.pred b, Nat.pred c]⟩ :: l)
    (⟨[valueAt t (Nat.pred a)], Nat.shiftRight x 36, [Nat.pred a]⟩ :: l) (Nat.beq b 0)
/-- Blocks of 64 places. -/
def sitesOf (k N : ℕ) : List (List Site) := digits 2816 (fun x l => digits 44 (putSite t) 6 x [] :: l) k N []

/-- A pair with the shares of the table. -/
noncomputable def keyWith (x : ℕ) : ℕ := force (Nat.mod x 16777216) fun x => Nat.add x (Nat.add (Nat.shiftLeft (Nat.mod (t.look (first x)) 256) 24) (Nat.shiftLeft (Nat.mod (t.look (second x)) 256) 32))
/-- A digit has the two numbers of a pair with 12 bits, and then the numbers of its thirds, each one more than that of the error. -/
noncomputable def pairsOf (w k : ℕ) : ℕ → Pairs :=
  Nat.rec (fun N => .one (keyWith t N) (digits 12 (fun x l => force (Nat.pred x) (fun x => Nat.add x (Nat.shiftLeft (Nat.mod (t.look x) 256) 12)) :: l) 4 (Nat.shiftRight N 24) []))
    (fun k ih N => halves w k N fun a b => .two (keyWith t b) (ih a) (ih b)) k
end

/-- All groups of some lists: how often the parts of two ways share one place. -/
noncomputable def tallyOk (gs : List (List (List (List ℕ)))) (most : ℕ) : Bool :=
  Bool.and (Nat.blt (sumOf (sumOf (sumOf (sumOf tallySum))) gs) (Nat.pow 2 40)) (forceB (sumOf (sumOf (sumOf (sumOf tallyOf))) gs) fun R => lanesUnder R most 256)

theorem sum_flatten3 (f : ℕ → ℕ) : ∀ gs : List (List (List (List ℕ))), sumOf (sumOf (sumOf (sumOf f))) gs = (gs.flatten.flatten.flatten.map f).sum := fun gs => by
  have s {α : Type} (g : α → ℕ) : sumOf g = fun l => (l.map g).sum := funext (sumOf_eq g)
  simp only [s, List.map_flatten, List.sum_flatten, List.map_map, Function.comp_def]
theorem tallyOk_right {gs : List (List (List (List ℕ)))} {most : ℕ} (h : tallyOk gs most = true) :
    (gs.flatten.flatten.flatten.map tallySum).sum < 2 ^ 40 ∧ lanesUnder (gs.flatten.flatten.flatten.map tallyOf).sum most 256 = true := by
  rw [tallyOk, Bool.and_eq_true, forceB_eq, sum_flatten3, sum_flatten3] at h
  exact ⟨by simpa [Nat.blt_eq] using h.1, h.2⟩

/-- So many groups, and so many ways. -/
noncomputable def countOk (gs : List (List (List (List ℕ)))) (count ways : ℕ) : Bool :=
  Bool.and (Nat.beq (sumOf (sumOf fun _ => 1) gs) count) (Nat.beq (sumOf (sumOf (sumOf (sumOf fun _ => 1))) gs) ways)
theorem countOk_right {gs : List (List (List (List ℕ)))} {count ways : ℕ} (h : countOk gs count ways = true) : gs.flatten.length = count ∧ gs.flatten.flatten.flatten.length = ways := by
  have one : ∀ l : List ℕ, (l.map fun _ => 1).sum = l.length := fun l => by induction l <;> simp_all [add_comm]
  rw [countOk, Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq, sum_flatten3, one] at h
  refine ⟨by rw [← h.1, List.length_flatten, sumOf_eq]; exact congrArg List.sum (List.map_congr_left fun l _ => by rw [sumOf_eq]; simp), h.2⟩
end LogicalQ.Ways
