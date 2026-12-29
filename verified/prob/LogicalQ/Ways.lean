import LogicalQ.FarCount
import LogicalQ.Near
import LogicalQ.Sharing
/-!
# Ways to lose, in groups, for the kernel

A way is a set of three errors.  In a file it is one number `e`: the places `a < b < c` of the errors, and their shares.  A table has for each place what its error flips, and its share.
A group has some classes of ways: all ways of the group have one syndrome, and the ways of a class flip the same observables.  `waysOk` checks this, and that no way is there twice.
With each answer of a decoder all ways of a group but those of one class are lost: `lostOf`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Layers.Far (forceB forceB_eq)

/-! ## Numbers -/

/-- A number for each place: `256·v + m` if the error flips `v` and has `m` shares. -/
inductive Table
  | one (x : ℕ) : Table
  | two (n : ℕ) (l r : Table) : Table
compile_inductive% Table

def Table.look (t : Table) : ℕ → ℕ := Table.rec (fun x _ => x) (fun n _ _ l r p => Bool.rec (r p) (l p) (Nat.blt p n)) t

section
variable (t : Table) (n D : ℕ)

/-- What the error at a place flips. -/
def valueAt (i : ℕ) : ℕ := t.look i / 256
/-- Its share. -/
def shareAt (i : ℕ) : ℕ := t.look i % 256

def first (e : ℕ) : ℕ := e % 4096
def second (e : ℕ) : ℕ := e / 4096 % 4096
def third (e : ℕ) : ℕ := e / 16777216 % 4096
def share1 (e : ℕ) : ℕ := e / 68719476736 % 256
def share2 (e : ℕ) : ℕ := e / 17592186044416 % 256
def share3 (e : ℕ) : ℕ := e / 4503599627370496

/-- What the three errors flip together. -/
noncomputable def flipsOf (e : ℕ) : ℕ := Nat.div (Nat.xor (Nat.xor (t.look (first e)) (t.look (second e))) (t.look (third e))) 256

/-- `e` is a way, its shares are those of the table, and it flips `v`. -/
noncomputable def wayOk (v e : ℕ) : Bool := forceB (first e) fun a => forceB (second e) fun b => forceB (third e) fun c =>
  Bool.and (Bool.and (Nat.blt a b) (Bool.and (Nat.blt b c) (Nat.blt c n))) (forceB (t.look a) fun x => forceB (t.look b) fun y => forceB (t.look c) fun z =>
    Bool.and (Nat.beq (Nat.div (Nat.xor (Nat.xor x y) z) 256) v) (Bool.and (Nat.beq (Nat.mod x 256) (share1 e)) (Bool.and (Nat.beq (Nat.mod y 256) (share2 e)) (Nat.beq (Nat.mod z 256) (share3 e)))))

/-- The ways of a class. -/
noncomputable def classOk (v : ℕ) (l : List ℕ) : ℕ → Bool := List.rec (fun _ => true) (fun e _ ih last => Bool.and (Nat.blt last e) (Bool.and (wayOk t n v e) (ih e))) l

/-- The first way of a list. -/
def head (l : List ℕ) : ℕ := l.headD 0

/-- The classes of a group with the syndrome `s`. -/
noncomputable def groupOk (s : ℕ) (g : List (List ℕ)) : ℕ → Bool := List.rec (fun _ => true) (fun l _ ih last => forceB (flipsOf t (head l)) fun v =>
  Bool.and (Nat.beq (Nat.mod v (Nat.pow 2 D)) s) (Bool.and (Nat.blt last (Nat.succ (Nat.div v (Nat.pow 2 D)))) (Bool.and (classOk t n v l 0) (ih (Nat.succ (Nat.div v (Nat.pow 2 D))))))) g

/-- The syndrome of a group. -/
noncomputable def syndromeOf (g : List (List ℕ)) : ℕ := Nat.mod (flipsOf t (head (g.headD []))) (Nat.pow 2 D)

/-- Groups, each with another syndrome from `lo` to `hi`. -/
noncomputable def waysOk (hi : ℕ) (gs : List (List (List ℕ))) : ℕ → Bool := List.rec (fun lo => Nat.ble lo hi) (fun g _ ih lo => forceB (syndromeOf t D g) fun s =>
  Bool.and (Nat.ble lo s) (Bool.and (groupOk t n D s g 0) (ih (Nat.succ s)))) gs
end

/-! ## What the checks say -/

/-- The three places. -/
def wayOf (n e : ℕ) : Finset (Fin n) := univ.filter fun i => i.1 = first e ∨ i.1 = second e ∨ i.1 = third e

section
variable {t : Table} {n D : ℕ}

structure Way (t : Table) (n e : ℕ) : Prop where
  less : first e < second e
  less' : second e < third e
  low : third e < n
  one : shareAt t (first e) = share1 e
  two : shareAt t (second e) = share2 e
  three : shareAt t (third e) = share3 e

theorem wayOk_right {v e : ℕ} (h : wayOk t n v e = true) : Way t n e ∧ flipsOf t e = v := by
  simp only [wayOk, forceB_eq, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨⟨h1, h2, h3⟩, h4, h5, h6, h7⟩ := h
  exact ⟨⟨h1, h2, h3, h5, h6, h7⟩, h4⟩

theorem Way.places {e : ℕ} (w : Way t n e) : wayOf n e = {⟨first e, by have := w.less; have := w.less'; have := w.low; omega⟩, ⟨second e, by have := w.less'; have := w.low; omega⟩, ⟨third e, w.low⟩} := by
  ext i; simp [wayOf, Fin.ext_iff]

theorem Way.sum {e : ℕ} (w : Way t n e) {M : Type*} [AddCommMonoid M] (f : ℕ → M) : ∑ i ∈ wayOf n e, f i = f (first e) + (f (second e) + f (third e)) := by
  have h1 := w.less; have h2 := w.less'
  rw [w.places, sum_insert (by simp [Fin.ext_iff]; omega), sum_insert (by simp [Fin.ext_iff]; omega), sum_singleton]

theorem Way.prod {e : ℕ} (w : Way t n e) (f : ℕ → ℕ) : ∏ i ∈ wayOf n e, f i = f (first e) * (f (second e) * f (third e)) := by
  have h1 := w.less; have h2 := w.less'
  rw [w.places, prod_insert (by simp [Fin.ext_iff]; omega), prod_insert (by simp [Fin.ext_iff]; omega), prod_singleton]

theorem Way.card {e : ℕ} (w : Way t n e) : #(wayOf n e) = 3 := (card_eq_sum_ones _).trans (w.sum fun _ => 1)

/-- The number is made of its parts. -/
theorem parts (e : ℕ) : e = first e + 4096 * second e + 16777216 * third e + 68719476736 * share1 e + 17592186044416 * share2 e + 4503599627370496 * share3 e := by
  simp only [first, second, third, share1, share2, share3]; omega

theorem Way.same {e e' : ℕ} (w : Way t n e) (w' : Way t n e') (h : wayOf n e = wayOf n e') : e = e' := by
  have mem (i : ℕ) (hi : i < n) : (i = first e ∨ i = second e ∨ i = third e) ↔ (i = first e' ∨ i = second e' ∨ i = third e') := by
    have := Finset.ext_iff.1 h ⟨i, hi⟩
    simpa [wayOf] using this
  have h1 := w.less; have h2 := w.less'; have h3 := w.low
  have h1' := w'.less; have h2' := w'.less'; have h3' := w'.low
  have a1 := mem (first e) (by omega); have a2 := mem (second e) (by omega); have a3 := mem (third e) h3
  have b1 := mem (first e') (by omega); have b2 := mem (second e') (by omega); have b3 := mem (third e') h3'
  have e1 : first e = first e' := by omega
  have e2 : second e = second e' := by omega
  have e3 : third e = third e' := by omega
  rw [parts e, parts e', ← w.one, ← w.two, ← w.three, ← w'.one, ← w'.two, ← w'.three, e1, e2, e3]

theorem classOk_right {v : ℕ} : ∀ {l : List ℕ} {last : ℕ}, classOk t n v l last = true → (∀ e ∈ l, last < e ∧ Way t n e ∧ flipsOf t e = v) ∧ l.Pairwise (· < ·)
  | [], _, _ => by simp
  | e :: l, last, h => by
    have h : Bool.and (Nat.blt last e) (Bool.and (wayOk t n v e) (classOk t n v l e)) = true := h
    simp only [Bool.and_eq_true, Nat.blt_eq] at h
    obtain ⟨h1, h2, h3⟩ := h
    obtain ⟨i1, i2⟩ := classOk_right h3
    refine ⟨fun x hx => ?_, List.pairwise_cons.2 ⟨fun x hx => (i1 x hx).1, i2⟩⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨h1, wayOk_right h2⟩
    · exact ⟨h1.trans (i1 x hx).1, (i1 x hx).2⟩

/-- What the ways of a class flip. -/
noncomputable def classOf (t : Table) (D e : ℕ) : ℕ := flipsOf t e / 2 ^ D

structure Class (t : Table) (n D s : ℕ) (l : List ℕ) : Prop where
  way : ∀ e ∈ l, Way t n e
  syndrome : ∀ e ∈ l, flipsOf t e % 2 ^ D = s
  same : ∀ e ∈ l, classOf t D e = classOf t D (head l)
  once : l.Nodup

theorem groupOk_right {s : ℕ} : ∀ {g : List (List ℕ)} {last : ℕ}, groupOk t n D s g last = true →
    (∀ l ∈ g, Class t n D s l ∧ last ≤ classOf t D (head l)) ∧ g.Pairwise fun l l' => classOf t D (head l) < classOf t D (head l')
  | [], _, _ => by simp
  | l :: g, last, h => by
    have h : (forceB (flipsOf t (head l)) fun v => Bool.and (Nat.beq (v % 2 ^ D) s) (Bool.and (Nat.blt last (Nat.succ (v / 2 ^ D))) (Bool.and (classOk t n v l 0) (groupOk t n D s g (Nat.succ (v / 2 ^ D)))))) = true := h
    rw [forceB_eq] at h
    simp only [Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
    obtain ⟨h1, h2, h3, h4⟩ := h
    obtain ⟨c1, c2⟩ := classOk_right h3
    obtain ⟨i1, i2⟩ := groupOk_right h4
    have here : Class t n D s l := ⟨fun e he => (c1 e he).2.1, fun e he => by rw [(c1 e he).2.2, h1], fun e he => by rw [classOf, classOf, (c1 e he).2.2], c2.imp fun h => ne_of_lt h⟩
    refine ⟨fun x hx => ?_, List.pairwise_cons.2 ⟨fun x hx => (i1 x hx).2, i2⟩⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨here, Nat.lt_succ_iff.1 h2⟩
    · exact ⟨(i1 x hx).1, ((Nat.lt_succ_iff.1 h2).trans (Nat.le_succ _)).trans (i1 x hx).2⟩

/-- A group. -/
structure Group (t : Table) (n D : ℕ) (g : List (List ℕ)) : Prop where
  each : ∀ l ∈ g, Class t n D (syndromeOf t D g) l
  apart : g.Pairwise fun l l' => classOf t D (head l) < classOf t D (head l')

theorem waysOk_right {hi : ℕ} : ∀ {gs : List (List (List ℕ))} {lo : ℕ}, waysOk t n D hi gs lo = true →
    lo ≤ hi ∧ (∀ g ∈ gs, Group t n D g ∧ lo ≤ syndromeOf t D g ∧ syndromeOf t D g < hi) ∧ gs.Pairwise fun g g' => syndromeOf t D g < syndromeOf t D g'
  | [], lo, h => ⟨Nat.le_of_ble_eq_true h, by simp, by simp⟩
  | g :: gs, lo, h => by
    have h : (forceB (syndromeOf t D g) fun s => Bool.and (Nat.ble lo s) (Bool.and (groupOk t n D s g 0) (waysOk t n D hi gs (Nat.succ s)))) = true := h
    rw [forceB_eq] at h
    simp only [Bool.and_eq_true] at h
    obtain ⟨h1, h2, h3⟩ := h
    have h1 := Nat.le_of_ble_eq_true h1
    obtain ⟨i0, i1, i2⟩ := waysOk_right h3
    obtain ⟨c1, c2⟩ := groupOk_right h2
    refine ⟨h1.trans ((Nat.le_succ _).trans i0), fun x hx => ?_, List.pairwise_cons.2 ⟨fun x hx => (i1 x hx).2.1, i2⟩⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨⟨fun l hl => (c1 l hl).1, c2⟩, h1, i0⟩
    · exact ⟨(i1 x hx).1, h1.trans ((Nat.le_succ _).trans (i1 x hx).2.1), (i1 x hx).2.2⟩
end
end LogicalQ.Ways
