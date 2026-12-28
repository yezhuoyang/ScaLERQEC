import DecoderProof.Partial
import DecoderProof.CheckerSound

import DecoderProof.Cuts
/-!
# A program that checks a minimum-weight correction on a hypergraph

On a matching graph, cuts can always show that a lightest correction has minimum weight.  If errors flip three detectors or more
this fails for some syndromes.  A search closes the gap: it asks of one edge after the other whether the explanation contains it, and
where a branch ends, the violated detectors pay for the edges that are left.  A search of this kind exists for every syndrome,
because it can ask for all edges.

The program here takes a proposal: a weight `b`, the questions and payments of a search, and the edges of a correction.

* `take` starts with the explanations that contain an edge, and remembers those without it for later;
* `pay` ends a branch.  Each violated detector pays, no edge gets more than its weight, and all together pay what the explanations have
  to weigh;
* `back` goes to the last question whose second half is open;
* `correct` adds up the correction.

If the program does not refuse, no explanation weighs less than `b`, and the correction weighs at most `b` and the tolerance
(`steps_wlp`).  It is one program for all graphs, which are tables in its memory.
-/
namespace DecoderProof.Searched
open IR Notation
open Checker (Keeps minus minus_eq)

/-! ## The program -/

namespace At
/-! Words at fixed addresses: numbers, and where the tables are. -/
abbrev detectors : Exp := .at 0
abbrev edges : Exp := .at 1
abbrev tolerance : Exp := .at 2
/-- For each edge the address of its detectors, and for each detector the address of its edges.  A list ends where the next one starts. -/
abbrev ends : Exp := .at 3
abbrev near : Exp := .at 4
abbrev weight : Exp := .at 5
abbrev flips : Exp := .at 6
/-- What an edge may get: its weight, or `big` for an edge that has been asked for. -/
abbrev limit : Exp := .at 7
/-- What is left of the limit. -/
abbrev room : Exp := .at 8
abbrev fired : Exp := .at 9
abbrev stack : Exp := .at 10
abbrev proposal : Exp := .at 11
/-! The words 12 and 13 are the number of turns that all loops may take together, the low one first, and the word 14 is the size of the memory. -/
end At

namespace Var
abbrev i : Exp := .var 0
abbrev w : Exp := .var 1
abbrev k : Exp := .var 2
abbrev z : Exp := .var 3
abbrev d : Exp := .var 4
abbrev e : Exp := .var 5
abbrev r : Exp := .var 6
abbrev y : Exp := .var 7
abbrev x : Exp := .var 8
abbrev j : Exp := .var 9
/-- Where the program reads the proposal. -/
abbrev q : Exp := .var 10
/-- What the explanations in this branch have to weigh. -/
abbrev b : Exp := .var 11
/-- The end of the stack.  Each question on it has three words: its edge, `b`, and whether its first half is still going on. -/
abbrev top : Exp := .var 12
abbrev go : Exp := .var 13
abbrev total : Exp := .var 14
abbrev obs : Exp := .var 15
end Var
open Var

/-- Turn the detectors of the edge `i`. -/
def turn : Stmt :=
  k ::= .at (At.ends + i) ;; z ::= .at (At.ends + i + 1) ;;
  .loop (k <' z) (d ::= At.fired + .at k ;; .at d ::= .at d ^^^ 1 ;; k ::= k + 1)

/-- The edge `i` can get no payments that matter, or it is as at the start. -/
def limitTo (v : Exp) : Stmt := .at (At.limit + i) ::= v ;; .at (At.room + i) ::= v

/-- No edge weighs so much. -/
def big : Nat := 4294967295

/-- Ask for the edge `i`, which must not have been asked for. -/
def take : Stmt :=
  .check (i <' At.edges) ;; w ::= .at (At.weight + i) ;; .check ((.at (At.limit + i) ^^^ w) <' 1) ;; limitTo (.num big) ;;
  .at top ::= i ;; .at (top + 1) ::= b ;; .at (top + 2) ::= 1 ;; top ::= top + 3 ;;
  .ite (b <' w) (b ::= 0) (b ::= b - w) ;; turn

/-- The detector `d` pays `y`. -/
def pay : Stmt :=
  k ::= .at (At.near + d) ;; z ::= .at (At.near + d + 1) ;;
  .loop (k <' z) (e ::= At.room + .at k ;; r ::= .at e ;; .check ((r <' y) ^^^ 1) ;; .at e ::= r - y ;; k ::= k + 1)

/-- The edges at the detector `d` get their limits again. -/
def restore : Stmt :=
  k ::= .at (At.near + d) ;; z ::= .at (At.near + d + 1) ;;
  .loop (k <' z) (e ::= .at k ;; .at (At.room + e) ::= .at (At.limit + e) ;; k ::= k + 1)

/-- The end of a branch: the violated detectors pay `b` together. -/
def close : Stmt :=
  x ::= .at q ;; q ::= q + 1 ;; j ::= q ;;
  .loop x (
    d ::= .at q ;; y ::= .at (q + 1) ;; q ::= q + 2 ;; .check (d <' At.detectors) ;; .check (.at (At.fired + d)) ;;
    .ite (b <' y) (b ::= 0) (b ::= b - y) ;; pay ;; x ::= x - 1) ;;
  .check (b <' 1) ;;
  .loop (j <' q) (d ::= .at j ;; j ::= j + 2 ;; .check (d <' At.detectors) ;; restore)

/-- Go on with the last question whose second half is open, or stop. -/
def back : Stmt :=
  x ::= 1 ;; .loop x (
    .ite (top ^^^ At.stack) (
      i ::= .at (top - 3) ;;
      .ite (.at (top - 1)) (.at (top - 1) ::= 0 ;; b ::= .at (top - 2) ;; turn ;; x ::= 0)
        (w ::= .at (At.weight + i) ;; limitTo w ;; top ::= top - 3))
      (x ::= 0 ;; go ::= 0))

/-- No explanation weighs less than `b`. -/
def search : Stmt :=
  top ::= At.stack ;; go ::= 1 ;; .loop go (i ::= .at q ;; q ::= q + 1 ;; .ite i (i ::= i - 1 ;; take) (close ;; back))

/-- The correction explains the syndrome, and it weighs at most `total`. -/
def correct : Stmt :=
  obs ::= 0 ;; x ::= .at q ;; q ::= q + 1 ;;
  .loop x (
    i ::= .at q ;; q ::= q + 1 ;; .check (i <' At.edges) ;; w ::= .at (At.weight + i) ;; .check ((total <' w) ^^^ 1) ;;
    total ::= total - w ;; obs ::= obs ^^^ .at (At.flips + i) ;; turn ;; x ::= x - 1) ;;
  y ::= 0 ;; each x At.detectors (y ::= y ||| .at (At.fired + (x - 1))) ;; .check (y <' 1)

/-- The program without the checks of addresses and turns. -/
def steps : Stmt :=
  q ::= At.proposal ;; b ::= .at q ;; q ::= q + 1 ;; total ::= b + At.tolerance ;; .check ((total <' b) ^^^ 1) ;; search ;; correct

/-- **The program.**  The answer is in the variable `obs`. -/
def program : Stmt := steps.sandbox 15 12 14


/-! ## Searches -/

/-- No explanation of `c` without the edges `out` weighs less than `b`. -/
def Claim (G : Graph) (out : List Nat) (c b : Nat) : Prop :=
  ∀ y : Choice, (∀ i ∈ out, y i = false) → G.syndrome y = c → b ≤ G.weight y

/-- A question on the stack.  In its first half, the search looks at the explanations with this edge. -/
structure Question where
  edge : Nat
  first : Bool
  least : Nat

abbrev asked (l : List Question) : List Nat := l.map (·.edge)

/-- What has been shown so far, in a branch with the syndrome `c` and the bound `b`. -/
def Open (G : Graph) (s B : Nat) : List Question → Nat → Nat → Prop
  | [], c, b => c = s ∧ b = B
  | q :: l, c, b => ∃ g, G[q.edge]? = some g ∧ if q.first then Open G s B l (c ^^^ g.dets) q.least ∧ b = q.least - g.w
      else Open G s B l c q.least ∧ b = q.least ∧
        ∀ y : Choice, (∀ i ∈ asked l, y i = false) → y q.edge = true → G.syndrome y = c → q.least ≤ G.weight y

/-- The choice without the edge `i`. -/
private def off (y : Choice) (i : Nat) : Choice := fun j => y j && j != i

private theorem off_sums {G : Graph} {i : Nat} {g : Edge} {y : Choice} (h : G[i]? = some g) (on : y i = true) :
    G.syndrome (off y i) = G.syndrome y ^^^ g.dets ∧ G.weight (off y i) + g.w = G.weight y := by
  induction G generalizing i y with
  | nil => simp at h
  | cons k G ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      have rest : (fun j => off y 0 (j + 1)) = fun j => y (j + 1) := by funext j; simp [off]
      have first : off y 0 0 = false := by simp [off]
      simp only [Graph.syndrome, Graph.weight, first, rest, on, if_true, Bool.false_eq_true, if_false]
      refine ⟨?_, by omega⟩
      rw [Nat.zero_xor, Nat.xor_comm k.dets, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    | succ i =>
      have rest : (fun j => off y (i + 1) (j + 1)) = off (fun j => y (j + 1)) i := by funext j; simp [off]
      have first : off y (i + 1) 0 = y 0 := by simp [off]
      obtain ⟨a, b⟩ := ih (y := fun j => y (j + 1)) (by simpa using h) on
      simp only [Graph.syndrome, Graph.weight, first, rest, a]
      exact ⟨by rw [Nat.xor_assoc], by omega⟩

private theorem twice (c d : Nat) : c ^^^ d ^^^ d = c := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

variable {G : Graph} {s B : Nat}

private theorem Open.ask {l : List Question} {c b i : Nat} {g : Edge} (h : Open G s B l c b) (hg : G[i]? = some g) :
    Open G s B (⟨i, true, b⟩ :: l) (c ^^^ g.dets) (b - g.w) :=
  ⟨g, hg, by rw [if_pos rfl, twice]; exact ⟨h, rfl⟩⟩

/-- The first half is done. -/
private theorem Open.half {l : List Question} {c b i b₀ : Nat} {g : Edge} (h : Open G s B (⟨i, true, b₀⟩ :: l) c b)
    (hg : G[i]? = some g) (done : Claim G (i :: asked l) c b) : Open G s B (⟨i, false, b₀⟩ :: l) (c ^^^ g.dets) b₀ := by
  obtain ⟨g', hg', h⟩ := h
  rw [show g' = g from Option.some.inj (hg'.symm.trans hg), if_pos rfl] at h
  refine ⟨g, hg, ?_⟩
  rw [if_neg (by simp)]
  refine ⟨h.1, rfl, fun y hy on hs => ?_⟩
  obtain ⟨a, w⟩ := off_sums hg on
  have := done (off y i) (fun j hj => by
    rcases List.mem_cons.1 hj with rfl | hj
    · simp [off]
    · simp [off, hy j hj]) (by rw [a, hs, twice])
  have : b = b₀ - g.w := h.2
  show b₀ ≤ G.weight y
  omega

/-- Both halves are done. -/
private theorem Open.whole {l : List Question} {c b i b₀ : Nat} (h : Open G s B (⟨i, false, b₀⟩ :: l) c b)
    (done : Claim G (i :: asked l) c b) : Open G s B l c b₀ ∧ Claim G (asked l) c b₀ := by
  obtain ⟨g, _, h⟩ := h
  rw [if_neg (by simp)] at h
  obtain ⟨h, rfl, with_⟩ := h
  refine ⟨h, fun y hy hs => ?_⟩
  cases on : y i with
  | true => exact with_ y hy on hs
  | false => exact done y (List.forall_mem_cons.2 ⟨on, hy⟩) hs

/-- Weak duality, for the edges of one choice. -/
private theorem packing_chosen {G : Graph} {cuts : List Cut} {y : Choice}
    (h : ∀ i g, G[i]? = some g → y i = true → charge cuts g.dets ≤ g.w) : charge cuts (G.syndrome y) ≤ G.weight y := by
  induction G generalizing y with
  | nil => exact Nat.le_of_eq (charge_zero cuts)
  | cons g G ih =>
    refine Nat.le_trans (charge_xor cuts _ _) (Nat.add_le_add ?_ (ih fun i k hk on => h (i + 1) k (by simpa using hk) on))
    cases on : y 0
    · exact Nat.le_of_eq (charge_zero cuts)
    · exact h 0 g rfl on

/-- What one detector pays. -/
private theorem charge_one (d v : Nat) (cuts : List Cut) (c : Nat) :
    charge (⟨v, [d]⟩ :: cuts) c = (if c.testBit d then v else 0) + charge cuts c := by
  simp [charge, Cut.odd]

theorem flips_lt {n : Nat} : ∀ {l : List Nat}, (∀ d ∈ l, d < n) → DecoderProof.flips l < 2 ^ n
  | [], _ => Nat.two_pow_pos n
  | d :: l, h => Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by decide) (h d List.mem_cons_self))
      (flips_lt fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem pick_lt {n : Nat} : ∀ {l : List Nat} {y : Choice}, (∀ d ∈ l, d < 2 ^ n) → pick l y < 2 ^ n
  | [], _, _ => Nat.two_pow_pos n
  | d :: l, y, h => by
    rw [pick]
    refine Nat.xor_lt_two_pow ?_ (pick_lt fun x hx => h x (List.mem_cons_of_mem _ hx))
    split
    · exact h d List.mem_cons_self
    · exact Nat.two_pow_pos n

/-! ## The memory -/

/-- Where the tables are, and the numbers of detectors and edges. -/
structure Places where
  n : Nat
  m : Nat
  κ : Nat
  ends : Nat
  near : Nat
  weight : Nat
  flips : Nat
  limit : Nat
  room : Nat
  fired : Nat
  stack : Nat
  proposal : Nat

/-- The program writes to the last four of its tables only: limits, rooms, the syndrome and the stack. -/
structure Places.Ok (T : Places) : Prop where
  head : 15 ≤ T.limit
  weight : T.weight + T.m ≤ T.limit
  flips : T.flips + T.m ≤ T.limit
  ends : T.ends + T.m < T.limit
  near : T.near + T.n < T.limit
  limit : T.limit + T.m ≤ T.room
  room : T.room + T.m ≤ T.fired
  fired : T.fired + T.n ≤ T.stack
  small : T.stack < 1073741824

/-- The memory has the list `l` from the address `a` up to `z`. -/
def Lists (M : Nat → Nat) (a z : Nat) (l : List Nat) : Prop := a + l.length = z ∧ ∀ j v, l[j]? = some v → M (a + j) = v

/-- The memory has the tables of the graph and the syndrome `s`. -/
structure Loaded (G : Graph) (s : Nat) (T : Places) (M : Nat → Nat) : Prop where
  ok : T.Ok
  head : M 0 = T.n ∧ M 1 = T.m ∧ M 2 = T.κ ∧ M 3 = T.ends ∧ M 4 = T.near ∧ M 5 = T.weight ∧ M 6 = T.flips ∧ M 7 = T.limit ∧
    M 8 = T.room ∧ M 9 = T.fired ∧ M 10 = T.stack ∧ M 11 = T.proposal
  count : G.length = T.m
  small : ∀ g ∈ G, g.w < big ∧ ∀ d ∈ g.D, d < T.n
  row : ∀ i g, G[i]? = some g → M (T.weight + i) = g.w ∧ M (T.flips + i) = g.obs ∧ M (T.limit + i) = g.w ∧ M (T.room + i) = g.w
  ends : ∀ i g, G[i]? = some g → M (T.ends + i + 1) ≤ T.limit ∧ Lists M (M (T.ends + i)) (M (T.ends + i + 1)) g.D
  near : ∀ d < T.n, M (T.near + d + 1) ≤ T.limit ∧ ∃ l, Lists M (M (T.near + d)) (M (T.near + d + 1)) l ∧ (∀ e ∈ l, e < T.m) ∧
    ∀ i g, G[i]? = some g → g.dets.testBit d = true → i ∈ l
  fired : ∀ d < T.n, M (T.fired + d) = (s.testBit d).toNat
  bits : s < 2 ^ T.n

/-- The first word of a list, and the others. -/
private theorem Lists.first {M : Nat → Nat} {a z : Nat} {l : List Nat} (h : Lists M a z l) (lt : a < z) :
    ∃ l', l = M a :: l' ∧ Lists M (a + 1) z l' := by
  cases l with
  | nil => have := h.1; simp at this; omega
  | cons v l =>
    have first := h.2 0 v rfl
    refine ⟨l, by rw [← first, Nat.add_zero], ⟨by have := h.1; simp at this; omega, fun j w hj => ?_⟩⟩
    rw [Nat.add_assoc, Nat.add_comm 1 j]
    exact h.2 (j + 1) w hj

private theorem Lists.last {M : Nat → Nat} {a z : Nat} {l : List Nat} (h : Lists M a z l) (le : ¬ a < z) : l = [] := by
  have := h.1
  exact List.eq_nil_of_length_eq_zero (by omega)

/-! ## Going through the program -/

variable {T : Places} {M : Nat → Nat} {t : State} {Q : State → Prop}

private theorem toNat_flip (a : Bool) : a.toNat ^^^ 1 = (!a).toNat := by cases a <;> rfl

private theorem turn_wlp (ld : Loaded G s T M) {i c : Nat} {g : Edge} (hg : G[i]? = some g) (hi : t.var 0 = i)
    (same : ∀ a < T.limit, t.mem a = M a) (fired : ∀ d < T.n, t.mem (T.fired + d) = (c.testBit d).toNat)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [2, 3, 4] t t' →
      (∀ a, a < T.fired ∨ T.fired + T.n ≤ a → t'.mem a = t.mem a) →
      (∀ d < T.n, t'.mem (T.fired + d) = ((c ^^^ g.dets).testBit d).toNat) → Q t') : wlp turn Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  have small : i < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hg).1
  obtain ⟨high, list⟩ := ld.ends i g hg
  have within := (ld.small g (List.mem_of_getElem? hg)).2
  have head := ld.head
  have h3 := same 3 (by omega)
  have h9 := same 9 (by omega)
  have a0 := same (T.ends + i) (by omega)
  have a1 := same (T.ends + i + 1) (by omega)
  simp only [head] at h3 h9
  unfold turn
  follow [hi, h3, a0, a1]
  refine ⟨fun t' => Keeps [2, 3, 4] t t' ∧ (∀ a, a < T.fired ∨ T.fired + T.n ≤ a → t'.mem a = t.mem a) ∧
    t'.var 3 ≤ T.limit ∧ ∃ l c', Lists M (t'.var 2) (t'.var 3) l ∧ (∀ d ∈ l, d < T.n) ∧ c' ^^^ DecoderProof.flips l = c ^^^ g.dets ∧
      ∀ d < T.n, t'.mem (T.fired + d) = (c'.testBit d).toNat, ?_, ?_⟩
  · refine ⟨by unwritten Keeps.refl _ t, fun _ _ => rfl, by simpa [write] using high, g.D, c, by simpa [write] using list, within, rfl,
      fired⟩
  · rintro t' ws hr ⟨kp, other, le, l, c', rest, small', sum, bits⟩
    have k9 : t'.mem 9 = T.fired := (other _ (by omega)).trans h9
    constructor
    · intro more
      follow [] at more
      obtain ⟨l', rfl, rest'⟩ := rest.first more
      have k0 : t'.mem (t'.var 2) = M (t'.var 2) := (other _ (by omega)).trans (same _ (by omega))
      have lt := small' _ List.mem_cons_self
      generalize M (t'.var 2) = d at *
      follow [k0, k9]
      intro _
      refine ⟨by unwritten kp, fun a ha => ?_, le, l', c' ^^^ 2 ^ d, rest', fun x hx => small' x (List.mem_cons_of_mem _ hx),
        by rw [← sum, DecoderProof.flips, Nat.xor_assoc], fun x hx => ?_⟩
      · rw [if_neg (by omega)]; exact other a ha
      · rw [Nat.testBit_xor, Nat.testBit_two_pow]
        by_cases e : x = d
        · subst e; rw [if_pos rfl, bits x hx, toNat_flip]; simp
        · rw [if_neg (by omega), bits x hx, decide_eq_false (Ne.symm e), Bool.xor_false]
    · intro done
      follow [] at done
      rw [rest.last done, DecoderProof.flips, Nat.xor_zero] at sum
      exact h t' ws hr kp other fun d hd => by rw [bits d hd, sum]

private theorem pay_wlp (ld : Loaded G s T M) {d v : Nat} (hd : d < T.n) (h4 : t.var 4 = d) (h7 : t.var 7 = v)
    (same : ∀ a < T.limit, t.mem a = M a)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [2, 3, 5, 6] t t' → (∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a) →
      (∀ i < T.m, t'.mem (T.room + i) ≤ t.mem (T.room + i)) →
      (∀ i g, G[i]? = some g → g.dets.testBit d = true → t'.mem (T.room + i) + v ≤ t.mem (T.room + i)) → Q t') : wlp pay Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  obtain ⟨high, list, lists, within, all⟩ := ld.near d hd
  have head := ld.head
  have h4' := same 4 (by omega)
  have h8 := same 8 (by omega)
  have a0 := same (T.near + d) (by omega)
  have a1 := same (T.near + d + 1) (by omega)
  simp only [head] at h4' h8
  unfold pay
  follow [h4, h4', a0, a1]
  refine ⟨fun t' => Keeps [2, 3, 5, 6] t t' ∧ (∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a) ∧
    (∀ i < T.m, t'.mem (T.room + i) ≤ t.mem (T.room + i)) ∧ t'.var 3 ≤ T.limit ∧ ∃ l, Lists M (t'.var 2) (t'.var 3) l ∧
      (∀ e ∈ l, e < T.m) ∧ ∀ e ∈ list, e ∈ l ∨ t'.mem (T.room + e) + v ≤ t.mem (T.room + e), ?_, ?_⟩
  · exact ⟨by unwritten Keeps.refl _ t, fun _ _ => rfl, fun _ _ => Nat.le_refl _, by simpa [write] using high, list,
      by simpa [write] using lists, within, fun e he => .inl he⟩
  · rintro t' ws hr ⟨kp, other, less, le, l, rest, small, paid⟩
    have k8 : t'.mem 8 = T.room := (other _ (by omega)).trans h8
    have k7 : t'.var 7 = v := (kp 7 (by decide)).trans h7
    constructor
    · intro more
      follow [] at more
      obtain ⟨l', rfl, rest'⟩ := rest.first more
      have k0 : t'.mem (t'.var 2) = M (t'.var 2) := (other _ (by omega)).trans (same _ (by omega))
      have lt := small _ List.mem_cons_self
      have old := less _ lt
      generalize M (t'.var 2) = e at *
      have word := ws.2 (T.room + e)
      unfold size at word
      follow [k0, k8, k7]
      intro enough _
      rw [minus_eq (by omega) word]
      refine ⟨by unwritten kp, fun a ha => ?_, fun i hi => ?_, le, l', rest', fun x hx => small x (List.mem_cons_of_mem _ hx),
        fun x hx => ?_⟩
      · rw [if_neg (by omega)]; exact other a ha
      · split
        · rename_i eq; rw [eq]; omega
        · exact less i hi
      · by_cases eq : x = e
        · subst eq; rw [if_pos rfl]; exact .inr (by omega)
        · rw [if_neg (by omega)]
          exact (paid x hx).imp (fun h => (List.mem_cons.1 h).resolve_left eq) id
    · intro done
      follow [] at done
      refine h t' ws hr kp other less fun i g hg b => ?_
      rcases paid i (all i g hg b) with h | h
      · rw [rest.last done] at h; cases h
      · exact h

private theorem restore_wlp (ld : Loaded G s T M) {d : Nat} (hd : d < T.n) (h4 : t.var 4 = d) (same : ∀ a < T.limit, t.mem a = M a)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [2, 3, 5] t t' → (∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a) →
      (∀ i < T.m, t'.mem (T.room + i) = t.mem (T.room + i) ∨ t'.mem (T.room + i) = t.mem (T.limit + i)) → Q t') :
    wlp restore Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  obtain ⟨high, list, lists, within, _⟩ := ld.near d hd
  have head := ld.head
  have h4' := same 4 (by omega)
  have h7 := same 7 (by omega)
  have h8 := same 8 (by omega)
  have a0 := same (T.near + d) (by omega)
  have a1 := same (T.near + d + 1) (by omega)
  simp only [head] at h4' h7 h8
  unfold restore
  follow [h4, h4', a0, a1]
  refine ⟨fun t' => Keeps [2, 3, 5] t t' ∧ (∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a) ∧
    (∀ i < T.m, t'.mem (T.room + i) = t.mem (T.room + i) ∨ t'.mem (T.room + i) = t.mem (T.limit + i)) ∧ t'.var 3 ≤ T.limit ∧
      ∃ l, Lists M (t'.var 2) (t'.var 3) l ∧ ∀ e ∈ l, e < T.m, ?_, ?_⟩
  · exact ⟨by unwritten Keeps.refl _ t, fun _ _ => rfl, fun _ _ => .inl rfl, by simpa [write] using high, list,
      by simpa [write] using lists, within⟩
  · rintro t' ws hr ⟨kp, other, each, le, l, rest, small⟩
    have k8 : t'.mem 8 = T.room := (other _ (by omega)).trans h8
    have k7 : t'.mem 7 = T.limit := (other _ (by omega)).trans h7
    constructor
    · intro more
      follow [] at more
      obtain ⟨l', rfl, rest'⟩ := rest.first more
      have k0 : t'.mem (t'.var 2) = M (t'.var 2) := (other _ (by omega)).trans (same _ (by omega))
      have lt := small _ List.mem_cons_self
      generalize M (t'.var 2) = e at *
      have k1 := other (T.limit + e) (by omega)
      follow [k0, k8, k7, k1]
      intro _
      refine ⟨by unwritten kp, fun a ha => ?_, fun i hi => ?_, le, l', rest', fun x hx => small x (List.mem_cons_of_mem _ hx)⟩
      · rw [if_neg (by omega)]; exact other a ha
      · split
        · rename_i eq; exact .inr (by rw [show i = e by omega])
        · exact each i hi
    · intro done
      exact h t' ws hr kp other each

/-- The stack from the address `bottom` to `p` has these questions, the last one first. -/
def Stacked (mem : Nat → Nat) (bottom : Nat) : Nat → List Question → Prop
  | p, [] => p = bottom
  | p, u :: l => ∃ p', p = p' + 3 ∧ mem p' = u.edge ∧ mem (p' + 1) = u.least ∧ mem (p' + 2) = u.first.toNat ∧ Stacked mem bottom p' l

private theorem Stacked.above {mem : Nat → Nat} {B : Nat} : ∀ {l : List Question} {p : Nat}, Stacked mem B p l → B ≤ p
  | [], _, h => Nat.le_of_eq h.symm
  | _ :: _, _, ⟨_, h, _, _, _, rest⟩ => by have := rest.above; omega

private theorem Stacked.same {mem mem' : Nat → Nat} {B : Nat} : ∀ {l : List Question} {p : Nat}, Stacked mem B p l →
    (∀ a, B ≤ a → a < p → mem' a = mem a) → Stacked mem' B p l
  | [], _, h, _ => h
  | _ :: _, _, ⟨p', h, a, b, c, rest⟩, eq => by
    have := rest.above
    exact ⟨p', h, by rw [eq _ (by omega) (by omega), a], by rw [eq _ (by omega) (by omega), b], by rw [eq _ (by omega) (by omega), c],
      rest.same fun x hx hx' => eq x hx (by omega)⟩

/-- What the memory has, while the search is in a branch with the syndrome `c`. -/
structure Holds (G : Graph) (T : Places) (M : Nat → Nat) (l : List Question) (c : Nat) (t : State) : Prop where
  same : ∀ a < T.limit, t.mem a = M a
  limit : ∀ i g, G[i]? = some g → t.mem (T.limit + i) = if i ∈ asked l then big else g.w
  room : ∀ i g, G[i]? = some g → i ∉ asked l → t.mem (T.room + i) ≤ g.w
  fired : ∀ d < T.n, t.mem (T.fired + d) = (c.testBit d).toNat
  stack : Stacked t.mem T.stack (t.var 12) l
  once : (asked l).Nodup

private theorem take_wlp (ld : Loaded G s T M) (small : t.room ≤ 1073741824) (ws : t.Words) {l : List Question} {c : Nat}
    (st : Holds G T M l c t) (o : Open G s B l c (t.var 11))
    (h : ∀ t' l c, t'.Words → t'.room = t.room → Keeps [0, 1, 2, 3, 4, 11, 12] t t' → Holds G T M l c t' →
      Open G s B l c (t'.var 11) → Q t') : wlp take Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  have head := ld.head
  have h1 := st.same 1 (by omega)
  have h5 := st.same 5 (by omega)
  have h7 := st.same 7 (by omega)
  have h8 := st.same 8 (by omega)
  simp only [head] at h1 h5 h7 h8
  obtain ⟨i, hi⟩ : ∃ i, t.var 0 = i := ⟨_, rfl⟩
  obtain ⟨p, hp⟩ : ∃ p, t.var 12 = p := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b, t.var 11 = b := ⟨_, rfl⟩
  have wb := ws.1 11
  have wp := ws.1 12
  rw [hb] at wb o
  rw [hp] at wp
  unfold size at wb wp
  have st' := st.stack
  rw [hp] at st'
  have above := st'.above
  unfold take limitTo
  follow [hi, h1]
  intro lt
  obtain ⟨g, hg⟩ : ∃ g, G[i]? = some g := by rw [← ld.count] at lt; exact ⟨_, List.getElem?_eq_getElem lt⟩
  obtain ⟨gw, _⟩ := ld.small g (List.mem_of_getElem? hg)
  have a0 : t.mem (T.weight + i) = g.w := (st.same _ (by omega)).trans (ld.row i g hg).1
  follow [hi, h1, h5, h7, h8, a0, xor_lt, hp, hb]
  intro free
  have new : i ∉ asked l := by
    intro mem
    rw [st.limit i g hg, if_pos mem] at free
    omega
  intro _ _ hp0
  have h8' : (8 = T.limit + i) = False := eq_false (by omega)
  follow [h8']
  intro hp1 hp2
  -- after the edge was put on the stack, whatever is left of `b`
  have rest (var : Nat → Nat) (hv : ∀ x, x ≠ 1 → x ≠ 11 → x ≠ 12 → var x = t.var x) (hv12 : var 12 = p + 3)
      (hv11 : var 11 = b - g.w) : wlp turn Q ⟨var, write (write (write (write (write t.mem (T.limit + i) big) (T.room + i) big) p i)
        (p + 1) b) (p + 2) 1, t.room⟩ := by
    refine turn_wlp ld hg (c := c) ((hv 0 (by decide) (by decide) (by decide)).trans hi) (fun a ha => ?_) (fun d hd => ?_)
      fun t' ws' hr kp other fired => ?_
    · simp only [write]
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
      exact st.same a ha
    · simp only [write]
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
      exact st.fired d hd
    · have v12 : t'.var 12 = p + 3 := (kp 12 (by decide)).trans hv12
      have v11 : t'.var 11 = b - g.w := (kp 11 (by decide)).trans hv11
      refine h t' (⟨i, true, b⟩ :: l) (c ^^^ g.dets) ws' hr (fun x hx => ?_) ⟨fun a ha => ?_, fun j k hj => ?_, fun j k hj nj => ?_,
        fired, ?_, List.nodup_cons.2 ⟨new, st.once⟩⟩ (v11 ▸ o.ask hg)
      · simp at hx
        rw [kp x (by simp [hx])]
        exact hv x hx.2.1 hx.2.2.2.2.2.1 hx.2.2.2.2.2.2
      · rw [other a (by omega)]
        simp only [write]
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
        exact st.same a ha
      · have jm : j < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hj).1
        rw [other _ (by omega)]
        simp only [write]
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
        by_cases e : j = i
        · subst e; simp
        · rw [if_neg (by omega), st.limit j k hj]; simp [e]
      · have jm : j < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hj).1
        simp only [asked, List.map_cons, List.mem_cons, not_or] at nj
        rw [other _ (by omega)]
        simp only [write]
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
        exact st.room j k hj nj.2
      · rw [v12]
        refine ⟨p, rfl, ?_, ?_, ?_, st'.same fun a ha ha' => ?_⟩
        · rw [other _ (by omega)]; simp [write]
        · rw [other _ (by omega)]; simp [write]
        · rw [other _ (by omega)]; simp [write]
        · rw [other _ (by omega)]
          simp only [write]
          rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
  refine ⟨fun less => rest _ (fun x h1 h2 h3 => ?_) (by simp [write]) (by simp [write]; omega),
    fun more => rest _ (fun x h1 h2 h3 => ?_) (by simp [write]) ?_⟩
  · simp [write, h1, h2, h3]
  · simp [write, h1, h2, h3]
  · simp only [write, if_true]; rw [minus_eq (by omega) (by omega)]

/-- The search does not depend on the other variables, and the rooms may get smaller. -/
private theorem Holds.change (ld : Loaded G s T M) {l : List Question} {c : Nat} (st : Holds G T M l c t) {t' : State}
    (top : t'.var 12 = t.var 12) (other : ∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a)
    (room : ∀ i g, G[i]? = some g → i ∉ asked l → t'.mem (T.room + i) ≤ g.w) : Holds G T M l c t' := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  refine ⟨fun a ha => ?_, fun i g hg => ?_, room, fun d hd => ?_, ?_, st.once⟩
  · rw [other a (by omega)]; exact st.same a ha
  · have : i < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hg).1
    rw [other _ (by omega)]; exact st.limit i g hg
  · rw [other _ (by omega)]; exact st.fired d hd
  · rw [top]; exact st.stack.same fun a ha _ => other a (by omega)

/-- **The payments show the bound.** -/
private theorem paid_claim {l : List Question} {c b : Nat} {cuts : List Cut}
    (each : ∀ i g, G[i]? = some g → i ∉ asked l → charge cuts g.dets ≤ g.w)
    (enough : b ≤ charge cuts c) : Claim G (asked l) c b := by
  rintro y avoids rfl
  refine Nat.le_trans enough (packing_chosen fun i g hg on => each i g hg fun mem => ?_)
  rw [avoids i mem] at on; cases on

private theorem close_wlp (ld : Loaded G s T M) {l : List Question} {c b : Nat} (st : Holds G T M l c t) (hb : t.var 11 = b)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] t t' → Holds G T M l c t' →
      Claim G (asked l) c b → Q t') : wlp close Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  have head := ld.head
  have edge {i : Nat} {g : Edge} (hg : G[i]? = some g) : i < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hg).1
  have h0 := st.same 0 (by omega)
  have h9 := st.same 9 (by omega)
  simp only [head] at h0 h9
  unfold close
  follow []
  refine ⟨fun t' => Keeps [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] t t' ∧ (∀ a, a < T.room ∨ T.fired ≤ a → t'.mem a = t.mem a) ∧
    ∃ cuts, (∀ i g, G[i]? = some g → i ∉ asked l → t'.mem (T.room + i) + charge cuts g.dets ≤ g.w) ∧
      b ≤ t'.var 11 + charge cuts c, ?_, ?_⟩
  · refine ⟨by unwritten Keeps.refl _ t, fun _ _ => rfl, [], fun i g hg out => ?_, ?_⟩
    · exact Nat.le_trans (Nat.le_of_eq (Nat.add_zero _)) (st.room i g hg out)
    · simp [write, hb]
  · rintro t' ws hr ⟨kp, other, cuts, each, enough⟩
    have k0 : t'.mem 0 = T.n := (other _ (by omega)).trans h0
    have k9 : t'.mem 9 = T.fired := (other _ (by omega)).trans h9
    have wb := ws.1 11
    unfold size at wb
    constructor
    · intro _
      generalize hd : t'.mem (t'.var 10) = d
      follow [hd, k0]
      intro lt
      have bit := (other (T.fired + d) (by omega)).trans (st.fired d lt)
      follow [k9, bit]
      intro fired
      have on : c.testBit d = true := by
        cases e : c.testBit d
        · rw [e] at fired; exact absurd rfl fired
        · rfl
      -- the detector has paid, and `b` is smaller
      have rest (v b' : Nat) (var : Nat → Nat) (hv : ∀ x, x ∉ [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] → var x = t'.var x) (h4 : var 4 = d)
          (h7 : var 7 = v) (h11 : var 11 = b') (less : t'.var 11 ≤ b' + v) : wlp pay (fun u =>
            Keeps [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] t ⟨write u.var 8 (minus (u.var 8) 1), u.mem, u.room⟩ ∧
            (∀ a, a < T.room ∨ T.fired ≤ a → u.mem a = t.mem a) ∧
            ∃ cuts, (∀ i g, G[i]? = some g → i ∉ asked l → u.mem (T.room + i) + charge cuts g.dets ≤ g.w) ∧
              b ≤ (if 11 = 8 then minus (u.var 8) 1 else u.var 11) + charge cuts c) ⟨var, t'.mem, t'.room⟩ := by
        refine pay_wlp ld lt h4 h7 (fun a ha => (other a (by omega)).trans (st.same a ha)) fun u _ _ ku ou lu pu => ?_
        refine ⟨fun x hx => ?_, fun a ha => (ou a ha).trans (other a ha), ⟨v, [d]⟩ :: cuts, fun i g hg out => ?_, ?_⟩
        · have := hx
          simp at hx
          simp only [write, if_neg hx.2.2.2.2.2.2.1]
          rw [ku x (by simp [hx])]
          exact (hv x this).trans (kp x this)
        · have := each i g hg out
          have := lu i (edge hg)
          simp only at this
          rw [charge_one]
          split
          · have := pu i g hg ‹_›; simp only at this; omega
          · omega
        · rw [charge_one, if_pos on, if_neg (by decide), ku 11 (by decide)]
          simp only [h11]
          omega
      refine ⟨fun lt => rest _ 0 _ (fun x hx => ?_) (by simp [write]) rfl rfl (by simp [write]; omega),
        fun ge => rest _ _ _ (fun x hx => ?_) (by simp [write]) rfl rfl ?_⟩
      · simp at hx; simp [write, hx]
      · simp at hx; simp [write, hx]
      · simp [write]
        have := ws.2 ((t'.var 10 + 1) % 4294967296)
        rw [minus_eq (by omega) (by omega)]; omega
    · intro _
      follow []
      intro none
      have claim : Claim G (asked l) c b := paid_claim (cuts := cuts) (fun i g hg out => by have := each i g hg out; omega) (by omega)
      refine ⟨fun u => Keeps [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] t u ∧ (∀ a, a < T.room ∨ T.fired ≤ a → u.mem a = t.mem a) ∧
        ∀ i g, G[i]? = some g → i ∉ asked l → u.mem (T.room + i) ≤ g.w, ⟨kp, other, fun i g hg out => ?_⟩, ?_⟩
      · have := each i g hg out; omega
      · rintro u wu ru ⟨ku, ou, le⟩
        have k0 : u.mem 0 = T.n := (ou _ (by omega)).trans h0
        constructor
        · intro _
          generalize hd : u.mem (u.var 9) = d
          follow [hd, k0]
          intro lt
          refine restore_wlp ld lt (by simp [write]) (fun a ha => (ou a (by omega)).trans (st.same a ha)) fun v _ _ kv ov each => ?_
          refine ⟨fun x hx => ?_, fun a ha => (ov a ha).trans (ou a ha), fun i g hg out => ?_⟩
          · have := hx
            simp at hx
            rw [kv x (by simp [hx]), ← ku x this]
            simp [write, hx]
          · rcases each i (edge hg) with e | e
            · rw [e]; exact le i g hg out
            · have := st.limit i g hg
              rw [if_neg out, ← ou _ (by have := edge hg; omega)] at this
              exact Nat.le_of_eq (e.trans this)
        · intro _
          exact h u wu (ru.trans hr) ku (st.change ld (ku 12 (by decide)) ou le) claim

/-- What `back` leaves: a branch that is open, or the bound for all explanations. -/
private def Next (G : Graph) (s B : Nat) (T : Places) (M : Nat → Nat) (t : State) : Prop :=
  t.var 13 ≠ 0 ∧ (∃ l c, Holds G T M l c t ∧ Open G s B l c (t.var 11)) ∨ t.var 13 = 0 ∧ Holds G T M [] s t ∧ Claim G [] s B

private theorem back_wlp (ld : Loaded G s T M) {l : List Question} {c b : Nat} (st : Holds G T M l c t)
    (o : Open G s B l c b) (done : Claim G (asked l) c b) (h13 : t.var 13 ≠ 0)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [0, 1, 2, 3, 4, 8, 11, 12, 13] t t' → Next G s B T M t' → Q t') : wlp back Q t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  have head := ld.head
  have edge {i : Nat} {g : Edge} (hg : G[i]? = some g) : i < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 hg).1
  unfold back limitTo
  follow []
  refine ⟨fun t' => Keeps [0, 1, 2, 3, 4, 8, 11, 12, 13] t t' ∧ (t'.var 8 ≠ 0 ∧ t'.var 13 ≠ 0 ∧
    (∃ l c b, Holds G T M l c t' ∧ Open G s B l c b ∧ Claim G (asked l) c b) ∨ t'.var 8 = 0 ∧ Next G s B T M t'), ?_, ?_⟩
  · exact ⟨by unwritten Keeps.refl _ t, .inl ⟨by simp [write], by simpa [write] using h13, l, c, b,
      ⟨st.same, st.limit, st.room, st.fired, st.stack, st.once⟩, o, done⟩⟩
  · rintro t' ws hr ⟨kp, branch⟩
    refine ⟨fun more => ?_, fun last => h t' ws hr kp ?_⟩
    · obtain ⟨_, h13', l, c, b, st, o, done⟩ := branch.resolve_right fun h => more h.1
      have h5 := st.same 5 (by omega)
      have h7 := st.same 7 (by omega)
      have h8 := st.same 8 (by omega)
      have h10 := st.same 10 (by omega)
      simp only [head] at h5 h7 h8 h10
      have stack := st.stack
      have wp := ws.1 12
      unfold size at wp
      cases l with
      | nil =>
        have top : t'.var 12 = T.stack := stack
        follow [top, h10]
        obtain ⟨rfl, rfl⟩ := o
        exact ⟨fun n => absurd (Nat.xor_self _) n, fun _ => ⟨by unwritten kp, .inr ⟨trivial, .inr ⟨rfl,
          ⟨st.same, st.limit, st.room, st.fired,
          by simpa [write] using stack, st.once⟩, done⟩⟩⟩⟩
      | cons u l =>
        obtain ⟨p, top, e0, e1, e2, rest⟩ := stack
        have above := rest.above
        rw [top] at wp
        follow [top, h10]
        refine ⟨fun _ => ?_, fun eq => absurd (xor_lt.1 (by omega : (p + 3) ^^^ T.stack < 1)) (by omega)⟩
        simp only [show p + 3 - 3 = p by omega, show p + 3 - 2 = p + 1 by omega, show p + 3 - 1 = p + 2 by omega, e0, e1, e2]
        obtain ⟨i, first, least⟩ := u
        simp only at e0 e1 e2 rest ⊢
        have o' := o
        obtain ⟨g, hg, _⟩ := o'
        simp only at hg
        have im := edge hg
        obtain ⟨new, once⟩ := List.nodup_cons.1 st.once
        cases first with
        | true =>
          refine ⟨fun _ => ?_, fun z => by cases z⟩
          intro _

          refine turn_wlp ld hg (c := c) (by simp [write]) (fun a ha => ?_) (fun d hd => ?_) fun u wu ru ku ou fu => ?_
          · simp only [write]; rw [if_neg (by omega)]; exact st.same a ha
          · simp only [write]; rw [if_neg (by omega)]; exact st.fired d hd
          · have v12 : u.var 12 = p + 3 := by rw [ku 12 (by decide)]; simp [write, top]
            have v11 : u.var 11 = least := by rw [ku 11 (by decide)]; simp [write]
            have v13 : u.var 13 = t'.var 13 := by rw [ku 13 (by decide)]; simp [write]
            have put {a : Nat} (ha : a < T.fired ∨ T.fired + T.n ≤ a) (ne : a ≠ p + 2) : u.mem a = t'.mem a := by
              rw [ou a ha]; exact if_neg ne
            follow []
            refine ⟨fun x hx => ?_, .inr ⟨trivial, .inl ⟨by simpa [write, v13] using h13', ⟨i, false, least⟩ :: l, c ^^^ g.dets, ?_,
              by simpa [write, v11] using o.half hg done⟩⟩⟩
            · have := hx
              simp at hx
              simp only [write, if_neg hx.2.2.2.2.2.1]
              rw [ku x (by simp [hx]), ← kp x this]
              simp [write, hx]
            · refine ⟨fun a ha => ?_, fun j k hj => ?_, fun j k hj out => ?_, fu, ?_, st.once⟩
              · exact (put (by omega) (by omega)).trans (st.same a ha)
              · have := edge hj
                exact (put (by omega) (by omega)).trans (st.limit j k hj)
              · have := edge hj
                exact Nat.le_trans (Nat.le_of_eq (put (by omega) (by omega))) (st.room j k hj out)
              · simp only [write, Nat.reduceEqDiff, if_false, v12]
                refine ⟨p, rfl, ?_, ?_, ?_, rest.same fun a ha ha' => put (by omega) (by omega)⟩
                · exact (put (by omega) (by omega)).trans e0
                · exact (put (by omega) (by omega)).trans e1
                · rw [ou _ (by omega)]; exact if_pos rfl
        | false =>
          refine ⟨fun n => absurd rfl n, fun _ => ?_⟩
          have a0 : t'.mem (T.weight + i) = g.w := (st.same _ (by omega)).trans (ld.row i g hg).1
          have h8' : (8 = T.limit + i) = False := eq_false (by omega)
          follow [h5, h7, h8, a0, h8', top]
          intro _ _
          obtain ⟨o, done⟩ := o.whole done
          refine ⟨by unwritten kp, .inl ⟨more, h13', l, c, least, ⟨fun a ha => ?_, fun j k hj => ?_, fun j k hj out => ?_, fun d hd => ?_, ?_,
            once⟩, o, done⟩⟩
          · simp only [write]; rw [if_neg (by omega), if_neg (by omega)]; exact st.same a ha
          · have := edge hj
            simp only [write]
            rw [if_neg (by omega)]
            by_cases e : j = i
            · subst e; rw [if_pos rfl, if_neg new]; rw [hg] at hj; injection hj with hj; rw [hj]
            · rw [if_neg (by omega), st.limit j k hj]; simp [e]
          · have := edge hj
            simp only [write]
            by_cases e : j = i
            · subst e; rw [if_pos rfl]; rw [hg] at hj; injection hj with hj; rw [hj]; exact Nat.le_refl _
            · rw [if_neg (by omega), if_neg (by omega)]
              exact st.room j k hj (by simp [e, out])
          · simp only [write]; rw [if_neg (by omega), if_neg (by omega)]; exact st.fired d hd
          · simp only [write, if_true]
            exact rest.same fun a ha _ => (if_neg (by omega)).trans (if_neg (by omega))
    · rcases branch with ⟨more, _⟩ | ⟨_, next⟩
      · exact absurd last more
      · exact next

/-- **The search.**  If it ends, no explanation weighs less than the bound with which it started. -/
private theorem search_wlp (ld : Loaded G s T M) (small : t.room ≤ 1073741824) (same : ∀ a, t.mem a = M a)
    (h : ∀ t', t'.Words → t'.room = t.room → Keeps [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] t t' → Holds G T M [] s t' →
      Claim G [] s (t.var 11) → Q t') : wlp search Q t := by
  have low := ld.ok.head
  have h10 : t.mem 10 = T.stack := by rw [same, ld.head.2.2.2.2.2.2.2.2.2.2.1]
  unfold search
  follow [h10]
  refine ⟨fun t' => Keeps [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] t t' ∧ Next G s (t.var 11) T M t', ?_, ?_⟩
  · refine ⟨by unwritten Keeps.refl _ t, .inl ⟨by simp [write], [], s, ⟨fun a _ => same a, fun i g hg => ?_, fun i g hg _ => ?_,
      fun d hd => ?_, rfl, List.nodup_nil⟩, rfl, rfl⟩⟩
    · exact (same _).trans (ld.row i g hg).2.2.1
    · exact Nat.le_of_eq ((same _).trans (ld.row i g hg).2.2.2)
    · exact (same _).trans (ld.fired d hd)
  · rintro t' ws hr ⟨kp, next⟩
    have room' : t'.room ≤ 1073741824 := by rw [hr]; exact small
    refine ⟨fun more => ?_, fun last => ?_⟩
    · obtain ⟨more, l, c, st, o⟩ := next.resolve_right fun h => more h.1
      -- the program has read a word of the proposal
      have st' (var : Nat → Nat) (h : var 12 = t'.var 12) : Holds G T M l c ⟨var, t'.mem, t'.room⟩ :=
        ⟨st.same, st.limit, st.room, st.fired, by show Stacked t'.mem T.stack (var 12) l; rw [h]; exact st.stack, st.once⟩
      follow []
      constructor
      · intro _
        have words : State.Words ⟨write (write (write t'.var 0 (t'.mem (t'.var 10))) 10 ((t'.var 10 + 1) % 4294967296)) 0
            (minus (t'.mem (t'.var 10)) 1), t'.mem, t'.room⟩ := by
          refine ⟨fun x => ?_, ws.2⟩
          have := ws.1 x
          unfold size at this
          simp only [write, minus, size]
          split
          · omega
          · split <;> omega
        refine take_wlp ld room' words (st' _ (by simp [write])) (by simpa [write] using o) fun u l c wu ru ku su ou => ?_
        have v13 : u.var 13 = t'.var 13 := by rw [ku 13 (by decide)]; simp [write]
        refine ⟨fun x hx => ?_, .inl ⟨by rw [v13]; exact more, l, c, su, ou⟩⟩
        have := hx
        simp at hx
        rw [ku x (by simp [hx]), ← kp x this]
        simp [write, hx]
      · intro _
        refine close_wlp ld (st' _ (by simp [write])) rfl fun u wu ru ku su claim => ?_
        have v11 : t'.var 11 = write (write t'.var 0 (t'.mem (t'.var 10))) 10 ((t'.var 10 + 1) % 4294967296) 11 := by simp [write]
        have v13 : u.var 13 = t'.var 13 := by rw [ku 13 (by decide)]; simp [write]
        refine back_wlp ld su (v11 ▸ o) claim (by rw [v13]; exact more) fun v wv rv kv next => ⟨fun x hx => ?_, next⟩
        have := hx
        simp at hx
        rw [kv x (by simp [hx]), ku x (by simp [hx]), ← kp x this]
        simp [write, hx]
    · rcases next with ⟨more, _⟩ | ⟨_, st, claim⟩
      · exact absurd last more
      · exact h t' ws hr kp st claim

/-- The boxes of the table are all zero, so the correction explains the syndrome. -/
private theorem explains (ld : Loaded G s T M) {y : Choice} (zero : ∀ d < T.n, ((s ^^^ G.syndrome y).testBit d).toNat = 0) :
    G.syndrome y = s := by
  have few : G.syndrome y < 2 ^ T.n := by
    rw [Graph.syndrome_eq]
    refine pick_lt fun d hd => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    exact flips_lt (ld.small g hg).2
  have : s ^^^ G.syndrome y = 0 := Nat.eq_of_testBit_eq fun d => by
    rw [Nat.zero_testBit]
    by_cases hd : d < T.n
    · have := zero d hd
      cases e : (s ^^^ G.syndrome y).testBit d
      · rfl
      · rw [e] at this; cases this
    · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Nat.xor_lt_two_pow ld.bits few) (Nat.pow_le_pow_right (by decide) (by omega)))
  exact (xor_lt.1 (by omega)).symm

private theorem weigh_none (G : Graph) : G.weight quiet = 0 := by
  induction G with
  | nil => rfl
  | cons g G ih => rw [Graph.weight, show (fun i => quiet (i + 1)) = quiet from rfl, ih]; rfl

private theorem correct_wlp (ld : Loaded G s T M) {b : Nat} (st : Holds G T M [] s t) (total : t.var 14 = b + T.κ)
    (claim : Claim G [] s b) : wlp correct (fun t' => ∃ y, G.Best s y T.κ ∧ G.observables y = t'.var 15) t := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := ld.ok
  have head := ld.head
  unfold correct each
  follow []
  refine ⟨fun t' => (∀ a < T.limit, t'.mem a = M a) ∧ ∃ y, G.weight y + t'.var 14 ≤ b + T.κ ∧ G.observables y = t'.var 15 ∧
    ∀ d < T.n, t'.mem (T.fired + d) = ((s ^^^ G.syndrome y).testBit d).toNat, ?_, ?_⟩
  · refine ⟨st.same, quiet, by rw [weigh_none]; simp [write, total], ?_, fun d hd => ?_⟩
    · rw [Graph.observables_eq, pick_quiet]; simp [write]
    · rw [Graph.syndrome_eq, pick_quiet, Nat.xor_zero]; exact st.fired d hd
  · rintro t' ws hr ⟨same, y, light, obs, fired⟩
    have h0 := same 0 (by omega)
    have h1 := same 1 (by omega)
    have h5 := same 5 (by omega)
    have h6 := same 6 (by omega)
    have h9 := same 9 (by omega)
    simp only [head] at h0 h1 h5 h6 h9
    have wt := ws.1 14
    unfold size at wt
    constructor
    · intro _
      generalize hi : t'.mem (t'.var 10) = i
      follow [hi, h1]
      intro lt
      obtain ⟨g, hg⟩ : ∃ g, G[i]? = some g := by rw [← ld.count] at lt; exact ⟨_, List.getElem?_eq_getElem lt⟩
      obtain ⟨a5, a6, _⟩ := ld.row i g hg
      have a5' := (same (T.weight + i) (by omega)).trans a5
      have a6' := (same (T.flips + i) (by omega)).trans a6
      follow [h5, h6, a5', a6']
      intro enough
      obtain ⟨fs, fo, fw⟩ := Checker.turned_facts hg y
      refine turn_wlp ld hg (c := s ^^^ G.syndrome y) (by simp [write]) same fired fun u wu ru ku ou fu => ?_
      have v14 : u.var 14 = t'.var 14 - g.w := by
        rw [ku 14 (by decide)]; simp only [write, if_true, Nat.reduceEqDiff, if_false]; rw [minus_eq (by omega) wt]
      have v15 : u.var 15 = t'.var 15 ^^^ g.obs := by rw [ku 15 (by decide)]; simp [write]
      follow []
      refine ⟨fun a ha => (ou a (by omega)).trans (same a ha), Checker.turned y i, by rw [v14]; omega, by rw [v15, fo, obs], fun d hd => ?_⟩
      rw [fu d hd, fs, Nat.xor_assoc]
    · intro _
      follow [h0]
      refine ⟨fun u => u.mem = t'.mem ∧ u.var 14 = t'.var 14 ∧ u.var 15 = t'.var 15 ∧
        (u.var 7 < 1 → ∀ d, u.var 8 ≤ d → d < T.n → t'.mem (T.fired + d) = 0), ?_, ?_⟩
      · exact ⟨rfl, by simp [write], by simp [write], fun _ d hd hd' => by simp [write] at hd; omega⟩
      · rintro u wu ru ⟨mem, v14, v15, zero⟩
        have k9 : u.mem 9 = T.fired := by rw [mem, h9]
        have w8 := wu.1 8
        unfold size at w8
        constructor
        · intro more
          follow [] at more
          have m8 : minus (u.var 8) 1 = u.var 8 - 1 := minus_eq (by omega) w8
          follow [k9]
          refine ⟨mem, v14, v15, fun none d hd hd' => ?_⟩
          have none := Nat.lt_one_iff.1 none
          have none : _ ∧ _ := ⟨Nat.le_zero.1 (none ▸ Nat.left_le_or), Nat.le_zero.1 (none ▸ Nat.right_le_or)⟩
          by_cases e : u.var 8 ≤ d
          · exact zero (by omega) d e hd'
          · have := none.2
            rw [Nat.mod_eq_of_lt (by omega), mem] at this
            rwa [show u.var 8 - 1 = d by omega] at this
        · intro last
          follow [] at last
          follow []
          intro none
          have syn := explains ld fun d hd => (fired d hd).symm.trans (zero none d (by omega) hd)
          refine ⟨y, ⟨syn, fun z hz => ?_⟩, obs.trans v15.symm⟩
          have := claim z (by simp) hz
          omega

/-- **Every answer of the program is right.**  If it ends, its answer belongs to a correction of minimum weight, up to the tolerance. -/
theorem steps_wlp (ld : Loaded G s T M) (ws : t.Words) (small : t.room ≤ 1073741824) (same : ∀ a, t.mem a = M a) :
    wlp steps (fun t' => ∃ y, G.Best s y T.κ ∧ G.observables y = t'.var 15) t := by
  have low := ld.ok.head
  have head := ld.head
  have h2 := same 2
  have h11 := same 11
  simp only [head] at h2 h11
  have w2 := ws.2 2
  have w := ws.2 T.proposal
  unfold size at w w2
  unfold steps
  follow [h2, h11]
  intro fits
  refine search_wlp ld small same fun t' _ _ kp st claim => correct_wlp ld st (b := t.mem T.proposal) ?_ (by simpa [write] using claim)
  rw [kp 14 (by decide)]
  simp only [write, if_true]
  omega

end DecoderProof.Searched
