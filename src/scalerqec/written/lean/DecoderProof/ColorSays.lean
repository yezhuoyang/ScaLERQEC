import DecoderProof.ColorRight
import DecoderProof.BlossomDerived
/-!
# The decoder for color codes: what holds between the commands

The assertions of the derivation in `ColorDerived.lean`.  The description of each one is its formula, in the words of the program, and Python prints it.
`N` are the nodes of the detectors in the syndrome `s` (`stands`).  For a color `a`, `E[a]` is a lightest set of edges with `∂E[a] = {v ∈ N | v & 7 = a}`, and
`V[a]` a lightest one with `∂V[a] = {v ∈ N | v & 7 = 4 + a} ⊕ {g.flips[e] | e ∈ E[a]}` (`Found`).
-/
namespace DecoderProof.IR.Named.Color
variable [Limits]
open Net

section
variable (B : Board) [good : B.Good] (s : Nat)

/-- Given: s is the syndrome, and fire[v] = at[v] = 0 for all v -/
def Begins (σ : State) : Prop := Start s σ

/-- Ends: Given, and one[e] and two[e] are the ends of the edge e, for e < g.edges; the node g.detectors is the boundary -/
def Drawn (σ : State) : Prop := Start s σ ∧ Blossom.Ends B σ

/-- Nodes: at = N, the nodes of the detectors in s: for i ∈ s with the color o = i mod 3 these are 8·i + 4 + o, and 8·i + a for each color a ≠ o;
and one[e] and two[e] are the ends of the edge e, for e < g.edges -/
def Ready (σ : State) : Prop := σ.bit 17 = s.testBit ∧ Blossom.Ends B σ

/-- Inside: fire[v] = 0 for all v ≥ g.detectors -/
def Inside (σ : State) : Prop := ∀ v, B.detectors ≤ v → σ.bit 15 v = false

/-- Best(a): best = weight(V[b]) and out = L(V[b]) for a color b < a with weight(V[b]) ≤ weight(V[c]) for all c < a, where
E[c] is a lightest set of edges with ∂E[c] = {v ∈ N | v & 7 = c}, and V[c] is a lightest one with
∂V[c] = {v ∈ N | v & 7 = 4 + c} ⊕ {g.flips[e] | e ∈ E[c]}; or a = 0 and best = 0xffffffff -/
def Best (a : Nat) (σ : State) : Prop := (a = 0 ∧ σ.var 13 = 4294967295) ∨ Chosen B s a (σ.var 13) (σ.var 14)

/-- Layers(l): Inside, and for l = 0: used[e] = 0 for all e, and Best(color); for l = 1: used is E[color], and Best(color);
for l = 2: Best(color + 1) -/
def Layers (a l : Nat) (σ : State) : Prop := (l < 2 ∧ At B s a l σ) ∨ (l = 2 ∧ Done B s a σ)

/-- Due(t): t = {v ∈ N | v & 7 = 4·layer + color} ⊕ {g.flips[e] | used[e] = 1, g.flips[e] < g.detectors} -/
def Due (a l t : Nat) (σ : State) : Prop := part B l a s ^^^ pairs B (σ.bit 16) = t

/-- Fired(t): fire = t, and slack[i], high[i] and row[i] are 0 for all i < cap·cap -/
def Fired (t : Nat) (σ : State) : Prop := Blossom.Given t (inner.sees σ)

/-- Paired(t): Listing, Costs(k) and Matched(k) hold as after line 4 of blossom(), with t in the place of s -/
def Paired (t : Nat) (σ : State) : Prop := ∃ k, Blossom.Listing B t k (inner.sees σ) ∧ Blossom.Costs B k k (inner.sees σ) ∧ Blossom.Matched k k (inner.sees σ)

/-- Chosen: out = L(V[a]) for a color a < 3 with weight(V[a]) ≤ weight(V[b]) for all b < 3 -/
def Answer (σ : State) : Prop := ∃ w, Chosen B s 3 w (σ.var 0)
end

/-! ## What a program does not change -/

open Blossom (Keep Also Is Below)
variable {B : Board} [good : B.Good] {s a k t : Nat} {l : List Name}

omit [Limits] in
theorem keep_ready (h : .bit 17 ∉ l) (h1 : .word 1 ∉ l) (h2 : .word 2 ∉ l) : Keep l (Ready B s) := fun σ τ b i =>
  ⟨(b.bit _ h).trans i.1, fun e he => by rw [b.word _ h1, b.word _ h2]; exact i.2 e he⟩
omit [Limits] good in
theorem keep_inside (h : .bit 15 ∉ l) : Keep l (Inside B) := fun _ _ b i => by unfold Inside at *; rw [b.bit _ h]; exact i
omit [Limits] good in
theorem keep_best (h : .var 13 ∉ l) (h' : .var 14 ∉ l) : Keep l (Best B s a) := fun _ _ b i => by unfold Best at *; rw [b.var _ h, b.var _ h']; exact i
omit [Limits] good in
theorem keep_layers (h : .var 13 ∉ l) (h' : .var 14 ∉ l) (h1 : .bit 15 ∉ l) (h2 : .bit 16 ∉ l) : Keep l (Layers B s a k) := fun _ _ b i => by
  unfold Layers At Done at *; rw [b.var _ h, b.var _ h', b.bit _ h1, b.bit _ h2]; exact i
omit [Limits] good in
theorem keep_due (h : .bit 16 ∉ l) : Keep l (Due B s a k t) := fun _ _ b i => by unfold Due at *; rw [b.bit _ h]; exact i

/-- No name of the list is in the assertion. -/
macro "stays" : tactic => `(tactic| (
  with_reducible repeat' first
    | apply Blossom.Keep.also | apply Blossom.Keep.below | apply Blossom.Keep.is | apply keep_ready | apply keep_inside | apply keep_best | apply keep_layers | apply keep_due
  all_goals free))

end DecoderProof.IR.Named.Color
