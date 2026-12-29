import CatStates.Event
import DecoderProof.Corrected
import DecoderProof.Settled
import DecoderProof.Meant
import DecoderProof.LoadQuick
set_option autoImplicit false
set_option Elab.async false
set_option maxRecDepth 100000
open DecoderProof DecoderProof.IR DecoderProof.Load
namespace LogicalQ.Checked.Lookup

/-- The text of Lookup, node by node. -/
def written : Named.Meant.Decoder := ⟨"Lookup", "g", "s", false, [⟨false, "total", none, none⟩, ⟨false, "corrects", (some (.binary "∧" (.binary "∧" (.binary "≤" (.size (.name "T")) (.number 1)) (.binary "≤" (.field "g" "detectors") (.number 32))) (.big "∀" "e" (.number 0) (.field "g" "edges") (.binary "∧" (.binary "≠" (.entry "g" "ends" (.name "e")) .nothing) (.big "∀" "f" (.number 0) (.name "e") (.binary "≠" (.entry "g" "ends" (.name "e")) (.entry "g" "ends" (.name "f")))))))), some "T"⟩], [],
(.assign false (.name "out") (.number 0)
(.assign false (.name "seen") (.number 0)
(.count "d" (.number 0) (.field "g" "detectors") none [(.binary "=" (.name "seen") (.big "Σ" "i" (.number 0) (.name "d") (.binary "<<" (.item "s" (.name "i")) (.name "i"))))] (.assign false (.name "seen") (.binary "+" (.name "seen") (.binary "<<" (.item "s" (.name "d")) (.name "d")))
.done)
(.count "e" (.number 0) (.field "g" "edges") none [(.binary "=" (.name "out") (.big "⊕" "f" (.number 0) (.name "e") (.binary "·" (.item "T" (.name "f")) (.entry "g" "flips" (.name "f")))))] (.assign false (.name "own") (.number 0)
(.each "d" (.entry "g" "ends" (.name "e")) [(.binary "=" (.binary "+" (.name "own") (.among "Σ" "i" (.name "rest") (.binary "<<" (.number 1) (.name "i")))) (.among "Σ" "i" (.entry "g" "ends" (.name "e")) (.binary "<<" (.number 1) (.name "i"))))] (.assign false (.name "own") (.binary "+" (.name "own") (.binary "<<" (.number 1) (.name "d")))
.done)
(.choice (.binary "=" (.name "own") (.name "seen")) (.assign false (.name "out") (.entry "g" "flips" (.name "e"))
.done) .done
.done)))
.done)))),
(.name "out")⟩

-- This is the text.
#guard written.text = "decoder Lookup (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, |T| ≤ 1 ∧ g.detectors ≤ 32 ∧ ∀ e < g.edges, g.ends[e] ≠ ∅ ∧ ∀ f < e, g.ends[e] ≠ g.ends[f]: { s = ∂T } ↦ { c = L(T) } ≔ {
  out ← 0 ;
  seen ← 0 ;
  for d < g.detectors invariant seen = Σ i < d, s[i] << i { seen ← seen + (s[d] << d) } ;
  for e < g.edges
      invariant out = ⊕ f < e, T[f]·g.flips[f] {
    own ← 0 ;
    for d ∈ g.ends[e]
        invariant own + (Σ i ∈ rest, 1 << i) = Σ i ∈ g.ends[e], 1 << i { own ← own + (1 << d) } ;
    if own = seen { out ← g.flips[e] }
  } ;
  return out
}"

/-- The program Lookup with a number for each name, and with the invariants of its loops if something is proved with them. -/
def text : Named.Cmd :=
(.seq (.set 1 (.num 0))
(.seq (.set 2 (.num 0))
(.seq (.set 3 (.num 0))
(.seq (.loop (.op .ltu (.var 3) (.size .detectors)) (.seq (.set 2 (.op .add (.var 2) (.op .sll (.bit 0 (.var 3)) (.var 3))))
(.set 3 (.op .add (.var 3) (.num 1)))))
(.seq (.set 5 (.num 0))
(.seq (.loop (.op .ltu (.var 5) (.size .edges)) (.seq (.set 7 (.num 0))
(.seq (.each 9 10 8 false (.var 5) (.set 7 (.op .add (.var 7) (.op .sll (.num 1) (.var 8)))))
(.seq (.ite (.op .ltu (.op .«xor» (.var 7) (.var 2)) (.num 1)) (.set 1 (.flips (.var 5))) .skip)
(.set 5 (.op .add (.var 5) (.num 1)))))))
(.set 0 (.var 1))))))))

/-- The places for its names: what the cells at the start of the memory are for, the arrays, and the variables. -/
def plan : Named.Plan := ⟨[.turns, .high, .total, .size .detectors, .syndrome, .size .edges, .list false, .flips],
  [(true, .detectors)],
  [.var 15, .var 0, .var 1, .var 2, .var 0, .var 2, .var 0, .var 3, .var 6, .var 4, .var 5]⟩

/-- It is what the text means. -/
theorem text_named : written.named = some (text.plain, plan.arrays) := by decide +kernel

/-- The program Lookup in DecoderIR. -/
def source : Stmt :=
(.seq (.set 0 (.num 0))
(.seq (.set 1 (.num 0))
(.seq (.set 2 (.num 0))
(.seq (.loop (.op .ltu (.var 2) (.at (.num 3))) (.seq (.set 1 (.op .add (.var 1) (.op .sll (.op .«and» (.op .srl (.at (.op .add (.at (.num 4)) (.op .srl (.var 2) (.num 5)))) (.var 2)) (.num 1)) (.var 2))))
(.set 2 (.op .add (.var 2) (.num 1)))))
(.seq (.set 2 (.num 0))
(.seq (.loop (.op .ltu (.var 2) (.at (.num 5))) (.seq (.set 3 (.num 0))
(.seq (.set 4 (.at (.op .add (.at (.num 6)) (.var 2))))
(.seq (.set 5 (.at (.op .add (.op .add (.at (.num 6)) (.var 2)) (.num 1))))
(.seq (.loop (.op .ltu (.var 4) (.var 5)) (.seq (.set 6 (.at (.var 4)))
(.seq (.set 3 (.op .add (.var 3) (.op .sll (.num 1) (.var 6))))
(.set 4 (.op .add (.var 4) (.num 1))))))
(.seq (.ite (.op .ltu (.op .«xor» (.var 3) (.var 1)) (.num 1)) (.set 0 (.at (.op .add (.at (.num 7)) (.var 2)))) .skip)
(.set 2 (.op .add (.var 2) (.num 1)))))))))
(.set 15 (.var 0))))))))

/-- It is the program with names, with these places. -/
theorem source_named : Named.Compiles plan text 0 source := by constructor <;> decide +kernel

/-- The program with a memory. The first two numbers in it say how many turns its loops may take together. -/
def with_tables (tables : List Nat) (detectors : Nat) : Tabled :=
  ⟨source, 8, 0, 2, tables, detectors⟩

theorem source_sound (tables : List Nat) (detectors : Nat) : (with_tables tables detectors).sound = true := by
  have h : (with_tables [] 0).sound = true := by decide +kernel
  exact h

/-- How many instructions follow each one, up to the end or the next turn, and what is known there about the turns that are left. -/
def paces : Paces := 0x40000000800000004000000080000000c0000002000000024000000280000002c0000003000000034000000380000003c0000004000000044000000480000004c00000050000000540000006000000064000000680000006c0000007000000074000000780000007c00000080000000050000000b0000000e0000000900000010000000580000005c0000006000000064000000680000006c0000007000000074000000780000007c0000008000000084000000880000008c0000009000000094000000980000009c000000a0000000a4000000a8000000050000000b0000000e000000090000001000000014000000180000001c000000200000003000000034000000380000003c0000004000000044000000480000004c0000005000000054000000580000005c0000006000000064000000680000006c000000050000000b0000000e000000090000001000000024000000280000002c0000003000000034000000380000003c0000004000000000

theorem paces_right : paces.paced 42 ((with_tables [] 0).whole.instructions.drop 2) 2 = true := by
  decide +kernel

/-- Lookup, compiled to RV32IM, stops for every graph and every syndrome, with the answer of the program or without one if it has none. The limit for the steps is 42 for each turn of its loops, and 17 others. -/
theorem program_always (tables : List Nat) (detectors : Nat) (h : (with_tables tables detectors).sized = true) (s : Nat) :
    ∃ c, Machine.run (with_tables tables detectors).whole.words ((with_tables tables detectors).image s).length (42 * two tables 0 + 17) (Machine.boot ((with_tables tables detectors).image s)) = some c ∧
      (c.reg 1 = 1 ∧ (with_tables tables detectors).decoder s = some (c.reg 24) ∨ c.reg 1 = 0 ∧ (with_tables tables detectors).decoder s = none) :=
  Tabled.in_time (source_sound tables detectors) h paces 42 paces_right (by decide +kernel) rfl s

/-- `total`, and the limit for the steps, in the words of `Promises.lean`. -/
theorem promises (tables : List Nat) (detectors : Nat) (h : (with_tables tables detectors).sized = true) :
    (with_tables tables detectors).promising.Total detectors ∧ (with_tables tables detectors).Stops (42 * two tables 0 + 17) :=
  ⟨Tabled.always (source_sound tables detectors) h detectors, fun s => (program_always tables detectors h s).imp fun _ c => c.1⟩

/-- This is its machine code. The compiler is proved. -/
theorem machine : (with_tables [] 0).whole.words = [12035, 4206211, 8400771, 1171, 1299, 1427, 12591363, 2470067, 67144803, 984163, 12583023, 336494691, 4294872723, 4294905619, 16785539, 5624083, 2130099, 32551091, 302023267, 16785667, 5624211, 3211571, 2167059, 73987, 11620659, 1143059, 11604275, 2426163, 1410451, 4200591471, 1427, 20979971, 2470067, 201363043, 984163, 12583023, 202280547, 4294872723, 4294905619, 1555, 25174147, 11567283, 32551091, 201359459, 25174147, 11567283, 2134163, 42627, 25174147, 11567283, 1081491, 32551091, 134254179, 25174147, 11567283, 1081491, 2134163, 42755, 15118515, 33590883, 984163, 12583023, 101616227, 4294872723, 4294905619, 32944307, 100696675, 2527379, 42883, 1048851, 15798579, 2491955, 1476243, 4234145903, 10895539, 1093779, 33588323, 29368451, 11567283, 32551091, 33588835, 29368451, 11567283, 2134163, 42115, 4194415, 1410451, 4062179439, 322611, 1048723, 1048691, 147, 1048691] := by decide +kernel

/-- The program Lookup with the invariants for T, the errors that have happened. -/
def errors_text : Named.Proof :=
(.seq (.step (.seq (.set 1 (.num 0))
(.seq (.set 2 (.num 0))
(.set 3 (.num 0)))))
(.seq (.loop (.op .ltu (.var 3) (.size .detectors))
(.and (.eq (.var 2) (.sum 4 (.num 0) (.var 3) (.shl (.bit 0 (.var 4)) (.var 4))))
(.and (.«not» (.given (.op .ltu (.size .detectors) (.var 3))))
(.and (.le (.add (.sum 3 (.var 3) (.size .detectors) (.num 1)) (.sum 5 (.num 0) (.size .edges) (.add (.num 1) (.sumIn 8 (some false) (.var 5) (.num 1))))) (.turns ))
(.and (.all 4294967296 (.num 0) (.size .detectors) (.eq (.bit 0 (.var 4294967296)) (.xorIn 4294967297 (some true) (.var 4294967296) (.did (.var 4294967297)))))
(.eq (.var 1) (.num 0))))))
(.step (.seq (.set 2 (.op .add (.var 2) (.op .sll (.bit 0 (.var 3)) (.var 3))))
(.set 3 (.op .add (.var 3) (.num 1))))))
(.seq (.step (.set 5 (.num 0)))
(.seq (.loop (.op .ltu (.var 5) (.size .edges))
(.and (.eq (.var 1) (.xorTo 6 (.num 0) (.var 5) (.mul (.did (.var 6)) (.flips (.var 6)))))
(.and (.«not» (.given (.op .ltu (.size .edges) (.var 5))))
(.and (.le (.sum 5 (.var 5) (.size .edges) (.add (.num 1) (.sumIn 8 (some false) (.var 5) (.num 1)))) (.turns ))
(.and (.eq (.var 2) (.sum 4 (.num 0) (.var 3) (.shl (.bit 0 (.var 4)) (.var 4))))
(.and (.«not» (.given (.op .ltu (.size .detectors) (.var 3))))
(.and (.all 4294967296 (.num 0) (.size .detectors) (.eq (.bit 0 (.var 4294967296)) (.xorIn 4294967297 (some true) (.var 4294967296) (.did (.var 4294967297)))))
(.«not» (.given (.op .ltu (.var 3) (.size .detectors))))))))))
(.seq (.step (.set 7 (.num 0)))
(.seq (.each 9 10 8 false (.var 5)
(.and (.eq (.add (.var 7) (.sumIn 11 none (.num 0) (.shl (.num 1) (.var 11)))) (.sumIn 12 (some false) (.var 5) (.shl (.num 1) (.var 12))))
(.and (.le (.add (.sumIn 8 none (.num 0) (.num 1)) (.sum 5 (.add (.var 5) (.num 1)) (.size .edges) (.add (.num 1) (.sumIn 8 (some false) (.var 5) (.num 1))))) (.turns ))
(.and (.eq (.var 1) (.xorTo 6 (.num 0) (.var 5) (.mul (.did (.var 6)) (.flips (.var 6)))))
(.and (.«not» (.given (.op .ltu (.size .edges) (.var 5))))
(.and (.eq (.var 2) (.sum 4 (.num 0) (.var 3) (.shl (.bit 0 (.var 4)) (.var 4))))
(.and (.«not» (.given (.op .ltu (.size .detectors) (.var 3))))
(.and (.all 4294967296 (.num 0) (.size .detectors) (.eq (.bit 0 (.var 4294967296)) (.xorIn 4294967297 (some true) (.var 4294967296) (.did (.var 4294967297)))))
(.and (.«not» (.given (.op .ltu (.var 3) (.size .detectors))))
(.given (.op .ltu (.var 5) (.size .edges)))))))))))
(.step (.set 7 (.op .add (.var 7) (.op .sll (.num 1) (.var 8))))))
(.step (.seq (.ite (.op .ltu (.op .«xor» (.var 7) (.var 2)) (.num 1)) (.set 1 (.flips (.var 5))) .skip)
(.set 5 (.op .add (.var 5) (.num 1))))))))
(.step (.set 0 (.var 1)))))))

/-- It is the same program: `source` is what becomes of it. -/
theorem errors_source : Named.Compiles plan errors_text.cmd 0 source := by constructor <;> decide +kernel

/-- What the promise says about the errors, and what about the graph. -/
def Errors (B : Named.Board) (T : Choice) : Prop := B.graph.count T ≤ 1
def Fits (B : Named.Board) : Prop := B.detectors ≤ 32 ∧ (∀ x0 < B.graph.length, ¬ (B.ends x0) ≐ [] ∧ (∀ x1 < x0, ¬ (B.ends x0) ≐ (B.ends x1)))
instance {B : Named.Board} : Decidable (Fits B) := by unfold Fits; infer_instance

/-- This is the condition in the text, node by node: see `Value.holds` in `Meant.lean`. -/
theorem condition {B : Named.Board} {T : Choice} : written.corrected 1 B T ↔ Errors B T ∧ Fits B := by
  conditions written Errors Fits

/-- How many turns the loops take. -/
def needed (B : Named.Board) : Nat := ((.add (.sum 3 (.num 0) (.size .detectors) (.num 1)) (.sum 5 (.num 0) (.size .edges) (.add (.num 1) (.sumIn 8 (some false) (.var 5) (.num 1))))) : Named.Term).val B (Named.start 0) (Named.start 0)

set_option maxHeartbeats 4000000 in
/-- **The derivation**: each invariant is true at the start of its loop, stays true in every turn, and is enough at the end. -/
theorem errors_right (B : Named.Board) [B.Good] (T : Choice) (turns : Nat) (few : Errors B T) (fits : Fits B) (left : needed B ≤ turns)
    (word : turns < IR.size) :
    errors_text.needs B true (Named.given (B.graph.syndrome T) T turns) (fun σ => σ.var 0 = B.graph.observables T) ∧
    errors_text.pre B true (Named.given (B.graph.syndrome T) T turns) (fun σ => σ.var 0 = B.graph.observables T) (Named.start (B.graph.syndrome T) turns) := by
  unfold Errors at few
  unfold Fits at fits
  unfold needed at left
  derived errors_text B T few fits left

/-- Lookup ⊨ ∀ T, |T| ≤ 1 ∧ g.detectors ≤ 32 ∧ ∀ e < g.edges, g.ends[e] ≠ ∅ ∧ ∀ f < e, g.ends[e] ≠ g.ends[f]: { s = ∂T } ↦ { c = L(T) }, for every graph, if its loops may take as many turns as they need. -/
theorem corrects_errors {B : Named.Board} [B.Good] {turns : Nat} (left : needed B ≤ turns) (word : needed B < IR.size)
    (h : (with_tables (Named.tables plan B turns) B.detectors).sized = true) :
    (with_tables (Named.tables plan B turns) B.detectors).promising.Right B.graph (written.corrected 1 B) :=
  Named.corrected errors_source (by decide +kernel) (by decide +kernel)
    (fun B _ T turns few left word => errors_right B T turns (condition.1 few).1 (condition.1 few).2 left word) left word (source_sound _ _) h

/-- X on each of the seven qubits: the Z checks that see it, and whether it changes `Z̄(q)` -/
def board : Named.Board := ⟨[⟨1, [1], [0]⟩, ⟨1, [0, 1], [0]⟩, ⟨1, [0], [0]⟩, ⟨1, [0, 1, 2], []⟩, ⟨1, [0, 2], []⟩, ⟨1, [1, 2], []⟩, ⟨1, [2], []⟩], 3, 1⟩
/-- Its graph is that of the code: the three Z checks and `Z̄` are those of `before`, the state at the beginning. -/
theorem board_right : ∀ q < 7, (board.ends q = (List.range 3).filter fun i => ((Noise.CatStates.before.getD (3 + i) ([], ⟨0, false⟩)).1.any (·.qubit = q))) ∧
    board.flips q = ((Noise.CatStates.before.getD 6 ([], ⟨0, false⟩)).1.any (·.qubit = q)).toNat := by decide +kernel
instance : board.Good := ⟨by decide, by decide⟩
/-- The decoder for this code: its loops take 22 turns. -/
def tabled : Tabled := with_tables (Named.tables plan board 22) board.detectors
theorem sized : tabled.sized = true := by decide +kernel

/-- **From the promise**: `{ s = ∂T } ↦ { c = L(T) }` for no error and for each error on one qubit gives the answer for each of the eight syndromes. -/
theorem answers : Noise.CatStates.Answers tabled.decoder := by
  have right := corrects_errors (B := board) (turns := 22) (by decide +kernel) (by decide +kernel) sized
  have one (e : ℕ) (he : e < 8) : tabled.decoder (board.graph.syndrome fun i => i = e) = some (board.graph.observables fun i => i = e) := by
    refine (Tabled.answers_iff (source_sound _ _) sized).1 (right (fun i => i = e) (condition.2 ⟨?_, by decide +kernel⟩) ())
    show board.graph.count _ ≤ 1
    interval_cases e <;> decide
  have of (a b c : Bool) (e : ℕ) (he : e < 8) (h : Noise.CatStates.word a b c = board.graph.syndrome fun i => i = e) (h' : ((a || b || c) ^^ c).toNat = board.graph.observables fun i => i = e) :
      tabled.decoder (Noise.CatStates.word a b c) = some ((a || b || c) ^^ c).toNat := by rw [h, h', one e he]
  intro a b c
  cases a <;> cases b <;> cases c
  · exact of _ _ _ 7 (by decide) (by decide) (by decide)
  · exact of _ _ _ 6 (by decide) (by decide) (by decide)
  · exact of _ _ _ 0 (by decide) (by decide) (by decide)
  · exact of _ _ _ 5 (by decide) (by decide) (by decide)
  · exact of _ _ _ 2 (by decide) (by decide) (by decide)
  · exact of _ _ _ 4 (by decide) (by decide) (by decide)
  · exact of _ _ _ 1 (by decide) (by decide) (by decide)
  · exact of _ _ _ 3 (by decide) (by decide) (by decide)
end LogicalQ.Checked.Lookup
