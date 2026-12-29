import DecoderProof.BlossomTurns
import DecoderProof.Renamed
/-!
# The text of the decoder for color codes, in parts

`Color.cmd` is the program with names that Python makes of `color.decoder`.  Its two matchings for each color are the text of `Blossom` with other numbers for
the variables (`inner`), and with the bits `fire` in place of the syndrome.

Words: those of `BlossomText.lean`.  Bits: 0 `s`, 13 `side`, 15 `fire`, 16 `used`, 17 `at`.  Variables: 5 `det`, 6 `own`, 7 `v`, 8 `kind`, 13 `best`, 14 `out`, 15 `color`, 19 `layer`,
28 `k`, 149 `i`, 152 `j`, 160 `v`, 161 `pick`, 162 `next`, 172 `w`, 173 `c`; the variable `x` of `Blossom` is `x + 23`.
-/
namespace DecoderProof.IR.Named

/-- 0 and 15 change places. -/
def swapped (a : Nat) : Nat := if a = 0 then 15 else if a = 15 then 0 else a

theorem swapped_inj {x y : Nat} (h : swapped x = swapped y) : x = y := by
  unfold swapped at h; repeat' split at h
  all_goals omega

/-- `Blossom` inside of another decoder: its variable `x` is `x + n`, and its syndrome is the array 15 of bits. -/
def inside (n : Nat) : Renaming where
  var x := x + n
  word a := a
  bit := swapped
  var_inj := Nat.add_right_cancel
  word_inj := id
  bit_inj := swapped_inj

/-- The names of the matchings. -/
def inner : Renaming := inside 23
/-- The names of the paths that are gone back. -/
def again : Renaming := inside 143

namespace Color
variable [Limits]
open Blossom

/-- The three nodes of each detector: detector `i` has the color `i % 3`. -/
def spots.body : List Cmd := [
  .check (.op .ltu (.var 5) (.size .detectors)),
  .set 8 (.op .«and» (.var 7) (.num 7)),
  .ite (.op .ltu (.var 8) (.num 3))
    (seqs [.known (.op .ltu (.var 5) (.size .detectors)), .bit 9 10 17 (.var 7) (.op .«and» (.bit 0 (.var 5)) (.op .ltu (.num 0) (.op .«xor» (.var 8) (.var 6))))])
    (seqs [.known (.op .ltu (.var 5) (.size .detectors)), .bit 11 12 17 (.var 7) (.op .«and» (.bit 0 (.var 5)) (.op .ltu (.op .«xor» (.var 8) (.op .add (.var 6) (.num 4))) (.num 1)))]),
  .ite (.op .ltu (.op .«xor» (.var 8) (.num 7)) (.num 1)) (seqs [.set 5 (.op .add (.var 5) (.num 1)), .set 6 (.op .add (.var 6) (.num 1)),
    .ite (.op .ltu (.op .«xor» (.var 6) (.num 3)) (.num 1)) (.set 6 (.num 0)) .skip]) .skip,
  .set 7 (.op .add (.var 7) (.num 1))]
def spots : Cmd := .loop (.op .ltu (.var 7) (.size .detectors)) (seqs spots.body)

/-- No edge is used. -/
def wipe.body : List Cmd := [.bit 17 18 16 (.var 16) (.num 0), .set 16 (.op .add (.var 16) (.num 1))]
def wipe : Cmd := .loop (.op .ltu (.var 16) (.size .edges)) (seqs wipe.body)

/-- The detectors of this layer and color. -/
def fire.body : List Cmd := [
  .bit 21 22 15 (.var 20) (.op .«and» (.bit 17 (.var 20)) (.op .ltu (.op .«xor» (.op .«and» (.var 20) (.num 7)) (.op .add (.op .mul (.num 4) (.var 19)) (.var 15))) (.num 1))),
  .set 20 (.op .add (.var 20) (.num 1))]
def fire : Cmd := .loop (.op .ltu (.var 20) (.size .detectors)) (seqs fire.body)

/-- The pairs that the first matching has found. -/
def toggle.body : List Cmd := [
  .ite (.bit 16 (.var 23)) (seqs [.set 24 (.flips (.var 23)), .ite (.op .ltu (.var 24) (.size .detectors)) (seqs [.known (.op .ltu (.var 24) (.size .detectors)),
    .known (.op .ltu (.var 24) (.size .detectors)), .bit 25 26 15 (.var 24) (.op .sub (.num 1) (.bit 15 (.var 24)))]) .skip]) .skip,
  .set 23 (.op .add (.var 23) (.num 1))]
def toggle : Cmd := .loop (.op .ltu (.var 23) (.size .edges)) (seqs toggle.body)

/-- `slack`, `high` and `row` are 0 again. -/
def empty.body : List Cmd := [.word 8 (.var 27) (.num 0), .word 9 (.var 27) (.num 0), .word 10 (.var 27) (.num 0), .set 27 (.op .add (.var 27) (.num 1))]
def empty : Cmd := .loop (.op .ltu (.var 27) (.num (cap * cap))) (seqs empty.body)

/-- An edge that goes back from `v` on a shortest path. -/
def edge.body : List Cmd := [
  .set 164 (.word 1 (.var 163)),
  .set 165 (.word 2 (.var 163)),
  .ite (.op .ltu (.op .«xor» (.var 165) (.var 160)) (.num 1)) (seqs [.set 165 (.var 164), .set 164 (.var 160)]) .skip,
  .set 166 (.op .ltu (.op .«xor» (.var 164) (.var 160)) (.num 1)),
  .ite (.var 166) (seqs [.check (.op .ltu (.var 165) (.size (.add .detectors (.num 1)))), .check (.op .ltu (.var 160) (.size (.add .detectors (.num 1)))),
    .set 166 (.op .ltu (.word 4 (.var 165)) (.word 4 (.var 160)))]) .skip,
  .set 167 (.var 166),
  .ite (.var 167) (seqs [.check (.op .ltu (.var 160) (.size (.add .detectors (.num 1)))), .check (.op .ltu (.var 165) (.size (.add .detectors (.num 1)))),
    .set 167 (.op .ltu (.op .«xor» (.weight (.var 163)) (.op .sub (.word 4 (.var 160)) (.word 4 (.var 165)))) (.num 1))]) .skip,
  .ite (.var 167) (seqs [.set 161 (.var 163), .set 162 (.var 165)]) .skip,
  .set 163 (.op .add (.var 163) (.num 1))]
def edge : Cmd := .loop (.op .ltu (.var 163) (.size .edges)) (seqs edge.body)

/-- Back to the start of the path. -/
def back.body : List Cmd := [
  .check (.var 170),
  .set 170 (.op .sub (.var 170) (.num 1)),
  .set 161 (.size .edges),
  .set 162 (.var 160),
  .set 163 (.num 0),
  edge,
  .check (.op .ltu (.var 161) (.size .edges)),
  .known (.op .ltu (.var 161) (.size .edges)),
  .known (.op .ltu (.var 161) (.size .edges)),
  .bit 168 169 16 (.var 161) (.op .sub (.num 1) (.bit 16 (.var 161))),
  .set 160 (.var 162),
  .known (.op .ltu (.var 149) (.num cap)),
  .set 171 (.op .ltu (.num 0) (.op .«xor» (.var 160) (.word 3 (.var 149))))]
def back : Cmd := .loop (.var 171) (seqs back.body)

/-- The shortest paths from the node in the variable 10: these are lines of `Blossom`. -/
def short : List Cmd := (paths.body.drop 3).take 8
/-- The same from `node[i]`. -/
def once : List Cmd := [.set 153 (.word 3 (.var 149)), .set 154 (.num 0)] ++ short.map (Cmd.renamed again)

/-- The edges of the path from a node to its partner. -/
def path : List Cmd := .known (.op .ltu (.var 149) (.num cap)) :: once ++ [
  .check (.op .ltu (.var 152) (.num cap)),
  .set 160 (.word 3 (.var 152)),
  .check (.op .ltu (.var 160) (.size (.add .detectors (.num 1)))),
  .check (.op .ltu (.word 4 (.var 160)) (.num long)),
  .set 170 (.size (.add .detectors (.num 1))),
  .known (.op .ltu (.var 149) (.num cap)),
  .set 171 (.op .ltu (.num 0) (.op .«xor» (.var 160) (.word 3 (.var 149)))),
  back]

/-- The same for all pairs. -/
def walks.body : List Cmd := [
  .check (.op .ltu (.var 149) (.num cap)),
  .set 152 (.word 11 (.var 149)),
  .ite (.op .ltu (.var 149) (.var 152)) (seqs path) .skip]
def walks : Cmd := upTo 149 150 151 walks.body

/-- What the pairs weigh and flip. -/
def sums.body : List Cmd := [
  .check (.op .ltu (.var 174) (.num cap)),
  .set 177 (.word 11 (.var 174)),
  .ite (.op .ltu (.var 174) (.var 177)) (seqs [
    .set 178 (.op .add (.op .mul (.num cap) (.var 174)) (.var 177)), .check (.op .ltu (.var 178) (.num (cap * cap))), .check (.op .ltu (.word 6 (.var 178)) (.num long)),
    .set 179 (.op .add (.op .mul (.num cap) (.var 174)) (.var 177)), .check (.op .ltu (.var 179) (.num (cap * cap))), .set 172 (.op .add (.var 172) (.word 6 (.var 179))),
    .set 180 (.op .add (.op .mul (.num cap) (.var 174)) (.var 177)), .check (.op .ltu (.var 180) (.num (cap * cap))), .set 173 (.op .«xor» (.var 173) (.word 7 (.var 180)))]) .skip]
def sums : Cmd := upTo 174 175 176 sums.body

/-- What is to be matched in this layer. -/
def nodes : List Cmd := [.set 20 (.num 0), fire, .set 23 (.num 0), toggle, .set 27 (.num 0), empty]
/-- A lightest matching: `Blossom`, up to its answer. -/
def matching : List Cmd := (part_2 ++ part_3 ++ part_4).map (Cmd.renamed inner)
/-- After the first layer. -/
def first : List Cmd := [.set 150 (.var 28), .set 149 (.num 0), .set 151 (.num cap), walks]
/-- After the second layer. -/
def second : List Cmd := [.set 172 (.num 0), .set 173 (.num 0), .set 175 (.var 28), .set 174 (.num 0), .set 176 (.num cap), sums,
  .ite (.op .ltu (.var 172) (.var 13)) (seqs [.set 13 (.var 172), .set 14 (.var 173)]) .skip]

/-- Both layers. -/
def layers.body : List Cmd := nodes ++ matching ++ [.ite (.op .ltu (.var 19) (.num 1)) (seqs first) (seqs second), .set 19 (.op .add (.var 19) (.num 1))]
def layers : Cmd := .loop (.op .ltu (.var 19) (.num 2)) (seqs layers.body)

/-- All colors. -/
def colors.body : List Cmd := [.set 16 (.num 0), wipe, .set 19 (.num 0), layers, .set 15 (.op .add (.var 15) (.num 1))]
def colors : Cmd := .loop (.op .ltu (.var 15) (.num 3)) (seqs colors.body)

/-- The whole program. -/
def cmd.body : List Cmd := [.set 1 (.num 0), ends, .set 5 (.num 0), .set 6 (.num 0), .set 7 (.num 0), spots, .set 13 (.num 4294967295), .set 14 (.num 0), .set 15 (.num 0), colors, .set 0 (.var 14)]
def cmd : Cmd := seqs cmd.body

end Color
end DecoderProof.IR.Named
