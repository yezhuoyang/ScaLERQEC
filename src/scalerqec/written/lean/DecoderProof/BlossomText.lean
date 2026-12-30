import DecoderProof.Loops
/-!
# The text of the matching decoder, in parts

`cmd` is the program with names that Python makes of `blossom.decoder`, with a name for each loop.  The record of the decoder has a proof that it is
the same.

Words: 1 `one`, 2 `two`, 3 `node`, 4 `far`, 5 `way`, 6 `cost`, 7 `flips`, 8 `slack`, 9 `high`, 10 `row`, 11 `mate`, 12 `mark`, 14 `new`.
Bits: 0 `s`, 13 `side`.  Variables: 5 `k`, 7 `i`, 30 `r`, 42 `opened`, 43 `least`, 44 `a`, 45 `b`, 68 `old`, 77 `go`, 78 `c`, 103 `d`, 126 `out`.
-/
namespace DecoderProof.IR.Named

/-- One statement after the other. -/
def seqs : List Cmd → Cmd
  | [] => .skip
  | [p] => p
  | p :: l => .seq p (seqs l)

/-- `for x < k max n`: `lim` is `k` at the start, and `cnt` counts the turns that are left. -/
def upTo (x lim cnt : Nat) (body : List Cmd) : Cmd := .loop (.op .ltu (.var x) (.var lim))
  (.seq (.check (.var cnt)) (.seq (.set cnt (.op .sub (.var cnt) (.num 1))) (seqs (body ++ [.set x (.op .add (.var x) (.num 1))]))))

/-- **What the program has room for**: at most `cap` nodes, and paths that are shorter than `long`. -/
class Limits where
  cap : Nat
  long : Nat
  some_cap : 0 < cap
  /-- So there is room for the boundary after an odd number of detectors. -/
  even_cap : cap % 2 = 0
  /-- The number of a pair is a word. -/
  cells : cap * cap < 4294967296
  /-- So are the slacks. -/
  heights : 4 * (cap * long) + 2 * long < 4294967296
export Limits (cap long)

namespace Blossom
variable [Limits]

/-- The ends of each edge. -/
def ends.body : List Cmd := [
  (.word 1 (.var 1) (.size .detectors)),
  (.word 2 (.var 1) (.size .detectors)),
  (.each 3 4 2 false (.var 1) (seqs [(.word 1 (.var 1) (.word 2 (.var 1))), (.word 2 (.var 1) (.var 2))])),
  (.set 1 (.op .add (.var 1) (.num 1)))]
def ends : Cmd := .loop (.op .ltu (.var 1) (.size .edges)) (seqs ends.body)

/-- The nodes that are to be paired. -/
def fired.body : List Cmd := [
  (.ite (.bit 0 (.var 6)) (seqs [(.check (.op .ltu (.var 5) (.num cap))), (.word 3 (.var 5) (.var 6)), (.set 5 (.op .add (.var 5) (.num 1)))]) .skip),
  (.set 6 (.op .add (.var 6) (.num 1)))]
def fired : Cmd := .loop (.op .ltu (.var 6) (.size .detectors)) (seqs fired.body)

/-- No node is reached. -/
def clear.body : List Cmd := [
  (.word 4 (.var 11) (.num long)),
  (.set 11 (.op .add (.var 11) (.num 1)))]
def clear : Cmd := .loop (.op .ltu (.var 11) (.size (.add .detectors (.num 1)))) (seqs clear.body)

/-- Each edge once: can its farther end be reached on it? -/
def relax.body : List Cmd := [
  (.set 14 (.word 1 (.var 13))),
  (.set 15 (.word 2 (.var 13))),
  (.check (.op .ltu (.var 15) (.size (.add .detectors (.num 1))))),
  (.check (.op .ltu (.var 14) (.size (.add .detectors (.num 1))))),
  (.ite (.op .ltu (.word 4 (.var 15)) (.word 4 (.var 14))) (seqs [(.set 14 (.word 2 (.var 13))), (.set 15 (.word 1 (.var 13)))]) .skip),
  (.check (.op .ltu (.var 15) (.size (.add .detectors (.num 1))))),
  (.check (.op .ltu (.var 14) (.size (.add .detectors (.num 1))))),
  (.ite (.op .ltu (.weight (.var 13)) (.op .sub (.word 4 (.var 15)) (.word 4 (.var 14)))) (seqs [(.known (.op .ltu (.var 15) (.size (.add .detectors (.num 1))))), (.known (.op .ltu (.var 14) (.size (.add .detectors (.num 1))))), (.word 4 (.var 15) (.op .add (.word 4 (.var 14)) (.weight (.var 13)))), (.known (.op .ltu (.var 15) (.size (.add .detectors (.num 1))))), (.known (.op .ltu (.var 14) (.size (.add .detectors (.num 1))))), (.word 5 (.var 15) (.op .«xor» (.word 5 (.var 14)) (.flips (.var 13)))), (.set 12 (.num 1))]) .skip),
  (.set 13 (.op .add (.var 13) (.num 1)))]
def relax : Cmd := .loop (.op .ltu (.var 13) (.size .edges)) (seqs relax.body)

/-- As long as something changes. -/
def rounds.body : List Cmd := [
  (.check (.var 16)),
  (.set 16 (.op .sub (.var 16) (.num 1))),
  (.set 12 (.num 0)),
  (.set 13 (.num 0)),
  relax]
def rounds : Cmd := .loop (.var 12) (seqs rounds.body)

/-- What the pairs of the node cost. -/
def costs.body : List Cmd := [
  (.ite (.op .ltu (.var 7) (.var 17)) (seqs [(.check (.op .ltu (.var 17) (.num cap))), (.set 20 (.word 3 (.var 17))), (.check (.op .ltu (.var 20) (.size (.add .detectors (.num 1))))), (.set 21 (.word 4 (.var 20))), (.known (.op .ltu (.var 17) (.num cap))), (.set 22 (.word 3 (.var 17))), (.check (.op .ltu (.var 22) (.size (.add .detectors (.num 1))))), (.set 23 (.word 5 (.var 22))), (.set 24 (.op .add (.op .mul (.num cap) (.var 7)) (.var 17))), (.check (.op .ltu (.var 24) (.num (cap * cap)))), (.word 6 (.var 24) (.var 21)), (.set 25 (.op .add (.op .mul (.num cap) (.var 7)) (.var 17))), (.check (.op .ltu (.var 25) (.num (cap * cap)))), (.word 8 (.var 25) (.op .mul (.num 2) (.var 21))), (.set 26 (.op .add (.op .mul (.num cap) (.var 17)) (.var 7))), (.check (.op .ltu (.var 26) (.num (cap * cap)))), (.word 8 (.var 26) (.op .mul (.num 2) (.var 21))), (.set 27 (.op .add (.op .mul (.num cap) (.var 7)) (.var 17))), (.check (.op .ltu (.var 27) (.num (cap * cap)))), (.word 7 (.var 27) (.var 23))]) .skip)]
def costs : Cmd := upTo 17 18 19 costs.body

/-- The shortest paths from each node. -/
def paths.body : List Cmd := [
  (.check (.op .ltu (.var 7) (.num cap))),
  (.set 10 (.word 3 (.var 7))),
  (.set 11 (.num 0)),
  clear,
  (.check (.op .ltu (.var 10) (.size (.add .detectors (.num 1))))),
  (.word 4 (.var 10) (.num 0)),
  (.known (.op .ltu (.var 10) (.size (.add .detectors (.num 1))))),
  (.word 5 (.var 10) (.num 0)),
  (.set 12 (.num 1)),
  (.set 16 (.size (.add .detectors (.num 2)))),
  rounds,
  (.set 18 (.var 5)),
  (.set 17 (.num 0)),
  (.set 19 (.num cap)),
  costs,
  (.known (.op .ltu (.var 7) (.num cap))),
  (.word 11 (.var 7) (.var 7)),
  (.set 28 (.op .mul (.num (cap + 1)) (.var 7))),
  (.check (.op .ltu (.var 28) (.num (cap * cap)))),
  (.word 10 (.var 28) (.var 7)),
  (.set 29 (.op .mul (.num (cap + 1)) (.var 7))),
  (.check (.op .ltu (.var 29) (.num (cap * cap)))),
  (.word 9 (.var 29) (.num 1))]
def paths : Cmd := upTo 7 8 9 paths.body

/-- The part of `r` for the row of another node. -/
def copy.body : List Cmd := [
  (.set 40 (.op .add (.op .mul (.num cap) (.var 30)) (.var 37))),
  (.check (.op .ltu (.var 40) (.num (cap * cap)))),
  (.ite (.op .ltu (.word 9 (.var 40)) (.num 1)) (seqs [(.set 41 (.op .add (.op .mul (.num cap) (.var 33)) (.var 37))), (.check (.op .ltu (.var 41) (.num (cap * cap)))), (.check (.op .ltu (.var 37) (.num cap))), (.word 10 (.var 41) (.word 11 (.var 37)))]) .skip)]
def copy : Cmd := upTo 37 38 39 copy.body

/-- Only the blossom of `r` is reached. -/
def restart.body : List Cmd := [
  (.check (.op .ltu (.var 33) (.num cap))),
  (.word 12 (.var 33) (.num 0)),
  (.set 36 (.op .add (.op .mul (.num cap) (.var 30)) (.var 33))),
  (.check (.op .ltu (.var 36) (.num (cap * cap)))),
  (.ite (.word 9 (.var 36)) (seqs [(.known (.op .ltu (.var 33) (.num cap))), (.word 12 (.var 33) (.op .add (.var 30) (.num 2))), (.set 38 (.var 5)), (.set 37 (.num 0)), (.set 39 (.num cap)), copy]) .skip)]
def restart : Cmd := upTo 33 34 35 restart.body

/-- All partners of `u`. -/
def scanRow.body : List Cmd := [
  (.set 53 (.op .add (.op .mul (.num cap) (.var 46)) (.var 50))),
  (.check (.op .ltu (.var 53) (.num (cap * cap)))),
  (.set 54 (.word 9 (.var 53))),
  (.check (.op .ltu (.var 50) (.num cap))),
  (.set 55 (.word 12 (.var 50))),
  (.ite (.op .«and» (.op .«and» (.op .«and» (.op .ltu (.op .«xor» (.var 49) (.num 1)) (.num 1)) (.op .ltu (.num 0) (.op .«xor» (.var 46) (.var 50)))) (.op .ltu (.num 0) (.var 54))) (.op .«xor» (.op .ltu (.var 43) (.var 54)) (.num 1))) (seqs [(.set 43 (.var 54)), (.set 42 (.num 1))]) .skip),
  (.ite (.op .«and» (.op .«and» (.op .ltu (.num 1) (.var 49)) (.op .ltu (.num 0) (.op .«xor» (.var 55) (.num 1)))) (.op .ltu (.num 0) (.op .«xor» (.var 55) (.var 49)))) (seqs [(.set 56 (.op .add (.op .mul (.num cap) (.var 46)) (.var 50))), (.check (.op .ltu (.var 56) (.num (cap * cap)))), (.set 57 (.op .srl (.word 8 (.var 56)) (.op .ltu (.num 1) (.var 55)))), (.ite (.op .ltu (.var 57) (.var 43)) (seqs [(.set 43 (.var 57)), (.set 44 (.var 46)), (.set 45 (.var 50)), (.set 42 (.num 0))]) .skip)]) .skip)]
def scanRow : Cmd := upTo 50 51 52 scanRow.body

/-- How far the heights can change. -/
def scan.body : List Cmd := [
  (.check (.op .ltu (.var 46) (.num cap))),
  (.set 49 (.word 12 (.var 46))),
  (.set 51 (.var 5)),
  (.set 50 (.num 0)),
  (.set 52 (.num cap)),
  scanRow]
def scan : Cmd := upTo 46 47 48 scan.body

/-- All partners of `u`. -/
def raiseRow.body : List Cmd := [
  (.set 65 (.op .add (.op .mul (.num cap) (.var 58)) (.var 62))),
  (.check (.op .ltu (.var 65) (.num (cap * cap)))),
  (.set 66 (.word 9 (.var 65))),
  (.check (.op .ltu (.var 62) (.num cap))),
  (.set 67 (.word 12 (.var 62))),
  (.ite (.op .«or» (.op .ltu (.num 0) (.var 66)) (.op .«and» (.op .ltu (.num 1) (.var 61)) (.op .ltu (.op .«xor» (.var 61) (.var 67)) (.num 1)))) (seqs [(.ite (.op .ltu (.num 1) (.var 61)) (seqs [(.known (.op .ltu (.var 65) (.num (cap * cap)))), (.word 9 (.var 65) (.op .add (.var 66) (.var 43)))]) .skip), (.ite (.op .«and» (.op .ltu (.op .«xor» (.var 61) (.num 1)) (.num 1)) (.op .ltu (.num 0) (.op .«xor» (.var 58) (.var 62)))) (seqs [(.known (.op .ltu (.var 65) (.num (cap * cap)))), (.word 9 (.var 65) (.op .sub (.var 66) (.var 43)))]) .skip)]) (seqs [(.known (.op .ltu (.var 65) (.num (cap * cap)))), (.known (.op .ltu (.var 65) (.num (cap * cap)))), (.word 8 (.var 65) (.op .sub (.op .add (.word 8 (.var 65)) (.op .mul (.var 43) (.op .add (.op .ltu (.op .«xor» (.var 61) (.num 1)) (.num 1)) (.op .ltu (.op .«xor» (.var 67) (.num 1)) (.num 1))))) (.op .mul (.var 43) (.op .add (.op .ltu (.num 1) (.var 61)) (.op .ltu (.num 1) (.var 67))))))]))]
def raiseRow : Cmd := upTo 62 63 64 raiseRow.body

/-- The heights and the slacks change. -/
def raise.body : List Cmd := [
  (.check (.op .ltu (.var 58) (.num cap))),
  (.set 61 (.word 12 (.var 58))),
  (.set 63 (.var 5)),
  (.set 62 (.num 0)),
  (.set 64 (.num cap)),
  raiseRow]
def raise : Cmd := upTo 58 59 60 raise.body

/-- The nodes on the side of `b`. -/
def around.body : List Cmd := [
  (.set 72 (.op .add (.op .mul (.num cap) (.var 45)) (.var 69))),
  (.check (.op .ltu (.var 72) (.num (cap * cap)))),
  (.set 73 (.word 9 (.var 72))),
  (.check (.op .ltu (.var 69) (.num cap))),
  (.set 74 (.word 12 (.var 69))),
  (.known (.op .ltu (.var 69) (.num cap))),
  (.bit 75 76 13 (.var 69) (.op .«or» (.op .ltu (.num 0) (.var 73)) (.op .«and» (.op .ltu (.num 0) (.var 68)) (.op .ltu (.op .«xor» (.var 74) (.var 68)) (.num 1)))))]
def around : Cmd := upTo 69 70 71 around.body

/-- The row of `a`, and on the side of `b` that of `b`. -/
def join.body : List Cmd := [
  (.check (.op .ltu (.var 79) (.num cap))),
  (.ite (.bit 13 (.var 79)) (seqs [(.known (.op .ltu (.var 79) (.num cap))), (.set 82 (.op .add (.op .mul (.num cap) (.var 45)) (.var 79))), (.check (.op .ltu (.var 82) (.num (cap * cap)))), (.word 14 (.var 79) (.word 10 (.var 82)))]) (seqs [(.set 83 (.op .add (.op .mul (.num cap) (.var 44)) (.var 79))), (.check (.op .ltu (.var 83) (.num (cap * cap)))), (.set 84 (.word 10 (.var 83))), (.known (.op .ltu (.var 79) (.num cap))), (.word 14 (.var 79) (.var 84)), (.check (.op .ltu (.var 84) (.num cap))), (.ite (.bit 13 (.var 84)) (.set 78 (.var 79)) .skip)]))]
def join : Cmd := upTo 79 80 81 join.body

/-- The new matching. -/
def store.body : List Cmd := [
  (.check (.op .ltu (.var 85) (.num cap))),
  (.known (.op .ltu (.var 85) (.num cap))),
  (.word 11 (.var 85) (.word 14 (.var 85)))]
def store : Cmd := upTo 85 86 87 store.body

/-- The row of a node that is outer now. -/
def spreadRow.body : List Cmd := [
  (.set 95 (.op .add (.op .mul (.num cap) (.var 78)) (.var 92))),
  (.check (.op .ltu (.var 95) (.num (cap * cap)))),
  (.ite (.op .ltu (.word 9 (.var 95)) (.num 1)) (seqs [(.set 96 (.op .add (.op .mul (.num cap) (.var 88)) (.var 92))), (.check (.op .ltu (.var 96) (.num (cap * cap)))), (.check (.op .ltu (.var 92) (.num cap))), (.word 10 (.var 96) (.word 14 (.var 92)))]) .skip)]
def spreadRow : Cmd := upTo 92 93 94 spreadRow.body

/-- The rows of the blossom of `c`. -/
def spread.body : List Cmd := [
  (.set 91 (.op .add (.op .mul (.num cap) (.var 78)) (.var 88))),
  (.check (.op .ltu (.var 91) (.num (cap * cap)))),
  (.ite (.word 9 (.var 91)) (seqs [(.set 93 (.var 5)), (.set 92 (.num 0)), (.set 94 (.num cap)), spreadRow]) .skip)]
def spread : Cmd := upTo 88 89 90 spread.body

/-- The blossom of `c` goes to the side of `b`. -/
def take.body : List Cmd := [
  (.set 100 (.op .add (.op .mul (.num cap) (.var 78)) (.var 97))),
  (.check (.op .ltu (.var 100) (.num (cap * cap)))),
  (.ite (.word 9 (.var 100)) (seqs [(.check (.op .ltu (.var 97) (.num cap))), (.bit 101 102 13 (.var 97) (.num 1))]) .skip)]
def take : Cmd := upTo 97 98 99 take.body

/-- The next blossom on the way. -/
def find.body : List Cmd := [
  (.set 107 (.op .add (.op .mul (.num cap) (.var 45)) (.var 104))),
  (.check (.op .ltu (.var 107) (.num (cap * cap)))),
  (.set 108 (.word 10 (.var 107))),
  (.check (.op .ltu (.var 104) (.num cap))),
  (.check (.op .ltu (.var 108) (.num cap))),
  (.ite (.op .ltu (.bit 13 (.var 104)) (.bit 13 (.var 108))) (seqs [(.known (.op .ltu (.var 104) (.num cap))), (.set 103 (.word 12 (.var 104)))]) .skip)]
def find : Cmd := upTo 104 105 106 find.body

/-- It goes to the side of `b`. -/
def takeNext.body : List Cmd := [
  (.check (.op .ltu (.var 109) (.num cap))),
  (.ite (.op .ltu (.op .«xor» (.word 12 (.var 109)) (.var 103)) (.num 1)) (seqs [(.known (.op .ltu (.var 109) (.num cap))), (.bit 112 113 13 (.var 109) (.num 1))]) .skip)]
def takeNext : Cmd := upTo 109 110 111 takeNext.body

/-- The whole side is one outer blossom. -/
def close.body : List Cmd := [
  (.check (.op .ltu (.var 114) (.num cap))),
  (.ite (.bit 13 (.var 114)) (seqs [(.known (.op .ltu (.var 114) (.num cap))), (.word 12 (.var 114) (.var 103))]) .skip)]
def close : Cmd := upTo 114 115 116 close.body

/-- One more inner blossom, and one more outer one. -/
def grow.body : List Cmd := [
  (.check (.op .ltu (.var 117) (.num cap))),
  (.ite (.bit 13 (.var 117)) (seqs [(.known (.op .ltu (.var 117) (.num cap))), (.word 12 (.var 117) (.num 1))]) .skip),
  (.set 120 (.op .add (.op .mul (.num cap) (.var 78)) (.var 117))),
  (.check (.op .ltu (.var 120) (.num (cap * cap)))),
  (.ite (.word 9 (.var 120)) (seqs [(.known (.op .ltu (.var 117) (.num cap))), (.word 12 (.var 117) (.op .add (.var 78) (.num 2)))]) .skip)]
def grow : Cmd := upTo 117 118 119 grow.body

/-- Around the cycle from `b` to `a`. -/
def walk.body : List Cmd := [
  (.check (.var 121)),
  (.set 121 (.op .sub (.var 121) (.num 1))),
  (.set 78 (.var 5)),
  (.set 80 (.var 5)),
  (.set 79 (.num 0)),
  (.set 81 (.num cap)),
  join,
  (.check (.op .ltu (.var 44) (.num cap))),
  (.word 14 (.var 44) (.var 45)),
  (.known (.op .ltu (.var 45) (.num cap))),
  (.word 14 (.var 45) (.var 44)),
  (.ite (.op .ltu (.op .«xor» (.var 78) (.var 5)) (.num 1)) (seqs [(.set 86 (.var 5)), (.set 85 (.num 0)), (.set 87 (.num cap)), store, (.set 77 (.num 0))]) (seqs [(.set 89 (.var 5)), (.set 88 (.num 0)), (.set 90 (.num cap)), spread, (.ite (.var 68) (seqs [(.set 98 (.var 5)), (.set 97 (.num 0)), (.set 99 (.num cap)), take, (.set 103 (.num 0)), (.set 105 (.var 5)), (.set 104 (.num 0)), (.set 106 (.num cap)), find, (.set 110 (.var 5)), (.set 109 (.num 0)), (.set 111 (.num cap)), takeNext, (.known (.op .ltu (.var 44) (.num cap))), (.ite (.bit 13 (.var 44)) (seqs [(.set 115 (.var 5)), (.set 114 (.num 0)), (.set 116 (.num cap)), close, (.set 77 (.num 0))]) .skip)]) (seqs [(.set 118 (.var 5)), (.set 117 (.num 0)), (.set 119 (.num cap)), grow, (.set 77 (.num 0))]))]))]
def walk : Cmd := .loop (.var 77) (seqs walk.body)

/-- Until `r` has a partner or a blossom opens. -/
def search.body : List Cmd := [
  (.check (.var 122)),
  (.set 122 (.op .sub (.var 122) (.num 1))),
  (.set 43 (.num 4294967295)),
  (.set 44 (.num 0)),
  (.set 45 (.num 0)),
  (.set 47 (.var 5)),
  (.set 46 (.num 0)),
  (.set 48 (.num cap)),
  scan,
  (.check (.op .ltu (.var 43) (.num 4294967295))),
  (.ite (.var 43) (seqs [(.set 59 (.var 5)), (.set 58 (.num 0)), (.set 60 (.num cap)), raise]) .skip),
  (.ite (.op .ltu (.var 42) (.num 1)) (seqs [(.check (.op .ltu (.var 45) (.num cap))), (.set 68 (.word 12 (.var 45))), (.set 70 (.var 5)), (.set 69 (.num 0)), (.set 71 (.num cap)), around, (.set 77 (.num 1)), (.set 121 (.num cap)), walk]) .skip),
  (.known (.op .ltu (.var 30) (.num cap))),
  (.set 123 (.op .«and» (.op .ltu (.op .«xor» (.word 11 (.var 30)) (.var 30)) (.num 1)) (.op .ltu (.var 42) (.num 1))))]
def search : Cmd := .loop (.var 123) (seqs search.body)

/-- Until `r` has a partner. -/
def phases.body : List Cmd := [
  (.check (.var 124)),
  (.set 124 (.op .sub (.var 124) (.num 1))),
  (.set 34 (.var 5)),
  (.set 33 (.num 0)),
  (.set 35 (.num cap)),
  restart,
  (.set 42 (.num 0)),
  (.set 122 (.num cap)),
  (.known (.op .ltu (.var 30) (.num cap))),
  (.set 123 (.op .«and» (.op .ltu (.op .«xor» (.word 11 (.var 30)) (.var 30)) (.num 1)) (.op .ltu (.var 42) (.num 1)))),
  search,
  (.known (.op .ltu (.var 30) (.num cap))),
  (.set 125 (.op .ltu (.op .«xor» (.word 11 (.var 30)) (.var 30)) (.num 1)))]
def phases : Cmd := .loop (.var 125) (seqs phases.body)

/-- Each node gets a partner. -/
def stages.body : List Cmd := [
  (.set 124 (.num cap)),
  (.check (.op .ltu (.var 30) (.num cap))),
  (.set 125 (.op .ltu (.op .«xor» (.word 11 (.var 30)) (.var 30)) (.num 1))),
  phases]
def stages : Cmd := upTo 30 31 32 stages.body

/-- The paths of all pairs. -/
def answer.body : List Cmd := [
  (.check (.op .ltu (.var 127) (.num cap))),
  (.set 130 (.word 11 (.var 127))),
  (.ite (.op .ltu (.var 127) (.var 130)) (seqs [(.set 131 (.op .add (.op .mul (.num cap) (.var 127)) (.var 130))), (.check (.op .ltu (.var 131) (.num (cap * cap)))), (.check (.op .ltu (.word 6 (.var 131)) (.num long))), (.set 132 (.op .add (.op .mul (.num cap) (.var 127)) (.var 130))), (.check (.op .ltu (.var 132) (.num (cap * cap)))), (.set 126 (.op .«xor» (.var 126) (.word 7 (.var 132))))]) .skip)]
def answer : Cmd := upTo 127 128 129 answer.body

/-- The whole program. -/
def cmd.body : List Cmd := [
  (.set 1 (.num 0)),
  ends,
  (.set 5 (.num 0)),
  (.set 6 (.num 0)),
  fired,
  (.ite (.op .«and» (.var 5) (.num 1)) (seqs [(.check (.op .ltu (.var 5) (.num cap))), (.word 3 (.var 5) (.size .detectors)), (.set 5 (.op .add (.var 5) (.num 1)))]) .skip),
  (.set 8 (.var 5)),
  (.set 7 (.num 0)),
  (.set 9 (.num cap)),
  paths,
  (.set 31 (.var 5)),
  (.set 30 (.num 0)),
  (.set 32 (.num cap)),
  stages,
  (.set 126 (.num 0)),
  (.set 128 (.var 5)),
  (.set 127 (.num 0)),
  (.set 129 (.num cap)),
  answer,
  (.set 0 (.var 126))]
def cmd : Cmd := seqs cmd.body

end Blossom
end DecoderProof.IR.Named
