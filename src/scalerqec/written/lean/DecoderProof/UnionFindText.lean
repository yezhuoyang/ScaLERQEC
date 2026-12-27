import DecoderProof.Loops
/-!
# The text of union-find, in parts

`cmd` is the program with names that Python makes of `union_find.decoder`.  The record of the decoder has a proof that it is the same.
Here it has a name for each part, so that `UnionFind.lean` can say what each part does.

Words: 1 `one`, 2 `two`, 3 `cluster`, 4 `odd`, 5 `grown`, 6 `rate`, 7 `degree`, 8 `link`.  Bits: 0 `s`, 9 the ghost `x`.
Variables: 1 `left`, 2 `out`, 25 the turns that `while left > 0` may still take, 9 `length`, 30 `v` in the last part.
-/
namespace DecoderProof.IR.Named.UnionFind

/-- The numbers of the nodes are below this.  The last one is the boundary. -/
def nodes : Size := .add .detectors (.num 1)
/-- A place in an array with an entry for each node. -/
def inside (i : Val) : Cmd := .check (.op .ltu i (.size nodes))
/-- The same, where it is known already. -/
def surely (i : Val) : Cmd := .known (.op .ltu i (.size nodes))
def next (i : Nat) : Cmd := .set i (.op .add (.var i) (.num 1))
def equal (a b : Val) : Val := .op .ltu (.op .xor a b) (.num 1)
def differ (a b : Val) : Val := .op .ltu (.num 0) (.op .xor a b)

/-- `one` and `two` get the ends of each edge. -/
def ends : Cmd := .loop (.op .ltu (.var 3) (.size .edges))
  (.seq (.word 1 (.var 3) (.size .detectors))
  (.seq (.word 2 (.var 3) (.size .detectors))
  (.seq (.each 5 6 4 false (.var 3)
    (.seq (.word 1 (.var 3) (.word 2 (.var 3)))
    (.word 2 (.var 3) (.var 4))))
  (next 3))))

/-- Each node is a cluster. -/
def clusters : Cmd := .loop (.op .ltu (.var 7) (.size nodes)) (.seq (.word 3 (.var 7) (.var 7)) (next 7))

/-- A cluster is odd if its detector fired. -/
def fired : Cmd := .loop (.op .ltu (.var 8) (.size .detectors))
  (.seq (inside (.var 8))
  (.seq (.word 4 (.var 8) (.bit 0 (.var 8)))
  (.seq (.set 1 (.op .add (.var 1) (.bit 0 (.var 8))))
  (next 8))))

/-- At how many ends each edge grows, and how far all can grow until one is full. -/
def rates : Cmd := .loop (.op .ltu (.var 10) (.size .edges))
  (.seq (.set 11 (.word 1 (.var 10)))
  (.seq (inside (.var 11))
  (.seq (.set 12 (.word 3 (.var 11)))
  (.seq (.set 13 (.word 2 (.var 10)))
  (.seq (inside (.var 13))
  (.seq (.set 14 (.word 3 (.var 13)))
  (.seq (.set 15 (.num 0))
  (.seq (.ite (differ (.var 12) (.var 14))
    (.seq (inside (.var 12))
    (.seq (inside (.var 14))
    (.set 15 (.op .add (.word 4 (.var 12)) (.word 4 (.var 14)))))) .skip)
  (.seq (.word 6 (.var 10) (.var 15))
  (.seq (.ite (.var 15)
    (.seq (.set 16 (.op .srl (.op .sub (.op .mul (.num 2) (.weight (.var 10))) (.word 5 (.var 10))) (.op .sub (.var 15) (.num 1))))
    (.ite (.op .ltu (.var 16) (.var 9)) (.set 9 (.var 16)) .skip)) .skip)
  (next 10)))))))))))

/-- The nodes of the cluster `i` go to the cluster `j`. -/
def relabel : Cmd := .loop (.op .ltu (.var 22) (.size .detectors))
  (.seq (inside (.var 22))
  (.seq (.ite (equal (.word 3 (.var 22)) (.var 20)) (.seq (surely (.var 22)) (.word 3 (.var 22) (.var 21))) .skip)
  (next 22)))

/-- The edge `e` is one more at the node in the variable `v`, and `then'` says how the program goes on. -/
def linked (v : Nat) (then' : Cmd → Cmd) : Cmd :=
  .seq (surely (.var v)) (.seq (surely (.var v)) (.seq (.word 7 (.var v) (.op .add (.word 7 (.var v)) (.num 1)))
  (.seq (surely (.var v)) (.seq (surely (.var v)) (then' (.word 8 (.var v) (.op .xor (.word 8 (.var v)) (.var 17))))))))

/-- The new cluster is odd if one of the two was, and it is not that of the boundary. -/
def parity (rest : Cmd) : Cmd :=
  .seq (inside (.var 20))
  (.seq (inside (.var 21))
  (.seq (.set 23 (.op .add (.word 4 (.var 20)) (.word 4 (.var 21))))
  (.seq (.set 24 (.op .and (.op .and (.var 23) (.num 1)) (.op .ltu (.var 21) (.size .detectors))))
  (.seq (.set 1 (.op .sub (.op .add (.var 1) (.var 24)) (.var 23)))
  (.seq (surely (.var 20)) (.seq (.word 4 (.var 20) (.num 0))
  (.seq (surely (.var 21)) (.seq (.word 4 (.var 21) (.var 24)) rest))))))))

/-- The full edge `e` joins the clusters `i` and `j`. -/
def join : Cmd :=
  .seq (.ite (equal (.var 20) (.size .detectors)) (.seq (.set 20 (.var 21)) (.set 21 (.size .detectors))) .skip)
  (.seq (.set 22 (.num 0))
  (.seq relabel
  (parity (linked 18 fun p => .seq p (linked 19 id)))))

/-- The edges grow, and those that are full join clusters. -/
def fill : Cmd := .loop (.op .ltu (.var 17) (.size .edges))
  (.seq (.ite (.word 6 (.var 17))
    (.seq (.word 5 (.var 17) (.op .add (.word 5 (.var 17)) (.op .mul (.word 6 (.var 17)) (.var 9))))
    (.seq (.set 18 (.word 1 (.var 17)))
    (.seq (.set 19 (.word 2 (.var 17)))
    (.seq (inside (.var 18))
    (.seq (.set 20 (.word 3 (.var 18)))
    (.seq (inside (.var 19))
    (.seq (.set 21 (.word 3 (.var 19)))
    (.ite (.op .and (equal (.word 5 (.var 17)) (.op .mul (.num 2) (.weight (.var 17)))) (differ (.var 20) (.var 21))) join .skip)))))))) .skip)
  (next 17))

/-- Clusters grow until none is odd. -/
def grow : Cmd := .loop (.op .ltu (.num 0) (.var 1))
  (.seq (.check (.var 25))
  (.seq (.set 25 (.op .sub (.var 25) (.num 1)))
  (.seq (.set 9 (.num 4294967295))
  (.seq (.set 10 (.num 0))
  (.seq rates
  (.seq (.check (.op .ltu (.var 9) (.num 4294967295)))
  (.seq (.set 17 (.num 0)) fill)))))))

/-- Whether the node is a leaf. -/
def isLeaf : Cmd :=
  .seq (.set 31 (.op .ltu (.var 30) (.size .detectors)))
  (.seq (.ite (.var 31) (.seq (inside (.var 30)) (.set 31 (equal (.word 7 (.var 30)) (.num 1)))) .skip)
  (.set 46 (.var 31)))

/-- The edge `e` of the leaf `v` leaves the forest. -/
def cut : Cmd :=
  .seq (.known (.op .ltu (.var 32) (.size .edges)))
  (.seq (.set 33 (.op .xor (.op .xor (.word 1 (.var 32)) (.word 2 (.var 32))) (.var 30)))
  (.seq (surely (.var 30))
  (.seq (.word 7 (.var 30) (.num 0))
  (.seq (inside (.var 33))
  (.seq (surely (.var 33))
  (.seq (.word 7 (.var 33) (.op .sub (.word 7 (.var 33)) (.num 1)))
  (.seq (surely (.var 33))
  (.seq (surely (.var 33))
  (.word 8 (.var 33) (.op .xor (.word 8 (.var 33)) (.var 32)))))))))))

/-- The ends of the edge `e` change their bit in `s`. -/
def toggle : Cmd := .each 37 38 36 false (.var 32) (.bit 43 44 0 (.var 36) (.op .xor (.bit 0 (.var 36)) (.num 1)))

/-- The edge `e` is in the correction. -/
def take : Cmd :=
  .seq (.known (.op .ltu (.var 32) (.size .edges)))
  (.seq (.set 2 (.op .xor (.var 2) (.flips (.var 32))))
  (.seq (.seq (.known (.op .ltu (.var 32) (.size .edges))) (.known (.op .ltu (.var 32) (.size .edges))))
  (.seq (.ghost (.bit 34 35 9 (.var 32) (.op .xor (.bit 9 (.var 32)) (.num 1))))
  (.seq (.known (.op .ltu (.var 32) (.size .edges)))
  toggle))))

/-- The edge `e` is in the correction if its leaf needs it. -/
def choose : Cmd := .ite (.bit 0 (.var 30)) take .skip

/-- From a leaf to the next one. -/
def walk : Cmd := .loop (.var 46)
  (.seq (.seq (.check (.var 45)) (.set 45 (.op .sub (.var 45) (.num 1))))
  (.seq (.seq (inside (.var 30)) (.seq (.set 32 (.word 8 (.var 30))) (.check (.op .ltu (.var 32) (.size .edges)))))
  (.seq cut
  (.seq (.check (.op .ltu (.var 30) (.size .detectors)))
  (.seq choose
  (.seq (.set 30 (.var 33)) isLeaf))))))

/-- The forest loses its leaves. -/
def peel : Cmd := .loop (.op .ltu (.var 26) (.size .detectors))
  (.seq (.seq (.set 30 (.var 26)) (.seq (.set 45 (.size .detectors)) isLeaf))
  (.seq walk
  (next 26)))

/-- Nothing is left of the syndrome. -/
def done : Cmd := .loop (.op .ltu (.var 47) (.size .detectors)) (.seq (.check (.op .ltu (.bit 0 (.var 47)) (.num 1))) (next 47))

def cmd : Cmd :=
  .seq (.set 1 (.num 0)) (.seq (.set 2 (.num 0))
  (.seq (.seq (.set 3 (.num 0)) (.seq ends (.seq (.set 7 (.num 0)) (.seq clusters (.seq (.set 8 (.num 0)) (.seq fired
    (.seq (.set 25 (.size .detectors)) (.seq grow (.set 26 (.num 0))))))))))
  (.seq peel
  (.seq (.set 47 (.num 0)) (.seq done (.set 0 (.var 2)))))))

end DecoderProof.IR.Named.UnionFind
