import ScalerCore.MiniC

/-!
# The sampling kernels

The kernels turn random 64-bit words into detector and observable flips of a noisy Clifford circuit.
They work on *fault events*: independent draws of a column (a set of flipped output bits) from a fixed
distribution. How a noise model becomes such a distribution, and why the result is exact, is proved in
`verified/prob`.

* `scatter` draws a whole chunk of shots at once. The number of events in the chunk comes from a count
  table, and every event picks a uniformly random shot and a column. This is the Monte Carlo kernel.
* `draw`, `sum`, `dedupe`, `apply` and `weigh` do the same job shot by shot, and keep the drawn events
  in memory. They serve sampling with a prescribed number of events per shot, channels whose outcomes
  exclude each other, and importance weights.

Data layout:

* An **alias table** has a power of two `2^k` of slots, `1 ≤ k ≤ 24`. Slot `s` is one word
  `threshold · 2^24 + alias`. A random word selects the slot with its top `k` bits
  (`shift = 64 - k`) and compares its low 40 bits with the threshold. Every outcome therefore has a
  probability that is an exact multiple of `2^-(k+40)`.
* A **column** `c` is `stride` pairs `(wd[c·stride+j], mk[c·stride+j])`: XOR the mask `mk` into word
  `wd` of the shot's row. Padding has mask 0.
* A **row** of `out` is `words` 64-bit words. The kernels XOR into `out`; the caller clears it first.
-/

set_option linter.constructorNameAsVariable false

namespace ScalerCore.Kernel

open ScalerCore.MiniC

/-- Scalar variables: parameters first, then locals. (`n` is a local of `scatter`.) -/
inductive V
  | n | lo | shift | cshift | smask | shots | words | stride | epoch | null
  | s0 | s1 | s2 | s3 | x | r | t | sl | z | m
  | i | k | j | e | c | g | p | w | q | base | total
  deriving DecidableEq, Repr

/-- Arrays: all are parameters. -/
inductive A
  | st | tab | ctab | wd | mk | out | dst | cnt | ev | grp | stamp | lw | res
  deriving DecidableEq, Repr

/-- Element types. -/
def ty : A → Ty
  | .st | .tab | .ctab | .mk | .out | .stamp | .lw | .res => .u64
  | .wd | .dst | .cnt | .ev | .grp => .u32

instance : Coe V (Exp V) := ⟨Exp.var⟩
instance (n : Nat) : OfNat (Exp V) n := ⟨Exp.lit (UInt64.ofNat n)⟩
instance : Add (Exp V) := ⟨.bin .add⟩
instance : Sub (Exp V) := ⟨.bin .sub⟩
instance : Mul (Exp V) := ⟨.bin .mul⟩
instance : XorOp (Exp V) := ⟨.bin .xor⟩
instance : AndOp (Exp V) := ⟨.bin .and⟩
instance : OrOp (Exp V) := ⟨.bin .or⟩
instance : HShiftLeft (Exp V) (Exp V) (Exp V) := ⟨.bin .shl⟩
instance : HShiftRight (Exp V) (Exp V) (Exp V) := ⟨.bin .shr⟩

/-- One step of xoshiro256++: the output goes to `r`, the state stays in `s0 … s3`. -/
def rngStep : Stmt V A := block [
  .asgn .x (V.s0 + V.s3),
  .asgn .r ((((V.x : Exp V) <<< (23 : Exp V)) ||| ((V.x : Exp V) >>> (41 : Exp V))) + V.s0),
  .asgn .t ((V.s1 : Exp V) <<< (17 : Exp V)),
  .asgn .s2 ((V.s2 : Exp V) ^^^ V.s0),
  .asgn .s3 ((V.s3 : Exp V) ^^^ V.s1),
  .asgn .s1 ((V.s1 : Exp V) ^^^ V.s2),
  .asgn .s0 ((V.s0 : Exp V) ^^^ V.s3),
  .asgn .s2 ((V.s2 : Exp V) ^^^ V.t),
  .asgn .s3 (((V.s3 : Exp V) <<< (45 : Exp V)) ||| ((V.s3 : Exp V) >>> (19 : Exp V)))]

/-- Load and store the generator state. -/
def loadRng : Stmt V A := block [
  .load .s0 .st 0, .load .s1 .st 1, .load .s2 .st 2, .load .s3 .st 3]
def storeRng : Stmt V A := block [
  .store .st 0 V.s0, .store .st 1 V.s1, .store .st 2 V.s2, .store .st 3 V.s3]

/-- `c := ` the outcome of alias table `tab` for the random word in `r`. Branch-free. -/
def pick (tab : A) (shift : V) : Stmt V A := block [
  .asgn .sl ((V.r : Exp V) >>> (shift : Exp V)),
  .load .z tab V.sl,
  .asgn .m ((0 : Exp V) -
    .bin .lt ((V.r : Exp V) &&& (0xffffffffff : Exp V)) ((V.z : Exp V) >>> (24 : Exp V))),
  .asgn .c (((V.sl : Exp V) &&& (V.m : Exp V)) |||
    (((V.z : Exp V) &&& (0xffffff : Exp V)) &&& ((V.m : Exp V) ^^^ (0xffffffffffffffff : Exp V))))]

/-- XOR column `c` into the row that starts at word `base`. -/
def flip : Stmt V A := .seq (.asgn .p ((V.c : Exp V) * V.stride))
  (.loop .j V.stride (block [
    .load .w .wd (V.p + V.j),
    .load .z .mk (V.p + V.j),
    .asgn .w (V.base + V.w),
    .load .q .out V.w,
    .store .out V.w ((V.q : Exp V) ^^^ V.z)]))

/-- Draw `lo + ctab` events, and XOR each into a uniformly random one of the `smask + 1` rows.
The slot, the row and the threshold comparison use disjoint bits of the same random word. -/
def scatter : Stmt V A := block [
  loadRng,
  rngStep, pick .ctab .cshift, .asgn .n (V.lo + V.c),
  .loop .i V.n (block [
    rngStep, pick .tab .shift,
    .asgn .base ((((V.r : Exp V) >>> (40 : Exp V)) &&& V.smask) * V.words),
    flip]),
  storeRng]

/-- `dst[i] := lo + (alias draw from tab)` for `i < n`. -/
def draw : Stmt V A := block [
  loadRng,
  .loop .i V.n (block [rngStep, pick .tab .shift, .store .dst V.i (V.lo + V.c)]),
  storeRng]

/-- `res[0] := cnt[0] + … + cnt[shots-1]` -/
def sum : Stmt V A := block [
  .asgn .total 0,
  .loop .i V.shots (.seq (.load .n .cnt V.i) (.asgn .total (V.total + V.n))),
  .store .res 0 V.total]

/-- Run `body` for every event, with its shot in `i`, its position in `e` and its column in `c`.
The events of shot 0 come first, then those of shot 1, and so on; shot `i` has `cnt[i]` of them. -/
def forEvents (before body after : Stmt V A) : Stmt V A := .seq (.asgn .e 0)
  (.loop .i V.shots (block [
    before,
    .load .n .cnt V.i,
    .loop .k V.n (block [.load .c .ev V.e, body, .asgn .e (V.e + 1)]),
    after]))

/-- Keep only the first event of each group in each shot; replace later ones by the column `null`.
Group 0 means "no group". `stamp[g]` remembers `epoch + 1 +` the last shot in which `g` occurred. -/
def dedupe : Stmt V A := forEvents (.asgn .t (V.epoch + V.i + 1)) (block [
  .load .g .grp V.c,
  .load .z .stamp V.g,
  .store .stamp V.g ((V.t : Exp V) * .bin .lt 0 V.g),
  .asgn .m ((0 : Exp V) - .bin .lt V.z V.t),
  .store .ev V.e (((V.c : Exp V) &&& (V.m : Exp V)) |||
    ((V.null : Exp V) &&& ((V.m : Exp V) ^^^ (0xffffffffffffffff : Exp V))))]) .skip

/-- XOR every event's column into its shot's row. -/
def apply : Stmt V A := forEvents (.asgn .base ((V.i : Exp V) * V.words)) flip .skip

/-- `res[i] := ` the sum over the events of shot `i` of `lw[column]`, modulo `2^64`. -/
def weigh : Stmt V A := forEvents (.asgn .total 0)
  (.seq (.load .z .lw V.c) (.asgn .total (V.total + V.z))) (.store .res V.i V.total)

/-! ### The functions that are printed -/

/-- A kernel function: name, C comment, array and scalar parameters, body. -/
structure Fn where
  name : String
  doc : String
  arrays : List A
  scalars : List V
  body : Stmt V A

def fns : List Fn := [
  ⟨"scatter", "Draw lo + ctab events; XOR each event's column into a random one of smask + 1 rows.",
    [.st, .ctab, .tab, .wd, .mk, .out], [.cshift, .lo, .shift, .smask, .words, .stride], scatter⟩,
  ⟨"draw", "dst[i] = lo + (draw from tab) for i < n.", [.st, .tab, .dst], [.shift, .lo, .n], draw⟩,
  ⟨"sum", "res[0] = cnt[0] + ... + cnt[shots - 1].", [.cnt, .res], [.shots], sum⟩,
  ⟨"dedupe", "Replace all but the first event of each group in each shot by column null.",
    [.cnt, .grp, .stamp, .ev], [.shots, .epoch, .null], dedupe⟩,
  ⟨"apply", "XOR every event's column into its shot's row.",
    [.cnt, .ev, .wd, .mk, .out], [.shots, .words, .stride], apply⟩,
  ⟨"weigh", "res[i] = sum of lw[column] over the events of shot i, modulo 2^64.",
    [.cnt, .ev, .lw, .res], [.shots], weigh⟩]

end ScalerCore.Kernel
