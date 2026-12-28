/-!
# Bare recursors

Every step of the kernel counts in the checks for large circuits.  The kernel evaluates a bare recursor in one step, but it
unfolds `if`, `cond`, `&&` and functions that are defined by pattern matching each time.
-/
namespace LerProof

/-- `if c then a else b`, as the bare recursor. -/
scoped syntax "if! " term:max " then " term " else " term : term
macro_rules | `(if! $c then $a else $b) => `(Bool.rec $b $a $c)

/-- `a` and `b`, as the bare recursor.  The kernel does not look at `b` if `a` is false. -/
scoped syntax:35 term:36 " &&! " term:35 : term
macro_rules | `($a &&! $b) => `(Bool.rec false $b $a)

end LerProof
