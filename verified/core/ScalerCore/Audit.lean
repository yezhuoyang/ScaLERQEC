import Lean.Elab.Command
import Lean.Util.CollectAxioms
import ScalerCore.RefineCalls

/-!
# What the theorems about the kernels rest on

`#audit` prints the axioms of theorems, and is an error if one of them uses more than the three standard axioms of
Lean: no unfinished proof (`sorry`) and no trust in compiled code (`native_decide`).
-/

open Lean Elab Command in
elab "#audit " names:ident* : command => do
  for name in names do
    let axioms ← collectAxioms (← liftCoreM <| realizeGlobalConstNoOverloadWithInfo name)
    let extra := axioms.filter (· ∉ [``propext, ``Classical.choice, ``Quot.sound])
    unless extra.isEmpty do throwErrorAt name "{name.getId} depends on {extra}"
    logInfoAt name m!"{name.getId}: {axioms}"

namespace ScalerCore

-- MiniC: a program changes only what it assigns to, and keeps arrays of 32-bit numbers what they are. Lean may run it faster.
#audit MiniC.exec_frame MiniC.exec_valid MiniC.Stmt.exec_eq_run

-- The six kernels, and that the check of their preconditions is what it claims to be.
#audit Kernel.scatter_correct Kernel.draw_correct Kernel.sum_correct Kernel.dedupe_correct Kernel.apply_correct
  Kernel.weigh_correct Kernel.wellFormed_iff Kernel.runs_of_wellFormed

-- Output bits are parities of events.
#audit Model.bit_flip Model.bit_scatter Model.bit_apply Kernel.scatter_bits Kernel.apply_bits

-- Why the C++ code meets the preconditions.
#audit Kernel.Table.of_recount Kernel.Table.of_alias_table Kernel.draw_mem Kernel.sum_toNat Kernel.events_of_sum
  Kernel.dedupe_of_draw Kernel.apply_of_dedupe

-- Log ratios do not wrap.
#audit Kernel.weigh_toInt

end ScalerCore
