import sys

import stim

d, r = int(sys.argv[1]), int(sys.argv[2])
c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=r).flattened()
ops, n, dets = [], 0, []
for i in c:
    q = [t.value for t in i.targets_copy()]
    if i.name in ("R", "H"):
        ops += [f".{i.name} {x}" for x in q]
    elif i.name == "CX":
        ops += [f".CX {a} {b}" for a, b in zip(q[::2], q[1::2])]
    elif i.name in ("M", "MR"):
        for x in q:
            ops.append(f".M {x} {n}")
            n += 1
            if i.name == "MR":
                ops.append(f".R {x}")
    elif i.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
        dets.append([n + t for t in q])
print(f"""import Born
open LerProof
set_option maxRecDepth 100000
def ops : List Op := [{", ".join(ops)}]
def sets : List (List Nat) := {[[n - x for x in s] for s in dets]}
def circuit : List ScalerCore.Clifford.Op := ops.filterMap Op.exact ++ sets.map .detector
theorem settled : ScalerCore.Clifford.check (circuit.map .op) = none := by decide +kernel
#print axioms settled""")
