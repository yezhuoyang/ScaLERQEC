import ScalerCore.Gates

/-! # Printing the gate table as the C header `QEPG/engine/scaler_gates.h` -/

namespace ScalerCore.Clifford

/-- One line of the C table. A one-qubit gate has no images of `X₂` and `Z₂`; the header has zeros there. -/
def Gate.row (g : Gate) : String :=
  let image := (List.range 4).map fun i => toString (g.image.getD i 0)
  s!"  \{\"{g.name}\", {g.qubits}, \{{String.intercalate ", " image}}, {g.negative}},\n"

def gatesHeader : String :=
"/* scaler_gates.h: how every unitary Stim gate acts on Pauli operators.
 *
 * image[i] is U P U^-1 for generator P = X1, Z1, X2, Z2 (i = 0 .. 3), as a set of the same
 * generators: bit 0 is X1, bit 1 is Z1, bit 2 is X2, bit 3 is Z2; X and Z on one qubit mean Y.
 * Bit i of `negative` is set if that image carries a minus sign.
 */
#ifndef SCALER_GATES_H
#define SCALER_GATES_H
#include <stdint.h>

typedef struct {
  const char *name;
  uint8_t qubits;
  uint8_t image[4];
  uint8_t negative;
} scaler_gate;

static const scaler_gate scaler_gates[] = {
" ++ String.join (table.map Gate.row) ++ "};

#endif
"

end ScalerCore.Clifford
