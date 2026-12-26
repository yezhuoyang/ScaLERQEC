/* scaler_gates.h: how every unitary Stim gate acts on Pauli operators.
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
  {"CX", 2, {5, 2, 4, 10}, 0},
  {"CXSWAP", 2, {5, 8, 1, 10}, 0},
  {"CY", 2, {13, 2, 6, 10}, 0},
  {"CZ", 2, {9, 2, 6, 8}, 0},
  {"CZSWAP", 2, {6, 8, 9, 2}, 0},
  {"C_NXYZ", 1, {3, 1, 0, 0}, 3},
  {"C_NZYX", 1, {2, 3, 0, 0}, 3},
  {"C_XNYZ", 1, {3, 1, 0, 0}, 1},
  {"C_XYNZ", 1, {3, 1, 0, 0}, 2},
  {"C_XYZ", 1, {3, 1, 0, 0}, 0},
  {"C_ZNYX", 1, {2, 3, 0, 0}, 2},
  {"C_ZYNX", 1, {2, 3, 0, 0}, 1},
  {"C_ZYX", 1, {2, 3, 0, 0}, 0},
  {"H", 1, {2, 1, 0, 0}, 0},
  {"H_NXY", 1, {3, 2, 0, 0}, 3},
  {"H_NXZ", 1, {2, 1, 0, 0}, 3},
  {"H_NYZ", 1, {1, 3, 0, 0}, 3},
  {"H_XY", 1, {3, 2, 0, 0}, 2},
  {"H_YZ", 1, {1, 3, 0, 0}, 1},
  {"I", 1, {1, 2, 0, 0}, 0},
  {"II", 2, {1, 2, 4, 8}, 0},
  {"ISWAP", 2, {14, 8, 11, 2}, 0},
  {"ISWAP_DAG", 2, {14, 8, 11, 2}, 5},
  {"S", 1, {3, 2, 0, 0}, 0},
  {"SQRT_X", 1, {1, 3, 0, 0}, 2},
  {"SQRT_XX", 2, {1, 7, 4, 13}, 10},
  {"SQRT_XX_DAG", 2, {1, 7, 4, 13}, 0},
  {"SQRT_X_DAG", 1, {1, 3, 0, 0}, 0},
  {"SQRT_Y", 1, {2, 1, 0, 0}, 1},
  {"SQRT_YY", 2, {14, 13, 11, 7}, 5},
  {"SQRT_YY_DAG", 2, {14, 13, 11, 7}, 10},
  {"SQRT_Y_DAG", 1, {2, 1, 0, 0}, 2},
  {"SQRT_ZZ", 2, {11, 2, 14, 8}, 0},
  {"SQRT_ZZ_DAG", 2, {11, 2, 14, 8}, 5},
  {"SWAP", 2, {4, 8, 1, 2}, 0},
  {"SWAPCX", 2, {4, 10, 5, 2}, 0},
  {"S_DAG", 1, {3, 2, 0, 0}, 1},
  {"X", 1, {1, 2, 0, 0}, 2},
  {"XCX", 2, {1, 6, 4, 9}, 0},
  {"XCY", 2, {1, 14, 5, 9}, 0},
  {"XCZ", 2, {1, 10, 5, 8}, 0},
  {"Y", 1, {1, 2, 0, 0}, 3},
  {"YCX", 2, {5, 6, 4, 11}, 0},
  {"YCY", 2, {13, 14, 7, 11}, 0},
  {"YCZ", 2, {9, 10, 7, 8}, 0},
  {"Z", 1, {1, 2, 0, 0}, 1},
};

#endif
