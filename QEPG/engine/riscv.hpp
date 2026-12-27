// A processor for the machine code of proved decoders.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace scaler {

// Executes RV32IM instructions, exactly those that Machine.lean in the library DecoderProof describes, and does the same as `Machine.run`
// there: the code is apart from the data, the data memory holds whole words from the address zero on, and everything starts at the
// first instruction with all registers zero. The processor stops at `ebreak`. The compiler that makes the code is proved; this class
// is only tested.
class Processor {
  public:
    enum class End : uint8_t {
        stopped,  // at ebreak
        fault,    // outside the memory or the code, or an instruction that is not one of these
        limit     // it took too many instructions
    };
    struct Result {
        End end;
        uint64_t steps;  // instructions, without the last one
        std::array<uint32_t, 32> reg;
    };

    enum Verdict : uint8_t {
        accepted,  // the program stopped with a one in x1, and its answer is in x24
        refused,   // with a zero in x1
        broken     // it did not stop at its end: this cannot happen if this class is right
    };
    static Verdict judge(const Result& r) { return r.end != End::stopped ? broken : r.reg[1] == 1 ? accepted : refused; }

    explicit Processor(std::span<const uint32_t> code);
    Result run(std::span<uint32_t> memory, uint64_t limit = UINT64_MAX) const;

    // Decodes bit-packed syndromes of `in` bytes. Every shot starts with `memory`, and with the syndrome in the words from `place` on.
    // The answers have `out` <= 4 bytes and are zero without the verdict `accepted`. `steps` gets the number of instructions.
    void decode(std::span<const uint32_t> memory, size_t place, const uint8_t* det, size_t in, uint8_t* obs, size_t out,
                uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const;

  private:
    enum Kind : uint8_t {
        add, sub, mul, and_, or_, xor_, sll, srl, sra, ltu, lt,
        addi, andi, ori, xori, slli, srli, srai, ltui, lti,
        lui, lw, sw, beq, jump, ebreak, bad
    };
    struct Instruction {
        Kind kind;
        uint8_t d, a, b;
        uint32_t k;  // the constant, or the number of the instruction to which a branch goes
    };
    static Instruction decode(uint32_t word, size_t at, size_t size);
    std::vector<Instruction> code_;  // with one more that is bad, for jumps to the outside
};

}  // namespace scaler
