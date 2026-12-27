#include "riscv.hpp"

#include <algorithm>
#include <stdexcept>

#include "parallel.hpp"

namespace scaler {

// Results for register x0 go to a register that nobody reads.
static constexpr uint8_t nowhere = 32;

Processor::Processor(std::span<const uint32_t> code) {
    code_.reserve(code.size() + 1);
    for (size_t i = 0; i < code.size(); i++) code_.push_back(decode(code[i], i, code.size()));
    code_.push_back({bad, nowhere, 0, 0, 0});
}

Processor::Instruction Processor::decode(uint32_t w, size_t at, size_t size) {
    const uint32_t f = w >> 12 & 7, u = w >> 25;
    const auto d = static_cast<uint8_t>(w >> 7 & 31), a = static_cast<uint8_t>(w >> 15 & 31), b = static_cast<uint8_t>(w >> 20 & 31);
    const uint8_t to = d ? d : nowhere;
    const uint32_t k = static_cast<uint32_t>(static_cast<int32_t>(w) >> 20);
    const Instruction none{bad, nowhere, 0, 0, 0};
    const auto place = [&](int64_t bytes) {  // of the instruction that is so far away
        const int64_t target = static_cast<int64_t>(at) + bytes / 4;
        return static_cast<uint32_t>(target < 0 || target > static_cast<int64_t>(size) ? size : target);
    };
    switch (w & 127) {
        case 51: {
            static constexpr Kind plain[8] = {add, sll, lt, ltu, xor_, srl, or_, and_};
            if (u == 0) return {plain[f], to, a, b, 0};
            if (u == 32 && (f == 0 || f == 5)) return {f ? sra : sub, to, a, b, 0};
            if (u == 1 && f == 0) return {mul, to, a, b, 0};
            return none;
        }
        case 19: {
            static constexpr Kind plain[8] = {addi, slli, lti, ltui, xori, srli, ori, andi};
            if (f == 1 || f == 5) {
                if (u == 0) return {plain[f], to, a, 0, b};
                return u == 32 && f == 5 ? Instruction{srai, to, a, 0, b} : none;
            }
            return {plain[f], to, a, 0, k};
        }
        case 55: return {lui, to, 0, 0, w & 0xfffff000};
        case 3: return f == 2 ? Instruction{lw, to, a, 0, k} : none;
        case 35: return f == 2 ? Instruction{sw, nowhere, a, b, (k & ~31u) | d} : none;
        case 99: {
            const auto bytes = static_cast<int32_t>((k & 0xfffff000) | (d & 1u) << 11 | (u & 63) << 5 | (d & 30u));
            return f == 0 && bytes % 4 == 0 ? Instruction{beq, nowhere, a, b, place(bytes)} : none;
        }
        case 111: {
            const auto bytes = static_cast<int32_t>((k & 0xfff00000) | (w & 0xff000) | (w >> 20 & 1) << 11 | (w >> 20 & 0x7fe));
            return d == 0 && bytes % 4 == 0 ? Instruction{jump, nowhere, 0, 0, place(bytes)} : none;
        }
        case 115: return w == 0x00100073 ? Instruction{ebreak, nowhere, 0, 0, 0} : none;
        default: return none;
    }
}

Processor::Result Processor::run(std::span<uint32_t> memory, uint64_t limit) const {
    uint32_t x[33] = {};
    const Instruction* const code = code_.data();
    const Instruction* i = code;
    uint32_t* const mem = memory.data();
    const size_t room = memory.size();
    End end = End::limit;
    uint64_t left = limit;
    for (; left; left--) {
        switch (i->kind) {
            case add: x[i->d] = x[i->a] + x[i->b]; break;
            case sub: x[i->d] = x[i->a] - x[i->b]; break;
            case mul: x[i->d] = x[i->a] * x[i->b]; break;
            case and_: x[i->d] = x[i->a] & x[i->b]; break;
            case or_: x[i->d] = x[i->a] | x[i->b]; break;
            case xor_: x[i->d] = x[i->a] ^ x[i->b]; break;
            case sll: x[i->d] = x[i->a] << (x[i->b] & 31); break;
            case srl: x[i->d] = x[i->a] >> (x[i->b] & 31); break;
            case sra: x[i->d] = static_cast<uint32_t>(static_cast<int32_t>(x[i->a]) >> (x[i->b] & 31)); break;
            case ltu: x[i->d] = x[i->a] < x[i->b]; break;
            case lt: x[i->d] = static_cast<int32_t>(x[i->a]) < static_cast<int32_t>(x[i->b]); break;
            case addi: x[i->d] = x[i->a] + i->k; break;
            case andi: x[i->d] = x[i->a] & i->k; break;
            case ori: x[i->d] = x[i->a] | i->k; break;
            case xori: x[i->d] = x[i->a] ^ i->k; break;
            case slli: x[i->d] = x[i->a] << i->k; break;
            case srli: x[i->d] = x[i->a] >> i->k; break;
            case srai: x[i->d] = static_cast<uint32_t>(static_cast<int32_t>(x[i->a]) >> i->k); break;
            case ltui: x[i->d] = x[i->a] < i->k; break;
            case lti: x[i->d] = static_cast<int32_t>(x[i->a]) < static_cast<int32_t>(i->k); break;
            case lui: x[i->d] = i->k; break;
            case lw: {
                const uint32_t at = x[i->a] + i->k;
                if (at % 4 || at / 4 >= room) goto fault;
                x[i->d] = mem[at / 4];
                break;
            }
            case sw: {
                const uint32_t at = x[i->a] + i->k;
                if (at % 4 || at / 4 >= room) goto fault;
                mem[at / 4] = x[i->b];
                break;
            }
            case beq:
                if (x[i->a] != x[i->b]) break;
                i = code + i->k;
                continue;
            case jump: i = code + i->k; continue;
            case ebreak: end = End::stopped; goto done;
            default: goto fault;
        }
        i++;
    }
    goto done;
fault:
    end = End::fault;
done:
    Result out{end, limit - left, {}};
    for (int r = 1; r < 32; r++) out.reg[r] = x[r];
    return out;
}

void Processor::decode(std::span<const uint32_t> memory, size_t place, const uint8_t* det, size_t in, uint8_t* obs, size_t out,
                       uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const {
    if (place > memory.size() || (in + 3) / 4 > memory.size() - place) throw std::invalid_argument("the memory has no room for a syndrome");
    if (out > 4) throw std::invalid_argument("at most 32 observables are possible");
    constexpr uint64_t together = 64;
    parallel_for((shots + together - 1) / together, threads, [&] { return std::vector<uint32_t>(memory.size()); },
                 [&](std::vector<uint32_t>& own, uint64_t block) {
        for (uint64_t shot = block * together; shot < std::min(shots, (block + 1) * together); shot++) {
            std::copy(memory.begin(), memory.end(), own.begin());
            for (size_t i = 0; i < in; i++) own[place + i / 4] |= static_cast<uint32_t>(det[shot * in + i]) << i % 4 * 8;
            const Result r = run(own);
            verdict[shot] = judge(r);
            steps[shot] = r.steps;
            for (size_t i = 0; i < out; i++) obs[shot * out + i] = static_cast<uint8_t>(verdict[shot] == accepted ? r.reg[24] >> 8 * i : 0);
        }
    });
}

}  // namespace scaler
