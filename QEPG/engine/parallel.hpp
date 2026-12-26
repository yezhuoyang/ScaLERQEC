#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace scaler {

// While parallel_for works, the thread that called it runs this up to 20 times a second. If it throws an exception, the work ends.
// The Python module looks for Ctrl-C here.
inline void (*between_items)() = [] {};

// Run work(state, item) for item = 0 .. items-1 on `threads` threads, each with its own state = make_state().
// threads = 0 chooses the number. A thread takes about 0.1 ms to start, in which a small code gives 50,000 shots, so
// the first item is done and timed alone. If the rest takes W and a thread costs c, then T threads need about
// W / T + c T, which is smallest for T = sqrt(W / c).
template <class MakeState, class Work>
void parallel_for(uint64_t items, unsigned threads, const MakeState& make_state, const Work& work) {
    if (items == 0) return;
    auto mine = make_state();
    std::atomic<uint64_t> next{0};
    if (threads == 0) {
        const auto start = std::chrono::steady_clock::now();
        work(mine, next++);
        const std::chrono::duration<double> one = std::chrono::steady_clock::now() - start;
        const double useful = std::sqrt(one.count() * static_cast<double>(items - 1) / 1.5e-4);
        threads = static_cast<unsigned>(std::clamp(useful, 1.0, std::max(1.0, 1.0 * std::thread::hardware_concurrency())));
    }
    threads = static_cast<unsigned>(std::min<uint64_t>(threads, items - next));

    std::exception_ptr error;
    std::mutex mutex;
    const auto loop = [&](const auto& state, const auto& after) {  // state() gives the state of this thread
        try {
            auto&& s = state();
            for (uint64_t i; (i = next.fetch_add(1)) < items; after()) work(s, i);
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!error) error = std::current_exception();
            next = items;
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads);
    try {
        for (unsigned t = 1; t < threads; t++) pool.emplace_back([&] { loop(make_state, [] {}); });
    } catch (const std::system_error&) {  // the system refuses more threads: go on with fewer
    }
    auto last = std::chrono::steady_clock::now();
    loop([&]() -> auto& { return mine; }, [&] {
        const auto now = std::chrono::steady_clock::now();
        if (now - last < std::chrono::milliseconds(50)) return;
        last = now;
        between_items();
    });
    for (std::thread& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace scaler
