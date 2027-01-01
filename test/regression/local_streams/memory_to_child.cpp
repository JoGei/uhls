#include "Vmemory_stream.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef SEQUENTIAL
#define SEQUENTIAL 0
#endif

struct Bench {
    Vmemory_stream d;
    std::array<uint32_t, 8> words{};
    const std::array<unsigned, 4> addresses{3, 0, 6, 2};
    uint32_t random = 1, response_data = 0, held_address = 0;
    unsigned requests = 0, responses = 0, starts = 0, cycle = 0;
    unsigned fast = 0, stalled = 0, delayed = 0;
    int delay = 0;
    bool pending = false, request_held = false, slow = false;
    bool stop_requests = false, stop_responses = false;

    void check(bool okay, const std::string &message) {
        if (!okay) throw std::runtime_error("cycle " + std::to_string(cycle) + ": " + message);
    }
    unsigned next() { random = random * 1664525u + 1013904223u; return random; }
    void settle() { d.clk = 0; d.eval(); }
    Bench() {
        d.clk = 0; d.rst = 0; d.req_valid = 0; d.resp_ready = 0; d.bias = 0;
        d.stream_start_valid = 0; d.stream_start_data = 1;
        d.mem_memory_req_ready = 0; d.mem_memory_resp_valid = 0; d.mem_memory_rdata = 0;
    }
    void tick() {
        d.mem_memory_req_ready = !d.rst && !pending && !stop_requests && (!slow || next() % 3 == 0);
        d.mem_memory_resp_valid = 0; d.mem_memory_rdata = 0xdeadbeefu;
        if (!d.rst && pending) {
            if (delay > 0) { --delay; ++delayed; }
            if (!stop_responses && delay == 0) {
                d.mem_memory_resp_valid = 1; d.mem_memory_rdata = response_data;
            }
        }
        settle();
        int offered_delay = 0;
        if (!d.rst && !pending && d.mem_memory_req_valid && d.mem_memory_req_ready) {
            check(d.mem_memory_addr < words.size(), "out-of-range element address");
            offered_delay = slow ? next() % 8 : 0;
            if (!offered_delay && !stop_responses) {
                d.mem_memory_resp_valid = 1; d.mem_memory_rdata = words[d.mem_memory_addr];
            }
            settle();
        }
        bool start = false;
        if (d.rst) {
            check(!d.req_ready && !d.resp_valid && !d.mem_memory_req_valid &&
                  !d.mem_memory_resp_ready && !d.stream_start_ready, "reset exposed a transfer");
        } else {
            if (request_held)
                check(d.mem_memory_req_valid && d.mem_memory_addr == held_address &&
                      !d.mem_memory_write && d.mem_memory_be == 15, "stalled request changed");
            request_held = d.mem_memory_req_valid && !d.mem_memory_req_ready;
            held_address = d.mem_memory_addr; stalled += request_held;
            const bool request = d.mem_memory_req_valid && d.mem_memory_req_ready;
            const bool response = d.mem_memory_resp_valid && d.mem_memory_resp_ready;
            check(!response || pending || request, "response without an accepted memory request");
            if (request) {
                check(!pending && requests < addresses.size(), "extra or overlapping memory request");
                check(d.mem_memory_addr == addresses[requests] && !d.mem_memory_write &&
                      d.mem_memory_be == 15, "memory effect order or payload changed");
                response_data = words[d.mem_memory_addr]; ++requests;
                pending = true; delay = offered_delay;
                if (response) ++fast;
            }
            if (response) {
                check(d.mem_memory_rdata == response_data, "memory response changed before capture");
                pending = false; ++responses;
            }
            check(requests >= responses && requests - responses <= 1, "memory capacity exceeded");
            start = d.stream_start_valid && d.stream_start_ready;
            starts += start;
            check(starts <= 1, "child consumed its start token twice");
        }
        d.clk = 1; d.eval(); d.clk = 0; d.eval(); ++cycle;
        if (start) d.stream_start_valid = 0;
    }
    void reset() {
        d.rst = 1; d.req_valid = 1; d.resp_ready = 1; d.stream_start_valid = 1;
        tick(); tick();
        requests = responses = starts = 0; pending = request_held = false; delay = 0;
        stop_requests = stop_responses = false;
        d.rst = 0; d.req_valid = 0; d.resp_ready = 0; d.stream_start_valid = 0;
        d.mem_memory_resp_valid = 0; d.mem_memory_req_ready = 0; settle();
        check(d.req_ready && !d.resp_valid, "reset did not restore idle");
    }
    uint32_t prepare(unsigned seed, bool randomized) {
        requests = responses = starts = 0; pending = request_held = false;
        random = seed; slow = randomized;
        for (auto &word : words) word = next() ^ 0x8910abcd;
        d.bias = next();
        const uint32_t expected = words[3] + 2u * words[0] + 3u * words[6] + 5u * words[2] + d.bias;
        check(d.req_ready && !d.resp_valid, "request not admitted");
        d.req_valid = 1; tick(); d.req_valid = 0;
        d.bias ^= 0xffffffffu; // Child must see the captured invocation argument.
        return expected;
    }
    void fill_and_block() {
        for (int wait = 0; wait < 500 && (responses < 2 || !d.stream_start_ready); ++wait) tick();
        check(responses == 2 && d.stream_start_ready, "child was not started alongside memory producer");
        // The depth-one FIFO holds the first token. The second push is blocked,
        // so the third memory load must not bypass it while the child waits.
        for (int wait = 0; wait < 24; ++wait) {
            tick(); check(requests == 2 && !d.resp_valid, "full local FIFO failed to backpressure parent");
        }
    }
    void finish(uint32_t expected) {
        d.stream_start_valid = 1;
        for (int wait = 0; wait < 1500 && !d.resp_valid; ++wait) tick();
        check(d.resp_valid && d.result == expected, "memory-fed child produced a wrong or missing result");
        check(requests == 4 && responses == 4 && starts == 1 && !pending,
              "join completed with missing or replayed effects");
        d.req_valid = 1;
        for (int wait = 0; wait < 17; ++wait) {
            check(d.resp_valid && d.result == expected && !d.req_ready &&
                  !d.mem_memory_req_valid && !d.stream_start_ready, "completion not held or effect replayed");
            tick();
        }
        d.req_valid = 0; d.resp_ready = 1; tick(); d.resp_ready = 0;
        check(d.req_ready && !d.resp_valid, "joined invocation did not retire");
        std::cout << "RESULT " << expected << '\n';
    }
    void run() {
        reset();
        if (SEQUENTIAL) {
            prepare(1, false); d.stream_start_valid = 1;
            for (int wait = 0; wait < 500; ++wait) tick();
            check(requests == 2 && responses == 2 && !starts && !d.resp_valid,
                  "ordinary call incorrectly overlapped a blocked producer");
            reset();
            std::cout << "sequential blocking checks passed\n";
            return;
        }
        for (unsigned seed : {1u, 2u, 7u, 19u, 31415u, 0xdeadbeefu}) {
            uint32_t expected = prepare(seed, seed != 1);
            fill_and_block(); finish(expected);
        }
        // Cancel with a queued token and a backpressured parent push.
        prepare(123, true); fill_and_block(); reset();
        finish(prepare(124, true));
        // Cancel before request acceptance and while a response is outstanding.
        for (bool after_acceptance : {false, true}) {
            stop_requests = !after_acceptance; stop_responses = after_acceptance;
            prepare(after_acceptance ? 127 : 126, true);
            for (int wait = 0; wait < 200; ++wait) {
                tick();
                if (after_acceptance ? pending : d.mem_memory_req_valid) break;
            }
            check(after_acceptance ? pending : bool(d.mem_memory_req_valid), "reset phase was not reached");
            reset(); finish(prepare(after_acceptance ? 129 : 128, true));
        }
        check(fast && stalled && delayed, "memory timing coverage incomplete");
        d.final();
        std::cout << "memory-to-child checks passed: same-edge=" << fast
                  << " stalled=" << stalled << " delayed=" << delayed << '\n';
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try { Bench bench; bench.run(); }
    catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
