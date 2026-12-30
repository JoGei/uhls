#include "Vmemory_loop.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef OBSERVE_CHILD_INTERNALS
#define OBSERVE_CHILD_INTERNALS 1
#endif

static constexpr unsigned Bound = _BOUND_, PushCount = _PUSH_COUNT_;
static constexpr bool Completes = _COMPLETE_;
static constexpr unsigned ResetActive = _RESET_ACTIVE_;

struct Gate {
    const char *name;
    CData *permission, *sv, *sr, *dv, *dr;
    IData *data;
    bool source_held = false, downstream_held = false, closed = false;
    uint32_t held_source = 0, held_downstream = 0;
    unsigned delay = 0, transfers = 0, stalls = 0;
};

struct Bench {
    Vmemory_loop d;
    std::array<Gate, 4> gates{{_GATES_}};
    std::array<uint32_t, 4> values{};
    std::deque<uint32_t> queue;
    uint32_t rng = 1, expected = 0, blocked_index = 0, blocked_total = 0;
    unsigned cycle = 0, seed = 0, pushes = 0, pops = 0, admissions = 0, retirements = 0;
    unsigned full_stalls = 0, empty_stalls = 0, top_stalls = 0, completed = 0;
    unsigned requests = 0, responses = 0, request_delay = 0, response_delay = 0, planned_response_delay = 0;
    unsigned fast_responses = 0, delayed_responses = 0, memory_request_stalls = 0;
    uint32_t response_data = 0, held_address = 0, held_wdata = 0, held_be = 0;
    uint32_t blocked_producer_index = 0;
    bool pending = false, request_held = false, stop_requests = false, stop_responses = false;
    bool was_producer_blocked = false;
    bool active = false, random_delays = false, was_blocked = false, top_held = false;
    uint32_t held_result = 0;
    uint64_t trace = 1469598103934665603ull;

    void check(bool condition, const std::string &message) const {
        if (!condition) throw std::runtime_error("seed=" + std::to_string(seed) + " cycle=" +
                                                std::to_string(cycle) + ": " + message);
    }
    uint32_t next() { rng = rng * 1664525u + 1013904223u; return rng; }
    bool resetting() const { return d.rst == ResetActive; }
    void settle() {
        for (auto &gate : gates) *gate.permission = !gate.closed && !gate.delay;
        d.mem_memory_req_ready = !resetting() && !pending && !stop_requests && !request_delay;
        d.mem_memory_resp_valid = !resetting() && pending && !stop_responses && !response_delay;
        d.mem_memory_rdata = d.mem_memory_resp_valid ? response_data : 0xabad1deau;
        d.clk = 0; d.eval();
        // A request may complete on its acceptance edge. Once pending, no new
        // request is admitted, including the old response's retirement edge.
        if (!resetting() && !pending && d.mem_memory_req_valid && d.mem_memory_req_ready &&
            !stop_responses && !planned_response_delay) {
            check(d.mem_memory_addr < values.size(), "same-edge request has an out-of-range address");
            d.mem_memory_resp_valid = 1; d.mem_memory_rdata = values[d.mem_memory_addr]; d.eval();
        }
    }
    void tick() {
        settle();
        // Compare the same logical edge trace across physical reset polarities.
        // This is a simulation fingerprint, not a proof or a receipt for RTL.
        auto mix = [&](uint64_t value) { trace = (trace ^ value) * 1099511628211ull; };
        for (uint64_t value : {uint64_t(resetting()), uint64_t(d.req_valid), uint64_t(d.req_ready),
                              uint64_t(d.resp_valid), uint64_t(d.resp_ready), uint64_t(d.result),
                              uint64_t(d.tap_count), uint64_t(d.tap_fifo_push), uint64_t(d.tap_fifo_pop),
#if OBSERVE_CHILD_INTERNALS
                              uint64_t(d.tap_index), uint64_t(d.tap_total),
#endif
                              uint64_t(d.tap_producer_index),
                              uint64_t(d.mem_memory_req_valid), uint64_t(d.mem_memory_req_ready),
                              uint64_t(d.mem_memory_resp_valid), uint64_t(d.mem_memory_resp_ready),
                              uint64_t(d.mem_memory_addr), uint64_t(d.mem_memory_rdata)}) mix(value);
        for (const auto &gate : gates) {
            mix(*gate.sv); mix(*gate.sr); mix(*gate.dv); mix(*gate.dr); mix(*gate.data);
        }
        const unsigned old_count = d.tap_count;
        bool pushed = false, popped = false;
        if (resetting()) {
            check(!d.req_ready && !d.resp_valid, "reset exposed a top transaction");
            check(!d.tap_fifo_push && !d.tap_fifo_pop, "reset exposed a FIFO transfer");
            check(!d.mem_memory_req_valid && !d.mem_memory_resp_ready,
                  "reset exposed a memory request or response acceptance");
            for (const auto &gate : gates)
                check(!*gate.dv && !*gate.sr, std::string(gate.name) + " gate exposed a reset transfer");
        } else {
            if (d.req_valid && d.req_ready) {
                check(!active && admissions == 0, "top admitted overlapping or replayed work");
                ++admissions; active = true;
            }
            if (*gates[1].sv)
                check(gates[0].transfers == 1 && gates[1].transfers == 0,
                      "child exposed a response without a previously admitted outstanding invocation");
            const bool memory_request = d.mem_memory_req_valid && d.mem_memory_req_ready;
            const bool memory_response = d.mem_memory_resp_valid && d.mem_memory_resp_ready;
            if (request_held)
                check(d.mem_memory_req_valid && d.mem_memory_addr == held_address && !d.mem_memory_write &&
                      d.mem_memory_wdata == held_wdata && d.mem_memory_be == held_be,
                      "memory request changed while unaccepted");
            request_held = d.mem_memory_req_valid && !d.mem_memory_req_ready;
            held_address = d.mem_memory_addr; held_wdata = d.mem_memory_wdata; held_be = d.mem_memory_be;
            memory_request_stalls += request_held;
            if (was_producer_blocked)
                check(d.tap_producer_index == blocked_producer_index,
                      "producer induction advanced while its load or push was blocked");
            was_producer_blocked = request_held || (pending && !memory_response) ||
                                   (*gates[2].sv && !*gates[2].sr);
            blocked_producer_index = d.tap_producer_index;
            check(!memory_response || pending || memory_request, "memory fabricated an unowned response");
            if (memory_request) {
                check(active && !pending && requests < PushCount,
                      "memory accepted an extra, overlapping, or inactive request");
                check(d.mem_memory_addr == requests && d.tap_producer_index == requests &&
                      !d.mem_memory_write && d.mem_memory_be == 15,
                      "load address, source order, or request payload is wrong");
                check(requests == pushes, "load bypassed an earlier blocked stream push");
                response_data = values[requests]; ++requests;
                pending = true; response_delay = planned_response_delay;
                if (memory_response) ++fast_responses;
            }
            if (memory_response) {
                check(d.mem_memory_rdata == response_data, "memory response payload changed before capture");
                if (!memory_request) ++delayed_responses;
                pending = false; ++responses;
                request_delay = random_delays ? next() % 32 : 0;
                planned_response_delay = random_delays ? next() % 32 : 0;
            } else {
                if (!memory_request && response_delay) --response_delay;
                if (!memory_request && request_delay) --request_delay;
            }
            check(requests >= responses && requests - responses <= 1,
                  "memory request/response capacity or exactly-once completion failed");
            for (auto &gate : gates) {
                const bool source_fire = *gate.sv && *gate.sr, down_fire = *gate.dv && *gate.dr;
                check(source_fire == down_fire, std::string(gate.name) + " gate hid a transfer from one side");
                if (gate.source_held)
                    check(*gate.sv && *gate.data == gate.held_source,
                          std::string(gate.name) + " source withdrew/mutated an unaccepted offer");
                if (gate.downstream_held)
                    check(*gate.dv && *gate.data == gate.held_downstream,
                          std::string(gate.name) + " gate withdrew/mutated an exposed offer");
                gate.source_held = *gate.sv && !*gate.sr;
                gate.downstream_held = *gate.dv && !*gate.dr;
                gate.held_source = gate.held_downstream = *gate.data;
                gate.stalls += gate.source_held;
                if (source_fire) {
                    check(active, std::string(gate.name) + " transferred outside an invocation");
                    ++gate.transfers;
                    gate.delay = random_delays ? next() % 32 : 0;
                } else if (gate.delay) --gate.delay;
            }
            pushed = d.tap_fifo_push; popped = d.tap_fifo_pop;
            check(pushed == bool(*gates[2].sv && *gates[2].sr), "FIFO push disagrees with writer");
            check(popped == bool(*gates[3].sv && *gates[3].sr), "FIFO pop disagrees with reader");
            check(old_count == queue.size() && old_count <= 1, "FIFO occupancy/scoreboard disagree");
            check(!(pushed && popped), "depth-one registered FIFO bypassed or replaced a full slot");
            if (pushed) {
                check(old_count == 0 && pushes < PushCount, "FIFO overwrote a full slot or accepted extra data");
                check(responses == pushes + 1 && d.tap_push_data == values[pushes],
                      "producer pushed before its load completed or lost/reordered memory data");
                queue.push_back(d.tap_push_data); ++pushes;
            }
            if (popped) {
                check(old_count == 1 && !queue.empty() && pops < Bound, "FIFO fabricated an empty/extra read");
                check(d.tap_pop_data == queue.front() && d.tap_pop_data == values[pops],
                      "consumer observed stale or reordered tokens");
                queue.pop_front(); ++pops;
            }
            // Once the first load is accepted, this activation's induction is
            // initialized. In particular, accepting a delayed load cannot
            // advance it before that iteration's stream push has completed.
            check(!requests || d.tap_producer_index <= pushes,
                  "producer induction advanced before its iteration's push completed");
#if OBSERVE_CHILD_INTERNALS
            if (was_blocked)
                check(d.tap_index == blocked_index && d.tap_total == blocked_total,
                      "loop carries advanced while its blocking pop was unaccepted");
            was_blocked = *gates[3].dr && !*gates[3].dv;
            blocked_index = d.tap_index; blocked_total = d.tap_total;
#endif
            full_stalls += old_count == 1 && *gates[2].sv && !*gates[2].sr;
            empty_stalls += old_count == 0 && *gates[3].dr && !*gates[3].dv;
            check(gates[0].transfers <= 1 && gates[1].transfers <= gates[0].transfers,
                  "child invocation/response replayed or lost ownership");
            if (*gates[1].sv) {
                check(Completes && pushes == Bound && pops == Bound && queue.empty(),
                      "child completed before every required token");
                check(d.tap_response_data == expected, "child sum is wrong");
#if OBSERVE_CHILD_INTERNALS
                check(d.tap_index == Bound && d.tap_total == expected, "child final loop carries are wrong");
#endif
            }
            if (top_held) check(d.resp_valid && d.result == held_result, "held top response changed");
            top_held = d.resp_valid && !d.resp_ready; held_result = d.result;
            top_stalls += top_held;
            if (d.resp_valid) {
                check(Completes && active && gates[0].transfers == 1 && gates[1].transfers == 1 &&
                      pushes == Bound && pops == Bound && requests == Bound && responses == Bound && !pending &&
                      d.tap_producer_index == Bound && queue.empty() && d.result == expected,
                      "top fabricated, reordered, or prematurely completed an invocation");
                check(!d.req_ready, "held/completing invocation admitted another request");
                if (d.resp_ready) { ++retirements; active = false; }
            }
        }
        d.clk = 1; d.eval(); d.clk = 0; d.eval(); ++cycle;
        if (resetting()) check(d.tap_count == 0, "reset did not empty local FIFO");
        else check(d.tap_count == old_count + unsigned(pushed) - unsigned(popped),
                   "FIFO did not commit exactly the observed edge transfers");
    }
    template<class Predicate> void wait(Predicate predicate, const char *message, unsigned limit = 3000) {
        settle();
        for (unsigned count = 0; !predicate() && count < limit; ++count) { tick(); settle(); }
        check(predicate(), message);
    }
    void reset() {
        d.rst = ResetActive; d.req_valid = 1; d.resp_ready = 1;
        for (auto &gate : gates) { gate.closed = false; gate.delay = 0; }
        tick(); tick();
        queue.clear(); active = was_blocked = top_held = false;
        admissions = retirements = pushes = pops = 0;
        requests = responses = request_delay = response_delay = planned_response_delay = 0;
        pending = request_held = was_producer_blocked = false;
        stop_requests = stop_responses = false;
        for (auto &gate : gates) {
            gate.source_held = gate.downstream_held = false; gate.transfers = 0;
        }
        d.rst = 1 - ResetActive; d.req_valid = 0; d.resp_ready = 0; settle();
        check(d.req_ready && !d.resp_valid && !d.tap_count, "reset did not restore empty idle hierarchy");
    }
    void begin(std::array<uint32_t, 4> input, unsigned current_seed, bool randomized = false) {
        check(!active && !d.resp_valid && !d.tap_count, "new activation began before previous retirement");
        seed = current_seed; rng = current_seed ? current_seed : 1;
        values = input; expected = 0;
        for (unsigned i = 0; i < Bound; ++i) expected += values[i];
        admissions = retirements = pushes = pops = 0; was_blocked = top_held = false;
        requests = responses = 0; pending = request_held = was_producer_blocked = false;
        random_delays = randomized;
        request_delay = randomized ? next() % 32 : 0;
        planned_response_delay = randomized ? next() % 32 : 0;
        response_delay = 0;
        for (auto &gate : gates) {
            gate.transfers = 0; gate.source_held = gate.downstream_held = false;
            gate.delay = randomized ? next() % 32 : 0;
        }
        d.req_valid = 1; d.resp_ready = 0;
        wait([&]() { return d.req_ready; }, "top request was never ready");
        tick(); d.req_valid = 0;
        settle();
    }
    void finish() {
        wait([&]() { return d.resp_valid; }, "successful bounded loop did not finish");
        d.req_valid = 1;
        for (unsigned count = 0; count < 32; ++count) tick();
        d.req_valid = 0; d.resp_ready = 1; tick(); d.resp_ready = 0; settle();
        check(retirements == 1 && d.req_ready && !d.resp_valid, "top response did not retire exactly once");
        ++completed;
        std::cout << "RESULT";
        for (uint32_t value : values) std::cout << ' ' << value;
        std::cout << ' ' << expected << '\n';
    }
    void positive() {
        for (auto input : {std::array<uint32_t,4>{7,3,11,5}, {5,11,3,7},
                           {0xffffffffu,2,0xfffffff0u,17}, {0,0,0,0}}) {
            begin(input, 1); finish();
        }
        for (unsigned current_seed = 1; current_seed <= 16; ++current_seed) {
            uint32_t value = current_seed;
            std::array<uint32_t,4> input{};
            for (auto &item : input) { value = value * 1664525u + 1013904223u; item = value; }
            // Two consecutive activations share no intervening reset.
            for (unsigned repeat = 0; repeat < 2; ++repeat) { begin(input, current_seed, true); finish(); }
        }
        for (unsigned boundary = 0; boundary < gates.size(); ++boundary) {
            if (Bound == 0 && boundary >= 2) continue;
            gates[boundary].closed = true;
            begin({13,19,23,29}, 100 + boundary);
            wait([&]() { return boundary == 3 ? bool(*gates[3].dr) : bool(*gates[boundary].sv); },
                 "directed boundary stall was not reached");
            for (unsigned count = 0; count < 32; ++count) tick();
            gates[boundary].closed = false;
            finish();
        }
        if (Bound) {
            // Hold each memory boundary for 32 edges, then permit progress.
            // The response case has an accepted request with no completion.
            for (bool after_acceptance : {false, true}) {
                stop_requests = !after_acceptance; stop_responses = after_acceptance;
                begin({101,103,107,109}, 180 + after_acceptance);
                wait([&]() { return after_acceptance ? pending : bool(d.mem_memory_req_valid); },
                     "directed memory boundary stall was not reached");
                for (unsigned count = 0; count < 32; ++count) tick();
                check(requests == unsigned(after_acceptance) && !responses && !pushes,
                      "blocked memory operation replayed or produced a token without a response");
                stop_requests = stop_responses = false; finish();
            }
            // Admission withheld: a producer token is queued, while the child
            // has not yet been accepted. Cancel without leaking that token.
            gates[0].closed = true; begin({31,37,41,43}, 200);
            wait([&]() { return d.tap_count == 1 && *gates[0].sv; }, "queued-token reset phase missing");
            check(gates[0].transfers == 0, "queued-token phase accidentally admitted child");
            if (Bound > 1) {
                wait([&]() { return *gates[2].sv; }, "full FIFO failed to block the second producer push");
                for (unsigned count = 0; count < 32; ++count) {
                    tick();
                    check(requests == 2 && responses == 2 && pushes == 1,
                          "full FIFO allowed a third load past the blocked second push");
                }
            }
            reset(); begin({2,3,5,7}, 201); finish();

            // Child active in its first iteration, but producer cannot push.
            gates[2].closed = true; begin({47,53,59,61}, 202);
            wait([&]() { return *gates[3].dr && !*gates[3].dv; }, "blocked-iteration reset phase missing");
            check(gates[0].transfers == 1 && !pops, "blocked iteration was not observed");
#if OBSERVE_CHILD_INTERNALS
            check(!d.tap_index, "blocked first iteration advanced its induction");
#endif
            for (unsigned count = 0; count < 16; ++count) tick();
            reset(); begin({11,13,17,19}, 203); finish();

            // Cancel both before load admission and after admission while the
            // external completion is absent; the responder cancels on reset.
            for (bool after_acceptance : {false, true}) {
                stop_requests = !after_acceptance; stop_responses = after_acceptance;
                begin({113,127,131,137}, 210 + after_acceptance);
                wait([&]() { return after_acceptance ? pending : bool(d.mem_memory_req_valid); },
                     "memory reset boundary was not reached");
                for (unsigned count = 0; count < 32; ++count) tick();
                reset(); begin({17,19,23,29}, 212 + after_acceptance); finish();
            }
        }
        gates[1].closed = true; begin({67,71,73,79}, 204);
        wait([&]() { return *gates[1].sv; }, "held child response reset phase missing");
        for (unsigned count = 0; count < 16; ++count) tick();
        reset(); begin({23,29,31,37}, 205); finish();
        begin({83,89,97,101}, 206);
        wait([&]() { return d.resp_valid; }, "held top response reset phase missing");
        for (unsigned count = 0; count < 16; ++count) tick();
        reset(); begin({41,43,47,53}, 207); finish();
        check(gates[0].stalls >= 32 && gates[1].stalls >= 32 && top_stalls >= 32,
              "request/response/top held-boundary coverage incomplete");
        if (Bound) check(empty_stalls >= 32, "empty-read stall coverage incomplete");
        if (Bound > 1) check(full_stalls >= 32, "full-write backpressure coverage incomplete");
        if (Bound) check(fast_responses && delayed_responses && memory_request_stalls >= 32,
                         "same-edge, delayed-response, or stalled memory request coverage incomplete");
        std::cout << "COVERAGE completed=" << completed << " full=" << full_stalls
                  << " empty=" << empty_stalls << " top=" << top_stalls
                  << " fast=" << fast_responses << " delayed=" << delayed_responses
                  << " memory_request_stalls=" << memory_request_stalls << '\n';
    }
    void negative() {
        for (unsigned repeat = 0; repeat < 2; ++repeat) {
            begin({7,3,11,5}, 300 + repeat);
            for (unsigned count = 0; count < 2000; ++count) tick();
            check(active && !d.resp_valid && !d.req_ready && !queue.size() &&
                  pushes == PushCount && pops == PushCount && gates[0].transfers == 1 && gates[1].transfers == 0,
                  "incomplete workload fabricated completion, replayed, or lost accepted tokens");
            check(requests == PushCount && responses == PushCount && !pending &&
                  d.tap_producer_index == PushCount,
                  "incomplete workload replayed memory effects or advanced producer induction");
            check(*gates[3].dr && !*gates[3].dv,
                  "negative workload did not reach the expected blocked iteration");
#if OBSERVE_CHILD_INTERNALS
            check(d.tap_index == PushCount, "negative workload has the wrong consumer induction");
#endif
            std::cout << "BLOCKED pushes=" << pushes << " pops=" << pops
#if OBSERVE_CHILD_INTERNALS
                      << " index=" << d.tap_index
#endif
                      << " loads=" << requests << " producer_index=" << d.tap_producer_index << '\n';
            reset();
        }
    }
    void run() {
        d.clk = 0; d.rst = 1 - ResetActive; d.req_valid = 0; d.resp_ready = 0;
        reset();
        if (Completes) positive(); else negative();
        d.final(); std::cout << "TRACE " << trace << " cycles=" << cycle << '\n';
        std::cout << "memory stream loop checks passed\n";
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try { Bench bench; bench.run(); }
    catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
