"""Behavioral memory-protocol checks for shared modular functions and control."""

from __future__ import annotations

import shutil
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uglir import UGLIRDesign, UGLIRPort, format_uglir, parse_uglir
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import format_module, parse_module

from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t leaf(int32_t P[8], int32_t Q[8], int32_t index, int32_t delta) {
    int32_t before = P[index];
    Q[index] = before + delta;
    return P[index];
}
int32_t forward(int32_t P[8], int32_t Q[8], int32_t index, int32_t delta) {
    return leaf(P, Q, index, delta);
}
int32_t memory_case(int32_t x, int32_t A[8], int32_t B[8]) {
    int32_t a = forward(A, A, 1, x);
    int32_t b = forward(A, B, 2, a);
    int32_t c = forward(B, A, 3, b);
    int32_t total = a + b + c;
    int32_t i;
    int32_t j;
    for (i = 0; i < A[0]; i = i + 1) {
        for (j = 0; j < 2; j = j + 1) {
            int32_t index = 1 + i * 2 + j;
            int32_t value = A[index];
            if (j == 0) { B[index] = value + x; }
            else { B[index] = value - x; }
            total = total + B[index];
        }
    }
    return total + A[1] + B[2];
}
"""


def _lower(testcase, encoding, algorithm):
    library, graph = _library_and_graph()
    source_text = format_module(lower_source_to_uir(_SOURCE))
    module = parse_module(source_text)
    testcase.assertEqual(format_module(module), source_text)

    def roundtrip(design):
        text = format_uhir(design)
        parsed = parse_uhir(text)
        testcase.assertEqual(format_uhir(parsed), text, design.stage)
        return parsed

    seq = roundtrip(lower_module_to_seq(module, top="memory_case"))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    sched = roundtrip(lower_alloc_to_sched(alloc, scheduler=scheduler))
    bound = roundtrip(lower_sched_to_bind(sched))
    fsm = roundtrip(lower_bind_to_fsm(bound, encoding=encoding))
    design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
    testcase.assertEqual(parse_uglir(format_uglir(design)), design)
    return design, library


_MEMORY_BENCH = r"""
#include "Vmemory_case.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Event { bool write; unsigned address; int32_t value; };
struct GlobalEvent { unsigned bank; Event event; };
struct Payload { unsigned address; bool write; uint32_t data; unsigned be; };
static bool same(Payload a, Payload b) {
    return a.address == b.address && a.write == b.write && a.data == b.data && a.be == b.be;
}
struct Port {
    const char *name;
    CData *req_valid, *req_ready, *resp_valid, *resp_ready, *write, *be;
    IData *address, *wdata, *rdata;
    std::array<int32_t, 8> words{}, expected{};
    std::vector<Event> events;
    unsigned next = 0;
    int requests = 0, responses = 0, delay = 0, offered_delay = -1;
    bool busy = false, response_visible = false, pending_write = false, request_stalled = false;
    uint32_t response_data = 0;
    Payload held{};
    Payload payload() const { return {*address, bool(*write), *wdata, *be}; }
};

struct Bench {
    Vmemory_case dut;
    std::vector<Port> memory;
    std::vector<GlobalEvent> effects;
    unsigned next_effect = 0;
    unsigned random = 0xd75129u;
    unsigned seed = 0;
    std::array<unsigned, 32> response_delays{};
    int cycle = 0, accepted = 0, retired = 0, expected_result = 0;
    int fast_reads = 0, fast_writes = 0, request_stalls = 0, delayed_responses = 0;
    int random_fast_reads = 0, random_fast_writes = 0;
    bool slow = false, hold_requests = false, hold_reads = false, hold_writes = false;
    bool top_stalled = false;
    int32_t held_result = 0;
    Bench() : memory{
        {"A", &dut.mem_A_req_valid, &dut.mem_A_req_ready, &dut.mem_A_resp_valid, &dut.mem_A_resp_ready,
         &dut.mem_A_write, &dut.mem_A_be, &dut.mem_A_addr, &dut.mem_A_wdata, &dut.mem_A_rdata},
        {"B", &dut.mem_B_req_valid, &dut.mem_B_req_ready, &dut.mem_B_resp_valid, &dut.mem_B_resp_ready,
         &dut.mem_B_write, &dut.mem_B_be, &dut.mem_B_addr, &dut.mem_B_wdata, &dut.mem_B_rdata}
    } {
        dut.clk = 0; dut.rst = 0; dut.req_valid = 0; dut.resp_ready = 0; dut.x_0 = 0;
        for (auto &port : memory) { *port.req_ready = 0; *port.resp_valid = 0; *port.rdata = 0; }
    }
    unsigned next_random() { random = random * 1664525u + 1013904223u; return random; }
    void check(bool okay, const std::string &message) {
        if (!okay) throw std::runtime_error("seed " + std::to_string(seed) + " slow=" + std::to_string(slow) +
                                           " cycle " + std::to_string(cycle) + ": " + message);
    }
    void settle() { dut.clk = 0; dut.eval(); }
    void clear_progress() {
        accepted = retired = 0; top_stalled = false; next_effect = 0;
        for (auto &port : memory) {
            port.next = 0; port.requests = port.responses = port.delay = 0;
            port.offered_delay = -1;
            port.busy = port.response_visible = port.pending_write = port.request_stalled = false;
        }
    }
    void tick() {
        for (auto &port : memory) {
            *port.req_ready = !dut.rst && !port.busy && !hold_requests && (!slow || (next_random() >> 24) % 4 == 0);
            *port.resp_valid = 0; *port.rdata = 0x6badcafe;
            if (!dut.rst && port.busy) {
                if (port.delay > 0) { --port.delay; ++delayed_responses; }
                bool blocked = port.pending_write ? hold_writes : hold_reads;
                if (port.response_visible || (!blocked && port.delay == 0)) {
                    port.response_visible = true; *port.resp_valid = 1; *port.rdata = port.response_data;
                }
            }
        }
        settle();
        if (!dut.rst) {
            for (auto &port : memory) if (!port.busy && *port.req_valid) {
                if (port.offered_delay < 0) port.offered_delay = slow ? (next_random() >> 24) % 32 : 0;
                const bool blocked = *port.write ? hold_writes : hold_reads;
                if (*port.req_ready && port.offered_delay == 0 && !blocked) {
                    check(*port.address < port.words.size(), "same-edge request has an out-of-range element address");
                    *port.resp_valid = 1;
                    *port.rdata = *port.write ? 0x76543210u : static_cast<uint32_t>(port.words[*port.address]);
                }
            }
            settle();
        }
        if (dut.rst) {
            check(!dut.req_ready && !dut.resp_valid, "reset exposed a top-level transaction");
            for (auto &port : memory)
                check(!*port.req_valid && !*port.resp_ready, "reset exposed a memory transaction");
        } else {
            if (top_stalled)
                check(dut.resp_valid && static_cast<int32_t>(dut.result) == held_result,
                      "blocked top-level result changed or disappeared");
            top_stalled = dut.resp_valid && !dut.resp_ready;
            held_result = static_cast<int32_t>(dut.result);
            accepted += dut.req_valid && dut.req_ready; retired += dut.resp_valid && dut.resp_ready;
            check(accepted <= 1 && retired <= accepted, "top-level request/response replayed");
            int outstanding = 0, requests_this_edge = 0;
            for (auto &port : memory) {
                outstanding += port.requests - port.responses;
                requests_this_edge += *port.req_valid && *port.req_ready;
            }
            check(outstanding <= 1 && requests_this_edge <= 1, "global effect chain overlapped memory objects");
            check(!outstanding || !requests_this_edge, "new cross-object effect preceded the old response retirement");
            for (auto &port : memory) {
                const std::string name(port.name);
                if (port.busy) check(!*port.req_valid, name + " offered a new request before retiring its old response");
                if (port.request_stalled)
                    check(*port.req_valid && same(port.held, port.payload()), name + " request changed while stalled");
                port.request_stalled = *port.req_valid && !*port.req_ready;
                port.held = port.payload(); request_stalls += port.request_stalled;
                const bool request = *port.req_valid && *port.req_ready;
                const bool response = *port.resp_valid && *port.resp_ready;
                check(!response || port.busy || request, name + " returned a response without a request");
                if (request) {
                    check(next_effect < effects.size(), "performed an extra global memory effect");
                    const GlobalEvent global = effects[next_effect++];
                    check(&memory[global.bank] == &port, "global memory source order changed object at effect " + std::to_string(next_effect));
                    check(port.next < port.events.size(), name + " performed an extra memory effect");
                    const Event expected = port.events[port.next++];
                    const auto payload = port.payload();
                    check(payload.address == global.event.address && payload.write == global.event.write,
                          "global memory source order changed request at effect " + std::to_string(next_effect));
                    check(payload.address == expected.address && payload.write == expected.write,
                          name + " memory request violated source order/object identity at event " + std::to_string(port.next));
                    check(payload.be == 15, name + " full-word request had incorrect byte enables");
                    check(payload.address < port.words.size(), name + " address is not an in-range element index");
                    if (payload.write) {
                        check(static_cast<int32_t>(payload.data) == expected.value, name + " store data incorrect");
                        port.words[payload.address] = static_cast<int32_t>(payload.data);
                    } else {
                        check(port.words[payload.address] == expected.value, name + " read saw stale/incorrectly ordered memory");
                    }
                    port.response_data = payload.write ? 0x76543210u : static_cast<uint32_t>(port.words[payload.address]);
                    port.pending_write = payload.write; ++port.requests;
                    if (slow) ++response_delays[port.offered_delay];
                    if (response) {
                        if (payload.write) ++fast_writes; else ++fast_reads;
                        if (slow) { if (payload.write) ++random_fast_writes; else ++random_fast_reads; }
                    } else {
                        port.busy = true; port.response_visible = bool(*port.resp_valid);
                        port.delay = port.offered_delay;
                    }
                    port.offered_delay = -1;
                }
                if (response) {
                    check(*port.rdata == port.response_data, name + " response payload changed before capture");
                    ++port.responses; port.busy = port.response_visible = false;
                }
                check(port.requests - port.responses >= 0 && port.requests - port.responses <= 1,
                      name + " exceeded its capacity-one transaction contract");
            }
            outstanding = 0;
            for (auto &port : memory) outstanding += port.requests - port.responses;
            check(outstanding <= 1, "memory objects have overlapping outstanding effects");
        }
        dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); ++cycle;
    }
    template <class Predicate> void wait_for(Predicate predicate, const std::string &message, int limit = 12000) {
        for (int i = 0; i < limit; ++i) { settle(); if (predicate()) return; tick(); }
        check(false, message);
    }
    void idle(int count) {
        for (int i = 0; i < count; ++i) {
            settle(); check(dut.req_ready && !dut.resp_valid, "idle did not stay empty");
            for (auto &port : memory) check(!*port.req_valid && !port.busy, "idle retained memory activity");
            tick();
        }
    }
    void reset() {
        dut.rst = 1; dut.req_valid = 1; dut.resp_ready = 1;
        tick(); tick();
        clear_progress(); hold_requests = hold_reads = hold_writes = false;
        for (auto &port : memory) { *port.resp_valid = 0; *port.req_ready = 0; }
        dut.rst = 0; dut.req_valid = 0; dut.resp_ready = 0;
        idle(7);
    }
    int32_t read(unsigned bank, unsigned address) {
        int32_t value = memory[bank].expected[address];
        memory[bank].events.push_back({false, address, value});
        effects.push_back({bank, {false, address, value}}); return value;
    }
    void write(unsigned bank, unsigned address, int32_t value) {
        memory[bank].events.push_back({true, address, value});
        effects.push_back({bank, {true, address, value}}); memory[bank].expected[address] = value;
    }
    int32_t leaf(unsigned p, unsigned q, unsigned index, int32_t delta) {
        int32_t before = read(p, index); write(q, index, before + delta); return read(p, index);
    }
    void prepare(int x, int limit, int seed) {
        this->seed = seed; random = static_cast<unsigned>(seed) ^ 0xd75129u;
        clear_progress(); effects.clear();
        for (unsigned bank = 0; bank < memory.size(); ++bank) {
            auto &port = memory[bank]; port.events.clear();
            for (unsigned index = 0; index < port.words.size(); ++index)
                port.words[index] = (bank ? 70 : 10) + index * 3 + seed;
            if (!bank) port.words[0] = limit;
            port.expected = port.words;
        }
        const int a = leaf(0, 0, 1, x);
        const int b = leaf(0, 1, 2, a);
        const int c = leaf(1, 0, 3, b);
        int total = a + b + c;
        for (int i = 0; i < read(0, 0); ++i) {
            for (int j = 0; j < 2; ++j) {
                const unsigned index = 1 + i * 2 + j;
                const int value = read(0, index);
                write(1, index, j == 0 ? value + x : value - x);
                total += read(1, index);
            }
        }
        const int last_a = read(0, 1);
        const int last_b = read(1, 2);
        expected_result = total + last_a + last_b;
    }
    void accept(int x) {
        settle(); check(dut.req_ready, "top-level request was not ready");
        dut.x_0 = x; dut.req_valid = 1; tick(); dut.req_valid = 0; dut.x_0 = 0x13572468;
        check(accepted == 1, "top-level invocation did not accept once");
    }
    void check_result() {
        check(static_cast<int32_t>(dut.result) == expected_result, "memory/alias/control result incorrect");
        check(next_effect == effects.size(), "top returned before its global effect chain completed");
        for (auto &port : memory) {
            check(port.next == port.events.size(), std::string(port.name) + " missed a memory effect/final false header read");
            check(port.requests == port.responses && !port.busy, "top returned with an outstanding memory transaction");
            check(port.words == port.expected, std::string(port.name) + " final memory contents incorrect");
        }
    }
    void finish(int minimum_hold = 0) {
        wait_for([&]() { return dut.resp_valid; }, "memory invocation timed out"); check_result();
        dut.req_valid = 1; dut.x_0 = 0x24681357;
        for (unsigned i = 0, count = minimum_hold ? minimum_hold : 3 + next_random() % 17; i < count; ++i) {
            settle(); check(!dut.req_ready, "blocked result admitted another invocation"); tick();
        }
        dut.resp_ready = 1; tick(); dut.resp_ready = 0; dut.req_valid = 0;
        wait_for([&]() { return dut.req_ready; }, "memory callable did not return idle");
        check(retired == 1, "top-level result did not retire once"); idle(11);
    }
    void run(int x, int limit, int seed) {
        prepare(x, limit, seed); accept(x); finish();
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Bench b; b.reset();
        b.slow = false;
        int seed = 1000;
        for (auto input : std::vector<std::array<int, 2>>{{-3, 0}, {0, 1}, {1, 2}, {4, 3}, {-2, -1}, {5, 2}, {0, 0}, {2, 3}})
            b.run(input[0], input[1], seed++);
        b.slow = true;
        for (int seed = 0; seed < 100; ++seed)
            b.run((seed * 17 + 3) % 23 - 11, seed % 5 - 1, seed);
        b.prepare(3, 2, 10000); b.hold_requests = b.hold_reads = b.hold_writes = true; b.accept(3);
        b.wait_for([&]() {
            for (auto &port : b.memory) if (*port.req_valid) return true;
            return false;
        }, "directed request hold never saw a request");
        for (int i = 0; i < 32; ++i) b.tick();
        for (auto &port : b.memory) b.check(port.requests == 0, "32-cycle request hold accepted a request");
        b.hold_requests = false;
        b.wait_for([&]() {
            for (auto &port : b.memory) if (port.busy) return true;
            return false;
        }, "directed response hold never accepted a request");
        for (int i = 0; i < 32; ++i) b.tick();
        int pending = 0;
        for (auto &port : b.memory) { pending += port.requests - port.responses; b.check(port.responses == 0, "32-cycle response hold retired a response"); }
        b.check(pending == 1, "directed response hold lost its pending request");
        b.hold_reads = b.hold_writes = false; b.finish(32);
        b.prepare(6, 2, 10001); b.accept(6);
        b.wait_for([&]() {
            for (auto &port : b.memory) if (*port.req_valid && *port.write) return true;
            return false;
        }, "unaccepted-store reset fixture never offered a store");
        b.hold_requests = true;
        const unsigned effects_before_store = b.next_effect;
        std::vector<std::array<int32_t, 8>> before_store;
        for (auto &port : b.memory) before_store.push_back(port.words);
        for (int i = 0; i < 32; ++i) b.tick();
        bool store_stalled = false;
        for (auto &port : b.memory)
            store_stalled |= *port.req_valid && *port.write && !*port.req_ready;
        b.check(store_stalled, "unaccepted-store reset fixture lost its stalled store");
        b.check(b.next_effect == effects_before_store, "unaccepted store committed a memory effect");
        for (unsigned index = 0; index < b.memory.size(); ++index)
            b.check(b.memory[index].words == before_store[index], "unaccepted store changed memory before reset");
        b.reset();
        for (unsigned index = 0; index < b.memory.size(); ++index)
            b.check(b.memory[index].words == before_store[index], "reset committed or replayed an unaccepted store");
        b.idle(17); b.run(-4, 2, 10002);
        for (bool write : {false, true}) {
            b.prepare(3, 2, 19); b.hold_writes = write; b.hold_reads = !write; b.accept(3);
            b.wait_for([&]() {
                for (auto &port : b.memory) if (port.busy && port.pending_write == write) return true;
                return false;
            }, "reset fixture never accepted the targeted memory request");
            for (int i = 0; i < 7; ++i) b.tick();
            std::vector<std::array<int32_t, 8>> committed;
            for (auto &port : b.memory) committed.push_back(port.words);
            b.reset();
            for (unsigned index = 0; index < b.memory.size(); ++index)
                b.check(b.memory[index].words == committed[index], "reset rolled back or replayed an accepted memory effect");
            b.idle(17); b.run(-1, 1, 7);
        }
        b.prepare(2, 3, 4); b.accept(2);
        b.wait_for([&]() { return b.dut.resp_valid; }, "held-result reset fixture timed out"); b.check_result();
        for (int i = 0; i < 9; ++i) b.tick();
        b.reset(); b.idle(13); b.run(0, 0, 9); b.run(4, 2, 11);
        b.check(b.fast_reads > 0 && b.fast_writes > 0, "test did not transfer reads and writes with same-edge responses");
        b.check(b.random_fast_reads > 0 && b.random_fast_writes > 0, "seeded runs did not exercise same-edge reads and writes");
        b.check(b.response_delays[0] > 0 && b.response_delays[31] > 0, "seeded response delays did not cover both 0 and 31 cycles");
        b.check(b.request_stalls > 0 && b.delayed_responses > 0, "test did not exercise memory stalls");
        b.dut.final(); std::cout << "concurrency checks passed\n";
    } catch (const std::exception &error) { std::cerr << error.what() << "\n"; return 1; }
}
"""


def _router_design():
    from uhls.backend.hls.uglir.memory import route_memory

    design = UGLIRDesign("memory_router_case")
    design.inputs = [UGLIRPort("input", "clk", "clock"), UGLIRPort("input", "rst", "i1")]
    types = {"req_valid": "i1", "req_ready": "i1", "resp_valid": "i1", "resp_ready": "i1",
             "addr": "u32", "write": "i1", "wdata": "i32", "be": "u4", "rdata": "i32"}
    request_outputs = {"req_valid", "resp_ready", "addr", "write", "wdata", "be"}

    def interface(prefix, external):
        signals = {}
        for field, type_name in types.items():
            name = f"{prefix}_{field}"
            output = (field in request_outputs) == external
            port = UGLIRPort("output" if output else "input", name, type_name)
            (design.outputs if output else design.inputs).append(port)
            signals[field] = name
        return signals

    endpoints = [interface(f"caller{index}", False) for index in range(2)]
    external = interface("mem", True)
    route_memory(design, "route_test", endpoints, external)
    return design


_ROUTER_BENCH = r"""
#include "Vmemory_router_case.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Client {
    CData *req_valid, *req_ready, *resp_valid, *resp_ready, *write, *be;
    IData *address, *wdata, *rdata;
    int requests = 0, responses = 0;
    bool response_stalled = false;
    uint32_t held_response = 0;
};
struct Bench {
    Vmemory_router_case dut;
    std::vector<Client> clients;
    int cycle = 0;
    bool reactive = false, request_stalled = false;
    uint32_t held_address = 0, held_data = 0;
    unsigned held_write = 0, held_be = 0;
    Bench() : clients{
        {&dut.caller0_req_valid, &dut.caller0_req_ready, &dut.caller0_resp_valid, &dut.caller0_resp_ready,
         &dut.caller0_write, &dut.caller0_be, &dut.caller0_addr, &dut.caller0_wdata, &dut.caller0_rdata},
        {&dut.caller1_req_valid, &dut.caller1_req_ready, &dut.caller1_resp_valid, &dut.caller1_resp_ready,
         &dut.caller1_write, &dut.caller1_be, &dut.caller1_addr, &dut.caller1_wdata, &dut.caller1_rdata}
    } {
        dut.clk = 0; dut.rst = 0; clear();
    }
    void check(bool okay, const std::string &message) {
        if (!okay) throw std::runtime_error("cycle " + std::to_string(cycle) + ": " + message);
    }
    void clear() {
        reactive = false; dut.mem_req_ready = 0; dut.mem_resp_valid = 0; dut.mem_rdata = 0;
        for (auto &client : clients) {
            *client.req_valid = 0; *client.resp_ready = 0; *client.address = 0;
            *client.write = 0; *client.wdata = 0; *client.be = 15;
        }
    }
    void settle() {
        dut.clk = 0;
        if (reactive) { dut.mem_req_ready = 0; dut.mem_resp_valid = 0; }
        dut.eval();
        if (reactive) {
            // A legal responder may require prearmed response readiness before
            // accepting the request and returning data on that same edge.
            dut.mem_req_ready = dut.mem_resp_ready;
            dut.mem_resp_valid = dut.mem_req_valid && dut.mem_req_ready;
            dut.mem_rdata = 0xabcdef01u; dut.eval();
        }
    }
    void tick() {
        settle();
        if (dut.rst) {
            check(!dut.mem_req_valid && !dut.mem_resp_ready, "reset exposed an external memory transaction");
            request_stalled = false;
            for (auto &client : clients) {
                check(!*client.req_ready && !*client.resp_valid, "reset exposed a caller transaction");
                client.requests = client.responses = 0; client.response_stalled = false;
            }
        } else {
            int pending = 0; for (auto &client : clients) pending += client.requests - client.responses;
            if (pending) check(!dut.mem_req_valid, "new request offered on a pending response/retirement edge");
            if (request_stalled)
                check(dut.mem_req_valid && dut.mem_addr == held_address && dut.mem_wdata == held_data &&
                      dut.mem_write == held_write && dut.mem_be == held_be, "router changed a reserved request while stalled");
            request_stalled = dut.mem_req_valid && !dut.mem_req_ready;
            held_address = dut.mem_addr; held_data = dut.mem_wdata; held_write = dut.mem_write; held_be = dut.mem_be;
            int accepts = 0, retires = 0;
            for (auto &client : clients) {
                const bool request = *client.req_valid && *client.req_ready;
                const bool response = *client.resp_valid && *client.resp_ready;
                if (client.response_stalled)
                    check(*client.resp_valid && *client.rdata == client.held_response, "stalled response changed owner or payload");
                client.response_stalled = *client.resp_valid && !*client.resp_ready;
                client.held_response = *client.rdata;
                if (*client.resp_valid)
                    check(client.requests > client.responses || request, "response routed without an accepted owner");
                client.requests += request; client.responses += response; accepts += request; retires += response;
                check(client.requests - client.responses >= 0 && client.requests - client.responses <= 1,
                      "router lost or duplicated a transaction");
            }
            check(accepts <= 1 && accepts == bool(dut.mem_req_valid && dut.mem_req_ready), "request was duplicated or lost in arbitration");
            check(retires <= 1 && retires == bool(dut.mem_resp_valid && dut.mem_resp_ready), "response was duplicated or lost in routing");
            pending = 0; for (auto &client : clients) pending += client.requests - client.responses;
            check(pending <= 1, "physical memory accepted multiple outstanding requests");
        }
        dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); ++cycle;
    }
    template <class Predicate> void wait_for(Predicate predicate, const std::string &message) {
        for (int i = 0; i < 80; ++i) { settle(); if (predicate()) return; tick(); }
        check(false, message);
    }
    void idle(int count) {
        for (int i = 0; i < count; ++i) {
            settle(); check(!dut.mem_req_valid, "idle replayed a memory request");
            for (auto &client : clients) check(!*client.resp_valid, "idle replayed a memory response");
            tick();
        }
    }
    void reset() {
        reactive = false; dut.rst = 1; dut.mem_req_ready = 1; dut.mem_resp_valid = 1;
        for (auto &client : clients) { *client.req_valid = 1; *client.resp_ready = 1; }
        tick(); tick(); clear(); dut.rst = 0; idle(5);
    }
    void offer(int index, unsigned address, bool write, unsigned data) {
        auto &client = clients[index];
        *client.req_valid = 1; *client.address = address; *client.write = write; *client.wdata = data; *client.be = 15;
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Bench b; b.reset();
        b.offer(0, 3, true, 0x11111111u); b.offer(1, 5, false, 0x22222222u);
        b.wait_for([&]() { return b.dut.mem_req_valid; }, "contended request never reserved an owner");
        int owner = b.dut.mem_addr == 3 ? 0 : 1, other = 1 - owner;
        b.check(b.dut.mem_addr == (owner ? 5u : 3u), "router offered an unknown address");
        for (int i = 0; i < 32; ++i) b.tick();
        b.dut.mem_req_ready = 1; b.dut.mem_resp_valid = 1; b.dut.mem_rdata = 0x12345678u;
        b.settle();
        b.check(*b.clients[owner].req_ready && *b.clients[owner].resp_valid && !b.dut.mem_resp_ready,
                "acceptance-edge response was not exposed to its blocked caller");
        b.tick();
        *b.clients[owner].req_valid = 0; *b.clients[owner].address = 99; *b.clients[owner].wdata = 0x6badcafe;
        b.dut.mem_req_ready = 0;
        for (int i = 0; i < 32; ++i) {
            b.settle();
            b.check(*b.clients[owner].resp_valid && *b.clients[owner].rdata == 0x12345678u && !*b.clients[other].resp_valid,
                    "removing the accepted request changed response ownership");
            b.tick();
        }
        *b.clients[owner].resp_ready = 1; b.tick();
        b.dut.mem_resp_valid = 0; b.dut.mem_rdata = 0x6badcafe; *b.clients[owner].resp_ready = 0;
        b.wait_for([&]() { return b.dut.mem_req_valid; }, "waiting contender was starved after retirement");
        b.check(b.dut.mem_addr == (other ? 5u : 3u), "waiting contender inherited another payload");
        *b.clients[other].resp_ready = 1;
        b.dut.mem_req_ready = 1; b.dut.mem_resp_valid = 1; b.dut.mem_rdata = 0x87654321u;
        b.settle(); b.check(*b.clients[other].req_ready && *b.clients[other].resp_valid && b.dut.mem_resp_ready,
                           "same-edge request/response did not transfer to the second caller");
        b.tick(); *b.clients[other].req_valid = 0; *b.clients[other].resp_ready = 0;
        b.dut.mem_req_ready = 0; b.dut.mem_resp_valid = 0; b.idle(7);
        for (auto &client : b.clients) b.check(client.requests == 1 && client.responses == 1, "contended transaction did not retire exactly once");

        b.offer(0, 6, false, 0); *b.clients[0].resp_ready = 1; b.reactive = true;
        b.wait_for([&]() { return b.clients[0].responses == 2; }, "ready-dependent immediate responder deadlocked");
        *b.clients[0].req_valid = 0; b.clear(); b.idle(7);

        b.offer(1, 7, true, 0x33333333u); b.dut.mem_req_ready = 1;
        b.wait_for([&]() { return b.dut.mem_req_valid; }, "reset fixture never offered its request");
        b.dut.mem_resp_valid = 1; b.dut.mem_rdata = 0xfedcba98u; b.tick();
        *b.clients[1].req_valid = 0; b.dut.mem_req_ready = 0;
        for (int i = 0; i < 5; ++i) b.tick();
        b.reset();
        b.offer(0, 2, false, 0); *b.clients[0].resp_ready = 1; b.reactive = true;
        b.wait_for([&]() { return b.clients[0].responses == 1; }, "reset retained stale memory ownership");
        *b.clients[0].req_valid = 0; b.clear(); b.idle(9);
        b.dut.final(); std::cout << "concurrency checks passed\n";
    } catch (const std::exception &error) { std::cerr << error.what() << "\n"; return 1; }
}
"""


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
class ModularMemoryRTLTests(unittest.TestCase):
    def test_router_holds_owner_on_same_edge_blocked_response_and_serves_contenders(self):
        _simulate(self, _router_design(), {}, _ROUTER_BENCH)

    def test_aliases_forwarding_nested_control_and_memory_stalls(self):
        for encoding in ("binary", "one_hot"):
            for algorithm in ("asap", "alap"):
                with self.subTest(encoding=encoding, algorithm=algorithm):
                    design, library = _lower(self, encoding, algorithm)
                    self.assertEqual(sum(resource.kind == "inst" and resource.value == "uhls_fn_leaf"
                                         for resource in design.resources), 1)
                    self.assertEqual(sum(resource.kind == "inst" and resource.value == "uhls_fn_forward"
                                         for resource in design.resources), 1)
                    ports = {port.name for port in [*design.inputs, *design.outputs]}
                    self.assertNotIn("A", ports)
                    self.assertNotIn("B", ports)
                    self.assertFalse(any(name.endswith("_object") for name in ports))
                    for bank in ("A", "B"):
                        self.assertTrue({f"mem_{bank}_{field}" for field in
                                         ("req_valid", "req_ready", "resp_valid", "resp_ready", "addr", "write", "wdata", "be", "rdata")} <= ports)
                    _simulate(self, design, library, _MEMORY_BENCH)


if __name__ == "__main__":
    unittest.main()
