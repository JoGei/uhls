"""RTL acceptance for retained scalar loops and repeated shared-helper calls."""

from __future__ import annotations

import shutil
import unittest

from test.backend.test_modular_branches import (
    _branch_harness, _call_prefixes, _lower_roundtripped, _observe_calls,
)
from test.backend.test_modular_concurrency import _endpoint, _simulate, _substitute_variable_latency_helper


_SWAP_SOURCE = """
int32_t loop_swap_case(int32_t x) {
    int32_t a = x + 1;
    int32_t b = x - 2;
    int32_t i;
    for (i = 0; i < x; i = i + 1) {
        int32_t old = a;
        a = b;
        b = old;
    }
    return a * 100 + b;
}
"""

_HEADER_SOURCE = """
int32_t header_limit(int32_t x) { return x; }
int32_t loop_header_case(int32_t x) {
    int32_t total = 0;
    int32_t i;
    for (i = 0; header_limit(i) < x; i = i + 1) {
        total = total + i + 1;
    }
    return total * 10 + i;
}
"""

_CALLS_SOURCE = """
int32_t helper(int32_t x) { return x * 3 + 1; }
int32_t loop_calls_case(int32_t x) {
    int32_t total = x * 7;
    int32_t a = x + 1;
    int32_t b = x - 2;
    int32_t i;
    int32_t j;
    for (i = 0; i < x; i = i + 1) {
        int32_t old = a;
        a = b;
        b = old;
        int32_t row = 0;
        if (i > 0) {
            for (j = 0; j < i; j = j + 1) {
                if (j < 2) { row = row + helper(1000 + i * 10 + j); }
                else { row = row + helper(2000 + i * 10 + j); }
            }
        }
        total = total + row + helper(3000 + i);
        if (i > 2) { total = total + helper(4000 + i); }
    }
    return total + a * 10 + b;
}
"""


def _loop_harness(top, endpoints, body):
    # A loop reuses its static callsite. Keep the existing stability monitors,
    # but enforce one outstanding request at a time instead of one ever.
    return (_branch_harness(top, endpoints, body)
            .replace('check(call.requests <= 1, name + " request replayed after acceptance");',
                     'check(call.requests - call.responses <= 1, name + " accepted overlapping iterations");')
            .replace('if (call.responses)\n                    check(call.responses == 1, name + " response captured more than once");', ""))


_SWAP_BODY = r"""
        auto expected = [](int x) {
            const int a = x + 1, other = x - 2;
            return x > 0 && x % 2 ? other * 100 + a : a * 100 + other;
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick();
            b.dut.rst = 0; b.dut.req_valid = 0; b.dut.resp_ready = 0;
            b.clear_counts(); b.idle(5);
        };
        auto run = [&](int x) {
            b.accept(x);
            b.wait_for([&]() { return b.dut.resp_valid; }, "loop swap response timeout", 2000);
            b.check(static_cast<int32_t>(b.dut.result) == expected(x), "loop-carried updates were not simultaneous");
            b.retire(expected(x));
        };
        reset();
        for (int x : {-3, 0, 1, 2, 5, 6, 0, 3, -1, 4, 1, 7}) run(x);
        b.accept(7); for (int i = 0; i < 13; ++i) b.tick();
        b.check(!b.dut.resp_valid, "midloop reset fixture completed too early");
        reset(); b.idle(15); run(0); run(2); run(1);
        b.accept(5);
        b.wait_for([&]() { return b.dut.resp_valid; }, "held loop reset fixture timed out", 2000);
        for (int i = 0; i < 7; ++i) b.tick();
        reset(); b.idle(13); run(-2); run(6);
"""

_HEADER_BODY = r"""
        auto &call = b.calls[0];
        int iterations = 0;
        bool active = false;
        unsigned random = 0x9a231u;
        auto next_random = [&]() { random = random * 1664525u + 1013904223u; return random; };
        auto clear_inputs = [&]() { *call.req_ready = 0; *call.resp_valid = 0; *call.result = 0x6badcafe; };
        auto expected = [&]() { return iterations * (iterations + 1) * 5 + iterations; };
        b.observe = [&]() {
            if (!active) return;
            if (*call.req_valid) {
                const int index = call.requests - (*call.req_ready ? 1 : 0);
                b.check(index <= iterations, "header call replayed after its false condition");
                b.check(static_cast<int32_t>(*call.argument) == index, "header call used an old/new iteration value");
                b.check(index == call.responses, "next header began before its previous response was captured");
            }
            if (b.dut.resp_valid) {
                b.check(call.requests == iterations + 1 && call.responses == iterations + 1,
                        "loop omitted the final false header call or executed an extra one");
                b.check(static_cast<int32_t>(b.dut.result) == expected(), "header-controlled iteration result incorrect");
            }
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick(); active = false; clear_inputs();
            b.dut.rst = 0; b.dut.req_valid = 0; b.dut.resp_ready = 0;
            b.clear_counts(); b.idle(5);
        };
        auto run = [&](int x) {
            iterations = x > 0 ? x : 0; active = true; clear_inputs(); b.accept(x);
            for (int index = 0; index <= iterations; ++index) {
                b.wait_for([&]() { return *call.req_valid; }, "header request did not repeat", 1000);
                for (unsigned count = 2 + next_random() % 9; count; --count) b.tick();
                *call.req_ready = 1; b.tick(); *call.req_ready = 0;
                b.check(call.requests == index + 1, "header request did not accept once");
                for (unsigned count = 2 + next_random() % 13; count; --count) b.tick();
                *call.result = index; *call.resp_valid = 1;
                b.wait_for([&]() { return call.responses == index + 1; }, "header response did not complete");
                *call.resp_valid = 0; *call.result = 0x6badcafe;
            }
            b.retire(expected()); active = false;
        };
        clear_inputs(); reset();
        for (int x : {-2, 0, 1, 3, 5, 0, 2}) run(x);
        iterations = 4; active = true; clear_inputs(); b.accept(4);
        b.wait_for([&]() { return *call.req_valid; }, "pending header reset fixture did not start");
        *call.req_ready = 1; b.tick(); *call.req_ready = 0;
        for (int i = 0; i < 7; ++i) b.tick();
        b.check(call.requests == 1 && call.responses == 0, "header reset fixture had no pending response");
        reset(); b.idle(17); run(0); run(1); run(4);
"""


_CALLS_BODY = r"""
        unsigned random = 0xa529f19u;
        auto next_random = [&]() { random = random * 1664525u + 1013904223u; return random; };
        int x = 0, expected_result = 0, request_stalls = 0, response_waits = 0;
        bool active = false, freeze_responses = false;
        std::vector<std::vector<int>> wanted(4);
        std::vector<int> seen(4), returned(4), endpoint_tags(4, -1), pending_argument(4);
        std::vector<bool> pending(4);
        auto prepare = [&](int value) {
            wanted.assign(4, {});
            expected_result = value * 7;
            auto add = [&](int tag, int argument) {
                wanted[tag].push_back(argument); expected_result += argument * 3 + 1;
            };
            for (int i = 0; i < value; ++i) {
                for (int j = 0; j < i; ++j) {
                    int tag = j < 2 ? 0 : 1;
                    add(tag, (tag + 1) * 1000 + i * 10 + j);
                }
                add(2, 3000 + i);
                if (i > 2) add(3, 4000 + i);
            }
            int a = value + 1, other = value - 2;
            expected_result += value > 0 && value % 2 ? other * 10 + a : a * 10 + other;
        };
        auto counts_match = [&]() {
            for (int tag = 0; tag < 4; ++tag)
                if (seen[tag] != static_cast<int>(wanted[tag].size()) || returned[tag] != seen[tag]) return false;
            return true;
        };
        _MODEL_SETUP_
        b.observe = [&]() {
            if (!active) return;
            for (unsigned index = 0; index < b.calls.size(); ++index) {
                auto &call = b.calls[index];
                if (*call.req_valid) {
                    const int argument = static_cast<int32_t>(*call.argument);
                    const int tag = argument / 1000 - 1;
                    b.check(tag >= 0 && tag < 4, "loop call used an uncaptured argument");
                    b.check(endpoint_tags[index] < 0 || endpoint_tags[index] == tag,
                            "loop callsite changed branch identity");
                    b.check(seen[tag] < static_cast<int>(wanted[tag].size()), "inactive arm or extra iteration issued a call");
                    b.check(argument == wanted[tag][seen[tag]], "inner-loop reentry or loop-carried call argument is wrong");
                    request_stalls += !*call.req_ready;
                    if (*call.req_ready) {
                        b.check(!pending[index], "one loop callsite accepted two pending iterations");
                        endpoint_tags[index] = tag; pending_argument[index] = argument;
                        pending[index] = true; ++seen[tag];
                    }
                }
                if (*call.resp_valid) {
                    b.check(pending[index], "loop call produced a response without ownership");
                    b.check(static_cast<int32_t>(*call.result) == pending_argument[index] * 3 + 1,
                            "loop response was routed to another iteration/caller");
                    if (*call.resp_ready) {
                        pending[index] = false; ++returned[endpoint_tags[index]];
                    }
                }
                _MODEL_OBSERVE_
            }
            _MODEL_POST_OBSERVE_
            if (b.dut.resp_valid) {
                b.check(counts_match(), "loop exited before its selected calls completed");
                b.check(static_cast<int32_t>(b.dut.result) == expected_result,
                        "nested loop/branch merge result incorrect for input " + std::to_string(x));
            }
        };
        auto clear = [&]() {
            seen.assign(4, 0); returned.assign(4, 0); endpoint_tags.assign(4, -1);
            pending.assign(4, false); pending_argument.assign(4, 0);
            _MODEL_CLEAR_
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick(); active = false; freeze_responses = false; clear();
            b.dut.rst = 0; b.dut.req_valid = 0; b.dut.resp_ready = 0;
            b.clear_counts(); b.idle(5);
        };
        auto begin = [&](int value) {
            x = value; clear(); prepare(value); active = true; b.accept(value);
        };
        auto run = [&](int value) {
            begin(value);
            b.wait_for([&]() { return b.dut.resp_valid; }, "nested loop response timeout", 8000);
            for (unsigned i = 0, count = 1 + next_random() % 19; i < count; ++i) b.tick();
            b.retire(expected_result); b.check(counts_match(), "loop call count changed after retirement");
            active = false;
        };
        reset();
        for (int value : {-3, 0, 1, 2, 4, 5, 0, 3, -1, 6, 2}) run(value);
        begin(5);
        b.wait_for([&]() { return returned[0] > 0; }, "reset fixture never entered its inner loop", 2000);
        freeze_responses = true;
        b.wait_for([&]() { for (bool busy : pending) if (busy) return true; return false; },
                   "miditeration reset fixture never accepted a call", 2000);
        for (int i = 0; i < 7; ++i) b.tick();
        b.check(!b.dut.resp_valid, "reset fixture did not retain pending loop work");
        bool outstanding = false; for (bool busy : pending) outstanding |= busy;
        b.check(outstanding, "reset fixture did not retain an outstanding helper call");
        reset(); b.idle(17); run(0); run(3);
        begin(4);
        b.wait_for([&]() { return b.dut.resp_valid; }, "held loop reset fixture timed out", 8000);
        for (int i = 0; i < 7; ++i) b.tick();
        reset(); b.idle(13); run(1); run(-2); run(5);
        b.check(request_stalls > 0, "test did not exercise callee request backpressure");
        b.check(response_waits > 0, "test did not exercise callee response delay/backpressure");
        _MODEL_CHECK_
"""


_ISOLATED_MODEL = {
    "_MODEL_SETUP_": r"""
        struct Service { int admission = -1, delay = -1, argument = 0; bool busy = false; };
        std::vector<Service> service(4);
        b.drive = [&]() {
            for (unsigned index = 0; index < b.calls.size(); ++index) {
                auto &call = b.calls[index]; auto &model = service[index];
                *call.req_ready = 0; *call.resp_valid = 0; *call.result = 0x6badcafe;
                if (b.dut.rst || !active) continue;
                if (!model.busy) {
                    if (*call.req_valid && model.admission < 0) model.admission = 2 + next_random() % 7;
                    if (model.admission > 0) --model.admission;
                    *call.req_ready = model.admission == 0 && next_random() % 4 == 0;
                } else {
                    if (model.delay > 0) { --model.delay; ++response_waits; }
                    if (!freeze_responses && model.delay == 0) {
                        *call.resp_valid = 1; *call.result = model.argument * 3 + 1;
                    }
                }
            }
        };
    """,
    "_MODEL_OBSERVE_": r"""
                if (*call.req_valid && *call.req_ready) {
                    service[index].busy = true; service[index].argument = static_cast<int32_t>(*call.argument);
                    service[index].admission = -1; service[index].delay = 2 + next_random() % 13;
                }
                if (*call.resp_valid && *call.resp_ready) service[index].busy = false;
    """,
    "_MODEL_CLEAR_": "service.assign(4, Service{});",
    "_MODEL_POST_OBSERVE_": "",
    "_MODEL_CHECK_": "",
}

_COMPOSED_MODEL = {
    "_MODEL_SETUP_": r"""
        std::vector<CData *> permit = {&b.dut.permit_h0, &b.dut.permit_h1, &b.dut.permit_h2, &b.dut.permit_h3};
        std::vector<int> delay(4, -1), retired(4);
        bool contended = false;
        b.drive = [&]() {
            for (unsigned index = 0; index < b.calls.size(); ++index) {
                if (b.dut.rst || !active) { *permit[index] = 0; continue; }
                if (retired[index] != b.calls[index].responses) {
                    retired[index] = b.calls[index].responses; delay[index] = -1; *permit[index] = 0;
                }
                if (*permit[index]) continue; // An exposed response is never withdrawn.
                if (*b.calls[index].resp_valid && delay[index] < 0) delay[index] = 2 + next_random() % 13;
                if (delay[index] > 0) { --delay[index]; ++response_waits; }
                if (!freeze_responses && delay[index] == 0) *permit[index] = 1;
            }
        };
    """,
    "_MODEL_OBSERVE_": "",
    "_MODEL_CLEAR_": "delay.assign(4, -1); retired.assign(4, 0); for (auto *value : permit) *value = 0;",
    "_MODEL_POST_OBSERVE_": r"""
            int contenders = 0, outstanding_calls = 0;
            for (unsigned index = 0; index < b.calls.size(); ++index) {
                contenders += *b.calls[index].req_valid || pending[index];
                outstanding_calls += pending[index];
            }
            contended |= contenders > 1;
            b.check(outstanding_calls <= 1, "capacity-one shared helper accepted overlapping requests");
    """,
    "_MODEL_CHECK_": 'b.check(contended, "test did not exercise arbitration between loop callsites");',
}


def _calls_body(model):
    body = _CALLS_BODY
    for token, code in model.items():
        body = body.replace(token, code)
    return body


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
class ModularLoopRTLTests(unittest.TestCase):
    def test_header_call_executes_final_false_test_even_with_zero_iterations(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _HEADER_SOURCE, "loop_header_case", encoding)
                caller = next(module for module in design.modules if module.name == "uhls_fn_loop_header_case")
                prefixes = _call_prefixes(caller)
                self.assertEqual(len(prefixes), 1)
                endpoints = [_endpoint("loop header", prefixes[0])]
                _simulate(self, caller, library, _loop_harness(caller.name, endpoints, _HEADER_BODY))

    def test_zero_one_many_iterations_and_parallel_loop_carried_updates(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _SWAP_SOURCE, "loop_swap_case", encoding)
                _simulate(self, design, library, _loop_harness(design.name, [], _SWAP_BODY))

    def test_nested_loop_calls_tolerate_randomized_service_stalls(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _CALLS_SOURCE, "loop_calls_case", encoding)
                caller = next(module for module in design.modules if module.name == "uhls_fn_loop_calls_case")
                prefixes = _call_prefixes(caller)
                self.assertEqual(len(prefixes), 4)
                endpoints = [_endpoint(f"loop helper {index}", prefix) for index, prefix in enumerate(prefixes)]
                _simulate(self, caller, library, _loop_harness(caller.name, endpoints, _calls_body(_ISOLATED_MODEL)))

    def test_nested_iterations_reuse_one_helper_and_hold_response_ownership(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _CALLS_SOURCE, "loop_calls_case", encoding)
                self.assertEqual(sum(resource.kind == "inst" and resource.value == "uhls_fn_helper"
                                     for resource in design.resources), 1)
                caller = next(module for module in design.modules if module.name == "uhls_fn_loop_calls_case")
                self.assertEqual(len(_call_prefixes(caller)), 4)
                design = _substitute_variable_latency_helper(_observe_calls(design, caller))
                endpoints = [_endpoint(f"shared loop helper {index}", f"tap_h{index}") for index in range(4)]
                _simulate(self, design, library, _loop_harness(design.name, endpoints, _calls_body(_COMPOSED_MODEL)))


if __name__ == "__main__":
    unittest.main()
