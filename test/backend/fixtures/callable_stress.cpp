// Python supplies the DUT name and endpoint bindings; monitors sample before edges.
#include "V_TOP_.h"
#include <verilated.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

enum class Kind { Left, Right, Helper, Top };
struct Sample {
    bool req_valid, req_ready, resp_valid, resp_ready;
    uint32_t arg0, result;
    bool request() const { return req_valid && req_ready; }
    bool response() const { return resp_valid && resp_ready; }
};
struct Channel {
    CData *req_valid, *req_ready, *resp_valid, *resp_ready;
    IData *arg0, *result;
    Sample sample() const {
        return {bool(*req_valid), bool(*req_ready), bool(*resp_valid),
                bool(*resp_ready), *arg0, *result};
    }
};
struct Monitor { bool request = false, response = false; uint32_t arg = 0, result = 0; };
struct Score {
    bool pending = false;
    uint32_t argument = 0;
    unsigned requests = 0, responses = 0;
};
struct Transaction { uint32_t argument = 0, result = 0; bool complete = false; };
struct Route {
    bool pending = false, admitted = false, returned = false;
    int owner = -1;
    uint32_t argument = 0, result = 0;
    unsigned accepted = 0, admissions = 0, returns = 0, retired = 0;
};
struct Coverage { uint64_t request_stalls = 0, response_stalls = 0; };
struct Random {
    uint64_t state = 1;
    uint32_t next() {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        return uint32_t(state >> 16);
    }
};
struct RandomGate {
    bool armed = false;
    unsigned remaining = 0;
    bool next(bool offered, Random &random, uint64_t &zero, uint64_t &maximum) {
        if (!armed) {
            if (!offered) return false;
            armed = true; remaining = random.next() % 32;
            zero += remaining == 0; maximum += remaining == 31;
        }
        if (remaining) { --remaining; return false; }
        return true;
    }
};
struct Hold {
    int remaining = -1;
    unsigned duration;
    explicit Hold(unsigned cycles = 32) : duration(cycles) {}
    bool next(bool offered) {
        if (!duration) return true;
        if (remaining < 0 && offered) remaining = int(duration);
        if (remaining < 0) return false;
        if (remaining) { --remaining; return false; }
        return true;
    }
};
struct Endpoint {
    std::string name;
    Kind kind;
    CData *permit_req, *permit_resp;
    Channel source, down;
    std::array<Monitor, 2> monitors{};
    Score score{};
    std::vector<Transaction> trace;
    Coverage coverage{};
    RandomGate request_gate{}, response_gate{};
    Endpoint(const char *n, Kind k, CData *rq, CData *rs, Channel s, Channel d)
        : name(n), kind(k), permit_req(rq), permit_resp(rs), source(s), down(d) {}
};

class Bench {
    V_TOP_ dut;
    std::vector<Endpoint> endpoints{_ENDPOINTS_};
    Channel top{&dut.req_valid, &dut.req_ready, &dut.resp_valid, &dut.resp_ready,
                &dut.x_0, &dut.result};
    Monitor top_monitor{};
    Score top_score{};
    Random random{}, workload{};
    std::array<Route, 3> routes{};
    std::vector<Transaction> top_trace;
    uint64_t seed = 0, cycle = 0, completed = 0, contention = 0, competitors = 0;
    uint64_t top_stalls = 0, random_zero = 0, random_maximum = 0;
    uint64_t left_waits = 0, right_waits = 0, parent_overlap = 0;
    std::string phase = "startup";
    bool active = false, buffered = false;
    int32_t input = 0;
    std::array<unsigned, 4> waiting_completions{};

    [[noreturn]] void fail(const std::string &name, const std::string &reason) const {
        throw std::runtime_error("seed=" + std::to_string(seed) + " cycle=" +
            std::to_string(cycle) + " phase=" + phase + " buffered=" +
            std::to_string(buffered) + " endpoint=" + name + ": " + reason);
    }
    void require(bool condition, const std::string &name, const std::string &reason) const {
        if (!condition) fail(name, reason);
    }
    size_t index(const std::string &name) const {
        for (size_t i = 0; i < endpoints.size(); ++i)
            if (endpoints[i].name == name) return i;
        fail(name, "missing endpoint binding");
    }
    static uint32_t expected(Kind kind, uint32_t argument) {
        int64_t x = int32_t(argument);
        switch (kind) {
        case Kind::Left: return uint32_t(9 * x + 23);
        case Kind::Right: return uint32_t(12 * x + 17);
        case Kind::Helper: return uint32_t(3 * x + 1);
        case Kind::Top: return uint32_t(34 * x + 5442);
        }
        return 0;
    }
    static unsigned count(const std::string &name) {
        return name == "lh" ? 3 : name == "rh" ? 4 : name == "helper" ? 9 : 1;
    }
    void stability(Monitor &previous, const Sample &now, const std::string &name) {
        if (previous.request)
            require(now.req_valid && now.arg0 == previous.arg, name, "request_stability");
        if (previous.response)
            require(now.resp_valid && now.result == previous.result, name, "response_stability");
        previous = {now.req_valid && !now.req_ready, now.resp_valid && !now.resp_ready,
                    now.arg0, now.result};
    }
    void score(Score &state, Kind kind, const Sample &now, const std::string &name) {
        // Check the occupancy before this edge: neither replacement acceptance
        // nor a response on the initial request edge belongs to this profile.
        if (now.resp_valid) {
            require(state.pending, name, "registered_response_without_prior_request");
            uint32_t wanted = expected(kind, state.argument);
            require(now.result == wanted, name, "wrong_result expected=" +
                    std::to_string(wanted) + " actual=" + std::to_string(now.result));
        }
        if (now.request()) {
            require(!state.pending, name, "capacity_one_duplicate_acceptance");
            require(active, name, "request_outside_invocation");
        }
        if (now.response()) { state.pending = false; ++state.responses; }
        if (now.request()) {
            state.pending = true; state.argument = now.arg0; ++state.requests;
        }
    }
    void argument(const Endpoint &endpoint, const Sample &now) {
        if (!now.request() || endpoint.name == "helper") return;
        int64_t wanted = input;
        const auto &name = endpoint.name;
        if (name == "tl" || name == "left") wanted += 100;
        else if (name == "tr" || name == "right") wanted += 200;
        else if (name == "td0") wanted += 300;
        else if (name == "td1") wanted += 400;
        else if (name == "lh") wanted += 100 + endpoint.score.requests;
        else if (name == "rh") wanted += 200 + endpoint.score.requests;
        require(now.arg0 == uint32_t(wanted), name, "wrong_argument_or_loop_iteration");
    }
    void route(Route &state, const std::string &callee, const std::vector<Sample> &samples,
               std::initializer_list<size_t> callers) {
        const Sample &down = samples[index(callee)];
        unsigned accepted = 0, retired = 0;
        int accepted_owner = -1, retired_owner = -1;
        for (size_t owner : callers) {
            if (samples[owner].request()) { ++accepted; accepted_owner = int(owner); }
            if (samples[owner].response()) { ++retired; retired_owner = int(owner); }
        }
        require(accepted <= 1, callee, "multiple_upstream_accepts");
        require(retired <= 1, callee, "multicast_response");
        if (!buffered) {
            require(accepted == unsigned(down.request()), callee, "request_owner_conservation");
            require(retired == unsigned(down.response()), callee, "response_owner_conservation");
        }
        const Route before = state;
        if (accepted) {
            require(!before.pending, callee, "buffer_capacity_one_duplicate_acceptance");
            state.pending = true; state.owner = accepted_owner;
            state.argument = samples[accepted_owner].arg0; ++state.accepted;
        }
        if (down.request()) {
            require((buffered ? before.pending : state.pending), callee,
                    "downstream_request_without_accepted_owner");
            require(!before.admitted, callee, "duplicate_downstream_admission");
            require(down.arg0 == state.argument, callee, "buffer_argument_mismatch");
            state.admitted = true; ++state.admissions;
        }
        if (down.response()) {
            require(before.pending && before.admitted, callee, "downstream_response_without_admission");
            require(!before.returned, callee, "duplicate_downstream_response");
            state.returned = true; state.result = down.result; ++state.returns;
        }
        if (retired) {
            require(before.pending && before.owner == retired_owner, callee,
                    callee == "helper" ? "wrong_helper_owner" : "wrong_callee_owner");
            require((buffered ? before.returned : state.returned), callee, "upstream_response_before_capture");
            require(samples[retired_owner].result == state.result, callee, "buffer_result_mismatch");
            state.pending = state.admitted = state.returned = false;
            state.owner = -1; ++state.retired;
        }
        require(state.retired <= state.returns && state.returns <= state.admissions &&
                state.admissions <= state.accepted && state.accepted - state.retired <= 1,
                callee, "buffer_phase_conservation");
    }
    void routing(const std::vector<Sample> &samples) {
        std::array<size_t, 4> callers{index("td0"), index("td1"), index("lh"), index("rh")};
        unsigned retired = 0, visible = 0;
        for (size_t owner : callers) retired += samples[owner].response();
        for (unsigned i = 0; i < callers.size(); ++i) {
            size_t owner = callers[i];
            const Sample downstream = endpoints[owner].down.sample();
            visible += downstream.req_valid;
            if (downstream.req_valid && !downstream.request()) {
                if (routes[2].owner >= 0 && routes[2].owner != int(owner)) {
                    ++competitors;
                    left_waits += endpoints[owner].name == "lh";
                    right_waits += endpoints[owner].name == "rh";
                }
                waiting_completions[i] += retired;
                require(waiting_completions[i] <= 4, endpoints[owner].name, "visible_request_starved");
            } else waiting_completions[i] = 0;
        }
        if (visible > 1) ++contention;
        route(routes[0], "left", samples, {index("tl")});
        route(routes[1], "right", samples, {index("tr")});
        route(routes[2], "helper", samples, {callers[0], callers[1], callers[2], callers[3]});
    }
    void record(std::vector<Transaction> &trace, const Sample &sample, const std::string &name) {
        if (sample.request()) trace.push_back({sample.arg0, 0, false});
        if (sample.response()) {
            require(!trace.empty() && !trace.back().complete, name, "trace_response_without_request");
            trace.back().result = sample.result; trace.back().complete = true;
        }
    }
    void print_trace() const {
        auto print = [&](const std::vector<Transaction> &trace) {
            std::cout << '[';
            bool first = true;
            for (const auto &transaction : trace) {
                require(transaction.complete, "trace", "unfinished_transaction");
                if (!first) std::cout << ',';
                first = false;
                std::cout << '[' << int32_t(transaction.argument) << ',' << int32_t(transaction.result) << ']';
            }
            std::cout << ']';
        };
        std::cout << "TRACE {\"case\":\"" << phase << "\",\"seed\":" << seed
                  << ",\"x\":" << input << ",\"calls\":{";
        bool first = true;
        for (const char *name : {"tl", "tr", "td0", "td1", "lh", "rh"}) {
            if (!first) std::cout << ',';
            first = false;
            std::cout << '\"' << name << "\":";
            print(endpoints[index(name)].trace);
        }
        std::cout << "},\"top\":"; print(top_trace); std::cout << "}\n";
    }
    void boundary(Endpoint &endpoint, const Sample &source, const Sample &down) {
        stability(endpoint.monitors[0], source, endpoint.name + "/source");
        stability(endpoint.monitors[1], down, endpoint.name + "/down");
        require(source.request() == down.request() && source.response() == down.response(),
                endpoint.name, "gate_transfer_mismatch");
        if (source.request()) require(source.arg0 == down.arg0, endpoint.name, "gate_argument_mismatch");
        if (source.response()) require(source.result == down.result, endpoint.name, "gate_result_mismatch");
        if (!active)
            require(!source.req_valid && !down.req_valid, endpoint.name, "idle_or_post_reset_request");
        if (down.resp_valid)
            require(endpoint.score.pending && down.result == expected(endpoint.kind, endpoint.score.argument),
                    endpoint.name, "downstream_response_without_request_or_wrong_result");
    }
    void reset_masking() {
        require(!dut.req_ready && !dut.resp_valid, "top", "reset_handshake_not_masked");
        for (const auto &endpoint : endpoints) {
            for (const Sample &sample : {endpoint.source.sample(), endpoint.down.sample()})
                require(!sample.req_valid && !sample.req_ready && !sample.resp_valid && !sample.resp_ready,
                        endpoint.name, "reset_handshake_not_masked");
        }
    }
    Sample step(bool checking = true) {
        dut.clk = 0; dut.eval();
        if (dut.rst) reset_masking();
        const Sample top_now = top.sample();
        if (checking) {
            std::vector<Sample> samples;
            for (auto &endpoint : endpoints) {
                Sample source = endpoint.source.sample(), down = endpoint.down.sample();
                samples.push_back(source);
                boundary(endpoint, source, down);
                endpoint.coverage.request_stalls += source.req_valid && !source.req_ready;
                endpoint.coverage.response_stalls += down.resp_valid && !down.resp_ready;
                argument(endpoint, source);
            }
            routing(samples);
            parent_overlap += endpoints[index("left")].score.pending && endpoints[index("right")].score.pending;
            for (size_t i = 0; i < endpoints.size(); ++i) {
                auto &endpoint = endpoints[i];
                score(endpoint.score, endpoint.kind, samples[i], endpoint.name);
                record(endpoint.trace, samples[i], endpoint.name);
                if (samples[i].request()) endpoint.request_gate = {};
                if (samples[i].response()) endpoint.response_gate = {};
                require(endpoint.score.requests <= count(endpoint.name), endpoint.name, "extra_request");
            }
            stability(top_monitor, top_now, "top");
            if (top_score.pending)
                require(!top_now.req_ready, "top", "request_ready_while_busy");
            score(top_score, Kind::Top, top_now, "top");
            record(top_trace, top_now, "top");
            top_stalls += top_now.resp_valid && !top_now.resp_ready;
        }
        dut.clk = 1; dut.eval(); ++cycle;
        dut.clk = 0; dut.eval();
        return top_now;
    }
    void permits(bool value) {
        for (auto &endpoint : endpoints) *endpoint.permit_req = *endpoint.permit_resp = value;
    }
    void clear_epoch() {
        top_monitor = {}; top_score = {}; routes = {}; waiting_completions = {}; top_trace.clear();
        for (auto &endpoint : endpoints) {
            endpoint.monitors = {}; endpoint.score = {};
            endpoint.trace.clear();
            endpoint.request_gate = {}; endpoint.response_gate = {};
        }
    }
    void reset() {
        active = false; dut.req_valid = 0; dut.resp_ready = 0; permits(true);
        dut.rst = 1; step(false); step(false);
        clear_epoch(); dut.rst = 0;
        for (int i = 0; i < 4; ++i) step();
    }
    void begin(int32_t value) {
        require(!top_score.pending, "top", "previous_invocation_not_drained");
        for (const auto &state : routes)
            require(!state.pending, "routing", "previous_invocation_not_drained");
        clear_epoch(); input = value; active = true;
        dut.x_0 = uint32_t(value); dut.req_valid = 1; dut.resp_ready = 0;
    }
    void poison_after_accept(const Sample &sample) {
        if (sample.request()) dut.req_valid = 0;
        if (!dut.req_valid) dut.x_0 = random.next();
    }
    void invoke(int32_t value, int held_endpoint = -1, bool randomized = false, unsigned hold_cycles = 32) {
        begin(value);
        Hold request_hold(hold_cycles), response_hold(hold_cycles), top_hold(hold_cycles);
        uint64_t previous_top_stalls = top_stalls;
        Coverage previous{};
        if (held_endpoint >= 0) previous = endpoints[held_endpoint].coverage;
        for (unsigned elapsed = 0; elapsed < 4000; ++elapsed) {
            for (size_t i = 0; i < endpoints.size(); ++i) {
                auto &endpoint = endpoints[i];
                bool request = true, response = true;
                if (int(i) == held_endpoint) {
                    request = request_hold.next(endpoint.source.sample().req_valid);
                    response = response_hold.next(endpoint.down.sample().resp_valid);
                } else if (randomized && elapsed < 1500) {
                    request = endpoint.request_gate.next(endpoint.source.sample().req_valid, random, random_zero, random_maximum);
                    response = endpoint.response_gate.next(endpoint.down.sample().resp_valid, random, random_zero, random_maximum);
                }
                *endpoint.permit_req = request; *endpoint.permit_resp = response;
            }
            dut.resp_ready = top_hold.next(bool(dut.resp_valid));
            Sample sample = step(); poison_after_accept(sample);
            if (!sample.response()) continue;
            require(top_score.requests == 1 && top_score.responses == 1, "top", "top_count_mismatch");
            for (const auto &endpoint : endpoints)
                require(!endpoint.score.pending && endpoint.score.requests == count(endpoint.name) &&
                        endpoint.score.responses == count(endpoint.name), endpoint.name, "exactly_once_count_mismatch");
            for (size_t i = 0; i < routes.size(); ++i) {
                const auto &state = routes[i];
                unsigned wanted = i == 2 ? 9 : 1;
                require(!state.pending && state.accepted == wanted && state.admissions == wanted &&
                        state.returns == wanted && state.retired == wanted, "routing", "route_count_mismatch");
            }
            require(top_stalls - previous_top_stalls >= hold_cycles, "top", "missing_directed_response_hold");
            if (held_endpoint >= 0) {
                const auto &endpoint = endpoints[held_endpoint];
                require(endpoint.coverage.request_stalls - previous.request_stalls >= hold_cycles &&
                        endpoint.coverage.response_stalls - previous.response_stalls >= hold_cycles,
                        endpoint.name, "missing_directed_holds cycles=" + std::to_string(hold_cycles));
            }
            active = false; permits(true); dut.resp_ready = 1;
            for (int i = 0; i < 8; ++i) step();
            print_trace();
            ++completed;
            return;
        }
        fail("top", "drain_timeout_after_permits_open");
    }
    void abort_at(unsigned point) {
        phase = "reset/" + std::to_string(point);
        begin(int32_t(point) - 7);
        auto &helper = endpoints[index("helper")];
        auto helper_callers = {index("td0"), index("td1"), index("lh"), index("rh")};
        unsigned held = 0;
        for (unsigned elapsed = 0; elapsed < 4000; ++elapsed) {
            permits(true); dut.resp_ready = 0;
            if (point == 0 && buffered)
                for (size_t owner : helper_callers) *endpoints[owner].permit_req = 0;
            else if (point == 0 || point == 4) *helper.permit_req = 0;
            if (point == 2) *helper.permit_resp = 0;
            if (point == 5)
                for (size_t owner : helper_callers) *endpoints[owner].permit_resp = 0;
            Sample sample = step(); poison_after_accept(sample);
            bool caller_offer = false, caller_response = false;
            for (size_t owner : helper_callers) {
                caller_offer |= endpoints[owner].source.sample().req_valid;
                caller_response |= endpoints[owner].down.sample().resp_valid;
            }
            const auto &route = routes[2];
            bool reached = false;
            if (point == 0)
                reached = buffered ? caller_offer && !route.pending :
                          helper.source.sample().req_valid && !helper.score.requests;
            if (point == 1) reached = helper.score.pending;
            if (point == 2) reached = helper.down.sample().resp_valid;
            if (point == 3) reached = dut.resp_valid;
            if (point == 4)
                reached = helper.source.sample().req_valid && !helper.score.requests &&
                          (!buffered || (route.pending && !route.admitted));
            if (point == 5)
                reached = caller_response && route.pending &&
                          (!buffered || (route.returned && !helper.score.pending && helper.score.responses > 0));
            if (reached && ++held >= (point == 1 ? 1u : 32u)) {
                reset(); phase = "reset_restart/" + std::to_string(point);
                invoke(13 - int32_t(point)); return;
            }
        }
        fail("reset", "reset_scenario_not_reached point=" + std::to_string(point));
    }
public:
    explicit Bench(bool buffered_mode = false) : buffered(buffered_mode) {}
    void check_monitors() {
        phase = "monitor_self_test"; active = true; buffered = false;
        unsigned checks = 0;
        auto rejects = [&](const std::string &label, auto operation) {
            try { operation(); }
            catch (const std::runtime_error &error) {
                require(std::string(error.what()).find(label) != std::string::npos,
                        "monitor", "wrong_diagnostic " + std::string(error.what()));
                ++checks; return;
            }
            fail("monitor", "fault_not_detected " + label);
        };
        const Sample request{true, true, false, false, 7, 0};
        const Sample response{false, false, true, true, 0, 22};
        Score legal{};
        score(legal, Kind::Helper, request, "legal");
        score(legal, Kind::Helper, response, "legal");
        require(!legal.pending && legal.requests == 1 && legal.responses == 1, "monitor", "legal_trace_rejected");
        Monitor monitor{};
        stability(monitor, {}, "legal");
        stability(monitor, {true, false, false, false, 7, 0}, "legal");
        stability(monitor, request, "legal");
        stability(monitor, {false, false, true, false, 0, 22}, "legal");
        stability(monitor, response, "legal");
        for (bool withdraw : {false, true}) {
            rejects("request_stability", [&] {
                Monitor held{true, false, 7, 0};
                stability(held, {!withdraw, false, false, false, withdraw ? 7u : 8u, 0}, "injected");
            });
            rejects("response_stability", [&] {
                Monitor held{false, true, 0, 22};
                stability(held, {false, false, !withdraw, false, 0, withdraw ? 22u : 23u}, "injected");
            });
        }
        rejects("registered_response_without_prior_request", [&] {
            Score empty{}; score(empty, Kind::Helper, response, "injected");
        });
        rejects("registered_response_without_prior_request", [&] {
            Score empty{}; score(empty, Kind::Helper, {true, true, true, true, 7, 22}, "injected");
        });
        for (bool retire : {false, true}) rejects("capacity_one_duplicate_acceptance", [&] {
            Score occupied{true, 7, 1, 0};
            score(occupied, Kind::Helper, {true, true, retire, retire, 7, 22}, "injected");
        });
        rejects("wrong_result", [&] {
            Score occupied{true, 7, 1, 0};
            score(occupied, Kind::Helper, {false, false, true, true, 0, 23}, "injected");
        });
        rejects("gate_transfer_mismatch", [&] {
            auto &endpoint = endpoints[index("td0")]; endpoint.monitors = {};
            boundary(endpoint, request, {});
        });
        for (auto &endpoint : endpoints)
            for (Channel channel : {endpoint.source, endpoint.down}) {
                *channel.req_valid = *channel.req_ready = *channel.resp_valid = *channel.resp_ready = 0;
            }
        rejects("wrong_helper_owner", [&] {
            std::vector<Sample> samples(endpoints.size());
            samples[index("helper")] = samples[index("lh")] = response;
            routes[2] = {true, true, false, int(index("rh")), 7, 0, 1, 1, 0, 0};
            routing(samples);
        });
        clear_epoch();
        rejects("registered_response_without_prior_request", [&] {
            score(top_score, Kind::Top, response, "post_reset");
        });
        auto transfer = [&](Route &state, const Sample &up, const Sample &down) {
            std::vector<Sample> samples(endpoints.size());
            samples[index("td0")] = up; samples[index("helper")] = down;
            route(state, "helper", samples, {index("td0"), index("rh")});
        };
        Route direct{};
        transfer(direct, request, request); transfer(direct, response, response);
        require(!direct.pending && direct.retired == 1, "monitor", "legal_direct_route_rejected");
        buffered = true;
        Route queued{};
        transfer(queued, request, {}); transfer(queued, {}, request);
        transfer(queued, {}, response); transfer(queued, response, {});
        require(!queued.pending && queued.retired == 1, "monitor", "legal_buffered_route_rejected");
        const Route accepted{true, false, false, int(index("td0")), 7, 0, 1, 0, 0, 0};
        const Route admitted{true, true, false, int(index("td0")), 7, 0, 1, 1, 0, 0};
        const Route returned{true, true, true, int(index("td0")), 7, 22, 1, 1, 1, 0};
        rejects("downstream_request_without_accepted_owner", [&] {
            Route empty{}; transfer(empty, {}, request);
        });
        rejects("downstream_request_without_accepted_owner", [&] {
            Route empty{}; transfer(empty, request, request);
        });
        rejects("buffer_capacity_one_duplicate_acceptance", [&] {
            Route occupied = accepted; transfer(occupied, request, {});
        });
        rejects("buffer_argument_mismatch", [&] {
            Route occupied = accepted;
            transfer(occupied, {}, {true, true, false, false, 8, 0});
        });
        rejects("downstream_response_without_admission", [&] {
            Route occupied = accepted; transfer(occupied, {}, response);
        });
        rejects("duplicate_downstream_admission", [&] {
            Route occupied = admitted; transfer(occupied, {}, request);
        });
        rejects("upstream_response_before_capture", [&] {
            Route occupied = admitted; transfer(occupied, response, {});
        });
        rejects("upstream_response_before_capture", [&] {
            Route occupied = admitted; transfer(occupied, response, response);
        });
        rejects("buffer_result_mismatch", [&] {
            Route occupied = returned;
            transfer(occupied, {false, false, true, true, 0, 23}, {});
        });
        rejects("duplicate_downstream_response", [&] {
            Route occupied = returned; transfer(occupied, {}, response);
        });
        std::cout << "callable monitor checks passed rejected=" << checks << '\n';
    }
    void run(uint64_t first_seed, unsigned seeds) {
        require(endpoints.size() == 9, "bindings", "expected_nine_endpoints");
        seed = first_seed; random.state = seed + 0x9e3779b97f4a7c15ULL; reset();
        phase = "all_open"; invoke(0, -1, false, 0);
        require(parent_overlap && left_waits && right_waits, "helper", "missing_parent_overlap_or_loop_contention");
        for (unsigned duration : {1u, 32u})
            for (size_t i = 0; i < endpoints.size(); ++i) {
                phase = "directed/" + endpoints[i].name + "/" + std::to_string(duration);
                invoke(int32_t(i) - 4, int(i), false, duration);
            }
        for (unsigned point = 0; point < 6; ++point) abort_at(point);
        for (unsigned i = 0; i < seeds; ++i) {
            seed = first_seed + i; random.state = seed + 0x9e3779b97f4a7c15ULL;
            workload.state = seed + 0xd1b54a32d192ed03ULL;
            if (!random.state) random.state = 1;
            if (!workload.state) workload.state = 1;
            phase = "random_reset"; reset();
            for (unsigned repeat = 0; repeat < 2; ++repeat) {
                phase = "random/" + std::to_string(repeat);
                invoke(int32_t(workload.next() % 64) - 32, -1, true);
            }
        }
        for (const auto &endpoint : endpoints)
            require(endpoint.coverage.request_stalls && endpoint.coverage.response_stalls,
                    endpoint.name, "missing_boundary_stall_coverage");
        require(contention && competitors, "helper", "missing_contention_or_waiting_competitor_coverage");
        std::cout << "callable stress checks passed seeds=" << seeds << " completed=" << completed
                  << " buffered=" << buffered << " cycles=" << cycle << " contention=" << contention
                  << " random_delay_0=" << random_zero << " random_delay_31=" << random_maximum << '\n';
        dut.final();
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    uint64_t seed = 0; unsigned seeds = 100; bool check_monitors = false, buffered = false;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string flag = argv[i];
            if (flag == "--check-monitors") check_monitors = true;
            else if (flag == "--buffered") buffered = true;
            else if ((flag == "--seed" || flag == "--seeds") && i + 1 < argc) {
                uint64_t value = std::stoull(argv[++i]);
                if (flag == "--seed") seed = value; else seeds = unsigned(value);
            } else throw std::runtime_error("expected --seed N --seeds COUNT, --buffered or --check-monitors");
        }
        Bench bench(buffered);
        if (check_monitors) bench.check_monitors(); else bench.run(seed, seeds);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "callable stress failure: " << error.what() << '\n';
        return 1;
    }
}
