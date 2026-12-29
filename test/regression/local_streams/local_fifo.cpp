#include "Vlocal_fifo.h"
#include "verilated.h"
#include <iostream>
#include <stdexcept>

#ifndef RESIDUAL
#define RESIDUAL 0
#endif

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vlocal_fifo d;
    auto check = [](bool condition, const char *message) {
        if (!condition) throw std::runtime_error(message);
    };
    auto settle = [&]() { d.clk = 0; d.eval(); };
    auto tick = [&]() { settle(); d.clk = 1; d.eval(); settle(); };
    auto reset = [&]() {
        d.rst = 1; d.req_valid = 1; d.resp_ready = 1; settle();
        check(!d.req_ready && !d.resp_valid, "reset exposed a transaction");
        tick(); tick(); d.rst = 0; d.req_valid = 0; d.resp_ready = 0; settle();
        check(d.req_ready && !d.resp_valid, "reset did not restore idle");
    };
    try {
        d.clk = 0; d.rst = 0; d.req_valid = 0; d.resp_ready = 0; d.value = 0;
        reset();
#if RESIDUAL
        // Returning cannot discard a token still owned by this invocation.
        d.value = 73; d.req_valid = 1; tick(); d.resp_ready = 1;
        for (int wait = 0; wait < 500; ++wait) {
            check(!d.resp_valid && !d.req_ready, "undrained invocation retired or admitted new work");
            tick();
        }
        reset();
#else
        // Exercise wrapped head/tail pointers across invocations, including u8 overflow.
        for (int value : {0, 7, 251, 255, 19, 83}) {
            check(d.req_ready, "local FIFO did not become ready");
            d.value = value; d.req_valid = 1; tick(); d.req_valid = 0; d.value = 42;
            for (int wait = 0; wait < 500 && !d.resp_valid; ++wait) tick();
            const unsigned expected = (18 * value + 51) & 255;
            check(d.resp_valid && d.result == expected, "FIFO lost, reordered, or leaked a token");
            d.req_valid = 1;
            for (int hold = 0; hold < 12; ++hold) {
                check(d.resp_valid && d.result == expected && !d.req_ready, "held completion changed");
                tick();
            }
            d.req_valid = 0; d.resp_ready = 1; tick(); d.resp_ready = 0;
        }
        // Cancel at different points in filling, draining, and waiting for completion.
        for (int delay : {1, 4, 8, 15, 30, 60}) {
            reset(); d.value = 17; d.req_valid = 1; tick(); d.req_valid = 0;
            for (int i = 0; i < delay; ++i) tick();
            reset(); d.value = 9; d.req_valid = 1; tick(); d.req_valid = 0;
            for (int wait = 0; wait < 500 && !d.resp_valid; ++wait) tick();
            check(d.resp_valid && d.result == ((18 * 9 + 51) & 255), "reset retained FIFO contents");
        }
#endif
        d.final(); std::cout << "local FIFO checks passed\n";
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
