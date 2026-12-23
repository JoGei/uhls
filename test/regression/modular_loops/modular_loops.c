int32_t helper(int32_t x) {
    return x * 3 + 1;
}

int32_t modular_loops(int32_t x) {
    int32_t total = x * 7;
    int32_t a = x + 1;
    int32_t b = x - 2;
    int32_t i;
    int32_t j;

    for (i = 0; i < x; i = i + 1) {
        // Both loop-carried assignments must use the previous iteration's values.
        int32_t old = a;
        a = b;
        b = old;

        int32_t row = 0;
        if (i > 0) {
            // Reenter the inner loop with a fresh j and row on each outer turn.
            for (j = 0; j < i; j = j + 1) {
                if (j < 2) {
                    row = row + helper(1000 + i * 10 + j);
                } else {
                    row = row + helper(2000 + i * 10 + j);
                }
            }
        }
        total = total + row + helper(3000 + i);
        if (i > 2) {
            total = total + helper(4000 + i);
        }
    }
    return total + a * 10 + b;
}

// Software testbench; seq --top modular_loops excludes main from synthesis.
int32_t main(void) {
    int32_t inputs[16] = {-3, 0, 1, 2, 4, 5, 0, 3, -1, 6, 2, 1, 5, 0, 4, -2};
    int32_t expected[16] = {-46, 8, 9000, 21080, 69550, 109069, 8, 36203, -10, 154931, 21080, 9000, 109069, 8, 69550, -28};
    int32_t errors = 0;
    int32_t index;

    for (index = 0; index < 16; index = index + 1) {
        int32_t actual = modular_loops(inputs[index]);
        if (actual != expected[index]) {
            uhls_printf("modular_loops(%d): got %d, expected %d", inputs[index], actual, expected[index]);
            errors = errors + 1;
        }
    }

    if (errors == 0) {
        uhls_printf("modular_loops: all 16 cases passed");
    }
    return errors;
}
