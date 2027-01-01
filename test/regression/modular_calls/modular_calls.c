int32_t helper(int32_t x) {
    return x * 3 + 1;
}

int32_t left(int32_t x) {
    return helper(x) + x;
}

int32_t right(int32_t x) {
    return helper(x + 2) - x;
}

int32_t modular_calls(int32_t x) {
    return left(x) + right(x);
}

// Software testbench; seq --top modular_calls excludes main from synthesis.
int32_t main(void) {
    int32_t inputs[12] = {-100000, -1024, -17, -1, 0, 1, 3, 17, 1024, 100000, 3, -17};
    // Independent expected values for 6*x + 8, including repeated calls.
    int32_t expected[12] = {-599992, -6136, -94, 2, 8, 14, 26, 110, 6152, 600008, 26, -94};
    int32_t errors = 0;
    int32_t i;

    for (i = 0; i < 12; i = i + 1) {
        int32_t actual = modular_calls(inputs[i]);
        if (actual != expected[i]) {
            uhls_printf("modular_calls(%d): got %d, expected %d", inputs[i], actual, expected[i]);
            errors = errors + 1;
        }
    }

    if (errors == 0) {
        uhls_printf("modular_calls: all 12 cases passed");
    }
    return errors;
}
