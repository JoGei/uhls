int32_t helper(int32_t x) {
    return x * 3 + 1;
}

int32_t modular_branches(int32_t x) {
    // Keep a value live across branch-local calls to the shared helper.
    int32_t live = x * 7;
    int32_t value = x + 2;

    if (x < 0) {
        value = helper(101);
        if (x < -5) {
            value = value + helper(102);
        } else {
            value = value - 2;
        }
    } else {
        if (x > 4) {
            value = helper(103);
        } else {
            // An empty arm preserves the value computed before the branch.
        }
    }

    // This condition uses the scalar merged from the selected earlier arm.
    if (value > 250) {
        value = value + helper(104);
    } else {
        value = value - 3;
    }
    return live + value;
}

// Software testbench; seq --top modular_branches excludes main from synthesis.
int32_t main(void) {
    int32_t inputs[16] = {-12, -6, -5, -1, 0, 1, 4, 5, 17, -8, 2, 9, -5, 4, -12, 5};
    int32_t expected[16] = {840, 882, 580, 608, -1, 7, 31, 658, 742, 868, 15, 686, 580, 31, 840, 658};
    int32_t errors = 0;
    int32_t i;

    for (i = 0; i < 16; i = i + 1) {
        int32_t actual = modular_branches(inputs[i]);
        if (actual != expected[i]) {
            uhls_printf("modular_branches(%d): got %d, expected %d", inputs[i], actual, expected[i]);
            errors = errors + 1;
        }
    }

    if (errors == 0) {
        uhls_printf("modular_branches: all 16 cases passed");
    }
    return errors;
}
