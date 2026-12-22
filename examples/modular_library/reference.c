// Complete source for the software testbench and whole-source comparison.
// The separately compiled callers in left.uir, right.uir and top.uir do not
// contain the helper definition below.
int32_t helper(int32_t P[8], int32_t Q[8], int32_t count, int32_t delta) {
    int32_t total = 0;
    int32_t i;
    for (i = 0; i < count; i = i + 1) {
        int32_t before = P[i];
        Q[i] = before + delta;
        total = total + P[i];
    }
    return total;
}

int32_t left(int32_t x, int32_t A[8], int32_t B[8]) {
    return helper(A, A, 2, x) + 1;
}

int32_t right(int32_t x, int32_t A[8], int32_t B[8]) {
    return helper(A, B, 3, x) - 1;
}

int32_t modular_library(int32_t x, int32_t A[8], int32_t B[8]) {
    int32_t a = left(x, A, B);
    int32_t b = right(x, A, B);
    return a + b;
}

int32_t main(void) {
    int32_t inputs[6] = {0, 3, -2, 5, 3, -7};
    int32_t expected[6] = {54, 66, 46, 74, 66, 26};
    int32_t A[8];
    int32_t B[8];
    int32_t errors = 0;
    int32_t test;
    int32_t i;
    for (test = 0; test < 6; test = test + 1) {
        for (i = 0; i < 8; i = i + 1) { A[i] = 10 + i; B[i] = 100 + i; }
        int32_t x = inputs[test];
        int32_t actual = modular_library(x, A, B);
        if (actual != expected[test]) {
            uhls_printf("modular_library case %d: result %d, expected %d", test, actual, expected[test]);
            errors = errors + 1;
        }
        for (i = 0; i < 8; i = i + 1) {
            int32_t expected_A = 10 + i;
            int32_t expected_B = 100 + i;
            if (i < 2) { expected_A = expected_A + x; expected_B = 10 + i + 2 * x; }
            else { if (i == 2) { expected_B = 12 + x; } }
            if (A[i] != expected_A) { errors = errors + 1; }
            if (B[i] != expected_B) { errors = errors + 1; }
        }
    }
    if (errors == 0) { uhls_printf("modular_library: all 6 cases passed"); }
    return errors;
}
