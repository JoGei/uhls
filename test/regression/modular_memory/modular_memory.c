int32_t leaf(int32_t P[8], int32_t Q[8], int32_t index, int32_t delta) {
    int32_t before = P[index];
    Q[index] = before + delta;
    // When P and Q alias, this read must see the preceding write.
    return P[index];
}

int32_t forward(int32_t P[8], int32_t Q[8], int32_t index, int32_t delta) {
    return leaf(P, Q, index, delta);
}

int32_t modular_memory(int32_t x, int32_t A[8], int32_t B[8]) {
    int32_t a = forward(A, A, 1, x);
    int32_t b = forward(A, B, 2, a);
    int32_t c = forward(B, A, 3, b);
    int32_t total = a + b + c;
    int32_t i;
    int32_t j;

    // A[0] is read on every condition test, including the final false test.
    for (i = 0; i < A[0]; i = i + 1) {
        for (j = 0; j < 2; j = j + 1) {
            int32_t index = 1 + i * 2 + j;
            int32_t value = A[index];
            if (j == 0) {
                B[index] = value + x;
            } else {
                B[index] = value - x;
            }
            total = total + B[index];
        }
    }
    return total + A[1] + B[2];
}

// Software testbench; seq --top modular_memory excludes main from synthesis.
int32_t main(void) {
    int32_t inputs[8] = {-3, 0, 1, 4, -2, 5, 0, 2};
    int32_t limits[8] = {0, 1, 2, 3, -1, 2, 0, 3};
    int32_t expected[8] = {141, 166, 285, 344, 144, 293, 150, 340};
    int32_t expected_A[8] = {1152, 1159, 1162, 1169, 1153, 1170, 1158, 1165};
    int32_t expected_B[8] = {2874, 2724, 2488, 1704, 2877, 2488, 2883, 1706};
    int32_t A[8];
    int32_t B[8];
    int32_t errors = 0;
    int32_t test;
    int32_t index;

    for (test = 0; test < 8; test = test + 1) {
        for (index = 0; index < 8; index = index + 1) {
            A[index] = 10 + index * 3;
            B[index] = 70 + index * 3;
        }
        A[0] = limits[test];
        int32_t actual = modular_memory(inputs[test], A, B);
        int32_t checksum_A = 0;
        int32_t checksum_B = 0;
        for (index = 0; index < 8; index = index + 1) {
            checksum_A = checksum_A + (index + 1) * A[index];
            checksum_B = checksum_B + (index + 1) * B[index];
        }
        if (actual != expected[test]) {
            uhls_printf("modular_memory case %d: got %d, expected %d", test, actual, expected[test]);
            errors = errors + 1;
        }
        if (checksum_A != expected_A[test]) {
            uhls_printf("modular_memory case %d: A checksum %d, expected %d", test, checksum_A, expected_A[test]);
            errors = errors + 1;
        }
        if (checksum_B != expected_B[test]) {
            uhls_printf("modular_memory case %d: B checksum %d, expected %d", test, checksum_B, expected_B[test]);
            errors = errors + 1;
        }
    }
    if (errors == 0) {
        uhls_printf("modular_memory: all 8 cases passed");
    }
    return errors;
}
