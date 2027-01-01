/* Runtime indices are restricted to 0..3 by the caller. */
uint32_t local_touch(uint32_t P[4], uint32_t Q[4], uint32_t index, uint32_t delta) {
    uint32_t before = P[index];
    Q[index] = before + delta;
    return P[index];
}

uint32_t local_left(uint32_t seed, uint32_t index) {
    uint32_t scratch[4] = {seed, 3};
    scratch[index] = scratch[index] + 7;
    uint32_t value = local_touch(scratch, scratch, index, 5);
    return value + scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

uint32_t local_right(uint32_t seed, uint32_t index) {
    uint32_t scratch[4] = {seed + 10, 9, 13, 17};
    uint32_t value = local_touch(scratch, scratch, index, 11);
    return value + scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

uint32_t local_arrays(uint32_t seed, uint32_t index) {
    /* A bare declaration does not initialize its storage. */
    uint32_t scratch[4];
    scratch[0] = seed;
    scratch[1] = 2;
    scratch[2] = 4;
    scratch[3] = 8;
    uint32_t alias = local_touch(scratch, scratch, index, 5);
    /* This initializer must run after the preceding call, on each invocation. */
    uint32_t tail[4] = {scratch[0]};
    uint32_t distinct = local_touch(scratch, tail, index, 3);
    uint32_t left = local_left(seed, index);
    uint32_t right = local_right(seed, index);
    uint32_t again = local_left(seed + 20, index);
    return alias + distinct + tail[0] + tail[1] + tail[2] + tail[3] + left + right + again;
}

int32_t main(void) {
    if (local_arrays(0, 0) != 193) { return 1; }
    if (local_arrays(7, 1) != 212) { return 2; }
    if (local_arrays(29, 2) != 304) { return 3; }
    if (local_arrays(4294967295, 3) != 200) { return 4; }
    if (local_arrays(4294967292, 0) != 157) { return 5; }
    if (local_arrays(4294967295, 1) != 180) { return 6; }
    if (local_arrays(7, 3) != 232) { return 7; }
    if (local_arrays(0, 2) != 188) { return 8; }
    uhls_printf("local_arrays: all checks passed\n");
    return 0;
}
