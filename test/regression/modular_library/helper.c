int32_t helper(int32_t P[8], int32_t Q[8], int32_t count, int32_t delta) {
    int32_t total = 0;
    int32_t i;
    for (i = 0; i < count; i = i + 1) {
        int32_t before = P[i];
        Q[i] = before + delta;
        // If P and Q alias, this read observes the completed write.
        total = total + P[i];
    }
    return total;
}
