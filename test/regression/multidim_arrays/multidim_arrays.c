/* The caller restricts row to 0..1 and column to 0..2. */
uint32_t md_touch(uint16_t source[sizeof(uint16_t)][(1 << 2) - 1],
                  uint16_t destination[1 + 1][sizeof(uint16_t) + 1],
                  uint8_t row, uint16_t column, uint32_t delta) {
    uint16_t before = source[row][column];
    destination[row][column] = before + delta;
    return (uint32_t)source[row][column];
}

uint32_t multidim_arrays(uint32_t seed, uint8_t row, uint16_t column) {
    uint16_t tile[][sizeof(uint16_t) + 1] = {{seed, seed + 1}, {seed + 10}};
    uint16_t copy[sizeof(tile) / sizeof(tile[0])][sizeof(tile[0]) / sizeof(tile[0][0])] = {1, 2, 3, 4};
    uint32_t aliased = md_touch(tile, tile, row, column, sizeof(uint32_t) + sizeof(uint8_t));
    uint32_t distinct = md_touch(tile, copy, row, column, sizeof(uint16_t[2][2]) + 1);
    return aliased + distinct
        + tile[0][0] + tile[0][1] + tile[0][2]
        + tile[1][0] + tile[1][1] + tile[1][2]
        + 3 * (copy[0][0] + copy[0][1] + copy[0][2]
             + copy[1][0] + copy[1][1] + copy[1][2])
        + sizeof(tile) * 100 + sizeof(tile[0]) * 10 + sizeof(tile[0][0]) - 1262;
}
