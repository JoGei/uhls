/* rows is 0..2; columns is 0..3. Both bounds are runtime arguments. */
uint32_t md_loop_touch(uint16_t source[2][3], uint16_t destination[2][3],
                       uint8_t row, uint16_t column, uint32_t delta) {
    uint16_t before = source[row][column];
    destination[row][column] = before + delta;
    return (uint32_t)source[row][column] + (uint32_t)destination[row][column];
}

uint32_t multidim_loops(uint32_t seed, uint8_t rows, uint16_t columns,
                        uint32_t observed[2][6]) {
    uint16_t tile[2][3] = {{seed, seed + 1, seed + 2},
                          {seed + 10, seed + 11, seed + 12}};
    uint16_t copy[2][3] = {{101, 103, 107}, {109, 113, 127}};
    uint32_t total = 0;
    uint8_t row;
    uint16_t column;
    for (row = 0; row < rows; row = row + 1) {
        for (column = 0; column < columns; column = column + 1) {
            uint32_t aliased = md_loop_touch(tile, tile, row, column,
                                             seed + row * 17 + column * 3 + 65530);
            uint32_t distinct = md_loop_touch(tile, copy, row, column,
                                              seed + row * 5 + column * 11 + 257);
            total = total + aliased + 3 * distinct;
        }
    }
    observed[0][0] = tile[0][0];
    observed[0][1] = tile[0][1];
    observed[0][2] = tile[0][2];
    observed[0][3] = copy[0][0];
    observed[0][4] = copy[0][1];
    observed[0][5] = copy[0][2];
    observed[1][0] = tile[1][0];
    observed[1][1] = tile[1][1];
    observed[1][2] = tile[1][2];
    observed[1][3] = copy[1][0];
    observed[1][4] = copy[1][1];
    observed[1][5] = copy[1][2];
    return total + tile[0][0] + 2 * tile[0][1] + 3 * tile[0][2]
                 + 5 * tile[1][0] + 7 * tile[1][1] + 11 * tile[1][2]
                 + 13 * copy[0][0] + 17 * copy[0][1] + 19 * copy[0][2]
                 + 23 * copy[1][0] + 29 * copy[1][1] + 31 * copy[1][2];
}
