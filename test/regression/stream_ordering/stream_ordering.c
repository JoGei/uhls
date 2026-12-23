// Both stages transfer two tokens per port. Their cross-port order disagrees.
int32_t producer(uhls_stream_writer_u8 A, uhls_stream_writer_u8 B) {
    uhls_stream_write(A, (uint8_t)10);
    uhls_stream_write(A, (uint8_t)11);
    uhls_stream_write(B, (uint8_t)20);
    uhls_stream_write(B, (uint8_t)21);
    return 0;
}

int32_t consumer(uhls_stream_reader_u8 A, uhls_stream_reader_u8 B) {
    uint8_t b0 = uhls_stream_read(B);
    uint8_t b1 = uhls_stream_read(B);
    uint8_t a0 = uhls_stream_read(A);
    uint8_t a1 = uhls_stream_read(A);
    return (int32_t)a0 + (int32_t)a1 + (int32_t)b0 + (int32_t)b1;
}
