/* One admitted producer and consumer, one registered bounded FIFO.
 * Every operation chooses a finite 0..2-edge local stall exactly once.
 * Offers use pre-edge state; the deterministic commit has no bypass or
 * full-FIFO replacement. This is a communication model, not extracted RTL.
 */
#ifndef TOKEN_COUNT
#define TOKEN_COUNT 3
#endif
#ifndef FIFO_DEPTH
#define FIFO_DEPTH 1
#endif

byte fifo[FIFO_DEPTH];
byte head = 0;
byte tail = 0;
byte q = 0;
byte produced = 0;
byte consumed = 0;
short checksum = 0;
bool done = false;

byte producer_wait = 0;
byte consumer_wait = 0;
bool producer_arm = true;
bool consumer_arm = true;
bool push = false;
bool pop = false;
byte write_data = 0;
byte read_data = 0;
byte old_q = 0;
bool write_held = false;
byte held_write_data = 0;

inline choose_delay(delay) {
    if
    :: delay = 0
    :: delay = 1
    :: delay = 2
    fi
}

active proctype synchronous_region() {
    assert(TOKEN_COUNT >= 0 && TOKEN_COUNT <= 4);
    assert(FIFO_DEPTH >= 1 && FIFO_DEPTH <= 3);
    do
    :: !done -> atomic {
        /* Choices are outside d_step: it must not resolve them for us. */
        if
        :: produced < TOKEN_COUNT && producer_arm ->
            choose_delay(producer_wait); producer_arm = false
        :: else -> skip
        fi;
        if
        :: consumed < TOKEN_COUNT && consumer_arm ->
            choose_delay(consumer_wait); consumer_arm = false
        :: else -> skip
        fi;
        d_step {
            /* Evaluate every transfer before changing module/FIFO state. */
            old_q = q;
            write_data = produced + 1;
            push = produced < TOKEN_COUNT && producer_wait == 0 && q < FIFO_DEPTH;
            pop = consumed < TOKEN_COUNT && consumer_wait == 0 && q > 0;
            if
            :: write_held -> assert(produced < TOKEN_COUNT && producer_wait == 0 && write_data == held_write_data)
            :: else -> skip
            fi;
            write_held = produced < TOKEN_COUNT && producer_wait == 0 && !push;
            held_write_data = write_data;
            assert(!push || old_q < FIFO_DEPTH);
            assert(!pop || old_q > 0);

            /* A read captures old storage before any write updates it. */
            if
            :: pop ->
                read_data = fifo[head];
                assert(read_data == consumed + 1);
                checksum = checksum + read_data;
                head = (head + 1) % FIFO_DEPTH;
                consumed++; consumer_arm = true
            :: else -> skip
            fi;
            if
            :: push ->
                fifo[tail] = write_data;
                tail = (tail + 1) % FIFO_DEPTH;
                produced++; producer_arm = true
            :: else -> skip
            fi;
            q = old_q + push - pop;
            if :: producer_wait > 0 -> producer_wait-- :: else -> skip fi;
            if :: consumer_wait > 0 -> consumer_wait-- :: else -> skip fi;
            assert(consumed <= produced && produced <= TOKEN_COUNT);
            assert(q <= FIFO_DEPTH && produced - consumed == q);
            done = produced == TOKEN_COUNT && consumed == TOKEN_COUNT && q == 0;
            assert(!done || checksum == TOKEN_COUNT * (TOKEN_COUNT + 1) / 2)
        }
    }
    :: done -> break
    od
}

ltl completion { <> done }
