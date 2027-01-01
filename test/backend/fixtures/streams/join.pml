/* Two independently stalled admitted producers and one two-input consumer.
 * Consumer order is read A, retain A, then read B and accumulate the pair.
 * The first operand cannot be replaced while B is blocked. All channels are
 * registered bounded FIFOs; no empty bypass or full replacement is allowed.
 */
#ifndef TOKEN_COUNT
#define TOKEN_COUNT 3
#endif
#ifndef FIFO_DEPTH
#define FIFO_DEPTH 1
#endif

byte fifo_a[FIFO_DEPTH];
byte fifo_b[FIFO_DEPTH];
byte head_a = 0;
byte tail_a = 0;
byte q_a = 0;
byte head_b = 0;
byte tail_b = 0;
byte q_b = 0;
byte produced_a = 0;
byte produced_b = 0;
byte consumed_a = 0;
byte consumed_b = 0;
byte pairs = 0;
bool have_a = false;
byte held_a = 0;
short checksum = 0;
bool done = false;

byte producer_a_wait = 0;
byte producer_b_wait = 0;
byte consumer_a_wait = 0;
byte consumer_b_wait = 0;
bool producer_a_arm = true;
bool producer_b_arm = true;
bool consumer_a_arm = true;
bool consumer_b_arm = true;
bool push_a = false;
bool push_b = false;
bool pop_a = false;
bool pop_b = false;
byte write_a = 0;
byte write_b = 0;
byte read_b = 0;
byte old_q_a = 0;
byte old_q_b = 0;
bool old_have_a = false;
byte old_held_a = 0;
bool write_a_held = false;
bool write_b_held = false;
byte held_write_a = 0;
byte held_write_b = 0;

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
        /* Each choice belongs to the next operation, never to an entire
         * actor firing. Resampling a blocked operation could permit starvation.
         */
        if
        :: produced_a < TOKEN_COUNT && producer_a_arm ->
            choose_delay(producer_a_wait); producer_a_arm = false
        :: else -> skip
        fi;
        if
        :: produced_b < TOKEN_COUNT && producer_b_arm ->
            choose_delay(producer_b_wait); producer_b_arm = false
        :: else -> skip
        fi;
        if
        :: pairs < TOKEN_COUNT && !have_a && consumer_a_arm ->
            choose_delay(consumer_a_wait); consumer_a_arm = false
        :: else -> skip
        fi;
        if
        :: pairs < TOKEN_COUNT && have_a && consumer_b_arm ->
            choose_delay(consumer_b_wait); consumer_b_arm = false
        :: else -> skip
        fi;
        d_step {
            old_q_a = q_a; old_q_b = q_b;
            old_have_a = have_a; old_held_a = held_a;
            write_a = 10 + produced_a; write_b = 20 + produced_b;
            push_a = produced_a < TOKEN_COUNT && producer_a_wait == 0 && q_a < FIFO_DEPTH;
            push_b = produced_b < TOKEN_COUNT && producer_b_wait == 0 && q_b < FIFO_DEPTH;
            pop_a = pairs < TOKEN_COUNT && !have_a && consumer_a_wait == 0 && q_a > 0;
            pop_b = pairs < TOKEN_COUNT && have_a && consumer_b_wait == 0 && q_b > 0;
            assert(!(pop_a && pop_b));
            assert(!push_a || old_q_a < FIFO_DEPTH);
            assert(!push_b || old_q_b < FIFO_DEPTH);
            assert(!pop_a || old_q_a > 0);
            assert(!pop_b || old_q_b > 0);
            if
            :: write_a_held -> assert(produced_a < TOKEN_COUNT && producer_a_wait == 0 && write_a == held_write_a)
            :: else -> skip
            fi;
            if
            :: write_b_held -> assert(produced_b < TOKEN_COUNT && producer_b_wait == 0 && write_b == held_write_b)
            :: else -> skip
            fi;
            write_a_held = produced_a < TOKEN_COUNT && producer_a_wait == 0 && !push_a;
            write_b_held = produced_b < TOKEN_COUNT && producer_b_wait == 0 && !push_b;
            held_write_a = write_a; held_write_b = write_b;

            if
            :: pop_a ->
                assert(!have_a && consumed_a == pairs);
                held_a = fifo_a[head_a];
                assert(held_a == 10 + pairs);
                have_a = true;
                head_a = (head_a + 1) % FIFO_DEPTH;
                consumed_a++; consumer_a_arm = true
            :: else -> skip
            fi;
            if
            :: pop_b ->
                assert(old_have_a && held_a == 10 + pairs);
                read_b = fifo_b[head_b];
                assert(read_b == 20 + pairs);
                checksum = checksum + held_a + read_b;
                have_a = false;
                head_b = (head_b + 1) % FIFO_DEPTH;
                consumed_b++; pairs++; consumer_b_arm = true
            :: else -> skip
            fi;
            if
            :: push_a ->
                fifo_a[tail_a] = write_a;
                tail_a = (tail_a + 1) % FIFO_DEPTH;
                produced_a++; producer_a_arm = true
            :: else -> skip
            fi;
            if
            :: push_b ->
                fifo_b[tail_b] = write_b;
                tail_b = (tail_b + 1) % FIFO_DEPTH;
                produced_b++; producer_b_arm = true
            :: else -> skip
            fi;
            q_a = old_q_a + push_a - pop_a;
            q_b = old_q_b + push_b - pop_b;
            if :: producer_a_wait > 0 -> producer_a_wait-- :: else -> skip fi;
            if :: producer_b_wait > 0 -> producer_b_wait-- :: else -> skip fi;
            if :: consumer_a_wait > 0 -> consumer_a_wait-- :: else -> skip fi;
            if :: consumer_b_wait > 0 -> consumer_b_wait-- :: else -> skip fi;
            assert(consumed_a <= produced_a && produced_a <= TOKEN_COUNT);
            assert(consumed_b <= produced_b && produced_b <= TOKEN_COUNT);
            assert(q_a <= FIFO_DEPTH && produced_a - consumed_a == q_a);
            assert(q_b <= FIFO_DEPTH && produced_b - consumed_b == q_b);
            assert(consumed_a == pairs + have_a && consumed_b == pairs);
            assert(!have_a || held_a == 10 + pairs);
            assert(!(old_have_a && !pop_b) || (have_a && held_a == old_held_a));
            done = produced_a == TOKEN_COUNT && produced_b == TOKEN_COUNT &&
                   pairs == TOKEN_COUNT && !have_a && q_a == 0 && q_b == 0;
            assert(!done || checksum == 30 * TOKEN_COUNT + TOKEN_COUNT * (TOKEN_COUNT - 1))
        }
    }
    :: done -> break
    od
}

ltl completion { <> done }
