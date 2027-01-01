/* Equal per-channel counts and acyclic point-to-point wiring are insufficient.
 * Producer: A^N B^N. Consumer: B^N A^N. For N=2 and depth=1, producer
 * blocks on its second A while consumer waits for its first B.
 * Depth=2 repairs this particular instance, without changing either actor.
 * Safety remains true in the deadlock; completion fails on a clock cycle.
 */
#ifndef TOKEN_COUNT
#define TOKEN_COUNT 2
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
bool push_a = false;
bool push_b = false;
bool pop_a = false;
bool pop_b = false;
byte old_q_a = 0;
byte old_q_b = 0;
byte write_a = 0;
byte write_b = 0;
bool blocked = false;
bool done = false;

active proctype synchronous_region() {
    assert(TOKEN_COUNT >= 0 && TOKEN_COUNT <= 4);
    assert(FIFO_DEPTH >= 1 && FIFO_DEPTH <= 3);
    do
    :: !done -> d_step {
        old_q_a = q_a; old_q_b = q_b;
        write_a = 10 + produced_a; write_b = 20 + produced_b;
        /* Phase guards and ready/valid all observe pre-edge state. */
        push_a = produced_a < TOKEN_COUNT && q_a < FIFO_DEPTH;
        push_b = produced_a == TOKEN_COUNT && produced_b < TOKEN_COUNT && q_b < FIFO_DEPTH;
        pop_b = consumed_b < TOKEN_COUNT && q_b > 0;
        pop_a = consumed_b == TOKEN_COUNT && consumed_a < TOKEN_COUNT && q_a > 0;
        assert(!(push_a && push_b) && !(pop_a && pop_b));
        assert(!push_a || old_q_a < FIFO_DEPTH);
        assert(!push_b || old_q_b < FIFO_DEPTH);
        assert(!pop_a || old_q_a > 0);
        assert(!pop_b || old_q_b > 0);
        if
        :: pop_a ->
            assert(fifo_a[head_a] == 10 + consumed_a);
            head_a = (head_a + 1) % FIFO_DEPTH; consumed_a++
        :: else -> skip
        fi;
        if
        :: pop_b ->
            assert(fifo_b[head_b] == 20 + consumed_b);
            head_b = (head_b + 1) % FIFO_DEPTH; consumed_b++
        :: else -> skip
        fi;
        if
        :: push_a ->
            fifo_a[tail_a] = write_a;
            tail_a = (tail_a + 1) % FIFO_DEPTH; produced_a++
        :: else -> skip
        fi;
        if
        :: push_b ->
            fifo_b[tail_b] = write_b;
            tail_b = (tail_b + 1) % FIFO_DEPTH; produced_b++
        :: else -> skip
        fi;
        q_a = old_q_a + push_a - pop_a;
        q_b = old_q_b + push_b - pop_b;
        assert(consumed_a <= produced_a && produced_a <= TOKEN_COUNT);
        assert(consumed_b <= produced_b && produced_b <= TOKEN_COUNT);
        assert(q_a <= FIFO_DEPTH && produced_a - consumed_a == q_a);
        assert(q_b <= FIFO_DEPTH && produced_b - consumed_b == q_b);
        done = produced_a == TOKEN_COUNT && produced_b == TOKEN_COUNT &&
               consumed_a == TOKEN_COUNT && consumed_b == TOKEN_COUNT && q_a == 0 && q_b == 0;
        blocked = !done && !push_a && !push_b && !pop_a && !pop_b
    }
    :: done -> break
    od
}

ltl completion { <> done }
