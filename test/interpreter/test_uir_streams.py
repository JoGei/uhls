from __future__ import annotations

import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import ExecutionState, InterpreterError, StreamFIFO, run_uir
from uhls.middleend.uir import parse_module


CONSUMER = """func consume(input:istream<u8>, bias:u8) -> u8
block entry:
    a:u8 = pop input
    b:u8 = pop input
    c:u8 = pop input
    w:u8 = mul b, 3:u8
    sum:u8 = add a, w
    total:u8 = add sum, c
    result:u8 = add total, bias
    ret result
"""


def program(body, *, depth=1):
    return parse_module(f"""func parent() -> u8
local q:stream<u8> depth={depth}
block entry:
    {body}
{CONSUMER}""")


class UIRStreamInterpreterTests(unittest.TestCase):
    def test_retained_parent_loop_keeps_task_and_fifo_alive_across_iterations(self):
        from test.regression.stream_memory_loops.cases import cases

        module = parse_module(cases()["four"].source)
        module.functions[0].blocks.reverse()
        for memory, expected in (([11, 3, 17, 7], 38), ([0xFFFFFFFF, 2, 0xFFFFFFF0, 17], 2)):
            with self.subTest(memory=memory):
                result = run_uir(module.functions[0], module=module, arrays={"memory": memory}, trace=True)
                self.assertEqual(result.return_value, expected)
                for operation in ("push", "pop"):
                    self.assertEqual([event["value"] for event in result.state.stream_transfers
                                      if event["operation"] == operation], memory)
                self.assertEqual(sum(event.opcode == "load" and event.kind == "exec"
                                     for event in result.state.trace), 4)
        early = parse_module(cases()["early_join"].source)
        early.functions[0].blocks.reverse()
        state = ExecutionState(trace_enabled=True)
        with self.assertRaisesRegex(InterpreterError, "stream/task deadlock"):
            run_uir(early.functions[0], module=early, arrays={"memory": [1, 2, 3, 4]}, state=state)
        self.assertEqual(state.stream_transfers, [])
        self.assertFalse(any(event.opcode == "load" for event in state.trace))

    def test_depth_one_fork_feeder_order_and_trace(self):
        module = program("""work:task<u8> = fork consume(q, 2:u8)
    push q, 11:u8
    push q, 17:u8
    push q, 23:u8
    result:u8 = join work
    ret result""")
        result = run_uir(module.functions[0], module=module, trace=True)
        self.assertEqual(result.return_value, 87)
        transfers = result.state.stream_transfers
        self.assertEqual([(t['operation'], t['value']) for t in transfers],
                         [('push', 11), ('pop', 11), ('push', 17), ('pop', 17), ('push', 23), ('pop', 23)])
        self.assertTrue(all(0 <= t['occupancy'] <= t['depth'] == 1 for t in transfers))
        self.assertTrue(any(event.opcode == 'join' for event in result.state.trace))

    def test_ordinary_call_and_early_join_deadlock_are_explicit(self):
        for prefix, waiting in (("result:u8 = call consume(q, 0:u8)", "call waits"),
                                ("work:task<u8> = fork consume(q, 0:u8)\n    result:u8 = join work", "join work waits")):
            module = program(prefix + "\n    push q, 1:u8\n    ret result")
            with self.subTest(waiting=waiting), self.assertRaisesRegex(InterpreterError, 'stream/task deadlock') as caught:
                run_uir(module.functions[0], module=module)
            self.assertIn(waiting, str(caught.exception))
            self.assertIn('occupancy=0/1', str(caught.exception))

    def test_ordinary_call_runs_after_batch_is_buffered(self):
        module = program("""push q, 11:u8
    push q, 17:u8
    push q, 23:u8
    result:u8 = call consume(q, 2:u8)
    ret result""", depth=3)
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 87)

    def test_full_fifo_and_residual_tokens_are_diagnosed(self):
        for body, message in (("push q, 1:u8\n    push q, 2:u8\n    ret 0:u8", 'occupancy=1/1'),
                              ("push q, 1:u8\n    ret 0:u8", 'local streams not drained')):
            with self.subTest(body=body), self.assertRaisesRegex(InterpreterError, message):
                module = program(body)
                run_uir(module.functions[0], module=module)

    def test_two_posts_to_busy_callee_do_not_block_parent_producer(self):
        module = parse_module("""func parent() -> u8
local a:stream<u8> depth=1
local b:stream<u8> depth=1
block entry:
    bias:u8 = const 3:u8
    first:task<u8> = fork child(a, bias)
    second:task<u8> = fork child(b, bias)
    bias:u8 = const 99:u8
    push a, 10:u8
    push b, 20:u8
    right:u8 = join second
    left:u8 = join first
    result:u8 = add left, right
    ret result
func child(input:istream<u8>, bias:u8) -> u8
block entry:
    token:u8 = pop input
    result:u8 = add token, bias
    ret result""")
        result = run_uir(module.functions[0], module={f.name: f for f in module.functions}, trace=True)
        self.assertEqual(result.return_value, 36)  # Both posts captured bias=3.
        child_reads = [event for event in result.state.stream_transfers if event['operation'] == 'pop']
        self.assertEqual([event['value'] for event in child_reads], [10, 20])
        self.assertNotEqual(child_reads[0]['activation'], child_reads[1]['activation'])
        # Joining in reverse order must preserve the first completed result.
        self.assertEqual(result.state.env['left'], 13)
        self.assertEqual(result.state.env['right'], 23)

    def test_external_endpoints_widths_and_retained_output(self):
        module = parse_module("""func stage(input:istream<i8>, output:ostream<i8>) -> i8
block entry:
    value:i8 = pop input
    changed:i8 = add value, 2:i8
    push output, changed
    ret changed""")
        source, sink = StreamFIFO('i8', 2, [127, 5]), StreamFIFO('i8', 1)
        result = run_uir(module.functions[0], {'input': source.reader, 'output': sink.writer}, module=module)
        self.assertEqual(result.return_value, -127)
        self.assertEqual(source.values, (5,))
        self.assertEqual(sink.values, (-127,))

    def test_invalid_external_endpoints_and_aliases(self):
        module = parse_module("""func stage(a:istream<u8>, b:istream<u8>) -> u8
block entry:
    ret 0:u8""")
        fifo = StreamFIFO('u8', 1)
        for bindings, message in (({'a': fifo.writer, 'b': StreamFIFO('u8', 1).reader}, 'live endpoint'),
                                  ({'a': StreamFIFO('u16', 1).reader, 'b': fifo.reader}, 'live endpoint'),
                                  ({'a': fifo.reader, 'b': fifo.reader}, 'must not alias'),
                                  ({'a': 0, 'b': 0}, 'live endpoint')):
            with self.subTest(message=message), self.assertRaisesRegex(InterpreterError, message):
                run_uir(module.functions[0], bindings, module=module)
        for depth in (0, -1, True):
            with self.assertRaisesRegex(InterpreterError, 'positive integer'):
                StreamFIFO('u8', depth)
        with self.assertRaisesRegex(InterpreterError, 'capacity'):
            StreamFIFO('u8', 1, [1, 2])

    def test_local_fifo_is_fresh_on_repeated_root_and_child_activations(self):
        module = parse_module("""func parent(value:u8) -> u8
block entry:
    first:u8 = call child(value)
    second:u8 = call child(first)
    ret second
func child(value:u8) -> u8
local q:stream<u8> depth=1
block entry:
    push q, value
    token:u8 = pop q
    result:u8 = add token, 1:u8
    ret result""")
        for value in (255, 7, 0, 254):
            result = run_uir(module.functions[0], [value], module=module)
            self.assertEqual(result.return_value, (value + 2) % 256)
            self.assertEqual(len({t['stream'] for t in result.state.stream_transfers}), 2)
            self.assertEqual([t['occupancy'] for t in result.state.stream_transfers], [1, 0, 1, 0])

    def test_fork_shares_array_storage_after_token_synchronization(self):
        module = parse_module("""func parent() -> u8
local q:stream<u8> depth=1
local data[1]:u8
block entry:
    work:task<u8> = fork child(data, q)
    store data[0:u8], 19:u8
    push q, 1:u8
    result:u8 = join work
    final:u8 = load data[0:u8]
    total:u8 = add result, final
    ret total
func child(data:u8[1], gate:istream<u8>) -> u8
block entry:
    token:u8 = pop gate
    value:u8 = load data[0:u8]
    changed:u8 = add value, token
    store data[0:u8], changed
    ret value""")
        result = run_uir(module.functions[0], module=module)
        self.assertEqual(result.return_value, 39)
        self.assertEqual(result.state.memory.snapshot()['data'], [20])

    def test_stream_loop_and_branch_reuse_scalar_phi_execution(self):
        module = lower_source_to_uir("""
            uint32_t stage(uhls_stream_reader_u8 input) {
                uint32_t total = 0;
                uint32_t i = 0;
                for (i = 0; i < 4; i = i + 1) {
                    uint8_t value = uhls_stream_read(input);
                    if (value > 10) { total = total + value; } else { total = total + 2; }
                }
                return total;
            }
        """)
        fifo = StreamFIFO('u8', 4, [3, 11, 40, 8])
        result = run_uir(module.functions[0], {'input': fifo.reader}, module=module)
        self.assertEqual(result.return_value, 55)
        self.assertEqual(fifo.values, ())

    def test_communication_function_step_limit_is_not_deadlock(self):
        module = parse_module("""func spin(input:istream<u8>) -> u8
block entry:
    br entry""")
        with self.assertRaisesRegex(InterpreterError, 'step limit exceeded'):
            run_uir(module.functions[0], {'input': StreamFIFO('u8', 1).reader}, module=module, step_limit=20)

    def test_invalid_task_protocol_rejected_before_effects(self):
        module = program("""work:task<u8> = fork consume(q, 0:u8)
    stolen:u8 = pop q
    result:u8 = join work
    ret result""")
        state = ExecutionState()
        with self.assertRaisesRegex(InterpreterError, 'delegated until join'):
            run_uir(module.functions[0], module=module, state=state)
        self.assertEqual(state.steps, 0)
        self.assertEqual(state.stream_transfers, [])


if __name__ == '__main__':
    unittest.main()
