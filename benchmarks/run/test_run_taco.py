import unittest

from benchmarks.run.run_taco import (
    _earliest_interval,
    cultivation_occupancy,
    matched_schedule,
)


def qasm(*gates: str, n: int = 2) -> str:
    body = "\n".join(gates)
    return f"OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[{n}];\n{body}\n"


class MatchedTacoScheduleTests(unittest.TestCase):
    def test_uses_shared_cultivation_table(self):
        occupancy = cultivation_occupancy()
        self.assertEqual(occupancy[5], 43)
        self.assertEqual(occupancy[9], 9)
        self.assertEqual(occupancy[15], 2)

    def test_first_t_waits_for_cultivation(self):
        cycles, busy = matched_schedule(qasm("t q[0];", n=1), 1, 5, 1, 1, 43)
        self.assertEqual(cycles, 246.5)
        self.assertEqual(busy, 89.5)

    def test_single_producer_restarts_after_consumption(self):
        circuit = qasm("t q[0];", "tdg q[0];", n=1)
        one, _ = matched_schedule(circuit, 1, 5, 1, 1, 43)
        two, _ = matched_schedule(circuit, 1, 5, 1, 2, 43)
        self.assertEqual(one, 461.5)
        self.assertEqual(two, 273.0)

    def test_reaction_delay_is_on_dependency_path(self):
        circuit = qasm("t q[0];", "cx q[0],q[1];")
        reacted, _ = matched_schedule(circuit, 2, 5, 1, 1, 43)
        immediate, _ = matched_schedule(
            circuit, 2, 5, 1, 1, 43, reaction_cycles=0.0)
        self.assertEqual(reacted - immediate, 10.0)

    def test_magic_is_invalid_below_distance_five(self):
        with self.assertRaisesRegex(ValueError, "undefined below distance 5"):
            matched_schedule(qasm("t q[0];", n=1), 1, 3, 1, 1, 159)

    def test_nonmagic_circuit_needs_no_producer(self):
        cycles, _ = matched_schedule(qasm("h q[0];", n=1), 1, 3, 1, 0, 159)
        self.assertEqual(cycles, 13.0)

    def test_bus_calendar_finds_available_interval(self):
        calendars = [[(0.0, 5.0), (20.0, 25.0)]]
        self.assertEqual(_earliest_interval(calendars, range(1), 0.0, 10.0), 5.0)
        self.assertEqual(_earliest_interval(calendars, range(1), 15.0, 10.0), 25.0)


if __name__ == "__main__":
    unittest.main()
