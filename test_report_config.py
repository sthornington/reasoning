from unittest import TestCase

from report_config import configuration, snapshot


class Config(TestCase):
    def test_recheck_and_copy_isolation(self):
        calls = []
        current = [3]

        @configuration
        def build(i):
            calls.append(i)
            return {"data": current}

        with snapshot():
            build(1)["data"][0] = 4
            self.assertEqual(build(1), {"data": [3]})
            self.assertEqual(calls, [1])
        self.assertEqual(calls, [1, 1])
        with self.assertRaises(ValueError), snapshot():
            build(1)
            current[0] = 7
        self.assertEqual(build(1)["data"], [7])
        self.assertEqual(build(1)["data"], [7])
        self.assertEqual(calls, [1] * 6)

    def test_nested_and_aborted(self):
        state = [1]

        @configuration
        def build():
            return state[0]

        with snapshot():
            self.assertEqual(build(), 1)
            with self.assertRaises(ValueError), snapshot():
                self.assertEqual(build(), 1)
                state[0] = 2
            state[0] = 1
        with self.assertRaisesRegex(RuntimeError, "interrupted"), snapshot():
            build()
            state[0] = 3
            raise RuntimeError("interrupted")
        self.assertEqual(build(), 3)
