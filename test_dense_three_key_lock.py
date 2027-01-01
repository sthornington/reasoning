import unittest
from types import SimpleNamespace

import dense_three_key_lock_report as r


class KeyLockTest(unittest.TestCase):
    def test_off_prompt_redirect(self):
        lock = r.lock
        rows = [SimpleNamespace(prompt=[1, 2, 3, 4, 5, 6], correct=1, decoy=4)]
        values = lock.requests(rows)
        self.assertEqual([x[0] for x in values], [-1, -2, -3, -1])
        self.assertTrue(all(v[1:] == rows[0].prompt for v in values))
        self.assertNotIn("pos+int(bridge.redirect==-3)", lock.p.program())
        self.assertIn("pos+int(bridge.redirect==-3)", lock.program())
        self.assertNotEqual(lock.build_stage().EXE, lock.p.EXE)
        self.assertEqual(
            [j.marker for j in list(lock.jobs())[1:]],
            [lock.marker(a) for a in lock.ORDER],
        )

    def test_movement_only_when_writing_card(self):
        case = SimpleNamespace(prompt=[1, 2, 3, 4, 5], correct=1)
        trace = [(1, 2, 1, 1), (5, 6, 1, 2), (5, 15, 0, 3)]
        motion = r.movement(case, trace)
        self.assertFalse(motion["active"])
        self.assertFalse(motion["lost"])
        trace.append((5, 15, 1, 5))
        self.assertTrue(r.movement(case, trace)["lost"])
        trace[3] = (4, 15, 1, 3)
        self.assertRaises(ValueError, r.movement, case, trace)
        trace[3] = (8, 15, 1, 2)
        self.assertRaises(ValueError, r.movement, case, trace)
