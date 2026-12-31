import unittest

import dense_joint_report as r

j, t = r.j, r.t


class Exchange(unittest.TestCase):
    def test_origin(self):
        old = {"blk.13.ffn_down.weight.lora_a": 1, "blk.25.ffn_down.weight.lora_b": 2}
        new = dict(zip(old, [3, 4], strict=True))
        for arm, expected in zip(j.ARMS, [[3, 4], [3, 2], [1, 4], [1, 2]], strict=True):
            self.assertEqual(list(j.combine(old, new, arm).values()), expected)
        with self.assertRaises(ValueError):
            j.combine(old, {}, j.EARLY)

    def test_coordinates(self):
        import numpy as np

        rng = np.random.default_rng(93)
        U = rng.normal(0, 0.05, (2 * j.b.CUT, j.b.CUT))
        for rank in (4, 32):
            a, b = ("blk.25.ffn_down.weight.lora_" + key for key in ("a", "b"))
            x = rng.normal(size=(j.p.FULL, rank)).astype("f2")
            y = rng.normal(size=(rank, 8448)).astype("f2")
            output = j.project({a: y, b: x}, U)
            self.assertEqual(output[b].shape, (j.p.WIDTH, rank))
            self.assertEqual(output[a].tobytes(), y.tobytes())
            group = np.split(x, 12)
            expected = group[:-1]
            expected[4] = (U.T @ np.vstack((group[4], group[11])).astype(float)).astype(
                "f2"
            )
            np.testing.assert_array_equal(output[b], np.vstack(expected))
            self.assertTrue(j.identical(output, dict(output)))
            self.assertFalse(j.identical(output, {b: output[b]}))

    def test_goals(self):
        teacher = {"draw 1": {1, 2}, "draw 2": {3, 4}, "reading": {8, 9}}
        source = {"draw 1": {1}, "draw 2": {3}, "reading": {9}}
        self.assertTrue(r.passed(teacher, source, teacher, True))
        self.assertFalse(r.passed(teacher, source, teacher, False))
        self.assertFalse(r.passed(teacher, source, {**teacher, "reading": {8}}, True))
        self.assertFalse(r.passed(teacher, source, {**teacher, "draw 1": {1}}, True))
        self.assertEqual(
            r.differences({2, 3, 4}, {1, 3}, {1, 2}, {1, 2, 3}),
            [3, 1, 1, 2, 2, 1, 1, 1],
        )

    def test_chain(self):
        work = list(t.jobs())
        self.assertEqual(len(work), 15)
        self.assertEqual(len({w.key for w in work}), 15)
        self.assertEqual(len({w.marker for w in work}), 15)
        for task in work[1:]:
            self.assertIn("memory_watch.py", task.command)
            self.assertIn(j.DONE, task.requires)
            kind, w, m = task.command[-3:]
            if kind == "reason":
                self.assertIn(t.tool_marker(w, j.RESTORE), task.requires)
                self.assertIn(t.tool_marker(w, m), task.requires)
                self.assertIn(j.d.marker(j.d.KEY, w), task.requires)
            elif m == j.RESTORE:
                for arm in j.ARMS[:-1]:
                    self.assertIn(t.tool_marker(w, arm), task.requires)
