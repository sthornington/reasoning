"""Control strength, capture isolation, grouped scores and attribution."""

import unittest

import dense_three_binding_report as r

x, e, d, external = r.trial, r.e, r.d, r.external


class BindingTests(unittest.TestCase):
    def test_matched_subjects_and_transfer(self):
        groups = list(d.examples(["Test" + str(k) for k in range(72)]))
        self.assertEqual(len(groups), 1080)
        self.assertEqual(
            [q["gold"] for q in groups[216:648]], [q["gold"] for q in groups[648:]]
        )
        for i in range(0, 1080, 3):
            tri = groups[i : i + 3]
            self.assertEqual(len({q["user"].split("\n", 1)[1] for q in tri}), 1)
            self.assertEqual(len({q["user"].split("\n", 1)[0] for q in tri}), 3)
            self.assertEqual(len({q["gold"].split()[1] for q in tri}), 3)
        self.assertRaises(ValueError, list, d.examples(["Test"] * 72))

    def test_projection_suppresses_only_constant_preferences(self):
        import numpy as np

        states = np.zeros((3, 3, 8))
        states[:, :, 0] = [2, 1, 0]
        states[:, :, 1] = np.eye(3)
        w = np.ones(8)
        out = e.edits(w, states)
        self.assertLess(abs(out[e.CLEAN][0]), 0.001)
        self.assertAlmostEqual(out[e.CLEAN][1], 1)
        self.assertTrue(np.allclose(out[e.REVERSE] + out[e.CLEAN], 2 * w))
        self.assertAlmostEqual(
            np.linalg.norm(out[e.SHUFFLE] - w), np.linalg.norm(out[e.CLEAN] - w)
        )
        self.assertTrue(
            np.allclose(
                e.nuisance(states), e.nuisance(states + np.arange(3)[:, None, None])
            )
        )
        self.assertRaises(ValueError, e.nuisance, states[:2])

    def test_frozen_columns_and_runner(self):
        parent = bytes(11280 + x.t.e.BYTES)
        a, b = e.bounds(parent)
        key = bytes([11]) * (4 * e.W)
        q = e.pack(parent, key)
        self.assertEqual(q[:a] + q[b:], parent[:a] + parent[b:])
        self.assertEqual(q[a:b], key)
        self.assertRaises(ValueError, e.pack, parent, key[:-1])
        self.assertEqual(e.path(e.BASE), e.path(e.RESET))
        self.assertEqual(x.program(x.t.TOOLS), d.prev.program(x.t.TOOLS))
        self.assertEqual(x.program(x.t.MAIN).count("bridge.pick(0)"), 1)
        self.assertEqual(x.N + len(x.t.b.d.source.repeats(x.N)), 1500)

    def test_instrumented_reply_repeat_and_context(self):
        seq = [[1, 3, 4]]
        items = [([7, 2], "")]
        p = x.POINT.pack
        block = p(0, 2, 1, 5) + p(3, 22, 1, 2)
        self.assertEqual(x.parse_trace(block * 2, items, seq, [0])[0][1][0], 3)
        for invalid in [
            block[:-1],
            block + block,
            p(0, 2, 0, 5) + block[-16:],
            block[:16] + p(1, 22, 1, 2),
        ]:
            self.assertRaises(ValueError, x.parse_trace, invalid, items, seq, [])
        self.assertRaises(
            ValueError,
            x.parse_trace,
            block + block[:16] + p(0, 22, 1, 2),
            items,
            seq,
            [0],
        )

    def test_distinguish_pointer_from_failure_to_write(self):
        seq = list(range(9))
        spans = [seq[i : i + 3] for i in (0, 3, 6)]
        y = [17, 18, 3, 4, 5, 19, 4, 9, 3, 2]

        def result(idx, slot, gate, native):
            step = (idx, slot, gate, native)
            return r.classify(seq, y, y[:2] + [7, 2], [step] * 4, spans)

        self.assertEqual(result(3, 15, 1, 7), (True, "logit"))
        self.assertEqual(result(6, 15, 1, 7), (False, "key"))
        self.assertEqual(result(9, 15, 1, 7), (False, "generated"))
        self.assertEqual(result(3, 15, 0, 7), (True, "gate"))
        self.assertEqual(result(3, 16, 1, 7), (True, "field"))
        self.assertRaises(ValueError, result, 3, 15, 1, 4)

    def test_sealed_units_and_jobs(self):
        hits = set(range(432)) - {0, 3, 12}
        self.assertEqual(len(r.groups(hits, 3)), 141)
        self.assertEqual(len(r.groups(hits, 12)), 34)
        self.assertRaises(ValueError, r.groups, {432}, 3)
        tasks = [*e.trace.jobs(), e.job(), *x.jobs(), *external.jobs()]
        self.assertEqual(len({a.key for a in tasks}), len(tasks))
        self.assertEqual(len({a.marker for a in tasks}), len(tasks))
        self.assertIs(external.teacher().exam, external.exam)
        self.assertEqual(external.teacher().N, 864)
        self.assertIs(
            external.sessions().Engine.generate.__globals__["b"].vector, e.path
        )
        self.assertIn(x.stage().marker(e.RESET), external.jobs().__next__().requires)
        self.assertIs(e.trace.stage().pairs.checked, e.trace.training)
        self.assertEqual(e.trace.stage().LAYERS, (0, 12))
