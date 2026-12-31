"""Boundary checks for matching states, training-only selection and GGUF writes."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import dense_scale_entry as e
import dense_scale_entry_fit as f
import dense_scale_entry_trial as trial


class Entry(TestCase):
    def test_partition(self):
        seq, qs = [], []
        for i in range(8):
            for k in e.s.CODES:
                for a in (0, 1):
                    for b in (0, 1):
                        qs.append(
                            SimpleNamespace(
                                code=k,
                                kind="a",
                                group=str(i),
                                direction=a,
                                side=b,
                                answer=e.s.CODES[k][a ^ b],
                            )
                        )
                        seq.append([1, len(qs), 34, 35, 6566, 1058])
        learn, dev = e.split(qs, seq, True)
        self.assertEqual((len(learn), len(dev)), (48, 8))
        self.assertTrue(
            {q.group for q, _ in learn}.isdisjoint({q.group for q, _ in dev})
        )
        self.assertEqual(len(e.split(qs, seq, False)[1]), 16)
        triple = e.triple(dev)
        for i, (q, v) in enumerate(dev):
            self.assertEqual(triple[i], v[:-3])
            self.assertEqual(triple[i + len(dev)], v)
            self.assertEqual(triple[i + 2 * len(dev)], v + [e.stop.TOKENS[q.answer]])
        self.assertRaises(ValueError, e.split, qs, seq[:1] * len(qs), True)
        self.assertRaises(ValueError, e.triple, [(qs[0], [34])])

    def test_site(self):
        rows = [[[2, 3.0] for _ in range(len(e.SITES) + 3)] for k in range(e.DEV)]
        self.assertEqual(e.site(rows), 0)
        for items in rows:
            items[6] = [0, -1.0]
            items[7] = [0, -1.0]
        self.assertEqual(e.site(rows), 4)
        self.assertRaises(ValueError, e.site, rows + rows[:1])

    def test_mutation_controls(self):
        old = [[[2, 2.0]]] * (e.SIZE)
        a = e.REC.pack(2, 2.0)
        payload = a * (e.TEST * 3 * len(e.LABELS))
        with patch.object(e, "prompts", return_value=[[34]] * (e.TEST * 3)):
            self.assertEqual(e.parse(e.HELD, payload, old)[1][0], [2, 2.0])
            for i in (0, 1, 5):
                bad = (
                    payload[: i * len(a)]
                    + e.REC.pack(2, 1.0)
                    + payload[(i + 1) * len(a) :]
                )
                self.assertRaises(ValueError, e.parse, e.HELD, bad, old)
            for v in ((2, -1), (0, 2), (0, float("nan")), (1349, -2)):
                bad = payload[: 2 * len(a)] + e.REC.pack(*v) + payload[3 * len(a) :]
                self.assertRaises(ValueError, e.parse, e.HELD, bad, old)
            self.assertRaises(ValueError, e.parse, e.HELD, payload[:-1], old)

    def test_calibration(self):
        import numpy as np

        z = np.eye(18).reshape(6, 3, 18)
        z[3] *= 3.5
        w = f.learn(z)
        seen = z @ w
        self.assertTrue(np.allclose(seen[3], 1 / (1 + f.RIDGE)))
        self.assertEqual(np.count_nonzero(seen), 3)
        self.assertRaises(ValueError, f.learn, z[:3])
        z[5, 0] = 0
        self.assertRaises(ValueError, f.learn, z)

    def test_compiled_product(self):
        import numpy as np

        a, b = f.names(10)
        rng = np.random.default_rng(442)
        old = {
            a: rng.normal(size=(4, 24)).astype("<f2"),
            b: rng.normal(size=(11, 4)).astype("<f2"),
        }
        u = rng.normal(size=24).astype("<f2")
        w = rng.normal(size=11).astype("<f2")
        expected = old[b].astype(float) @ old[a] * 0.5
        for write in (np.zeros_like(w), w, -w):
            mats = f.expand(old, 10, u, write)
            actual = mats[b].astype(float) @ mats[a] * 0.25
            self.assertTrue(
                np.allclose(actual, expected + np.outer(write.astype(float), u))
            )
            self.assertEqual(np.count_nonzero(mats[b][:, 5:]), 0)
        self.assertRaises(ValueError, f.expand, old, 10, u[:10], w)

    def test_schedule(self):
        jobs = list(e.jobs()) + [f.job()]
        for suite in (*trial.MODES, e.t.LONG):
            jobs.extend(trial.jobs(suite))
        self.assertEqual(len(jobs), len({v.marker for v in jobs}))
        self.assertEqual(len(jobs), len({v.key for v in jobs}))
        self.assertIn(e.marker(e.SCAN), jobs[4].requires)
        self.assertIn(e.marker(e.BACK), jobs[6].requires)
        self.assertIn(trial.sealed().marker(e.c.RESET), jobs[-1].requires)
        self.assertIn(trial.sealed().marker(f.MEAN, e.t.LONG), jobs[-1].requires)
        self.assertIn(f.READY, jobs[-1].requires)
        self.assertEqual(jobs[-1].command[-2:], (e.t.LONG, e.c.RESET))

    def test_distinct_start_and_end_and_no_work_record(self):
        import dense_scale_entry_report as r

        self.assertEqual(r.rates([[2, 9.0], [35, 0.0], [0, -3.0]]), [3, 1, 1, 1, 2.0])
        self.assertIn("work=token==34", e.source())
        self.assertIn("!work &&", e.source())
        self.assertNotIn("state.last.data()", e.source())
        self.assertNotIn("float(best)", e.source())

    def test_deployed_probe(self):
        import dense_scale_entry_audit as audit

        direct = [(1349, -2.0), (1398, -4.0)]
        base = [(2, 1.0)] * 2 + direct + [(2, 3.0)] * 2
        force = [(0, -4.0)] * 2 + direct + [(0, -4.0)] * 2
        edited = [(0, -3.0)] * 2 + direct + [(2, 3.0)] * 2
        data = audit.stats(edited, base, force, [1349, 1398])
        self.assertEqual(
            data, [2, 2, 2, "-3.0000", 0, 2, 1, 2, 0, "1.0000", "0.0000", "0.0000"]
        )
        self.assertEqual(audit.stats(force, base, force, [1349, 1398])[8], 2)
        self.assertRaises(ValueError, audit.stats, base, force, edited, [1398])
        jobs = list(audit.jobs())
        self.assertTrue(all(v.marker in jobs[-1].requires for v in jobs[:-1]))
        count = 3 * e.TEST + len(audit.DUP)
        payload = e.REC.pack(2, 1.0) * count + bytes(2 * len(e.SITES) * e.x.f.W * 8)
        with patch.object(audit, "prompts", return_value=[[34]] * count):
            self.assertEqual(audit.parse(payload), [[2, 1.0]] * (3 * e.TEST))
            self.assertRaises(ValueError, audit.parse, payload[:-1])

    def test_exact_loss_partition(self):
        import dense_scale_entry_report as report

        qs = [SimpleNamespace(uid=k, answer="A", code="ab") for k in range(6)]

        def data(symbols):
            return [[k, v, 2, bool(v), "early"] for k, v in enumerate(symbols)]

        gold = data(["A"] * 5 + ["B"])
        before = data(["A"] * 4 + ["B", "A"])
        after = data(["B", "invalid", "", "A", "A", "B"])
        self.assertEqual(
            report.losses(qs, gold, before, after), [5, 4, 2, 1, 3, 1, 1, 1]
        )
        self.assertRaises(ValueError, report.losses, qs, gold, before, after[::-1])

    def test_broad_uses_exact_files(self):
        import dense_scale_entry_broad as b

        order = list(b.jobs())
        self.assertEqual(len(order), 5)
        for arm, task in zip(b.ORDER, order, strict=True):
            self.assertEqual(task.command[-1], arm)
            self.assertEqual(task.marker, b.source(arm).stage().marker(e.c.W, arm))
            self.assertIn(trial.sealed().marker(e.c.RESET, e.t.LONG), task.requires)
        self.assertTrue(all(j.marker in order[-1].requires for j in order[:-1]))

    def test_first_mismatch_and_fixed_prefix(self):
        import dense_scale_entry_next as z

        source = [(4, 7, 35, 55, 2), (5, 2)]
        student = [(9, 7, 35), (2,)]
        predictions = [(4, 5), (7, 7), (5, 5)]
        other = [(4, 5), (2, 5), (5, 5)]
        self.assertEqual(z.steps(source), [(0, 0), (0, 1), (1, 0)])
        actual = z.metrics(source, predictions, student, other)
        self.assertEqual(actual[0], [2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 1, 0])
        self.assertEqual(actual[1], [1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(actual[2], [0] * 12)
        self.assertRaises(ValueError, z.steps, source[:1])
        self.assertRaises(
            ValueError, z.metrics, source, predictions, student, other[:-1]
        )

    def test_matched_prefix_inputs(self):
        import dense_scale_entry_next as z

        calls = []

        def capture(engine, seq, limit):
            calls.extend(seq)
            return [(2,)] * len(seq)

        with patch.object(z, "complete", side_effect=capture):
            z.next_tokens(None, [[1, 10], [1, 11]], [(5, 6, 2), (4, 35, 7)])
        self.assertEqual(
            calls, [[1, 10], [1, 11], [1, 10, 5], [1, 11, 5], [1, 11], [1, 10]]
        )
        self.assertIn(trial.sealed().marker(e.c.RESET, e.t.LONG), z.job().requires)

    def test_exact_resampling(self):
        from collections import Counter
        from itertools import product

        import dense_scale_entry_groups as z

        values = [[-2, 1, 1], [0, 2]]
        counts = Counter(
            sum(y)
            for y in product(values[0], values[0], values[0], values[1], values[1])
        )
        self.assertEqual(z.distribution(values), counts)
        self.assertEqual(z.describe([[1] * 8, [0] * 8]), [16, 8, 8, 0, 8, 8, 8])
        self.assertRaises(ValueError, z.distribution, [[]])
        pairs = {("a", 1), ("a", 2), ("b", 1)}
        self.assertEqual(
            z.change([["a", "b"]], pairs, {("b", 1), ("b", 2)}, pairs), [[-2, 0]]
        )
        self.assertRaises(ValueError, z.change, [["a", "a"]], pairs, set(), pairs)

    def test_confirm_withholds_teacher_and_matches_cost(self):
        import dense_scale_entry_confirm as a

        refs = {m: {"answer": {1, 2}, "reversal": {1}} for m in a.ARMS}
        refs[f.ANSWER]["answer"].add(3)
        target = {"answer": {1, 2, 3}, "reversal": {1}}
        valid = dict.fromkeys(a.ARMS, 2)
        cost = dict.fromkeys(a.ARMS, 6)
        args = (target, refs, valid, cost, (e.c.BASE, f.ZERO))
        self.assertTrue(a.decision(*args))
        cost[f.ANSWER] = 7
        self.assertFalse(a.decision(*args))
        cost[f.ANSWER] = 6
        refs[f.ANSWER]["reversal"].clear()
        self.assertFalse(a.decision(*args))
        cases = a.generate(109)[a.t.s.TEST]
        self.assertEqual(len({v.uid for v in cases}), 384)
        self.assertTrue(all(v.uid.startswith("confirm-") for v in cases))
        jobs = list(a.jobs())
        self.assertEqual(len(jobs), 2 * len(a.ARMS) + 2)
        self.assertEqual(len(jobs), len({item.marker for item in jobs}))
        teacher = jobs[len(a.ARMS) + 1]
        self.assertEqual(teacher.command[-1], a.t.TEACHER)
        self.assertTrue(
            all(teacher.marker in item.requires for item in jobs[-len(a.ARMS) :])
        )
