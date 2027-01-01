"""Check gate pairing, ordinary response supervision and both teacher modes."""

from itertools import pairwise
from unittest import TestCase
from unittest.mock import patch

import dense_three_boundary_cases as base
import dense_three_budget_guard as guard
import dense_three_budget_report as budget
import dense_three_gate_report as gates

r, b, t, z = gates.r, budget.fit, budget.teacher, budget.trial


class Deliberation(TestCase):
    def test_prompt_match_and_validation(self):
        short = t.prompts(t.SHORT)
        self.assertEqual(short, t.prompts(t.LONG))
        self.assertFalse(set(short) & set(t.prompts(t.EXAM)))
        for mode in t.PANELS:
            rows = [
                [q.uid, "YES", 4, True, t.SHORT if mode == t.SHORT else "closed"]
                for q in t.prompts(mode)
            ]
            doc = {"rows": rows, "seconds": [0.1] * 32}
            self.assertEqual(t.validate(mode, doc), 768)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                t.validate(mode, doc)
            rows.pop()
            with self.assertRaises(ValueError):
                t.validate(mode, doc)

    def test_gold_and_missing(self):
        qs = t.cases(t.EXAM)
        gold = [q.answer for q in qs]
        full = budget.scores(qs, gold)
        self.assertEqual(
            [len(full[k]) for k in ("switch", "stable", "removal", "six")],
            [32, 32, 128, 128],
        )
        reply = gold.copy()
        reply[next(i for i, q in enumerate(qs) if q.kind == t.stock.MORE)] = ""
        diff = budget.scores(qs, reply)
        self.assertEqual(len(diff["six"]), 127)
        self.assertEqual(len(diff["removal"]), 127)
        self.assertEqual(len(diff["switch"]), 32)
        lines = budget.compare(
            qs, {t.SHORT: reply, t.LONG: gold, b.QUIET: gold, b.CROSS: reply}
        )
        self.assertIn("| long | switch-gate | removal | 128 | 127 | 1 | 0 | 1 |", lines)
        self.assertIn("| switch-gate | removal | 127 | 0 | 1 | 0 | 1 |", lines)
        with self.assertRaises(ValueError):
            budget.scores(qs + qs[:1], gold)

    def test_target_and_no_answer_key(self):
        import numpy as np

        qs = base.questions()
        y = {q.uid: 1 - 2 * q.query for q in qs if q.code == "word"}
        x, other = b.targets(qs, y, y)
        truth, _ = b.targets([q._replace(answer="ignored") for q in qs], y, y)
        np.testing.assert_equal(x, truth)
        np.testing.assert_equal(x, -x[other])
        self.assertEqual(other.tolist(), r.opposite(qs))
        np.testing.assert_equal(
            x[:, 0],
            [b.SCALE * (1 - 2 * q.query) * (-1 if q.code == "ba" else 1) for q in qs],
        )
        with self.assertRaises(ValueError):
            b.targets(qs[1:], y, y)

    def test_solver_matches_explicit_linear_fit(self):
        import numpy as np

        rng = np.random.default_rng(337)
        n = 12
        h, a, u, y = [rng.normal(size=(n, k)) for k in (5, 4, 4, 2)]
        other = np.arange(n) ^ 1
        edits = b.learn(h, a, u, y, other)

        def expand(gates):
            return (h[:, :, None] * gates[:, None, :]).reshape(n, -1)

        plain = expand(a)
        for key, change in edits.items():
            d = plain.copy()
            residual = y[:, int(key != b.SHORT)] - (a * u).sum(1)
            weight = 1.0
            if key in (b.CROSS, b.SHAM):
                weight = 0.5
                d = np.vstack((d, expand(a[other])))
                target = y[other, 1] if key == b.CROSS else y[:, 1]
                residual = np.r_[residual, target - (a[other] * u).sum(1)]
            penalty = b.prev.RIDGE * np.sum(d**2) / len(d)
            expected = np.linalg.solve(
                weight * d.T @ d + penalty * np.eye(d.shape[1]), weight * d.T @ residual
            )
            np.testing.assert_allclose(change.ravel(), expected, atol=1e-10)

    def test_intervention_symmetry(self):
        qs = base.questions()
        j = r.opposite(qs)
        g = [[q.query, 1 - q.query, 0.0, 0.0] for q in qs]
        u = [[i / 70.0, i / 100.0, 0.0, 0.0] for i in range(len(qs))]
        h = [r.scalar(a, c) for a, c in zip(g, u, strict=True)]
        left = r.swap(r.GATE, g, u, h, j)
        right = r.swap(r.VALUE, g, u, h, j)
        self.assertEqual(left, [right[i] for i in j])
        self.assertEqual(r.swap(r.SELF, g, u, h, j), h)
        self.assertEqual(r.swap(r.BOTH, g, u, h, j), [h[i] for i in j])
        y = [q.answer for q in qs]
        lines = gates.counts(qs, y, {"both": [y[i] for i in j]})
        self.assertIn(
            "| parcel | switch | both | 192 | 192 | 192 | 192 | 192 | 96 |", lines
        )
        self.assertIn(
            "| inventory | stable | both | 960 | 960 | 960 | 960 | 0 | 480 |", lines
        )

    def test_format_and_missing_decisions(self):
        qs = t.cases(t.SHORT)
        replies = [
            ["", "YES", 3, True, "direct"],
            ["", "NO", 3, True, "direct"],
            ["", "NO", 24, False, "direct"],
            ["", "because", 2, True, "direct"],
        ] * 192
        with patch.object(t, "checked", return_value={"rows": replies}):
            y = b.decisions(t.SHORT)
        self.assertEqual([y[q.uid] for q in qs[:4]], [1, -1, 0, 0])

    def test_requirements(self):
        self.assertIn(t.marker(t.LONG), b.job().requires)
        self.assertEqual(t.marker(t.EXAM), t.job(t.EXAM).marker)
        for panel in z.PANELS:
            jobs = list(z.jobs(panel))
            self.assertEqual(len(jobs), len(b.ORDER))
            self.assertEqual(jobs[-1].marker, z.marker(panel, b.RESET))
            for a, c in pairwise(jobs):
                self.assertIn(a.marker, c.requires)
        self.assertIn(z.marker(z.STOCK, b.RESET), next(z.jobs(z.TOOLS)).requires)
        for j in r.jobs():
            self.assertTrue(all(a.marker in j.requires for a in r.data.jobs()))
        self.assertNotIn(r.RESET, (r.control.gain.RESET, r.control.gain.BASE))

    def test_dependence_on_cutoff_alone(self):
        qs = base.questions()
        y = [q.answer for q in qs]
        counter = [x if q.limit != 1 else "flipped" for q, x in zip(qs, y, strict=True)]
        j = r.opposite(qs)
        result = gates.matched(
            qs, y, {r.GATE: counter, r.VALUE: y, r.BOTH: [y[i] for i in j]}
        )
        self.assertIn(
            "| inventory | all | gate | 192 | 192 | 192 | 0 | 0.0 | 0 | 0 |", result
        )
        self.assertIn(
            "| parcel | word | both | 64 | 64 | 0 | 0 | 100.0 | 8 | 0 |", result
        )
        self.assertIn("| parcel | ba | value | 64 | 0 | 0 | 0 | 0.0 | 0 | 0 |", result)

    def test_guard_panel(self):
        jobs = list(guard.jobs())
        self.assertEqual(len(jobs), len(b.ORDER))
        self.assertEqual(jobs[-1].marker, guard.marker(b.RESET))
        self.assertIn(guard.direct.run.DEST, jobs[0].requires)
        self.assertIn(z.marker(z.STOCK, b.RESET), jobs[0].requires)
        seq = guard.logic.panel.generate(1267)[guard.logic.panel.s.TEST]
        gold = [[q.uid, q.answer, 2, True, "direct"] for q in seq]
        rows = guard.compare(seq, gold, {b.QUIET: gold, b.SHORT: gold})
        self.assertIn("| route | quiet | answer | 288 | 288 | 0 | 0 | 0 | 0 |", rows)
        self.assertIn("| order | rapid | complete | 24 | 24 | 0 | 0 | 0 | 0 |", rows)
