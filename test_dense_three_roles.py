"""Check sign, assignment, label independence, controls and grouping."""

from itertools import pairwise
from unittest import TestCase
from unittest.mock import patch

import dense_three_roles_data as data
import dense_three_roles_report as report

t = report.trial
qs = t.control.cases.questions()


class TestRoles(TestCase):
    def test_role_and_nuisance(self):
        signals, expected = [], []
        for q in qs:
            a, b = t.contrasts(q)
            self.assertEqual(a + b, 2 * (q.left, q.right)[q.query] - 1)
            self.assertEqual(a - b, 2 * (q.right, q.left)[q.query] - 1)
            bias = q.limit + q.world
            signals.append(
                bias + 3 * a - 7 * b + 4 * q.query - 2 + 9 * (q.left - q.right)
            )
            expected.append((bias, 3 * a, -7 * b))
        blind = [q._replace(answer="", prompt="") for q in qs]
        self.assertEqual(t.project(blind, signals), expected)
        self.assertEqual(t.project(blind[::-1], signals[::-1]), expected[::-1])

    def test_incomplete_or_invalid(self):
        for cases, values in [
            (qs[:-1], [0] * (len(qs) - 1)),
            (qs + qs[:1], [0] * (len(qs) + 1)),
            (qs, [float("nan")] * len(qs)),
            (qs, [0]),
            ([], []),
        ]:
            with self.assertRaises(ValueError):
                t.project(cases, values)

    def test_select_sign_controls_and_delivery(self):
        raw = [[0, 0, i] for i in range(len(qs))]
        source = [sum(t.contrasts(q)) for q in qs]
        with (
            patch.object(t, "reference", return_value=([], source)),
            patch.object(t.control, "requests", return_value=raw),
        ):
            self.addCleanup(t.requests.cache_clear)
            for arm in t.ORDER:
                for i, (q, (use, bits, idx)) in enumerate(
                    zip(qs, t.requests(arm), strict=True)
                ):
                    self.assertEqual(idx, i)
                    self.assertEqual(use, int(arm in t.GAINS))
                    a, b = t.contrasts(q)
                    value = t.logic.FLOAT.unpack(t.logic.WORD.pack(bits))[0]
                    self.assertEqual(value, a + t.GAINS[arm] * b if use else 0)

    def test_exact_restore_and_inactive_controls(self):
        base = [((4, 2), "base")] * len(qs)
        x = [0] * len(qs)
        orig = base, x
        t.validate(t.RESTORE, orig, orig, base)
        i = next(i for i, q in enumerate(qs) if q.left == q.right)
        other = base.copy()
        other[i] = ((5, 2), "modified")
        for arm in (t.NATIVE, t.RESTORE, "select"):
            with self.assertRaises(ValueError):
                t.validate(arm, (other, x), orig, base)
        other[i] = ((4, 5, 2), "wrong")
        with self.assertRaises(ValueError):
            t.validate("common", (other, x), orig, other)
        with self.assertRaises(ValueError):
            t.validate("select", (base, [2] * len(qs)), orig, base)

    def test_metrics(self):
        replies = [((2,), q.answer) for q in qs]
        miss = [
            ((2,), "") if q.world == 1 else r for q, r in zip(qs, replies, strict=True)
        ]
        rows = report.compare(
            qs, {arm: replies if arm == t.NATIVE else miss for arm in t.ORDER[:-1]}
        )
        self.assertIn(
            "| common | parcel query flip | 96 | 84 | 12 | 0 | 12 | 0 | 1 |", rows
        )
        self.assertIn(
            "| select | inventory eight middle | 48 | 42 | 6 | 0 | 6 | 0 | 1 |", rows
        )
        values = [
            (1 if q.direction else -1)
            * (-1 if q.code == "ba" else 1)
            * t.contrasts(q)[1]
            for q in qs
        ]
        self.assertIn(
            "| parcel | 48 | 48 | 48 | 1.00000 | 0.00000 |", report.signals(qs, values)
        )

    def test_job_chain(self):
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 7)
        self.assertEqual(jobs[-1].marker, next(report.milestones()))
        for job, following in pairwise(jobs):
            self.assertIn(job.marker, following.requires)

    def test_calibration_disjoint_and_complete(self):
        calibration = data.questions()
        self.assertEqual(len(calibration), len(qs))
        self.assertFalse({q.prompt for q in qs} & {q.prompt for q in calibration})
        self.assertFalse(any(data.ENTITY.search(q.prompt) for q in calibration))
        seen = []
        jobs = list(data.jobs())
        for kind, job in zip(data.cases.FAMILIES, jobs[1:], strict=True):
            recorder = data.recorder(kind)
            selected = data.indices(kind)
            seen.extend(selected)
            self.assertEqual(recorder.READY, job.marker)
            self.assertEqual(len(selected), recorder.N)
            self.assertIn(jobs[0].marker, job.requires)
            self.assertEqual({calibration[i].kind for i in selected}, {kind})
        self.assertEqual(sorted(seen), list(range(data.cases.N)))
