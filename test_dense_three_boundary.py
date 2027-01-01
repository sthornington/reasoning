import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_three_boundary_report as b
import dense_three_opening as replay
import dense_three_report as report

d = b.d


class BoundaryTrace(unittest.TestCase):
    def test_correct_opening_can_be_spoiled(self):
        qs = [SimpleNamespace(group=1, code=0, answer="YES")] * 4
        yes = ("valid", d.LABELS["YES"], True, True)
        no = ("valid", d.LABELS["NO"], True, True)
        extra = ("later", d.LABELS["YES"], False, True)
        hit, counts = report.first_answers(qs, [yes, no, extra, yes], {0, 1, 3})
        self.assertEqual(hit, {0, 2, 3})
        self.assertEqual(counts, (3, 1, 0, 1, 1))
        self.assertEqual(report.first_answers(qs, [yes] * 4, None)[1], (4, 0, 1, 0, 0))
        with self.assertRaises(ValueError):
            report.first_answers(qs[:3], [yes] * 3, None)

    def test_generated_token_trace_survives_json(self):
        recorded = []

        def decode(client, ids, qs, mode):
            return client.request("/completion", {"prompt": ids})

        engine = SimpleNamespace(request=lambda *args: [{"tokens": [1, 2]}])
        with patch.object(replay.t.study, "decode", side_effect=decode):
            replay.instrument(recorded)(engine, [[1, 17]], [], replay.t.DIRECT)
        self.assertEqual(recorded, [[replay.digest([1, 17]), [1, 2]]])
        self.assertEqual(
            replay.digest(recorded), replay.digest(json.loads(json.dumps(recorded)))
        )

    def test_bad_start_and_bad_continuation(self):
        self.assertEqual(replay.classify([1, 3, 2], (1, 4), False), "later")
        self.assertEqual(replay.classify([5, 1, 2], (1, 4), False), "first")
        self.assertEqual(replay.classify([1, 2], (1, 4), True), "valid")

    def test_recorded_trajectory_dependencies(self):
        jobs = list(replay.jobs())
        self.assertIn(d.READY, jobs[0].requires)
        self.assertIn(jobs[0].marker, jobs[-1].requires)
        self.assertEqual(jobs[-1].marker, replay.marker(replay.w.REVERSE))
        with self.assertRaises(ValueError):
            replay.marker("unknown")

    def test_group_selection(self):
        qs = [
            SimpleNamespace(kind=k, group=f"{k}-{i}")
            for k in ("a", "b")
            for i in range(8)
            for _ in range(12)
        ]
        expected = list(range(24)) + list(range(96, 120))
        self.assertEqual(d.select(qs), expected)
        with self.assertRaises(ValueError):
            d.select(qs[:-12])

    def test_decode_and_repeat(self):
        blob = d.ENERGY.pack(9, 1, 4, 1) + d.REC.pack(2, 1, 3, 2) * len(d.CELLS)
        seq = [[3, 4]]
        ((effects, result),) = d.decode(2 * blob, seq)
        self.assertEqual(effects, (1 / 3, 1 / 2))
        self.assertEqual(result, [(1.0, 3)] * 13)
        for invalid in (
            blob,
            blob + blob[:-1] + b"!",
            2 * (d.ENERGY.pack(0, 1, 2, 3) + blob[d.ENERGY.size :]),
        ):
            with self.assertRaises(ValueError):
                list(d.decode(invalid, seq))

    def test_preference_does_not_require_legal_winner(self):
        cases = [
            (1, (1, 2), [(margin, token)])
            for margin, token in [(1.0, 3), (-1.0, 2), (1.0, 1), (1.0, 1)]
        ]
        self.assertEqual(b.count(cases, 0), (3, 3, 2, 0))
        with self.assertRaises(ValueError):
            b.count(cases[:3], 0)

    def test_instrumentation(self):
        code = d.code()
        self.assertIn("l_out-13", code)
        self.assertIn("ffn_inp-13", code)
        self.assertIn("check(y==right", code)
        self.assertIn("Rollback failed", code)
        native, job = d.jobs()
        self.assertIn(native.marker, job.requires)
        self.assertIn(d.t.marker(d.t.DIRECT, d.w.RESET), job.requires)
